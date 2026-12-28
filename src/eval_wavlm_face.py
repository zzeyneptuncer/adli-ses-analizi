"""Paneldeki birleşimin (WavLM + EfficientNet-B2) ölçümü.

1. 24 aktörle 6 katlı çapraz ölçüm: ses modelleri, yüz modelleri ve birleşimleri (temiz ses)
2. Asıl bölmenin test aktörlerinde (21-24) temiz, gürültülü ve telefon sesi; yüz-ses uyuşmazlığı
Birleştirme ağırlığı ve uyuşmazlık eşiği yalnızca doğrulama aktörlerinde seçilir. Sonuç: reports/wavlm_face_metrics.json

Kullanım:
    python -m src.eval_wavlm_face      # eksik yüz katları varsa önce eğitilir (data/processed/cv/face_f*_s*.npz)
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from . import config as C
from . import cross_validate as cv
from .train import metrics

KEYS = ("emotion_acc", "emotion_f1", "threat_acc", "threat_f1", "intensity_acc", "intensity_f1")
AUDIO = {"ilk": ("audio", (42,)), "wavlm": ("wavlm", cv.SEEDS)}
FACE = {"mobilenet": "video", "efficientnet": "face"}


def _init_fit(v: dict) -> None:
    global _V
    torch.set_num_threads(1)
    _V = v


def _fit(job: tuple[int, int]) -> None:
    from .train_video_and_fusion import fit_video, predict_video, video_loader
    from .video_model import ForensicVideoNet
    fold, seed = job
    val, test = cv.fold_actors(fold)
    va, te = np.isin(_V["actor"], val), np.isin(_V["actor"], test)
    ck = fit_video(_V, ~(va | te), va, seed=seed, verbose=False)
    net = ForensicVideoNet(in_dim=_V["X_vid"].shape[-1])
    net.load_state_dict(ck["state_dict"])
    out = {}
    for name, m in (("val", va), ("test", te)):
        _, _, pe, pi = predict_video(net, video_loader(_V, m, ck["mean"], ck["std"]), "cpu")
        out |= {f"{name}_pe": pe.numpy(), f"{name}_pi": pi.numpy(), f"{name}_file": _V["filename"][m]}
    p = cv.pred_path("face", fold, seed)
    tmp = p.with_name(p.stem + ".part.npz")
    np.savez_compressed(tmp, epoch=ck["epoch"], **out)
    os.replace(tmp, p)


def train_missing_folds(workers: int = 6) -> None:
    jobs = [(f, s) for f in range(cv.N_FOLDS) for s in cv.SEEDS if not cv.pred_path("face", f, s).exists()]
    if jobs:
        from .install_face import load_face_data
        print(f"{len(jobs)} yüz modeli eğitiliyor...", flush=True)
        with ProcessPoolExecutor(workers, initializer=_init_fit, initargs=(load_face_data(),)) as ex:
            list(ex.map(_fit, jobs))


def _audio(name: str, fold: int, part: str) -> dict:
    with np.load(cv.pred_path(AUDIO[name][0], fold, 42)) as z:
        variant = z[f"{part}_variant"]
    return cv._sub(cv._load(*(AUDIO[name][0], fold, AUDIO[name][1], part)), variant == 0)


def _select(m: dict) -> float:
    return (m["emotion_acc"] + m["threat_acc"] + m["intensity_f1"]) / 3.0


def cross_validated() -> dict:
    folds: dict[str, list] = {}
    for f in range(cv.N_FOLDS):
        a = {n: (_audio(n, f, "val"), _audio(n, f, "test")) for n in AUDIO}
        v = {n: (cv._load(k, f, cv.SEEDS, "val"), cv._load(k, f, cv.SEEDS, "test")) for n, k in FACE.items()}
        for n, p in (a | v).items():
            folds.setdefault(n, []).append(cv._score(p[1]))
        for an in a:
            for vn in v:
                w = max(cv.FUSION_WEIGHTS, key=lambda w: _select(cv._score(cv._fuse(a[an][0], v[vn][0], w))))
                folds.setdefault(f"{an}+{vn}", []).append(cv._score(cv._fuse(a[an][1], v[vn][1], w)))
    return {n: {k: {"mean": round(float(np.mean([x[k] for x in r])), 4), "std": round(float(np.std([x[k] for x in r], ddof=1)), 4)}
                for k in KEYS} for n, r in folds.items()}


def installed_models() -> dict:
    """Panele kurulu modeller, dört test aktörü. Grafikler reports/wavlm/ altına yazılır."""
    from .install_face import fuse, load_face_data
    from .install_wavlm import ensemble_predict
    from .train_video_and_fusion import evaluate_masking_detector, predict_video, save_multimodal_charts, video_loader
    from .train_wavlm import load_features
    from .video_model import ForensicVideoNet
    v, d = load_face_data(), load_features()
    ck = torch.load(C.FACE_EMOTION_PATH, map_location="cpu", weights_only=False)
    heads = torch.load(C.WAVLM_HEADS_PATH, map_location="cpu", weights_only=False)["heads"]
    fusion = ck["fusion"]["wavlm"]
    te = v["split"] == "test"
    ps = []
    for h in ck["heads"]:
        net = ForensicVideoNet(in_dim=h["mean"].shape[-1])
        net.load_state_dict(h["state_dict"])
        ps.append(predict_video(net, video_loader(v, te, h["mean"], h["std"]), "cpu")[2:])
    face = tuple(sum(p[k] for p in ps) / len(ps) for k in (0, 1))
    pos = {(f, int(x)): i for i, (f, x) in enumerate(zip(d["filename"].astype(str), d["variant"]))}
    lab = (v["emotion"][te], v["intensity"][te])
    clean = lambda m: {k: round(float(m[k]), 4) for k in KEYS}
    out = {"fusion_audio_weight": fusion["fusion_audio_weight"], "video_only": clean(metrics(*lab, *face))}
    first = None
    for vi, vn in enumerate(C.VARIANTS):
        a = ensemble_predict(heads, d, np.array([pos[(f, vi)] for f in v["filename"][te].astype(str)]))
        fused = fuse(a, face, fusion["fusion_audio_weight"])
        out[f"audio_{vn}"], out[f"fusion_{vn}"] = clean(metrics(*lab, *a)), clean(metrics(*lab, *fused))
        first = first or (a, fused)
    a, fused = first
    out["mismatch"] = evaluate_masking_detector(a[0].numpy(), a[1].numpy(), face[0].numpy(), face[1].numpy(), v["actor"][te],
                                                v["threat"][te], v["audio_path"][te], audio_weight=fusion["fusion_audio_weight"],
                                                threshold=fusion["masking_threshold"])
    folder = C.REPORTS_DIR / "wavlm"
    folder.mkdir(exist_ok=True)
    save_multimodal_charts(out, lab[0], fused[0], folder, face_label="EfficientNet-B2+BiGRU")
    return out


def main() -> None:
    train_missing_folds()
    out = {"cross_validation": cross_validated(), "test_actors_21_24": installed_models()}
    (C.REPORTS_DIR / "wavlm_face_metrics.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for n, r in out["cross_validation"].items():
        print(f"{n:22s}", " ".join(f"{k} {x['mean']*100:.1f}±{x['std']*100:.1f}" for k, x in r.items()))
    print(json.dumps(out["test_actors_21_24"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
