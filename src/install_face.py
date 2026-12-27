"""Yüz ifadesi için hazır eğitilmiş kare kodlayıcıyla yüz modelini eğitir ve panele kurar.

Kodlayıcı (EmotiEffLib enet_b2_8.onnx, VGGFace2 + AffectNet) değiştirilmez; üstündeki 5 BiGRU yalnızca RAVDESS ile eğitilir.
1. 1440 videonun yüz kareleri sayılara çevrilir: data/processed/face_emotion.npz (yaklaşık 20 dk, bir kez)
2. Asıl bölmeyle (eğitim 1-18, doğrulama 19-20, test 21-24) 5 başlangıç eğitilir
3. Ses ağırlığı ve uyuşmazlık eşiği, her iki ses modeli için ayrı ayrı, yalnızca doğrulama aktörlerinde seçilir
4. Test sonuçları reports/multimodal_metrics.json ve grafiklere yazılır
İlk yüz modeli (best_video_model.pt) değiştirilmez; models/face_emotion.pt kaldırılırsa panel ona döner.

Kullanım:
    python -m src.install_face
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from . import config as C
from .cross_validate import FUSION_WEIGHTS, SEEDS
from .dataset import SpectrogramDataset, load_split
from .evidence import compute_hashes
from .model import ForensicAudioNet, calibrate_intensity_probs
from .train import describe_split, metrics, predict as predict_audio
from .train_video_and_fusion import (evaluate_masking_detector, fit_video, predict_video, prepare_or_load_video_cache,
                                     save_multimodal_charts, video_loader)
from .video_model import FaceEmotionBackbone, ForensicVideoNet, MOTION_DIM, extract_face_frames

CACHE = C.DATA_PROCESSED / "face_emotion.npz"
_NET, _V = None, None


def _init_extract() -> None:
    global _NET
    cv2.setNumThreads(1)
    _NET = FaceEmotionBackbone()


def _encode(path: str) -> np.ndarray:
    frames, _ = extract_face_frames(path, size=_NET.size)
    return _NET.encode_rgb_frames(frames)


def load_face_data(workers: int = 6) -> dict:
    v = prepare_or_load_video_cache(C.DATA_PROCESSED / "video_speech.npz", C.DATA_PROCESSED / "metadata.csv")
    if not CACHE.exists():
        with ProcessPoolExecutor(workers, initializer=_init_extract) as ex:
            X = np.stack(list(ex.map(_encode, [str(p) for p in v["video_path"]], chunksize=8)))
        np.savez(CACHE, X=X, filename=v["filename"])
    with np.load(CACHE) as d:
        assert (d["filename"].astype(str) == v["filename"].astype(str)).all(), "face_emotion.npz eski; silip yeniden çalıştırın."
        v["X_vid"] = np.concatenate([d["X"], v["X_vid"][:, :, -MOTION_DIM:].astype(np.float32)], -1).astype(np.float32)
    return v


def _init_fit(v: dict) -> None:
    global _V
    torch.set_num_threads(1)
    _V = v


def _fit(seed: int) -> dict:
    return fit_video(_V, _V["split"] == "train", _V["split"] == "val", seed=seed, verbose=False)


def first_audio_probs(files: dict) -> dict:
    """İlk ses modelinin (bölme, koşul) başına olasılıkları, video sırasıyla."""
    ck = torch.load(C.MODELS_DIR / "best_model.pt", map_location="cpu", weights_only=False)
    net = ForensicAudioNet(aux_dim=int(ck["aux_dim"])).eval()
    net.load_state_dict(ck["state_dict"])
    out = {}
    for split, fs in files.items():
        d = load_split(C.DATA_PROCESSED / f"{split}.npz")
        pos = {(f, int(v)): i for i, (f, v) in enumerate(zip(d["filename"].astype(str), d["variant"]))}
        for vi in range(len(C.VARIANTS)) if split == "test" else (0,):
            q = np.array([pos[(f, vi)] for f in fs])
            ds = SpectrogramDataset({k: a[q] for k, a in d.items()}, ck["mean"], ck["std"], ck["aux_mean"], ck["aux_std"], False)
            out[split, vi] = predict_audio(net, DataLoader(ds, batch_size=128), "cpu", tta=True)[2:]
    return out


def wavlm_probs(files: dict) -> dict:
    from .install_wavlm import ensemble_predict
    from .train_wavlm import load_features
    heads, d = torch.load(C.WAVLM_HEADS_PATH, map_location="cpu", weights_only=False)["heads"], load_features()
    pos = {(f, int(v)): i for i, (f, v) in enumerate(zip(d["filename"].astype(str), d["variant"]))}
    return {("val", 0): ensemble_predict(heads, d, np.array([pos[(f, 0)] for f in files["val"]]))}


def fuse(a, v, w):
    pe = w * a[0] + (1 - w) * v[0]
    return pe, calibrate_intensity_probs(pe, w * a[1] + (1 - w) * v[1])


def main() -> None:
    v = load_face_data()
    with ProcessPoolExecutor(len(SEEDS), initializer=_init_fit, initargs=(v,)) as ex:
        heads = list(ex.map(_fit, SEEDS))
    rows = {s: np.flatnonzero(v["split"] == s) for s in ("val", "test")}
    files = {s: v["filename"][r].astype(str) for s, r in rows.items()}
    face = {}
    for s in rows:
        ps = []
        for h in heads:
            net = ForensicVideoNet(in_dim=h["mean"].shape[-1])
            net.load_state_dict(h["state_dict"])
            ps.append(predict_video(net, video_loader(v, v["split"] == s, h["mean"], h["std"]), "cpu")[2:])
        face[s] = tuple(sum(p[k] for p in ps) / len(ps) for k in (0, 1))
    lab = {s: (v["emotion"][r], v["intensity"][r]) for s, r in rows.items()}

    def masking(s, a, w, **kw):
        r = rows[s]
        return evaluate_masking_detector(a[0].numpy(), a[1].numpy(), face[s][0].numpy(), face[s][1].numpy(), v["actor"][r],
                                         v["threat"][r], v["audio_path"][r], audio_weight=w, **kw)

    audio, fusion = {"ilk": first_audio_probs(files)}, {}
    if C.WAVLM_HEADS_PATH.exists():
        audio["wavlm"] = wavlm_probs(files)
    for name, a in audio.items():
        def score(w):
            m = metrics(*lab["val"], *fuse(a["val", 0], face["val"], w))
            return (m["emotion_acc"] + m["threat_acc"] + m["intensity_f1"]) / 3.0
        w = max(FUSION_WEIGHTS, key=score)
        fusion[name] = {"fusion_audio_weight": w, "masking_threshold": masking("val", a["val", 0], w)["masking_threshold"]}
    torch.save({"backbone": "emotieff_b2", "backbone_sha256": compute_hashes(C.FACE_ONNX_PATH)["sha256"], "heads": heads,
                "crop_mode": str(v["crop_mode"]), "fusion": fusion, **fusion["ilk"]}, C.FACE_EMOTION_PATH)

    clean = lambda m: {k: round(float(x), 4) for k, x in m.items() if not k.startswith("_")}
    a, w, te = audio["ilk"], fusion["ilk"]["fusion_audio_weight"], lab["test"]
    out = {"face_model": "EfficientNet-B2 (EmotiEffLib, sabit) + 5 BiGRU ortalaması", "best_video_epoch": [h["epoch"] for h in heads],
           "fusion_audio_weight": w, "fusion_by_audio_model": fusion, "crop_mode": str(v["crop_mode"]),
           "split": describe_split(v["actor"][v["split"] == "train"], v["actor"][rows["test"]], len(rows["test"])),
           "video_only": clean(metrics(*te, *face["test"]))}
    for vi, vn in enumerate(C.VARIANTS):
        out[f"audio_{vn}"] = clean(metrics(*te, *a["test", vi]))
        out[f"fusion_{vn}"] = clean(metrics(*te, *fuse(a["test", vi], face["test"], w)))
    out["masking_and_polygraph_eval"] = masking("test", a["test", 0], w, threshold=fusion["ilk"]["masking_threshold"])
    save_multimodal_charts(out, te[0], fuse(a["test", 0], face["test"], w)[0], C.REPORTS_DIR, face_label="EfficientNet-B2+BiGRU")
    (C.REPORTS_DIR / "multimodal_metrics.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: out[k] for k in out if k != "split"}, indent=1, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
