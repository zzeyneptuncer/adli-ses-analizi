"""WavLM tabanlı ses modelini panele kurar.

1. Asıl bölmeyle (eğitim 1-18, doğrulama 19-20, test 21-24) 5 küçük sınıflandırıcı eğitir: models/wavlm_heads.pt
2. Test aktörlerinde ses başarımını ölçer: reports/wavlm/metrics.json ve grafikler
3. Ses-yüz birleştirme ağırlığını ve uyuşmazlık eşiğini yalnızca doğrulama aktörlerinde seçer: best_video_model.pt
4. Alarm eşiklerini panelle aynı analiz yolundan, doğrulama aktörlerinde seçer (calibrate_alarm)

Kullanım:
    python -m src.install_wavlm
"""
from __future__ import annotations

import json

import numpy as np
import torch

from . import config as C
from .cross_validate import FUSION_WEIGHTS, SEEDS, _init_worker
from .evidence import compute_hashes
from .model import calibrate_intensity_probs
from .train import describe_split, metrics, save_condition_chart, save_confusions
from .train_wavlm import fit_head, load_features, predict_head
from .wavlm_features import WAVLM_DIR

OUT = C.REPORTS_DIR / "wavlm"   # varsayılan model ilk ses modelidir; WavLM raporları ayrı tutulur


def _clean(m: dict) -> dict:
    return {k: float(v) for k, v in m.items() if not k.startswith("_")}


def ensemble_predict(heads: list[dict], d: dict, m: np.ndarray):
    outs = [predict_head(h, d, m) for h in heads]
    return sum(o[0] for o in outs) / len(outs), sum(o[1] for o in outs) / len(outs)


def train_heads(d: dict) -> list[dict]:
    va = np.isin(d["actor"], C.VAL_ACTORS)
    tr = ~va & ~np.isin(d["actor"], C.TEST_ACTORS)
    heads = []
    for s in SEEDS:
        ck = fit_head(d, tr, va, seed=s)
        heads.append({k: ck[k] for k in ("state_dict", "stats", "epoch", "seed", "score")})
        print(f"WavLM sınıflandırıcı başlangıç {s}: epoch {ck['epoch']}, doğrulama skoru {ck['score']:.3f}", flush=True)
    return heads


def audio_metrics(heads: list[dict], d: dict) -> dict:
    te = np.isin(d["actor"], C.TEST_ACTORS)
    tr = ~np.isin(d["actor"], C.VAL_ACTORS + C.TEST_ACTORS)
    pe, pi = ensemble_predict(heads, d, te)
    tm = metrics(d["emotion"][te], d["intensity"][te], pe, pi)
    save_confusions(d["emotion"][te], d["intensity"][te], tm, OUT)
    res = {"model": "WavLM-base-plus (sabit) + 5 sınıflandırıcının ortalaması",
           "best_epoch": [h["epoch"] for h in heads],
           "split": describe_split(d["actor"][tr], d["actor"][te], int(te.sum())), "test_overall": _clean(tm)}
    for vi, vn in enumerate(C.VARIANTS):
        m = te & (d["variant"] == vi)
        res[f"test_{vn}"] = _clean(metrics(d["emotion"][m], d["intensity"][m], *ensemble_predict(heads, d, m)))
    save_condition_chart(res, "5 model ortalaması", OUT)
    return res


def fusion_and_masking(heads: list[dict], d: dict) -> dict:
    """Yüz modeliyle birleştirme ağırlığı ve uyuşmazlık eşiği doğrulamada seçilir, testte ölçülür."""
    from .train_video_and_fusion import (evaluate_masking_detector, predict_video, prepare_or_load_video_cache,
                                         save_multimodal_charts, video_loader)
    from .video_model import ForensicVideoNet
    v_path = C.MODELS_DIR / "best_video_model.pt"
    v_ckpt = torch.load(v_path, map_location="cpu", weights_only=False)
    vdata = prepare_or_load_video_cache(C.DATA_PROCESSED / "video_speech.npz", C.DATA_PROCESSED / "metadata.csv")
    vnet = ForensicVideoNet().eval()
    vnet.load_state_dict(v_ckpt["state_dict"])
    pos = {(f, int(v)): i for i, (f, v) in enumerate(zip(d["filename"].astype(str), d["variant"]))}

    def audio_for(vm: np.ndarray, variant: int):
        idx = np.array([pos[(str(f), variant)] for f in vdata["filename"][vm]])
        m = np.zeros(len(d["actor"]), bool); m[idx] = True
        pe, pi = ensemble_predict(heads, d, m)
        order = np.argsort(np.argsort(idx))      # m sırası dosya sırasıdır; video sırasına çevir
        return pe[order], pi[order]

    out = {}
    for split in ("val", "test"):
        vm = vdata["split"] == split
        ev, iv, pv_e, pv_i = predict_video(vnet, video_loader(vdata, vm, v_ckpt["mean"], v_ckpt["std"]), "cpu")
        out[split] = (vm, ev, iv, pv_e, pv_i)

    vm, ev, iv, pv_e, pv_i = out["val"]
    pa_e, pa_i = audio_for(vm, 0)

    def score(w):
        pe = w * pa_e + (1 - w) * pv_e
        m = metrics(ev, iv, pe, calibrate_intensity_probs(pe, w * pa_i + (1 - w) * pv_i))
        return (m["emotion_acc"] + m["threat_acc"] + m["intensity_f1"]) / 3.0
    w = max(FUSION_WEIGHTS, key=score)
    mask_val = evaluate_masking_detector(pa_e.numpy(), pa_i.numpy(), pv_e.numpy(), pv_i.numpy(), vdata["actor"][vm],
                                         vdata["threat"][vm], vdata["audio_path"][vm], audio_weight=w)
    thr = mask_val["masking_threshold"]
    torch.save({**v_ckpt, "fusion_audio_weight": w, "masking_threshold": thr, "fusion_audio_model": "wavlm"}, v_path)
    print(f"Ses ağırlığı {w}, uyuşmazlık eşiği {thr}", flush=True)

    vm, ev, iv, pv_e, pv_i = out["test"]
    summary = {"audio_model": "wavlm", "best_video_epoch": int(v_ckpt["epoch"]), "fusion_audio_weight": w,
               "crop_mode": str(vdata["crop_mode"]),
               "split": describe_split(vdata["actor"][vdata["split"] == "train"], vdata["actor"][vm], int(vm.sum())),
               "video_only": _clean(metrics(ev, iv, pv_e, pv_i))}
    fused_clean, clean_a = None, None
    for vi, vn in enumerate(C.VARIANTS):
        pa_e, pa_i = audio_for(vm, vi)
        summary[f"audio_{vn}"] = _clean(metrics(ev, iv, pa_e, pa_i))
        pe = w * pa_e + (1 - w) * pv_e
        summary[f"fusion_{vn}"] = _clean(metrics(ev, iv, pe, calibrate_intensity_probs(pe, w * pa_i + (1 - w) * pv_i)))
        if vi == 0:
            fused_clean, clean_a = pe, (pa_e, pa_i)
    summary["masking_and_polygraph_eval"] = evaluate_masking_detector(
        clean_a[0].numpy(), clean_a[1].numpy(), pv_e.numpy(), pv_i.numpy(), vdata["actor"][vm], vdata["threat"][vm],
        vdata["audio_path"][vm], audio_weight=w, threshold=thr)
    save_multimodal_charts(summary, ev, fused_clean, OUT)
    (OUT / "multimodal_metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    _init_worker(8)
    d = load_features()
    heads = train_heads(d)
    torch.save({"heads": heads, "wavlm_dir": WAVLM_DIR.name,
                "wavlm_sha256": compute_hashes(WAVLM_DIR / "pytorch_model.bin")["sha256"]}, C.WAVLM_HEADS_PATH)
    res = audio_metrics(heads, d)
    (OUT / "metrics.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: res[k] for k in res if k.startswith("test_")}, indent=1), flush=True)
    mm = fusion_and_masking(heads, d)
    print(json.dumps({k: mm[k] for k in ("audio_clean", "video_only", "fusion_clean", "fusion_noisy", "fusion_phone")}, indent=1), flush=True)
    from .calibrate_alarm import calibrate
    calibrate(C.WAVLM_HEADS_PATH, OUT)


if __name__ == "__main__":
    main()
