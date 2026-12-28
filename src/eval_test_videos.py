"""Paneldeki 240 test videosunun tamamını panelin kendi akışıyla ölçer (eğitim yapmaz).

    python -m src.eval_test_videos            # 3 süreçle ölçer, reports/test_videos_metrics.json yazar
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from . import config as C
from .test_videos import list_test_videos

MODELS = {"wavlm": C.WAVLM_HEADS_PATH, "ilk": C.MODELS_DIR / "best_model.pt"}
_AN: dict = {}


def _init() -> None:
    import torch

    from .analyze import ForensicAnalyzer
    torch.set_num_threads(3)
    _AN.update({k: ForensicAnalyzer(p) for k, p in MODELS.items() if p.exists()})


def _one(v) -> list[dict]:
    from .multimodal import analyze_multimodal_pair
    link_path, rows = C.AV_LINK_PATH, []
    for i, (name, an) in enumerate(_AN.items()):
        C.AV_LINK_PATH = link_path if i == 0 else link_path.with_name("yok")   # bağ, ses modelinden bağımsız: bir kez ölçülür
        try:
            r = analyze_multimodal_pair(v.audio, v.video, analyzer=an, separate_ravdess_wav=True)
        finally:
            C.AV_LINK_PATH = link_path
        f, lk = r["fusion"], r["link"] or {}
        rows.append({"model": name, "video": v.name, "true_emotion": v.emotion, "true_threat": v.threat, "true_stress": v.stress,
                     **{f"{p}_{k}": f[f"{p}_{k}"] for p in ("audio", "video", "fused") for k in ("emotion", "threat", "stress_prob")},
                     "masking_alert": f["masking_alert"], "linked": lk.get("linked")})
    return rows


def summarize(df: pd.DataFrame) -> dict:
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
    out = {}
    emotions = list(C.EMOTION_TR.values())
    for model, g in df.groupby("model"):
        res = {"n": int(len(g)), "mismatch_false_alarm": round(float(g["masking_alert"].mean()), 4)}
        for part in ("audio", "video", "fused"):
            pred = {"emotion": g[f"{part}_emotion"], "threat": g[f"{part}_threat"],
                    "stress": g[f"{part}_stress_prob"].ge(0.5).map({True: "Yüksek", False: "Normal"})}
            res[part] = {}
            for k, p in pred.items():
                res[part][f"{k}_acc"] = round(float(accuracy_score(g[f"true_{k}"], p)), 4)
                res[part][f"{k}_f1"] = round(float(f1_score(g[f"true_{k}"], p, average="macro")), 4)
        res["confusion_emotion"] = confusion_matrix(g["true_emotion"], g["fused_emotion"], labels=emotions).tolist()
        res["confusion_threat"] = confusion_matrix(g["true_threat"], g["fused_threat"], labels=C.THREAT_LEVELS).tolist()
        out[model] = res
    linked = df["linked"].dropna()
    return {"actors": C.TEST_ACTORS, "emotions": emotions, "threats": C.THREAT_LEVELS, "models": out,
            "link_false_alarm": round(float((~linked.astype(bool)).mean()), 4) if len(linked) else None}


def main() -> None:
    videos = list_test_videos()
    rows = []
    with ProcessPoolExecutor(3, initializer=_init) as ex:
        for i, r in enumerate(ex.map(_one, videos, chunksize=4), 1):
            rows += r
            if i % 20 == 0:
                print(f"{i}/{len(videos)}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(C.REPORTS_DIR / "test_videos_predictions.csv", index=False, encoding="utf-8-sig")
    summary = summarize(df)
    (C.REPORTS_DIR / "test_videos_metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
