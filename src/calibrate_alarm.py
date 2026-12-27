"""Alarm eşiklerini doğrulama aktörlerinde seçer, eğitimde bulunmayan test aktörlerinde ölçer.

Panel hem tek cümlelik kısa kayıtları hem de uzun kayıtları (3 sn'lik kayan pencereler, konuşma bölümü ortalaması)
inceler. Eşikler, doğrulama aktörlerinde HER İKİ kayıt türünde de yanlış alarm en fazla %10 olacak biçimde seçilir;
yalnızca uzun kayıtlara göre seçilen eşik başka bir veri kümesinde (CREMA-D) yanlış alarmı %40'a çıkarmıştı.

Kullanım:
    python -m src.calibrate_alarm
"""
from __future__ import annotations

import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import config as C
from .analyze import ForensicAnalyzer
from .augment import apply_variant, load_noise_bank
from .evidence import compute_hashes
from .features import fix_length, load_audio

CRITICAL_GRID = np.round(np.arange(0.30, 0.96, 0.02), 2)
STRESS_GRID = np.append(np.round(np.arange(0.50, 0.97, 0.02), 2), 1.01)   # 1.01: stres tek başına alarm üretmez


def window_probs(analyzer: ForensicAnalyzer, split: str) -> pd.DataFrame:
    """Panelle aynı analiz yolundan, bölmedeki her konuşma kaydı ve adli koşul için tek pencerelik olasılık."""
    meta = pd.read_csv(C.DATA_PROCESSED / "metadata.csv")
    meta = meta[(meta.split == split) & (meta.vocal_channel == 1)]
    bank, rows = load_noise_bank(), []
    for path, grp in meta.groupby("path"):
        base = fix_length(load_audio(path))
        for r in grp.itertuples():
            rng = np.random.default_rng(zlib.crc32(f"{r.file}|{r.variant}|{C.SEED}".encode()))
            w = analyzer.timeline(apply_variant(base, C.SAMPLE_RATE, r.variant, rng, bank)).iloc[0]
            rows.append({"variant": r.variant, "silent": bool(w.silent), "stress": w.stress_prob, **threat_columns(w),
                         # Alarmın aradığı durum: öfke/korku veya güçlü yoğunlukta orta riskli duygu
                         "should_alarm": r.threat_idx == 2 or (r.threat_idx == 1 and r.intensity_idx == 1)})
    return pd.DataFrame(rows)


def long_recordings(actors: list[int]):
    """Her aktörün 60 konuşma kaydı karıştırılıp 7'şerli, aralarında 0.3-1.0 sn sessizlik olan kayıtlara birleştirilir.

    Döndürür: (aktör, kayıt no, ses, [(başlangıç, bitiş, tehdit, yoğunluk)]).
    """
    from .prepare_data import find_files
    df = find_files(C.DATA_SPEECH, include_song=False)
    sr = C.SAMPLE_RATE
    for actor in actors:
        a = df[df.actor == actor].sample(frac=1, random_state=actor).reset_index(drop=True)
        for k in range(0, len(a), 7):
            rng = np.random.default_rng(actor * 100 + k)
            parts, truth, t = [], [], 0.0
            for r in a.iloc[k:k + 7].itertuples():
                y = load_audio(r.path)
                gap = np.zeros(int(rng.uniform(0.3, 1.0) * sr), np.float32)
                truth.append((t, t + len(y) / sr, C.EMOTION_TO_THREAT[r.emotion], int(r.intensity_id) - 1))
                parts += [y, gap]
                t += (len(y) + len(gap)) / sr
            yield actor, k // 7, np.concatenate(parts), truth


def long_window_probs(analyzer: ForensicAnalyzer, actors: list[int]) -> pd.DataFrame:
    """Uzun kayıtlardaki her konuşma penceresi; gerçek etiket, pencerenin en az yarısını kaplayan cümlenindir."""
    bank, rows = load_noise_bank(), []
    for actor, rec, audio, truth in long_recordings(actors):
        for variant in C.VARIANTS:
            rng = np.random.default_rng(zlib.crc32(f"{actor}|{rec}|{variant}|{C.SEED}".encode()))
            tl = analyzer.timeline(apply_variant(audio, C.SAMPLE_RATE, variant, rng, bank))
            for _, w in tl.iterrows():
                ov = [max(0.0, min(w.end_sec, e) - max(w.start_sec, s)) for s, e, _, _ in truth]
                j = int(np.argmax(ov))
                if w.silent or ov[j] < 0.5 * (w.end_sec - w.start_sec):
                    continue
                _, _, threat, inten = truth[j]
                rows.append({"variant": variant, "silent": False, "stress": w.stress_prob, **threat_columns(w),
                             "threat_true": threat, "threat_pred": C.THREAT_LEVELS.index(w.threat),
                             "should_alarm": threat == 2 or (threat == 1 and inten == 1)})
    return pd.DataFrame(rows)


def threat_columns(w) -> dict:
    t = np.zeros(3)
    if not w.silent:
        for n in C.EMOTION_NAMES:
            t[C.EMOTION_TO_THREAT[n]] += w[f"p_{n}"]
    return {"t0": t[0], "t1": t[1], "t2": t[2]}


def alarm_rates(df: pd.DataFrame, critical: float, stress: float) -> dict:
    t = df[["t0", "t1", "t2"]].to_numpy()
    s = df["stress"].fillna(0.0).to_numpy()
    alarm = ~df["silent"].to_numpy() & ((t[:, 2] >= critical) | ((t.argmax(1) >= 1) & (s >= stress)))
    y = df["should_alarm"].to_numpy(dtype=bool)
    return {"catch_rate": round(float(alarm[y].mean()), 3), "false_alarm_rate": round(float(alarm[~y].mean()), 3),
            "n_positive": int(y.sum()), "n_negative": int((~y).sum())}


def select_thresholds(*dfs: pd.DataFrame) -> tuple[float, float]:
    """Her kümede yanlış alarm sınırını aşmayan çiftler içinde ortalama yakalaması en yüksek olanı seçer;
    eşitlikte en yüksek yanlış alarmı en düşük olanı."""
    best = None
    for c in CRITICAL_GRID:
        for s in STRESS_GRID:
            rs = [alarm_rates(df, c, s) for df in dfs]
            worst_fa = max(r["false_alarm_rate"] for r in rs)
            key = (float(np.mean([r["catch_rate"] for r in rs])), -worst_fa)
            if worst_fa <= C.ALARM_MAX_FALSE_ALARM and (best is None or key > best[0]):
                best = (key, float(c), float(s))
    if best is None:
        raise RuntimeError("Yanlış alarm sınırını sağlayan eşik yok.")
    return best[1], best[2]


def calibrate(ckpt_path: Path = C.MODELS_DIR / "best_model.pt", reports_dir: Path = C.REPORTS_DIR) -> dict:
    analyzer = ForensicAnalyzer(ckpt_path)
    val, test = long_window_probs(analyzer, C.VAL_ACTORS), long_window_probs(analyzer, C.TEST_ACTORS)
    clip_val, clip_test = window_probs(analyzer, "val"), window_probs(analyzer, "test")   # tek cümlelik kısa kayıtlar
    critical, stress = select_thresholds(val, clip_val)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    torch.save({**ckpt, "alarm_critical_threshold": critical, "alarm_stress_threshold": stress}, ckpt_path)

    acc = lambda df: round(float((df.threat_true == df.threat_pred).mean()), 3)
    out = {"model_sha256": compute_hashes(ckpt_path)["sha256"], "critical_threshold": critical, "stress_threshold": stress,
           "max_false_alarm_on_val": C.ALARM_MAX_FALSE_ALARM,
           "selection": "doğrulamada hem kısa kayıtta hem uzun kayıtta (7 cümle, bölüm ortalaması ±%d pencere) yanlış alarm <= sınır"
                        % C.SMOOTH_WINDOWS,
           "val": alarm_rates(val, critical, stress), "val_short_clips": alarm_rates(clip_val, critical, stress),
           "test": alarm_rates(test, critical, stress),
           "test_by_condition": {v: alarm_rates(g, critical, stress) for v, g in test.groupby("variant")},
           "test_threat_acc_long": acc(test),
           "test_threat_acc_long_by_condition": {v: acc(g) for v, g in test.groupby("variant")},
           "test_short_clips": alarm_rates(clip_test, critical, stress),
           "test_speech_rejected": round(float(clip_test.silent.mean()), 4)}
    mp = reports_dir / "metrics.json"
    metrics = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {}
    metrics["alarm"] = out
    mp.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False), flush=True)
    return out


if __name__ == "__main__":
    calibrate()
