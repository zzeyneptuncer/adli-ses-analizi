"""Test kayıtlarını birleştirerek doğal dinamik aralıklı uzun "ifade / acil çağrı" simülasyonu üretir.

Kullanım:
    python -m src.make_demo --actor 22 --phone
Çıktı: data/demo/demo_ifade_actor22[_phone].wav + gerçek etiketler (CSV)
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import soundfile as sf

from . import config as C
from .augment import telephone_channel
from .features import load_audio, peak_normalize
from .prepare_data import find_files

# Sakin başlayıp krize doğru tırmanan senaryo: (duygu, yoğunluk 1/2)
SCENARIO = [("neutral", 1), ("calm", 1), ("sad", 1), ("surprised", 2), ("angry", 2), ("fearful", 2), ("calm", 1)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--actor", type=int, default=C.TEST_ACTORS[1])
    ap.add_argument("--phone", action="store_true", help="telefon hattı bozulması uygula")
    ap.add_argument("--gap", type=float, default=0.6, help="kayıtlar arası sessizlik (sn)")
    args = ap.parse_args()

    df = find_files(C.DATA_SPEECH, include_song=False)
    meta_csv = C.DATA_PROCESSED / "metadata.csv"
    test_files: set[str] = set()
    if meta_csv.exists():
        meta = pd.read_csv(meta_csv)
        test_files = set(meta[meta["split"] == "test"]["file"].unique())

    actor_df = df[df.actor == args.actor]
    if actor_df.empty:
        raise SystemExit(f"Aktör {args.actor} için kayıt bulunamadı.")

    sr, parts, truth, t = C.SAMPLE_RATE, [], [], 0.0
    gap = np.zeros(int(args.gap * sr), dtype=np.float32)
    for emotion, intensity in SCENARIO:
        # Öncelikle modelin eğitimde görmediği test kümesi kayıtlarını seç
        cand = actor_df[(actor_df.emotion == emotion) & (actor_df.intensity_id == intensity) & (actor_df.file.isin(test_files))]
        if cand.empty:
            cand = df[(df.emotion == emotion) & (df.intensity_id == intensity) & (df.file.isin(test_files))]
        if cand.empty:
            cand = actor_df[(actor_df.emotion == emotion) & (actor_df.intensity_id == intensity)]
        if cand.empty:
            continue
        r = cand.iloc[0]
        # Doğal ses şiddeti farkını (sakin fısıltı vs. panik bağırma) koru
        y = load_audio(r.path)
        truth.append({"start_sec": round(t, 2), "end_sec": round(t + len(y) / sr, 2), "file": r.file,
                      "actor": int(r.actor), "in_test_set": bool(r.file in test_files),
                      "emotion": C.EMOTION_TR[emotion], "intensity": C.INTENSITY_NAMES[intensity - 1],
                      "threat": C.THREAT_LEVELS[C.EMOTION_TO_THREAT[emotion]]})
        parts += [y, gap]; t += (len(y) + len(gap)) / sr

    audio = np.concatenate(parts)
    if np.max(np.abs(audio)) > 0.98:
        audio = peak_normalize(audio, peak=0.95)
    if args.phone:
        audio = telephone_channel(audio, sr, np.random.default_rng(C.SEED))
    C.DATA_DEMO.mkdir(parents=True, exist_ok=True)
    name = f"demo_ifade_actor{args.actor:02d}{'_phone' if args.phone else ''}"
    sf.write(C.DATA_DEMO / f"{name}.wav", audio, sr, subtype="PCM_16")
    pd.DataFrame(truth).to_csv(C.DATA_DEMO / f"{name}_gercek_etiketler.csv", index=False)
    print(f"{len(audio)/sr:.1f} sn -> {C.DATA_DEMO / (name + '.wav')}")


if __name__ == "__main__":
    main()
