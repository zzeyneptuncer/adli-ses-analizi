"""Gerçek veri olmadan boru hattını sınamak için RAVDESS adlandırmalı sentetik sesler üretir.
Kullanım: python tests/make_synthetic_ravdess.py <hedef_klasör>
"""
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

out = Path(sys.argv[1])
sr = 16000
rng = np.random.default_rng(0)
for actor in range(1, 25):
    d = out / f"Actor_{actor:02d}"
    d.mkdir(parents=True, exist_ok=True)
    for emo in range(1, 9):
        for inten in ([1] if emo == 1 else [1, 2]):
            for stmt in (1, 2):
                t = np.arange(int(sr * 3.5)) / sr
                f0 = 120 + 25 * emo + (60 if actor % 2 == 0 else 0)
                amp = 0.2 * inten
                y = amp * np.sin(2 * np.pi * f0 * t * (1 + 0.05 * inten * np.sin(2 * np.pi * 3 * t)))
                y[: int(0.4 * sr)] = 0
                y += 0.005 * rng.standard_normal(len(t))
                sf.write(d / f"03-01-{emo:02d}-{inten:02d}-{stmt:02d}-01-{actor:02d}.wav", y.astype(np.float32), sr)
print("ok")
