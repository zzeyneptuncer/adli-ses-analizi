"""Gerçek adli ses koşullarının simülasyonu: ortam gürültüsü ve telefon hattı."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import signal

from . import config as C


def colored_noise(n: int, rng: np.random.Generator, kind: str = "white") -> np.ndarray:
    """Beyaz / pembe (1/f) / kahverengi (1/f^2) gürültü üretir."""
    white = rng.standard_normal(n)
    if kind == "white":
        return white
    spec = np.fft.rfft(white)
    f = np.arange(len(spec), dtype=np.float64)
    f[0] = 1.0
    spec /= np.sqrt(f) if kind == "pink" else f
    out = np.fft.irfft(spec, n)
    return out / (np.std(out) + 1e-12)


def add_noise(y: np.ndarray, snr_db: float, rng: np.random.Generator,
              noise: np.ndarray | None = None) -> np.ndarray:
    """Sinyale belirtilen SNR (dB) seviyesinde gürültü ekler."""
    if noise is None:
        noise = colored_noise(len(y), rng, rng.choice(["white", "pink", "brown"]))
    elif len(noise) < len(y):
        noise = np.tile(noise, int(np.ceil(len(y) / len(noise))))
    if len(noise) > len(y):
        start = rng.integers(0, len(noise) - len(y) + 1)
        noise = noise[start:start + len(y)]
    p_sig = np.mean(y ** 2) + 1e-12
    p_noise = np.mean(noise ** 2) + 1e-12
    scale = np.sqrt(p_sig / (p_noise * 10 ** (snr_db / 10)))
    return (y + scale * noise).astype(np.float32)


def _mu_law_quantize(y: np.ndarray, mu: int = 255) -> np.ndarray:
    """G.711 benzeri 8-bit mu-law sıkıştırma/açma (telefon kodlaması)."""
    y = np.clip(y, -1.0, 1.0)
    c = np.sign(y) * np.log1p(mu * np.abs(y)) / np.log1p(mu)
    q = np.round((c + 1) / 2 * mu) / mu * 2 - 1
    return np.sign(q) * ((1 + mu) ** np.abs(q) - 1) / mu


def telephone_channel(y: np.ndarray, sr: int, rng: np.random.Generator) -> np.ndarray:
    """300-3400 Hz bant sınırlama + 8 kHz örnekleme + mu-law + hafif hat gürültüsü."""
    sos = signal.butter(4, C.PHONE_BAND, btype="bandpass", fs=sr, output="sos")
    out = signal.sosfiltfilt(sos, y)
    if sr == 16000:
        out = signal.resample_poly(signal.resample_poly(out, 1, 2), 2, 1)[: len(y)]
    peak = np.max(np.abs(out)) + 1e-9
    out = _mu_law_quantize(out / peak * 0.9) * peak / 0.9
    return add_noise(out.astype(np.float32), float(rng.uniform(15, 25)), rng)


def load_noise_bank(directory: Path = C.DATA_NOISE, sr: int = C.SAMPLE_RATE) -> list[np.ndarray]:
    """data/noise içindeki gerçek gürültü kayıtlarını (varsa) yükler."""
    import librosa
    if not directory.exists():
        return []
    return [librosa.load(str(p), sr=sr, mono=True)[0] for p in sorted(directory.glob("*.wav"))]


def apply_variant(y: np.ndarray, sr: int, variant: str, rng: np.random.Generator,
                  noise_bank: list[np.ndarray] | None = None) -> np.ndarray:
    if variant == "clean":
        return y
    if variant == "noisy":
        noise = noise_bank[rng.integers(len(noise_bank))] if noise_bank else None
        return add_noise(y, float(rng.uniform(*C.NOISE_SNR_RANGE)), rng, noise)
    if variant == "phone":
        return telephone_channel(y, sr, rng)
    raise ValueError(f"Bilinmeyen varyant: {variant}")
