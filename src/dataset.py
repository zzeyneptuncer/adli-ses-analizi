"""Önbelleğe alınmış spektrogram + prosodik vektörler için PyTorch Dataset (SpecAugment dahil)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from . import config as C


def load_split(path: Path) -> dict:
    with np.load(path) as d:
        return {k: d[k] for k in d.files}


def compute_norm_stats(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mel bandı başına ortalama/std (yalnızca eğitim verisinden)."""
    n, s, q = 0, 0.0, 0.0
    for i in range(0, len(X), 256):   # parça parça: tüm küme float32'ye çevrilirse bellek yetmeyebilir
        b = X[i:i + 256].astype(np.float64)
        s, q, n = s + b.sum(axis=(0, 2)), q + (b ** 2).sum(axis=(0, 2)), n + b.shape[0] * b.shape[2]
    mean = s / n                      # (n_mels,) -> (n_mels, 1)
    std = np.sqrt(np.maximum(q / n - mean ** 2, 0.0)) + 1e-5
    return mean[:, None].astype(np.float32), std[:, None].astype(np.float32)


def compute_aux_stats(aux: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Prosodik öznitelik vektörü başına ortalama/std (yalnızca eğitim verisinden)."""
    af = aux.astype(np.float32)
    mean = af.mean(axis=0)
    std = af.std(axis=0) + 1e-5
    return mean, std


class SpectrogramDataset(Dataset):
    def __init__(
        self,
        data: dict,
        mean: np.ndarray,
        std: np.ndarray,
        aux_mean: np.ndarray | None = None,
        aux_std: np.ndarray | None = None,
        train: bool = False,
        variants: list[int] | None = None,
        seed: int = 0,
    ):
        idx = np.arange(len(data["X"]))
        if variants is not None:
            idx = idx[np.isin(data["variant"], variants)]
        self.idx = idx
        self.data, self.mean, self.std, self.train = data, mean, std, train
        self.has_aux = "aux" in data and aux_mean is not None and aux_std is not None
        self.aux_mean = aux_mean
        self.aux_std = aux_std
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.idx)

    def _spec_augment(self, x: np.ndarray) -> np.ndarray:
        n_mels, T = x.shape
        x = np.roll(x, self.rng.integers(-18, 19), axis=1)     # küçük zaman kaydırma
        x = x + float(self.rng.normal(0.0, 0.08))              # hafif spektral seviye değişimi
        for _ in range(2):
            f = self.rng.integers(0, 7); f0 = self.rng.integers(0, n_mels - f + 1)
            x[f0:f0 + f, :] = 0.0
            t = self.rng.integers(0, 25); t0 = self.rng.integers(0, T - t + 1)
            x[:, t0:t0 + t] = 0.0
        return x

    def __getitem__(self, i):
        j = self.idx[i]
        x = (self.data["X"][j].astype(np.float32) - self.mean) / self.std
        if self.train:
            x = self._spec_augment(x)

        if self.has_aux:
            aux = (self.data["aux"][j].astype(np.float32) - self.aux_mean) / self.aux_std
            if self.train:
                # Mikrofon mesafesi / kazanç değişimlerine karşı hafif gürültü
                aux = aux + self.rng.normal(0.0, 0.04, size=aux.shape).astype(np.float32)
                aux[:3] += float(self.rng.normal(0.0, 0.20))
        else:
            aux = np.zeros(C.PROSODIC_DIM, dtype=np.float32)

        return (
            torch.from_numpy(x).unsqueeze(0),
            torch.from_numpy(aux),
            int(self.data["emotion"][j]),
            int(self.data["intensity"][j]),
        )
