"""Hibrit Çok Görevli Ağ: ECAPA-TDNN (3-Kanallı Mel+Δ+Δ², Çok Ölçekli SE-Res1D, ASP) + Prosodik MLP."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from . import config as C


class SE1DBlock(nn.Module):
    """1B Squeeze-and-Excitation kanal dikkat bloğu."""
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        mid = max(channels // reduction, 16)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid),
            nn.GELU(),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(x.mean(dim=-1)).unsqueeze(-1)
        return x * w


class SERes1DBlock(nn.Module):
    """Genişletilmiş (dilated) 1B Residual + SE bloğu (ECAPA-TDNN stili, CPU MKL hızlandırmalı)."""
    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.1):
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, 1, bias=False),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation, bias=False),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Conv1d(channels, channels, 1, bias=False),
            nn.BatchNorm1d(channels),
        )
        self.se = SE1DBlock(channels)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.act(x + self.se(self.net(x))))


class AttentiveStatsPool(nn.Module):
    """Zaman ekseninde dikkat ağırlıklı ortalama ve standart sapma havuzlaması (ASP)."""
    def __init__(self, channels: int, bottleneck: int = 64):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Conv1d(channels, bottleneck, 1),
            nn.Tanh(),
            nn.Conv1d(bottleneck, channels, 1),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        alpha = torch.softmax(self.attn(h), dim=-1)
        mean = torch.sum(alpha * h, dim=-1)
        var = torch.sum(alpha * (h - mean.unsqueeze(-1)) ** 2, dim=-1).clamp_min(1e-6)
        return torch.cat([mean, torch.sqrt(var)], dim=1)


def _stack_mel_deltas(x: torch.Tensor) -> torch.Tensor:
    """(B, 1, F, T) spektrogramından (B, 3*F, T) [statik, Δ, Δ²] frekans-kanal dizisi üretir."""
    s = x.squeeze(1)   # (B, F, T)
    ds = F.pad(s[..., 2:] - s[..., :-2], (1, 1), mode="replicate")
    dds = F.pad(ds[..., 2:] - ds[..., :-2], (1, 1), mode="replicate")
    return torch.cat([s, ds, dds], dim=1)


class ForensicAudioNet(nn.Module):
    def __init__(
        self,
        n_emotions: int = len(C.EMOTION_NAMES),
        n_intensity: int = 2,
        aux_dim: int = C.PROSODIC_DIM,
    ):
        super().__init__()
        self.aux_dim = aux_dim
        in_ch = C.N_MELS * 3   # 64 Mel * 3 (statik + Δ + Δ²) = 192
        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, 192, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(192),
            nn.GELU(),
            nn.AvgPool1d(kernel_size=2, stride=2),
        )
        self.block1 = SERes1DBlock(192, kernel_size=3, dilation=1, dropout=0.10)
        self.block2 = SERes1DBlock(192, kernel_size=3, dilation=2, dropout=0.12)
        self.block3 = SERes1DBlock(192, kernel_size=3, dilation=3, dropout=0.15)
        self.mfa = nn.Sequential(
            nn.Conv1d(192 * 3, 256, kernel_size=1, bias=False),
            nn.BatchNorm1d(256),
            nn.GELU(),
        )
        self.temp_pool = AttentiveStatsPool(256, bottleneck=64)  # -> 512

        self.aux_net = nn.Sequential(
            nn.Linear(aux_dim, 192),
            nn.BatchNorm1d(192),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(192, 192),
            nn.BatchNorm1d(192),
            nn.GELU(),
        )

        self.shared = nn.Sequential(
            nn.Linear(512 + 192, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(0.30),
        )
        self.emotion_head = nn.Linear(256, n_emotions)     # Senaryo A
        self.intensity_head = nn.Linear(256, n_intensity)  # Senaryo B

    def forward(self, x: torch.Tensor, aux: torch.Tensor | None = None):
        s = self.stem(_stack_mel_deltas(x))
        h1 = self.block1(s)
        h2 = self.block2(h1)
        h3 = self.block3(h2)
        mfa = self.mfa(torch.cat([h1, h2, h3], dim=1))
        spec_emb = self.temp_pool(mfa)

        if aux is None:
            aux = torch.zeros((x.size(0), self.aux_dim), dtype=x.dtype, device=x.device)
        aux_emb = self.aux_net(aux)

        z = self.shared(torch.cat([spec_emb, aux_emb], dim=1))
        return self.emotion_head(z), self.intensity_head(z)


class StressSpecialistNet(nn.Module):
    """Saf konuşma verisi ve gerçek akustik enerji spektrogramı ile eğitilen Senaryo B uzman ağı."""
    def __init__(self, aux_dim: int = C.PROSODIC_DIM, n_intensity: int = 2):
        super().__init__()
        self.aux_dim = aux_dim
        in_ch = C.N_MELS * 4   # statik + enerji-ölçekli Mel + Δ + Δ² = 256
        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, 128, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.AvgPool1d(kernel_size=2, stride=2),
        )
        self.block1 = SERes1DBlock(128, kernel_size=3, dilation=1, dropout=0.12)
        self.block2 = SERes1DBlock(128, kernel_size=3, dilation=2, dropout=0.15)
        self.block3 = SERes1DBlock(128, kernel_size=3, dilation=3, dropout=0.18)
        self.mfa = nn.Sequential(
            nn.Conv1d(128 * 3, 192, kernel_size=1, bias=False),
            nn.BatchNorm1d(192),
            nn.GELU(),
        )
        self.temp_pool = AttentiveStatsPool(192, bottleneck=48)  # -> 384
        self.aux_net = nn.Sequential(
            nn.Linear(aux_dim, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(128, 96),
            nn.BatchNorm1d(96),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(384 + 96, 160),
            nn.BatchNorm1d(160),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(160, n_intensity),
        )

    def forward(self, x: torch.Tensor, aux_speech_norm: torch.Tensor) -> torch.Tensor:
        # aux_speech_norm[:, 0..1] normalize edilmiş ham RMS ve Peak dB içerir
        s = x.squeeze(1)
        level = aux_speech_norm[:, 0:1].unsqueeze(-1)   # (B, 1, 1) konuşma ses şiddeti ofseti
        s_energy = s * 0.5 + level
        ds = F.pad(s[..., 2:] - s[..., :-2], (1, 1), mode="replicate")
        dds = F.pad(ds[..., 2:] - ds[..., :-2], (1, 1), mode="replicate")
        feat = torch.cat([s, s_energy, ds, dds], dim=1)

        h0 = self.stem(feat)
        h1 = self.block1(h0)
        h2 = self.block2(h1)
        h3 = self.block3(h2)
        spec_emb = self.temp_pool(self.mfa(torch.cat([h1, h2, h3], dim=1)))
        aux_emb = self.aux_net(aux_speech_norm)
        return self.head(torch.cat([spec_emb, aux_emb], dim=1))


def calibrate_intensity_probs(emotion_probs: torch.Tensor, intensity_probs: torch.Tensor) -> torch.Tensor:
    """Nötr (neutral, indeks 0) konuşmada yüksek stres bulunmadığı bilgisini olasılıksal olarak uygular."""
    p_strong = intensity_probs[:, 1] * (1.0 - emotion_probs[:, 0])
    return torch.stack([1.0 - p_strong, p_strong], dim=1)


def threat_matrix() -> torch.Tensor:
    """(8, 3) eşleme matrisi: P(tehdit) = P(duygu) @ M."""
    m = torch.zeros(len(C.EMOTION_NAMES), len(C.THREAT_LEVELS))
    for i, e in enumerate(C.EMOTION_NAMES):
        m[i, C.EMOTION_TO_THREAT[e]] = 1.0
    return m


def threat_probs(emotion_probs: torch.Tensor) -> torch.Tensor:
    return emotion_probs @ threat_matrix().to(emotion_probs.device)
