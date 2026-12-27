"""WavLM (hazır eğitilmiş ses temeli) ile ses kaydını sayılara çevirir; temelin ağırlıkları eğitilmez.

Model dosyaları models/wavlm-base-plus/ altındadır (Microsoft, huggingface.co/microsoft/wavlm-base-plus).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import config as C
from .model import calibrate_intensity_probs

WAVLM_DIR = C.MODELS_DIR / "wavlm-base-plus"
N_LAYERS, DIM = 13, 768


class WavLMEncoder:
    def __init__(self, path: Path = WAVLM_DIR):
        from transformers import WavLMModel
        # Yalnızca yerel dosya okunur; ağırlık dosyası çalıştırılabilir içerik taşımayan kipte açılır
        self.net = WavLMModel.from_pretrained(str(path), local_files_only=True, weights_only=True).eval()
        for p in self.net.parameters():
            p.requires_grad_(False)

    @torch.inference_mode()
    def encode(self, waves: np.ndarray) -> np.ndarray:
        """(B, örnek) 16 kHz ses -> (B, 13 katman, 2*768): her katmanın zaman ortalaması ve standart sapması."""
        x = torch.from_numpy(np.asarray(waves, np.float32))
        x = x / (x.abs().amax(1, keepdim=True) + 1e-6) * 0.95      # kayıt seviyesinden bağımsız
        h = torch.stack(self.net(x, output_hidden_states=True).hidden_states, 1)   # (B, 13, T, 768)
        return torch.cat([h.mean(2), h.std(2)], -1).numpy().astype(np.float32)


class WavLMHead(nn.Module):
    """Katmanların öğrenilen ağırlıklı ortalaması + prosodik öznitelikler -> duygu ve yoğunluk."""
    def __init__(self, aux_dim: int = C.PROSODIC_DIM, hidden: int = 256, p: float = 0.4):
        super().__init__()
        self.layer_w = nn.Parameter(torch.zeros(N_LAYERS))
        self.wav = nn.Sequential(nn.Dropout(p), nn.Linear(2 * DIM, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.aux = nn.Sequential(nn.Linear(aux_dim, 64), nn.LayerNorm(64), nn.GELU())
        self.drop = nn.Dropout(p)
        self.emotion, self.intensity = nn.Linear(hidden + 64, len(C.EMOTION_NAMES)), nn.Linear(hidden + 64, 2)

    def forward(self, x: torch.Tensor, aux: torch.Tensor):
        h = torch.einsum("bld,l->bd", x, torch.softmax(self.layer_w, 0))
        z = self.drop(torch.cat([self.wav(h), self.aux(aux)], 1))
        return self.emotion(z), self.intensity(z)


class WavLMEnsemble:
    """Aynı bölmeyle, farklı başlangıçlarla eğitilmiş küçük sınıflandırıcıların olasılık ortalaması."""
    def __init__(self, ckpt: dict):
        self.heads = []
        for h in ckpt["heads"]:
            net = WavLMHead().eval()
            net.load_state_dict(h["state_dict"])
            self.heads.append((net, h["stats"]))
        self.aux_std = self.heads[0][1][3].squeeze(0).numpy()   # bütün başlıklar aynı eğitim kümesinin istatistiğini taşır

    @torch.no_grad()
    def predict(self, feats: np.ndarray, aux_raw: np.ndarray, level_db: float = 0.0):
        """feats (B, 13, 1536), ham prosodik öznitelik (B, D) -> duygu ve kalibre stres olasılıkları.

        level_db: kaydın seviyesi değişseydi karar değişir miydi diye yalnızca ilk üç seviye boyutu kaydırılır.
        """
        x, a = torch.from_numpy(np.asarray(feats, np.float32)), torch.from_numpy(np.asarray(aux_raw, np.float32)).clone()
        a[:, :3] += level_db
        pe_sum, pi_sum = 0.0, 0.0
        for net, (xm, xs, am, as_) in self.heads:
            le, li = net((x - xm) / xs, (a - am) / as_)
            pe = torch.softmax(le, 1)
            pe_sum, pi_sum = pe_sum + pe, pi_sum + calibrate_intensity_probs(pe, torch.softmax(li, 1))
        return pe_sum / len(self.heads), pi_sum / len(self.heads)
