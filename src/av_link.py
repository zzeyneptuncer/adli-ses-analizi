"""Ses-Yüz Bağ Modeli: bu ses gerçekten bu yüze ve bu ana mı ait?

Duygu etiketi kullanmaz. Yüzün alt yarısının hareketi ile sesin aynı anda eşleşmesini, aynı kişinin başka
kayıtlarından ve başka anlardan ayırmayı öğrenir. Dudak/kaş landmark'ı kullanılmaz; yüz kutusunun alt yarısı kesilir.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import config as C
from .features import log_mel
from .video_model import EvidenceNotAnalyzable, _get_face_cascade

FPS = 30                  # bütün videolar bu kare hızına getirilir
CROP = 48                 # yüzün alt yarısı (gri, CROP x CROP)
MEL_PER_FRAME = 4         # bir video karesine düşen 10 ms'lik ses çerçeveleri
EMB = 96
MAX_LAG = 15              # ±0.5 sn içinde kayma aranır
NEAR_LAG = 1              # ±1 kare (33 ms) eş zamanlı sayılır
FAR_LAG = 4               # karşılaştırma tabanı en az bu kadar uzaktaki anlardan alınır


# --- Öznitelikler ------------------------------------------------------------------------------------
def read_frames(path: str | Path, max_sec: float = 60.0) -> np.ndarray:
    """Videoyu FPS kare hızında gri kareler (T, H, W) olarak okur; yükseklik en fazla 360 pikseldir."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or FPS
    frames = []
    while len(frames) < max_sec * fps:
        ok, fr = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        s = 360.0 / g.shape[0]
        frames.append(cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1.0 else g)
    cap.release()
    if not frames:
        raise RuntimeError(f"Video okunamadı: {path}")
    n = int(len(frames) / fps * FPS)
    return np.stack([frames[min(len(frames) - 1, int(round(k / FPS * fps)))] for k in range(max(n, 1))])


def lower_face_crops(frames: np.ndarray, step: int = 10) -> np.ndarray:
    """Yüz kutusunu her `step` karede bir bulur, aralarını yumuşatarak doldurur ve yüzün alt yarısını keser."""
    cascade = _get_face_cascade()
    if cascade is None:
        raise RuntimeError("Yüz bulucu yok; requirements.txt içindeki OpenCV sürümünü kurun.")
    at, boxes = [], []
    for k in range(0, len(frames), step):
        faces = cascade.detectMultiScale(frames[k], scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        if len(faces):
            x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
            at.append(k); boxes.append((x + w / 2, y + h / 2, (w + h) / 2))
    if not boxes:
        raise EvidenceNotAnalyzable("Videoda yüz bulunamadı; ses-yüz bağı incelenmedi.")
    b = np.array(boxes, float)
    b = np.stack([np.median(b[max(0, i - 1): i + 2], 0) for i in range(len(b))])
    t = np.arange(len(frames))
    cx, cy, s = (np.interp(t, at, b[:, j]) for j in range(3))
    out = np.empty((len(frames), CROP, CROP), np.uint8)
    for k, fr in enumerate(frames):
        half = 0.36 * s[k]
        m = np.float32([[CROP / (2 * half), 0, CROP / 2 - cx[k] * CROP / (2 * half)],
                        [0, CROP / (2 * half), CROP / 2 - (cy[k] + 0.27 * s[k]) * CROP / (2 * half)]])
        out[k] = cv2.warpAffine(cv2.GaussianBlur(fr, (3, 3), 0), m, (CROP, CROP), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out


def audio_frames(y: np.ndarray, n_frames: int) -> tuple[np.ndarray, np.ndarray]:
    """Her video karesi için log-Mel (T, MEL_PER_FRAME*64) ve konuşma maskesi. Kayıt seviyesinden bağımsızdır."""
    mel = log_mel(y)                                         # (64, çerçeve)
    level = mel.max(0)
    peak = np.percentile(level, 98)
    mel = np.maximum(mel, peak - 70.0)
    mel = (mel - mel.mean()) / (mel.std() + 1e-5)
    base = np.round(np.arange(n_frames) * C.SAMPLE_RATE / C.HOP_LENGTH / FPS).astype(int)
    idx = np.clip(base[:, None] + np.arange(MEL_PER_FRAME) - 1, 0, mel.shape[1] - 1)
    inside = base < mel.shape[1]
    feat = mel.T[idx].reshape(n_frames, -1) * inside[:, None]
    return feat.astype(np.float32), (level[idx].max(1) > peak - 30.0) & inside


# --- Ağ ------------------------------------------------------------------------------------------------
class _TemporalBlock(nn.Module):
    def __init__(self, ch: int, k: int = 5, p: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(ch, ch, k, padding=k // 2), nn.BatchNorm1d(ch), nn.GELU(), nn.Dropout(p),
                                 nn.Conv1d(ch, ch, k, padding=k // 2), nn.BatchNorm1d(ch))

    def forward(self, x):
        return F.gelu(x + self.net(x))


class AVLinkNet(nn.Module):
    """İki kollu ağ: aynı ana ait yüz hareketi ve ses, ortak uzayda birbirine yakın vektörlere dönüşür."""
    def __init__(self, ch: int = 128):
        super().__init__()
        self.front = nn.Sequential(nn.Conv3d(1, 16, (5, 5, 5), stride=(1, 2, 2), padding=2), nn.BatchNorm3d(16), nn.GELU())
        self.spatial = nn.Sequential(
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.GELU(),
            nn.Conv2d(32, 48, 3, stride=2, padding=1), nn.BatchNorm2d(48), nn.GELU(),
            nn.Conv2d(48, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), nn.GELU(), nn.Flatten(),
            nn.Dropout(0.2), nn.Linear(64 * 9, ch))
        self.v_time = nn.Sequential(_TemporalBlock(ch), _TemporalBlock(ch), nn.Conv1d(ch, EMB, 1))
        self.a_time = nn.Sequential(nn.Dropout(0.1), nn.Conv1d(64 * MEL_PER_FRAME, ch, 3, padding=1), nn.BatchNorm1d(ch), nn.GELU(),
                                    _TemporalBlock(ch), _TemporalBlock(ch), nn.Conv1d(ch, EMB, 1))
        self.log_temp = nn.Parameter(torch.tensor(np.log(10.0), dtype=torch.float32))

    def encode_video(self, v: torch.Tensor) -> torch.Tensor:      # (B, T, 48, 48) -> (B, T, EMB)
        v = (v - v.mean((1, 2, 3), keepdim=True)) / (v.std((1, 2, 3), keepdim=True) + 1e-3)
        h = self.front(v.unsqueeze(1)).transpose(1, 2)             # (B, T, 16, 24, 24)
        b, t = h.shape[:2]
        h = self.spatial(h.flatten(0, 1)).view(b, t, -1).transpose(1, 2)
        return F.normalize(self.v_time(h).transpose(1, 2), dim=-1)

    def encode_audio(self, a: torch.Tensor) -> torch.Tensor:      # (B, T, 256) -> (B, T, EMB)
        return F.normalize(self.a_time(a.transpose(1, 2)).transpose(1, 2), dim=-1)


# --- Puanlama ------------------------------------------------------------------------------------------
def lag_similarity(ev: np.ndarray, ea: np.ndarray) -> np.ndarray:
    """(T, 2*MAX_LAG+1): t anındaki yüzün, t+gecikme anındaki sesle benzerliği. Kayıt dışı NaN'dır."""
    T = min(len(ev), len(ea))
    S = ev[:T] @ ea[:T].T
    out = np.full((T, 2 * MAX_LAG + 1), np.nan, np.float32)
    for j, lag in enumerate(range(-MAX_LAG, MAX_LAG + 1)):
        t = np.arange(max(0, -lag), min(T, T - lag))
        out[t, j] = S[t, t + lag]
    return out


def link_score(sim: np.ndarray, speech: np.ndarray) -> float:
    """Eş zamanlı benzerlik eksi uzak anların ortalaması; yalnızca konuşma karelerinde. Yüksek = ses ve yüz uyumlu."""
    lags = np.abs(np.arange(-MAX_LAG, MAX_LAG + 1))
    m = speech[:len(sim)]
    if m.sum() < 5:
        return float("nan")
    prof = np.nanmean(sim[m], 0)
    return float(prof[lags <= NEAR_LAG].max() - prof[lags >= FAR_LAG].mean())


def best_lag(sim: np.ndarray, speech: np.ndarray) -> int:
    """En yüksek ortalama benzerliği veren kayma (kare). Artı değer: ses görüntüden geç."""
    return int(np.nanargmax(np.nanmean(sim[speech[:len(sim)]], 0)) - MAX_LAG)


def link_timeline(sim: np.ndarray, speech: np.ndarray, win: int = 21) -> np.ndarray:
    """Her kare için çevresindeki `win` karelik (0.7 sn) bağ puanı; pencerede yeterli konuşma yoksa NaN."""
    lags = np.abs(np.arange(-MAX_LAG, MAX_LAG + 1))
    out = np.full(len(sim), np.nan, np.float32)
    for t in range(len(sim)):
        a, b = max(0, t - win // 2), t + win // 2 + 1
        m = speech[a:min(b, len(sim))]
        if m.sum() >= 8:
            prof = np.nanmean(sim[a:b][m], 0)
            out[t] = np.nanmax(prof[lags <= NEAR_LAG]) - np.nanmean(prof[lags >= FAR_LAG])
    return out


# --- Panel ---------------------------------------------------------------------------------------------
RAVDESS_WAV_LEAD = int(round(C.SAMPLE_RATE / FPS))   # RAVDESS'in ayrı ses dosyaları videodaki sesten 1 kare öndedir


@torch.no_grad()
def check_link(video_path, audio_path, ckpt_path: Path = C.AV_LINK_PATH, separate_ravdess_wav: bool = False) -> dict:
    """Sesin bu yüze ve bu ana ait olup olmadığını puanlar. Duygu ya da doğruluk hakkında bir şey söylemez."""
    from .features import load_audio
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    net = AVLinkNet().eval()
    net.load_state_dict(ck["state_dict"])
    crops = lower_face_crops(read_frames(video_path))
    y = load_audio(audio_path)
    if separate_ravdess_wav:
        y = np.pad(y, (RAVDESS_WAV_LEAD, 0))
    feat, speech = audio_frames(y, len(crops))
    ev = net.encode_video(torch.from_numpy(crops.astype(np.float32))[None])[0].numpy()
    ea = net.encode_audio(torch.from_numpy(feat)[None])[0].numpy()
    sim = lag_similarity(ev, ea)
    score = link_score(sim, speech)
    if not np.isfinite(score):
        raise EvidenceNotAnalyzable("Ses izinde ses-yüz bağını ölçmeye yetecek konuşma yok.")
    tl = link_timeline(sim, speech)
    weak = np.isfinite(tl) & (tl < ck["timeline_threshold"])
    return {"score": round(score, 3), "threshold": round(float(ck["threshold"]), 3), "linked": bool(score >= ck["threshold"]),
            "lag_sec": round(best_lag(sim, speech) / FPS, 3), "timeline": tl, "timeline_threshold": float(ck["timeline_threshold"]),
            "weak_seconds": round(float(weak.sum()) / FPS, 2), "duration_sec": round(len(crops) / FPS, 2), "fps": FPS}
