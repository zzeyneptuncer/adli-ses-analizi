"""Görüntü Kanalı Derin Öğrenme Mimarisi (Kaş/Dudak Landmark'sız):
MobileNetV3-Small Uzamsal Kodlayıcı + Çift Yönlü GRU (BiGRU) + Zamansal Dikkat Havuzlama (ASP).
"""
from __future__ import annotations

import threading
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
import torchvision.models as M

from . import config as C
from .model import AttentiveStatsPool, calibrate_intensity_probs

N_VIDEO_FRAMES = 8
SPATIAL_DIM = 576
MOTION_DIM = 4
VIDEO_FEAT_DIM = SPATIAL_DIM + MOTION_DIM   # 580

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


_TLS = threading.local()


def _get_face_cascade():
    """Yüz bulucuyu döndürür; OpenCV 5'te CascadeClassifier olmadığı için None döner ve yüz aranamaz.

    XML bellekten verilir: OpenCV, Windows'ta Türkçe karakterli yollardaki (ör. Masaüstü) dosyayı açamaz.
    """
    if not hasattr(_TLS, "cascade"):
        _TLS.cascade = None
        xml_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        if hasattr(cv2, "CascadeClassifier") and xml_path.exists():
            storage = cv2.FileStorage(xml_path.read_text(encoding="utf-8"), cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
            cascade = cv2.CascadeClassifier()
            if cascade.read(storage.getFirstTopLevelNode()) and not cascade.empty():
                _TLS.cascade = cascade
    return _TLS.cascade


class EvidenceNotAnalyzable(ValueError):
    """Delilde incelenecek yüz veya konuşma bulunamadı; tahmin üretmek yanıltıcı olur."""


def extract_face_frames(video_path: str | Path, n_frames: int = N_VIDEO_FRAMES,
                        size: int = 224, require_face: bool = False,
                        crop_mode: str = "face") -> tuple[np.ndarray, np.ndarray]:
    """Videodan aktif konuşma aralığında (%12-%88) n_frames adet yüz kutusu karesi (RGB) ve mikro-hareket çıkarır.
    Not: Kaş, göz veya dudak landmark koordinatı KULLANILMAZ; yalnızca bütün yüz kutusu (bounding-box) kesilir.
    `crop_mode="center"` görüntünün ortasını keser; model hangi kesimle eğitildiyse o kullanılmalıdır.
    Yüz bulucu yoksa da orta kesim uygulanır. `require_face` verilirse, yüz bulucu varken hiçbir karede yüz çıkmazsa EvidenceNotAnalyzable yükseltir (aksi halde orta kesim kullanılır).
    """
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        raise RuntimeError(f"Video okunamadı: {video_path}")

    lo = int(total * 0.12)
    hi = max(lo + 1, int(total * 0.88))
    indices = np.linspace(lo, hi - 1, n_frames).astype(int)

    raw_bgr = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok or frame is None:
            if raw_bgr:
                frame = raw_bgr[-1].copy()
            else:
                frame = np.zeros((size, size, 3), dtype=np.uint8)
        raw_bgr.append(frame)
    cap.release()

    # Önce orta karede, bulunamazsa ona en yakın karelerde tek bir yüz kutusu ara (landmark yok!)
    mid_i = len(raw_bgr) // 2
    H, W = raw_bgr[mid_i].shape[:2]
    cascade = _get_face_cascade()
    box = None
    for k in sorted(range(len(raw_bgr)), key=lambda i: abs(i - mid_i)) if cascade is not None else []:
        gray = cv2.cvtColor(raw_bgr[k], cv2.COLOR_BGR2GRAY)
        faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
        if len(faces) > 0:
            # En büyük yüz kutusunu seç
            x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
            pad = int(0.14 * max(w, h))
            x0 = max(0, x - pad); y0 = max(0, y - pad)
            x1 = min(W, x + w + pad); y1 = min(H, y + h + pad)
            box = (x0, y0, x1, y1)
            break

    if box is None and require_face and cascade is not None:
        raise EvidenceNotAnalyzable("Videoda yüz bulunamadı; görüntü ve maskeleme analizi yapılmadı.")
    if box is None or crop_mode == "center":
        # Merkez portre kesimi (yedek)
        side = int(min(H, W) * 0.72)
        cx, cy = W // 2, int(H * 0.46)
        x0 = max(0, cx - side // 2); y0 = max(0, cy - side // 2)
        box = (x0, y0, min(W, x0 + side), min(H, y0 + side))

    x0, y0, x1, y1 = box
    rgb_crops = []
    for fr in raw_bgr:
        crop = fr[y0:y1, x0:x1]
        if crop.size == 0:
            crop = fr
        crop_resized = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)
        rgb_crops.append(cv2.cvtColor(crop_resized, cv2.COLOR_BGR2RGB))

    frames_rgb = np.stack(rgb_crops, axis=0)   # (T, 224, 224, 3) uint8

    # Kareler arası bütünsel optik mikro-hareket enerjisi (landmark'sız piksel farkı istatistikleri)
    # Hareket ölçüleri her zaman 224 pikselde hesaplanır; kare boyutu yalnızca kodlayıcıya göre değişir
    small = frames_rgb if size == 224 else np.stack([cv2.cvtColor(cv2.resize(
        fr[y0:y1, x0:x1] if fr[y0:y1, x0:x1].size else fr, (224, 224), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB) for fr in raw_bgr])
    grays = small.mean(axis=-1).astype(np.float32) / 255.0   # (T, H, W)
    diffs = np.zeros_like(grays)
    diffs[1:] = np.abs(grays[1:] - grays[:-1])
    diffs[0] = diffs[1] if n_frames > 1 else 0.0
    motion = np.stack([
        diffs.mean(axis=(1, 2)),
        diffs.std(axis=(1, 2)),
        np.percentile(diffs.reshape(n_frames, -1), 95, axis=1),
        (grays - grays.mean(axis=0, keepdims=True)).std(axis=(1, 2)),
    ], axis=1).astype(np.float32)   # (T, 4)

    return frames_rgb, motion


class VideoSpatialBackbone(nn.Module):
    """ImageNet ön eğitimli MobileNetV3-Small uzamsal kare kodlayıcı (576 boyut/kare)."""
    def __init__(self, weights_path: Path = C.MODELS_DIR / "mobilenet_v3_small_imagenet.pt"):
        super().__init__()
        base = M.mobilenet_v3_small(weights=None)
        if weights_path.exists():
            base.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
        else:
            base = M.mobilenet_v3_small(weights=M.MobileNet_V3_Small_Weights.DEFAULT)
        self.features = base.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def encode_rgb_frames(self, frames_rgb: np.ndarray, device: str = "cpu") -> np.ndarray:
        # frames_rgb: (T, 224, 224, 3) uint8
        x = frames_rgb.astype(np.float32) / 255.0
        x = np.transpose(x, (0, 3, 1, 2))
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        xt = torch.from_numpy(x).to(device)
        feat = self.pool(self.features(xt)).flatten(1)   # (T, 576)
        return feat.cpu().numpy().astype(np.float32)


class FaceEmotionBackbone:
    """Yüz ifadesi için hazır eğitilmiş EfficientNet-B2 kare kodlayıcı (1408 boyut/kare); ağırlıkları değiştirilmez.

    EmotiEffLib, enet_b2_8.onnx (github.com/sb-ai-lab/EmotiEffLib, Apache-2.0): VGGFace2 ve AffectNet ile eğitilmiştir.
    ONNX dosyası OpenCV ile çalıştırılır; bellekten okunur, çünkü OpenCV Türkçe karakterli yolu açamaz.
    """
    size, dim, layer = 260, 1408, "onnx_node!Flatten_633"

    def __init__(self, path: Path = C.FACE_ONNX_PATH):
        self.net = cv2.dnn.readNetFromONNX(np.fromfile(str(path), np.uint8))

    def encode_rgb_frames(self, frames_rgb: np.ndarray) -> np.ndarray:
        x = (frames_rgb.astype(np.float32).transpose(0, 3, 1, 2) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        out = []
        for k in range(len(x)):
            self.net.setInput(x[k:k + 1])
            out.append(self.net.forward(self.layer).reshape(-1).copy())
        return np.stack(out).astype(np.float32)


def default_face_model() -> Path:
    """Yüz ifadesi kodlayıcılı model kuruluysa o, değilse ilk (MobileNetV3) yüz modeli."""
    new, onnx = C.MODELS_DIR / C.FACE_EMOTION_PATH.name, C.MODELS_DIR / "emotieff" / C.FACE_ONNX_PATH.name
    return new if new.exists() and onnx.exists() else C.MODELS_DIR / "best_video_model.pt"


class FacePredictor:
    """Kayıt dosyasına göre doğru kare kodlayıcıyı ve BiGRU'ları yükler; birden çok BiGRU varsa olasılıkları ortalanır."""
    def __init__(self, ckpt_path: Path | None = None):
        ckpt_path = Path(ckpt_path or default_face_model())
        self.ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        new = self.ckpt.get("backbone") == "emotieff_b2"
        self.backbone = FaceEmotionBackbone(ckpt_path.parent / "emotieff" / C.FACE_ONNX_PATH.name) if new else VideoSpatialBackbone()
        self.size = self.backbone.size if new else 224
        self.name = "EfficientNet-B2 (yüz ifadesi) + BiGRU" if new else "MobileNetV3-Small + BiGRU"
        self.heads = []
        for h in self.ckpt.get("heads", [self.ckpt]):
            net = ForensicVideoNet(in_dim=h["mean"].shape[-1]).eval()
            net.load_state_dict(h["state_dict"])
            self.heads.append((net, h["mean"], h["std"]))

    def fusion_settings(self, wavlm: bool) -> tuple[float, float]:
        """(ses ağırlığı, uyuşmazlık eşiği): doğrulama aktörlerinde, kullanılan ses modeline göre seçilmiş değerler."""
        s = self.ckpt.get("fusion", {}).get("wavlm" if wavlm else "ilk", self.ckpt)
        return float(s.get("fusion_audio_weight", 0.45)), float(s.get("masking_threshold", C.MASKING_THRESHOLD))

    @torch.no_grad()
    def predict(self, video_path) -> dict:
        frames, motion = extract_face_frames(video_path, size=self.size, require_face=True,
                                             crop_mode=self.ckpt.get("crop_mode", "center"))
        seq = np.concatenate([self.backbone.encode_rgb_frames(frames), motion], axis=-1)
        pe = pi = alpha = 0.0
        for net, mean, std in self.heads:
            le, li, al = net.forward_with_attention(torch.from_numpy(((seq - mean) / std).astype(np.float32)).unsqueeze(0))
            p = torch.softmax(le, 1)
            pe, pi, alpha = pe + p, pi + calibrate_intensity_probs(p, torch.softmax(li, 1)), alpha + al
        n = len(self.heads)
        return {"pe": (pe / n)[0].numpy(), "stress": float((pi / n)[0, 1]), "attention": (alpha / n)[0].numpy(), "frames_rgb": frames}


class ForensicVideoNet(nn.Module):
    """Zamansal Görsel Ağ: Frame Projeksiyonu -> 2 Katmanlı BiGRU -> Zamansal Dikkat Havuzlama -> Çok Görevli Başlıklar."""
    def __init__(
        self,
        in_dim: int = VIDEO_FEAT_DIM,
        n_emotions: int = len(C.EMOTION_NAMES),
        n_intensity: int = 2,
    ):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.25),
        )
        self.gru = nn.GRU(
            input_size=256,
            hidden_size=128,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.20,
        )
        self.temp_pool = AttentiveStatsPool(256, bottleneck=64)   # -> 512
        self.shared = nn.Sequential(
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(0.35),
        )
        self.emotion_head = nn.Linear(256, n_emotions)
        self.intensity_head = nn.Linear(256, n_intensity)

    def forward_with_attention(self, seq: torch.Tensor):
        # seq: (B, T, D)
        h = self.proj(seq)
        out, _ = self.gru(h)             # (B, T, 256)
        out_t = out.transpose(1, 2)      # (B, 256, T)
        alpha = torch.softmax(self.temp_pool.attn(out_t), dim=-1).mean(dim=1)  # (B, T) kare önem ağırlığı
        pooled = self.temp_pool(out_t)   # (B, 512)
        z = self.shared(pooled)
        return self.emotion_head(z), self.intensity_head(z), alpha

    def forward(self, seq: torch.Tensor):
        le, li, _ = self.forward_with_attention(seq)
        return le, li
