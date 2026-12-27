"""Çok kipli (ses + görüntü) karar birleştirme, yüz-ses duygu uyuşmazlığı ve ses-yüz bağı.

Uyuşmazlık, yüzden ve sesten okunan duyguların birbirini tutmadığını gösterir. Bunun nedeni gizleme olabileceği
gibi, bastırılmış ifade, kültürel fark, kamera açısı, kötü ses ya da modelin hatası da olabilir. Bu modül yalan
veya gizleme tespiti yapmaz; uzmana yeniden izlenmesi gereken kayıtları gösterir.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from . import config as C
from .model import calibrate_intensity_probs, threat_probs


def _js_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-8) -> float:
    """İki olasılık dağılımı arasındaki normalize Jensen-Shannon uzaklığı [0, 1]."""
    p = np.clip(p, eps, 1.0); p = p / p.sum()
    q = np.clip(q, eps, 1.0); q = q / q.sum()
    m = 0.5 * (p + q)
    kl_pm = float(np.sum(p * np.log2(p / m)))
    kl_qm = float(np.sum(q * np.log2(q / m)))
    return float(np.clip(0.5 * (kl_pm + kl_qm), 0.0, 1.0))


def fuse_and_detect_masking(
    audio_emo_probs: np.ndarray,
    audio_stress_prob: float,
    video_emo_probs: np.ndarray,
    video_stress_prob: float,
    vsa_metrics: dict | None = None,
    audio_weight: float = 0.45,
    masking_threshold: float = C.MASKING_THRESHOLD,
) -> dict:
    """Ses ve görüntü olasılıklarını birleştirir; yüz ile ses arasındaki duygu uyuşmazlığı puanını üretir.

    Alan adları (masking_*) eski raporlarla uyum için korunmuştur; puan bir gizleme kanıtı değildir.
    """
    w_a = float(np.clip(audio_weight, 0.0, 1.0))
    w_v = 1.0 - w_a

    # 1) Uyumlu Çok Kipli Füzyon (Multimodal Late Fusion)
    fused_emo = w_a * audio_emo_probs + w_v * video_emo_probs
    fused_emo = fused_emo / (fused_emo.sum() + 1e-9)
    fused_threat = (torch.from_numpy(fused_emo.astype(np.float32)).unsqueeze(0)
                    @ torch.tensor([[1.0 if C.EMOTION_TO_THREAT[e] == t else 0.0 for t in range(3)]
                                    for e in C.EMOTION_NAMES])).squeeze(0).numpy()

    raw_stress = w_a * float(audio_stress_prob) + w_v * float(video_stress_prob)
    cal_stress = float(
        calibrate_intensity_probs(
            torch.from_numpy(fused_emo.astype(np.float32)).unsqueeze(0),
            torch.tensor([[1.0 - raw_stress, raw_stress]], dtype=torch.float32),
        )[0, 1].item()
    )

    # 2) Kanal Bazlı Tehdit Dağılımları [Düşük, Orta, Kritik]
    t_mat = np.array([[1.0 if C.EMOTION_TO_THREAT[e] == t else 0.0 for t in range(3)]
                      for e in C.EMOTION_NAMES], dtype=np.float32)
    t_aud = audio_emo_probs @ t_mat
    t_vid = video_emo_probs @ t_mat

    # 3) Duygu Maskeleme / Çelişki (Cross-Modal Incongruence & Acoustic Leakage) Analizi
    jsd_emo = _js_divergence(audio_emo_probs, video_emo_probs)
    jsd_threat = _js_divergence(t_aud, t_vid)

    # Asimetrik Sızıntı 1: Yüzde Sakin/Nötr/Mutlu maske varken seste Kritik/Orta tehdit + yüksek stres/titreme
    vsa_boost = 0.0
    if vsa_metrics is not None:
        vsa_boost = 0.12 * float(np.clip((vsa_metrics.get("vsa_polygraph_score") or 0.0) / 100.0, 0.0, 1.0))
    facial_mask_acoustic_leak = float(t_vid[0]) * float(0.65 * t_aud[2] + 0.35 * audio_stress_prob + vsa_boost)

    # Asimetrik Sızıntı 2: Seste kontrollü/düşük riskli ton varken yüzde Korku/Öfke sızıntısı
    vocal_mask_visual_leak = float(t_aud[0]) * float(0.65 * t_vid[2] + 0.35 * video_stress_prob)

    stress_gap = abs(float(audio_stress_prob) - float(video_stress_prob))
    masking_score = float(np.clip(
        0.38 * jsd_threat + 0.22 * jsd_emo + 0.25 * max(facial_mask_acoustic_leak, vocal_mask_visual_leak) * 1.6
        + 0.15 * stress_gap,
        0.0, 1.0
    ))

    if masking_score >= masking_threshold:
        if facial_mask_acoustic_leak >= vocal_mask_visual_leak:
            masking_type = "⚠️ Yüz-ses duygu uyuşmazlığı: yüz sakin görünürken seste stres/tehdit var"
        else:
            masking_type = "⚠️ Yüz-ses duygu uyuşmazlığı: ses sakin iken yüzde korku/öfke ifadesi var"
        masking_alert = True
    elif masking_score >= masking_threshold * 2.0 / 3.0:
        masking_type = "🔶 Kısmi yüz-ses uyuşmazlığı (uzman incelemesi önerilir)"
        masking_alert = False
    else:
        masking_type = "✅ Yüz ve ses aynı duyguyu gösteriyor"
        masking_alert = False

    e_idx = int(np.argmax(fused_emo))
    t_idx = int(np.argmax(fused_threat))
    a_e_idx = int(np.argmax(audio_emo_probs))
    v_e_idx = int(np.argmax(video_emo_probs))

    return {
        "fused_emotion": C.EMOTION_TR[C.EMOTION_NAMES[e_idx]],
        "fused_emotion_conf": round(float(fused_emo[e_idx]), 3),
        "fused_threat": C.THREAT_LEVELS[t_idx],
        "fused_threat_conf": round(float(fused_threat[t_idx]), 3),
        "fused_stress_prob": round(cal_stress, 3),
        "audio_emotion": C.EMOTION_TR[C.EMOTION_NAMES[a_e_idx]],
        "audio_threat": C.THREAT_LEVELS[int(np.argmax(t_aud))],
        "audio_stress_prob": round(float(audio_stress_prob), 3),
        "video_emotion": C.EMOTION_TR[C.EMOTION_NAMES[v_e_idx]],
        "video_threat": C.THREAT_LEVELS[int(np.argmax(t_vid))],
        "video_stress_prob": round(float(video_stress_prob), 3),
        "jsd_emotion": round(jsd_emo, 3),
        "jsd_threat": round(jsd_threat, 3),
        "masking_score": round(masking_score, 3),
        "masking_threshold": round(float(masking_threshold), 3),
        "masking_alert": masking_alert,
        "masking_diagnosis": masking_type,
        "fused_emo_probs": fused_emo,
    }


@lru_cache(maxsize=2)
def _face_predictor(path: str):
    from .video_model import FacePredictor
    return FacePredictor(Path(path))


@torch.no_grad()
def analyze_multimodal_pair(
    audio_path,
    video_path,
    audio_ckpt_path=None,
    video_ckpt_path=None,
    separate_ravdess_wav: bool = False,
    analyzer=None,
) -> dict:
    """Ses + video çiftinde birleştirme, yüz-ses duygu uyuşmazlığı ve ses-yüz bağı.

    separate_ravdess_wav: ses, videonun kendi ses izi değil de RAVDESS'in ayrı ses dosyasıysa True (1 kare kayma düzeltilir).
    """
    from .analyze import ForensicAnalyzer
    from .features import load_audio
    from .polygraph import extract_vsa_features
    from .video_model import EvidenceNotAnalyzable, _get_face_cascade, default_face_model

    # 1) Ses kanalı + Akustik Poligraf (Jitter, Shimmer, HNR)
    y = load_audio(audio_path)
    vsa = extract_vsa_features(y, C.SAMPLE_RATE)
    a_an = analyzer or ForensicAnalyzer(audio_ckpt_path)
    df_a = a_an.timeline(y, C.SAMPLE_RATE, window=C.WINDOW_SEC, hop=C.HOP_SEC)
    sp_rows = df_a[~df_a.silent]
    if sp_rows.empty:
        raise EvidenceNotAnalyzable("Ses izinde konuşma bulunamadı; füzyon ve maskeleme analizi yapılmadı.")
    aud_pe = np.array([sp_rows[f"p_{n}"].mean() for n in C.EMOTION_NAMES], dtype=np.float32)
    aud_stress = float(sp_rows["stress_prob"].max())

    # 2) Görüntü kanalı (kaş/dudak landmark'sız kare kodlayıcı + BiGRU + zamansal dikkat)
    face = _face_predictor(str(video_ckpt_path or default_face_model()))
    vid = face.predict(video_path)
    w_a, mask_thr = face.fusion_settings(wavlm=bool(getattr(a_an, "wavlm", False)))
    fusion = fuse_and_detect_masking(aud_pe, aud_stress, vid["pe"], vid["stress"], vsa_metrics=vsa, audio_weight=w_a,
                                     masking_threshold=mask_thr)
    link = None
    if C.AV_LINK_PATH.exists():
        from .av_link import check_link
        try:
            link = check_link(video_path, audio_path, separate_ravdess_wav=separate_ravdess_wav)
        except EvidenceNotAnalyzable as exc:
            link = {"error": str(exc)}
    return {
        "fusion": fusion,
        "link": link,
        "audio_model": a_an.model_info["backend"],
        "vsa": vsa,
        "face_checked": _get_face_cascade() is not None,
        "frames_rgb": vid["frames_rgb"],
        "frame_attention": vid["attention"],
        "face_model": face.name,
    }
