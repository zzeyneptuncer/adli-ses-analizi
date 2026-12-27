import hashlib

import numpy as np
import torch

from src import config as C
from src.augment import add_noise, telephone_channel
from src.evidence import compute_hashes, verify_evidence
from src.features import extract_mel_and_prosodic
from src.labels import parse_filename
from src.model import ForensicAudioNet


def test_parse_filename():
    lab = parse_filename("03-01-06-02-02-01-12.wav")
    assert lab.emotion == "fearful" and lab.intensity_idx == 1
    assert lab.threat_idx == 2 and lab.gender == "Kadın" and lab.is_speech_audio and lab.is_audio_only
    song = parse_filename("03-02-05-01-01-01-01.wav")
    assert song.is_speech_audio is False and song.is_song_audio is True and song.is_audio_only is True
    assert parse_filename("rastgele.wav") is None


def test_threat_mapping_complete():
    assert set(C.EMOTION_TO_THREAT) == set(C.EMOTION_NAMES)


def test_hash_and_verify(tmp_path):
    p = tmp_path / "delil.bin"
    p.write_bytes(b"adli bilisim")
    h = compute_hashes(p)
    assert h["sha256"] == hashlib.sha256(b"adli bilisim").hexdigest()
    assert h["md5"] == hashlib.md5(b"adli bilisim").hexdigest()
    assert verify_evidence(p, h["sha256"])
    p.write_bytes(b"adli bilisim!")            # delil değiştirildi
    assert not verify_evidence(p, h["sha256"])


def test_noise_snr():
    rng = np.random.default_rng(0)
    y = np.sin(2 * np.pi * 220 * np.arange(16000) / 16000).astype(np.float32)
    noisy = add_noise(y, 10.0, rng)
    snr = 10 * np.log10(np.mean(y ** 2) / np.mean((noisy - y) ** 2))
    assert abs(snr - 10.0) < 0.5


def test_telephone_keeps_length():
    rng = np.random.default_rng(0)
    y = rng.standard_normal(48000).astype(np.float32) * 0.1
    assert len(telephone_channel(y, 16000, rng)) == len(y)


def test_prosodic_and_hybrid_model():
    t = np.arange(48000, dtype=np.float32) / 16000.0
    y = (0.3 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
    mel, aux = extract_mel_and_prosodic(y, 16000)
    assert mel.shape == (C.N_MELS, 301)
    assert aux.shape == (C.PROSODIC_DIM,)
    assert np.all(np.isfinite(aux))

    net = ForensicAudioNet().eval()
    x_t = torch.from_numpy(mel).unsqueeze(0).unsqueeze(0)
    a_t = torch.from_numpy(aux).unsqueeze(0)
    le, li = net(x_t, a_t)
    assert le.shape == (1, len(C.EMOTION_NAMES)) and li.shape == (1, 2)


def test_stress_specialist_and_html_report():
    import pandas as pd
    from src.model import StressSpecialistNet
    from src.report import build_html_report

    snet = StressSpecialistNet().eval()
    x_t = torch.randn(2, 1, C.N_MELS, 301)
    a_t = torch.randn(2, C.PROSODIC_DIM)
    out = snet(x_t, a_t)
    assert out.shape == (2, 2)

    df = pd.DataFrame([{
        "start_sec": 0.0, "end_sec": 3.0, "silent": False,
        "emotion": "Öfkeli", "emotion_conf": 0.92,
        "threat": "Kritik Risk", "threat_conf": 0.95,
        "stress_prob": 0.88, "stress_level": "Yüksek", "alarm": True,
    }])
    fake_res = {
        "evidence": {"case_id": "TEST-01", "sha256": "abc123"},
        "summary": {"windows_total": 1, "windows_speech": 1, "alarm_windows": 1,
                    "max_stress_prob": 0.88, "mean_stress_prob": 0.88,
                    "dominant_emotion": "Öfkeli", "threat_distribution": {"Kritik Risk": 1},
                    "integrity_verified_after_analysis": True, "analysis_seconds": 0.5},
        "timeline": df,
    }
    y = (0.2 * np.sin(2 * np.pi * 220 * np.arange(16000, dtype=np.float32) / 16000.0)).astype(np.float32)
    html_doc = build_html_report(fake_res, y)
    assert "ADLİ BİLİŞİM SES DELİLİ İNCELEME RAPORU" in html_doc
    assert "DOĞRULANDI" in html_doc


def test_polygraph_video_net_and_masking():
    from src.multimodal import fuse_and_detect_masking
    from src.polygraph import extract_vsa_features
    from src.video_model import ForensicVideoNet, N_VIDEO_FRAMES, VIDEO_FEAT_DIM

    t = np.arange(32000, dtype=np.float32) / 16000.0
    voiced = (0.4 * np.sin(2 * np.pi * 160 * t * (1 + 0.01 * np.sin(2 * np.pi * 7 * t)))).astype(np.float32)
    vsa = extract_vsa_features(voiced, 16000)
    assert 0.0 <= vsa["vsa_polygraph_score"] <= 100.0 and vsa["hnr_db"] > 0.0

    vnet = ForensicVideoNet().eval()
    seq = torch.randn(2, N_VIDEO_FRAMES, VIDEO_FEAT_DIM)
    le, li, alpha = vnet.forward_with_attention(seq)
    assert le.shape == (2, len(C.EMOTION_NAMES)) and li.shape == (2, 2) and alpha.shape == (2, N_VIDEO_FRAMES)

    # Yüz-ses duygu uyuşmazlığı: yüz sakin + ses korkmuş olunca puan yükselmeli
    p_calm = np.array([0.5, 0.4, 0.04, 0.02, 0.01, 0.01, 0.01, 0.01], dtype=np.float32)
    p_fear = np.array([0.01, 0.01, 0.01, 0.02, 0.15, 0.78, 0.01, 0.01], dtype=np.float32)
    congruent = fuse_and_detect_masking(p_calm, 0.10, p_calm, 0.12, vsa_metrics=vsa)
    masked = fuse_and_detect_masking(p_fear, 0.92, p_calm, 0.12, vsa_metrics=vsa)
    assert masked["masking_score"] > congruent["masking_score"] + 0.35
    assert masked["masking_alert"] is True and congruent["masking_alert"] is False
