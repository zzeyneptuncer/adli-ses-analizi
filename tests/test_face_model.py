"""Kurulu yüz ifadesi modeli. Model dosyaları veya RAVDESS videoları yoksa atlanır."""
import numpy as np
import pytest

from src import config as C
from tests.test_wavlm_link import VIDEO_CACHE, _resolve


def test_falls_back_to_first_face_model(tmp_path, monkeypatch):
    """Yeni modelin iki dosyasından biri eksikse ilk yüz modeli seçilmeli."""
    from src.video_model import default_face_model
    monkeypatch.setattr(C, "MODELS_DIR", tmp_path)
    (tmp_path / "face_emotion.pt").touch()
    assert default_face_model().name == "best_video_model.pt"
    (tmp_path / "emotieff").mkdir()
    (tmp_path / "emotieff" / C.FACE_ONNX_PATH.name).touch()
    assert default_face_model().name == "face_emotion.pt"


@pytest.mark.skipif(not (C.FACE_EMOTION_PATH.exists() and C.FACE_ONNX_PATH.exists() and VIDEO_CACHE.exists()),
                    reason="yüz ifadesi modeli veya video listesi yok")
def test_panel_path_matches_training_features():
    """Panelin videodan hesapladığı girdi, eğitimde kullanılanla aynı olmalı; olasılıklar geçerli olmalı."""
    from src.video_model import FacePredictor, extract_face_frames
    with np.load(VIDEO_CACHE) as v:
        i = int(np.flatnonzero(np.isin(v["actor"], C.TEST_ACTORS))[0])
        path, motion_ref = _resolve(v["video_path"][i]), v["X_vid"][i, :, -4:].astype(np.float32)
    if not path.exists():
        pytest.skip("RAVDESS dosyaları yok")
    face = FacePredictor(C.FACE_EMOTION_PATH)
    frames, motion = extract_face_frames(path, size=face.size, require_face=True, crop_mode=face.ckpt["crop_mode"])
    with np.load(C.DATA_PROCESSED / "face_emotion.npz") as d:
        assert np.allclose(face.backbone.encode_rgb_frames(frames), d["X"][i], atol=1e-3)
    assert np.allclose(motion, motion_ref, atol=1e-2)
    out = face.predict(path)
    assert out["pe"].shape == (len(C.EMOTION_NAMES),) and abs(out["pe"].sum() - 1) < 1e-4
    assert 0 <= out["stress"] <= 1 and abs(out["attention"].sum() - 1) < 1e-3
