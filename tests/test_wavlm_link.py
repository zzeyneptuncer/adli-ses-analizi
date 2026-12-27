"""Kurulu WavLM ses modeli ve Ses-Yüz Bağ Modeli. Model dosyaları ve RAVDESS videoları yoksa atlanır."""
from pathlib import Path

import numpy as np
import pytest
import torch

from src import config as C

VIDEO_CACHE = C.DATA_PROCESSED / "video_speech.npz"


def _resolve(raw) -> Path:
    p = Path(str(raw))
    if p.exists():
        return p
    s = str(p).replace("\\", "/")
    return C.ROOT / "archive" / s.split("/archive/", 1)[1] if "/archive/" in s else p


@pytest.mark.skipif(not C.WAVLM_HEADS_PATH.exists(), reason="WavLM modeli kurulu değil")
def test_wavlm_ensemble_outputs_probabilities():
    from src.wavlm_features import N_LAYERS, DIM, WavLMEnsemble
    ens = WavLMEnsemble(torch.load(C.WAVLM_HEADS_PATH, weights_only=False))
    rng = np.random.default_rng(0)
    pe, pi = ens.predict(rng.normal(size=(3, N_LAYERS, 2 * DIM)), rng.normal(size=(3, C.PROSODIC_DIM)))
    assert pe.shape == (3, len(C.EMOTION_NAMES)) and pi.shape == (3, 2)
    assert torch.allclose(pe.sum(1), torch.ones(3), atol=1e-5) and torch.allclose(pi.sum(1), torch.ones(3), atol=1e-5)


@pytest.mark.skipif(not (C.AV_LINK_PATH.exists() and VIDEO_CACHE.exists()), reason="bağ modeli veya video listesi yok")
def test_link_separates_own_voice_from_other_recording():
    """Test aktörünün kendi kaydı bağlı, aynı kişinin başka cümlesinin sesi bağsız çıkmalı."""
    from src.av_link import check_link
    with np.load(VIDEO_CACHE) as d:
        te = np.flatnonzero(np.isin(d["actor"], C.TEST_ACTORS))
        i = te[0]
        j = next(k for k in te if d["actor"][k] == d["actor"][i] and d["filename"][k].split("-")[4] != d["filename"][i].split("-")[4])
        vid, own, other = _resolve(d["video_path"][i]), _resolve(d["audio_path"][i]), _resolve(d["audio_path"][j])
    if not (vid.exists() and own.exists() and other.exists()):
        pytest.skip("RAVDESS dosyaları yok")
    same = check_link(vid, own, separate_ravdess_wav=True)
    swap = check_link(vid, other, separate_ravdess_wav=True)
    assert same["linked"] and abs(same["lag_sec"]) <= 0.07
    assert not swap["linked"] and swap["score"] < same["score"]
