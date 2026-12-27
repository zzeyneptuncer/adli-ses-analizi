"""Zaman çizelgesi, konuşma denetimi, ses seviyesi bağımsızlığı, ses titreşimi ve geçici dosya testleri."""
import os
import time

import cv2
import numpy as np
import pandas as pd
import pytest
import torch

from src import config as C
from src import video_model
from src.analyze import ForensicAnalyzer
from src.calibrate_alarm import alarm_rates, select_thresholds
from src.evidence import EVIDENCE_TMP_PREFIX, purge_stale_evidence
from src.features import speech_evidence
from src.model import ForensicAudioNet
from src.polygraph import extract_vsa_features
from src.video_model import EvidenceNotAnalyzable, extract_face_frames

SR = C.SAMPLE_RATE
T = np.arange(3 * SR) / SR


def _speechlike(sec: float = 3.0, seed: int = 0) -> np.ndarray:
    """Perdesi değişen, iki formantı hece hızında kayan ve aralarına hışırtı giren yapay konuşma."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(sec * SR)) / SR
    phase = 2 * np.pi * np.cumsum(150 + 35 * np.sin(2 * np.pi * 0.7 * t)) / SR
    f1, f2 = 500 + 250 * np.sin(2 * np.pi * 3 * t), 1600 + 600 * np.sin(2 * np.pi * 2.3 * t)
    y = np.zeros_like(t)
    for h in range(1, 22):
        f = 150 * h
        y += np.sin(h * phase) * (np.exp(-((f - f1) / 180) ** 2) + 0.6 * np.exp(-((f - f2) / 250) ** 2) + 0.02)
    vowel = np.sin(2 * np.pi * 3.5 * t) > -0.4
    hiss = np.diff(rng.standard_normal(len(t) + 1)) * 0.25
    return (0.3 * np.where(vowel, y, hiss) / np.abs(y).max()).astype(np.float32)


@pytest.fixture(scope="module")
def analyzer(tmp_path_factory):
    """Rastgele ağırlıklı küçük model: kurallar eğitilmiş modele ihtiyaç duymadan sınanır."""
    torch.manual_seed(0)
    p = tmp_path_factory.mktemp("model") / "best_model.pt"
    torch.save({"state_dict": ForensicAudioNet().state_dict(), "mean": np.zeros((C.N_MELS, 1), np.float32),
                "std": np.full((C.N_MELS, 1), 30.0, np.float32), "aux_dim": C.PROSODIC_DIM,
                "epoch": 1, "alarm_critical_threshold": 0.6, "alarm_stress_threshold": 0.8}, p)
    return ForensicAnalyzer(p, device="cpu")


@pytest.mark.parametrize("hop", [1.0, 3.0])
def test_timeline_covers_end_of_recording(analyzer, hop):
    df = analyzer.timeline(_speechlike(8.4), hop=hop)
    assert df.start_sec.iloc[0] == 0.0 and df.end_sec.iloc[-1] == pytest.approx(8.4, abs=0.01)
    assert (df.start_sec.diff().dropna() <= hop + 1e-6).all() and df.start_sec.is_unique
    assert len(analyzer.timeline(_speechlike(9.0), hop=3.0)) == 3   # tam bölünen kayıtta fazladan pencere yok


def test_level_dependent_alarm_is_marked_uncertain(analyzer, monkeypatch):
    y = _speechlike(3.0)
    base = analyzer.timeline(y).iloc[0]
    quiet = analyzer.timeline(y * 10 ** (-C.LEVEL_CHECK_DB / 20)).iloc[0]
    assert base.p_angry + base.p_fearful != quiet.p_angry + quiet.p_fearful   # model seviyeyi görüyor
    crit = [r.p_angry + r.p_fearful for r in (base, quiet)]
    monkeypatch.setattr(analyzer, "alarm_stress", 1.01)
    monkeypatch.setattr(analyzer, "alarm_critical", float(np.mean(crit)))    # karar iki seviyede farklı
    r = analyzer.timeline(y).iloc[0]
    assert r.level_sensitive and r.uncertain
    monkeypatch.setattr(analyzer, "alarm_critical", 1.5)                     # hiçbir seviyede alarm yok
    assert not analyzer.timeline(y).iloc[0].level_sensitive


def test_loud_recordings_give_same_result_at_any_level(analyzer):
    y = _speechlike(8.0)
    a, b = analyzer.timeline(y), analyzer.timeline(y * 0.5)
    cols = [f"p_{n}" for n in C.EMOTION_NAMES] + ["stress_prob"]
    np.testing.assert_allclose(a[cols].astype(float), b[cols].astype(float), atol=0.002)


NOT_SPEECH = {
    "ton": np.sin(2 * np.pi * 220 * T),
    "kesikli_ton": np.sin(2 * np.pi * 440 * T) * (np.sin(4 * np.pi * T) > 0),
    "siren": np.sin(2 * np.pi * 900 * T + 600 * np.sin(np.pi * T)),
    "gurultu": np.random.default_rng(0).standard_normal(len(T)),
    "sessizlik": np.zeros(len(T)),
}


@pytest.mark.parametrize("name", NOT_SPEECH)
def test_non_speech_gets_no_prediction(analyzer, name):
    y = (0.3 * NOT_SPEECH[name]).astype(np.float32)
    assert not speech_evidence(y)["is_speech"]
    r = analyzer.timeline(y).iloc[0]
    assert r.silent and not r.alarm and np.isnan(r.stress_prob) and r.emotion in ("Konuşma Değil", "Sessizlik")


def test_quiet_speech_after_loud_speech_is_not_silence(analyzer):
    y = np.concatenate([_speechlike(3.0), _speechlike(3.0, seed=1) * 10 ** (-38 / 20)])
    assert not analyzer.timeline(y, hop=3.0).silent.any()


def test_alarm_rule_uses_model_thresholds(analyzer):
    rule = lambda t, s: analyzer.is_alarm(np.array(t), s)
    assert rule([0.2, 0.2, 0.6], 0.0) and not rule([0.2, 0.21, 0.59], 0.79)
    assert rule([0.2, 0.5, 0.3], 0.8) and not rule([0.6, 0.2, 0.2], 0.99)


def test_thresholds_respect_false_alarm_limit():
    rng = np.random.default_rng(0)
    y = np.arange(400) % 2 == 0
    t2 = np.clip(rng.normal(np.where(y, 0.65, 0.35), 0.15), 0, 1)
    df = pd.DataFrame({"t0": 1 - t2, "t1": 0.0, "t2": t2, "stress": 0.1, "silent": False, "should_alarm": y})
    r = alarm_rates(df, *select_thresholds(df))
    assert r["false_alarm_rate"] <= C.ALARM_MAX_FALSE_ALARM and r["catch_rate"] > 0.6


def test_vsa_reports_missing_instead_of_default_values():
    noise = (0.2 * np.random.default_rng(0).standard_normal(2 * SR)).astype(np.float32)
    v = extract_vsa_features(noise)
    assert v["jitter_pct"] is None and v["shimmer_pct"] is None and v["vsa_polygraph_score"] is None
    tone = (0.4 * np.sin(2 * np.pi * 160 * T)).astype(np.float32)
    assert extract_vsa_features(tone)["vsa_polygraph_score"] == extract_vsa_features(tone * 0.2)["vsa_polygraph_score"] is not None


class _FakeCascade:
    def __init__(self, faces):
        self.faces = faces

    def detectMultiScale(self, *_args, **_kw):
        return self.faces


def test_face_search_and_crop_mode(tmp_path, monkeypatch):
    p = tmp_path / "video.avi"
    w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 240))
    img = np.full((240, 320, 3), 20, np.uint8)
    img[10:80, 10:80] = 230   # "yüz" sol üst köşede
    for _ in range(20):
        w.write(img)
    w.release()
    monkeypatch.setattr(video_model, "_get_face_cascade", lambda: _FakeCascade([]))
    with pytest.raises(EvidenceNotAnalyzable):
        extract_face_frames(p, require_face=True)
    monkeypatch.setattr(video_model, "_get_face_cascade", lambda: _FakeCascade([(10, 10, 70, 70)]))
    assert extract_face_frames(p)[0].mean() > 150
    center = extract_face_frames(p, crop_mode="center")[0]
    monkeypatch.setattr(video_model, "_get_face_cascade", lambda: None)   # OpenCV 5
    np.testing.assert_array_equal(extract_face_frames(p, require_face=True)[0], center)


def test_installed_opencv_has_working_face_detector():
    # Sürüm yükseltilince veya yol Türkçe karakter içerince yüz araması sessizce devre dışı kalmasın
    cascade = video_model._get_face_cascade()
    assert cascade is not None and not cascade.empty()
    assert len(cascade.detectMultiScale(np.full((200, 200), 255, np.uint8))) == 0


def test_stale_evidence_copies_are_removed(tmp_path):
    old, fresh, other = (tmp_path / n for n in (EVIDENCE_TMP_PREFIX + "eski", EVIDENCE_TMP_PREFIX + "yeni", "baska"))
    for d in (old, fresh, other):
        d.mkdir()
        (d / "delil.wav").write_bytes(b"x")
    past = time.time() - 48 * 3600
    for p in (old / "delil.wav", old, other / "delil.wav", other):
        os.utime(p, (past, past))
    assert purge_stale_evidence(root=tmp_path) == 1
    assert not old.exists() and fresh.exists() and other.exists()


def test_cross_validation_tests_every_actor_once_and_never_shares_actors():
    from src.cross_validate import N_FOLDS, fold_actors
    folds = [fold_actors(f) for f in range(N_FOLDS)]
    assert sorted(a for _, test in folds for a in test) == list(range(1, 25))
    for val, test in folds:
        assert not set(val) & set(test)
        assert sum(a % 2 for a in val) == 1 and sum(a % 2 for a in test) == 2   # cinsiyet dengesi
    assert folds[-1] == (C.VAL_ACTORS, C.TEST_ACTORS)   # son kat asıl bölmeyle aynı


def test_smoothing_stays_inside_speech_segment():
    """Ortalama yalnızca aynı konuşma bölümündeki ±k pencereyi kapsar; sessizlikle ayrılan bölüme taşmaz."""
    import numpy as np
    from src.analyze import ForensicAnalyzer
    spans = [(float(s), float(s) + 3.0) for s in range(8)]          # 0-3, 1-4, ... 7-10 sn
    segments = [[0.0, 4.0], [5.5, 10.0]]                             # 4-5.5 sn arası sessizlik
    g = ForensicAnalyzer._smoothing_groups(spans, segments, 2)
    assert list(g[0]) == [0, 1, 2]
    assert list(g[1]) == [0, 1, 2, 3]       # 3-6 sn penceresi en çok ilk bölümle örtüşür
    assert list(g[5]) == [4, 5, 6, 7]       # 3. pencere (ilk bölüm) ortalamaya girmez
    assert all(len(x) <= 5 for x in g)                                # tek bölüm olsa bile en fazla ±2
    one = ForensicAnalyzer._smoothing_groups(spans, [[0.0, 10.0]], 2)
    assert list(one[7]) == [5, 6, 7]
    assert all(list(x) == [i] for i, x in enumerate(ForensicAnalyzer._smoothing_groups(spans, segments, 0)))
    assert np.array_equal(ForensicAnalyzer._smoothing_groups(spans, [], 2)[3], [3])
