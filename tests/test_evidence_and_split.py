"""Delil kimliği, gözetim zinciri, konuşmacıdan bağımsız bölme ve maskeleme eşiği testleri."""
import json

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from src import config as C
from src.evidence import describe_file, register_evidence, verify_custody_log
from src.prepare_data import find_files


@pytest.fixture
def wav(tmp_path):
    p = tmp_path / "inceleme.wav"
    sf.write(p, np.zeros(1600, dtype=np.float32), 16000)
    return p


def _lines(log):
    return log.read_bytes().splitlines(keepends=True)


def test_original_hash_is_kept_for_derived_file(tmp_path, wav):
    video = tmp_path / "delil.mp4"
    video.write_bytes(b"orijinal video")
    rec = register_evidence(wav, "D-1", "Uzman", tmp_path / "log.jsonl",
                            original=describe_file(video), derivation="WAV'a dönüştürüldü")
    assert rec["original_sha256"] == describe_file(video)["sha256"] != rec["sha256"]
    assert rec["sha256"] == describe_file(wav)["sha256"] and rec["derivation"] == "WAV'a dönüştürüldü"
    direct = register_evidence(wav, log_path=tmp_path / "log.jsonl")
    assert direct["original_sha256"] == direct["sha256"]


def test_custody_chain_accepts_legacy_and_detects_tampering(tmp_path, wav):
    log = tmp_path / "log.jsonl"
    log.write_bytes(b'{"case_id": "ESKI-1"}\r\n{"case_id": "ESKI-2"}\r\n')
    for i in range(3):
        register_evidence(wav, f"D-{i}", "Şükrü", log)
    state = verify_custody_log(log)
    assert state["ok"] and (state["legacy"], state["chained"]) == (2, 3)
    assert state["tip"] == json.loads(_lines(log)[-1])["entry_hash"]

    good = _lines(log)
    tampered = {
        "degistirme": good[:3] + [good[3].replace(b"D-1", b"D-9")] + good[4:],
        "silme": good[:3] + good[4:],
        "sira": good[:3] + [good[4], good[3]],
        "eski_kayit": [good[0].replace(b"ESKI-1", b"ESKI-9")] + good[1:],
        "zincirsiz_ekleme": good + [b'{"case_id": "SAHTE"}\n'],
    }
    for name, lines in tampered.items():
        log.write_bytes(b"".join(lines))
        before = log.read_bytes()
        assert not verify_custody_log(log)["ok"], name
        with pytest.raises(RuntimeError):
            register_evidence(wav, "D-X", "", log)
        assert log.read_bytes() == before, name


def test_custody_chain_survives_concurrent_writers(tmp_path, wav):
    from concurrent.futures import ThreadPoolExecutor
    log = tmp_path / "log.jsonl"
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda i: register_evidence(wav, f"D-{i}", "", log), range(24)))
    state = verify_custody_log(log)
    assert state["ok"] and state["chained"] == 24


def test_default_split_is_speaker_independent(tmp_path):
    for actor in range(1, 25):
        for channel in ("01", "02"):
            d = tmp_path / channel / f"Actor_{actor:02d}"
            d.mkdir(parents=True)
            (d / f"03-{channel}-05-02-01-01-{actor:02d}.wav").touch()
    df = find_files(tmp_path, include_song=True)
    actors = {s: set(g.actor) for s, g in df.groupby("split")}
    assert actors["test"] == set(C.TEST_ACTORS) and actors["val"] == set(C.VAL_ACTORS)
    assert not actors["train"] & (actors["val"] | actors["test"])
    assert set(df[df.split != "train"].vocal_channel) == {1}


def test_video_cache_follows_current_metadata(monkeypatch, tmp_path):
    from src import train_video_and_fusion as tvf
    monkeypatch.setattr(tvf, "_find_video_for_wav", lambda fn, root: tmp_path / fn.replace(".wav", ".mp4"))
    files = ["03-01-05-02-01-01-01.wav", "03-01-05-02-01-01-21.wav"]
    data = {"filename": np.array(files), "split": np.array(["test", "train"]), "audio_path": np.array(["eski", "eski"])}
    meta = pd.DataFrame({"file": files[::-1], "split": ["test", "train"], "path": ["b", "a"],
                         "vocal_channel": 1, "variant": "clean"})
    out = tvf._sync_cache_with_metadata(dict(data), meta)
    assert out["split"].tolist() == ["train", "test"] and out["audio_path"].tolist() == ["a", "b"]
    with pytest.raises(RuntimeError):
        tvf._sync_cache_with_metadata(dict(data), meta.iloc[:1])


def test_masking_threshold_and_split_description():
    from src.multimodal import fuse_and_detect_masking
    from src.train import describe_split
    from src.train_video_and_fusion import select_masking_threshold

    assert select_masking_threshold(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.6, 0.9])) == 0.6
    # Yanlış alarm sınırı, daha çok yakalamaktan önce gelir: 0.5'teki normal örnek eşik altında kalmalı
    assert select_masking_threshold(np.array([0, 0, 1, 1, 1]), np.array([0.1, 0.5, 0.4, 0.45, 0.9])) == 0.9
    calm = np.array([0.5, 0.4, 0.04, 0.02, 0.01, 0.01, 0.01, 0.01], dtype=np.float32)
    fear = np.array([0.01, 0.01, 0.01, 0.02, 0.15, 0.78, 0.01, 0.01], dtype=np.float32)
    score = fuse_and_detect_masking(fear, 0.9, calm, 0.1)["masking_score"]
    for thr, alert in ((score - 0.05, True), (score + 0.05, False)):
        assert fuse_and_detect_masking(fear, 0.9, calm, 0.1, masking_threshold=thr)["masking_alert"] is alert

    assert describe_split([1, 2], [21], 5)["speaker_independent"] is True
    assert describe_split([1, 21], [21], 5) == {"speaker_independent": False, "n_test": 5, "test_actors": [21],
                                                "shared_actors": [21]}
