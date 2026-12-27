"""Panelin uçtan uca akışı. Eğitilmiş model ve demo kaydı gerekir; gözetim kayıtları geçici günlüğe yazılır."""
import json
import tempfile

import pytest

from src import config as C

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from src.analyze import default_audio_model  # noqa: E402

MODEL, DEMO = default_audio_model(), C.DATA_DEMO / "demo_ifade_actor21.wav"


@pytest.fixture
def panel(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "CUSTODY_LOG", tmp_path / "log.jsonl")
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))

    def open_demo():
        at = AppTest.from_file(str(C.ROOT / "app.py"), default_timeout=300).run()
        radio = at.sidebar.radio[0]
        radio.set_value(next(o for o in radio.options if "Vaka 2" in o)).run()
        assert not at.exception, [e.value for e in at.exception]
        return at
    return open_demo


def _records():
    return [json.loads(s) for s in C.CUSTODY_LOG.read_text(encoding="utf-8").splitlines()] if C.CUSTODY_LOG.exists() else []


@pytest.mark.skipif(not (MODEL.exists() and DEMO.exists()), reason="eğitilmiş model veya demo kaydı yok")
def test_analysis_runs_once_per_click(panel):
    at = panel()
    assert _records() == []
    next(b for b in at.button if "Analizi Başlat" in b.label and "Çok" not in b.label).click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(_records()) == 1 and any("İndirilebilir" in s.value for s in at.subheader)
    next(t for t in at.text_input if "SHA" in t.label).set_value("abc").run()
    assert len(_records()) == 1 and any("UYUŞMAZLIĞI" in e.value for e in at.error)


@pytest.mark.skipif(not DEMO.exists(), reason="demo kaydı yok")
def test_missing_model_does_not_hide_other_tabs(panel, tmp_path, monkeypatch):
    monkeypatch.setattr(C, "MODELS_DIR", tmp_path / "yok")
    at = panel()
    assert any("Eğitilmiş model bulunamadı" in w.value for w in at.warning)
    assert any("Başarım Özeti" in s.value for s in at.subheader) or any("metrics.json" in i.value for i in at.info)
