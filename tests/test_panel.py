"""Panelin uçtan uca akışı. Eğitilmiş model ve demo kaydı gerekir; gözetim kayıtları geçici günlüğe yazılır."""
import json
import tempfile

import pytest

from src import config as C

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from src.analyze import default_audio_model  # noqa: E402
from src.test_videos import list_test_videos  # noqa: E402

MODEL, DEMO = default_audio_model(), C.DATA_DEMO / "demo_ifade_actor21.wav"


@pytest.fixture
def panel(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "CUSTODY_LOG", tmp_path / "log.jsonl")
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))

    def open_demo():
        monkeypatch.setattr(C, "PANEL_ALL_SOURCES", True)
        at = AppTest.from_file(str(C.ROOT / "app.py"), default_timeout=300).run()
        radio = at.sidebar.radio[0]
        radio.set_value(next(o for o in radio.options if "Hazır ses" in o)).run()
        box = next(s for s in at.selectbox if s.label == "Kayıt")
        box.set_value(next(o for o in box.options if "Vaka 2" in o)).run()
        assert not at.exception, [e.value for e in at.exception]
        return at
    return open_demo


def _records():
    return [json.loads(s) for s in C.CUSTODY_LOG.read_text(encoding="utf-8").splitlines()] if C.CUSTODY_LOG.exists() else []


@pytest.mark.skipif(not (MODEL.exists() and DEMO.exists()), reason="eğitilmiş model veya demo kaydı yok")
def test_analysis_runs_once_per_click(panel):
    at = panel()
    assert _records() == []
    next(b for b in at.button if b.label == "Analizi Başlat").click().run()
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


VIDEOS = list_test_videos()


@pytest.mark.skipif(not (MODEL.exists() and VIDEOS), reason="eğitilmiş model veya test videoları yok")
def test_selected_test_videos_are_analyzed_without_a_click(panel):
    at = AppTest.from_file(str(C.ROOT / "app.py"), default_timeout=300).run()
    assert not at.exception, [e.value for e in at.exception]
    picks = [VIDEOS[0].name, VIDEOS[-1].name]
    box = next(m for m in at.multiselect if m.label.startswith("Videolar"))
    box.set_value(picks).run()
    assert not at.exception, [e.value for e in at.exception]
    table = next(d.value for d in at.dataframe if "Duygu tahmini" in d.value.columns)
    assert list(table["Video"]) == [VIDEOS[0].label, VIDEOS[-1].label]
    assert list(table["Gerçek duygu"]) == [VIDEOS[0].emotion, VIDEOS[-1].emotion]
    assert not at.sidebar.radio and not any("Ses modeli" in x.label for x in at.radio)   # kaynak ve model sorulmaz
    assert _records() == []          # test videosu delil değildir, gözetim günlüğüne yazılmaz


@pytest.mark.skipif(not VIDEOS, reason="test videoları yok")
def test_random_button_respects_filters(panel, tmp_path, monkeypatch):
    monkeypatch.setattr(C, "MODELS_DIR", tmp_path / "yok")      # yalnızca seçim denenir
    at = AppTest.from_file(str(C.ROOT / "app.py"), default_timeout=300).run()
    next(m for m in at.multiselect if m.label == "Aktör").set_value([22]).run()
    next(b for b in at.button if "Rastgele" in b.label).click().run()
    assert not at.exception, [e.value for e in at.exception]
    chosen = next(m for m in at.multiselect if m.label.startswith("Videolar")).value
    assert len(chosen) == 4 and all(n.endswith("-22") for n in chosen)


@pytest.mark.skipif(not (MODEL.exists() and VIDEOS), reason="eğitilmiş model veya test videoları yok")
def test_report_for_a_test_video_is_logged_once(panel):
    at = AppTest.from_file(str(C.ROOT / "app.py"), default_timeout=300).run()
    next(b for b in at.button if b.label == "Rapor oluştur").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(_records()) == 1 and any("SHA-256 özeti aynı" in s.value for s in at.success)


@pytest.mark.skipif(not (MODEL.exists() and VIDEOS), reason="eğitilmiş model veya test videoları yok")
def test_calm_videos_get_no_stress_verdict(panel):
    calm = next(v for v in VIDEOS if v.emotion == "Sakin" and v.strong)
    angry = next(v for v in VIDEOS if v.emotion == "Öfkeli" and v.strong)
    at = AppTest.from_file(str(C.ROOT / "app.py"), default_timeout=300).run()
    next(m for m in at.multiselect if m.label.startswith("Videolar")).set_value([calm.name, angry.name]).run()
    assert not at.exception, [e.value for e in at.exception]
    table = next(d.value for d in at.dataframe if "Oynanan yoğunluk" in d.value.columns)
    assert list(table["Oynanan yoğunluk"]) == ["Güçlü", "Güçlü"]
    assert table["Stres tahmini"][0].startswith("–") and table["Stres tahmini"][1][0] in "✅❌"
