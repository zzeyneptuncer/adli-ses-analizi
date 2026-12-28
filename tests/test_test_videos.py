"""Paneldeki test videosu listesi: yalnızca test aktörleri, sesi ve görüntüsü tam olan kayıtlar."""
from src import config as C
from src.test_videos import list_test_videos


def _touch(root, actor, name, kinds):
    for kind, folder in {"03": f"Audio_Speech_Actors_01-24/Actor_{actor:02d}",
                         "01": f"Video_Speech_Actor_{actor:02d}/Actor_{actor:02d}",
                         "02": f"Video_Speech_Actor_{actor:02d}/Actor_{actor:02d}"}.items():
        if kind in kinds:
            p = root / folder / f"{kind}-01-{name}.{'wav' if kind == '03' else 'mp4'}"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.touch()


def test_only_complete_test_actor_recordings_are_listed(tmp_path):
    _touch(tmp_path, 21, "05-02-01-01-21", ("01", "02", "03"))
    _touch(tmp_path, 22, "02-01-02-02-22", ("03",))             # görüntüsü yok
    _touch(tmp_path, 1, "05-01-01-01-01", ("01", "02", "03"))   # eğitim aktörü
    (v,) = list_test_videos(tmp_path)
    assert (v.actor, v.emotion, v.threat, v.stress) == (21, "Öfkeli", "Kritik Risk", "Yüksek")
    assert v.video.name.startswith("02-") and v.playback.name.startswith("01-") and v.audio.suffix == ".wav"


def test_missing_archive_gives_empty_list(tmp_path):
    assert list_test_videos(tmp_path) == []
    assert not set(C.TEST_ACTORS) & set(C.VAL_ACTORS)
