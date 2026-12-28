"""Panelde seçilebilen test videoları: eğitimde hiç kullanılmayan aktörlerin (21-24) RAVDESS konuşma kayıtları."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from . import config as C


@dataclass(frozen=True)
class TestVideo:
    __test__ = False          # pytest bunu test sınıfı sanmasın
    name: str                 # EE-II-SS-RR-AA
    actor: int
    emotion: str
    threat: str
    strong: bool
    sentence: int
    take: int
    video: Path               # ölçümlerde kullanılan sessiz video (02-)
    audio: Path               # ayrı ses kaydı (03-)
    playback: Path            # izlemek için sesli video (01-); yoksa sessiz olan

    @property
    def stress(self) -> str:
        return "Yüksek" if self.strong else "Normal"

    @property
    def label(self) -> str:
        return (f"Aktör {self.actor} · {self.emotion}{' (güçlü)' if self.strong else ''}"
                f" · cümle {self.sentence}, tekrar {self.take}")


def list_test_videos(archive: Path | None = None) -> list[TestVideo]:
    """Sesi ve görüntüsü birlikte bulunan test kayıtları; arşiv yoksa boş liste."""
    root = Path(archive) if archive is not None else C.ROOT / "archive"
    out = []
    for actor in C.TEST_ACTORS:
        wav_dir = root / "Audio_Speech_Actors_01-24" / f"Actor_{actor:02d}"
        vid_dir = root / f"Video_Speech_Actor_{actor:02d}" / f"Actor_{actor:02d}"
        for wav in sorted(wav_dir.glob("03-01-*.wav")):
            name = wav.stem[6:]
            emo, strength, sentence, take, _ = (int(x) for x in name.split("-"))
            video, talking = vid_dir / f"02-01-{name}.mp4", vid_dir / f"01-01-{name}.mp4"
            if not video.exists():
                video = talking
            if not video.exists():
                continue
            key = C.EMOTION_CODES[emo]
            out.append(TestVideo(name, actor, C.EMOTION_TR[key], C.THREAT_LEVELS[C.EMOTION_TO_THREAT[key]], strength == 2,
                                 sentence, take, video, wav, talking if talking.exists() else video))
    return out
