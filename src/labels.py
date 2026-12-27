"""RAVDESS dosya adlarından adli etiketlerin çıkarılması."""
from __future__ import annotations

import re
from dataclasses import dataclass, asdict

from . import config as C

_PATTERN = re.compile(r"^(\d{2})-(\d{2})-(\d{2})-(\d{2})-(\d{2})-(\d{2})-(\d{2})\.wav$", re.IGNORECASE)


@dataclass(frozen=True)
class RavdessLabel:
    modality: int        # 01 tam AV, 02 sadece video, 03 sadece ses
    vocal_channel: int   # 01 konuşma, 02 şarkı
    emotion_id: int      # 1..8
    intensity_id: int    # 1 normal, 2 güçlü
    statement: int
    repetition: int
    actor: int           # 1..24 (tek: erkek, çift: kadın)

    @property
    def emotion(self) -> str:
        return C.EMOTION_CODES[self.emotion_id]

    @property
    def emotion_idx(self) -> int:
        return self.emotion_id - 1

    @property
    def intensity_idx(self) -> int:
        return self.intensity_id - 1

    @property
    def threat_idx(self) -> int:
        return C.EMOTION_TO_THREAT[self.emotion]

    @property
    def gender(self) -> str:
        return "Erkek" if self.actor % 2 == 1 else "Kadın"

    @property
    def is_speech_audio(self) -> bool:
        return self.modality == 3 and self.vocal_channel == 1

    @property
    def is_song_audio(self) -> bool:
        return self.modality == 3 and self.vocal_channel == 2

    @property
    def is_audio_only(self) -> bool:
        return self.modality == 3 and self.vocal_channel in (1, 2)

    def to_dict(self) -> dict:
        d = asdict(self)
        d.update(emotion=self.emotion, emotion_idx=self.emotion_idx,
                 intensity_idx=self.intensity_idx, threat_idx=self.threat_idx,
                 gender=self.gender)
        return d


def parse_filename(name: str) -> RavdessLabel | None:
    """'03-01-06-02-02-01-12.wav' -> RavdessLabel. Uymayan adlar için None."""
    m = _PATTERN.match(name)
    if not m:
        return None
    parts = [int(p) for p in m.groups()]
    if parts[2] not in C.EMOTION_CODES or parts[3] not in (1, 2):
        return None
    return RavdessLabel(*parts)
