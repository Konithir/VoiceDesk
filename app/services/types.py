from dataclasses import dataclass, field

from app.schemas import WordTimestamp


@dataclass(slots=True)
class TranscriptionChunk:
    id: str
    start: float
    end: float
    text: str
    confidence: float
    words: list[WordTimestamp] = field(default_factory=list)


@dataclass(slots=True)
class SpeakerTurn:
    start: float
    end: float
    speaker: str
