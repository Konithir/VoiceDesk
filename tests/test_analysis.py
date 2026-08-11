import pytest

from app.services.analysis import assign_speakers, build_speaker_summaries, detect_issues
from app.services.types import SpeakerTurn, TranscriptionChunk


def test_assigns_speaker_with_largest_overlap() -> None:
    chunks = [
        TranscriptionChunk(id="one", start=1.0, end=5.0, text="hello", confidence=0.9),
        TranscriptionChunk(id="two", start=5.0, end=8.0, text="response", confidence=0.8),
    ]
    turns = [
        SpeakerTurn(start=0.0, end=4.6, speaker="SPEAKER_00"),
        SpeakerTurn(start=4.5, end=9.0, speaker="SPEAKER_01"),
    ]

    segments = assign_speakers(chunks, turns)

    assert [segment.speaker for segment in segments] == ["SPEAKER_00", "SPEAKER_01"]


def test_builds_talk_share_and_dominant_emotion() -> None:
    chunks = [
        TranscriptionChunk(id="one", start=0, end=4, text="first", confidence=0.9),
        TranscriptionChunk(id="two", start=5, end=7, text="second", confidence=0.8),
    ]
    turns = [
        SpeakerTurn(start=0, end=4, speaker="SPEAKER_00"),
        SpeakerTurn(start=5, end=7, speaker="SPEAKER_01"),
    ]
    segments = assign_speakers(
        chunks,
        turns,
        {"one": ("neutral", 0.9), "two": ("angry", 0.8)},
    )

    summaries = build_speaker_summaries(segments, duration_seconds=10)

    assert summaries[0].share == pytest.approx(0.4)
    assert summaries[1].dominant_emotion == "angry"


def test_detects_negative_emotion_and_low_asr_confidence() -> None:
    chunks = [
        TranscriptionChunk(id="one", start=0, end=6, text="problem", confidence=0.42),
    ]
    turns = [SpeakerTurn(start=0, end=6, speaker="SPEAKER_00")]
    segments = assign_speakers(chunks, turns, {"one": ("frustrated", 0.82)})

    issues = detect_issues(segments)

    assert {issue.category for issue in issues} == {"negative-emotion", "low-confidence"}
