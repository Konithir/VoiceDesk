from __future__ import annotations

from collections import Counter, defaultdict
from uuid import uuid4

from app.schemas import AnalysisIssue, SpeakerSummary, TranscriptSegment
from app.services.types import SpeakerTurn, TranscriptionChunk


def overlap_seconds(start_a: float, end_a: float, start_b: float, end_b: float) -> float:
    return max(0.0, min(end_a, end_b) - max(start_a, start_b))


def assign_speakers(
    chunks: list[TranscriptionChunk],
    turns: list[SpeakerTurn],
    emotions: dict[str, tuple[str, float]] | None = None,
) -> list[TranscriptSegment]:
    emotions = emotions or {}
    segments: list[TranscriptSegment] = []
    for chunk in chunks:
        speaker = "SPEAKER_00"
        best_overlap = 0.0
        for turn in turns:
            overlap = overlap_seconds(chunk.start, chunk.end, turn.start, turn.end)
            if overlap > best_overlap:
                best_overlap = overlap
                speaker = turn.speaker
        emotion, emotion_confidence = emotions.get(chunk.id, ("neutral", 0.5))
        segments.append(
            TranscriptSegment(
                id=chunk.id,
                start=chunk.start,
                end=chunk.end,
                speaker=speaker,
                text=chunk.text.strip(),
                emotion=emotion,
                emotion_confidence=emotion_confidence,
                transcription_confidence=chunk.confidence,
                words=chunk.words,
            )
        )
    return segments


def build_speaker_summaries(
    segments: list[TranscriptSegment],
    duration_seconds: float,
) -> list[SpeakerSummary]:
    talk_seconds: dict[str, float] = defaultdict(float)
    segment_count: Counter[str] = Counter()
    emotions: dict[str, Counter[str]] = defaultdict(Counter)
    for segment in segments:
        talk_seconds[segment.speaker] += segment.end - segment.start
        segment_count[segment.speaker] += 1
        emotions[segment.speaker][segment.emotion] += 1

    return [
        SpeakerSummary(
            speaker=speaker,
            talk_seconds=round(seconds, 2),
            share=round(min(1.0, seconds / max(duration_seconds, 0.001)), 4),
            segment_count=segment_count[speaker],
            dominant_emotion=emotions[speaker].most_common(1)[0][0],
        )
        for speaker, seconds in sorted(talk_seconds.items())
    ]


def detect_issues(segments: list[TranscriptSegment]) -> list[AnalysisIssue]:
    issues: list[AnalysisIssue] = []
    negative = {"angry", "sad", "fear", "disgust", "frustrated"}
    for segment in segments:
        duration = segment.end - segment.start
        if segment.emotion in negative and segment.emotion_confidence >= 0.62:
            issues.append(
                AnalysisIssue(
                    id=str(uuid4()),
                    category="negative-emotion",
                    severity="warning",
                    start=segment.start,
                    end=segment.end,
                    message=f"{segment.speaker}: {segment.emotion} ({segment.emotion_confidence:.0%})",
                )
            )
        if duration >= 24:
            issues.append(
                AnalysisIssue(
                    id=str(uuid4()),
                    category="long-monologue",
                    severity="info",
                    start=segment.start,
                    end=segment.end,
                    message=f"Long turn lasting {duration:.1f} seconds",
                )
            )
        if segment.transcription_confidence < 0.55:
            issues.append(
                AnalysisIssue(
                    id=str(uuid4()),
                    category="low-confidence",
                    severity="info",
                    start=segment.start,
                    end=segment.end,
                    message=f"Low ASR confidence ({segment.transcription_confidence:.0%})",
                )
            )

    for current, following in zip(segments, segments[1:], strict=False):
        if current.speaker != following.speaker and following.start < current.end:
            issues.append(
                AnalysisIssue(
                    id=str(uuid4()),
                    category="interruptions",
                    severity="info",
                    start=following.start,
                    end=current.end,
                    message=f"{following.speaker} overlaps {current.speaker}",
                )
            )
    return issues
