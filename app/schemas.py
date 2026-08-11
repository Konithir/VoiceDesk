from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class WordTimestamp(BaseModel):
    word: str
    start: float
    end: float
    probability: float = Field(ge=0, le=1)


class TranscriptSegment(BaseModel):
    id: str
    start: float
    end: float
    speaker: str
    text: str
    emotion: str
    emotion_confidence: float = Field(ge=0, le=1)
    transcription_confidence: float = Field(ge=0, le=1)
    words: list[WordTimestamp] = Field(default_factory=list)


class AnalysisIssue(BaseModel):
    id: str
    category: Literal["interruptions", "negative-emotion", "long-monologue", "low-confidence"]
    severity: Literal["info", "warning"]
    start: float
    end: float
    message: str


class SpeakerSummary(BaseModel):
    speaker: str
    talk_seconds: float
    share: float = Field(ge=0, le=1)
    segment_count: int
    dominant_emotion: str


class AnalysisResult(BaseModel):
    duration_seconds: float
    language: str
    transcript: str
    segments: list[TranscriptSegment]
    speakers: list[SpeakerSummary]
    issues: list[AnalysisIssue]
    waveform: list[float]
    model_name: str
    diarization_model: str
    average_confidence: float = Field(ge=0, le=1)


class RecordingResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    original_filename: str
    content_type: str
    status: str
    mode: str
    language: str
    duration_seconds: float | None
    model_name: str | None
    error_message: str | None
    created_at: datetime
    completed_at: datetime | None
    result: AnalysisResult | None = None


class ModelConfiguration(BaseModel):
    mode: str
    whisper_model: str
    diarization_model: str
    emotion_model: str
    gpu_available: bool
