from __future__ import annotations

import asyncio
import math
from pathlib import Path
from typing import Any

from app.config import Settings
from app.schemas import AnalysisResult, WordTimestamp
from app.services.analysis import assign_speakers, build_speaker_summaries, detect_issues
from app.services.types import SpeakerTurn, TranscriptionChunk

EMOTION_LABELS = {
    "ang": "angry",
    "anger": "angry",
    "hap": "positive",
    "happy": "positive",
    "neu": "neutral",
    "neutral": "neutral",
    "sad": "sad",
}


def _resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def _resolve_compute_type(requested: str, device: str) -> str:
    if requested != "auto":
        return requested
    return "float16" if device == "cuda" else "int8"


class LocalAiPipeline:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    async def analyze(self, audio_path: str | None = None) -> AnalysisResult:
        if not audio_path:
            raise ValueError("Local AI analysis requires an audio file")
        return await asyncio.to_thread(self._analyze_sync, Path(audio_path))

    def _analyze_sync(self, audio_path: Path) -> AnalysisResult:
        if not self._settings.huggingface_token:
            raise RuntimeError("Speaker diarization requires VOICEDESK_HUGGINGFACE_TOKEN and accepted pyannote model conditions")

        try:
            import librosa
            import numpy as np
            import torch
            from faster_whisper import WhisperModel
            from pyannote.audio import Pipeline
            from transformers import pipeline as transformers_pipeline
        except ImportError as error:
            raise RuntimeError("Local AI dependencies are missing. Install them with: pip install -e .[ai]") from error

        device = _resolve_device(self._settings.whisper_device)
        compute_type = _resolve_compute_type(self._settings.whisper_compute_type, device)
        whisper = WhisperModel(
            self._settings.whisper_model,
            device=device,
            compute_type=compute_type,
        )
        raw_segments, info = whisper.transcribe(
            str(audio_path),
            language=None,
            word_timestamps=True,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 450},
            beam_size=5,
        )
        chunks: list[TranscriptionChunk] = []
        for index, segment in enumerate(raw_segments):
            probability = max(0.0, min(1.0, math.exp(float(segment.avg_logprob))))
            words = [
                WordTimestamp(
                    word=word.word.strip(),
                    start=round(float(word.start), 3),
                    end=round(float(word.end), 3),
                    probability=round(float(word.probability), 4),
                )
                for word in (segment.words or [])
            ]
            chunks.append(
                TranscriptionChunk(
                    id=f"segment-{index + 1:04}",
                    start=float(segment.start),
                    end=float(segment.end),
                    text=segment.text.strip(),
                    confidence=probability,
                    words=words,
                )
            )

        diarization = Pipeline.from_pretrained(
            self._settings.diarization_model,
            token=self._settings.huggingface_token,
        )
        diarization.to(torch.device(device))
        diarization_result = diarization(str(audio_path))
        annotation = getattr(diarization_result, "speaker_diarization", diarization_result)
        turns = [
            SpeakerTurn(start=float(turn.start), end=float(turn.end), speaker=str(speaker))
            for turn, _track, speaker in annotation.itertracks(yield_label=True)
        ]

        audio, sample_rate = librosa.load(str(audio_path), sr=16_000, mono=True)
        duration = float(librosa.get_duration(y=audio, sr=sample_rate))
        emotion_pipeline = transformers_pipeline(
            "audio-classification",
            model=self._settings.emotion_model,
            device=0 if device == "cuda" else -1,
        )
        emotions: dict[str, tuple[str, float]] = {}
        for chunk in chunks:
            start_index = max(0, int(chunk.start * sample_rate))
            end_index = min(len(audio), int(chunk.end * sample_rate))
            sample = audio[start_index:end_index]
            if len(sample) < sample_rate // 2:
                emotions[chunk.id] = ("neutral", 0.5)
                continue
            prediction: list[dict[str, Any]] = emotion_pipeline(
                {"array": sample, "sampling_rate": sample_rate},
                top_k=1,
            )
            best = prediction[0]
            label = EMOTION_LABELS.get(str(best["label"]).lower(), str(best["label"]).lower())
            emotions[chunk.id] = (label, float(best["score"]))

        segments = assign_speakers(chunks, turns, emotions)
        waveform = self._waveform(audio, np)
        average_confidence = sum(item.transcription_confidence for item in segments) / len(segments) if segments else 0.0
        return AnalysisResult(
            duration_seconds=round(duration, 3),
            language=str(info.language),
            transcript=" ".join(segment.text for segment in segments),
            segments=segments,
            speakers=build_speaker_summaries(segments, duration),
            issues=detect_issues(segments),
            waveform=waveform,
            model_name=f"faster-whisper/{self._settings.whisper_model}",
            diarization_model=self._settings.diarization_model,
            average_confidence=round(average_confidence, 4),
        )

    @staticmethod
    def _waveform(audio: Any, np: Any, buckets: int = 160) -> list[float]:
        if len(audio) == 0:
            return [0.0] * buckets
        chunks = np.array_split(audio, buckets)
        values = [float(np.sqrt(np.mean(np.square(chunk)))) if len(chunk) else 0.0 for chunk in chunks]
        maximum = max(values) or 1.0
        return [round(value / maximum, 4) for value in values]
