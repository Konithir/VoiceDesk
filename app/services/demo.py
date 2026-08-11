from __future__ import annotations

import math

from app.schemas import AnalysisResult, WordTimestamp
from app.services.analysis import assign_speakers, build_speaker_summaries, detect_issues
from app.services.types import SpeakerTurn, TranscriptionChunk

DEMO_LINES = [
    (2.3, 10.8, "SPEAKER_00", "Dzień dobry, w czym mogę dzisiaj pomóc?", "neutral", 0.91, 0.96),
    (
        11.1,
        27.6,
        "SPEAKER_01",
        "Dzień dobry. Trzeci raz kontaktuję się w sprawie podwójnie naliczonej opłaty za abonament.",
        "frustrated",
        0.88,
        0.93,
    ),
    (
        28.0,
        46.2,
        "SPEAKER_00",
        "Rozumiem. Sprawdzę obie transakcje. Proszę podać cztery ostatnie cyfry numeru faktury.",
        "neutral",
        0.86,
        0.94,
    ),
    (46.5, 54.9, "SPEAKER_01", "To cztery siedem jeden dziewięć.", "neutral", 0.79, 0.89),
    (
        56.0,
        82.8,
        "SPEAKER_00",
        "Widzę dwie płatności z tego samego dnia. Jedna została zaksięgowana automatycznie, a druga wymaga zwrotu.",
        "neutral",
        0.92,
        0.96,
    ),
    (
        83.1,
        101.5,
        "SPEAKER_01",
        "Dlaczego nikt nie zauważył tego wcześniej? Poprzednio usłyszałem, że wszystko jest w porządku.",
        "angry",
        0.81,
        0.91,
    ),
    (
        101.2,
        124.7,
        "SPEAKER_00",
        "Ma pan rację, poprzednia odpowiedź była nieprawidłowa. Mogę teraz zlecić zwrot i oznaczyć sprawę jako pilną.",
        "calm",
        0.83,
        0.95,
    ),
    (
        125.0,
        143.4,
        "SPEAKER_01",
        "Proszę to zrobić. Chcę też otrzymać potwierdzenie na adres e-mail.",
        "neutral",
        0.87,
        0.94,
    ),
    (
        144.0,
        169.8,
        "SPEAKER_00",
        "Zwrot został zlecony. Powinien pojawić się na koncie w ciągu trzech dni roboczych. Potwierdzenie wysłałem przed chwilą.",
        "positive",
        0.77,
        0.96,
    ),
    (
        170.2,
        181.9,
        "SPEAKER_01",
        "Dobrze, wiadomość już dotarła. Dziękuję za konkretne rozwiązanie.",
        "positive",
        0.85,
        0.95,
    ),
    (182.2, 190.0, "SPEAKER_00", "Czy mogę pomóc jeszcze w innej sprawie?", "neutral", 0.89, 0.97),
    (190.4, 195.7, "SPEAKER_01", "Nie, to wszystko.", "neutral", 0.90, 0.97),
    (196.0, 204.5, "SPEAKER_00", "Dziękuję za rozmowę. Życzę spokojnego dnia.", "positive", 0.82, 0.98),
]


def _words(text: str, start: float, end: float, confidence: float) -> list[WordTimestamp]:
    values = text.split()
    step = (end - start) / max(len(values), 1)
    return [
        WordTimestamp(
            word=value,
            start=round(start + index * step, 2),
            end=round(start + (index + 1) * step, 2),
            probability=confidence,
        )
        for index, value in enumerate(values)
    ]


class DemoPipeline:
    async def analyze(self, _: str | None = None) -> AnalysisResult:
        chunks = [
            TranscriptionChunk(
                id=f"segment-{index + 1:02}",
                start=start,
                end=end,
                text=text,
                confidence=asr_confidence,
                words=_words(text, start, end, asr_confidence),
            )
            for index, (start, end, _speaker, text, _emotion, _emotion_confidence, asr_confidence)
            in enumerate(DEMO_LINES)
        ]
        turns = [
            SpeakerTurn(start=start, end=end, speaker=speaker)
            for start, end, speaker, _text, _emotion, _emotion_confidence, _asr_confidence in DEMO_LINES
        ]
        emotions = {
            f"segment-{index + 1:02}": (emotion, emotion_confidence)
            for index, (_start, _end, _speaker, _text, emotion, emotion_confidence, _asr_confidence)
            in enumerate(DEMO_LINES)
        }
        segments = assign_speakers(chunks, turns, emotions)
        duration = 208.0
        waveform = [
            round(0.12 + abs(math.sin(index * 0.47)) * 0.62 + abs(math.sin(index * 0.13)) * 0.18, 4)
            for index in range(160)
        ]
        average_confidence = sum(item.transcription_confidence for item in segments) / len(segments)
        return AnalysisResult(
            duration_seconds=duration,
            language="pl",
            transcript=" ".join(segment.text for segment in segments),
            segments=segments,
            speakers=build_speaker_summaries(segments, duration),
            issues=detect_issues(segments),
            waveform=waveform,
            model_name="faster-whisper/small",
            diarization_model="pyannote/speaker-diarization-3.1",
            average_confidence=round(average_confidence, 4),
        )
