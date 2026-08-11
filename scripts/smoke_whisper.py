from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run faster-whisper on one audio file.")
    parser.add_argument("audio", type=Path)
    parser.add_argument("--model", default="tiny")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--compute-type", default="int8")
    return parser.parse_args()


def main() -> None:
    from faster_whisper import WhisperModel

    args = parse_args()
    if not args.audio.is_file():
        raise SystemExit(f"Audio file not found: {args.audio}")

    model = WhisperModel(args.model, device=args.device, compute_type=args.compute_type)
    raw_segments, info = model.transcribe(str(args.audio), beam_size=3, word_timestamps=True, vad_filter=True)
    segments = list(raw_segments)
    if not segments:
        raise SystemExit("Whisper did not find speech in the recording")

    result = {
        "language": info.language,
        "language_probability": round(float(info.language_probability), 4),
        "text": " ".join(segment.text.strip() for segment in segments),
        "segments": [
            {
                "start": round(float(segment.start), 3),
                "end": round(float(segment.end), 3),
                "text": segment.text.strip(),
                "words": [
                    {
                        "word": word.word.strip(),
                        "start": round(float(word.start), 3),
                        "end": round(float(word.end), 3),
                        "probability": round(float(word.probability), 4),
                    }
                    for word in (segment.words or [])
                ],
            }
            for segment in segments
        ],
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
