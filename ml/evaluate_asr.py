from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import evaluate
import torch
from datasets import Audio, load_dataset
from peft import PeftConfig, PeftModel
from transformers import WhisperForConditionalGeneration, WhisperProcessor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Whisper or saved LoRA adapters.")
    parser.add_argument("--model-path", default="openai/whisper-small")
    parser.add_argument("--dataset-name", default="mozilla-foundation/common_voice_17_0")
    parser.add_argument("--dataset-config", default="pl")
    parser.add_argument("--split", default="test")
    parser.add_argument("--text-column", default="sentence")
    parser.add_argument("--max-samples", type=int, default=500)
    parser.add_argument("--output", type=Path, default=Path("artifacts/evaluation.json"))
    return parser.parse_args()


def load_model(model_path: str) -> tuple[WhisperForConditionalGeneration, WhisperProcessor]:
    path = Path(model_path)
    if path.exists() and (path / "adapter_config.json").exists():
        peft_config = PeftConfig.from_pretrained(path)
        base = WhisperForConditionalGeneration.from_pretrained(peft_config.base_model_name_or_path)
        model = PeftModel.from_pretrained(base, path).merge_and_unload()
        processor = WhisperProcessor.from_pretrained(path)
        return model, processor
    return (
        WhisperForConditionalGeneration.from_pretrained(model_path),
        WhisperProcessor.from_pretrained(model_path),
    )


def main() -> None:
    args = parse_args()
    model, processor = load_model(args.model_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    model.generation_config.language = args.dataset_config
    model.generation_config.task = "transcribe"

    dataset = load_dataset(
        args.dataset_name,
        args.dataset_config,
        split=f"{args.split}[:{args.max_samples}]",
    ).cast_column("audio", Audio(sampling_rate=16_000))
    predictions: list[str] = []
    references: list[str] = []

    for example in dataset:
        audio: dict[str, Any] = example["audio"]
        features = processor.feature_extractor(
            audio["array"],
            sampling_rate=audio["sampling_rate"],
            return_tensors="pt",
        ).input_features.to(device)
        with torch.inference_mode():
            generated = model.generate(features, max_new_tokens=225)
        predictions.append(processor.tokenizer.batch_decode(generated, skip_special_tokens=True)[0])
        references.append(str(example[args.text_column]))

    wer = float(evaluate.load("wer").compute(predictions=predictions, references=references))
    result = {
        "model": args.model_path,
        "dataset": args.dataset_name,
        "dataset_config": args.dataset_config,
        "split": args.split,
        "samples": len(predictions),
        "wer": wer,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
