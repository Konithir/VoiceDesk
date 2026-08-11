from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import evaluate
import mlflow
import torch
from datasets import Audio, DatasetDict, load_dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)


@dataclass
class SpeechCollator:
    processor: WhisperProcessor
    decoder_start_token_id: int

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        input_features = [{"input_features": feature["input_features"]} for feature in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")
        label_features = [{"input_ids": feature["labels"]} for feature in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
        if (labels[:, 0] == self.decoder_start_token_id).all().cpu().item():
            labels = labels[:, 1:]
        batch["labels"] = labels
        return batch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune Whisper with LoRA adapters.")
    parser.add_argument("--dataset-name", default="mozilla-foundation/common_voice_17_0")
    parser.add_argument("--dataset-config", default="pl")
    parser.add_argument("--model-name", default="openai/whisper-small")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/whisper-small-pl-lora"))
    parser.add_argument("--text-column", default="sentence")
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--eval-split", default="validation")
    parser.add_argument("--max-train-samples", type=int, default=4_000)
    parser.add_argument("--max-eval-samples", type=int, default=500)
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    processor = WhisperProcessor.from_pretrained(
        args.model_name,
        language=args.dataset_config,
        task="transcribe",
    )
    model = WhisperForConditionalGeneration.from_pretrained(args.model_name)
    model.generation_config.language = args.dataset_config
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    model.config.use_cache = False
    model.enable_input_require_grads()

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        target_modules=["q_proj", "v_proj"],
        task_type=TaskType.SEQ_2_SEQ_LM,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    dataset = DatasetDict(
        {
            "train": load_dataset(
                args.dataset_name,
                args.dataset_config,
                split=f"{args.train_split}[:{args.max_train_samples}]",
            ),
            "eval": load_dataset(
                args.dataset_name,
                args.dataset_config,
                split=f"{args.eval_split}[:{args.max_eval_samples}]",
            ),
        }
    )
    dataset = dataset.cast_column("audio", Audio(sampling_rate=16_000))

    def prepare(example: dict[str, Any]) -> dict[str, Any]:
        audio = example["audio"]
        example["input_features"] = processor.feature_extractor(
            audio["array"],
            sampling_rate=audio["sampling_rate"],
        ).input_features[0]
        example["labels"] = processor.tokenizer(example[args.text_column]).input_ids
        return example

    remove_columns = dataset["train"].column_names
    dataset = dataset.map(prepare, remove_columns=remove_columns, num_proc=1)
    collator = SpeechCollator(
        processor=processor,
        decoder_start_token_id=model.config.decoder_start_token_id,
    )
    wer_metric = evaluate.load("wer")

    def compute_metrics(prediction: Any) -> dict[str, float]:
        predictions = prediction.predictions
        if isinstance(predictions, tuple):
            predictions = predictions[0]
        labels = prediction.label_ids
        labels[labels == -100] = processor.tokenizer.pad_token_id
        predicted_text = processor.tokenizer.batch_decode(predictions, skip_special_tokens=True)
        reference_text = processor.tokenizer.batch_decode(labels, skip_special_tokens=True)
        return {"wer": 100 * wer_metric.compute(predictions=predicted_text, references=reference_text)}

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
        gradient_checkpointing=True,
        fp16=torch.cuda.is_available(),
        eval_strategy="steps",
        save_strategy="steps",
        logging_steps=25,
        eval_steps=250,
        save_steps=250,
        predict_with_generate=True,
        generation_max_length=225,
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        remove_unused_columns=False,
        report_to=["mlflow"],
        seed=args.seed,
    )
    mlflow.set_experiment("voicedesk-whisper-lora")
    with mlflow.start_run():
        mlflow.log_params(
            {
                "dataset": args.dataset_name,
                "dataset_config": args.dataset_config,
                "base_model": args.model_name,
                "lora_rank": 16,
                "train_samples": args.max_train_samples,
                "eval_samples": args.max_eval_samples,
            }
        )
        trainer = Seq2SeqTrainer(
            args=training_args,
            model=model,
            train_dataset=dataset["train"],
            eval_dataset=dataset["eval"],
            data_collator=collator,
            compute_metrics=compute_metrics,
            processing_class=processor,
        )
        train_result = trainer.train()
        trainer.save_model()
        processor.save_pretrained(args.output_dir)
        mlflow.log_metrics({key: float(value) for key, value in train_result.metrics.items()})
        mlflow.log_artifacts(str(args.output_dir), artifact_path="lora-adapter")


if __name__ == "__main__":
    main()
