# Model training

The training directory contains executable scripts rather than model weights.

The LoRA script fine-tunes the query and value projections of Whisper attention layers. This keeps the number of trainable parameters small enough for a consumer GPU while retaining the original model. The evaluation script can run against either the base model or a saved adapter and records word error rate in JSON.

Default settings use a limited Common Voice subset so the pipeline can be exercised locally. Increase the sample limits for a real experiment and record the dataset revision, random seed and hardware together with the MLflow run.

Audio and transcripts can contain personal data. Do not put recordings, model weights or MLflow artifacts in Git.
