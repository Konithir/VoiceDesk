# Architecture

VoiceDesk keeps model integrations behind one analysis-pipeline contract. HTTP and persistence code do not import model packages. This lets the normal application and CI run without CUDA, PyTorch or downloaded weights.

~~~mermaid
flowchart LR
    Browser[Browser workspace] --> API[FastAPI]
    API --> DB[(SQLite / PostgreSQL)]
    API --> Files[Uploaded audio]
    API --> Pipeline{Processing mode}
    Pipeline --> Demo[Seeded demo result]
    Pipeline --> ASR[faster-whisper + VAD]
    ASR --> Diarization[pyannote]
    Diarization --> Alignment[time-overlap alignment]
    Alignment --> Emotion[Wav2Vec2 emotion]
    Emotion --> Result[segments, speakers, issues]
    Result --> DB
    Training[Whisper LoRA training] --> MLflow[MLflow runs]
~~~

## Model boundary

The local pipeline loads three independent model families:

- Whisper produces text, word timestamps, language detection and segment confidence;
- pyannote produces speaker-labelled time ranges;
- Wav2Vec2 receives each aligned audio range and produces an acoustic-emotion label.

Speaker assignment is deterministic. For every transcription segment, VoiceDesk calculates its overlap with all diarization turns and selects the speaker with the largest overlap. This behaviour has a unit test and can be changed without retraining a model.

## Persistence

The recordings table stores file metadata, processing status and the completed analysis as JSON. Original audio remains in the configured upload directory. Docker Compose uses a named volume for recordings and PostgreSQL for metadata.

The current processing task runs as a FastAPI background task. A deployment that handles concurrent long recordings should replace it with a durable queue such as Celery or AWS Batch without changing the pipeline interface.

## Demo and local processing

Demo mode is not presented as model output. It exists so the complete interface and API can be reviewed without accepting external model licenses or downloading weights.

Local AI mode requires the optional dependencies and a Hugging Face token for the gated pyannote model. It does not call OpenAI, Azure OpenAI or another hosted inference API.
