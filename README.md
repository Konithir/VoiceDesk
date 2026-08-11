# VoiceDesk

[![ci](https://github.com/Konithir/VoiceDesk/actions/workflows/ci.yml/badge.svg)](https://github.com/Konithir/VoiceDesk/actions/workflows/ci.yml)

VoiceDesk analyses recorded conversations. It transcribes speech with Whisper, separates speakers with pyannote and classifies acoustic emotion for individual turns. The result is presented as an aligned timeline with word timestamps, speaker share, confidence values and moments that may need review.

![VoiceDesk conversation analysis](docs/images/voicedesk-dashboard.png)

The application has two processing modes:

- **demo** loads a fixed support-call analysis and does not download model weights;
- **local-ai** processes an uploaded recording with the installed models.

The demo result is clearly marked in the interface. The local pipeline contains the actual model integrations and can run without an external AI API.

## Processing pipeline

1. faster-whisper transcribes the recording with word timestamps and Silero VAD filtering.
2. pyannote/speaker-diarization-3.1 detects speaker turns.
3. Transcript segments are assigned to the speaker with the largest time overlap.
4. wav2vec2-base-superb-er classifies emotion from the audio of each segment.
5. VoiceDesk calculates speaker share, average ASR confidence and review flags.

The repository also contains a Whisper LoRA training script and a separate evaluation command that calculates word error rate (WER).

## Stack

| Area | Technology |
| --- | --- |
| API | Python 3.12, FastAPI, Pydantic |
| Persistence | SQLAlchemy 2, SQLite locally, PostgreSQL in Docker |
| Transcription | faster-whisper, CTranslate2, Silero VAD |
| Diarization | pyannote.audio |
| Audio classification | PyTorch, Hugging Face Transformers, Wav2Vec2 |
| Fine-tuning | Whisper, PEFT / LoRA, Hugging Face Datasets, MLflow |
| Frontend | HTML, CSS and JavaScript served by FastAPI |
| Delivery | Docker Compose, GitHub Actions |
| Tests | pytest, FastAPI TestClient |

## Run the application

Requirements: Python 3.12 or newer.

~~~powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
voicedesk
~~~

Open http://localhost:8090. The application starts in demo mode and seeds one analysed conversation.

## Run the local AI pipeline

Install the optional model dependencies:

~~~powershell
python -m pip install -e ".[ai]"
~~~

Accept the conditions for the pyannote/speaker-diarization-3.1 model on Hugging Face and create a read token. Then copy .env.example to .env and set:

~~~text
VOICEDESK_MODE=local-ai
VOICEDESK_HUGGINGFACE_TOKEN=hf_...
~~~

Start the application and upload a WAV, MP3, M4A, FLAC, OGG or WebM file. A CUDA GPU is recommended. The default Whisper small model also runs on CPU using int8 computation, but processing is slower.

Model weights are downloaded by their respective libraries on the first run and are not stored in this repository.

To check the transcription integration separately, run faster-whisper on a single recording:

~~~powershell
python scripts/smoke_whisper.py .\recording.wav --model tiny --device cpu --compute-type int8
~~~

The command prints the detected language, transcript, segment boundaries and word timestamps as JSON.

## Fine-tune Whisper

The training script uses Common Voice and applies LoRA adapters to the attention projections of Whisper:

~~~powershell
python -m pip install -e ".[ai,training]"
python ml/train_whisper_lora.py --dataset-name mozilla-foundation/common_voice_17_0 --dataset-config pl --model-name openai/whisper-small --output-dir artifacts/whisper-small-pl-lora
~~~

Training writes metrics and parameters to MLflow. The evaluation script loads either the base model or saved adapters and reports WER:

~~~powershell
python ml/evaluate_asr.py --model-path artifacts/whisper-small-pl-lora --dataset-name mozilla-foundation/common_voice_17_0 --dataset-config pl
~~~

The scripts use explicit train and validation splits, resample audio to 16 kHz and keep model artifacts outside Git.

## API

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | /api/health | health and active processing mode |
| GET | /api/configuration | configured model names and CUDA availability |
| GET | /api/recordings | recent recordings |
| GET | /api/recordings/{id} | recording status and analysis |
| POST | /api/recordings | upload and schedule a recording |
| POST | /api/recordings/demo | return the seeded demonstration |

## Tests

~~~powershell
pytest
ruff check .
~~~

Tests cover speaker alignment, talk-time aggregation, issue detection, the demonstration pipeline and the HTTP upload flow. CI installs only the core and development dependencies; large model weights are not downloaded.

## Docker

~~~powershell
docker compose up --build
~~~

The compose stack runs VoiceDesk with PostgreSQL in demo mode. To run local AI inside a container, use the optional GPU image and provide the Hugging Face token through environment configuration.

## License

The repository is public for viewing and evaluation. The code may not be copied, modified, deployed or redistributed without written permission. See [LICENSE](LICENSE).
