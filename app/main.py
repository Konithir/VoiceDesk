from __future__ import annotations

import importlib.util
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated
from uuid import uuid4

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import Settings, get_settings
from app.database import Database
from app.models import Recording
from app.repository import RecordingRepository
from app.schemas import AnalysisResult, ModelConfiguration, RecordingResponse
from app.services.demo import DemoPipeline
from app.services.local_ai import LocalAiPipeline
from app.services.processing import AnalysisService

STATIC_DIR = Path(__file__).parent / "static"
ALLOWED_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".webm", ".mp4"}


def _to_response(recording: Recording) -> RecordingResponse:
    result = AnalysisResult.model_validate(recording.result_json) if recording.result_json else None
    return RecordingResponse(
        id=recording.id,
        original_filename=recording.original_filename,
        content_type=recording.content_type,
        status=recording.status,
        mode=recording.mode,
        language=recording.language,
        duration_seconds=recording.duration_seconds,
        model_name=recording.model_name,
        error_message=recording.error_message,
        created_at=recording.created_at,
        completed_at=recording.completed_at,
        result=result,
    )


def _gpu_available() -> bool:
    if importlib.util.find_spec("torch") is None:
        return False
    import torch

    return bool(torch.cuda.is_available())


def create_app(settings: Settings | None = None) -> FastAPI:
    application_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        application_settings.upload_dir.mkdir(parents=True, exist_ok=True)
        database = Database(application_settings.database_url)
        await database.initialize()
        repository = RecordingRepository(database.sessions)
        service = AnalysisService(
            repository,
            demo_pipeline=DemoPipeline(),
            local_pipeline=LocalAiPipeline(application_settings),
        )
        app.state.database = database
        app.state.repository = repository
        app.state.analysis_service = service
        await service.ensure_demo()
        yield
        await database.dispose()

    app = FastAPI(
        title="VoiceDesk API",
        version="0.1.0",
        description="Whisper transcription, speaker diarization and audio emotion analysis.",
        lifespan=lifespan,
    )
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "mode": application_settings.mode}

    @app.get("/api/configuration", response_model=ModelConfiguration)
    async def configuration() -> ModelConfiguration:
        return ModelConfiguration(
            mode=application_settings.mode,
            whisper_model=application_settings.whisper_model,
            diarization_model=application_settings.diarization_model,
            emotion_model=application_settings.emotion_model,
            gpu_available=_gpu_available(),
        )

    @app.get("/api/recordings", response_model=list[RecordingResponse])
    async def list_recordings(request: Request) -> list[RecordingResponse]:
        repository: RecordingRepository = request.app.state.repository
        return [_to_response(item) for item in await repository.list()]

    @app.get("/api/recordings/{recording_id}", response_model=RecordingResponse)
    async def get_recording(recording_id: str, request: Request) -> RecordingResponse:
        repository: RecordingRepository = request.app.state.repository
        recording = await repository.get(recording_id)
        if recording is None:
            raise HTTPException(status_code=404, detail="Recording not found")
        return _to_response(recording)

    @app.post("/api/recordings/demo", response_model=RecordingResponse)
    async def get_demo_recording(request: Request) -> RecordingResponse:
        repository: RecordingRepository = request.app.state.repository
        recording = await repository.find_demo()
        if recording is None:
            raise HTTPException(status_code=503, detail="Demo recording is not ready")
        return _to_response(recording)

    @app.post("/api/recordings", response_model=RecordingResponse, status_code=201)
    async def upload_recording(
        request: Request,
        background_tasks: BackgroundTasks,
        file: Annotated[UploadFile, File()],
        mode: Annotated[str | None, Form()] = None,
    ) -> RecordingResponse:
        requested_mode = mode or application_settings.mode
        if requested_mode not in {"demo", "local-ai"}:
            raise HTTPException(status_code=422, detail="Mode must be demo or local-ai")

        original_name = Path(file.filename or "recording.wav").name
        extension = Path(original_name).suffix.lower()
        if extension not in ALLOWED_EXTENSIONS:
            allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
            raise HTTPException(status_code=415, detail=f"Unsupported audio format. Allowed: {allowed}")

        recording_id = str(uuid4())
        stored_path = application_settings.upload_dir / f"{recording_id}{extension}"
        maximum_bytes = application_settings.max_upload_mb * 1024 * 1024
        written = 0
        try:
            with stored_path.open("wb") as output:
                while chunk := await file.read(1024 * 1024):
                    written += len(chunk)
                    if written > maximum_bytes:
                        raise HTTPException(
                            status_code=413,
                            detail=f"Recording exceeds {application_settings.max_upload_mb} MB",
                        )
                    output.write(chunk)
        except Exception:
            stored_path.unlink(missing_ok=True)
            raise
        finally:
            await file.close()

        repository: RecordingRepository = request.app.state.repository
        recording = await repository.create(
            recording_id=recording_id,
            original_filename=original_name,
            stored_path=str(stored_path),
            content_type=file.content_type or "application/octet-stream",
            mode=requested_mode,
        )
        service: AnalysisService = request.app.state.analysis_service
        background_tasks.add_task(service.analyze, recording.id, str(stored_path), requested_mode)
        return _to_response(recording)

    return app


app = create_app()
