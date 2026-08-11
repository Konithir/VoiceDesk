from __future__ import annotations

from typing import Protocol

from app.repository import RecordingRepository
from app.schemas import AnalysisResult


class AnalysisPipeline(Protocol):
    async def analyze(self, audio_path: str | None = None) -> AnalysisResult: ...


class AnalysisService:
    def __init__(
        self,
        repository: RecordingRepository,
        demo_pipeline: AnalysisPipeline,
        local_pipeline: AnalysisPipeline,
    ) -> None:
        self._repository = repository
        self._demo_pipeline = demo_pipeline
        self._local_pipeline = local_pipeline

    async def analyze(self, recording_id: str, audio_path: str | None, mode: str) -> None:
        await self._repository.set_processing(recording_id)
        pipeline = self._local_pipeline if mode == "local-ai" else self._demo_pipeline
        try:
            result = await pipeline.analyze(audio_path)
            await self._repository.set_completed(
                recording_id,
                duration_seconds=result.duration_seconds,
                model_name=result.model_name,
                result_json=result.model_dump(mode="json"),
            )
        except Exception as error:  # processing errors are stored for the polling client
            await self._repository.set_failed(recording_id, str(error))

    async def ensure_demo(self) -> None:
        if await self._repository.find_demo() is not None:
            return
        await self._repository.create(
            recording_id="demo-support-call",
            original_filename="support-call-04719.wav",
            stored_path=None,
            content_type="audio/wav",
            mode="demo",
            status="queued",
        )
        await self.analyze("demo-support-call", None, "demo")
