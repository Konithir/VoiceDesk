from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.models import Recording


class RecordingRepository:
    def __init__(self, sessions: async_sessionmaker[AsyncSession]) -> None:
        self._sessions = sessions

    async def create(
        self,
        *,
        original_filename: str,
        stored_path: str | None,
        content_type: str,
        mode: str,
        status: str = "queued",
        recording_id: str | None = None,
    ) -> Recording:
        recording = Recording(
            id=recording_id or str(uuid4()),
            original_filename=original_filename,
            stored_path=stored_path,
            content_type=content_type,
            status=status,
            mode=mode,
        )
        async with self._sessions() as session:
            session.add(recording)
            await session.commit()
            await session.refresh(recording)
        return recording

    async def get(self, recording_id: str) -> Recording | None:
        async with self._sessions() as session:
            return await session.get(Recording, recording_id)

    async def list(self, limit: int = 30) -> list[Recording]:
        statement = select(Recording).order_by(Recording.created_at.desc()).limit(limit)
        async with self._sessions() as session:
            return list((await session.scalars(statement)).all())

    async def find_demo(self) -> Recording | None:
        statement = select(Recording).where(Recording.id == "demo-support-call")
        async with self._sessions() as session:
            recording: Recording | None = await session.scalar(statement)
            return recording

    async def set_processing(self, recording_id: str) -> None:
        await self._update(recording_id, status="processing", error_message=None)

    async def set_completed(
        self,
        recording_id: str,
        *,
        duration_seconds: float,
        model_name: str,
        result_json: dict[str, Any],
    ) -> None:
        await self._update(
            recording_id,
            status="completed",
            duration_seconds=duration_seconds,
            model_name=model_name,
            result_json=result_json,
            completed_at=datetime.now(UTC),
            error_message=None,
        )

    async def set_failed(self, recording_id: str, message: str) -> None:
        await self._update(
            recording_id,
            status="failed",
            error_message=message[:2000],
            completed_at=datetime.now(UTC),
        )

    async def _update(self, recording_id: str, **values: object) -> None:
        async with self._sessions() as session:
            recording = await session.get(Recording, recording_id)
            if recording is None:
                raise LookupError(f"Recording {recording_id} does not exist")
            for name, value in values.items():
                setattr(recording, name, value)
            await session.commit()
