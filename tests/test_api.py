from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def create_test_client(tmp_path: Path) -> TestClient:
    settings = Settings(
        mode="demo",
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'test.db'}",
        upload_dir=tmp_path / "uploads",
    )
    return TestClient(create_app(settings))


def test_demo_recording_is_seeded(tmp_path: Path) -> None:
    with create_test_client(tmp_path) as client:
        response = client.post("/api/recordings/demo")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "completed"
    assert payload["result"]["model_name"] == "faster-whisper/small"


def test_upload_rejects_non_audio_extension(tmp_path: Path) -> None:
    with create_test_client(tmp_path) as client:
        response = client.post(
            "/api/recordings",
            files={"file": ("notes.txt", b"not audio", "text/plain")},
        )

    assert response.status_code == 415


def test_upload_is_processed_in_demo_mode(tmp_path: Path) -> None:
    with create_test_client(tmp_path) as client:
        response = client.post(
            "/api/recordings",
            files={"file": ("call.wav", b"RIFFdemo", "audio/wav")},
            data={"mode": "demo"},
        )
        recording_id = response.json()["id"]
        completed = client.get(f"/api/recordings/{recording_id}")

    assert response.status_code == 201
    assert completed.json()["status"] == "completed"
    assert completed.json()["result"]["segments"]
