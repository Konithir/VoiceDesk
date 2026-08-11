import pytest

from app.services.demo import DemoPipeline


@pytest.mark.asyncio
async def test_demo_pipeline_returns_realistic_analysis() -> None:
    result = await DemoPipeline().analyze()

    assert result.duration_seconds > 180
    assert len(result.segments) >= 10
    assert {speaker.speaker for speaker in result.speakers} == {"SPEAKER_00", "SPEAKER_01"}
    assert any(issue.category == "negative-emotion" for issue in result.issues)
    assert result.average_confidence > 0.8
