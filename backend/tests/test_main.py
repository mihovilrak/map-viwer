"""Tests for application factory, health endpoint and lifespan."""

from __future__ import annotations

import asyncio
import logging
from unittest import mock

import pytest
from fastapi.testclient import TestClient

from app import __version__, main
from app.core import config
from app.services.ingestion_job import IngestionJobService
from app.services.toolbox.runs import RunStore


def test_health(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_openapi_has_routes(client: TestClient) -> None:
    schema = client.get("/openapi.json").json()
    assert schema["info"]["version"] == __version__
    paths = schema["paths"]
    assert "/api/layers/upload" in paths
    assert "/api/layers/{layer_id}" in paths
    assert "/tiles/vector/{layer_id}/{z}/{x}/{y}.pbf" in paths
    assert "/tiles/raster/{layer_id}/{z}/{x}/{y}.png" in paths
    assert "/api/tools/{tool_id}/run" in paths
    assert "/api/pipelines/run" in paths


@pytest.mark.parametrize(
    ("origin", "allowed"),
    [("http://testserver", True), ("https://evil.example", False)],
)
def test_cors_uses_configured_origins(
    settings: config.Settings,
    monkeypatch: pytest.MonkeyPatch,
    origin: str,
    allowed: bool,
) -> None:
    monkeypatch.setattr(config, "get_settings", lambda: settings)
    resp = TestClient(main.create_app()).options(
        "/health",
        headers={"Origin": origin, "Access-Control-Request-Method": "GET"},
    )
    assert (resp.headers.get("access-control-allow-origin") == origin) is allowed


def test_lifespan_opens_and_closes_pool(
    settings: config.Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    jobs = IngestionJobService(settings)
    stale = jobs.create_job(
        upload_id="0" * 32, filename="a.geojson", kind="vector", layer_name="a"
    )
    run = RunStore(settings.runs_dir).create("buffer", "Buffer")
    orphan = settings.uploads_dir / ("1" * 32)
    orphan.mkdir()
    monkeypatch.setattr(config, "get_settings", lambda: settings)
    pool = mock.MagicMock()
    with mock.patch.object(main, "create_pool", return_value=pool) as create:
        app = main.create_app()
        with TestClient(app) as tc:
            assert app.state.pool is pool
            assert tc.get(f"/api/tools/runs/{run.id}").json()["status"] == "failed"
            assert tc.get("/health").status_code == 200
    create.assert_called_once_with(settings)
    pool.open.assert_called_once_with(wait=False)
    pool.close.assert_called_once()
    assert app.state.pool is None
    assert jobs.get_job(stale["job_id"])["status"] == "failed"
    assert not orphan.exists()


def test_housekeeping_survives_errors(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    jobs = mock.MagicMock()
    jobs.purge_finished_jobs.side_effect = [3, RuntimeError("disk"), 0]
    sleeps = 0

    async def fake_sleep(_: float) -> None:
        nonlocal sleeps
        sleeps += 1
        if sleeps == 3:
            raise asyncio.CancelledError

    monkeypatch.setattr(main.asyncio, "sleep", fake_sleep)
    caplog.set_level(logging.INFO, logger="app.main")
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(main._housekeeping(jobs, 24))
    assert jobs.purge_finished_jobs.call_count == 3
    jobs.purge_finished_jobs.assert_called_with(24)
    assert "Purged 3" in caplog.text
    assert "housekeeping failed" in caplog.text


def test_tool_housekeeping_survives_errors(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    runner = mock.MagicMock()
    runner.housekeeping.side_effect = [RuntimeError("database"), None]
    sleep = mock.AsyncMock(side_effect=[None, asyncio.CancelledError])
    monkeypatch.setattr(main.asyncio, "sleep", sleep)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(main._tool_housekeeping(runner, mock.MagicMock()))
    assert runner.housekeeping.call_count == 2
    assert "Tool housekeeping failed" in caplog.text


def test_pool_missing_returns_503(settings: config.Settings) -> None:
    app = main.create_app()
    app.dependency_overrides[config.get_settings] = lambda: settings
    tc = TestClient(app)  # lifespan not run: no pool on app.state
    assert tc.get("/api/layers").status_code == 503
