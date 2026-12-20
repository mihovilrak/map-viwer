import json

import pytest

from app.services.ingestion_job import IngestionJobService


@pytest.fixture
def jobs(settings) -> IngestionJobService:
    return IngestionJobService(settings)


def _create(jobs: IngestionJobService) -> str:
    job = jobs.create_job(
        upload_id="u" * 32, filename="a.geojson", kind="vector", layer_name="A"
    )
    return job["job_id"]


def test_lifecycle(jobs) -> None:
    job_id = _create(jobs)
    assert jobs.get_job(job_id)["status"] == "pending"
    jobs.mark_processing(job_id)
    assert jobs.get_job(job_id)["status"] == "processing"
    jobs.complete(job_id, {"id": "L"})
    job = jobs.get_job(job_id)
    assert job["status"] == "completed"
    assert job["layer"] == {"id": "L"}


def test_fail(jobs) -> None:
    job_id = _create(jobs)
    jobs.fail(job_id, "boom")
    job = jobs.get_job(job_id)
    assert (job["status"], job["error"]) == ("failed", "boom")


@pytest.mark.parametrize("job_id", ["missing", "../../etc/passwd", "0" * 32])
def test_unknown_or_invalid_ids(jobs, job_id: str) -> None:
    assert jobs.get_job(job_id) is None


def test_update_unknown_job_raises(jobs) -> None:
    with pytest.raises(KeyError):
        jobs.fail("0" * 32, "x")


def test_no_temp_files_left(jobs, settings) -> None:
    _create(jobs)
    assert [p.suffix for p in settings.jobs_dir.iterdir()] == [".json"]


def test_fail_stale_jobs(jobs, settings) -> None:
    pending = _create(jobs)
    processing = _create(jobs)
    done = _create(jobs)
    jobs.mark_processing(processing)
    jobs.complete(done, {})
    (settings.jobs_dir / "broken.json").write_text("{not json")

    assert jobs.fail_stale_jobs() == 2
    assert jobs.get_job(pending)["error"] == "Interrupted by server restart"
    assert jobs.get_job(processing)["status"] == "failed"
    assert jobs.get_job(done)["status"] == "completed"
    assert json.loads((settings.jobs_dir / f"{done}.json").read_text())


def test_fail_stale_jobs_without_directory(tmp_path, settings) -> None:
    settings.storage_dir = tmp_path / "nowhere"
    assert IngestionJobService(settings).fail_stale_jobs() == 0
