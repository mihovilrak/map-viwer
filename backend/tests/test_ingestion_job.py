import json
import os
import time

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


def _age(path, hours: float) -> None:
    old = time.time() - hours * 3600
    os.utime(path, (old, old))


def test_purge_finished_jobs(jobs, settings) -> None:
    old_done = _create(jobs)
    old_failed = _create(jobs)
    old_active = _create(jobs)
    recent_done = _create(jobs)
    jobs.complete(old_done, {})
    jobs.fail(old_failed, "x")
    jobs.mark_processing(old_active)
    jobs.complete(recent_done, {})
    broken = settings.jobs_dir / "broken.json"
    broken.write_text("{not json")
    listing = settings.jobs_dir / "list.json"
    listing.write_text("[]")
    tmp = settings.jobs_dir / "x.tmp"
    tmp.write_text("")
    other = settings.jobs_dir / "keep.txt"
    other.write_text("")
    for job_id in (old_done, old_failed, old_active):
        _age(settings.jobs_dir / f"{job_id}.json", 48)
    for path in (broken, listing, tmp, other):
        _age(path, 48)

    assert jobs.purge_finished_jobs(24) == 5
    assert jobs.get_job(old_done) is None
    assert jobs.get_job(old_failed) is None
    assert jobs.get_job(old_active)["status"] == "processing"
    assert jobs.get_job(recent_done)["status"] == "completed"
    assert not any(p.exists() for p in (broken, listing, tmp))
    assert other.exists()


def test_purge_disabled_or_missing_dir(jobs, settings, tmp_path) -> None:
    job_id = _create(jobs)
    jobs.complete(job_id, {})
    _age(settings.jobs_dir / f"{job_id}.json", 1000)
    assert jobs.purge_finished_jobs(0) == 0
    assert jobs.get_job(job_id) is not None
    settings.storage_dir = tmp_path / "nowhere"
    assert IngestionJobService(settings).purge_finished_jobs(1) == 0
