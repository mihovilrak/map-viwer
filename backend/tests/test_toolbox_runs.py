"""State of tool runs on disk and in memory, and uploaded inputs."""

from __future__ import annotations

import datetime
import decimal
import io
import json
import os
import time
import zipfile
from pathlib import Path

import numpy as np
import pytest
from mapviewer import RunContext

from app.core.config import Settings
from app.services.toolbox import runs
from app.services.toolbox.runs import INTERRUPTED, RunRecord, RunStore, json_safe
from app.services.toolbox.uploads import ToolUploads
from app.services.upload_storage import UploadTooLargeError


@pytest.fixture
def store(settings: Settings) -> RunStore:
    return RunStore(settings.runs_dir)


def _log(record: RunRecord, *lines: str) -> None:
    context = RunContext(on_log=record.add_log)
    for line in lines:
        context.log(line)


def _age(path: Path, hours: float) -> None:
    old = time.time() - hours * 3600
    os.utime(path, (old, old))


def test_lifecycle(store: RunStore, settings: Settings) -> None:
    record = store.create("buffer", "Buffer", items=2)
    run = store.get(record.id)
    assert run is not None
    assert (run["status"], run["tool"], run["progress"]) == ("pending", "buffer", 0)
    record.start()
    record.set_progress(0.5)
    record.set_progress(0.2)
    record.set_item(0, "completed", None)
    _log(record, "Hello")
    run = store.get(record.id)
    assert run is not None
    # Not on disk yet, but visible.
    assert run["progress"] == 0.5
    assert run["log"][0]["message"] == "Hello"
    assert record.finish("failed", "bad")
    assert not record.finish("completed")
    store.close(record)
    assert not record.work_dir.exists()

    run = RunStore(settings.runs_dir).get(record.id)
    assert run is not None
    assert (run["status"], run["error"]) == ("failed", "bad")
    assert [i["status"] for i in run["items"]] == ["completed", "cancelled"]
    assert [p.suffix for p in settings.runs_dir.glob("*.*")] == [".json"]


@pytest.mark.parametrize("run_id", ["missing", "../../etc/passwd", "0" * 32])
def test_unknown_runs(store: RunStore, run_id: str) -> None:
    assert store.get(run_id) is None
    assert store.file(run_id, "x") is None


def test_few_writes(store: RunStore, monkeypatch: pytest.MonkeyPatch) -> None:
    record = store.create("buffer", "Buffer")
    record.start()
    written = []
    monkeypatch.setattr(runs, "write_json", lambda *args: written.append(args))
    for i in range(1000):
        record.set_progress(i / 1000)
    assert len(written) <= 1


def test_long_logs(store: RunStore, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runs, "write_json", lambda *_: None)
    monkeypatch.setattr(runs, "MAX_LOG_LINES", 3)
    record = store.create("buffer", "Buffer")
    _log(record, "a", "b", "c", "d", "x" * 10_000)
    log = record.snapshot()["log"]
    assert [entry["message"][:9] for entry in log] == ["3 earlier", "d", "x" * 9]
    assert len(log[2]["message"]) == 2000


def test_files_are_only_those_listed(store: RunStore) -> None:
    record = store.create("buffer", "Buffer")
    (record.files_dir / "a.csv").write_text("1")
    (record.files_dir / "b.csv").write_text("1")
    record.add("files", {"name": "a.csv", "size": 1})
    record.add("files", {"name": "gone.csv", "size": 1})
    assert store.file(record.id, "a.csv") == record.files_dir / "a.csv"
    for name in ("b.csv", "gone.csv", f"../../{record.id}.json"):
        assert store.file(record.id, name) is None


def test_restart(store: RunStore, settings: Settings) -> None:
    active, done = store.create("a", "A"), store.create("b", "B")
    active.start()
    active.journal.write_text("vec_1\nvec_2\n")
    done.finish("completed")
    store.close(done)
    (settings.runs_dir / "broken.json").write_text("{")
    assert store.leftover_tables() == {}  # still running

    new = RunStore(settings.runs_dir)
    assert new.fail_stale() == 1
    run = new.get(active.id)
    assert run is not None
    assert (run["status"], run["error"]) == ("failed", INTERRUPTED)
    assert not active.work_dir.exists()
    assert new.leftover_tables() == {active.journal: ["vec_1", "vec_2"]}


def test_purge(store: RunStore, settings: Settings) -> None:
    old, recent, active, dirty = (store.create(n, n) for n in "abcd")
    dirty.journal.write_text("vec_1\n")
    for record in (old, recent, dirty):
        record.finish("completed")
        store.close(record)
    for record in (old, active, dirty):
        _age(settings.runs_dir / f"{record.id}.json", 48)
    assert store.purge(0) == 0
    assert store.purge(24) == 1
    assert store.get(old.id) is None
    assert not old.folder.exists()
    assert all(store.get(r.id) for r in (recent, active, dirty))
    assert RunStore(settings.storage_dir / "nowhere").purge(1) == 0


def test_json_safe() -> None:
    values = {
        "n": np.float64("nan"),
        "i": np.int32(4),
        "a": np.array([1.5, float("inf")]),
        1: decimal.Decimal("2.50"),
        "d": decimal.Decimal(7),
        "x": decimal.Decimal("Infinity"),
        "t": datetime.datetime(2026, 1, 2, 3, 4),
        "b": True,
        "p": Path("a"),
        "none": (None,),
    }
    safe = json_safe(values)
    assert safe == {
        "n": None,
        "i": 4,
        "a": [1.5, None],
        "1": 2.5,
        "d": 7,
        "x": None,
        "t": "2026-01-02T03:04:00",
        "b": True,
        "p": "a",
        "none": [None],
    }
    json.dumps(safe, allow_nan=False)


def _zip(*names: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name in names:
            archive.writestr(name, b"x")
    return buffer.getvalue()


@pytest.mark.parametrize(
    ("filename", "data", "type_"),
    [
        ("roads.geojson", b"{}", "vector"),
        ("dem.tif", b"II", "raster"),
        ("people.csv", b"a", "table"),
        ("model.onnx", b"x", "file"),
        ("roads.zip", _zip("roads.shp"), "vector"),
        ("photos.zip", _zip("a.jpg"), "file"),
        ("broken.zip", b"x", "file"),
    ],
)
def test_uploads(settings: Settings, filename: str, data: bytes, type_: str) -> None:
    uploads = ToolUploads(settings)
    upload = uploads.save(io.BytesIO(data), f"../{filename}")
    assert (upload.filename, upload.type) == (filename, type_)
    assert upload.path.read_bytes() == data
    assert uploads.get(upload.id) == upload
    assert uploads.get("../x") is None
    assert uploads.get("0" * 32) is None


def test_old_uploads_are_removed(settings: Settings) -> None:
    uploads = ToolUploads(settings)
    assert uploads.purge() == 0
    old, recent = (uploads.save(io.BytesIO(b"x"), "a.csv") for _ in range(2))
    _age(old.path.parent, 25)
    assert uploads.purge() == 1
    assert uploads.get(old.id) is None
    assert uploads.get(recent.id) == recent


def test_upload_size(settings: Settings) -> None:
    small = settings.model_copy(update={"max_upload_size_bytes": 3})
    with pytest.raises(UploadTooLargeError):
        ToolUploads(small).save(io.BytesIO(b"1234"), "a.csv")
