"""Models through the API, as the dialog uses them: train, download, upload, use."""

from __future__ import annotations

import io
import json
import pickle
import time
import zipfile
from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient
from mapviewer import Pipeline, Port, library
from psycopg_pool import ConnectionPool

pytestmark = pytest.mark.integration
library.load()

ROWS = [(i, 100 - i, ["livada", "šuma"][i // 10]) for i in range(20)]
CSV = "a,b,kind\n" + "\n".join(",".join(map(str, row)) for row in ROWS) + "\n"
SETTINGS: Any = {"class_field": "kind", "seed": 1}


@pytest.fixture
def client(pg_client: TestClient, pg_pool: ConnectionPool) -> Iterator[TestClient]:
    """Client with all tools; checks that no table is left behind."""
    yield pg_client
    tool_runner = getattr(pg_client.app.state, "tool_runner", None)  # ty: ignore[missing-attribute]
    if tool_runner is not None:
        tool_runner.shutdown()
        assert tool_runner.store.leftover_tables() == {}


def _upload(client: TestClient, name: str, data: bytes) -> dict[str, str]:
    resp = client.post("/api/tools/uploads", files={"file": (name, data)})
    assert resp.status_code == 201, resp.text
    return {"upload": resp.json()["upload_id"]}


def _run(client: TestClient, tool: str, mode: str, **body: Any) -> dict[str, Any]:
    body["output"] = {"mode": mode, **body.get("output", {})}
    resp = client.post(f"/api/tools/{tool}/run", json=body)
    assert resp.status_code == 202, resp.text
    return _wait(client, resp.json())


def _wait(client: TestClient, run: dict[str, Any]) -> dict[str, Any]:
    deadline = time.monotonic() + 60
    while run["status"] in ("pending", "processing"):
        assert time.monotonic() < deadline, run
        time.sleep(0.05)
        run = client.get(f"/api/tools/runs/{run['id']}").json()
    return run


def _download(client: TestClient, run: dict[str, Any]) -> tuple[str, bytes]:
    assert run["status"] == "completed", run["error"]
    [file] = run["files"]
    data = client.get(f"/api/tools/runs/{run['id']}/files/{file['name']}").content
    assert len(data) == file["size"]
    return file["name"], data


@pytest.fixture
def model(client: TestClient) -> tuple[str, bytes]:
    """A trained model, as a user downloads it."""
    samples = _upload(client, "uzorci.csv", CSV.encode())
    run = _run(
        client,
        "train_decision_tree",
        "export",
        inputs={"samples": samples},
        params=SETTINGS,
    )
    assert not run["layers"]
    return _download(client, run)


def test_train_download_upload_and_predict(
    client: TestClient, model: tuple[str, bytes]
) -> None:
    name, data = model
    assert name == "uzorci decision tree.mvmodel"
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        assert "model.json" in archive.namelist()
    # The upload shortens the name to safe characters, but keeps the extension.
    source = _upload(client, name, data)
    rows = _upload(client, "novo.csv", b"a,b\n3,97\n15,85\n,1\n")
    run = _run(
        client,
        "predict_to_layer_or_table",
        "new",
        inputs={"rows": rows, "model": source},
    )
    assert run["status"] == "completed", run["error"]
    [layer] = run["layers"]
    found = client.post(f"/api/layers/{layer['id']}/rows", json={}).json()
    assert [row["values"][-1] for row in found["rows"]] == ["livada", "šuma", None]
    run = _run(
        client,
        "predict_to_layer_or_table",
        "in_place",
        inputs={"rows": {"layer": layer["id"]}, "model": source},
        params={"new_field": "again"},
    )
    assert run["status"] == "completed", run["error"]
    report = _run(client, "model_information", "auto", inputs={"model": source})
    assert report["reports"][0]["values"]["Predicts"] == "kind"


def test_several_models_and_two_results(
    client: TestClient, model: tuple[str, bytes]
) -> None:
    """Tuning returns a model and a report; both arrive."""
    source = _upload(client, *model)
    run = _run(
        client,
        "tune_model_settings",
        "export",
        inputs={"model": source},
        params={"tries": 2, "parts": 2, "seed": 1},
    )
    assert run["status"] == "completed", run["error"]
    names = [file["name"] for file in run["files"]]
    assert sorted(name.rsplit(".", 1)[1] for name in names) == ["json", "mvmodel"]
    run = _run(
        client,
        "combine_classifiers",
        "export",
        inputs={"models": [source, source]},
    )
    assert _download(client, run)[0].endswith(".mvmodel")


def test_models_in_a_pipeline(client: TestClient) -> None:
    """A step can use the model that the step before it made."""
    pipeline = Pipeline("Train and predict")
    rows = pipeline.add_input(Port("rows", "table"))
    trained = pipeline.add("train_decision_tree", samples=rows, **SETTINGS)
    predicted = pipeline.add("predict_to_layer_or_table", rows=rows, model=trained)
    pipeline.set_output("result", predicted)
    body = {
        "pipeline": json.loads(pipeline.to_json()),
        "inputs": {"rows": _upload(client, "uzorci.csv", CSV.encode())},
        "output": {"mode": "new"},
    }
    resp = client.post("/api/pipelines/run", json=body)
    assert resp.status_code == 202, resp.text
    run = _wait(client, resp.json())
    assert run["status"] == "completed", run["error"]
    [layer] = run["layers"]
    found = client.post(f"/api/layers/{layer['id']}/rows", json={}).json()
    assert all(row["values"][-1] == row["values"][-2] for row in found["rows"])


@pytest.mark.parametrize("name", ["model.pkl", "model.joblib", "model.zip", "model"])
def test_other_files_are_refused_at_once(client: TestClient, name: str) -> None:
    source = _upload(client, name, pickle.dumps({"a": 1}))
    resp = client.post(
        "/api/tools/model_information/run",
        json={"inputs": {"model": source}, "output": {"mode": "auto"}},
    )
    assert resp.status_code in (400, 422), resp.text
    assert f"needs a model file (.mvmodel), which {name} is not" in resp.text


def test_a_renamed_pickle_is_not_opened(client: TestClient) -> None:
    source = _upload(client, "model.mvmodel", pickle.dumps({"a": 1}))
    run = _run(client, "model_information", "auto", inputs={"model": source})
    assert run["status"] == "failed"
    assert "This is not a model file" in run["error"]


def test_a_model_cannot_become_a_layer(client: TestClient) -> None:
    samples = _upload(client, "uzorci.csv", CSV.encode())
    resp = client.post(
        "/api/tools/train_decision_tree/run",
        json={
            "inputs": {"samples": samples},
            "params": SETTINGS,
            "output": {"mode": "new"},
        },
    )
    assert resp.status_code in (400, 422)
    assert "cannot be saved as a layer" in resp.text


def test_description_for_the_dialog(client: TestClient) -> None:
    tool = client.get("/api/tools/train_decision_tree").json()
    assert (tool["delivery"], tool["formats"]) == (["export"], [])
    assert tool["outputs"][0]["type"] == "model"
    tool = client.get("/api/tools/cross_validation").json()
    assert [(p["type"], p["optional"]) for p in tool["inputs"]] == [
        ("table", True),
        ("model", False),
    ]
