#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.13"
# dependencies = ["httpx>=0.28", "mcp>=2.4,<3"]
# ///
"""MCP server that lets an AI assistant exercise a running Map Viewer backend.

Tools: list samples, upload a sample/local file/URL, check a job, list and
delete layers. HTTP calls are shared with ``tools/test_upload.py``.

Run over stdio (what MCP clients expect)::

    uv run tools/mcp_server.py

Set ``MAP_VIEWER_API_URL`` to target something other than
``http://localhost:8000``.
"""

from __future__ import annotations

import os
import pathlib
import sys
import tempfile
from typing import Any

import httpx
from mcp.server.mcpserver import MCPServer

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import test_upload as client

API_URL = os.environ.get("MAP_VIEWER_API_URL", client.DEFAULT_API_URL)

server = MCPServer(
    "map-viewer",
    instructions=(
        f"Tools for testing the Map Viewer backend at {API_URL}: upload geospatial "
        "files, follow ingestion jobs, list and delete layers."
    ),
)


def _http_error(exc: httpx.HTTPError) -> dict[str, Any]:
    if isinstance(exc, httpx.HTTPStatusError):
        return {"error": client._error_detail(exc)}
    return {"error": f"{type(exc).__name__}: {exc}"}


@server.tool()
def list_samples() -> dict[str, str]:
    """List the bundled sample files that ``upload`` accepts as ``sample``."""
    return {name: str(path) for name, path in client.SAMPLES.items()}


@server.tool()
async def upload(
    sample: str | None = None,
    file_path: str | None = None,
    url: str | None = None,
    layer_name: str | None = None,
    wait: bool = True,
) -> dict[str, Any]:
    """Upload one file and (by default) wait for ingestion to finish.

    Give exactly one of ``sample`` (see ``list_samples``), ``file_path`` (local
    file) or ``url`` (downloaded first). Returns the final job, including the
    created ``layer`` on success.
    """
    if sum(x is not None for x in (sample, file_path, url)) != 1:
        return {"error": "give exactly one of sample, file_path, url"}
    local = client.resolve_local(sample, file_path)
    if sample is not None and sample not in client.SAMPLES:
        choices = ", ".join(sorted(client.SAMPLES))
        return {"error": f"unknown sample {sample!r}; choose from {choices}"}
    try:
        with tempfile.TemporaryDirectory() as tmp:
            path = (
                await client.download(url, pathlib.Path(tmp))
                if url is not None
                else local
            )
            if path is None:
                return {"error": f"file not found: {file_path}"}
            accepted = await client.upload(path, API_URL, layer_name)
        if not wait:
            return accepted
        return await client.wait_for_job(accepted["job_id"], API_URL)
    except httpx.HTTPError as exc:
        return _http_error(exc)
    except TimeoutError as exc:
        return {"error": str(exc)}


@server.tool()
async def job_status(job_id: str) -> dict[str, Any]:
    """Return the current state of an ingestion job."""
    try:
        return await client.get_job(job_id, API_URL)
    except httpx.HTTPError as exc:
        return _http_error(exc)


@server.tool()
async def list_layers() -> list[dict[str, Any]] | dict[str, Any]:
    """List all ingested layers with their metadata."""
    try:
        return await client.list_layers(API_URL)
    except httpx.HTTPError as exc:
        return _http_error(exc)


@server.tool()
async def delete_layer(layer_id: str) -> dict[str, Any]:
    """Delete a layer and its stored data."""
    try:
        await client.delete_layer(layer_id, API_URL)
    except httpx.HTTPError as exc:
        return _http_error(exc)
    return {"deleted": layer_id}


if __name__ == "__main__":
    server.run("stdio")
