#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.13"
# dependencies = ["httpx>=0.28"]
# ///
"""Upload a geospatial file to a running Map Viewer backend and follow the job.

Uses the bundled samples in ``backend/sample-data/testdata`` by default, so it
works offline. Any local file (``--file``) or remote file (``--url``) can be
uploaded instead.

Examples:
    uv run tools/test_upload.py --sample geojson
    uv run tools/test_upload.py --sample cog --api-url http://localhost
    uv run tools/test_upload.py --file ~/data/roads.gpkg --layer-name roads
    uv run tools/test_upload.py --url https://example.com/data.zip --no-wait

The module also serves as the client library for ``tools/mcp_server.py``.
"""

from __future__ import annotations

import argparse
import asyncio
import pathlib
import sys
import tempfile
import time
from typing import Any
from urllib.parse import urlparse

import httpx

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SAMPLE_DIR = REPO_ROOT / "backend" / "sample-data" / "testdata"

#: Bundled sample files, keyed by format name.
SAMPLES: dict[str, pathlib.Path] = {
    "geojson": SAMPLE_DIR / "sample.geojson",
    "geopackage": SAMPLE_DIR / "sample.gpkg",
    "shapefile": SAMPLE_DIR / "sample_shapefile.zip",
    "geotiff": SAMPLE_DIR / "sample.tif",
    "cog": SAMPLE_DIR / "sample_cog.tif",
}

DEFAULT_API_URL = "http://localhost:8000"
TERMINAL_STATUSES = frozenset({"completed", "failed"})
POLL_INTERVAL_SECONDS = 1.0


def resolve_local(sample: str | None, file_path: str | None) -> pathlib.Path | None:
    """Resolve a bundled sample name or a local path to an existing file.

    Args:
        sample: Key of :data:`SAMPLES`, used when ``file_path`` is not given.
        file_path: Local path (``~`` is expanded).

    Returns:
        The file path, or ``None`` if neither is given or the file is missing.
    """
    if file_path is not None:
        path = pathlib.Path(file_path).expanduser()
    elif sample is not None and sample in SAMPLES:
        path = SAMPLES[sample]
    else:
        return None
    return path if path.is_file() else None


async def download(url: str, dest_dir: pathlib.Path) -> pathlib.Path:
    """Download ``url`` into ``dest_dir``.

    Args:
        url: HTTP(S) URL of the file.
        dest_dir: Existing directory to write into.

    Returns:
        Path of the downloaded file (named after the last URL path segment).
    """
    name = pathlib.PurePosixPath(urlparse(url).path).name or "download"
    dest = dest_dir / name
    async with (
        httpx.AsyncClient(timeout=60.0, follow_redirects=True) as client,
        client.stream("GET", url) as response,
    ):
        response.raise_for_status()
        with dest.open("wb") as fh:
            async for chunk in response.aiter_bytes():
                fh.write(chunk)
    return dest


async def upload(
    path: pathlib.Path,
    api_url: str = DEFAULT_API_URL,
    layer_name: str | None = None,
) -> dict[str, Any]:
    """Upload a file to ``POST /api/layers/upload``.

    Args:
        path: File to upload.
        api_url: Backend (or nginx) base URL.
        layer_name: Optional display name; defaults to the file stem server-side.

    Returns:
        The ``202 Accepted`` job payload (``job_id``, ``status``, ...).

    Raises:
        httpx.HTTPStatusError: If the backend rejects the upload.
    """
    data = {"layer_name": layer_name} if layer_name else {}
    async with httpx.AsyncClient(base_url=api_url, timeout=300.0) as client:
        with path.open("rb") as fh:
            response = await client.post(
                "/api/layers/upload",
                files={"file": (path.name, fh, "application/octet-stream")},
                data=data,
            )
        response.raise_for_status()
        return response.json()


async def get_job(job_id: str, api_url: str = DEFAULT_API_URL) -> dict[str, Any]:
    """Fetch an ingestion job from ``GET /api/layers/jobs/{job_id}``."""
    async with httpx.AsyncClient(base_url=api_url, timeout=30.0) as client:
        response = await client.get(f"/api/layers/jobs/{job_id}")
        response.raise_for_status()
        return response.json()


async def wait_for_job(
    job_id: str,
    api_url: str = DEFAULT_API_URL,
    max_wait: float = 300.0,
) -> dict[str, Any]:
    """Poll a job until it is ``completed`` or ``failed``.

    Raises:
        TimeoutError: If the job is still running after ``max_wait`` seconds.
    """
    deadline = time.monotonic() + max_wait
    async with httpx.AsyncClient(base_url=api_url, timeout=30.0) as client:
        while True:
            response = await client.get(f"/api/layers/jobs/{job_id}")
            response.raise_for_status()
            job = response.json()
            if job["status"] in TERMINAL_STATUSES:
                return job
            if time.monotonic() >= deadline:
                msg = f"job {job_id} still {job['status']} after {max_wait:.0f}s"
                raise TimeoutError(msg)
            await asyncio.sleep(POLL_INTERVAL_SECONDS)


async def list_layers(api_url: str = DEFAULT_API_URL) -> list[dict[str, Any]]:
    """Return all layers from ``GET /api/layers``."""
    async with httpx.AsyncClient(base_url=api_url, timeout=30.0) as client:
        response = await client.get("/api/layers")
        response.raise_for_status()
        return response.json()


async def delete_layer(layer_id: str, api_url: str = DEFAULT_API_URL) -> None:
    """Delete a layer via ``DELETE /api/layers/{layer_id}``."""
    async with httpx.AsyncClient(base_url=api_url, timeout=30.0) as client:
        response = await client.delete(f"/api/layers/{layer_id}")
        response.raise_for_status()


def _error_detail(exc: httpx.HTTPStatusError) -> str:
    try:
        detail = exc.response.json().get("detail", exc.response.text)
    except ValueError:
        detail = exc.response.text
    return f"HTTP {exc.response.status_code}: {detail}"


async def _run(args: argparse.Namespace, local: pathlib.Path | None) -> int:
    with tempfile.TemporaryDirectory() as tmp:
        if args.url:
            print(f"Downloading {args.url} ...")
            path = await download(args.url, pathlib.Path(tmp))
        elif local is None:
            print(f"File not found: {args.file}", file=sys.stderr)
            return 1
        else:
            path = local
        print(f"Uploading {path.name} to {args.api_url} ...")
        accepted = await upload(path, args.api_url, args.layer_name)
    print(f"Job {accepted['job_id']} accepted ({accepted['status']})")
    if args.no_wait:
        return 0

    job = await wait_for_job(accepted["job_id"], args.api_url, args.timeout)
    if job["status"] == "failed":
        print(f"Ingestion failed: {job.get('error')}", file=sys.stderr)
        return 1
    layer = job.get("layer") or {}
    name, provider, layer_id = layer.get("name"), layer.get("provider"), layer.get("id")
    print(f"Ingested layer {name!r} ({provider}, id={layer_id})")
    return 0


def main() -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--sample",
        choices=sorted(SAMPLES),
        default="geojson",
        help="bundled sample (default: geojson)",
    )
    source.add_argument("--file", help="local file to upload")
    source.add_argument("--url", help="download this URL and upload it")
    parser.add_argument(
        "--api-url",
        default=DEFAULT_API_URL,
        help=f"backend base URL (default: {DEFAULT_API_URL})",
    )
    parser.add_argument("--layer-name", help="layer display name (default: file name)")
    parser.add_argument(
        "--no-wait", action="store_true", help="exit once the upload is accepted"
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=300.0,
        help="seconds to wait for ingestion (default: 300)",
    )
    args = parser.parse_args()
    local = None if args.url else resolve_local(args.sample, args.file)

    try:
        return asyncio.run(_run(args, local))
    except httpx.HTTPStatusError as exc:
        print(_error_detail(exc), file=sys.stderr)
    except (httpx.HTTPError, TimeoutError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
