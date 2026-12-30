import sys

import pytest

from app.utils.gdal_helpers import (
    CommandError,
    input_options,
    run_command,
    run_process,
)


def test_returns_stdout() -> None:
    assert run_command([sys.executable, "-c", "print('hi')"]).strip() == "hi"


def test_env_is_merged() -> None:
    out = run_command(
        [sys.executable, "-c", "import os; print(os.environ['MV_TEST'])"],
        env={"MV_TEST": "secret"},
    )
    assert out.strip() == "secret"


def test_nonzero_exit_reports_last_stderr_line() -> None:
    code = "import sys; sys.stderr.write('warn\\nERROR 1: bad\\n\\n'); sys.exit(3)"
    with pytest.raises(CommandError) as info:
        run_command([sys.executable, "-c", code])
    err = info.value
    assert err.returncode == 3
    assert err.summary == "ERROR 1: bad"
    assert str(err).endswith("failed: ERROR 1: bad")


def test_missing_executable() -> None:
    with pytest.raises(CommandError, match="not found on PATH"):
        run_command(["definitely-not-a-real-tool-xyz"])


def test_timeout() -> None:
    with pytest.raises(CommandError, match="timed out"):
        run_command([sys.executable, "-c", "import time; time.sleep(5)"], timeout=0.2)


def test_stopped() -> None:
    with pytest.raises(CommandError, match="cancelled"):
        run_process(
            [sys.executable, "-c", "import time; time.sleep(30)"], stopped=lambda: True
        )


def test_warnings_are_returned() -> None:
    code = "import sys; print('out'); sys.stderr.write('careful')"
    out, err = run_process([sys.executable, "-c", code])
    assert (out.strip(), err) == ("out", "careful")


def test_input_options() -> None:
    assert input_options("/vsizip//a.zip/b.SHP") == ["-if", "ESRI Shapefile"]
    assert input_options("a.kml") == ["-if", "LIBKML", "-if", "KML"]
    assert input_options("a.vrt") == []


def test_summary_without_stderr() -> None:
    err = CommandError(["/usr/bin/ogr2ogr"], 2, "")
    assert err.tool == "ogr2ogr"
    assert err.summary == "exit code 2"
