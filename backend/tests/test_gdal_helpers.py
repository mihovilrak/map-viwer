import sys

import pytest

from app.utils.gdal_helpers import CommandError, run_command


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


def test_summary_without_stderr() -> None:
    err = CommandError(["/usr/bin/ogr2ogr"], 2, "")
    assert err.tool == "ogr2ogr"
    assert err.summary == "exit code 2"
