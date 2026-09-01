import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run_cli(*arguments, cwd=PROJECT_ROOT):
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(PROJECT_ROOT)
    return subprocess.run(
        [sys.executable, "-m", "tqex", *arguments],
        cwd=cwd,
        env=environment,
        capture_output=True,
        text=True,
    )


def test_connect_executes_user_sql_in_duckdb_mode():
    import tqex

    connection = tqex.connect(mode="duckdb")
    try:
        assert connection.execute("SELECT 40 + 2").fetchone() == (42,)
    finally:
        connection.close()


def test_connect_caps_duckdb_threads_at_eight_by_default():
    import tqex

    connection = tqex.connect(mode="duckdb")
    try:
        assert connection.execute("SELECT current_setting('threads')").fetchone()[0] == 8
    finally:
        connection.close()


def test_connect_applies_six_gigabyte_memory_limit_by_default():
    import tqex

    connection = tqex.connect(mode="duckdb")
    try:
        assert connection.execute(
            "SELECT current_setting('memory_limit')"
        ).fetchone()[0] == "5.5 GiB"
    finally:
        connection.close()


@pytest.mark.parametrize("memory_limit", ["", "0GB", "-1GB", "6", 6, None])
def test_connect_rejects_invalid_memory_limits(memory_limit):
    import tqex

    with pytest.raises(ValueError, match="memory_limit must be a positive DuckDB size"):
        tqex.connect(mode="duckdb", memory_limit=memory_limit)


def test_connect_uses_explicit_spill_directory(tmp_path):
    import tqex

    spill = tmp_path / "duckdb-spill"
    connection = tqex.connect(mode="duckdb", temp_directory=spill)
    try:
        assert spill.is_dir()
        assert Path(
            connection.execute("SELECT current_setting('temp_directory')").fetchone()[0]
        ) == spill.resolve()
    finally:
        connection.close()


@pytest.mark.parametrize("cpu_threads", [1, 8])
def test_connect_accepts_boundary_cpu_thread_counts(cpu_threads):
    import tqex

    connection = tqex.connect(mode="duckdb", cpu_threads=cpu_threads)
    try:
        assert connection.execute("SELECT current_setting('threads')").fetchone()[0] == cpu_threads
    finally:
        connection.close()


@pytest.mark.parametrize("cpu_threads", [0, 9, True])
def test_connect_rejects_cpu_thread_counts_outside_one_to_eight(cpu_threads):
    import tqex

    with pytest.raises(ValueError, match="between 1 and 8"):
        tqex.connect(mode="duckdb", cpu_threads=cpu_threads)


def test_connect_read_only_allows_queries_and_rejects_writes(tmp_path):
    import duckdb
    import tqex

    database = tmp_path / "read-only.duckdb"
    source = duckdb.connect(str(database), config={"threads": "8"})
    try:
        source.execute("CREATE TABLE values_to_read(value INTEGER)")
        source.execute("INSERT INTO values_to_read VALUES (42)")
    finally:
        source.close()

    connection = tqex.connect(database, mode="duckdb", read_only=True)
    try:
        assert connection.execute("SELECT value FROM values_to_read").fetchone() == (42,)
        with pytest.raises(duckdb.InvalidInputException, match="read-only"):
            connection.execute("INSERT INTO values_to_read VALUES (7)")
    finally:
        connection.close()


def test_connect_read_only_keeps_public_thread_cap_visible(tmp_path):
    import duckdb
    import tqex

    database = tmp_path / "read-only-threads.duckdb"
    source = duckdb.connect(str(database), config={"threads": "8"})
    source.close()

    connection = tqex.connect(database, mode="duckdb", read_only=True, cpu_threads=8)
    try:
        assert connection.execute("SELECT current_setting('threads')").fetchone()[0] == 8
        assert connection.status()["max_cpu_cores"] == 8
    finally:
        connection.close()


@pytest.mark.parametrize("read_only", [0, 1, "true", None])
def test_connect_rejects_non_boolean_read_only_values(read_only):
    import tqex

    with pytest.raises(ValueError, match="read_only must be a boolean"):
        tqex.connect(mode="duckdb", read_only=read_only)


@pytest.mark.parametrize("cpu_threads", [1, 8])
def test_cli_accepts_boundary_cpu_thread_counts(cpu_threads):
    result = run_cli(
        "sql",
        "--mode",
        "duckdb",
        "--cpu-threads",
        str(cpu_threads),
        "--format",
        "json",
        "--query",
        "SELECT current_setting('threads') AS threads",
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == [{"threads": cpu_threads}]


@pytest.mark.parametrize("cpu_threads", [0, 9])
def test_cli_rejects_cpu_thread_counts_outside_one_to_eight(cpu_threads):
    result = run_cli(
        "sql",
        "--mode",
        "duckdb",
        "--cpu-threads",
        str(cpu_threads),
        "--query",
        "SELECT 1",
    )
    assert result.returncode != 0
    assert "cpu_threads must be between 1 and 8" in result.stderr


def test_cli_read_only_opens_existing_database_without_write_access(tmp_path):
    import duckdb

    database = tmp_path / "cli-read-only.duckdb"
    source = duckdb.connect(str(database), config={"threads": "8"})
    try:
        source.execute("CREATE TABLE values_to_read(value INTEGER)")
        source.execute("INSERT INTO values_to_read VALUES (9)")
    finally:
        source.close()

    result = run_cli(
        "sql",
        "--database",
        str(database),
        "--mode",
        "duckdb",
        "--read-only",
        "--format",
        "json",
        "--query",
        "SELECT value FROM values_to_read",
    )

    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == [{"value": 9}]


def test_cli_executes_query_and_emits_json():
    result = run_cli("sql", "--mode", "duckdb", "--format", "json", "--query", "SELECT 42 AS answer")
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == [{"answer": 42}]


def test_cli_reads_sql_file_and_emits_csv():
    with tempfile.TemporaryDirectory() as temporary_directory:
        query_path = Path(temporary_directory) / "query.sql"
        query_path.write_text("SELECT 'sql-file' AS source, 2 AS value", encoding="utf-8")
        result = run_cli("sql", "--mode", "duckdb", "--format", "csv", "--file", str(query_path))
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == ["source,value", "sql-file,2"]


def test_cli_rejects_multiple_sql_sources():
    result = run_cli("sql", "--query", "SELECT 1", "--file", "query.sql")
    assert result.returncode != 0
    assert "not allowed with argument" in result.stderr


def test_required_tqex_mode_surfaces_complete_plan_error():
    result = run_cli(
        "sql",
        "--mode",
        "tqex-gpu",
        "--require-native",
        "--query",
        "SELECT SUM(i) FROM range(3) t(i)",
    )
    assert result.returncode != 0
    assert "NATIVE_PLAN_UNAVAILABLE" in result.stderr


def test_package_discovers_extension_outside_repository_cwd():
    with tempfile.TemporaryDirectory() as temporary_directory:
        result = run_cli(
            "sql",
            "--mode",
            "duckdb",
            "--format",
            "json",
            "--query",
            "SELECT 7 AS value",
            cwd=temporary_directory,
        )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == [{"value": 7}]


@pytest.mark.parametrize("mode", ["duckdb", "auto", "tqex-gpu", "tqex-hybrid"])
def test_connect_accepts_documented_modes(mode):
    import tqex

    connection = tqex.connect(mode=mode)
    connection.close()


@pytest.mark.parametrize("device", ["auto", "cpu", "cuda:0", "CUDA:2"])
def test_connect_accepts_documented_devices(device):
    import tqex

    connection = tqex.connect(mode="duckdb", device=device)
    try:
        expected = device.lower()
        assert connection.execute("SELECT current_setting('tqex_device')").fetchone()[0] == expected
    finally:
        connection.close()


def test_connect_rejects_invalid_device_before_opening_connection():
    import tqex

    with pytest.raises(ValueError, match="auto, cpu, or cuda:N"):
        tqex.connect(mode="duckdb", device="gpu")


@pytest.mark.parametrize("fusion", ["off", "auto", "required", "AUTO"])
def test_connect_accepts_expression_fusion_policies(fusion):
    import tqex

    connection = tqex.connect(mode="duckdb", fusion=fusion)
    try:
        assert (
            connection.execute(
                "SELECT current_setting('tqex_expression_fusion')"
            ).fetchone()[0]
            == fusion.lower()
        )
    finally:
        connection.close()


def test_connect_rejects_invalid_expression_fusion_policy_before_opening_connection():
    import tqex

    with pytest.raises(ValueError, match="off, auto, required"):
        tqex.connect(mode="duckdb", fusion="cuda-only")
