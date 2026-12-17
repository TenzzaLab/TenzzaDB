import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run_cli(*arguments, cwd=PROJECT_ROOT, env_overrides=None):
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(PROJECT_ROOT)
    if env_overrides:
        for key, value in env_overrides.items():
            if value is None:
                environment.pop(key, None)
            else:
                environment[key] = value
    return subprocess.run(
        [sys.executable, "-m", "tqex", *arguments],
        cwd=cwd,
        env=environment,
        capture_output=True,
        text=True,
    )


def _resolve_gpu_device() -> str | None:
    configured = os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "").strip().lower()
    if configured.startswith("cuda:"):
        return configured
    if configured == "cpu":
        return None
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda:0"
    except Exception:
        return None
    return None


def _parse_status_stderr(stderr: str) -> dict:
    lines = [line.strip() for line in stderr.splitlines() if line.strip()]
    assert lines, f"expected JSON status on stderr, got empty stderr: {stderr!r}"
    return json.loads(lines[-1])


def _create_events_parquet_and_db(tmp_path: Path, row_count: int = 4096) -> tuple[Path, Path]:
    import duckdb

    parquet_path = tmp_path / "events.parquet"
    db_path = tmp_path / "events.duckdb"
    parquet_sql = str(parquet_path).replace("'", "''")

    builder = duckdb.connect(":memory:", config={"threads": "4"})
    try:
        builder.execute(
            f"""
            COPY (
                SELECT
                    CAST(i AS BIGINT) AS event_id,
                    CAST(
                        CASE
                            WHEN i % 16 < 5 THEN 1
                            WHEN i % 16 < 9 THEN 2
                            WHEN i % 16 < 12 THEN 3
                            WHEN i % 16 < 14 THEN 4
                            WHEN i % 16 < 15 THEN 5
                            ELSE 6
                        END AS INTEGER
                    ) AS region_id,
                    CAST(i % 4 AS SMALLINT) AS status,
                    CAST((i * 37) % 10000 AS BIGINT) AS amount,
                    CASE
                        WHEN i % 10 IN (0, 1, 2) THEN 'https://shop.example.com/checkout/cart'
                        WHEN i % 10 IN (3, 4) THEN 'https://shop.example.com/checkout/pay'
                        WHEN i % 10 = 5 THEN 'https://blog.example.com/checkout/promo'
                        WHEN i % 10 IN (6, 7) THEN 'https://docs.example.com/guide'
                        WHEN i % 10 = 8 THEN ''
                        ELSE 'https://status.example.com/health'
                    END AS url
                FROM range({row_count}) t(i)
            ) TO '{parquet_sql}' (FORMAT PARQUET)
            """
        )
    finally:
        builder.close()

    loader = duckdb.connect(str(db_path), config={"threads": "4"})
    try:
        loader.execute(f"CREATE TABLE events AS SELECT * FROM read_parquet('{parquet_sql}')")
        loader.execute("CHECKPOINT")
    finally:
        loader.close()

    return parquet_path, db_path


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


def test_connect_rejects_tqex_gpu_with_cpu_device():
    import tqex

    with pytest.raises(ValueError, match="--mode tqex-hybrid --device cpu"):
        tqex.connect(mode="tqex-gpu", device="cpu")


def test_cli_failure_state_missing_extension_gives_actionable_recovery_guidance(tmp_path):
    missing = tmp_path / "missing_tqex_planner.duckdb_extension"
    result = run_cli(
        "sql",
        "--mode",
        "auto",
        "--query",
        "SELECT 1",
        env_overrides={"TQEX_DUCKDB_EXTENSION": str(missing)},
    )
    assert result.returncode == 1
    assert "Traceback" not in result.stderr
    assert "tqex_planner.duckdb_extension" in result.stderr
    assert str(missing) in result.stderr
    assert "make build" in result.stderr
    assert "make -C duckdb_extension" in result.stderr


def test_cli_failure_state_tqex_gpu_with_cpu_device_suggests_recovery():
    result = run_cli(
        "sql",
        "--mode",
        "tqex-gpu",
        "--device",
        "cpu",
        "--query",
        "SELECT 1",
    )
    assert result.returncode == 1
    assert "Traceback" not in result.stderr
    assert "--mode tqex-hybrid --device cpu" in result.stderr
    assert "--mode auto" in result.stderr


def test_cli_failure_state_tqex_gpu_with_unavailable_cuda_device_suggests_recovery(tmp_path):
    _, db_path = _create_events_parquet_and_db(tmp_path, row_count=128)
    for extra_args, env_overrides in (
        (["--device", "cuda:99"], None),
        (["--device", "auto"], {"CUDA_VISIBLE_DEVICES": ""}),
    ):
        result = run_cli(
            "sql",
            "--database",
            str(db_path),
            "--mode",
            "tqex-gpu",
            "--read-only",
            *extra_args,
            "--query",
            "SELECT COUNT(*), SUM(amount) FROM events",
            env_overrides=env_overrides,
        )
        assert result.returncode == 1, f"expected failure for {extra_args}/{env_overrides}"
        assert "Traceback" not in result.stderr
        assert "--mode tqex-hybrid --device cpu" in result.stderr
        assert "--mode auto" in result.stderr


def test_cli_failure_state_require_native_rejects_unsupported_sql_cleanly(tmp_path):
    _, db_path = _create_events_parquet_and_db(tmp_path, row_count=64)
    result = run_cli(
        "sql",
        "--database",
        str(db_path),
        "--mode",
        "auto",
        "--device",
        "cpu",
        "--require-native",
        "--query",
        "SELECT amount FROM events ORDER BY amount",
    )
    assert result.returncode == 1
    assert result.stdout == ""
    assert "Traceback" not in result.stderr
    assert "NATIVE_PLAN_UNAVAILABLE" in result.stderr
    assert "UNSUPPORTED_EXPRESSION" in result.stderr


def test_cli_recovery_state_auto_mode_falls_back_to_duckdb_with_status():
    result = run_cli(
        "sql",
        "--mode",
        "auto",
        "--device",
        "cpu",
        "--show-status",
        "--format",
        "json",
        "--query",
        "SELECT SUM(i) AS total FROM range(5) t(i)",
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == [{"total": 10}]
    status = _parse_status_stderr(result.stderr)
    assert status["selected_engine"] == "duckdb"
    assert status["kernel_tier"] == "duckdb_fallback"
    assert status["operator_family"] == "duckdb"


def test_status_reports_duckdb_fallback_and_tcr_pipeline_tiers_without_self_wipe(tmp_path):
    import tqex

    _, db_path = _create_events_parquet_and_db(tmp_path, row_count=256)

    # 1. Explicit duckdb mode -> duckdb_fallback
    with tqex.connect(db_path, mode="duckdb", read_only=True) as conn:
        assert conn.execute("SELECT COUNT(*) FROM events").fetchone() == (256,)
        first = conn.status()
        second = conn.status()
        assert first == second
        assert first["selected_engine"] == "duckdb"
        assert first["kernel_tier"] == "duckdb_fallback"
        assert first["operator_family"] == "duckdb"

    # 2. Native CPU tcr_pipeline across constant, ungrouped, and grouped plans + consecutive updates
    with tqex.connect(db_path, mode="auto", device="cpu", read_only=True) as conn:
        assert conn.execute("SELECT 40 + 2").fetchone() == (42,)
        const_status = conn.status()
        assert const_status == conn.status()
        assert const_status["selected_engine"] == "tqex"
        assert const_status["kernel_tier"] == "tcr_pipeline"
        assert const_status["operator_family"] == "tcr_constant_row"
        assert const_status["native_physical_children"] == 0
        assert const_status["cpu_fallback_executions"] == 0

        rows = conn.execute(
            "SELECT region_id, COUNT(*) AS cnt FROM events GROUP BY region_id ORDER BY cnt DESC LIMIT 5"
        ).fetchall()
        assert len(rows) == 5
        grouped_status = conn.status()
        assert grouped_status == conn.status()
        assert grouped_status["selected_engine"] == "tqex"
        assert grouped_status["kernel_tier"] == "tcr_pipeline"
        assert grouped_status["operator_family"] == "tcr_grouped_aggregate_scan"
        assert grouped_status["native_physical_children"] == 0
        assert grouped_status["cpu_fallback_executions"] == 0

        # Consecutive DuckDB fallback query updates cleanly with zero bleed-over
        ordered = conn.execute("SELECT amount FROM events ORDER BY amount").fetchall()
        assert len(ordered) == 256
        fallback_status = conn.status()
        assert fallback_status == conn.status()
        assert fallback_status["selected_engine"] == "duckdb"
        assert fallback_status["kernel_tier"] == "duckdb_fallback"
        assert fallback_status["operator_family"] == "duckdb"

        # Switching back to a native query refreshes cleanly
        total = conn.execute("SELECT SUM(amount) FROM events").fetchone()
        assert total[0] > 0
        native_again = conn.status()
        assert native_again == conn.status()
        assert native_again["selected_engine"] == "tqex"
        assert native_again["kernel_tier"] == "tcr_pipeline"
        assert native_again["operator_family"] == "tcr_ungrouped_aggregate_scan"


def test_interleaved_prepared_statements_never_leak_stale_status(tmp_path):
    import duckdb
    import tqex

    _, db_path = _create_events_parquet_and_db(tmp_path, row_count=200)
    oracle_conn = duckdb.connect(str(db_path), read_only=True, config={"threads": "4"})
    try:
        expected_sum = oracle_conn.execute("SELECT SUM(amount) FROM events").fetchone()
        expected_ordered = oracle_conn.execute("SELECT amount FROM events ORDER BY amount").fetchall()
    finally:
        oracle_conn.close()

    with tqex.connect(db_path, mode="auto", device="cpu", read_only=True) as conn:
        conn.execute("PREPARE p_tqex AS SELECT SUM(amount) FROM events")
        prep_tqex = conn.status()
        assert prep_tqex["selected_engine"] == "tqex"
        assert prep_tqex["support_code"] == "SUPPORTED"
        assert prep_tqex["kernel_tier"] == "none"
        assert prep_tqex["operator_family"] == ""

        conn.execute("PREPARE p_duck AS SELECT amount FROM events ORDER BY amount")
        prep_duck = conn.status()
        assert prep_duck["selected_engine"] == "duckdb"
        assert prep_duck["kernel_tier"] == "none"
        assert prep_duck["operator_family"] == ""

        assert conn.execute("EXECUTE p_tqex").fetchone() == expected_sum
        st1 = conn.status()
        assert st1 == conn.status()
        assert st1["selected_engine"] == "tqex"
        assert st1["kernel_tier"] == "tcr_pipeline"
        assert st1["operator_family"] == "tcr_ungrouped_aggregate_scan"

        assert conn.execute("EXECUTE p_duck").fetchall() == expected_ordered
        st2 = conn.status()
        assert st2 == conn.status()
        assert st2["selected_engine"] == "duckdb"
        assert st2["kernel_tier"] == "duckdb_fallback"
        assert st2["operator_family"] == "duckdb"

        assert conn.execute("EXECUTE p_tqex").fetchone() == expected_sum
        st3 = conn.status()
        assert st3 == conn.status()
        assert st3["selected_engine"] == "tqex"
        assert st3["kernel_tier"] == "tcr_pipeline"
        assert st3["operator_family"] == "tcr_ungrouped_aggregate_scan"

        assert conn.execute("EXECUTE p_duck").fetchall() == expected_ordered
        st4 = conn.status()
        assert st4 == conn.status()
        assert st4["selected_engine"] == "duckdb"
        assert st4["kernel_tier"] == "duckdb_fallback"
        assert st4["operator_family"] == "duckdb"


def test_adhoc_parquet_sql_cli_journey_cpu(tmp_path):
    import duckdb

    _, db_path = _create_events_parquet_and_db(tmp_path, row_count=2048)
    query = (
        "SELECT region_id, COUNT(*) AS cnt, SUM(amount) AS total_amount "
        "FROM events WHERE status = 1 "
        "GROUP BY region_id ORDER BY cnt DESC LIMIT 5"
    )
    oracle_conn = duckdb.connect(str(db_path), read_only=True, config={"threads": "4"})
    try:
        cursor = oracle_conn.execute(query)
        headers = [item[0] for item in cursor.description]
        expected = [dict(zip(headers, row)) for row in cursor.fetchall()]
    finally:
        oracle_conn.close()

    result = run_cli(
        "sql",
        "--database",
        str(db_path),
        "--mode",
        "tqex-hybrid",
        "--device",
        "cpu",
        "--read-only",
        "--require-native",
        "--show-status",
        "--format",
        "json",
        "--query",
        query,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == expected
    status = _parse_status_stderr(result.stderr)
    assert status["selected_engine"] == "tqex"
    assert status["kernel_tier"] in ("tcr_pipeline", "fused")
    assert status["operator_family"]
    assert status["native_physical_children"] == 0
    assert status["cpu_fallback_executions"] == 0


def test_gpu_fused_operator_families_and_adhoc_parquet_cli_journey(tmp_path):
    gpu_device = _resolve_gpu_device()
    if gpu_device is None:
        pytest.skip("CUDA GPU is not available")

    import duckdb
    import tqex

    _, db_path = _create_events_parquet_and_db(tmp_path, row_count=8192)
    fused_cases = [
        (
            "SELECT COUNT(*), SUM(amount) FROM events",
            "ungrouped_fixed_aggregate",
        ),
        (
            "SELECT COUNT(DISTINCT event_id) FROM events",
            "ungrouped_fixed_aggregate",
        ),
        (
            "SELECT COUNT(DISTINCT url) FROM events",
            "ungrouped_fixed_aggregate",
        ),
        (
            "SELECT COUNT(*) FROM events WHERE url LIKE '%checkout%'",
            "ungrouped_fixed_aggregate",
        ),
        (
            "SELECT region_id, COUNT(*) AS c FROM events GROUP BY region_id ORDER BY c DESC LIMIT 5",
            "grouped_agg_bloom_topk",
        ),
        (
            "SELECT url, COUNT(*) AS c FROM events WHERE url LIKE '%checkout%' "
            "GROUP BY url ORDER BY c DESC LIMIT 5",
            "grouped_agg_bloom_topk",
        ),
        (
            "SELECT region_id, amount FROM events WHERE status = 1 ORDER BY amount DESC LIMIT 5",
            {"sort_v2_topn", "hash_join_semi_bloom"},
        ),
        (
            "SELECT amount FROM events WHERE event_id = 42",
            "tcr_expression_get",
        ),
        (
            "SELECT MIN(amount), MAX(amount) FROM events",
            "storage_minmax",
        ),
    ]
    cli_query = (
        "SELECT url, COUNT(*) AS hits "
        "FROM events WHERE url LIKE '%checkout%' "
        "GROUP BY url ORDER BY hits DESC LIMIT 5"
    )
    gpu_fallback_query = (
        "SELECT MAP {'r': region_id, 'a': amount} FROM events ORDER BY event_id LIMIT 5"
    )

    # Collect DuckDB oracle outputs first and close before opening tqex.connect
    # (DuckDB disallows simultaneous connections with different thread configs to one file).
    oracle_conn = duckdb.connect(str(db_path), read_only=True, config={"threads": "4"})
    try:
        oracle_fused = {sql: oracle_conn.execute(sql).fetchall() for sql, _ in fused_cases}
        expected_like_count = oracle_conn.execute(
            "SELECT COUNT(*) FROM events WHERE url LIKE '%checkout%'"
        ).fetchone()
        expected_fallback = oracle_conn.execute(gpu_fallback_query).fetchall()
        oracle_cursor = oracle_conn.execute(cli_query)
        oracle_headers = [item[0] for item in oracle_cursor.description]
        oracle_json = [dict(zip(oracle_headers, row)) for row in oracle_cursor.fetchall()]
    finally:
        oracle_conn.close()

    # 1. Verify multiple fused GPU operator families + double status on GPU
    with tqex.connect(
        db_path, mode="tqex-gpu", device=gpu_device, read_only=True, require_native=True
    ) as conn:
        # Disable small-table execution-cache prewarm so every fused GPU dispatcher
        # executes directly on this compact 8K-row table.
        conn.execute("SET tqex_execution_cache=false")
        for sql, expected_family in fused_cases:
            actual_rows = conn.execute(sql).fetchall()
            oracle_rows = oracle_fused[sql]
            assert len(actual_rows) == len(oracle_rows)
            if "ORDER BY amount" not in sql:
                assert actual_rows == oracle_rows
            else:
                assert [row[1] for row in actual_rows] == [row[1] for row in oracle_rows]
            status = conn.status()
            assert status == conn.status()
            assert status["selected_engine"] == "tqex"
            assert status["kernel_tier"] == "fused", f"query={sql!r} status={status}"
            expected_families = (
                expected_family
                if isinstance(expected_family, (set, frozenset, tuple, list))
                else {expected_family}
            )
            assert status["operator_family"] in expected_families, (
                f"query={sql!r} expected={expected_families!r} got={status['operator_family']!r}"
            )
            assert status["native_physical_children"] == 0
            assert status["cpu_fallback_executions"] == 0

    # 2. Interleaved prepared statements on GPU (default settings: fused TQEX vs DuckDB fallback)
    with tqex.connect(db_path, mode="auto", device=gpu_device, read_only=True) as conn:
        conn.execute(
            "PREPARE p_gpu_fused AS SELECT COUNT(*) FROM events WHERE url LIKE '%checkout%'"
        )
        conn.execute(f"PREPARE p_gpu_duck AS {gpu_fallback_query}")

        assert conn.execute("EXECUTE p_gpu_fused").fetchone() == expected_like_count
        s1 = conn.status()
        assert s1 == conn.status()
        assert s1["selected_engine"] == "tqex"
        assert s1["kernel_tier"] == "fused"
        assert s1["operator_family"] == "ungrouped_fixed_aggregate"

        assert conn.execute("EXECUTE p_gpu_duck").fetchall() == expected_fallback
        s2 = conn.status()
        assert s2 == conn.status()
        assert s2["selected_engine"] == "duckdb"
        assert s2["kernel_tier"] == "duckdb_fallback"
        assert s2["operator_family"] == "duckdb"

        assert conn.execute("EXECUTE p_gpu_fused").fetchone() == expected_like_count
        s3 = conn.status()
        assert s3 == conn.status()
        assert s3["selected_engine"] == "tqex"
        assert s3["kernel_tier"] == "fused"
        assert s3["operator_family"] == "ungrouped_fixed_aggregate"

    # 3. AC-3.2: Ad-hoc external Parquet -> DuckDB -> real CLI on GPU (zero custom settings)
    cli_result = run_cli(
        "sql",
        "--database",
        str(db_path),
        "--mode",
        "tqex-gpu",
        "--device",
        gpu_device,
        "--read-only",
        "--require-native",
        "--show-status",
        "--format",
        "json",
        "--query",
        cli_query,
    )
    assert cli_result.returncode == 0, cli_result.stderr
    assert json.loads(cli_result.stdout) == oracle_json
    cli_status = _parse_status_stderr(cli_result.stderr)
    assert cli_status["selected_engine"] == "tqex"
    assert cli_status["kernel_tier"] == "fused"
    assert cli_status["operator_family"] == "grouped_agg_bloom_topk"
    assert cli_status["native_physical_children"] == 0
    assert cli_status["cpu_fallback_executions"] == 0


def _create_telemetry_spans_db(tmp_path: Path, row_count: int = 204_800) -> Path:
    import duckdb

    db_path = tmp_path / "telemetry_spans.duckdb"
    conn = duckdb.connect(str(db_path), config={"threads": "4"})
    try:
        conn.execute(
            f"""
            CREATE TABLE telemetry_spans AS
            SELECT
                CAST(5000000000000000 + (i % 15000) AS BIGINT) AS span_uid,
                CAST((i * 7) % 250 AS INTEGER) AS service_id,
                CAST((i * 13) % 40 AS SMALLINT) AS node_code,
                CAST(CASE WHEN i % 3 = 0 THEN 1 ELSE 0 END AS TINYINT) AS is_mobile,
                CAST(CASE WHEN i % 11 = 0 THEN NULL WHEN i % 2 = 0 THEN 1 ELSE 0 END AS TINYINT) AS nullable_flag,
                CAST(CASE WHEN i % 5 < 2 THEN 1 ELSE 0 END AS TINYINT) AS engaged,
                CAST((i * 29) % 5000 + 1 AS INTEGER) AS latency_ms,
                CAST(((i * 53) % 100000) - 25000 AS BIGINT) AS payload_bytes,
                DATE '2024-03-01' + CAST(i % 28 AS INTEGER) AS span_date,
                TIMESTAMP '2024-03-01 00:00:00' + to_seconds(CAST(i % 86400 AS BIGINT)) AS span_ts,
                CASE WHEN i % 4 = 0 THEN 'edge' WHEN i % 4 = 1 THEN 'core' ELSE 'api' END AS tag
            FROM range({row_count}) t(i);
            CHECKPOINT;
            """
        )
    finally:
        conn.close()
    return db_path


def test_gpu_subtree_pushdown_complex_analytical_sql(tmp_path, monkeypatch):
    gpu_device = _resolve_gpu_device()
    if gpu_device is None:
        pytest.skip("CUDA GPU is not available")

    import duckdb
    import tqex
    from benchmarks.clickbench.verify_oracle import compare_query_results

    db_path = _create_telemetry_spans_db(tmp_path, row_count=204_800)
    subtree_queries = [
        (
            "window_case_str_distinct",
            "SELECT dev, node_code, u FROM ("
            "  SELECT dev, node_code, u, "
            "         ROW_NUMBER() OVER (PARTITION BY dev ORDER BY u DESC, node_code ASC) AS rn "
            "  FROM ("
            "    SELECT CASE WHEN is_mobile <> 0 THEN 'mobile' ELSE 'desktop' END AS dev, "
            "           node_code, COUNT(DISTINCT span_uid) AS u "
            "    FROM telemetry_spans GROUP BY 1, node_code"
            "  ) g"
            ") r WHERE rn <= 3 ORDER BY dev, rn",
        ),
        (
            "union_all_3_branches",
            "SELECT branch, grp, u, cnt FROM ("
            "  SELECT 'b1' AS branch, node_code AS grp, COUNT(DISTINCT span_uid) AS u, COUNT(*) AS cnt "
            "  FROM telemetry_spans WHERE node_code > 0 GROUP BY node_code HAVING COUNT(DISTINCT span_uid) >= 100 "
            "  UNION ALL "
            "  SELECT 'b2' AS branch, service_id AS grp, COUNT(DISTINCT span_uid) AS u, COUNT(*) AS cnt "
            "  FROM telemetry_spans WHERE service_id > 10 AND service_id < 30 GROUP BY service_id HAVING COUNT(DISTINCT span_uid) >= 50 "
            "  UNION ALL "
            "  SELECT 'b3' AS branch, engaged AS grp, COUNT(DISTINCT span_uid) AS u, COUNT(*) AS cnt "
            "  FROM telemetry_spans WHERE is_mobile <> 0 GROUP BY engaged HAVING COUNT(*) >= 100"
            ") uq ORDER BY branch, u DESC, grp LIMIT 40",
        ),
        (
            "having_gt_scalar_avg",
            "SELECT service_id, COUNT(*) AS c, COUNT(DISTINCT span_uid) AS u, AVG(engaged) AS eng "
            "FROM telemetry_spans GROUP BY service_id "
            "HAVING COUNT(*) >= 200 AND AVG(engaged) > (SELECT AVG(engaged) FROM telemetry_spans) "
            "ORDER BY u DESC, service_id LIMIT 20",
        ),
        (
            "cte_union_funnel",
            "WITH per_u AS ("
            "  SELECT span_uid, COUNT(DISTINCT span_date) AS active_days, MAX(engaged) AS is_eng "
            "  FROM telemetry_spans GROUP BY span_uid"
            ") "
            "SELECT 1 AS step, COUNT(*) AS cnt FROM per_u "
            "UNION ALL SELECT 2 AS step, COUNT(*) AS cnt FROM per_u WHERE is_eng = 1 "
            "UNION ALL SELECT 3 AS step, COUNT(*) AS cnt FROM per_u WHERE is_eng = 1 AND active_days >= 3 "
            "ORDER BY step",
        ),
        (
            "left_join_two_grouped_ctes",
            "WITH a AS ("
            "  SELECT service_id, COUNT(*) AS c_all, SUM(payload_bytes) AS s_all "
            "  FROM telemetry_spans GROUP BY service_id"
            "), b AS ("
            "  SELECT service_id, COUNT(*) AS c_mob, AVG(latency_ms) AS avg_lat "
            "  FROM telemetry_spans WHERE is_mobile <> 0 GROUP BY service_id"
            ") "
            "SELECT a.service_id, a.c_all, a.s_all, COALESCE(b.c_mob, 0) AS c_mob, b.avg_lat "
            "FROM a LEFT JOIN b ON a.service_id = b.service_id "
            "ORDER BY a.service_id LIMIT 25",
        ),
        (
            "cond_sum_and_window",
            "SELECT span_date, service_id, mob_cnt, desk_cnt FROM ("
            "  SELECT span_date, service_id, mob_cnt, desk_cnt, "
            "         ROW_NUMBER() OVER (PARTITION BY span_date ORDER BY mob_cnt DESC, service_id ASC) AS rn "
            "  FROM ("
            "    SELECT span_date, service_id, "
            "           SUM(CASE WHEN is_mobile <> 0 THEN 1 ELSE 0 END) AS mob_cnt, "
            "           SUM(CASE WHEN is_mobile = 0 THEN 1 ELSE 0 END) AS desk_cnt "
            "    FROM telemetry_spans GROUP BY span_date, service_id"
            "  ) g"
            ") r WHERE rn = 1 ORDER BY span_date",
        ),
        (
            "extract_hour_day_and_scalar_distinct",
            "SELECT EXTRACT(HOUR FROM span_ts) AS hr, COUNT(DISTINCT span_uid) AS u, "
            "       MIN(EXTRACT(DAY FROM span_date)) AS min_day, "
            "       CAST(COUNT(DISTINCT span_uid) AS DOUBLE) / NULLIF((SELECT COUNT(DISTINCT span_uid) FROM telemetry_spans), 0) AS share "
            "FROM telemetry_spans GROUP BY hr ORDER BY hr",
        ),
        (
            "in_topn_subquery",
            "SELECT tag, COUNT(*) AS hits, COUNT(DISTINCT span_uid) AS u "
            "FROM telemetry_spans "
            "WHERE span_uid IN ("
            "  SELECT span_uid FROM ("
            "    SELECT span_uid, COUNT(*) AS c FROM telemetry_spans GROUP BY span_uid ORDER BY c DESC, span_uid ASC LIMIT 100"
            "  ) top_u"
            ") GROUP BY tag ORDER BY hits DESC, tag ASC",
        ),
        (
            "intersect_two_date_windows",
            "SELECT is_mobile, COUNT(*) AS retained FROM ("
            "  SELECT span_uid, is_mobile FROM telemetry_spans "
            "  WHERE span_date >= DATE '2024-03-01' AND span_date <= DATE '2024-03-10' "
            "  GROUP BY span_uid, is_mobile "
            "  INTERSECT "
            "  SELECT span_uid, is_mobile FROM telemetry_spans "
            "  WHERE span_date >= DATE '2024-03-15' AND span_date <= DATE '2024-03-28' "
            "  GROUP BY span_uid, is_mobile"
            ") r GROUP BY is_mobile ORDER BY is_mobile",
        ),
        (
            "nullable_case_key_merge",
            "SELECT grp, c, s FROM ("
            "  SELECT CASE WHEN nullable_flag <> 0 THEN 'mobile' ELSE 'desktop' END AS grp, "
            "         COUNT(*) AS c, SUM(latency_ms) AS s "
            "  FROM telemetry_spans GROUP BY 1"
            ") t ORDER BY grp",
        ),
    ]
    nullable_case_distinct_sql = (
        "SELECT grp, u FROM ("
        "  SELECT CASE WHEN nullable_flag <> 0 THEN 'mobile' ELSE 'desktop' END AS grp, "
        "         COUNT(DISTINCT span_uid) AS u "
        "  FROM telemetry_spans GROUP BY 1"
        ") t ORDER BY grp"
    )

    # Dedicated bounded-frame window over grouped fixed multi-agg leaf: outer bounded frame
    # declines whole-query TcrFragmentExecutor so mixed-mode leaf subtree pushdown,
    # TQEX_GPU_SUBTREE_FORCE_CPU_FALLBACK, and TQEX_GPU_SUBTREE_PUSHDOWN=0 remain exercised.
    mixed_subtree_sql = (
        "SELECT service_id, c, "
        "SUM(s) OVER (ORDER BY service_id ASC GROUPS BETWEEN 1 PRECEDING AND 1 FOLLOWING) AS rolling_s "
        "FROM ("
        "  SELECT service_id, COUNT(*) AS c, SUM(payload_bytes) AS s "
        "  FROM telemetry_spans GROUP BY service_id"
        ") g ORDER BY service_id LIMIT 20"
    )
    unified_gpu_families = {
        "window_tcr_native_gpu",
        "setop_tcr_native_gpu",
        "grouped_agg_bloom_topk",
        "grouped_fixed_count_topn",
        "grouped_agg_smem_spill",
        "grouped_agg_compressed_preagg",
        "grouped_pair_heavy_agg",
        "tcr_grouped_aggregate_scan",
        "ungrouped_fixed_aggregate",
        "subtree_grouped_fixed_multi_agg",
    }

    oracle_conn = duckdb.connect(str(db_path), read_only=True, config={"threads": "4"})
    try:
        oracle_conn.execute("SET TimeZone='UTC'")
        oracle_results = {name: oracle_conn.execute(sql).fetchall() for name, sql in subtree_queries}
        oracle_nullable_distinct = oracle_conn.execute(nullable_case_distinct_sql).fetchall()
        oracle_mixed_subtree = oracle_conn.execute(mixed_subtree_sql).fetchall()
    finally:
        oracle_conn.close()

    with tqex.connect(db_path, mode="auto", device=gpu_device, read_only=True) as conn:
        conn.execute("SET TimeZone='UTC'")
        for name, sql in subtree_queries:
            actual = conn.execute(sql).fetchall()
            ok, reason = compare_query_results(actual, oracle_results[name], sql, db_path=db_path)
            assert ok, f"Subtree oracle mismatch on [{name}]: {reason}"
            status = conn.status()
            assert status == conn.status()
            assert status["selected_engine"] == "tqex", f"[{name}] status={status}"
            assert status["kernel_tier"] == "fused", f"[{name}] status={status}"
            if name in ("window_case_str_distinct", "cond_sum_and_window"):
                assert status["operator_family"] == "window_tcr_native_gpu", f"[{name}] status={status}"
            elif name in ("union_all_3_branches", "cte_union_funnel", "intersect_two_date_windows"):
                assert status["operator_family"] == "setop_tcr_native_gpu", f"[{name}] status={status}"
            else:
                assert status["operator_family"] in unified_gpu_families, f"[{name}] status={status}"
            assert status["cpu_fallback_executions"] == 0, f"[{name}] status={status}"

        # Nullable CASE key + COUNT(DISTINCT) produces 100% exact parity
        actual_nd = conn.execute(nullable_case_distinct_sql).fetchall()
        ok, reason = compare_query_results(
            actual_nd, oracle_nullable_distinct, nullable_case_distinct_sql, db_path=db_path
        )
        assert ok, f"Nullable CASE+DISTINCT mismatch: {reason}"

        # Prepared statement execution on whole-query native GPU window plan
        prep_name, prep_sql = subtree_queries[0]
        conn.execute(f"PREPARE p_sub AS {prep_sql}")
        prep_status = conn.status()
        assert prep_status["selected_engine"] == "tqex"
        assert prep_status["kernel_tier"] == "none"

        exec_rows = conn.execute("EXECUTE p_sub").fetchall()
        ok, reason = compare_query_results(exec_rows, oracle_results[prep_name], prep_sql)
        assert ok, reason
        exec_status = conn.status()
        assert exec_status["selected_engine"] == "tqex"
        assert exec_status["kernel_tier"] == "fused"
        assert exec_status["operator_family"] == "window_tcr_native_gpu"
        assert exec_status["cpu_fallback_executions"] == 0

        # Mixed-mode leaf subtree pushdown on bounded-frame window query
        ms_rows = conn.execute(mixed_subtree_sql).fetchall()
        ok, reason = compare_query_results(ms_rows, oracle_mixed_subtree, mixed_subtree_sql)
        assert ok, f"Mixed-mode subtree mismatch: {reason}"
        ms_st = conn.status()
        assert ms_st["selected_engine"] == "tqex", ms_st
        assert ms_st["kernel_tier"] == "fused", ms_st
        assert ms_st["operator_family"] == "subtree_grouped_fixed_multi_agg", ms_st
        assert ms_st["cpu_fallback_executions"] == 0, ms_st

        # Fail-safe CPU fallback path inside mixed-mode subtree produces identical results
        monkeypatch.setenv("TQEX_GPU_SUBTREE_FORCE_CPU_FALLBACK", "1")
        fb_rows = conn.execute(mixed_subtree_sql).fetchall()
        ok, reason = compare_query_results(fb_rows, oracle_mixed_subtree, mixed_subtree_sql)
        assert ok, f"CPU fallback mismatch on mixed_subtree: {reason}"
        fb_st = conn.status()
        assert fb_st["operator_family"] == "subtree_cpu_fallback", fb_st
        monkeypatch.delenv("TQEX_GPU_SUBTREE_FORCE_CPU_FALLBACK", raising=False)

        # Kill-switch disables mixed-mode GPU subtree pushdown cleanly
        monkeypatch.setenv("TQEX_GPU_SUBTREE_PUSHDOWN", "0")
        ks_rows = conn.execute(mixed_subtree_sql).fetchall()
        ok, reason = compare_query_results(ks_rows, oracle_mixed_subtree, mixed_subtree_sql)
        assert ok, reason
        ks_st = conn.status()
        assert ks_st["selected_engine"] == "duckdb"
        assert ks_st["kernel_tier"] == "duckdb_fallback"
        assert ks_st["operator_family"] == "duckdb"
        monkeypatch.delenv("TQEX_GPU_SUBTREE_PUSHDOWN", raising=False)

    # Confirm zero libtqex_libtorch.so load (FAST_ONLY) in a clean subprocess CLI run
    probe_sql = subtree_queries[0][1]
    cli_res = run_cli(
        "sql",
        "--database",
        str(db_path),
        "--mode",
        "auto",
        "--device",
        gpu_device,
        "--read-only",
        "--show-status",
        "--format",
        "json",
        "--query",
        probe_sql,
    )
    assert cli_res.returncode == 0, cli_res.stderr
    cli_st = _parse_status_stderr(cli_res.stderr)
    assert cli_st["selected_engine"] == "tqex"
    assert cli_st["kernel_tier"] == "fused"
    assert cli_st["operator_family"] == "window_tcr_native_gpu"
    assert cli_st["cpu_fallback_executions"] == 0

