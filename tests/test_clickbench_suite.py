"""Comprehensive unit and live end-to-end tests for benchmarks/clickbench/."""

from __future__ import annotations

import concurrent.futures
import datetime
import decimal
import importlib.util
import json
import math
import os
import pathlib
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
from typing import Any

import duckdb
import pytest

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
CLICKBENCH_DIR = PROJECT_ROOT / "benchmarks" / "clickbench"
UPSTREAM_CLICKBENCH_DIR = pathlib.Path(
    os.environ.get(
        "CLICKBENCH_UPSTREAM_DIR",
        str(pathlib.Path.home() / ".cache" / "tenzza_scripts" / "ClickBench"),
    )
)
TEST_DUCKDB_THREADS = 2


def _load_module(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


verify_oracle = _load_module("tenzza_clickbench_verify_oracle", CLICKBENCH_DIR / "verify_oracle.py")
random_harness = _load_module("tenzza_clickbench_random_harness", CLICKBENCH_DIR / "run_random_vs_clickhouse.py")
server_mod = _load_module("tenzza_clickbench_server", CLICKBENCH_DIR / "server.py")


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


# ---------------------------------------------------------------------------
# 1. Static drop-in ClickBench contract tests
# ---------------------------------------------------------------------------


def test_dropin_files_permissions_and_contracts():
    executable_scripts = [
        "benchmark.sh",
        "install",
        "load",
        "start",
        "stop",
        "check",
        "query",
        "data-size",
    ]
    for name in executable_scripts:
        p = CLICKBENCH_DIR / name
        assert p.is_file(), f"missing script {name}"
        assert os.access(p, os.X_OK), f"script {name} must be executable"
        raw = p.read_bytes()
        assert b"\r\n" not in raw, f"script {name} must use LF line endings"

    # benchmark.sh exports required ClickBench variables (durable protocol).
    bench_sh = (CLICKBENCH_DIR / "benchmark.sh").read_text(encoding="utf-8")
    assert 'BENCH_DOWNLOAD_SCRIPT="download-hits-parquet-single"' in bench_sh
    assert "BENCH_DURABLE=yes" in bench_sh
    assert "BENCH_CONCURRENT_DURATION=0" not in bench_sh  # shared daemon keeps concurrent QPS enabled
    assert "BENCH_CHECK_TIMEOUT=1800" in bench_sh
    assert "exec ../lib/benchmark-common.sh" in bench_sh

    # check script uses a 30s timeout for cold-disk durable DB open + extension load.
    check_sh = (CLICKBENCH_DIR / "check").read_text(encoding="utf-8")
    assert "--max-time 30" in check_sh

    # load script must NEVER hardcode 99997497 row-count check and reflects BENCH_DURABLE=yes.
    load_sh = (CLICKBENCH_DIR / "load").read_text(encoding="utf-8")
    assert "99997497" not in load_sh
    assert "BENCH_DURABLE=yes" in load_sh
    assert "BENCH_DURABLE=no" not in load_sh

    # load.sql must prevent INT32 overflow on EventTime, ClientEventTime, LocalEventTime.
    load_sql = (CLICKBENCH_DIR / "load.sql").read_text(encoding="utf-8")
    for col in ("EventTime", "ClientEventTime", "LocalEventTime"):
        assert f"CAST({col} AS BIGINT) * 1000" in load_sql

    # queries.sql must have exactly 43 official ClickBench queries.
    queries = [
        line.strip()
        for line in (CLICKBENCH_DIR / "queries.sql").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(queries) == 43

    # template.json exact ClickBench durable metadata (no "in-memory" tag).
    tpl = json.loads((CLICKBENCH_DIR / "template.json").read_text(encoding="utf-8"))
    assert tpl == {
        "system": "TenzzaDB",
        "proprietary": "no",
        "hardware": "gpu",
        "tuned": "no",
        "category": "enthusiast",
        "tags": [
            "C++",
            "column-oriented",
            "DuckDB derivative",
            "embedded",
        ],
    }
    assert "in-memory" not in tpl["tags"]

    # server.py must use stdlib http.server only (zero fastapi/uvicorn, zero Tenzza capacity tuning).
    srv_src = (CLICKBENCH_DIR / "server.py").read_text(encoding="utf-8")
    assert "fastapi" not in srv_src.lower()
    assert "uvicorn" not in srv_src.lower()
    assert "TENZZA_NATIVE_GROUPED_MAX_GROUPS" not in srv_src
    assert "TENZZA_RESIDENT_" not in srv_src
    mem_limit = server_mod.compute_default_memory_limit()
    assert re.fullmatch(r"[1-9]\d*(?:KB|MB|GB|TB)", mem_limit), f"invalid memory_limit {mem_limit!r}"


# ---------------------------------------------------------------------------
# 2. verify_oracle.py unit tests (true positives & false-positive rejection)
# ---------------------------------------------------------------------------


def test_oracle_stage1_exact_and_type_boundaries():
    sql = "SELECT id, label, score, dt FROM t ORDER BY id"
    ref = [
        [435090932899640449, "", 1.234567, datetime.datetime(2013, 7, 1, 12, 30, 0)],
        [435090932899640450, None, decimal.Decimal("2.50000"), datetime.date(2013, 7, 2)],
    ]
    # Exact match with float within 1e-5 and normalized ISO timestamp string.
    cand_ok = [
        [435090932899640449, "", 1.234569, "2013-07-01T12:30:00.000000"],
        [435090932899640450, None, 2.5, "2013-07-02"],
    ]
    ok, reason = verify_oracle.compare_query_results(cand_ok, ref, sql)
    assert ok, reason

    # NULL vs "" confusion MUST be rejected.
    cand_null_vs_empty = [
        [435090932899640449, None, 1.234567, "2013-07-01 12:30:00"],
        [435090932899640450, None, 2.5, "2013-07-02"],
    ]
    ok, _ = verify_oracle.compare_query_results(cand_null_vs_empty, ref, sql)
    assert not ok

    # 64-bit integer off-by-1 MUST be rejected (no lossy float conversion).
    cand_int64_off = [
        [435090932899640450, "", 1.234567, "2013-07-01 12:30:00"],
        [435090932899640450, None, 2.5, "2013-07-02"],
    ]
    ok, _ = verify_oracle.compare_query_results(cand_int64_off, ref, sql)
    assert not ok

    # bool vs int confusion MUST be rejected.
    ok, _ = verify_oracle.compare_query_results([[True]], [[1]], "SELECT flag FROM t")
    assert not ok

    # Extra / missing row MUST be rejected.
    ok, _ = verify_oracle.compare_query_results(ref[:1], ref, sql)
    assert not ok
    ok, _ = verify_oracle.compare_query_results(ref + [ref[0]], ref, sql)
    assert not ok

    # Mutated float beyond tolerance MUST be rejected.
    cand_bad_float = [
        [435090932899640449, "", 1.235, "2013-07-01 12:30:00"],
        [435090932899640450, None, 2.5, "2013-07-02"],
    ]
    ok, _ = verify_oracle.compare_query_results(cand_bad_float, ref, sql)
    assert not ok


def test_oracle_stage2_unordered_only_without_order_by():
    ref = [[1, "a"], [2, "b"], [3, "c"]]
    swapped = [[3, "c"], [1, "a"], [2, "b"]]

    # Without ORDER BY: valid multiset permutation ACCEPTED.
    ok, reason = verify_oracle.compare_query_results(swapped, ref, "SELECT k, v FROM items")
    assert ok, reason

    # Mutated value without ORDER BY: REJECTED.
    mutated = [[3, "c"], [1, "WRONG"], [2, "b"]]
    ok, _ = verify_oracle.compare_query_results(mutated, ref, "SELECT k, v FROM items")
    assert not ok

    # WITH ORDER BY: swapped sort keys MUST BE REJECTED!
    ok, reason = verify_oracle.compare_query_results(swapped, ref, "SELECT k, v FROM items ORDER BY k ASC")
    assert not ok, f"wrong sort order should have failed, got {reason}"


def test_oracle_stage3_tie_boundary_with_and_without_db(tmp_path):
    db_file = tmp_path / "tie_test.duckdb"
    con = duckdb.connect(str(db_file), config={"threads": str(TEST_DUCKDB_THREADS)})
    con.execute(
        """
        CREATE TABLE items (
            grp VARCHAR,
            score INTEGER,
            ts INTEGER,
            payload VARCHAR
        );
        INSERT INTO items VALUES
            ('top', 100, 10, 'p0'),
            ('top', 100, 10, 'p1'),
            ('top', 100, 10, 'p2'),
            ('mid_a', 50, 20, 'm0'),
            ('mid_a', 50, 20, 'm1'),
            ('mid_b', 50, 20, 'm2'),
            ('mid_b', 50, 20, 'm3'),
            ('tie_1', 10, 30, 't1'),
            ('tie_2', 10, 30, 't2'),
            ('tie_3', 10, 30, 't3');
        """
    )
    con.close()

    # --- Case A: GROUP BY ... ORDER BY ... LIMIT 4 ---
    sql_grp = "SELECT grp, COUNT(*) AS c FROM items GROUP BY grp ORDER BY c DESC LIMIT 4"
    # Ground truth: top=3, mid_a=2, mid_b=2, tie_1=1, tie_2=1, tie_3=1
    ref_grp = [["top", 3], ["mid_a", 2], ["mid_b", 2], ["tie_1", 1]]

    # 1. Pure in-tier permutation (mid_a <-> mid_b): ACCEPTED even without db_path.
    cand_in_tier = [["top", 3], ["mid_b", 2], ["mid_a", 2], ["tie_1", 1]]
    ok, reason = verify_oracle.compare_query_results(cand_in_tier, ref_grp, sql_grp)
    assert ok, reason

    # 2. Different valid boundary tie group (tie_2 instead of tie_1):
    #    REJECTED without db_path, ACCEPTED with db_path!
    cand_boundary_valid = [["top", 3], ["mid_b", 2], ["mid_a", 2], ["tie_2", 1]]
    ok_no_db, _ = verify_oracle.compare_query_results(cand_boundary_valid, ref_grp, sql_grp)
    assert not ok_no_db
    ok_with_db, reason = verify_oracle.compare_query_results(
        cand_boundary_valid, ref_grp, sql_grp, db_path=db_file
    )
    assert ok_with_db, reason

    # 3. Fabricated / wrong-count boundary tie row: REJECTED even with db_path!
    cand_boundary_fake = [["top", 3], ["mid_a", 2], ["mid_b", 2], ["nonexistent", 1]]
    ok, _ = verify_oracle.compare_query_results(cand_boundary_fake, ref_grp, sql_grp, db_path=db_file)
    assert not ok

    # 4. Duplicate GROUP BY key at boundary: REJECTED!
    cand_dup_key = [["top", 3], ["mid_a", 2], ["mid_b", 2], ["mid_a", 1]]
    ok, _ = verify_oracle.compare_query_results(cand_dup_key, ref_grp, sql_grp, db_path=db_file)
    assert not ok

    # 5. Wrong sort order at row 0: REJECTED!
    cand_wrong_order = [["mid_a", 2], ["top", 3], ["mid_b", 2], ["tie_1", 1]]
    ok, _ = verify_oracle.compare_query_results(cand_wrong_order, ref_grp, sql_grp, db_path=db_file)
    assert not ok

    # --- Case B: Non-grouped unprojected ORDER BY ... LIMIT (Q25 pattern) ---
    sql_unproj = "SELECT payload FROM items ORDER BY ts ASC LIMIT 4"
    # ts=10 -> {p0, p1, p2}; ts=20 -> {m0, m1, m2, m3}
    ref_unproj = [["p0"], ["p1"], ["p2"], ["m0"]]
    cand_unproj_ok = [["p2"], ["p0"], ["p1"], ["m3"]]
    ok, reason = verify_oracle.compare_query_results(cand_unproj_ok, ref_unproj, sql_unproj, db_path=db_file)
    assert ok, reason

    # Putting a ts=30 row ('t1') at boundary position 3 (ts=20 tier): REJECTED!
    cand_unproj_bad = [["p0"], ["p1"], ["p2"], ["t1"]]
    ok, _ = verify_oracle.compare_query_results(cand_unproj_bad, ref_unproj, sql_unproj, db_path=db_file)
    assert not ok


def test_validate_clickbench_43q_json_with_upstream_validator(tmp_path):
    date_dir = tmp_path / "20261206"
    date_dir.mkdir(parents=True)
    sample_json = date_dir / "sample-gpu.json"
    tpl_path = CLICKBENCH_DIR / "template.json"
    tpl = json.loads(tpl_path.read_text(encoding="utf-8"))

    valid_payload = {
        "system": tpl["system"],
        "date": "2026-12-06",
        "machine": "local-rtx4090-24gb",
        "cluster_size": 1,
        "proprietary": tpl["proprietary"],
        "tuned": tpl["tuned"],
        "tags": tpl["tags"],
        "load_time": 12.34,
        "data_size": 15000000000,
        "result": [[0.100, 0.005, 0.004] for _ in range(43)],
    }
    sample_json.write_text(json.dumps(valid_payload, indent=2), encoding="utf-8")

    base = UPSTREAM_CLICKBENCH_DIR if (UPSTREAM_CLICKBENCH_DIR / "validate-results.py").is_file() else None
    ok, errs = verify_oracle.validate_clickbench_43q_json(sample_json, tpl_path, clickbench_base=base)
    assert ok, errs

    # Bad result length must fail.
    bad_json = date_dir / "bad.json"
    bad_payload = dict(valid_payload, result=[[0.1, 0.01, 0.01] for _ in range(42)])
    bad_json.write_text(json.dumps(bad_payload), encoding="utf-8")
    ok, errs = verify_oracle.validate_clickbench_43q_json(bad_json, tpl_path, clickbench_base=None)
    assert not ok and errs


# ---------------------------------------------------------------------------
# 3. run_random_vs_clickhouse.py math & --validate-report tests
# ---------------------------------------------------------------------------


def test_random_widening_math_matches_upstream_exact():
    # Synthetic 43Q matrices (including one null try to test hot_time(runs[1:])).
    tq_43 = [[0.5, 0.02, 0.01]] * 42 + [[0.5, None, 0.04]]
    ch_43 = [[1.0, 0.09, 0.11]] * 42 + [[1.0, 0.19, 0.21]]

    # Expected:
    # 42 queries: (0.01 + 0.01) / (0.01 + 0.09) = 0.02 / 0.10 = 0.20
    # 1 query:    (0.01 + 0.04) / (0.01 + 0.19) = 0.05 / 0.20 = 0.25
    expected_std_gap = math.exp((42 * math.log(0.20) + math.log(0.25)) / 43.0)
    got_std_gap = random_harness.compute_standard_gap(tq_43, ch_43)
    assert got_std_gap is not None
    assert abs(got_std_gap - expected_std_gap) < 1e-12

    # Random executions with 1 failed execution on q2 -> 5x penalty of slowest correct (max(1.0, 0.8) = 1.0 -> 5.0).
    ch_execs = [
        {"id": "q1", "repeat": 1, "status": "ok", "time": 0.49},
        {"id": "q1", "repeat": 2, "status": "ok", "time": 0.49},
        {"id": "q2", "repeat": 1, "status": "ok", "time": 0.99},
        {"id": "q2", "repeat": 2, "status": "ok", "time": 0.99},
    ]
    tq_execs = [
        {"id": "q1", "repeat": 1, "status": "ok", "time": 0.19},
        {"id": "q1", "repeat": 2, "status": "ok", "time": 0.19},
        {"id": "q2", "repeat": 1, "status": "ok", "time": 0.99},
        {"id": "q2", "repeat": 2, "status": "wrong", "time": 0.10},
    ]
    rm = random_harness.compute_random_metrics(tq_execs, ch_execs)
    # q1: tq_avg=0.19, ch_avg=0.49 -> (0.01+0.19)/(0.01+0.49) = 0.20/0.50 = 0.4
    # q2: penalty = 5 * 0.99 = 4.95 -> tq_avg = (0.99 + 4.95)/2 = 2.97, ch_avg = 0.99
    #     ratio = (0.01 + 2.97)/(0.01 + 0.99) = 2.98 / 1.00 = 2.98
    expected_rand_gap = math.exp((math.log(0.4) + math.log(2.98)) / 2.0)
    assert abs(rm["random_gap"] - expected_rand_gap) < 1e-12

    # Cross-check directly against upstream metrics.py + production.py if present on disk.
    upstream_lib = UPSTREAM_CLICKBENCH_DIR / "random" / "lib"
    if (upstream_lib / "metrics.py").is_file() and (upstream_lib / "production.py").is_file():
        sys.path.insert(0, str(upstream_lib))
        try:
            up_metrics = _load_module("upstream_cb_metrics", upstream_lib / "metrics.py")
            up_prod = _load_module("upstream_cb_prod", upstream_lib / "production.py")
            group = [
                {"directory": "tenzza", "executions": tq_execs, "counts": {"ok": 3, "wrong": 1}, "restarts": 0, "total_time": 1.47, "parallel": 4, "query_timeout": 600},
                {"directory": "clickhouse", "executions": ch_execs, "counts": {"ok": 4}, "restarts": 0, "total_time": 2.96, "parallel": 4, "query_timeout": 600},
            ]
            up_gaps = up_prod.random_gaps(group)
            up_gm = up_metrics.geomeans(group)
            assert abs(rm["random_gap"] - up_gaps["tenzza"]) < 1e-9
            assert abs(rm["geomeans"]["tenzza"] - up_gm["tenzza"]) < 1e-9
            assert abs(rm["geomeans"]["clickhouse"] - up_gm["clickhouse"]) < 1e-9
        finally:
            sys.path.remove(str(upstream_lib))

    # Verdict tiers: Production <= 2.0, Challenger <= 10.0 (timeouts OK for challenger), Enthusiast otherwise.
    v_prod = random_harness.compute_widening_verdict(0.5, 0.9, restarts=0, crashed=0, timeouts=0)
    assert v_prod["level"] == "production" and v_prod["production_passes"] and v_prod["challenger_passes"]

    v_chal = random_harness.compute_widening_verdict(0.25, 1.15, restarts=0, crashed=0, timeouts=0)
    assert v_chal["level"] == "challenger" and (not v_chal["production_passes"]) and v_chal["challenger_passes"]

    v_chal_to = random_harness.compute_widening_verdict(0.5, 0.9, restarts=0, crashed=0, timeouts=1)
    assert v_chal_to["level"] == "challenger" and (not v_chal_to["production_passes"]) and v_chal_to["challenger_passes"]

    v_enth_wide = random_harness.compute_widening_verdict(0.2, 2.5, restarts=0, crashed=0, timeouts=0)
    assert v_enth_wide["level"] == "enthusiast" and (not v_enth_wide["challenger_passes"])

    v_enth_crash = random_harness.compute_widening_verdict(0.5, 0.5, restarts=0, crashed=1, timeouts=0)
    assert v_enth_crash["level"] == "enthusiast" and (not v_enth_crash["challenger_passes"])

    v_enth_restart = random_harness.compute_widening_verdict(0.5, 0.5, restarts=1, crashed=0, timeouts=0)
    assert v_enth_restart["level"] == "enthusiast" and (not v_enth_restart["challenger_passes"])


def test_random_report_validator_and_tsv_comparator(tmp_path):
    # Verify validate_output_against_tsv with Tenzza TSV formatting (NULL vs empty, dates, floats).
    ref_tsv = b"id\tname\tval\tdt\n1\t\\N\t1.500000\t2013-07-01 00:00:00\n2\talice\t2.25\t2013-07-02 12:00:00\n"
    tenzza_out = b"1\tNULL\t1.5\t2013-07-01 00:00:00\n2\talice\t2.2500001\t2013-07-02 12:00:00\n"
    st, detail = random_harness.validate_output_against_tsv(ref_tsv, tenzza_out)
    assert st == "ok", detail

    bad_out = b"1\tNULL\t9.9\t2013-07-01 00:00:00\n2\talice\t2.25\t2013-07-02 12:00:00\n"
    st, _ = random_harness.validate_output_against_tsv(ref_tsv, bad_out)
    assert st == "wrong"

    # Build a valid random-vs-clickhouse report and validate via CLI --validate-report.
    tq_43 = [[0.2, 0.01, 0.01] for _ in range(43)]
    ch_43 = [[0.5, 0.07, 0.08] for _ in range(43)]
    std_gap = random_harness.compute_standard_gap(tq_43, ch_43)

    tq_execs = [
        {"id": f"q00{q}", "repeat": r, "worker": 0, "status": "ok", "start": 0.1 * q, "time": 0.25, "reported_time": 0.24, "detail": ""}
        for q in (1, 2)
        for r in (1, 2, 3)
    ]
    ch_execs = [
        {"id": f"q00{q}", "repeat": r, "worker": 0, "status": "ok", "start": 0.1 * q, "time": 0.20, "reported_time": 0.19, "detail": ""}
        for q in (1, 2)
        for r in (1, 2, 3)
    ]
    tq_run = {"directory": "tenzza", "total_time": 0.5, "parallel": 4, "repeats": 3, "query_timeout": 600, "restarts": 0, "counts": {"ok": 6}, "executions": tq_execs}
    ch_run = {"directory": "clickhouse", "threads_mode": "default", "total_time": 0.4, "parallel": 4, "repeats": 3, "query_timeout": 600, "restarts": 0, "counts": {"ok": 6}, "executions": ch_execs}
    rm = random_harness.compute_random_metrics(tq_run, ch_run)
    verdict = random_harness.compute_widening_verdict(std_gap, rm["random_gap"])

    report = {
        "schema_version": 1,
        "benchmark": "clickbench_random_vs_clickhouse",
        "date": "2026-12-06",
        "machine": "local-rtx4090-24gb",
        "group_id": "2ce46201-be57-4fc3-9daf-684c4c53b85d",
        "group_date": "2026-11-12",
        "seed": "test-seed",
        "rows": 99997497,
        "parallel": 4,
        "repeats": 3,
        "query_timeout": 600,
        "queries_count": 2,
        "standard_43q": {
            "tenzza_result": tq_43,
            "clickhouse_result": ch_43,
            "standard_gap": std_gap,
            "clickhouse_threads": "default",
        },
        "random_run": {"tenzza": tq_run, "clickhouse": ch_run},
        "verdict": verdict,
    }
    report_path = tmp_path / "random-vs-clickhouse-sample.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    proc = subprocess.run(
        [sys.executable, str(CLICKBENCH_DIR / "run_random_vs_clickhouse.py"), "--validate-report", str(report_path)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr

    # Tampering with widening must be caught and rejected!
    tampered = json.loads(report_path.read_text(encoding="utf-8"))
    tampered["verdict"]["widening"] = 1.0
    tampered["verdict"]["level"] = "production"
    tampered_path = tmp_path / "tampered.json"
    tampered_path.write_text(json.dumps(tampered), encoding="utf-8")
    ok, errs = random_harness.validate_random_report(tampered_path)
    assert not ok and any("widening" in e for e in errs)


# ---------------------------------------------------------------------------
# 4. Live end-to-end smoke test exercising REAL benchmarks/clickbench scripts
# ---------------------------------------------------------------------------


def _generate_bounded_hits_parquet(parquet_path: pathlib.Path, num_rows: int = 300) -> None:
    """Create a bounded Parquet file with the exact 105-column ClickBench layout.

    Uses INT32 Unix timestamps (~1.37e9) for EventTime/ClientEventTime/LocalEventTime
    so load.sql MUST cast to BIGINT before multiplying by 1000 (regression test for
    INT32 multiplication overflow).
    """
    con = duckdb.connect(":memory:", config={"threads": str(TEST_DUCKDB_THREADS)})
    try:
        con.execute(
            f"""
            COPY (
                SELECT
                    CAST(i AS BIGINT) AS WatchID,
                    CAST(1 AS SMALLINT) AS JavaEnable,
                    CASE WHEN i % 5 = 0 THEN 'Google Search Page ' || CAST(i AS VARCHAR) ELSE 'Title ' || CAST(i AS VARCHAR) END AS Title,
                    CAST(1 AS SMALLINT) AS GoodEvent,
                    CAST(1372636800 + (i * 60) AS INTEGER) AS EventTime,
                    CAST(15887 + (i % 15) AS USMALLINT) AS EventDate,
                    CAST(CASE WHEN i % 2 = 0 THEN 62 ELSE 100 + (i % 5) END AS INTEGER) AS CounterID,
                    CAST(1000000 + (i % 25) AS INTEGER) AS ClientIP,
                    CAST(i % 10 AS INTEGER) AS RegionID,
                    CAST(435090932899640449 + (i % 40) AS BIGINT) AS UserID,
                    CAST(0 AS SMALLINT) AS CounterClass,
                    CAST(i % 4 AS SMALLINT) AS OS,
                    CAST(i % 7 AS SMALLINT) AS UserAgent,
                    CASE WHEN i % 3 = 0 THEN 'https://example.org/google/item/' || CAST(i % 20 AS VARCHAR)
                         ELSE 'https://site.test/page/' || CAST(i % 30 AS VARCHAR) END AS URL,
                    CASE WHEN i % 4 = 0 THEN 'https://www.ref.example/path/' || CAST(i % 10 AS VARCHAR) ELSE '' END AS Referer,
                    CAST(0 AS SMALLINT) AS IsRefresh,
                    CAST(0 AS SMALLINT) AS RefererCategoryID,
                    CAST(0 AS INTEGER) AS RefererRegionID,
                    CAST(0 AS SMALLINT) AS URLCategoryID,
                    CAST(0 AS INTEGER) AS URLRegionID,
                    CAST(1280 + (i % 4) * 160 AS SMALLINT) AS ResolutionWidth,
                    CAST(720 AS SMALLINT) AS ResolutionHeight,
                    CAST(24 AS SMALLINT) AS ResolutionDepth,
                    CAST(11 AS SMALLINT) AS FlashMajor,
                    CAST(0 AS SMALLINT) AS FlashMinor,
                    '' AS FlashMinor2,
                    CAST(0 AS SMALLINT) AS NetMajor,
                    CAST(0 AS SMALLINT) AS NetMinor,
                    CAST(10 AS SMALLINT) AS UserAgentMajor,
                    '0' AS UserAgentMinor,
                    CAST(1 AS SMALLINT) AS CookieEnable,
                    CAST(1 AS SMALLINT) AS JavascriptEnable,
                    CAST(i % 2 AS SMALLINT) AS IsMobile,
                    CAST(i % 3 AS SMALLINT) AS MobilePhone,
                    CASE WHEN i % 3 = 0 THEN 'ModelA' ELSE '' END AS MobilePhoneModel,
                    '' AS Params,
                    CAST(0 AS INTEGER) AS IPNetworkID,
                    CAST(CASE WHEN i % 2 = 0 THEN -1 ELSE 6 END AS SMALLINT) AS TraficSourceID,
                    CAST(i % 3 AS SMALLINT) AS SearchEngineID,
                    CASE WHEN i % 2 = 0 THEN 'query_' || CAST(i % 15 AS VARCHAR) ELSE '' END AS SearchPhrase,
                    CAST(i % 2 AS SMALLINT) AS AdvEngineID,
                    CAST(0 AS SMALLINT) AS IsArtifical,
                    CAST(1024 AS SMALLINT) AS WindowClientWidth,
                    CAST(768 AS SMALLINT) AS WindowClientHeight,
                    CAST(0 AS SMALLINT) AS ClientTimeZone,
                    CAST(1372636800 + (i * 60) AS INTEGER) AS ClientEventTime,
                    CAST(0 AS SMALLINT) AS SilverlightVersion1,
                    CAST(0 AS SMALLINT) AS SilverlightVersion2,
                    CAST(0 AS INTEGER) AS SilverlightVersion3,
                    CAST(0 AS SMALLINT) AS SilverlightVersion4,
                    'utf-8' AS PageCharset,
                    CAST(1 AS INTEGER) AS CodeVersion,
                    CAST(1 AS SMALLINT) AS IsLink,
                    CAST(0 AS SMALLINT) AS IsDownload,
                    CAST(1 AS SMALLINT) AS IsNotBounce,
                    CAST(i AS BIGINT) AS FUniqID,
                    '' AS OriginalURL,
                    CAST(i AS INTEGER) AS HID,
                    CAST(0 AS SMALLINT) AS IsOldCounter,
                    CAST(0 AS SMALLINT) AS IsEvent,
                    CAST(0 AS SMALLINT) AS IsParameter,
                    CAST(0 AS SMALLINT) AS DontCountHits,
                    CAST(0 AS SMALLINT) AS WithHash,
                    'A' AS HitColor,
                    CAST(1372636800 + (i * 60) AS INTEGER) AS LocalEventTime,
                    CAST(30 AS SMALLINT) AS Age,
                    CAST(1 AS SMALLINT) AS Sex,
                    CAST(1 AS SMALLINT) AS Income,
                    CAST(0 AS SMALLINT) AS Interests,
                    CAST(0 AS SMALLINT) AS Robotness,
                    CAST(0 AS INTEGER) AS RemoteIP,
                    CAST(0 AS INTEGER) AS WindowName,
                    CAST(0 AS INTEGER) AS OpenerName,
                    CAST(1 AS SMALLINT) AS HistoryLength,
                    'en' AS BrowserLanguage,
                    'US' AS BrowserCountry,
                    '' AS SocialNetwork,
                    '' AS SocialAction,
                    CAST(0 AS SMALLINT) AS HTTPError,
                    CAST(0 AS INTEGER) AS SendTiming,
                    CAST(0 AS INTEGER) AS DNSTiming,
                    CAST(0 AS INTEGER) AS ConnectTiming,
                    CAST(0 AS INTEGER) AS ResponseStartTiming,
                    CAST(0 AS INTEGER) AS ResponseEndTiming,
                    CAST(0 AS INTEGER) AS FetchTiming,
                    CAST(0 AS SMALLINT) AS SocialSourceNetworkID,
                    '' AS SocialSourcePage,
                    CAST(0 AS BIGINT) AS ParamPrice,
                    '' AS ParamOrderID,
                    '' AS ParamCurrency,
                    CAST(0 AS SMALLINT) AS ParamCurrencyID,
                    '' AS OpenstatServiceName,
                    '' AS OpenstatCampaignID,
                    '' AS OpenstatAdID,
                    '' AS OpenstatSourceID,
                    '' AS UTMSource,
                    '' AS UTMMedium,
                    '' AS UTMCampaign,
                    '' AS UTMContent,
                    '' AS UTMTerm,
                    '' AS FromTag,
                    CAST(0 AS SMALLINT) AS HasGCLID,
                    CAST(3594120000172545465 AS BIGINT) AS RefererHash,
                    CAST(2868770270353813622 AS BIGINT) AS URLHash,
                    CAST(0 AS INTEGER) AS CLID
                FROM range(0, {num_rows}) AS t(i)
            ) TO '{str(parquet_path).replace("'", "''")}' (FORMAT PARQUET);
            """
        )
    finally:
        con.close()


def _wait_check(env: dict[str, str], cwd: pathlib.Path, timeout_s: float = 30.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        proc = subprocess.run([str(CLICKBENCH_DIR / "check")], cwd=str(cwd), env=env, capture_output=True)
        if proc.returncode == 0:
            return
        time.sleep(0.1)
    log_path = pathlib.Path(env["BENCH_TENZZA_LOGFILE"])
    log_txt = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
    raise AssertionError(f"./check did not pass within {timeout_s}s; server.log:\n{log_txt}")


def test_live_clickbench_lifecycle_and_4way_concurrency(tmp_path):
    num_rows = 300
    parquet_path = tmp_path / "hits.parquet"
    db_path = tmp_path / "hits.db"
    pid_path = tmp_path / "server.pid"
    log_path = tmp_path / "server.log"
    port = _pick_free_port()

    _generate_bounded_hits_parquet(parquet_path, num_rows=num_rows)

    env = os.environ.copy()
    env["BENCH_TENZZA_PORT"] = str(port)
    env["BENCH_TENZZA_DB"] = str(db_path)
    env["BENCH_TENZZA_PARQUET"] = str(parquet_path)
    env["BENCH_TENZZA_PIDFILE"] = str(pid_path)
    env["BENCH_TENZZA_LOGFILE"] = str(log_path)
    env["TENZZA_PYTHON"] = sys.executable
    env["TENZZA_PROJECT_ROOT"] = str(PROJECT_ROOT)
    env["RANDOM_SKIP_SYNC"] = "1"

    def run_script(name: str, *, stdin_sql: str | None = None, check: bool = True) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [str(CLICKBENCH_DIR / name)],
            input=stdin_sql,
            cwd=str(tmp_path),
            env=env,
            capture_output=True,
            text=True,
            check=check,
            timeout=120,
        )

    try:
        # Step 1: ./start + ./check MUST succeed BEFORE hits.db exists!
        assert not db_path.exists()
        run_script("start")
        _wait_check(env, tmp_path)
        assert not db_path.exists()

        # Step 2: Initial ./load builds durable hits.db + companion hits.tzdb from hits.parquet.
        tzdb_path = db_path.with_suffix(".tzdb")
        load_res = run_script("load")
        assert "Load (server-reported):" in load_res.stdout
        assert db_path.is_file()
        assert tzdb_path.is_file()
        _wait_check(env, tmp_path)

        # Step 3: ./data-size prints integer > 0 matching total durable on-disk size (hits.db + hits.tzdb).
        ds_res = run_script("data-size")
        size_bytes = int(ds_res.stdout.strip())
        assert size_bytes > 0
        assert size_bytes == db_path.stat().st_size + tzdb_path.stat().st_size

        # Step 4: Per-query restart (./stop -> ./start -> ./check -> ./load with existing hits.db + hits.tzdb)
        # MUST NOT rebuild durable files!
        stat_before = db_path.stat()
        tzdb_stat_before = tzdb_path.stat()
        run_script("stop")
        assert not pid_path.exists()
        assert run_script("check", check=False).returncode != 0

        run_script("start")
        _wait_check(env, tmp_path)
        run_script("load")
        stat_after = db_path.stat()
        tzdb_stat_after = tzdb_path.stat()
        assert stat_after.st_ino == stat_before.st_ino
        assert stat_after.st_mtime_ns == stat_before.st_mtime_ns
        assert tzdb_stat_after.st_ino == tzdb_stat_before.st_ino
        assert tzdb_stat_after.st_mtime_ns == tzdb_stat_before.st_mtime_ns

        # Step 5: ./query executes both ClickBench SQL and arbitrary non-ClickBench SQL!
        q1 = run_script("query", stdin_sql="SELECT COUNT(*) FROM hits;\n")
        assert q1.stdout.strip() == str(num_rows)
        q1_elapsed = float(q1.stderr.strip().splitlines()[-1])
        assert q1_elapsed >= 0.0

        # Verify EventTime timestamp conversion worked (ClickBench Q7/Q43 style).
        q_ts = run_script(
            "query",
            stdin_sql="SELECT MIN(EventDate), COUNT(*) FROM hits WHERE EventTime >= TIMESTAMP '2013-07-01 00:00:00';\n",
        )
        assert q_ts.stdout.strip() == f"2013-07-01\t{num_rows}"
        assert float(q_ts.stderr.strip().splitlines()[-1]) >= 0.0

        # Arbitrary non-ClickBench SQL (proving zero query-ID lookup).
        q_arb = run_script("query", stdin_sql="SELECT 42 AS answer, 'hello' AS tag;\n")
        assert q_arb.stdout.strip() == "42\thello"
        assert float(q_arb.stderr.strip().splitlines()[-1]) >= 0.0

        # Step 6: 4 concurrent ./query workers mixing hits aggregations + CTE/window SQL!
        concurrent_queries = [
            "SELECT COUNT(*), SUM(AdvEngineID) FROM hits;",
            "SELECT RegionID, COUNT(*) AS c FROM hits GROUP BY RegionID ORDER BY c DESC, RegionID ASC LIMIT 5;",
            (
                "WITH per_reg AS (SELECT RegionID, COUNT(DISTINCT UserID) AS u FROM hits GROUP BY RegionID) "
                "SELECT RegionID, u, ROW_NUMBER() OVER (ORDER BY u DESC, RegionID ASC) AS rn "
                "FROM per_reg ORDER BY rn LIMIT 5;"
            ),
            "SELECT SearchPhrase, COUNT(*) AS c FROM hits WHERE SearchPhrase <> '' GROUP BY SearchPhrase ORDER BY c DESC, SearchPhrase ASC LIMIT 5;",
        ]

        # Compute vanilla DuckDB ground truth from hits.parquet for all 4 concurrent queries.
        ref_db_path = tmp_path / "ref_hits.db"
        ref_con = duckdb.connect(str(ref_db_path), config={"threads": str(TEST_DUCKDB_THREADS)})
        try:
            ref_con.execute((CLICKBENCH_DIR / "create.sql").read_text(encoding="utf-8"))
            ref_load_sql = (CLICKBENCH_DIR / "load.sql").read_text(encoding="utf-8").replace(
                "'hits.parquet'", f"'{parquet_path}'"
            )
            ref_con.execute(ref_load_sql)
            ref_con.execute("CHECKPOINT")
            ref_results = [ref_con.execute(sql).fetchall() for sql in concurrent_queries]
        finally:
            ref_con.close()

        def _invoke_query(sql: str) -> tuple[int, str, str]:
            p = run_script("query", stdin_sql=sql + "\n", check=False)
            return p.returncode, p.stdout, p.stderr

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(_invoke_query, sql) for sql in concurrent_queries * 2]
            outputs = [f.result() for f in futs]

        for idx, (rc, stdout, stderr) in enumerate(outputs):
            sql = concurrent_queries[idx % len(concurrent_queries)]
            ref_rows = ref_results[idx % len(concurrent_queries)]
            assert rc == 0, f"concurrent query {idx} failed: stderr={stderr}"
            elapsed = float(stderr.strip().splitlines()[-1])
            assert elapsed >= 0.0
            lines = [line for line in stdout.splitlines() if line != ""]
            assert len(lines) == len(ref_rows), f"row count mismatch on {sql}: {lines} vs {ref_rows}"
            parsed_cand = [
                [
                    None if cell == "NULL"
                    else int(cell) if re.fullmatch(r"-?\d+", cell)
                    else cell
                    for cell in line.split("\t")
                ]
                for line in lines
            ]
            ok, reason = verify_oracle.compare_query_results(parsed_cand, ref_rows, sql, db_path=ref_db_path)
            assert ok, f"concurrent query {idx} oracle mismatch ({reason}): cand={parsed_cand} ref={ref_rows}"

        # Step 7: ./stop cleanly terminates server.
        run_script("stop")
        assert not pid_path.exists()
        assert run_script("check", check=False).returncode != 0

        # Step 8: Verify TENZZA_CLICKBENCH_TRACE_STATUS=1 + TENZZA_QUERY_DUMP_JSON without distorting stdout/stderr.
        trace_env = dict(env)
        trace_env["TENZZA_CLICKBENCH_TRACE_STATUS"] = "1"
        dump_file = tmp_path / "trace_dump.json"
        trace_env["TENZZA_QUERY_DUMP_JSON"] = str(dump_file)
        subprocess.run([str(CLICKBENCH_DIR / "start")], cwd=str(tmp_path), env=trace_env, check=True, capture_output=True)
        _wait_check(trace_env, tmp_path)
        subprocess.run([str(CLICKBENCH_DIR / "load")], cwd=str(tmp_path), env=trace_env, check=True, capture_output=True)
        tr = subprocess.run(
            [str(CLICKBENCH_DIR / "query")],
            input="SELECT COUNT(*) FROM hits WHERE AdvEngineID <> 0;\n",
            cwd=str(tmp_path),
            env=trace_env,
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
        )
        assert int(tr.stdout.strip()) >= 0
        assert float(tr.stderr.strip().splitlines()[-1]) >= 0.0
        dumped = json.loads(dump_file.read_text(encoding="utf-8"))
        # Small .tzdb queries may intentionally complete with zero GPU library load (CPU_ONLY),
        # while GPU-resident execution reports NATIVE_ONLY.
        assert dumped["runtime_mode"] in ("NATIVE_ONLY", "CPU_ONLY")
        assert dumped["status"]["selected_engine"] == "tenzza"
        assert dumped["status"]["native_physical_children"] == 0
        assert dumped["status"]["cpu_fallback_executions"] == 0
        subprocess.run([str(CLICKBENCH_DIR / "stop")], cwd=str(tmp_path), env=trace_env, check=True, capture_output=True)
    finally:
        run_script("stop", check=False)
# ---------------------------------------------------------------------------
# 5. AC-1.2 two-state /health readiness lifecycle (Python & C++ HTTP servers)
# ---------------------------------------------------------------------------


def _http_request(
    port: int,
    method: str,
    path: str,
    *,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 30.0,
) -> tuple[int, dict[str, str], bytes]:
    url = f"http://127.0.0.1:{port}{path}"
    req = urllib.request.Request(url, data=body, method=method, headers=headers or {})
    try:
        with _NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
            return int(resp.status), hdrs, resp.read()
    except urllib.error.HTTPError as exc:
        hdrs = {k.lower(): v for k, v in exc.headers.items()}
        return int(exc.code), hdrs, exc.read()


def _wait_server_listening(port: int, env: dict[str, str], timeout_s: float = 15.0) -> dict[str, Any]:
    """Wait until GET /status responds 200 without invoking GET /health."""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            code, _, body = _http_request(port, "GET", "/status", timeout=2.0)
            if code == 200:
                return json.loads(body.decode("utf-8"))
        except Exception:
            time.sleep(0.05)
    log_path = pathlib.Path(env["BENCH_TENZZA_LOGFILE"])
    log_txt = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
    raise AssertionError(f"server /status did not become reachable within {timeout_s}s; server.log:\n{log_txt}")


@pytest.mark.parametrize("server_backend", ["python", "cpp"])
def test_two_state_health_readiness_lifecycle(tmp_path: pathlib.Path, server_backend: str):
    """AC-1.2: Verify identical two-state /health readiness on Python server.py and C++ tenzza_server."""
    cpp_bin = PROJECT_ROOT / "engine" / "server" / "build" / "tenzza_server"
    if server_backend == "cpp" and not cpp_bin.is_file():
        pytest.skip(f"tenzza_server not built at {cpp_bin}")

    def _make_env(workdir: pathlib.Path, port: int, db_arg: str) -> dict[str, str]:
        workdir.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env["BENCH_TENZZA_HOST"] = "127.0.0.1"
        env["BENCH_TENZZA_PORT"] = str(port)
        env["BENCH_TENZZA_DB"] = db_arg
        env["BENCH_TENZZA_PIDFILE"] = str(workdir / "server.pid")
        env["BENCH_TENZZA_LOGFILE"] = str(workdir / "server.log")
        env["BENCH_TENZZA_SERVER"] = server_backend
        env["TENZZA_PYTHON"] = sys.executable
        env["TENZZA_PROJECT_ROOT"] = str(PROJECT_ROOT)
        env["TENZZA_PROJECT_ROOT"] = str(PROJECT_ROOT)
        env["TENZZA_CLICKBENCH_TRACE_STATUS"] = "0"
        env["TENZZA_TRACE_STATUS"] = "0"
        env["BENCH_TENZZA_TRACE_STATUS"] = "0"
        env.pop("TENZZA_QUERY_DUMP_JSON", None)
        return env

    def _run_script(
        name: str,
        workdir: pathlib.Path,
        env: dict[str, str],
        *,
        stdin_sql: str | None = None,
        check: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [str(CLICKBENCH_DIR / name)],
            input=stdin_sql,
            cwd=str(workdir),
            env=env,
            capture_output=True,
            text=True,
            check=check,
            timeout=60,
        )

    # 1. State A — :memory: mode: /health returns 200 without opening DB, and queries work cleanly.
    mem_dir = tmp_path / f"{server_backend}_memory"
    mem_port = _pick_free_port()
    mem_env = _make_env(mem_dir, mem_port, ":memory:")
    try:
        _run_script("start", mem_dir, mem_env)
        _wait_check(mem_env, mem_dir)
        code, _, body = _http_request(mem_port, "GET", "/health")
        assert code == 200, body.decode("utf-8", errors="replace")
        health_payload = json.loads(body.decode("utf-8"))
        assert health_payload["status"] == "ok"
        if server_backend == "cpp":
            assert health_payload.get("server") == "cpp"

        code, _, body = _http_request(mem_port, "GET", "/status")
        assert code == 200
        st = json.loads(body.decode("utf-8"))
        assert st["db_path"] == ":memory:"
        assert st["db_open"] is False

        q_mem = _run_script("query", mem_dir, mem_env, stdin_sql="SELECT 42 AS answer;\n")
        assert q_mem.stdout.strip() == "42"
        assert float(q_mem.stderr.strip().splitlines()[-1]) >= 0.0

        code, _, body = _http_request(mem_port, "GET", "/status")
        assert code == 200
        assert json.loads(body.decode("utf-8"))["db_open"] is True

        code, _, _ = _http_request(mem_port, "GET", "/health")
        assert code == 200
    finally:
        _run_script("stop", mem_dir, mem_env, check=False)

    # 2. State A (non-existent DB) -> State B (checkpointed durable DB restarted WITHOUT POST /load).
    dur_dir = tmp_path / f"{server_backend}_durable"
    dur_db = dur_dir / "test.db"
    dur_port = _pick_free_port()
    dur_env = _make_env(dur_dir, dur_port, str(dur_db))
    try:
        # Pre-load bootstrap: DB file does not exist yet.
        assert not dur_db.exists()
        _run_script("start", dur_dir, dur_env)
        _wait_check(dur_env, dur_dir)
        code, _, body = _http_request(dur_port, "GET", "/health")
        assert code == 200
        assert json.loads(body.decode("utf-8"))["status"] == "ok"

        code, _, body = _http_request(dur_port, "GET", "/status")
        assert code == 200
        st = json.loads(body.decode("utf-8"))
        assert st["db_open"] is False
        if server_backend == "cpp":
            assert st.get("server") == "cpp"
        assert not dur_db.exists()
        _run_script("stop", dur_dir, dur_env)

        # Create a real checkpointed DuckDB file at the same path.
        con = duckdb.connect(str(dur_db), config={"threads": str(TEST_DUCKDB_THREADS)})
        try:
            con.execute(
                """
                CREATE TABLE items AS
                SELECT CAST(i AS BIGINT) AS id, 'val_' || CAST(i % 16 AS VARCHAR) AS label
                FROM range(1000) t(i);
                CHECKPOINT;
                """
            )
        finally:
            con.close()
        assert dur_db.is_file() and dur_db.stat().st_size > 0

        # Restart fresh server WITHOUT calling POST /load -> ./check (/health) eagerly opens DB.
        _run_script("start", dur_dir, dur_env)
        _wait_check(dur_env, dur_dir)

        code, _, body = _http_request(dur_port, "GET", "/status")
        assert code == 200
        st_open = json.loads(body.decode("utf-8"))
        assert st_open["db_open"] is True, f"expected eager db_open=True after /health, got {st_open}"
        if server_backend == "cpp":
            assert st_open.get("server") == "cpp"

        # Strict zero-table-scan invariant: resident_bytes == 0 and rg_loaded == 0 immediately after /health.
        code, _, body = _http_request(
            dur_port,
            "POST",
            "/query",
            body=b"SELECT resident_bytes, rg_loaded FROM tenzza_storage_stats()",
            headers={
                "Content-Type": "text/plain; charset=utf-8",
                "Accept": "application/json",
            },
        )
        assert code == 200, body.decode("utf-8", errors="replace")
        stats_payload = json.loads(body.decode("utf-8"))
        assert len(stats_payload["rows"]) == 1, stats_payload
        resident_bytes, rg_loaded = stats_payload["rows"][0]
        assert int(resident_bytes) == 0, f"expected resident_bytes == 0 after /health, got {resident_bytes}"
        assert int(rg_loaded) == 0, f"expected rg_loaded == 0 after /health, got {rg_loaded}"

        # Subsequent /health poll returns 200 cleanly on already-open DB.
        code, _, body = _http_request(dur_port, "GET", "/health")
        assert code == 200
        assert json.loads(body.decode("utf-8"))["status"] == "ok"

        # Real user query succeeds directly without POST /load.
        q_cnt = _run_script("query", dur_dir, dur_env, stdin_sql="SELECT COUNT(*) FROM items;\n")
        assert q_cnt.stdout.strip() == "1000"
        assert float(q_cnt.stderr.strip().splitlines()[-1]) >= 0.0
    finally:
        _run_script("stop", dur_dir, dur_env, check=False)

    # 3. State A — 0-byte empty file is treated as pre-load bootstrap (returns 200 without opening).
    empty_dir = tmp_path / f"{server_backend}_empty"
    empty_dir.mkdir(parents=True, exist_ok=True)
    empty_db = empty_dir / "empty.db"
    empty_db.write_bytes(b"")
    empty_port = _pick_free_port()
    empty_env = _make_env(empty_dir, empty_port, str(empty_db))
    try:
        _run_script("start", empty_dir, empty_env)
        _wait_check(empty_env, empty_dir)
        code, _, body = _http_request(empty_port, "GET", "/status")
        assert code == 200
        assert json.loads(body.decode("utf-8"))["db_open"] is False
    finally:
        _run_script("stop", empty_dir, empty_env, check=False)

    # 4. State B fail-closed — corrupt non-empty DB file returns HTTP 503 with JSON {"error": ...}.
    corrupt_dir = tmp_path / f"{server_backend}_corrupt"
    corrupt_dir.mkdir(parents=True, exist_ok=True)
    corrupt_db = corrupt_dir / "corrupt.db"
    corrupt_db.write_bytes(b"\xde\xad\xbe\xef" * 1024)
    corrupt_port = _pick_free_port()
    corrupt_env = _make_env(corrupt_dir, corrupt_port, str(corrupt_db))
    try:
        _run_script("start", corrupt_dir, corrupt_env)
        st_pre = _wait_server_listening(corrupt_port, corrupt_env)
        assert st_pre["db_open"] is False
        if server_backend == "cpp":
            assert st_pre.get("server") == "cpp"

        code, _, body = _http_request(corrupt_port, "GET", "/health")
        assert code == 503, f"expected HTTP 503 for corrupt DB, got {code}: {body!r}"
        err_payload = json.loads(body.decode("utf-8"))
        assert isinstance(err_payload, dict)
        assert isinstance(err_payload.get("error"), str) and err_payload["error"].strip()

        code, _, body = _http_request(corrupt_port, "GET", "/status")
        assert code == 200
        assert json.loads(body.decode("utf-8"))["db_open"] is False

        chk = _run_script("check", corrupt_dir, corrupt_env, check=False)
        assert chk.returncode != 0, "./check must fail closed on HTTP 503"
    finally:
        _run_script("stop", corrupt_dir, corrupt_env, check=False)


def test_cpp_server_lazy_gpu_startup_and_metadata_bypass(tmp_path: pathlib.Path):
    """Verify honest lazy GPU initialization on tenzza_server:
    /health opens DB and executes SELECT 1 without loading GPU runtime,
    storage metadata-only queries (COUNT(*), MIN/MAX) on .tzdb stay GPU-free,
    and the first GPU query lazily initializes libtenzza_engine.so with zero LibTorch.
    """
    cpp_bin = PROJECT_ROOT / "engine" / "server" / "build" / "tenzza_server"
    if not cpp_bin.is_file():
        pytest.skip(f"tenzza_server not built at {cpp_bin}")

    import tenzza

    workdir = tmp_path / "lazy_tzdb"
    workdir.mkdir(parents=True, exist_ok=True)
    ref_db = workdir / "ref.db"
    shell_db = workdir / "hits.db"
    tzdb_path = workdir / "events.tzdb"

    ref_con = tenzza.connect(str(ref_db), mode="duckdb", cpu_threads=TEST_DUCKDB_THREADS)
    try:
        ref_con.execute(
            "CREATE TABLE events AS SELECT CAST(i AS BIGINT) AS id, CAST(i % 16 AS INTEGER) AS grp "
            "FROM range(50000) t(i)"
        )
        ref_con.execute(
            "SELECT * FROM tenzza_write_tzdb(?, 'events', 'SELECT * FROM events', 'auto')",
            [str(tzdb_path)],
        ).fetchall()
    finally:
        ref_con.close()

    shell_con = duckdb.connect(str(shell_db), config={"threads": str(TEST_DUCKDB_THREADS)})
    try:
        shell_con.execute("CREATE TABLE events (id BIGINT, grp INTEGER); CHECKPOINT;")
    finally:
        shell_con.close()

    port = _pick_free_port()
    env = os.environ.copy()
    env["BENCH_TENZZA_HOST"] = "127.0.0.1"
    env["BENCH_TENZZA_PORT"] = str(port)
    env["BENCH_TENZZA_DB"] = str(shell_db)
    env["BENCH_TENZZA_PIDFILE"] = str(workdir / "server.pid")
    env["BENCH_TENZZA_LOGFILE"] = str(workdir / "server.log")
    env["BENCH_TENZZA_SERVER"] = "cpp"
    env["TENZZA_PYTHON"] = sys.executable
    env["TENZZA_PROJECT_ROOT"] = str(PROJECT_ROOT)
    env["TENZZA_PROJECT_ROOT"] = str(PROJECT_ROOT)
    env["TENZZA_CLICKBENCH_TRACE_STATUS"] = "0"
    env["TENZZA_TRACE_STATUS"] = "0"
    env["BENCH_TENZZA_TRACE_STATUS"] = "0"
    env.pop("BENCH_TENZZA_EAGER_WARMUP", None)
    env.pop("TENZZA_EAGER_GPU_WARMUP", None)
    env.pop("TENZZA_QUERY_DUMP_JSON", None)

    def _run_script(name: str, *, stdin_sql: str | None = None, check: bool = True):
        return subprocess.run(
            [str(CLICKBENCH_DIR / name)],
            input=stdin_sql,
            cwd=str(workdir),
            env=env,
            capture_output=True,
            text=True,
            check=check,
            timeout=60,
        )

    def _read_maps(pid: int) -> str:
        return pathlib.Path(f"/proc/{pid}/maps").read_text(encoding="utf-8", errors="replace")

    try:
        _run_script("start")
        _wait_check(env, workdir)
        pid = int((workdir / "server.pid").read_text(encoding="utf-8").strip())

        code, _, body = _http_request(port, "GET", "/status")
        assert code == 200
        st = json.loads(body.decode("utf-8"))
        assert st["db_open"] is True
        assert st.get("server") == "cpp"

        maps_after_health = _read_maps(pid)
        assert "libtenzza_engine.so" not in maps_after_health, (
            "GPU runtime must stay lazily unloaded during /health startup"
        )
        assert "libtorch" not in maps_after_health.lower()

        # Metadata-only queries on .tzdb should execute cleanly without loading GPU runtime.
        q_cnt = _run_script("query", stdin_sql="SELECT COUNT(*) FROM events;\n")
        assert q_cnt.stdout.strip() == "50000"
        q_mm = _run_script("query", stdin_sql="SELECT MIN(id), MAX(id) FROM events;\n")
        assert q_mm.stdout.strip() == "0\t49999"

        maps_after_meta = _read_maps(pid)
        assert "libtenzza_engine.so" not in maps_after_meta, (
            "Metadata-only COUNT(*)/MIN/MAX on .tzdb must not load GPU runtime"
        )

        # Small .tzdb ungrouped aggregate is cost-routed to the compressed-domain CPU executor
        # without loading GPU runtime (zero dlopen / HSA / CUDA init cost).
        q_sum = _run_script("query", stdin_sql="SELECT SUM(id) FROM events;\n")
        assert q_sum.stdout.strip() == str(50000 * 49999 // 2)

        maps_after_cpu_small = _read_maps(pid)
        assert "libtenzza_engine.so" not in maps_after_cpu_small, (
            "Small .tzdb CPU-routed SUM(id) must not load GPU runtime"
        )
        assert "libtorch" not in maps_after_cpu_small.lower()

        # First GPU-routed query (COUNT(DISTINCT)) initializes GPU lazily on demand with exact
        # results and zero LibTorch.
        q_dist = _run_script("query", stdin_sql="SELECT COUNT(DISTINCT id) FROM events;\n")
        assert q_dist.stdout.strip() == "50000"

        maps_after_gpu = _read_maps(pid)
        assert "libtorch" not in maps_after_gpu.lower()
        if any(
            os.access(p, os.F_OK)
            for p in ("/dev/kfd", "/dev/nvidiactl", "/dev/nvidia0", "/dev/dxg")
        ):
            assert "libtenzza_engine.so" in maps_after_gpu, (
                "First GPU-routed query must lazily load libtenzza_engine.so on GPU hosts"
            )
    finally:
        _run_script("stop", check=False)
