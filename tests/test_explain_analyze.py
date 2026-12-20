# SPDX-License-Identifier: Apache-2.0
"""Contract tests for GPU EXPLAIN ANALYZE, tenzza_last_profile_{json,text}(), and tenzza_memory_stats()."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _entry in (str(PROJECT_ROOT / "python"), str(PROJECT_ROOT)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from verification.core.gpu_probe import detect_gpu_device  # noqa: E402
from verification.core.oracle import (  # noqa: E402
    TENZZA_STATUS_COLUMNS,
    TENZZA_STORAGE_STATS_COLUMNS,
    read_status,
    read_storage_stats,
    scoped_env,
)

REQUIRED_PROFILE_NODE_FIELDS: tuple[str, ...] = (
    "node_id",
    "parent_node_id",
    "op_name",
    "gpu_kernel_ms",
    "h2d_ms",
    "d2h_ms",
    "alloc_ms",
    "sync_wait_ms",
    "host_ms",
    "rows_in",
    "rows_out",
    "est_ndv",
    "actual_ndv",
    "peak_scratch_bytes",
    "spill_bytes",
    "rg_pruned",
    "rg_total",
    "chosen_variant",
    "fallback_or_miss_reason",
)

FLOAT_TIMING_FIELDS: tuple[str, ...] = (
    "gpu_kernel_ms",
    "h2d_ms",
    "d2h_ms",
    "alloc_ms",
    "sync_wait_ms",
    "host_ms",
)

INT_COUNTER_FIELDS: tuple[str, ...] = (
    "node_id",
    "parent_node_id",
    "rows_in",
    "rows_out",
    "est_ndv",
    "actual_ndv",
    "peak_scratch_bytes",
    "spill_bytes",
    "rg_pruned",
    "rg_total",
)

STR_FIELDS: tuple[str, ...] = (
    "op_name",
    "chosen_variant",
    "fallback_or_miss_reason",
)


def _require_gpu() -> str:
    dev = detect_gpu_device()
    if dev is None:
        pytest.skip("GPU device unavailable for EXPLAIN ANALYZE contract tests")
    return dev


def _detect_fn_call_sql(con: Any, fn_name: str) -> str:
    """Resolve whether fn_name is a DuckDB table function or scalar function once up front."""
    rows = con.execute(
        "SELECT function_type FROM duckdb_functions() WHERE function_name = ?",
        [fn_name],
    ).fetchall()
    types = {str(r[0]).lower() for r in rows if r and r[0] is not None}
    if "table" in types or not types:
        return f"SELECT * FROM {fn_name}()"
    return f"SELECT {fn_name}()"


def _read_single_text(con: Any, sql: str) -> str:
    row = con.execute(sql).fetchone()
    assert row is not None and len(row) >= 1, f"{sql} returned no rows"
    assert row[0] is not None, f"{sql} returned NULL"
    return str(row[0])


def _extract_profile_nodes(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, dict):
        nodes = payload.get("nodes")
        assert isinstance(nodes, list), f"Expected 'nodes' list in profile JSON: {payload!r}"
        return nodes
    if isinstance(payload, list):
        return payload
    raise AssertionError(f"Unsupported profile JSON root type: {type(payload).__name__}")


def validate_profile_json_schema(raw_json: str, *, require_non_empty: bool = True) -> list[dict[str, Any]]:
    """Validate that profile JSON parses cleanly and every node has all 19 required M2 fields."""
    assert isinstance(raw_json, str) and raw_json.strip(), "Empty profile JSON"
    parsed = json.loads(raw_json)
    nodes = _extract_profile_nodes(parsed)
    if require_non_empty:
        assert len(nodes) >= 1, f"Expected at least 1 profiled operator node, got {parsed!r}"

    for idx, node in enumerate(nodes):
        assert isinstance(node, dict), f"Profile node[{idx}] is not a JSON object: {node!r}"
        missing = [f for f in REQUIRED_PROFILE_NODE_FIELDS if f not in node]
        assert not missing, f"Profile node[{idx}] missing required fields {missing}: {node!r}"
        for field in FLOAT_TIMING_FIELDS:
            val = node[field]
            assert isinstance(val, (int, float)) and not isinstance(val, bool), (
                f"node[{idx}].{field} must be numeric, got {val!r}"
            )
            assert math.isfinite(float(val)) and float(val) >= 0.0, (
                f"node[{idx}].{field} must be finite non-negative, got {val!r}"
            )
        for field in INT_COUNTER_FIELDS:
            val = node[field]
            assert isinstance(val, int) and not isinstance(val, bool) and val >= 0, (
                f"node[{idx}].{field} must be non-negative int, got {val!r}"
            )
        for field in STR_FIELDS:
            val = node[field]
            assert isinstance(val, str), f"node[{idx}].{field} must be str, got {val!r}"
        assert node["op_name"].strip() != "", f"node[{idx}].op_name must be non-empty"
    return nodes


def _populate_fixture(con: Any) -> None:
    con.execute(
        """
        CREATE TABLE ea_sales AS
        SELECT
            CAST(i AS BIGINT) AS id,
            CAST(i % 64 AS INTEGER) AS grp,
            CAST(i % 16 AS INTEGER) AS region_id,
            CAST((i * 13) % 1000 AS DOUBLE) * 0.5 AS amount,
            'cat_' || CAST(i % 12 AS VARCHAR) AS category
        FROM range(40000) t(i)
        """
    )
    con.execute(
        """
        CREATE TABLE ea_regions AS
        SELECT
            CAST(i AS INTEGER) AS region_id,
            'region_' || CAST(i AS VARCHAR) AS region_name
        FROM range(16) t(i)
        """
    )


def test_profile_node_schema_validator_pure_cpu() -> None:
    """Pure-CPU check that validate_profile_json_schema enforces all 19 M2 fields."""
    assert "torch" not in sys.modules
    assert len(REQUIRED_PROFILE_NODE_FIELDS) == 19
    sample = {
        "nodes": [
            {
                "node_id": 1,
                "parent_node_id": 0,
                "op_name": "GPU_HASH_GROUP_BY",
                "gpu_kernel_ms": 0.42,
                "h2d_ms": 0.11,
                "d2h_ms": 0.05,
                "alloc_ms": 0.02,
                "sync_wait_ms": 0.03,
                "host_ms": 0.15,
                "rows_in": 40000,
                "rows_out": 64,
                "est_ndv": 64,
                "actual_ndv": 64,
                "peak_scratch_bytes": 131072,
                "spill_bytes": 0,
                "rg_pruned": 0,
                "rg_total": 1,
                "chosen_variant": "agg.l2_radix",
                "fallback_or_miss_reason": "",
            }
        ]
    }
    nodes = validate_profile_json_schema(json.dumps(sample))
    assert len(nodes) == 1

    # Dropping any required field must fail validation.
    bad = {"nodes": [{k: v for k, v in sample["nodes"][0].items() if k != "chosen_variant"}]}
    with pytest.raises(AssertionError, match="chosen_variant"):
        validate_profile_json_schema(json.dumps(bad))


def test_explain_analyze_profile_json_text_and_observer_safety() -> None:
    """Verify EXPLAIN ANALYZE output, 19-field JSON schema, observer safety, and frozen 26/9 schemas."""
    import tenzza

    device = _require_gpu()
    with tenzza.connect(
        ":memory:",
        mode="gpu",
        device=device,
        require_native=True,
        cpu_threads=2,
    ) as con:
        _populate_fixture(con)

        # Resolve function invocation forms before taking observer-safety snapshots.
        prof_json_sql = _detect_fn_call_sql(con, "tenzza_last_profile_json")
        prof_text_sql = _detect_fn_call_sql(con, "tenzza_last_profile_text")

        # 1. Run EXPLAIN ANALYZE on grouped aggregation + Top-N query
        ea_sql = (
            "EXPLAIN ANALYZE "
            "SELECT grp, COUNT(*) AS cnt, SUM(amount) AS total "
            "FROM ea_sales WHERE amount > 25.0 "
            "GROUP BY grp ORDER BY total DESC, grp ASC LIMIT 10"
        )
        ea_rows = con.execute(ea_sql).fetchall()
        assert len(ea_rows) >= 1
        ea_text = "\n".join(str(cell) for row in ea_rows for cell in row if cell is not None)
        assert ea_text.strip() != ""

        # Verify frozen 26-column tenzza_status() and 9-column tenzza_storage_stats() schemas.
        cur_st = con.execute("SELECT * FROM tenzza_status()")
        st_cols = tuple(d[0] for d in cur_st.description)
        st_row = cur_st.fetchone()
        assert len(st_cols) == 26
        assert st_cols == TENZZA_STATUS_COLUMNS
        assert st_row is not None

        cur_ss = con.execute("SELECT * FROM tenzza_storage_stats()")
        ss_cols = tuple(d[0] for d in cur_ss.description)
        ss_row = cur_ss.fetchone()
        assert len(ss_cols) == 9
        assert ss_cols == TENZZA_STORAGE_STATS_COLUMNS
        assert ss_row is not None

        # Capture read-only snapshots BEFORE invoking M2 observer functions.
        st_before = read_status(con)
        ss_before = read_storage_stats(con)

        # 2. Validate tenzza_last_profile_json() schema (all 19 required per-node fields)
        raw_profile_json = _read_single_text(con, prof_json_sql)
        nodes = validate_profile_json_schema(raw_profile_json, require_non_empty=True)
        assert any(n["rows_in"] > 0 or n["rows_out"] > 0 for n in nodes), nodes

        # Calling tenzza_last_profile_json() again must be idempotent.
        raw_profile_json_2 = _read_single_text(con, prof_json_sql)
        assert json.loads(raw_profile_json_2) == json.loads(raw_profile_json)

        # 3. Validate tenzza_last_profile_text() returns non-empty structured text
        profile_text = _read_single_text(con, prof_text_sql)
        assert profile_text.strip() != ""
        assert any(tok in profile_text.lower() for tok in ("ms", "rows", "gpu", "node")), (
            f"Unexpected tenzza_last_profile_text() output: {profile_text!r}"
        )

        # 4. Validate tenzza_memory_stats() schema and zero-leak counters
        cur_ms = con.execute("SELECT * FROM tenzza_memory_stats()")
        ms_cols = tuple(d[0] for d in cur_ms.description)
        ms_rows = cur_ms.fetchall()
        assert len(ms_rows) == 1
        assert len(ms_cols) >= 10
        mstats = dict(zip(ms_cols, ms_rows[0]))
        for key, val in mstats.items():
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                assert val >= 0, f"Negative tenzza_memory_stats() field {key}={val}"
        assert int(mstats["query_live_bytes"]) == 0, mstats
        assert int(mstats.get("host_spill_live_bytes", 0)) == 0, mstats
        assert int(mstats["total_vram_bytes"]) > 0, mstats
        assert 0 < int(mstats["effective_budget_bytes"]) <= int(mstats["total_vram_bytes"]), mstats

        # 5. Strict observer-safety: none of the three M2 observer functions may mutate
        #    tenzza_status() counters, last_plan_json, or tenzza_storage_stats().
        st_after = read_status(con)
        ss_after = read_storage_stats(con)
        assert st_after == st_before, (
            f"M2 observer functions mutated tenzza_status():\n"
            f"before={st_before}\nafter={st_after}"
        )
        assert ss_after == ss_before, (
            f"M2 observer functions mutated tenzza_storage_stats():\n"
            f"before={ss_before}\nafter={ss_after}"
        )


def test_explain_analyze_join_and_env_profile_capture() -> None:
    """Verify JOIN EXPLAIN ANALYZE and TENZZA_PROFILE=1 query profiling both emit valid 19-field JSON."""
    import tenzza

    device = _require_gpu()
    with tenzza.connect(
        ":memory:",
        mode="gpu",
        device=device,
        require_native=True,
        cpu_threads=2,
    ) as con:
        _populate_fixture(con)
        prof_json_sql = _detect_fn_call_sql(con, "tenzza_last_profile_json")

        # 1. EXPLAIN ANALYZE on JOIN + GROUP BY
        con.execute(
            "EXPLAIN ANALYZE "
            "SELECT r.region_name, COUNT(*) AS c, AVG(s.amount) AS avg_amt "
            "FROM ea_sales s JOIN ea_regions r ON s.region_id = r.region_id "
            "GROUP BY r.region_name ORDER BY r.region_name"
        ).fetchall()
        join_nodes = validate_profile_json_schema(
            _read_single_text(con, prof_json_sql), require_non_empty=True
        )
        assert len(join_nodes) >= 1

        # Verify tenzza_status() still reports GPU execution with exact 26 columns.
        st = read_status(con)
        assert len(st) == 26
        assert st["selected_engine"] == "tenzza"
        assert int(st["native_query_executions"]) >= 1
        assert int(st["cpu_fallback_executions"]) == 0

    # 2. Fresh connection under TENZZA_PROFILE=1 captures per-node profile JSON without EXPLAIN ANALYZE
    with scoped_env({"TENZZA_PROFILE": "1"}):
        with tenzza.connect(
            ":memory:",
            mode="gpu",
            device=device,
            require_native=True,
            cpu_threads=2,
        ) as env_con:
            _populate_fixture(env_con)
            env_prof_sql = _detect_fn_call_sql(env_con, "tenzza_last_profile_json")
            rows = env_con.execute(
                "SELECT category, COUNT(*) AS c FROM ea_sales GROUP BY category ORDER BY c DESC"
            ).fetchall()
            assert len(rows) == 12
            env_nodes = validate_profile_json_schema(
                _read_single_text(env_con, env_prof_sql), require_non_empty=True
            )
            assert len(env_nodes) >= 1
            st_env = read_status(env_con)
            assert len(st_env) == 26
            assert st_env["selected_engine"] == "tenzza"
