# SPDX-License-Identifier: Apache-2.0
"""1B-Row Simulated Out-of-Core & Tight-VRAM (256 MiB) Morsel Streaming Chaos Suite.

Verifies:
  1. ``tenzza_morsel_plan_compute`` at ``total_rows = 1_000_000_000`` (1B rows)
     under both default VRAM and explicit 256 MiB budget selects bounded
     multi-morsel streaming (``adaptive_resident_fast_path == 0``,
     ``morsel_rows`` in ``[262144, 4194304]``, ``num_streams`` in ``{2, 3}``),
     and ``tenzza_admission_acquire`` negotiates ``MORSEL_SPILL`` cleanly.
  2. Multi-million-row streaming execution via ``SET tenzza_morsel_rows = 262144``
     in an isolated subprocess under ``TENZZA_VRAM_BUDGET_MB=256`` with 0 OOM,
     bounded ``peak_scratch_bytes``, zero VRAM/grant leaks, and 100% DuckDB CPU
     Oracle parity.
  3. Exact ``Morsel == FullTable == DuckDB CPU Oracle`` parity across multiple
     morsel sizes with non-multiple tail row counts.
"""

from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import duckdb
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for _entry in (str(PROJECT_ROOT / "python"), str(PROJECT_ROOT)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import tenzza  # noqa: E402
from verification.chaos.chaos_helpers import (  # noqa: E402
    CHAOS_DUCKDB_THREADS,
    TIGHT_VRAM_BUDGET_BYTES,
    _GPU_DEVICE,
    _assert_no_sticky_gpu_error,
    _assert_oracle_parity,
    _clear_gpu_column_store,
    _require_gpu_device,
    _verify_status_and_storage_stats,
)
from verification.core.gpu_probe import find_engine_library  # noqa: E402
from verification.core.oracle import read_status  # noqa: E402

pytestmark = pytest.mark.skipif(
    _GPU_DEVICE is None,
    reason="1B-row morsel streaming chaos suite requires an available CUDA or ROCm/HIP GPU",
)

ONE_BILLION_ROWS = 1_000_000_000
TENZZA_ADMISSION_LANE_MORSEL_SPILL = 2


class _TenzzaMorselPlan(ctypes.Structure):
    _fields_ = [
        ("total_rows", ctypes.c_uint64),
        ("morsel_rows", ctypes.c_uint64),
        ("num_streams", ctypes.c_uint32),
        ("adaptive_resident_fast_path", ctypes.c_uint8),
        ("force_morsel_mode", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 2),
        ("estimated_vram_bytes", ctypes.c_uint64),
        ("available_vram_bytes", ctypes.c_uint64),
    ]


class _TenzzaAdmissionRequest(ctypes.Structure):
    _fields_ = [
        ("query_id", ctypes.c_uint64),
        ("estimated_vram_bytes", ctypes.c_uint64),
        ("cancel_token_handle", ctypes.c_uint64),
        ("timeout_ms", ctypes.c_uint32),
        ("allow_morsel_spill", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 3),
    ]


class _TenzzaAdmissionGrant(ctypes.Structure):
    _fields_ = [
        ("grant_id", ctypes.c_uint64),
        ("granted_vram_bytes", ctypes.c_uint64),
        ("recommended_morsel_rows", ctypes.c_uint64),
        ("lane", ctypes.c_uint8),
        ("use_morsel_pipeline", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 6),
    ]


def _load_m3_engine_lib() -> ctypes.CDLL:
    lib_path = find_engine_library()
    if lib_path is None or not lib_path.is_file():
        pytest.skip("libtenzza_engine shared library is not built")
    lib = ctypes.CDLL(str(lib_path))
    lib.tenzza_mem_set_budget.argtypes = [ctypes.c_int32, ctypes.c_uint64]
    lib.tenzza_mem_set_budget.restype = ctypes.c_int32
    lib.tenzza_morsel_plan_compute.argtypes = [
        ctypes.c_int32,
        ctypes.c_uint64,
        ctypes.c_uint32,
        ctypes.c_uint8,
        ctypes.c_uint8,
        ctypes.POINTER(_TenzzaMorselPlan),
    ]
    lib.tenzza_morsel_plan_compute.restype = ctypes.c_int32
    lib.tenzza_admission_acquire.argtypes = [
        ctypes.c_int32,
        ctypes.POINTER(_TenzzaAdmissionRequest),
        ctypes.POINTER(_TenzzaAdmissionGrant),
    ]
    lib.tenzza_admission_acquire.restype = ctypes.c_int32
    lib.tenzza_admission_release.argtypes = [ctypes.c_int32, ctypes.c_uint64]
    lib.tenzza_admission_release.restype = ctypes.c_int32
    return lib


def _build_multi_million_streaming_db(
    db_path: Path, *, fact_rows: int = 2_000_000, dim_rows: int = 10_000
) -> Path:
    """Build a checkpointed multi-million-row fact + dim DB exceeding 256 MiB uncompressed."""
    con = duckdb.connect(str(db_path), config={"threads": "4"})
    try:
        con.execute(
            f"""
            CREATE TABLE sim_fact AS
            SELECT
                i::BIGINT AS id,
                (i % {dim_rows})::INTEGER AS dim_id,
                (i % 64)::INTEGER AS grp_key,
                ((i * 2654435761) % 65536)::BIGINT AS high_ndv_k,
                CAST(((i % 1009) - 500) * 0.25 AS DOUBLE) AS metric,
                ((i * 31) % 500000)::BIGINT AS payload_i64,
                CASE WHEN i % 13 = 0 THEN NULL ELSE (i % 32)::SMALLINT END AS flag_opt,
                'cat_' || ((i % 128)::VARCHAR) AS cat_str,
                md5((i % 8192)::VARCHAR) || md5(((i + 1) % 8192)::VARCHAR) AS wide_pad
            FROM range({fact_rows}) t(i);
            """
        )
        con.execute(
            f"""
            CREATE TABLE sim_dim AS
            SELECT
                i::INTEGER AS dim_id,
                (i % 16)::INTEGER AS region_id,
                'region_' || ((i % 16)::VARCHAR) AS region_name,
                CAST(((i % 31) + 1) * 0.5 AS DOUBLE) AS weight
            FROM range({dim_rows}) t(i);
            CHECKPOINT;
            """
        )
    finally:
        con.close()
    return db_path


def _streaming_queries() -> list[tuple[str, str, bool]]:
    return [
        (
            "stream_ungrouped_agg",
            "SELECT COUNT(*), COUNT(flag_opt), SUM(payload_i64), MIN(metric), MAX(metric), AVG(metric) "
            "FROM sim_fact WHERE payload_i64 >= 50000",
            True,
        ),
        (
            "stream_grouped_topn",
            "SELECT grp_key, COUNT(*) AS cnt, SUM(payload_i64) AS total, AVG(metric) AS avg_m "
            "FROM sim_fact GROUP BY grp_key ORDER BY total DESC, grp_key ASC LIMIT 25",
            True,
        ),
        (
            "stream_high_ndv_agg",
            "SELECT high_ndv_k, COUNT(*) AS cnt, SUM(payload_i64) AS s "
            "FROM sim_fact GROUP BY high_ndv_k ORDER BY s DESC, high_ndv_k ASC LIMIT 25",
            True,
        ),
        (
            "stream_join_dim_agg",
            "SELECT d.region_id, d.region_name, COUNT(*) AS cnt, "
            "SUM(f.metric * d.weight) AS weighted_sum "
            "FROM sim_fact f JOIN sim_dim d ON f.dim_id = d.dim_id "
            "WHERE f.flag_opt IS NOT NULL "
            "GROUP BY d.region_id, d.region_name ORDER BY d.region_id ASC",
            True,
        ),
        (
            "stream_multikey_topn",
            "SELECT id, grp_key, high_ndv_k, metric, payload_i64 "
            "FROM sim_fact WHERE cat_str LIKE 'cat_1%' "
            "ORDER BY metric DESC, payload_i64 ASC, id ASC LIMIT 50",
            True,
        ),
    ]


_SUBPROCESS_256MB_STREAM_WORKER = r"""
import json, os, sys
from pathlib import Path

root = Path(sys.argv[1])
db_path = sys.argv[2]
device = sys.argv[3]
morsel_rows = int(sys.argv[4])
queries = json.loads(sys.argv[5])

sys.path.insert(0, str(root / "python"))
sys.path.insert(0, str(root))
import tenzza

def _detect_fn_sql(con, fn_name):
    rows = con.execute(
        "SELECT function_type FROM duckdb_functions() WHERE function_name = ?",
        [fn_name],
    ).fetchall()
    types = {str(r[0]).lower() for r in rows if r and r[0] is not None}
    return f"SELECT * FROM {fn_name}()" if ("table" in types or not types) else f"SELECT {fn_name}()"

out = {
    "results": {},
    "engines": {},
    "peak_scratch_bytes": {},
    "memory_stats": {},
    "admission_stats": {},
}

with tenzza.connect(
    db_path,
    mode="gpu",
    device=device,
    read_only=True,
    require_native=True,
    cpu_threads=4,
) as con:
    con.execute(f"SET tenzza_morsel_rows = {morsel_rows}")
    con.execute("SET tenzza_profile = true")
    prof_sql = _detect_fn_sql(con, "tenzza_last_profile_json")

    for name, sql in queries:
        rows = con.execute(sql).fetchall()
        st = tenzza.status(con)
        out["results"][name] = [list(r) for r in rows]
        out["engines"][name] = str(st.get("selected_engine", ""))

        raw_prof = con.execute(prof_sql).fetchone()[0]
        prof_obj = json.loads(raw_prof) if raw_prof else {}
        nodes = prof_obj.get("nodes", []) if isinstance(prof_obj, dict) else prof_obj
        max_scratch = max((int(n.get("peak_scratch_bytes", 0)) for n in nodes), default=0)
        out["peak_scratch_bytes"][name] = max_scratch

    cur_m = con.execute("SELECT * FROM tenzza_memory_stats()")
    out["memory_stats"] = dict(zip([d[0] for d in cur_m.description], cur_m.fetchone()))

    cur_a = con.execute("SELECT * FROM tenzza_admission_stats()")
    out["admission_stats"] = dict(zip([d[0] for d in cur_a.description], cur_a.fetchone()))

print(json.dumps(out))
"""


class TestM3Morsel1BSim:
    """1B-row simulated out-of-core planning and tight-VRAM streaming execution tests."""

    def test_1b_row_morsel_plan_and_spill_admission_contract(self) -> None:
        """Verify 1B-row morsel planning under default and tight 256 MiB VRAM budgets."""
        _require_gpu_device()
        lib = _load_m3_engine_lib()

        try:
            # 1. Default VRAM budget with 1B rows across multiple row widths
            for bpr in (16, 32, 64, 128):
                plan = _TenzzaMorselPlan()
                rc = int(
                    lib.tenzza_morsel_plan_compute(
                        0, ONE_BILLION_ROWS, bpr, 0, 0, ctypes.byref(plan)
                    )
                )
                assert rc == 0, f"tenzza_morsel_plan_compute(1B, bpr={bpr}) failed rc={rc}"
                assert int(plan.total_rows) == ONE_BILLION_ROWS
                assert int(plan.adaptive_resident_fast_path) == 0
                assert 262_144 <= int(plan.morsel_rows) <= 4_194_304, (
                    f"1B-row morsel_rows out of bounds for bpr={bpr}: {plan.morsel_rows}"
                )
                assert int(plan.num_streams) in (2, 3)
                assert int(plan.available_vram_bytes) > 0

            # 2. Explicit tight 256 MiB VRAM budget at 1B rows (even if marked resident!)
            assert int(lib.tenzza_mem_set_budget(0, TIGHT_VRAM_BUDGET_BYTES)) == 0
            plan_tight = _TenzzaMorselPlan()
            rc = int(
                lib.tenzza_morsel_plan_compute(
                    0, ONE_BILLION_ROWS, 64, 1, 0, ctypes.byref(plan_tight)
                )
            )
            assert rc == 0
            assert int(plan_tight.adaptive_resident_fast_path) == 0
            assert 262_144 <= int(plan_tight.morsel_rows) <= 4_194_304
            assert int(plan_tight.num_streams) in (2, 3)
            assert int(plan_tight.available_vram_bytes) <= TIGHT_VRAM_BUDGET_BYTES

            # 3. Simulated 1B-row admission request (~64 GiB) negotiates MORSEL_SPILL cleanly
            req = _TenzzaAdmissionRequest(
                query_id=1_000_000_000,
                estimated_vram_bytes=64 * 1024 * 1024 * 1024,
                cancel_token_handle=0,
                timeout_ms=5000,
                allow_morsel_spill=1,
            )
            grant = _TenzzaAdmissionGrant()
            rc_adm = int(lib.tenzza_admission_acquire(0, ctypes.byref(req), ctypes.byref(grant)))
            assert rc_adm == 0, f"1B-row spill admission failed rc={rc_adm}"
            try:
                assert int(grant.grant_id) != 0
                assert int(grant.lane) == TENZZA_ADMISSION_LANE_MORSEL_SPILL
                assert int(grant.use_morsel_pipeline) == 1
                assert int(grant.recommended_morsel_rows) > 0
            finally:
                assert int(lib.tenzza_admission_release(0, grant.grant_id)) == 0
        finally:
            lib.tenzza_mem_set_budget(0, 0)

    def test_multi_million_row_morsel_streaming_under_256mb_budget_zero_oom(
        self, tmp_path: Path
    ) -> None:
        """Stream 2M-row dataset under TENZZA_VRAM_BUDGET_MB=256 with 0 OOM and exact Oracle parity."""
        device = _require_gpu_device()
        db_path = _build_multi_million_streaming_db(
            tmp_path / "morsel_2m_256mb.duckdb", fact_rows=2_000_000, dim_rows=10_000
        )
        queries = _streaming_queries()

        oracle = duckdb.connect(str(db_path), read_only=True, config={"threads": "4"})
        try:
            expected_map = {name: oracle.execute(sql).fetchall() for name, sql, _ in queries}
        finally:
            oracle.close()

        env = dict(os.environ)
        env["TENZZA_VRAM_BUDGET_MB"] = "256"
        env["TENZZA_GPU_STORE_BUDGET_BYTES"] = str(TIGHT_VRAM_BUDGET_BYTES)
        env["TENZZA_PROFILE"] = "1"
        env["PYTHONPATH"] = os.pathsep.join([str(PROJECT_ROOT / "python"), str(PROJECT_ROOT)])

        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                _SUBPROCESS_256MB_STREAM_WORKER,
                str(PROJECT_ROOT),
                str(db_path),
                device,
                "262144",
                json.dumps([[name, sql] for name, sql, _ in queries]),
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=240,
            check=False,
        )
        assert proc.returncode == 0, (
            f"256 MiB morsel streaming subprocess failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        for name, _sql, ordered in queries:
            assert payload["engines"][name] == "tenzza", (
                f"[{name}] Expected GPU engine 'tenzza', got {payload['engines'][name]!r}"
            )
            got = [tuple(r) for r in payload["results"][name]]
            _assert_oracle_parity(got, expected_map[name], ordered=ordered, label=f"256mb_{name}")
            peak_scratch = int(payload["peak_scratch_bytes"][name])
            assert peak_scratch <= TIGHT_VRAM_BUDGET_BYTES, (
                f"[{name}] peak_scratch_bytes={peak_scratch} exceeded 256 MiB budget"
            )

        mstats = payload["memory_stats"]
        assert 0 < int(mstats["effective_budget_bytes"]) <= TIGHT_VRAM_BUDGET_BYTES, mstats
        assert int(mstats["query_live_bytes"]) == 0, mstats
        assert int(mstats.get("host_spill_live_bytes", 0)) == 0, mstats

        astats = payload["admission_stats"]
        assert int(astats["active_grants"]) == 0, astats
        assert int(astats["reserved_vram_bytes"]) == 0, astats

    def test_morsel_vs_fulltable_exact_oracle_parity_non_multiple_tail(
        self, tmp_path: Path
    ) -> None:
        """Verify Morsel(65536) == Morsel(131072) == FullTable(0) == Oracle on non-multiple tail rows."""
        device = _require_gpu_device()
        # 524,301 = 8 * 65,536 + 13 (guarantees non-zero remainder tail at both 65,536 and 131,072)
        db_path = _build_multi_million_streaming_db(
            tmp_path / "morsel_tail_parity.duckdb", fact_rows=524_301, dim_rows=2_048
        )
        queries = _streaming_queries() + [
            (
                "stream_window_topk",
                "SELECT grp_key, id, metric, rn FROM ("
                "SELECT grp_key, id, metric, "
                "ROW_NUMBER() OVER (PARTITION BY grp_key ORDER BY metric DESC, id ASC) AS rn "
                "FROM sim_fact WHERE flag_opt IS NOT NULL"
                ") w WHERE rn <= 3 ORDER BY grp_key ASC, rn ASC",
                True,
            ),
        ]

        oracle = duckdb.connect(str(db_path), read_only=True, config={"threads": "4"})
        try:
            expected_map = {name: oracle.execute(sql).fetchall() for name, sql, _ in queries}
        finally:
            oracle.close()

        _clear_gpu_column_store()
        try:
            results_by_morsel: dict[int, dict[str, list[tuple[Any, ...]]]] = {}
            for msize in (0, 65_536, 131_072):
                results_by_morsel[msize] = {}
                with tenzza.connect(
                    str(db_path),
                    mode="gpu",
                    device=device,
                    read_only=True,
                    require_native=True,
                    cpu_threads=CHAOS_DUCKDB_THREADS,
                ) as con:
                    con.execute(f"SET tenzza_morsel_rows = {msize}")
                    for name, sql, ordered in queries:
                        rows = con.execute(sql).fetchall()
                        st = read_status(con)
                        assert st["selected_engine"] == "tenzza", (
                            f"[morsel={msize}:{name}] expected tenzza, got {st['selected_engine']!r}"
                        )
                        _assert_oracle_parity(
                            rows, expected_map[name], ordered=ordered, label=f"m{msize}_{name}"
                        )
                        results_by_morsel[msize][name] = rows
                    st_end, _ = _verify_status_and_storage_stats(con, label=f"m{msize}_end")
                    _assert_no_sticky_gpu_error(st_end, label=f"m{msize}_end")

            # Cross-assert Morsel == FullTable directly
            for msize in (65_536, 131_072):
                for name, _sql, ordered in queries:
                    _assert_oracle_parity(
                        results_by_morsel[msize][name],
                        results_by_morsel[0][name],
                        ordered=ordered,
                        label=f"m{msize}_vs_full_{name}",
                    )
        finally:
            _clear_gpu_column_store()
