# SPDX-License-Identifier: Apache-2.0
"""M3 Cooperative Cancellation, GpuAdmissionGate Concurrency, and Fast Pinned D2H Chaos Suite.

Covers three Milestone M3 runtime invariants:
  1. Cooperative ``con.interrupt()`` abort latency, zero VRAM leak
     (``query_live_bytes == 0`` via ``tenzza_memory_stats()``), zero leaked
     admission grants, and immediate post-cancel GPU query recovery with exact
     DuckDB CPU Oracle parity.
  2. Concurrent 8-connection mixed Fast-Lane + Heavy-Lane ``GpuAdmissionGate``
     stress with randomized ``con.interrupt()`` injection: zero OOM, zero
     deadlocks, zero sticky GPU errors, ``fast_lane_admitted > 0``,
     ``active_grants == 0`` on completion, and 100% Oracle parity on every
     non-cancelled query.
  3. Fast Pinned D2H batch transfer parity across 65,536 rows of mixed
     INT/DOUBLE/DATE/VARCHAR/NULL columns via ``.arrow()`` (when ``pyarrow`` is
     installed), Arrow C Data Interface (``__arrow_c_stream__``),
     ``.fetchnumpy()``, and ``DataChunk`` ``.fetchall()``.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import random
import sys
import threading
import time
from typing import Any

import duckdb
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for _entry in (str(PROJECT_ROOT / "python"), str(PROJECT_ROOT)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import tenzza  # noqa: E402
from verification.chaos.chaos_helpers import (  # noqa: E402
    CHAOS_DUCKDB_THREADS,
    CHAOS_SEED,
    _GPU_DEVICE,
    _assert_no_sticky_gpu_error,
    _assert_oracle_parity,
    _require_gpu_device,
    _verify_status_and_storage_stats,
)
from verification.core.oracle import read_status  # noqa: E402

pytestmark = pytest.mark.skipif(
    _GPU_DEVICE is None,
    reason="M3 cancel/admission/Arrow chaos suite requires an available CUDA or ROCm/HIP GPU",
)

ADMISSION_STATS_COLUMNS: tuple[str, ...] = (
    "fast_lane_admitted",
    "heavy_lane_admitted",
    "morsel_spill_admitted",
    "queued_waiters",
    "total_wait_events",
    "cancelled_while_waiting",
    "active_grants",
    "reserved_vram_bytes",
)


def _read_memory_stats_zero_leak(con: Any, *, label: str = "") -> dict[str, Any]:
    cur = con.execute("SELECT * FROM tenzza_memory_stats()")
    rows = cur.fetchall()
    cols = [desc[0] for desc in cur.description]
    assert len(rows) == 1, f"[{label}] Expected 1 row from tenzza_memory_stats()"
    stats = dict(zip(cols, rows[0]))
    live_bytes = int(stats.get("query_live_bytes", stats.get("query_pool_live_bytes", 0)))
    assert live_bytes == 0, f"[{label}] Leaked GPU query bytes: {stats}"
    if "host_spill_live_bytes" in stats:
        assert int(stats["host_spill_live_bytes"]) == 0, (
            f"[{label}] Leaked host spill bytes: {stats}"
        )
    return stats


def _read_admission_stats(con: Any, *, label: str = "") -> dict[str, Any]:
    st_before = read_status(con)
    cur = con.execute("SELECT * FROM tenzza_admission_stats()")
    rows = cur.fetchall()
    cols = tuple(desc[0] for desc in cur.description)
    st_after = read_status(con)

    assert len(rows) == 1, f"[{label}] Expected 1 row from tenzza_admission_stats()"
    assert cols == ADMISSION_STATS_COLUMNS, (
        f"[{label}] Unexpected tenzza_admission_stats() schema: {cols} != {ADMISSION_STATS_COLUMNS}"
    )
    assert st_after == st_before, (
        f"[{label}] tenzza_admission_stats() unexpectedly mutated tenzza_status()"
    )
    stats = dict(zip(cols, rows[0]))
    for k, v in stats.items():
        assert isinstance(v, int) and not isinstance(v, bool) and v >= 0, (
            f"[{label}] Invalid tenzza_admission_stats() value {k}={v!r}"
        )
    return stats


def _build_cancel_workload_db(db_path: Path, *, fact_rows: int = 2_000_000) -> Path:
    con = duckdb.connect(str(db_path), config={"threads": "4"})
    try:
        con.execute(
            f"""
            CREATE TABLE cancel_fact AS
            SELECT
                i::BIGINT AS id,
                (i % 64)::INTEGER AS k_grp,
                ((i * 2654435761) % 262144)::BIGINT AS high_ndv,
                CAST(((i % 1009) - 500) * 0.25 AS DOUBLE) AS metric,
                ((i * 17) % 100000)::BIGINT AS payload,
                'tag_' || ((i * 1315423911) % 4096)::VARCHAR AS tag
            FROM range({fact_rows}) t(i);
            """
        )
        con.execute(
            """
            CREATE TABLE cancel_fanout AS
            SELECT
                (i % 64)::INTEGER AS k_grp,
                (i // 64)::INTEGER AS slot,
                CAST((i % 17) + 1 AS DOUBLE) AS weight
            FROM range(512) t(i);
            CHECKPOINT;
            """
        )
    finally:
        con.close()
    return db_path


def _build_concurrent_admission_db(
    db_path: Path, *, fact_rows: int = 500_000, dim_rows: int = 2_000
) -> Path:
    con = duckdb.connect(str(db_path), config={"threads": "4"})
    try:
        con.execute(
            f"""
            CREATE TABLE admit_fact AS
            SELECT
                i::BIGINT AS id,
                (i % {dim_rows})::INTEGER AS dim_id,
                (i % 64)::INTEGER AS grp,
                ((i * 2654435761) % 32768)::BIGINT AS high_ndv_k,
                CAST(((i % 503) - 250) * 0.5 AS DOUBLE) AS metric,
                ((i * 31) % 50000)::BIGINT AS payload,
                CASE WHEN i % 11 = 0 THEN NULL ELSE 'cat_' || ((i % 256)::VARCHAR) END AS cat
            FROM range({fact_rows}) t(i);
            """
        )
        con.execute(
            f"""
            CREATE TABLE admit_dim AS
            SELECT
                i::INTEGER AS dim_id,
                (i % 16)::INTEGER AS region_id,
                'region_' || ((i % 16)::VARCHAR) AS region_name,
                CAST((i % 23) + 1 AS DOUBLE) AS weight
            FROM range({dim_rows}) t(i);
            CHECKPOINT;
            """
        )
    finally:
        con.close()
    return db_path


def _build_arrow_parity_db(db_path: Path, *, rows: int = 65_536) -> Path:
    con = duckdb.connect(str(db_path), config={"threads": "4"})
    try:
        con.execute(
            f"""
            CREATE TABLE arrow_wide AS
            SELECT
                i::BIGINT AS id,
                CASE WHEN i % 13 = 0 THEN NULL ELSE (i % 128)::INTEGER END AS grp,
                ((i % 7) - 3)::SMALLINT AS flag,
                CASE
                    WHEN i % 17 = 0 THEN NULL
                    WHEN i % 19 = 0 THEN CAST(-0.0 AS DOUBLE)
                    WHEN i % 23 = 0 THEN CAST(0.0 AS DOUBLE)
                    ELSE CAST(((i % 1000) - 500) * 0.125 AS DOUBLE)
                END AS metric,
                CASE
                    WHEN i % 29 = 0 THEN NULL
                    ELSE CAST(DATE '2024-01-01' + CAST(i % 365 AS INTEGER) AS DATE)
                END AS dt,
                CASE
                    WHEN i % 11 = 0 THEN NULL
                    WHEN i % 11 = 1 THEN ''
                    WHEN i % 11 = 2 THEN 'café_' || (i % 100)::VARCHAR
                    WHEN i % 11 = 3 THEN '東京_' || (i % 100)::VARCHAR
                    WHEN i % 11 = 4 THEN repeat('long_payload_', 6) || (i % 50)::VARCHAR
                    ELSE 'ascii_' || (i % 500)::VARCHAR
                END AS label
            FROM range({rows}) t(i);
            CHECKPOINT;
            """
        )
    finally:
        con.close()
    return db_path


def _assert_numpy_dict_parity(
    actual: dict[str, Any], expected: dict[str, Any], *, label: str
) -> None:
    assert list(actual.keys()) == list(expected.keys()), (
        f"[{label}] column mismatch: {list(actual.keys())} != {list(expected.keys())}"
    )
    for col in expected:
        arr_a = actual[col]
        arr_e = expected[col]
        assert len(arr_a) == len(arr_e), (
            f"[{label}] col={col} len mismatch: {len(arr_a)} != {len(arr_e)}"
        )
        mask_a = np.ma.getmaskarray(arr_a)
        mask_e = np.ma.getmaskarray(arr_e)
        assert np.array_equal(mask_a, mask_e), f"[{label}] col={col} NULL mask mismatch"
        valid = ~mask_e
        if not np.any(valid):
            continue
        vals_a = np.asarray(arr_a)[valid]
        vals_e = np.asarray(arr_e)[valid]
        if np.issubdtype(vals_e.dtype, np.floating):
            assert np.allclose(vals_a, vals_e, rtol=0.0, atol=0.0, equal_nan=True), (
                f"[{label}] col={col} float value mismatch"
            )
        else:
            assert np.array_equal(vals_a, vals_e), f"[{label}] col={col} value mismatch"


class TestM3CancelAdmissionArrowChaos:
    """End-to-end M3 chaos tests for cancellation, admission gate, and pinned D2H output."""

    def test_cooperative_interrupt_latency_zero_leak_and_clean_recovery(
        self, tmp_path: Path
    ) -> None:
        """Interrupt a heavy GPU query via con.interrupt(), verify fast abort, 0 leak, and recovery."""
        device = _require_gpu_device()
        db_path = _build_cancel_workload_db(tmp_path / "cancel_chaos.duckdb", fact_rows=2_000_000)

        recovery_sql = (
            "SELECT k_grp, COUNT(*) AS c, SUM(payload) AS s, AVG(metric) AS a "
            "FROM cancel_fact WHERE payload >= 1000 "
            "GROUP BY k_grp ORDER BY s DESC, k_grp ASC LIMIT 16"
        )
        oracle = duckdb.connect(str(db_path), read_only=True, config={"threads": "4"})
        try:
            expected_recovery = oracle.execute(recovery_sql).fetchall()
        finally:
            oracle.close()

        heavy_queries = [
            (
                "heavy_high_ndv_sort",
                "SELECT high_ndv, tag, COUNT(*) AS c, SUM(payload) AS s, AVG(metric) AS a "
                "FROM cancel_fact GROUP BY high_ndv, tag "
                "ORDER BY s DESC, high_ndv ASC, tag ASC",
            ),
            (
                "heavy_fanout_join_agg",
                "SELECT f.high_ndv, c.slot, COUNT(*) AS cnt, SUM(f.metric * c.weight) AS wsum "
                "FROM cancel_fact f JOIN cancel_fanout c ON f.k_grp = c.k_grp "
                "GROUP BY f.high_ndv, c.slot ORDER BY wsum DESC, f.high_ndv ASC, c.slot ASC",
            ),
        ]

        with tenzza.connect(
            str(db_path),
            mode="gpu",
            device=device,
            read_only=True,
            require_native=True,
            cpu_threads=CHAOS_DUCKDB_THREADS,
        ) as con:
            # Warm GPU context cleanly before timing cooperative cancellation
            warm_rows = con.execute(recovery_sql).fetchall()
            _assert_oracle_parity(warm_rows, expected_recovery, ordered=True, label="warmup")
            st_warm = read_status(con)
            assert st_warm["selected_engine"] == "tenzza"

            # Enable multi-morsel streaming so cancellation polls across morsel boundaries & kernels
            con.execute("SET tenzza_morsel_rows = 65536")

            interrupted_latencies_ms: list[float] = []
            attempts: list[tuple[str, str, float]] = [
                (heavy_queries[0][0], heavy_queries[0][1], 0.015),
                (heavy_queries[1][0], heavy_queries[1][1], 0.015),
                (heavy_queries[1][0], heavy_queries[1][1], 0.005),
                (heavy_queries[1][0], heavy_queries[1][1], 0.002),
            ]

            for qname, heavy_sql, delay_s in attempts:
                started = threading.Event()
                outcome: dict[str, Any] = {"interrupted": False, "error": None, "t_caught": 0.0}

                def _run_heavy() -> None:
                    started.set()
                    try:
                        con.execute(heavy_sql).fetchall()
                    except duckdb.InterruptException:
                        outcome["t_caught"] = time.perf_counter()
                        outcome["interrupted"] = True
                    except Exception as exc:
                        outcome["error"] = exc

                worker = threading.Thread(target=_run_heavy)
                worker.start()
                assert started.wait(timeout=5.0)
                time.sleep(delay_s)
                t_interrupt = time.perf_counter()
                con.interrupt()
                worker.join(timeout=60.0)
                assert not worker.is_alive(), f"[{qname}] Query thread hung after con.interrupt()"
                assert outcome["error"] is None, (
                    f"[{qname}] Unexpected non-interrupt exception: {outcome['error']!r}"
                )

                if outcome["interrupted"]:
                    abort_ms = (float(outcome["t_caught"]) - t_interrupt) * 1000.0
                    interrupted_latencies_ms.append(abort_ms)
                    assert abort_ms < 250.0, (
                        f"[{qname}] Slow cooperative abort after con.interrupt(): {abort_ms:.2f} ms"
                    )
                    break

            assert interrupted_latencies_ms, (
                "Anti-false-green: heavy GPU query finished before con.interrupt() took effect "
                "on all attempts"
            )

            # Immediately post-cancel: zero leaked GPU memory & zero leaked admission grants
            _read_memory_stats_zero_leak(con, label="post_cancel")
            adm_after = _read_admission_stats(con, label="post_cancel")
            assert adm_after["active_grants"] == 0, adm_after
            assert adm_after["reserved_vram_bytes"] == 0, adm_after
            assert adm_after["queued_waiters"] == 0, adm_after

            # Immediately following GPU query on the SAME connection must succeed cleanly
            con.execute("SET tenzza_morsel_rows = 0")
            recovered = con.execute(recovery_sql).fetchall()
            _assert_oracle_parity(recovered, expected_recovery, ordered=True, label="post_cancel")
            st_rec, _ = _verify_status_and_storage_stats(con, label="post_cancel_recovery")
            assert st_rec["selected_engine"] == "tenzza"
            assert int(st_rec["cpu_fallback_executions"]) == 0
            _assert_no_sticky_gpu_error(st_rec, label="post_cancel_recovery")
            _read_memory_stats_zero_leak(con, label="post_cancel_recovery")

    def test_concurrent_mixed_fast_heavy_admission_gate_with_random_interrupts(
        self, tmp_path: Path
    ) -> None:
        """Run 8 concurrent GPU connections (fast + heavy + random interrupts) through GpuAdmissionGate."""
        device = _require_gpu_device()
        db_path = _build_concurrent_admission_db(
            tmp_path / "concurrent_admit.duckdb", fact_rows=500_000, dim_rows=2_000
        )

        fast_queries = [
            (
                "fast_point_0",
                "SELECT id, dim_id, grp, metric FROM admit_fact WHERE id = 12345",
                True,
            ),
            (
                "fast_point_1",
                "SELECT id, grp, payload, cat FROM admit_fact WHERE id = 250000",
                True,
            ),
            (
                "fast_top10",
                "SELECT id, grp, payload FROM admit_fact WHERE id < 200 "
                "ORDER BY payload DESC, id ASC LIMIT 10",
                True,
            ),
        ]
        heavy_queries = [
            (
                "heavy_high_ndv_agg",
                "SELECT high_ndv_k, COUNT(*) AS c, SUM(payload) AS s "
                "FROM admit_fact GROUP BY high_ndv_k ORDER BY s DESC, high_ndv_k ASC LIMIT 25",
                True,
            ),
            (
                "heavy_join_agg",
                "SELECT d.region_id, d.region_name, COUNT(*) AS c, SUM(f.metric * d.weight) AS w "
                "FROM admit_fact f JOIN admit_dim d ON f.dim_id = d.dim_id "
                "GROUP BY d.region_id, d.region_name ORDER BY d.region_id ASC",
                True,
            ),
            (
                "heavy_sort_topn",
                "SELECT id, high_ndv_k, metric, payload FROM admit_fact "
                "ORDER BY metric DESC, payload ASC, id ASC LIMIT 40",
                True,
            ),
        ]
        chaos_heavy_sql = (
            "SELECT f.high_ndv_k, d.region_id, COUNT(*) AS c, SUM(f.metric * d.weight) AS w "
            "FROM admit_fact f JOIN admit_dim d ON f.dim_id = d.dim_id "
            "GROUP BY f.high_ndv_k, d.region_id ORDER BY w DESC, f.high_ndv_k ASC"
        )

        oracle = duckdb.connect(str(db_path), read_only=True, config={"threads": "4"})
        try:
            expected: dict[str, tuple[list[tuple[Any, ...]], bool]] = {}
            for name, sql, ordered in fast_queries + heavy_queries:
                expected[name] = (oracle.execute(sql).fetchall(), ordered)
        finally:
            oracle.close()

        num_workers = 8
        barrier = threading.Barrier(num_workers)
        lock = threading.Lock()
        errors: list[str] = []
        completed_results: list[tuple[str, str, list[tuple[Any, ...]]]] = []
        interrupt_counts = {"caught": 0}

        def _fast_worker(tid: int) -> None:
            try:
                with tenzza.connect(
                    str(db_path),
                    mode="gpu",
                    device=device,
                    read_only=True,
                    require_native=True,
                    cpu_threads=2,
                ) as con:
                    barrier.wait(timeout=30.0)
                    for step in range(10):
                        name, sql, _ = fast_queries[(tid + step) % len(fast_queries)]
                        rows = con.execute(sql).fetchall()
                        st = read_status(con)
                        _assert_no_sticky_gpu_error(st, label=f"fast_t{tid}_{step}")
                        with lock:
                            completed_results.append((f"fast_t{tid}_{step}", name, rows))
            except Exception as exc:
                with lock:
                    errors.append(f"fast_t{tid}: {type(exc).__name__}: {exc}")

        def _heavy_worker(tid: int) -> None:
            try:
                with tenzza.connect(
                    str(db_path),
                    mode="gpu",
                    device=device,
                    read_only=True,
                    require_native=True,
                    cpu_threads=2,
                ) as con:
                    barrier.wait(timeout=30.0)
                    for step in range(3):
                        con.execute(f"SET tenzza_morsel_rows = {65536 if step % 2 else 0}")
                        name, sql, _ = heavy_queries[(tid + step) % len(heavy_queries)]
                        rows = con.execute(sql).fetchall()
                        st = read_status(con)
                        _assert_no_sticky_gpu_error(st, label=f"heavy_t{tid}_{step}")
                        with lock:
                            completed_results.append((f"heavy_t{tid}_{step}", name, rows))
            except Exception as exc:
                with lock:
                    errors.append(f"heavy_t{tid}: {type(exc).__name__}: {exc}")

        def _chaos_interrupt_worker(tid: int) -> None:
            rng = random.Random(CHAOS_SEED + tid * 97)
            try:
                with tenzza.connect(
                    str(db_path),
                    mode="gpu",
                    device=device,
                    read_only=True,
                    require_native=True,
                    cpu_threads=2,
                ) as con:
                    con.execute("SET tenzza_morsel_rows = 32768")
                    barrier.wait(timeout=30.0)
                    for step in range(3):
                        delay_s = rng.uniform(0.005, 0.025)
                        timer = threading.Timer(delay_s, con.interrupt)
                        timer.start()
                        try:
                            con.execute(chaos_heavy_sql).fetchall()
                        except duckdb.InterruptException:
                            with lock:
                                interrupt_counts["caught"] += 1
                        finally:
                            timer.cancel()

                    # Verify clean recovery after randomized interrupts on this connection
                    con.execute("SET tenzza_morsel_rows = 0")
                    canary_name, canary_sql, _ = fast_queries[0]
                    canary_rows = con.execute(canary_sql).fetchall()
                    st = read_status(con)
                    _assert_no_sticky_gpu_error(st, label=f"chaos_t{tid}_recovery")
                    with lock:
                        completed_results.append((f"chaos_t{tid}_recovery", canary_name, canary_rows))
            except Exception as exc:
                with lock:
                    errors.append(f"chaos_t{tid}: {type(exc).__name__}: {exc}")

        threads: list[threading.Thread] = [
            threading.Thread(target=_fast_worker, args=(0,)),
            threading.Thread(target=_fast_worker, args=(1,)),
            threading.Thread(target=_fast_worker, args=(2,)),
            threading.Thread(target=_heavy_worker, args=(3,)),
            threading.Thread(target=_heavy_worker, args=(4,)),
            threading.Thread(target=_heavy_worker, args=(5,)),
            threading.Thread(target=_chaos_interrupt_worker, args=(6,)),
            threading.Thread(target=_chaos_interrupt_worker, args=(7,)),
        ]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=120.0)
            assert not th.is_alive(), f"Deadlock detected: worker thread {th.name} timed out"

        assert not errors, f"Concurrent admission chaos errors:\n" + "\n".join(errors)
        assert len(completed_results) == 3 * 10 + 3 * 3 + 2, (
            f"Unexpected completed result count: {len(completed_results)}"
        )

        for label, qname, got_rows in completed_results:
            exp_rows, ordered = expected[qname]
            _assert_oracle_parity(got_rows, exp_rows, ordered=ordered, label=label)

        # Post-stress global telemetry: fast_lane_admitted > 0, active_grants == 0, 0 leaks
        with tenzza.connect(
            str(db_path),
            mode="gpu",
            device=device,
            read_only=True,
            require_native=True,
            cpu_threads=2,
        ) as check_con:
            adm = _read_admission_stats(check_con, label="post_concurrent_stress")
            assert adm["fast_lane_admitted"] > 0, f"Expected fast_lane_admitted > 0: {adm}"
            assert adm["active_grants"] == 0, f"Leaked active admission grants: {adm}"
            assert adm["reserved_vram_bytes"] == 0, f"Leaked reserved VRAM bytes: {adm}"
            assert adm["queued_waiters"] == 0, f"Stuck queued waiters: {adm}"
            _read_memory_stats_zero_leak(check_con, label="post_concurrent_stress")

    def test_fast_pinned_d2h_arrow_and_numpy_output_parity(self, tmp_path: Path) -> None:
        """Verify 65,536-row mixed-type fast pinned D2H output parity via Arrow/NumPy/DataChunk."""
        device = _require_gpu_device()
        num_rows = 65_536
        db_path = _build_arrow_parity_db(tmp_path / "arrow_parity.duckdb", rows=num_rows)

        wide_sql = (
            "SELECT id, grp, flag, metric, dt, label "
            "FROM arrow_wide WHERE id >= 0 ORDER BY id ASC"
        )
        agg_sql = (
            "SELECT grp, COUNT(*) AS cnt, SUM(flag) AS s_flag, "
            "AVG(metric) AS avg_metric, MIN(dt) AS min_dt, MAX(label) AS max_lbl "
            "FROM arrow_wide GROUP BY grp ORDER BY grp ASC NULLS LAST"
        )
        has_pyarrow = importlib.util.find_spec("pyarrow") is not None

        oracle = duckdb.connect(str(db_path), read_only=True, config={"threads": "4"})
        try:
            ref_rows_wide = oracle.execute(wide_sql).fetchall()
            ref_np_wide = oracle.execute(wide_sql).fetchnumpy()
            ref_rows_agg = oracle.execute(agg_sql).fetchall()
            ref_np_agg = oracle.execute(agg_sql).fetchnumpy()
            ref_arrow_wide = oracle.execute(wide_sql).arrow() if has_pyarrow else None
        finally:
            oracle.close()

        assert len(ref_rows_wide) == num_rows

        with tenzza.connect(
            str(db_path),
            mode="gpu",
            device=device,
            read_only=True,
            require_native=True,
            cpu_threads=CHAOS_DUCKDB_THREADS,
        ) as gpu_con:
            # 1. DataChunk .fetchall() bit-exact parity
            got_rows_wide = gpu_con.execute(wide_sql).fetchall()
            st_wide = read_status(gpu_con)
            assert st_wide["selected_engine"] == "tenzza"
            assert int(st_wide["cpu_fallback_executions"]) == 0
            _assert_oracle_parity(got_rows_wide, ref_rows_wide, ordered=True, label="d2h_fetchall")

            # 2. Columnar .fetchnumpy() bit-exact parity
            got_np_wide = gpu_con.execute(wide_sql).fetchnumpy()
            _assert_numpy_dict_parity(got_np_wide, ref_np_wide, label="d2h_fetchnumpy_wide")

            # 3. PyArrow .arrow() parity when pyarrow is installed
            if has_pyarrow and ref_arrow_wide is not None:
                got_arrow_wide = gpu_con.execute(wide_sql).arrow()
                assert got_arrow_wide.num_rows == num_rows
                assert got_arrow_wide.column_names == ref_arrow_wide.column_names
                assert got_arrow_wide.equals(ref_arrow_wide), (
                    "PyArrow .arrow() table differs from DuckDB CPU Oracle"
                )

            # 4. Arrow C Data Interface (__arrow_c_stream__) round-trip parity (works without pyarrow)
            class _ArrowCStreamAdapter:
                def __init__(self, rel):
                    self._rel = rel

                def __arrow_c_stream__(self, requested_schema=None):
                    return self._rel.__arrow_c_stream__(requested_schema)

            arrow_verifier = duckdb.connect(":memory:", config={"threads": "2"})
            try:
                gpu_rel = gpu_con.sql(wide_sql)
                stream_rows = arrow_verifier.from_arrow(_ArrowCStreamAdapter(gpu_rel)).fetchall()
                _assert_oracle_parity(
                    stream_rows, ref_rows_wide, ordered=True, label="d2h_arrow_c_stream"
                )
            finally:
                arrow_verifier.close()

            # 5. Morsel-streamed grouped aggregation parity through .fetchnumpy() + .fetchall()
            gpu_con.execute("SET tenzza_morsel_rows = 16384")
            got_rows_agg = gpu_con.execute(agg_sql).fetchall()
            _assert_oracle_parity(got_rows_agg, ref_rows_agg, ordered=True, label="d2h_morsel_agg")
            got_np_agg = gpu_con.execute(agg_sql).fetchnumpy()
            _assert_numpy_dict_parity(got_np_agg, ref_np_agg, label="d2h_fetchnumpy_agg")

            st_final, _ = _verify_status_and_storage_stats(gpu_con, label="d2h_arrow_final")
            _assert_no_sticky_gpu_error(st_final, label="d2h_arrow_final")
            _read_memory_stats_zero_leak(gpu_con, label="d2h_arrow_final")
