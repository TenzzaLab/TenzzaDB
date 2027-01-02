# SPDX-License-Identifier: Apache-2.0
# Nullable interval parsing changes are licensed under LicenseRef-MITNAR-1.0.
"""Runtime Architectural Invariants (Slice S-3C: SC-08, GPU Capability Contract,
Memory-Bounded Policy & Always-On DS=1 Base).

Verifies under TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR=1 in BOTH DS=0 and DS=1:
1. Representative NATIVE_GPU matrix (VM arithmetic/casts, R7, R8, OPERATOR_TRY over
   valid rows): exact DuckDB 1.3.0 parity, cpu_fallback_executions == 0,
   host_scalar_rows == 0, eviction_count == 0, and DS=1 zero-JIT deltas.
2. Strict CAST invalid-row exception parity: raises duckdb.ConversionException
   (NOT duckdb.InternalException) under TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR=1.
3. Calibration sentinel (ALLOWED_MASKED_HOST): levenshtein succeeds cleanly under
   TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR=1 with exact parity and host_scalar_rows == 16.
4. OPERATOR_TRY over ALLOWED_MASKED_HOST leaf (TRY(levenshtein(a, b))): succeeds cleanly
   with exact DuckDB parity under TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR=1.
5. Always-on DS=1 base parity: FIXED_COMP compressed table expression evaluation and
   QUALIFY ROW_NUMBER() OVER (...) <= 2 execute identically under DS=0 and DS=1 with
   eviction_count == 0, cpu_fallback_executions == 0, and host_scalar_rows == 0.
"""

from __future__ import annotations

import ctypes as ct
import datetime
from decimal import Decimal
import json
import math
import os
from pathlib import Path
import re
import subprocess
import statistics
import sys
import time
from typing import Any
import uuid

import duckdb
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "python")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tenzza  # noqa: E402


def _detect_gpu_device() -> str | None:
    raw = os.environ.get("TENZZA_TEST_DEVICE", "").strip().lower()
    if raw == "cpu":
        return None
    if raw:
        m = re.fullmatch(r"(?:cuda|gpu|rocm|hip|metal):(\d+)", raw)
        if m:
            if raw.startswith("cuda:"):
                return f"cuda:{m.group(1)}"
            if raw.startswith("metal:"):
                return f"metal:{m.group(1)}"
            return f"gpu:{m.group(1)}"
    from tenzza._probe import detect_gpu_device

    return detect_gpu_device()


_GPU_DEVICE = _detect_gpu_device()
pytestmark = pytest.mark.skipif(
    _GPU_DEVICE is None,
    reason="Runtime architectural invariants suite requires a CUDA, ROCm/HIP, or Metal GPU",
)


class _ExprJitStats(ct.Structure):
    _fields_ = [
        ("cache_hits", ct.c_uint64),
        ("cache_misses", ct.c_uint64),
        ("async_enqueued", ct.c_uint64),
        ("compile_succeeded", ct.c_uint64),
        ("compile_failed", ct.c_uint64),
        ("evictions", ct.c_uint64),
        ("resident_modules", ct.c_uint32),
        ("rtc_available", ct.c_uint32),
        ("total_compile_us", ct.c_uint64),
    ]


def _read_jit_counters() -> dict[str, int]:
    candidates = (
        PROJECT_ROOT / "build/engine/libtenzza_engine.so",
        PROJECT_ROOT / "build/engine/libtenzza_engine.dylib",
        PROJECT_ROOT / "engine/build/libtenzza_engine.so",
        PROJECT_ROOT / "engine/build/libtenzza_engine.dylib",
        PROJECT_ROOT / "build/libtenzza_engine.so",
        PROJECT_ROOT / "build/libtenzza_engine.dylib",
    )
    so_path = next((c for c in candidates if c.exists()), None)
    if so_path is None:
        return {"jit_compile": 0, "jit_enqueue": 0, "jit_reuse": 0}
    lib = ct.CDLL(str(so_path))
    lib.tenzza_expr_jit_stats.argtypes = [ct.POINTER(_ExprJitStats)]
    lib.tenzza_expr_jit_stats.restype = ct.c_int32
    st = _ExprJitStats()
    rc = lib.tenzza_expr_jit_stats(ct.byref(st))
    assert rc == 0, f"tenzza_expr_jit_stats failed: rc={rc}"
    return {
        "jit_compile": int(st.compile_succeeded) + int(st.compile_failed),
        "jit_enqueue": int(st.async_enqueued),
        "jit_reuse": int(st.cache_hits),
    }


def _quiesce_pending_jit_compiles(timeout_s: float = 5.0) -> dict[str, int]:
    deadline = time.monotonic() + timeout_s
    st = _read_jit_counters()
    while st["jit_compile"] < st["jit_enqueue"] and time.monotonic() < deadline:
        time.sleep(0.02)
        st = _read_jit_counters()
    return st


def _extract_host_scalar_rows(status: dict[str, Any]) -> int:
    msg = str(status.get("support_message") or "")
    m = re.search(r"host_scalar_rows=(\d+)", msg)
    return int(m.group(1)) if m else 0


def _values_equal(av: Any, ev: Any) -> bool:
    if av is None or ev is None:
        return av is None and ev is None
    if isinstance(av, float) and isinstance(ev, float):
        if math.isnan(av) and math.isnan(ev):
            return True
        if math.isinf(av) and math.isinf(ev):
            return (av > 0) == (ev > 0)
        return math.isclose(av, ev, rel_tol=1e-9, abs_tol=1e-9)
    if isinstance(av, Decimal) and isinstance(ev, Decimal):
        return av == ev
    if isinstance(av, (bytes, bytearray)) and isinstance(ev, (bytes, bytearray)):
        return bytes(av) == bytes(ev)
    if isinstance(av, uuid.UUID) and isinstance(ev, uuid.UUID):
        return av == ev
    if isinstance(av, (datetime.date, datetime.datetime, datetime.time)):
        return av == ev
    return av == ev


def _assert_rows_equal(actual: list[tuple[Any, ...]], expected: list[tuple[Any, ...]], ctx: str) -> None:
    assert len(actual) == len(expected), f"{ctx}: row count {len(actual)} != {len(expected)}"
    for idx, (ar, er) in enumerate(zip(actual, expected)):
        assert len(ar) == len(er), f"{ctx}: row {idx} col count {len(ar)} != {len(er)}"
        for c, (av, ev) in enumerate(zip(ar, er)):
            assert _values_equal(av, ev), f"{ctx}: row {idx} col {c}: actual={av!r} != expected={ev!r}"


def _configure_mode_env(monkeypatch: pytest.MonkeyPatch, disable_spec: bool) -> None:
    monkeypatch.setenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", "1")
    if disable_spec:
        monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1")
    else:
        monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)


@pytest.fixture(scope="module")
def arch_runtime_db(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    base = tmp_path_factory.mktemp("arch_runtime_invariants")
    main_db = base / "arch_main.duckdb"
    con = duckdb.connect(str(main_db), config={"threads": "2"})
    try:
        con.execute(
            """
            CREATE TABLE t (
                id INTEGER,
                a VARCHAR,
                b VARCHAR,
                csv_s VARCHAR,
                path_s VARCHAR,
                rx_s VARCHAR,
                bin_s VARCHAR,
                s_int VARCHAR,
                s_dt VARCHAR,
                s_uuid VARCHAR,
                s_tm VARCHAR,
                s_bad_int VARCHAR,
                iv INTEGER,
                dv DOUBLE,
                d_val DATE
            )
            """
        )
        rows = []
        for i in range(1, 33):
            u = f"12345678-1234-5678-1234-{i:012d}"
            rows.append(
                (
                    i,
                    f"kitten_{i}",
                    f"sitting_{i}",
                    f"alpha{i},beta{i},gamma{i}",
                    f"/usr/local/bin/app_{i}.exe",
                    f"item_{i}_val_{i * 10}",
                    f"{i:08b}",
                    str(i * 100),
                    f"2024-06-{(i % 28) + 1:02d}",
                    u,
                    f"{i % 24:02d}:{(i * 7) % 60:02d}:{(i * 13) % 60:02d}",
                    "not_a_num" if i == 1 else str(i),
                    i * 3 - 20,
                    float(i) * 0.125,
                    datetime.date(2024, 6, (i % 28) + 1),
                )
            )
        con.executemany(
            "INSERT INTO t VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()

    # Fixed-comp compressed + multi-partition QUALIFY table (65,536 rows so FIXED_COMP_REF is used).
    fc_src_db = base / "fc_src.duckdb"
    fc_view_db = base / "fc_view.duckdb"
    fc_tzdb = fc_view_db.with_suffix(".tzdb")
    con_src = duckdb.connect(str(fc_src_db), config={"threads": "2"})
    try:
        con_src.execute(
            """
            CREATE TABLE fc_tbl AS
            SELECT
                i::INTEGER AS id,
                (i % 64)::INTEGER AS grp,
                ((i * 17) % 10000)::BIGINT AS val,
                ((i % 250) * 1.25)::DOUBLE AS score
            FROM range(65536) t(i)
            """
        )
        con_src.execute("CHECKPOINT")
    finally:
        con_src.close()

    # Create companion schema shell DB + .tzdb export so columns load as FIXED_COMP on GPU.
    con_sh = duckdb.connect(str(fc_view_db), config={"threads": "2"})
    try:
        con_sh.execute(
            "CREATE TABLE fc_tbl (id INTEGER, grp INTEGER, val BIGINT, score DOUBLE)"
        )
        con_sh.execute("CHECKPOINT")
    finally:
        con_sh.close()

    device = _GPU_DEVICE
    assert device is not None
    con_exp = tenzza.connect(str(fc_src_db), mode="auto", device=device, read_only=True, cpu_threads=2)
    try:
        con_exp.execute(
            f"COPY (SELECT * FROM fc_tbl) TO '{fc_tzdb}' (FORMAT tenzza, RG_SIZE 16384)"
        )
    finally:
        con_exp.close()

    return {"main": main_db, "fc_src": fc_src_db, "fc_view": fc_view_db}


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
def test_native_gpu_matrix_under_fail_loud_zero_host_scalar(
    arch_runtime_db: dict[str, Path],
    disable_spec: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """1. Representative NATIVE_GPU matrix under TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR=1."""
    _configure_mode_env(monkeypatch, disable_spec)
    db_path = arch_runtime_db["main"]
    queries = [
        (
            "vm_arith_and_casts",
            """
            SELECT id,
                   (iv + 7) * 2 - (id // 3),
                   id % 5,
                   CAST(iv AS DOUBLE),
                   CAST(dv AS DECIMAL(18, 4)),
                   CAST(id AS VARCHAR)
            FROM t ORDER BY id
            """,
        ),
        (
            "r7_digest_fmt_grapheme_temporal_math",
            """
            SELECT id,
                   md5(a),
                   sha256(b),
                   printf('%s:%04d', a, id),
                   format('{}-{:03d}', b, id),
                   length_grapheme(a),
                   strip_accents(a),
                   strptime(s_dt, '%Y-%m-%d'),
                   try_strptime(s_dt, '%Y-%m-%d'),
                   dayname(d_val),
                   sinh(dv),
                   gcd(id + 12, 18),
                   TRY_CAST(s_int AS INTEGER),
                   TRY_CAST(s_bad_int AS INTEGER)
            FROM t ORDER BY id
            """,
        ),
        (
            "r8_encode_sim_list_fusions_temporal_casts",
            """
            SELECT id,
                   sha1(a),
                   to_base(id + 10, 16),
                   unbin(bin_s),
                   hamming(bin_s, '10101010'),
                   jaccard(a, b),
                   jaro_similarity(a, b),
                   regexp_escape(path_s),
                   string_split(csv_s, ',')[2],
                   list_first(parse_path(path_s)),
                   len(regexp_extract_all(rx_s, '[0-9]+')),
                   make_timestamptz(2024, 6, (id % 28) + 1, 12, 30, 0.0, 'UTC'),
                   CAST(s_uuid AS UUID),
                   CAST(s_tm AS TIME)
            FROM t ORDER BY id
            """,
        ),
        (
            "operator_try_over_valid_rows",
            """
            SELECT id,
                   TRY(CAST(s_int AS INTEGER)),
                   TRY(iv + 100),
                   TRY(strptime(s_dt, '%Y-%m-%d'))
            FROM t ORDER BY id
            """,
        ),
    ]

    oracle = duckdb.connect(str(db_path), read_only=True, config={"threads": "2"})
    try:
        oracle.execute("SET TimeZone = 'UTC'")
        expected_map = {name: oracle.execute(sql).fetchall() for name, sql in queries}
    finally:
        oracle.close()

    device = _GPU_DEVICE
    assert device is not None
    con_gpu = tenzza.connect(
        str(db_path), mode="gpu", device=device, require_native=True, read_only=True, cpu_threads=2
    )
    try:
        con_gpu.execute("SET TimeZone = 'UTC'")
        if disable_spec:
            con_gpu.execute("SET tenzza_disable_specializations = true")
        ev_before = int(tenzza.storage_stats(con_gpu).get("eviction_count", 0))
        jit_before = _quiesce_pending_jit_compiles() if disable_spec else _read_jit_counters()
        for name, sql in queries:
            actual = con_gpu.execute(sql).fetchall()
            st = tenzza.status(con_gpu)
            ev_after = int(tenzza.storage_stats(con_gpu).get("eviction_count", 0))
            assert st.get("selected_engine") == "tenzza", f"{name}: {st}"
            assert st.get("support_code") == "SUPPORTED", f"{name}: {st}"
            assert int(st.get("cpu_fallback_executions", 0)) == 0, f"{name}: {st}"
            assert _extract_host_scalar_rows(st) == 0, f"{name}: expected 0 host_scalar_rows: {st}"
            assert ev_after == ev_before, f"{name}: unexpected eviction {ev_before} -> {ev_after}"
            _assert_rows_equal(actual, expected_map[name], f"[DS={int(disable_spec)}] {name}")
            ev_before = ev_after
        if disable_spec:
            jit_after = _read_jit_counters()
            assert jit_after["jit_compile"] == jit_before["jit_compile"], (jit_before, jit_after)
            assert jit_after["jit_enqueue"] == jit_before["jit_enqueue"], (jit_before, jit_after)
            assert jit_after["jit_reuse"] == jit_before["jit_reuse"], (jit_before, jit_after)
    finally:
        con_gpu.close()


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
def test_strict_cast_invalid_row_raises_conversion_exception_not_internal(
    arch_runtime_db: dict[str, Path],
    disable_spec: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """2. Strict CAST invalid-row exception parity under TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR=1."""
    _configure_mode_env(monkeypatch, disable_spec)
    db_path = arch_runtime_db["main"]
    device = _GPU_DEVICE
    assert device is not None
    con_gpu = tenzza.connect(
        str(db_path), mode="gpu", device=device, require_native=True, read_only=True, cpu_threads=2
    )
    try:
        if disable_spec:
            con_gpu.execute("SET tenzza_disable_specializations = true")
        with pytest.raises(duckdb.ConversionException):
            con_gpu.execute("SELECT CAST('not_a_num' AS INTEGER)").fetchall()
        with pytest.raises(duckdb.ConversionException):
            con_gpu.execute("SELECT CAST(s_bad_int AS INTEGER) FROM t WHERE id = 1").fetchall()
    finally:
        con_gpu.close()


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
def test_calibration_sentinel_levenshtein_allowed_masked_host(
    arch_runtime_db: dict[str, Path],
    disable_spec: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """3. levenshtein (ALLOWED_MASKED_HOST) succeeds under fail-loud with host_scalar_rows == 16."""
    _configure_mode_env(monkeypatch, disable_spec)
    db_path = arch_runtime_db["main"]
    sql = "SELECT id, levenshtein(a, b) FROM t WHERE id <= 16 ORDER BY id"

    oracle = duckdb.connect(str(db_path), read_only=True, config={"threads": "2"})
    try:
        expected = oracle.execute(sql).fetchall()
    finally:
        oracle.close()

    device = _GPU_DEVICE
    assert device is not None
    con_gpu = tenzza.connect(
        str(db_path), mode="gpu", device=device, require_native=True, read_only=True, cpu_threads=2
    )
    try:
        if disable_spec:
            con_gpu.execute("SET tenzza_disable_specializations = true")
        actual = con_gpu.execute(sql).fetchall()
        st = tenzza.status(con_gpu)
        assert st.get("selected_engine") == "tenzza", st
        assert int(st.get("cpu_fallback_executions", 0)) == 0, st
        hsr = _extract_host_scalar_rows(st)
        assert hsr == 16, f"[DS={int(disable_spec)}] expected host_scalar_rows == 16, got {hsr} ({st})"
        _assert_rows_equal(actual, expected, f"[DS={int(disable_spec)}] levenshtein_sentinel")
    finally:
        con_gpu.close()


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
def test_operator_try_over_allowed_masked_host_leaf(
    arch_runtime_db: dict[str, Path],
    disable_spec: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """4. TRY(levenshtein) & TRY(<non-NATIVE_GPU>) succeed cleanly under fail-loud mode."""
    _configure_mode_env(monkeypatch, disable_spec)
    db_path = arch_runtime_db["main"]
    cases = [
        (
            "try_levenshtein",
            "SELECT id, TRY(levenshtein(a, b)) FROM t WHERE id <= 8 ORDER BY id",
            8,
        ),
        (
            "try_damerau_levenshtein",
            "SELECT id, TRY(damerau_levenshtein(a, b)) FROM t WHERE id <= 8 ORDER BY id",
            8,
        ),
        (
            "try_cast_varchar_to_interval",
            "SELECT id, TRY(CAST(CASE WHEN id <= 4 THEN '1 day' ELSE a END AS INTERVAL)) "
            "FROM t WHERE id <= 8 ORDER BY id",
            0,
        ),
    ]

    oracle = duckdb.connect(str(db_path), read_only=True, config={"threads": "2"})
    try:
        expected_map = {name: oracle.execute(sql).fetchall() for name, sql, _ in cases}
    finally:
        oracle.close()

    device = _GPU_DEVICE
    assert device is not None
    con_gpu = tenzza.connect(
        str(db_path), mode="gpu", device=device, require_native=True, read_only=True, cpu_threads=2
    )
    try:
        if disable_spec:
            con_gpu.execute("SET tenzza_disable_specializations = true")
        for name, sql, expected_hsr in cases:
            actual = con_gpu.execute(sql).fetchall()
            st = tenzza.status(con_gpu)
            assert st.get("selected_engine") == "tenzza", f"{name}: {st}"
            assert int(st.get("cpu_fallback_executions", 0)) == 0, f"{name}: {st}"
            hsr = _extract_host_scalar_rows(st)
            assert hsr == expected_hsr, (
                f"[DS={int(disable_spec)}] {name}: expected host_scalar_rows == {expected_hsr}, "
                f"got {hsr} ({st})"
            )
            _assert_rows_equal(actual, expected_map[name], f"[DS={int(disable_spec)}] {name}")

        # Negative fail-closed guard: when TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR=1 is set,
        # nested-type host-scalar functions (list_value / list_extract on non-fused LIST) MUST NOT
        # silently run on host CPU under require_native=True.
        with pytest.raises(duckdb.NotImplementedException):
            con_gpu.execute(
                "SELECT id, list_extract(list_value(id, id + 1), 1) FROM t WHERE id <= 4 ORDER BY id"
            ).fetchall()
    finally:
        con_gpu.close()


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
def test_always_on_ds1_base_fixed_comp_and_qualify_zero_evict(
    arch_runtime_db: dict[str, Path],
    disable_spec: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """5. FIXED_COMP compressed expr eval + QUALIFY ROW_NUMBER() <= 2 parity in DS=0 and DS=1."""
    _configure_mode_env(monkeypatch, disable_spec)
    fc_src = arch_runtime_db["fc_src"]
    fc_view = arch_runtime_db["fc_view"]

    queries = [
        (
            "fixed_comp_expr_eval",
            """
            SELECT grp,
                   COUNT(*) AS cnt,
                   SUM(val * 3 + id) AS s_expr,
                   AVG(score * 1.5 - 0.5) AS a_score
            FROM fc_tbl
            WHERE (val % 7) <> 0 AND score >= 10.0
            GROUP BY grp
            ORDER BY grp
            """,
        ),
        (
            "qualify_row_number_le_2",
            """
            SELECT id, grp, val, score
            FROM fc_tbl
            QUALIFY ROW_NUMBER() OVER (PARTITION BY grp ORDER BY val DESC, id ASC) <= 2
            ORDER BY grp ASC, val DESC, id ASC
            """,
        ),
    ]

    oracle = duckdb.connect(str(fc_src), read_only=True, config={"threads": "2"})
    try:
        expected_map = {name: oracle.execute(sql).fetchall() for name, sql in queries}
    finally:
        oracle.close()

    device = _GPU_DEVICE
    assert device is not None
    con_gpu = tenzza.connect(
        str(fc_view), mode="gpu", device=device, require_native=True, read_only=True, cpu_threads=2
    )
    try:
        if disable_spec:
            con_gpu.execute("SET tenzza_disable_specializations = true")
        ev_before = int(tenzza.storage_stats(con_gpu).get("eviction_count", 0))
        jit_before = _quiesce_pending_jit_compiles() if disable_spec else _read_jit_counters()
        for name, sql in queries:
            actual = con_gpu.execute(sql).fetchall()
            st = tenzza.status(con_gpu)
            ev_after = int(tenzza.storage_stats(con_gpu).get("eviction_count", 0))
            assert st.get("selected_engine") == "tenzza", f"{name}: {st}"
            assert st.get("support_code") == "SUPPORTED", f"{name}: {st}"
            assert int(st.get("cpu_fallback_executions", 0)) == 0, f"{name}: {st}"
            assert _extract_host_scalar_rows(st) == 0, f"{name}: {st}"
            assert ev_after == ev_before, f"{name}: eviction {ev_before} -> {ev_after}"
            _assert_rows_equal(actual, expected_map[name], f"[DS={int(disable_spec)}] {name}")
            ev_before = ev_after
        if disable_spec:
            jit_after = _read_jit_counters()
            assert jit_after["jit_compile"] == jit_before["jit_compile"], (jit_before, jit_after)
            assert jit_after["jit_enqueue"] == jit_before["jit_enqueue"], (jit_before, jit_after)
            assert jit_after["jit_reuse"] == jit_before["jit_reuse"], (jit_before, jit_after)
    finally:
        con_gpu.close()


# ---------------------------------------------------------------------------
# Slice S-4A3 / SC-17: Logical Optimizer PassManager, tenzza_disable_rule,
# white-box EXPLAIN telemetry & Release-Active VerifyLogicalPlanInvariants
# ---------------------------------------------------------------------------


def test_logical_optimizer_disable_rule_validation_and_explain_telemetry_sc17(
    arch_runtime_db: dict[str, Path],
) -> None:
    """SC-17: Invalid rule raises InvalidInputException; EXPLAIN shows disabled/fired/planning_us."""
    db_path = arch_runtime_db["main"]
    device = _GPU_DEVICE
    assert device is not None
    con_gpu = tenzza.connect(
        str(db_path), mode="gpu", device=device, require_native=True, read_only=True, cpu_threads=2
    )
    try:
        # 1. Invalid rule name fails loudly with InvalidInputException listing all valid rules.
        with pytest.raises(duckdb.InvalidInputException) as exc_info:
            con_gpu.execute("SET tenzza_disable_rule = 'NonExistentRule'")
        err_msg = str(exc_info.value)
        for rule_name in (
            "CanonicalizeFuncAliases",
            "ExpandScalarMacros",
            "StripCompressShells",
            "FoldSmallChunkGetToIn",
            "InlineLogicalCse",
            "CollapseTrivialProjections",
            "FilterProvenance",
            "DagCteAndRollupShare",
            "FunctionalDependencyStrip",
            "DictPropagation",
            "SubtreeMultiAggRecognize",
        ):
            assert rule_name in err_msg, f"Missing valid rule {rule_name} in: {err_msg}"

        # 2. SET tenzza_disable_rule = 'InlineLogicalCse' -> EXPLAIN shows white-box telemetry.
        con_gpu.execute("SET explain_output = 'all'")
        con_gpu.execute("SET tenzza_disable_rule = 'InlineLogicalCse'")
        explain_sql = (
            "EXPLAIN (FORMAT JSON) "
            "SELECT id, len(a), substr(b, 1, 3), split_part(csv_s, ',', 2), "
            "md5_number_lower(a) FROM t WHERE iv > 0 ORDER BY id"
        )
        rows = con_gpu.execute(explain_sql).fetchall()
        logical_opt_rows = [str(val) for key, val in rows if key == "logical_opt"]
        assert logical_opt_rows, f"Expected logical_opt row in EXPLAIN: {rows}"
        logical_opt_text = "\n".join(logical_opt_rows)
        assert "disabled_rules" in logical_opt_text, logical_opt_text
        assert "InlineLogicalCse" in logical_opt_text, logical_opt_text
        assert "fired_rules" in logical_opt_text, logical_opt_text
        assert "CanonicalizeFuncAliases" in logical_opt_text, logical_opt_text
        assert "planning_us" in logical_opt_text, logical_opt_text

        # 3. Reset via SET tenzza_disable_rule = '' clears disabled_rules cleanly.
        con_gpu.execute("SET tenzza_disable_rule = ''")
        rows_after = con_gpu.execute(explain_sql).fetchall()
        logical_opt_after = "\n".join(
            str(val) for key, val in rows_after if key == "logical_opt"
        )
        assert "disabled_rules" not in logical_opt_after, logical_opt_after
        assert "fired_rules" in logical_opt_after, logical_opt_after
        assert "planning_us" in logical_opt_after, logical_opt_after
    finally:
        con_gpu.close()


def test_logical_optimizer_verify_plan_invariants_sql_parity_sc17(
    arch_runtime_db: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SC-17: Representative SQL executes cleanly with exact parity under VerifyLogicalPlanInvariants."""
    monkeypatch.setenv("TENZZA_VERIFY_PLAN_INVARIANTS", "1")
    main_db = arch_runtime_db["main"]
    fc_src = arch_runtime_db["fc_src"]
    fc_view = arch_runtime_db["fc_view"]

    main_queries = [
        (
            "filter_alias_macros",
            """
            SELECT id,
                   len(a) AS l_a,
                   substr(b, 1, 4) AS sub_b,
                   starts_with(a, 'kit') AS pfx,
                   split_part(csv_s, ',', 2) AS sp2,
                   md5_number_lower(a) AS m_lo,
                   md5_number_upper(b) AS m_hi
            FROM t
            WHERE iv > -5 AND id IN (1, 2, 3, 5, 8, 13, 21)
            ORDER BY id
            """,
        ),
        (
            "cse_and_split_part_multi",
            """
            SELECT id,
                   split_part(csv_s, ',', 1) AS p1,
                   split_part(csv_s, ',', 3) AS p3,
                   md5_number_lower(csv_s) AS h_lo,
                   md5_number_upper(csv_s) AS h_hi
            FROM t
            WHERE id <= 16
            ORDER BY id
            """,
        ),
        (
            "self_join_and_agg",
            """
            SELECT t1.id % 4 AS bucket,
                   COUNT(*) AS cnt,
                   SUM(t1.iv + t2.iv) AS sum_iv,
                   MAX(len(t1.a)) AS max_len
            FROM t t1
            JOIN t t2 ON t1.id = t2.id
            WHERE t1.iv >= -10
            GROUP BY t1.id % 4
            ORDER BY bucket
            """,
        ),
        (
            "window_and_sort",
            """
            SELECT id,
                   iv,
                   ROW_NUMBER() OVER (PARTITION BY id % 4 ORDER BY iv DESC, id ASC) AS rn
            FROM t
            ORDER BY id
            """,
        ),
    ]

    oracle_main = duckdb.connect(str(main_db), read_only=True, config={"threads": "2"})
    try:
        expected_main = {name: oracle_main.execute(sql).fetchall() for name, sql in main_queries}
    finally:
        oracle_main.close()

    device = _GPU_DEVICE
    assert device is not None
    con_main = tenzza.connect(
        str(main_db), mode="gpu", device=device, require_native=True, read_only=True, cpu_threads=2
    )
    try:
        con_main.execute("SET tenzza_verify_plan_invariants = true")
        for name, sql in main_queries:
            actual = con_main.execute(sql).fetchall()
            _assert_rows_equal(actual, expected_main[name], f"[SC-17 main] {name}")
    finally:
        con_main.close()

    fc_queries = [
        (
            "compress_shell_sort_topn",
            """
            SELECT id, grp, val
            FROM fc_tbl
            WHERE grp < 8
            ORDER BY val DESC, id ASC
            LIMIT 25
            """,
        ),
        (
            "compress_shell_grouped_agg",
            """
            SELECT grp, COUNT(*) AS cnt, SUM(val) AS s_val
            FROM fc_tbl
            GROUP BY grp
            ORDER BY grp
            """,
        ),
    ]

    oracle_fc = duckdb.connect(str(fc_src), read_only=True, config={"threads": "2"})
    try:
        expected_fc = {name: oracle_fc.execute(sql).fetchall() for name, sql in fc_queries}
    finally:
        oracle_fc.close()

    con_fc = tenzza.connect(
        str(fc_view), mode="gpu", device=device, require_native=True, read_only=True, cpu_threads=2
    )
    try:
        con_fc.execute("SET tenzza_verify_plan_invariants = true")
        for name, sql in fc_queries:
            actual = con_fc.execute(sql).fetchall()
            _assert_rows_equal(actual, expected_fc[name], f"[SC-17 fc] {name}")
    finally:
        con_fc.close()


# ---------------------------------------------------------------------------
# Slice S-4C2 / SC-18c: VRAM Pre-Check (<500us), Typed GpuVramBudgetExceeded
# (Auto Zero-Leak CPU Fallback & Strict GPU Fail-Closed + Recovery), and
# Capped Direct DuckDB DictionaryVector Emission (<= 65,536 entries / <= 4 MiB)
# ---------------------------------------------------------------------------


def _find_engine_lib_path() -> Path:
    candidates = tuple(
        d / name
        for d in (
            PROJECT_ROOT / "engine/build",
            PROJECT_ROOT / "build/engine",
            PROJECT_ROOT / "build",
        )
        for name in ("libtenzza_engine.so", "libtenzza_engine.dylib")
    )
    so_path = next((c for c in candidates if c.exists()), None)
    assert so_path is not None, f"Could not locate libtenzza_engine.{{so,dylib}} under {PROJECT_ROOT}"
    return so_path


def _read_device_vram_live_bytes() -> int:
    lib = ct.CDLL(str(_find_engine_lib_path()))
    fn = lib.tenzza_device_vram_stats
    fn.argtypes = [ct.POINTER(ct.c_uint64), ct.POINTER(ct.c_uint64)]
    fn.restype = ct.c_int32
    live = ct.c_uint64(0)
    peak = ct.c_uint64(0)
    rc = fn(ct.byref(live), ct.byref(peak))
    assert rc == 0, f"tenzza_device_vram_stats failed: rc={rc}"
    return int(live.value)


def _run_isolated_gpu_snippet(code: str, env_overrides: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    work_pp = f"{PROJECT_ROOT / 'python'}:{PROJECT_ROOT}"
    env["PYTHONPATH"] = f"{work_pp}:{existing_pp}" if existing_pp else work_pp
    if env_overrides:
        env.update(env_overrides)
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(PROJECT_ROOT),
        env=env,
        text=True,
        capture_output=True,
        timeout=120,
        check=False,
    )


def test_vram_precheck_skips_giant_breaker_under_500us() -> None:
    """SC-18c: Tight VRAM budget pre-check skips giant indivisible ORDER BY in <500us with 0 VRAM alloc."""
    device = _GPU_DEVICE
    assert device is not None
    so_path = _find_engine_lib_path()
    code = f"""
import ctypes, json
import tenzza

lib = ctypes.CDLL({str(so_path)!r})
vram_fn = lib.tenzza_device_vram_stats
vram_fn.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64)]
vram_fn.restype = ctypes.c_int32

def live_vram():
    lv = ctypes.c_uint64(0)
    pk = ctypes.c_uint64(0)
    assert vram_fn(ctypes.byref(lv), ctypes.byref(pk)) == 0
    return int(lv.value)

con = tenzza.connect(":memory:", mode="auto", device={device!r}, cpu_threads=2)
con.execute(
    "CREATE TEMP TABLE giant_src AS "
    "SELECT i::BIGINT AS id, ((i * 37) % 100003)::BIGINT AS k, (i * 3)::BIGINT AS v1, "
    "(i * 7)::BIGINT AS v2, 'payload_' || (i % 997)::VARCHAR AS s "
    "FROM range(250000) t(i)"
)
sql = "SELECT id, k, v1, v2, s FROM giant_src ORDER BY k DESC, id ASC"

live_before = live_vram()
got = con.execute(sql).fetchall()
live_after = live_vram()
st = tenzza.status(con)
prof = json.loads(con.execute("SELECT tenzza_last_profile_json()").fetchone()[0])

assert live_after - live_before == 0, f"VRAM delta non-zero on pre-check skip: {{live_before}} -> {{live_after}}"
assert prof.get("vram_precheck_skipped") is True, f"Expected vram_precheck_skipped=True: {{prof}}"
assert int(prof.get("planning_us", 999999)) < 500, f"Expected planning_us < 500: {{prof}}"
assert st["selected_engine"] == "duckdb", f"Expected duckdb fallback: {{st}}"
assert st["support_code"] == "MEMORY_ADMISSION_REJECTED", f"Expected MEMORY_ADMISSION_REJECTED: {{st}}"
assert int(st["cpu_fallback_executions"]) >= 1, f"Expected cpu_fallback >= 1: {{st}}"

con.execute("SET tenzza_execution_mode='duckdb'")
expected = con.execute(sql).fetchall()
assert got == expected, "Bit-exact parity mismatch after VRAM pre-check CPU fallback"
con.close()
print("VRAM_PRECHECK_UNDER_500US_OK", prof.get("planning_us"))
"""
    proc = _run_isolated_gpu_snippet(code, env_overrides={"TENZZA_VRAM_BUDGET_MB": "1"})
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert "VRAM_PRECHECK_UNDER_500US_OK" in proc.stdout


def test_vram_precheck_does_not_reject_filtered_cross_join() -> None:
    """P1-3 regression: selective filtered CROSS JOIN must not be falsely rejected by VRAM pre-check."""
    device = _GPU_DEVICE
    assert device is not None
    code = f"""
import json
import tenzza

con = tenzza.connect(":memory:", mode="auto", device={device!r}, cpu_threads=2)
con.execute("CREATE TEMP TABLE big_a AS SELECT i::BIGINT AS id, (i % 17)::INTEGER AS v FROM range(20000) t(i)")
con.execute("CREATE TEMP TABLE big_b AS SELECT i::BIGINT AS id, (i % 19)::INTEGER AS v FROM range(20000) t(i)")
sql = "SELECT a.id, b.id FROM big_a a CROSS JOIN big_b b WHERE a.id = 1 AND b.id = 1"

got = con.execute(sql).fetchall()
st = tenzza.status(con)
prof = json.loads(con.execute("SELECT tenzza_last_profile_json()").fetchone()[0])

assert got == [(1, 1)], f"Unexpected filtered CROSS JOIN output: {{got}}"
assert prof.get("vram_precheck_skipped") is not True, f"Filtered CROSS JOIN falsely precheck-skipped: {{prof}}"
assert st["support_code"] != "MEMORY_ADMISSION_REJECTED", f"Unexpected MEMORY_ADMISSION_REJECTED: {{st}}"
assert st["selected_engine"] == "tenzza", f"Expected GPU execution for selective filtered CROSS JOIN: {{st}}"
con.close()
print("VRAM_PRECHECK_FILTERED_CROSS_OK")
"""
    proc = _run_isolated_gpu_snippet(code, env_overrides={"TENZZA_VRAM_BUDGET_MB": "64"})
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert "VRAM_PRECHECK_FILTERED_CROSS_OK" in proc.stdout


def test_gpu_vram_budget_exceeded_auto_mode_zero_leak_cpu_fallback() -> None:
    """SC-18c: Runtime GpuVramBudgetExceeded under auto mode falls back cleanly to CPU with 0 leak."""
    device = _GPU_DEVICE
    assert device is not None
    so_path = _find_engine_lib_path()
    code = f"""
import ctypes
import tenzza

lib = ctypes.CDLL({str(so_path)!r})
vram_fn = lib.tenzza_device_vram_stats
vram_fn.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64)]
vram_fn.restype = ctypes.c_int32

def live_vram():
    lv = ctypes.c_uint64(0)
    pk = ctypes.c_uint64(0)
    assert vram_fn(ctypes.byref(lv), ctypes.byref(pk)) == 0
    return int(lv.value)

con = tenzza.connect(":memory:", mode="auto", device={device!r}, cpu_threads=2)
con.execute(
    "CREATE TEMP TABLE fact_t AS "
    "SELECT i::BIGINT AS id, (i % 16)::INTEGER AS grp, ((i * 11) % 97)::BIGINT AS amt "
    "FROM range(16384) t(i)"
)
con.execute(
    "CREATE TEMP TABLE dim_t AS SELECT i::INTEGER AS grp, (i * 100)::BIGINT AS wt FROM range(16) t(i)"
)
sql = (
    "SELECT f.grp, COUNT(*)::BIGINT AS c, SUM(f.amt + d.wt)::BIGINT AS tot "
    "FROM fact_t f JOIN dim_t d ON f.grp = d.grp GROUP BY f.grp"
)

live_before = live_vram()
got = sorted(con.execute(sql).fetchall())
live_after = live_vram()
st = tenzza.status(con)

assert live_after <= live_before, f"VRAM leak after AUTO fallback: {{live_before}} -> {{live_after}}"
assert st["selected_engine"] == "duckdb", f"Expected duckdb fallback: {{st}}"
assert st["support_code"] == "MEMORY_ADMISSION_REJECTED", f"Expected MEMORY_ADMISSION_REJECTED: {{st}}"
assert int(st["cpu_fallback_executions"]) >= 1, f"Expected cpu_fallback >= 1: {{st}}"

con.execute("SET tenzza_execution_mode='duckdb'")
expected = sorted(con.execute(sql).fetchall())
assert got == expected, f"Parity mismatch: {{got}} != {{expected}}"
con.close()
print("VRAM_AUTO_ZERO_LEAK_FALLBACK_OK")
"""
    proc = _run_isolated_gpu_snippet(code, env_overrides={"TENZZA_TEST_FORCE_GPU_OOM_BYTES": "1024"})
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert "VRAM_AUTO_ZERO_LEAK_FALLBACK_OK" in proc.stdout


def test_gpu_vram_budget_exceeded_strict_gpu_mode_clear_error_zero_leak() -> None:
    """SC-18c: Strict GPU mode rethrows GpuVramBudgetExceeded with 0 leak and recovers cleanly."""
    device = _GPU_DEVICE
    assert device is not None
    so_path = _find_engine_lib_path()
    code = f"""
import ctypes
import duckdb
import tenzza

lib = ctypes.CDLL({str(so_path)!r})
vram_fn = lib.tenzza_device_vram_stats
vram_fn.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64)]
vram_fn.restype = ctypes.c_int32

def live_vram():
    lv = ctypes.c_uint64(0)
    pk = ctypes.c_uint64(0)
    assert vram_fn(ctypes.byref(lv), ctypes.byref(pk)) == 0
    return int(lv.value)

con = tenzza.connect(":memory:", mode="gpu", device={device!r}, require_native=True, cpu_threads=2)
con.execute(
    "CREATE TEMP TABLE big_t AS "
    "SELECT i::BIGINT AS id, (i % 32)::INTEGER AS grp, (i * 3)::BIGINT AS val "
    "FROM range(32768) t(i)"
)
con.execute(
    "CREATE TEMP TABLE small_t AS "
    "SELECT i::INTEGER AS id, (i * 5)::BIGINT AS val FROM range(32) t(i)"
)

live_before = live_vram()
err_msg = ""
raised = False
try:
    con.execute("SELECT grp, SUM(val) FROM big_t GROUP BY grp").fetchall()
except duckdb.OutOfMemoryException as exc:
    raised = True
    err_msg = str(exc)

live_after = live_vram()
assert raised, "Strict GPU mode must raise OutOfMemoryException on GpuVramBudgetExceeded"
assert "GpuVramBudgetExceeded" in err_msg, f"Missing GpuVramBudgetExceeded in error: {{err_msg}}"
assert live_after <= live_before, f"VRAM leak after strict GPU OOM: {{live_before}} -> {{live_after}}"

# Subsequent normal query on the exact same connection must succeed on GPU with 0 leak.
ok_rows = con.execute("SELECT COUNT(*)::BIGINT, SUM(val)::BIGINT FROM small_t").fetchall()
assert ok_rows == [(32, sum(i * 5 for i in range(32)))], f"Recovery query mismatch: {{ok_rows}}"
st_ok = tenzza.status(con)
assert st_ok["selected_engine"] == "tenzza", f"Expected GPU recovery execution: {{st_ok}}"
live_final = live_vram()
assert live_final <= live_before, f"VRAM leak after recovery query: {{live_before}} -> {{live_final}}"
con.close()
print("VRAM_STRICT_ZERO_LEAK_AND_RECOVERY_OK")
"""
    proc = _run_isolated_gpu_snippet(code, env_overrides={"TENZZA_TEST_FORCE_GPU_OOM_BYTES": "65536"})
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert "VRAM_STRICT_ZERO_LEAK_AND_RECOVERY_OK" in proc.stdout


def test_capped_dictionary_vector_emission_and_overcap_flat_fallback(tmp_path: Path) -> None:
    """SC-18c / P1-2: Live DictionaryVector emit under cap, over-entries (>65536) & over-bytes (>4 MiB) fallback, and early LIMIT/close 0-leak."""
    under_pq = tmp_path / "dict_under_cap.parquet"
    over_entries_pq = tmp_path / "dict_over_65536_entries.parquet"
    over_pq = tmp_path / "dict_over_4mb.parquet"

    oracle = duckdb.connect(":memory:", config={"threads": "2"})
    try:
        oracle.execute(
            f"""
            COPY (
                SELECT
                    i::INTEGER AS id,
                    CASE
                        WHEN i % 17 = 0 THEN NULL
                        WHEN i % 19 = 0 THEN ''
                        ELSE 'tok_' || (i % 128)::VARCHAR
                    END AS s
                FROM range(40000) t(i)
            ) TO '{under_pq}' (FORMAT PARQUET, COMPRESSION SNAPPY, ROW_GROUP_SIZE 100000)
            """
        )
        oracle.execute(
            f"""
            COPY (
                SELECT
                    i::INTEGER AS id,
                    CASE
                        WHEN i % 29 = 0 THEN NULL
                        ELSE 'e' || (i % 70000)::VARCHAR
                    END AS s
                FROM range(140000) t(i)
            ) TO '{over_entries_pq}' (
                FORMAT PARQUET,
                COMPRESSION SNAPPY,
                ROW_GROUP_SIZE 200000,
                DICTIONARY_SIZE_LIMIT 100000
            )
            """
        )
        oracle.execute(
            f"""
            COPY (
                SELECT
                    i::INTEGER AS id,
                    CASE
                        WHEN i % 23 = 0 THEN NULL
                        ELSE repeat('x', 2200) || '_' || (i % 2500)::VARCHAR
                    END AS s
                FROM range(30000) t(i)
            ) TO '{over_pq}' (FORMAT PARQUET, COMPRESSION SNAPPY, ROW_GROUP_SIZE 100000)
            """
        )
        for p in (under_pq, over_entries_pq, over_pq):
            meta = oracle.execute(
                f"SELECT encodings, total_uncompressed_size FROM parquet_metadata('{p}') WHERE path_in_schema = 's'"
            ).fetchall()
            assert meta and all("RLE_DICTIONARY" in str(r[0]) for r in meta), f"{p}: {meta}"
            if p == over_entries_pq:
                assert sum(int(r[1]) for r in meta) < (4 << 20), f"Expected <4 MiB payload for entry-cap test: {meta}"
        exp_under = oracle.execute(f"SELECT id, s FROM read_parquet('{under_pq}')").fetchall()
        exp_over_entries = oracle.execute(f"SELECT id, s FROM read_parquet('{over_entries_pq}')").fetchall()
        exp_over = oracle.execute(f"SELECT id, s FROM read_parquet('{over_pq}')").fetchall()
    finally:
        oracle.close()

    device = _GPU_DEVICE
    assert device is not None
    con = tenzza.connect(":memory:", mode="gpu", device=device, require_native=True, cpu_threads=2)
    try:
        live_before = _read_device_vram_live_bytes()

        # 1. Under-cap (<=65,536 entries & <=4 MiB, with NULLs and '') -> live DictionaryVector emission.
        got_under = con.execute(f"SELECT id, s FROM read_parquet('{under_pq}')").fetchall()
        live_after_under = _read_device_vram_live_bytes()
        prof_under = json.loads(con.execute("SELECT tenzza_last_profile_json()").fetchone()[0])
        assert got_under == exp_under, "Under-cap DictionaryVector parity mismatch (NULL / '' / strings)"
        assert int(prof_under.get("dict_vector_cols_emitted", 0)) >= 1, prof_under
        assert int(prof_under.get("dict_vector_overcap_fallbacks", 0)) == 0, prof_under
        assert live_after_under <= live_before, f"VRAM leak after under-cap dict emit: {live_before} -> {live_after_under}"

        # 2. Over-cap entry count (>65,536 distinct entries, <4 MiB bytes) -> flat fallback with exact parity.
        got_over_entries = con.execute(f"SELECT id, s FROM read_parquet('{over_entries_pq}')").fetchall()
        live_after_entries = _read_device_vram_live_bytes()
        prof_entries = json.loads(con.execute("SELECT tenzza_last_profile_json()").fetchone()[0])
        assert got_over_entries == exp_over_entries, "Over-cap (>65536 entries) flat fallback parity mismatch"
        assert int(prof_entries.get("dict_vector_overcap_fallbacks", 0)) >= 1, prof_entries
        assert int(prof_entries.get("dict_vector_cols_emitted", 0)) == 0, prof_entries
        assert live_after_entries <= live_before, f"VRAM leak after >65536 entry fallback: {live_before} -> {live_after_entries}"

        # 3. Over-cap byte size (>4 MiB, <=65,536 entries) -> flat fallback with exact parity.
        got_over = con.execute(f"SELECT id, s FROM read_parquet('{over_pq}')").fetchall()
        live_after_bytes = _read_device_vram_live_bytes()
        prof_over = json.loads(con.execute("SELECT tenzza_last_profile_json()").fetchone()[0])
        assert got_over == exp_over, "Over-cap (>4 MiB) flat fallback parity mismatch"
        assert int(prof_over.get("dict_vector_overcap_fallbacks", 0)) >= 1, prof_over
        assert int(prof_over.get("dict_vector_cols_emitted", 0)) == 0, prof_over
        assert live_after_bytes <= live_before, f"VRAM leak after over-cap flat fallback: {live_before} -> {live_after_bytes}"

        # 4. Early LIMIT & mid-stream cursor close over multi-chunk DictionaryVector output -> 0 VRAM leak.
        got_limit = con.execute(f"SELECT id, s FROM read_parquet('{under_pq}') LIMIT 100").fetchall()
        assert got_limit == exp_under[:100], "Early LIMIT over DictionaryVector parity mismatch"
        live_after_limit = _read_device_vram_live_bytes()
        assert live_after_limit <= live_before, f"VRAM leak after early LIMIT: {live_before} -> {live_after_limit}"

        cur = con.execute(f"SELECT id, s FROM read_parquet('{under_pq}')")
        partial_rows = cur.fetchmany(10)
        cur.close()
        assert partial_rows == exp_under[:10], "Partial cursor fetch over DictionaryVector parity mismatch"
        live_after_partial = _read_device_vram_live_bytes()
        assert live_after_partial <= live_before, f"VRAM leak after early cursor close: {live_before} -> {live_after_partial}"
    finally:
        con.close()


def test_non_resident_multi_morsel_scan_no_truncation() -> None:
    """P0-1 regression: non-resident 5M-row in-memory & table-function scans never truncate after 1 morsel."""
    device = _GPU_DEVICE
    assert device is not None
    con = tenzza.connect(":memory:", mode="gpu", device=device, require_native=True, cpu_threads=2)
    try:
        n_rows = 5_000_000
        con.execute(
            f"CREATE TEMP TABLE mem_5m AS SELECT i::BIGINT AS id, (i % 97)::BIGINT AS v FROM range({n_rows}) t(i)"
        )
        exp_sum_id = n_rows * (n_rows - 1) // 2
        q, rem = divmod(n_rows, 97)
        exp_sum_v = q * (97 * 96 // 2) + rem * (rem - 1) // 2

        # 1. Default morsel settings (5M rows > default 4M morsel threshold): agg + ORDER BY whole-table drain.
        cnt_def, sum_id_def, sum_v_def = con.execute(
            "SELECT COUNT(*)::BIGINT, SUM(id)::BIGINT, SUM(v)::BIGINT FROM mem_5m"
        ).fetchone()
        assert (cnt_def, sum_id_def, sum_v_def) == (n_rows, exp_sum_id, exp_sum_v), (
            f"Default-morsel 5M agg truncated: {(cnt_def, sum_id_def, sum_v_def)}"
        )
        assert tenzza.status(con)["selected_engine"] == "tenzza"

        tail_def = con.execute(
            "SELECT id, v FROM mem_5m WHERE id >= 4999990 ORDER BY id ASC"
        ).fetchall()
        assert tail_def == [(i, i % 97) for i in range(4_999_990, n_rows)], f"Default-morsel tail truncated: {tail_def}"
        assert tenzza.status(con)["selected_engine"] == "tenzza"

        # 2. Explicit small morsel target (5M / 262144 ~= 20 morsels): agg + linear filter/proj + ORDER BY drain.
        con.execute("SET tenzza_morsel_rows = 262144")
        cnt_m, sum_id_m, sum_v_m = con.execute(
            "SELECT COUNT(*)::BIGINT, SUM(id)::BIGINT, SUM(v)::BIGINT FROM mem_5m"
        ).fetchone()
        assert (cnt_m, sum_id_m, sum_v_m) == (n_rows, exp_sum_id, exp_sum_v), (
            f"Explicit-morsel 5M agg truncated: {(cnt_m, sum_id_m, sum_v_m)}"
        )
        assert tenzza.status(con)["selected_engine"] == "tenzza"

        tail_m = con.execute(
            "SELECT id, v FROM mem_5m WHERE id >= 4999990 ORDER BY id ASC"
        ).fetchall()
        assert tail_m == [(i, i % 97) for i in range(4_999_990, n_rows)], f"Explicit-morsel tail truncated: {tail_m}"
        assert tenzza.status(con)["selected_engine"] == "tenzza"

        # Pure linear Scan->Filter->Proj across 20 morsels (no ORDER BY / no AGG).
        lin_tail = sorted(
            con.execute("SELECT id, v FROM mem_5m WHERE id >= 4999990").fetchall()
        )
        assert lin_tail == [(i, i % 97) for i in range(4_999_990, n_rows)], f"Linear multi-morsel truncated: {lin_tail}"
        assert tenzza.status(con)["selected_engine"] == "tenzza"
    finally:
        con.close()

    # 3. Also confirm direct range(5M) under auto mode with explicit small morsel target never truncates.
    con_auto = tenzza.connect(":memory:", mode="auto", device=device, cpu_threads=2)
    try:
        con_auto.execute("SET tenzza_morsel_rows = 262144")
        cnt_r, sum_r = con_auto.execute(
            f"SELECT COUNT(*)::BIGINT, SUM(i)::BIGINT FROM range({n_rows}) t(i)"
        ).fetchone()
        assert (cnt_r, sum_r) == (n_rows, exp_sum_id), f"range(5M) truncated: {(cnt_r, sum_r)}"
    finally:
        con_auto.close()


def test_linear_scan_filter_proj_aqe_overflow_retry_no_data_loss() -> None:
    """P0-2 regression: FlatVarcharOverflowException in linear Scan->Filter->Proj recovers all rows via AqeOverflowRetry."""
    device = _GPU_DEVICE
    assert device is not None
    con = tenzza.connect(":memory:", mode="gpu", device=device, require_native=True, cpu_threads=2)
    try:
        n_rows = 600_000
        con.execute(
            f"CREATE TEMP TABLE ov_t AS SELECT i::INTEGER AS id, '0123456789abcdef'::VARCHAR AS s FROM range({n_rows}) t(i)"
        )
        con.execute(f"SET tenzza_morsel_rows = {n_rows}")

        # 600,000 * (16 * 512) = 4.915 GB > 4 GiB flat VARCHAR limit triggers FlatVarcharOverflowException
        # inside linear Scan->Filter->Proj, which AqeOverflowRetry must recover without losing any rows.
        rows = con.execute(
            "SELECT id, length(repeat(s, 512))::BIGINT AS l FROM ov_t WHERE id >= 0"
        ).fetchall()
        assert len(rows) == n_rows, f"AqeOverflowRetry lost rows: got {len(rows)} != {n_rows}"
        assert rows[0] == (0, 8192) and rows[-1] == (n_rows - 1, 8192), f"Endpoints mismatch: {rows[0]}, {rows[-1]}"
        assert sum(r[1] for r in rows) == n_rows * 8192
        assert tenzza.status(con)["selected_engine"] == "tenzza"
    finally:
        con.close()
# ---------------------------------------------------------------------------
# Slice S-5C: Permanent v2 Runtime Architectural Invariants (U1-U4) &
# Wave 4 Initial 5-Distribution No-Cliff Matrix
# ---------------------------------------------------------------------------


def test_sc07_prepared_statement_bidirectional_rebind(
    arch_runtime_db: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Journey U1 (SC-07): PREPARE -> EXECUTE (Tier2Spec) -> DS=1 (Tier1Base) -> DS=0 (Tier2Spec)."""
    monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)
    device = _GPU_DEVICE
    assert device is not None
    fc_src = arch_runtime_db["fc_src"]
    fc_view = arch_runtime_db["fc_view"]

    sql = (
        "SELECT grp, COUNT(*)::BIGINT AS cnt, SUM(val * 3 + id)::BIGINT AS s_val "
        "FROM fc_tbl WHERE val >= 100 GROUP BY grp ORDER BY grp"
    )
    oracle = duckdb.connect(str(fc_src), read_only=True, config={"threads": "2"})
    try:
        expected = oracle.execute(sql).fetchall()
    finally:
        oracle.close()

    con = tenzza.connect(
        str(fc_view), mode="gpu", device=device, require_native=True, read_only=True, cpu_threads=2
    )
    try:
        con.execute("SET tenzza_profile = true")
        con.execute("SET tenzza_disable_specializations = false")
        con.execute(f"PREPARE q_sc07_rebind AS {sql}")

        # 1. Default Tier2Spec execution
        rows_t2_a = con.execute("EXECUTE q_sc07_rebind").fetchall()
        st_a = tenzza.status(con)
        prof_a = json.loads(con.execute("SELECT tenzza_last_profile_json()").fetchone()[0])
        assert st_a.get("selected_engine") == "tenzza", st_a
        assert int(st_a.get("cpu_fallback_executions", 0)) == 0, st_a
        assert prof_a.get("execution_tier") == "Tier2Spec", prof_a
        _assert_rows_equal(rows_t2_a, expected, "U1_rebind_Tier2Spec_initial")

        # 2. Switch to DS=1 -> prepared plan MUST rebind to Tier1Base with bit-exact parity
        con.execute("SET tenzza_disable_specializations = true")
        rows_t1 = con.execute("EXECUTE q_sc07_rebind").fetchall()
        st_b = tenzza.status(con)
        prof_b = json.loads(con.execute("SELECT tenzza_last_profile_json()").fetchone()[0])
        assert st_b.get("selected_engine") == "tenzza", st_b
        assert int(st_b.get("cpu_fallback_executions", 0)) == 0, st_b
        assert prof_b.get("execution_tier") == "Tier1Base", prof_b
        _assert_rows_equal(rows_t1, expected, "U1_rebind_Tier1Base")

        # 3. Switch back to DS=0 -> prepared plan MUST rebind back to Tier2Spec with bit-exact parity
        con.execute("SET tenzza_disable_specializations = false")
        rows_t2_b = con.execute("EXECUTE q_sc07_rebind").fetchall()
        st_c = tenzza.status(con)
        prof_c = json.loads(con.execute("SELECT tenzza_last_profile_json()").fetchone()[0])
        assert st_c.get("selected_engine") == "tenzza", st_c
        assert int(st_c.get("cpu_fallback_executions", 0)) == 0, st_c
        assert prof_c.get("execution_tier") == "Tier2Spec", prof_c
        _assert_rows_equal(rows_t2_b, expected, "U1_rebind_Tier2Spec_restored")
    finally:
        con.close()


def test_sc07_ds1_clean_subprocess_zero_jit_zero_eviction(
    arch_runtime_db: dict[str, Path],
) -> None:
    """Journey U1 (SC-07): Clean subprocess under TENZZA_DISABLE_SPECIALIZATIONS=1 has 0 JIT, 0 eviction, 0 fallback, 0 HSR."""
    device = _GPU_DEVICE
    assert device is not None
    main_db = arch_runtime_db["main"]
    fc_view = arch_runtime_db["fc_view"]

    code = f"""
import ctypes as ct
import json
from pathlib import Path
import re
import tenzza

root = Path({str(PROJECT_ROOT)!r})
lib_path = next(
    d / name
    for d in (root / "build/engine", root / "engine/build", root / "build")
    for name in ("libtenzza_engine.so", "libtenzza_engine.dylib")
    if (d / name).exists()
)

class _JitStats(ct.Structure):
    _fields_ = [
        ("cache_hits", ct.c_uint64),
        ("cache_misses", ct.c_uint64),
        ("async_enqueued", ct.c_uint64),
        ("compile_succeeded", ct.c_uint64),
        ("compile_failed", ct.c_uint64),
        ("evictions", ct.c_uint64),
        ("resident_modules", ct.c_uint32),
        ("rtc_available", ct.c_uint32),
        ("total_compile_us", ct.c_uint64),
    ]

checks = [
    ({str(fc_view)!r}, [
        ("fc_agg", "SELECT grp, COUNT(*)::BIGINT, SUM(val * 3 + id)::BIGINT FROM fc_tbl WHERE val > 50 GROUP BY grp ORDER BY grp"),
        ("fc_topn", "SELECT id, val FROM fc_tbl WHERE grp < 16 ORDER BY val DESC, id ASC LIMIT 32"),
    ]),
    ({str(main_db)!r}, [
        ("main_str_expr", "SELECT id, len(a), lower(b), split_part(csv_s, ',', 2), (iv * 3 + 7) FROM t WHERE iv >= -10 ORDER BY id"),
    ]),
]

for db_path, queries in checks:
    con = tenzza.connect(db_path, mode="gpu", device={device!r}, require_native=True, read_only=True, cpu_threads=2)
    try:
        ev0 = int(tenzza.storage_stats(con).get("eviction_count", 0))
        for qname, qsql in queries:
            rows = con.execute(qsql).fetchall()
            assert rows, f"{{qname}}: empty result"
            st = tenzza.status(con)
            ev1 = int(tenzza.storage_stats(con).get("eviction_count", 0))
            m = re.search(r"host_scalar_rows=(\\d+)", str(st.get("support_message") or ""))
            hsr = int(m.group(1)) if m else 0
            assert st.get("selected_engine") == "tenzza", f"{{qname}}: {{st}}"
            assert st.get("support_code") == "SUPPORTED", f"{{qname}}: {{st}}"
            assert int(st.get("cpu_fallback_executions", 0)) == 0, f"{{qname}}: {{st}}"
            assert hsr == 0, f"{{qname}}: host_scalar_rows={{hsr}} ({{st}})"
            assert ev1 - ev0 == 0, f"{{qname}}: eviction {{ev0}} -> {{ev1}}"
            ev0 = ev1
    finally:
        con.close()

lib = ct.CDLL(str(lib_path))
lib.tenzza_expr_jit_stats.argtypes = [ct.POINTER(_JitStats)]
lib.tenzza_expr_jit_stats.restype = ct.c_int32
jst = _JitStats()
assert lib.tenzza_expr_jit_stats(ct.byref(jst)) == 0
jit_out = {{
    "compile": int(jst.compile_succeeded) + int(jst.compile_failed),
    "enqueue": int(jst.async_enqueued),
    "reuse": int(jst.cache_hits),
    "resident_modules": int(jst.resident_modules),
}}
assert jit_out["compile"] == 0, jit_out
assert jit_out["enqueue"] == 0, jit_out
assert jit_out["reuse"] == 0, jit_out
assert jit_out["resident_modules"] == 0, jit_out
print("SC07_DS1_CLEAN_AUDIT_OK", json.dumps(jit_out))
"""
    proc = _run_isolated_gpu_snippet(
        code,
        env_overrides={
            "TENZZA_DISABLE_SPECIALIZATIONS": "1",
            "TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR": "1",
        },
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert "SC07_DS1_CLEAN_AUDIT_OK" in proc.stdout


def test_sc17_disable_rule_prepared_rebind_and_wave2_whitebox_explain(
    arch_runtime_db: dict[str, Path],
) -> None:
    """Journey U2 (SC-17): SET tenzza_disable_rule triggers prepared rebind & physical EXPLAIN emits Wave 2 fields."""
    device = _GPU_DEVICE
    assert device is not None
    main_db = arch_runtime_db["main"]
    fc_view = arch_runtime_db["fc_view"]

    rule_sql = (
        "SELECT id, len(a), substr(b, 1, 3), split_part(csv_s, ',', 2), md5_number_lower(a) "
        "FROM t WHERE iv > 0 ORDER BY id"
    )
    oracle = duckdb.connect(str(main_db), read_only=True, config={"threads": "2"})
    try:
        expected = oracle.execute(rule_sql).fetchall()
    finally:
        oracle.close()

    con = tenzza.connect(
        str(main_db), mode="gpu", device=device, require_native=True, read_only=True, cpu_threads=2
    )
    try:
        con.execute("SET tenzza_profile = true")
        con.execute("SET tenzza_disable_rule = ''")
        con.execute(f"PREPARE q_sc17_rule AS {rule_sql}")

        r0 = con.execute("EXECUTE q_sc17_rule").fetchall()
        p0 = json.loads(con.execute("SELECT tenzza_last_profile_json()").fetchone()[0])
        assert p0.get("disabled_rules") == [], p0
        _assert_rows_equal(r0, expected, "U2_rule_default")

        # Setting tenzza_disable_rule MUST rebind the prepared plan cleanly
        con.execute("SET tenzza_disable_rule = 'InlineLogicalCse'")
        r1 = con.execute("EXECUTE q_sc17_rule").fetchall()
        p1 = json.loads(con.execute("SELECT tenzza_last_profile_json()").fetchone()[0])
        assert "InlineLogicalCse" in p1.get("disabled_rules", []), p1
        _assert_rows_equal(r1, expected, "U2_rule_disabled_rebind")

        # Resetting tenzza_disable_rule = '' MUST rebind back cleanly
        con.execute("SET tenzza_disable_rule = ''")
        r2 = con.execute("EXECUTE q_sc17_rule").fetchall()
        p2 = json.loads(con.execute("SELECT tenzza_last_profile_json()").fetchone()[0])
        assert p2.get("disabled_rules") == [], p2
        _assert_rows_equal(r2, expected, "U2_rule_reset_rebind")
    finally:
        con.close()

    # White-box physical EXPLAIN emits Wave 2 Shape-vs-Distribution & unified cost breakdown
    con_fc = tenzza.connect(
        str(fc_view), mode="gpu", device=device, require_native=True, read_only=True, cpu_threads=2
    )
    try:
        con_fc.execute("SET explain_output = 'all'")
        exp_rows = con_fc.execute(
            "EXPLAIN (FORMAT JSON) SELECT grp, COUNT(*)::BIGINT, SUM(val)::BIGINT "
            "FROM fc_tbl GROUP BY grp"
        ).fetchall()
        phys_rows = [str(val) for key, val in exp_rows if key == "physical_plan"]
        assert phys_rows, f"Expected physical_plan row in EXPLAIN: {exp_rows}"
        phys_text = "\n".join(phys_rows)
        for field in (
            "execution_tier",
            "planning_us",
            "physical_strategies",
            "shape_encoding_policy",
            "distribution_policy",
            "unified_cost_selected_ms",
        ):
            assert field in phys_text, f"Missing Wave 2 white-box field {field!r} in EXPLAIN:\n{phys_text}"
    finally:
        con_fc.close()


def test_sc06_planner_forced_aot_variants_and_tier1_fail_closed(
    arch_runtime_db: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Journey U3 (SC-06): Forced expr.tiny_alu runs natively; retired sort.tiny_alu_topn & DS=1 fail closed."""
    device = _GPU_DEVICE
    assert device is not None
    fc_src = arch_runtime_db["fc_src"]
    fc_view = arch_runtime_db["fc_view"]

    sql_tiny_alu = (
        "SELECT id, (val * 3 + 7)::BIGINT AS x "
        "FROM fc_tbl WHERE val > 100 AND grp < 8 ORDER BY id LIMIT 64"
    )
    sql_tiny_topn = (
        "SELECT id, val "
        "FROM fc_tbl WHERE grp < 16 ORDER BY val DESC, id ASC LIMIT 32"
    )

    oracle = duckdb.connect(str(fc_src), read_only=True, config={"threads": "2"})
    try:
        exp_alu = oracle.execute(sql_tiny_alu).fetchall()
    finally:
        oracle.close()

    monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)
    con = tenzza.connect(
        str(fc_view), mode="gpu", device=device, require_native=True, read_only=True, cpu_threads=2
    )
    try:
        con.execute("SET tenzza_profile = true")
        con.execute("SET tenzza_disable_specializations = false")

        # 1. TENZZA_FORCE_VARIANT=expr.tiny_alu runs natively with exact parity
        monkeypatch.setenv("TENZZA_FORCE_VARIANT", "expr.tiny_alu")
        got_alu = con.execute(sql_tiny_alu).fetchall()
        st_alu = tenzza.status(con)
        assert st_alu.get("selected_engine") == "tenzza", st_alu
        assert int(st_alu.get("cpu_fallback_executions", 0)) == 0, st_alu
        assert st_alu.get("physical_variant") == "expr.tiny_alu", st_alu
        _assert_rows_equal(got_alu, exp_alu, "U3_forced_expr_tiny_alu")

        # 2. Retired TENZZA_FORCE_VARIANT=sort.tiny_alu_topn MUST fail closed with INELIGIBLE_FORCED_VARIANT
        monkeypatch.setenv("TENZZA_FORCE_VARIANT", "sort.tiny_alu_topn")
        with pytest.raises(duckdb.NotImplementedException) as exc_topn:
            con.execute(sql_tiny_topn).fetchall()
        assert "INELIGIBLE_FORCED_VARIANT" in str(exc_topn.value), str(exc_topn.value)

        # 3. Forcing expr.tiny_alu under DS=1 MUST fail closed with INELIGIBLE_FORCED_VARIANT
        monkeypatch.setenv("TENZZA_FORCE_VARIANT", "expr.tiny_alu")
        monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1")
        con.execute("SET tenzza_disable_specializations = true")
        with pytest.raises(duckdb.NotImplementedException) as exc_info:
            con.execute(sql_tiny_alu).fetchall()
        assert "INELIGIBLE_FORCED_VARIANT" in str(exc_info.value), str(exc_info.value)
    finally:
        monkeypatch.delenv("TENZZA_FORCE_VARIANT", raising=False)
        monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)
        con.close()


def test_sc05_planning_latency_median_under_300us(
    arch_runtime_db: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Journey U4 (SC-05): Median planning_us < 300 across representative 8-query multi-op suite."""
    monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)
    device = _GPU_DEVICE
    assert device is not None
    fc_src = arch_runtime_db["fc_src"]
    fc_view = arch_runtime_db["fc_view"]

    suite = [
        ("scan_filter", "SELECT id, val FROM fc_tbl WHERE grp = 3 AND val > 500 ORDER BY id LIMIT 64"),
        ("expr_proj", "SELECT id, (val * 3 + id)::BIGINT AS y FROM fc_tbl WHERE grp = 5 ORDER BY id LIMIT 64"),
        ("ungrouped_agg", "SELECT COUNT(*)::BIGINT, SUM(val)::BIGINT, AVG(score) FROM fc_tbl"),
        ("grouped_agg", "SELECT grp, COUNT(*)::BIGINT, SUM(val)::BIGINT, MAX(score) FROM fc_tbl GROUP BY grp ORDER BY grp"),
        (
            "join_agg",
            "SELECT a.grp, COUNT(*)::BIGINT, SUM(a.val + b.max_v)::BIGINT "
            "FROM fc_tbl a "
            "JOIN (SELECT grp, MAX(val) AS max_v FROM fc_tbl GROUP BY grp) b ON a.grp = b.grp "
            "GROUP BY a.grp ORDER BY a.grp",
        ),
        (
            "window_rn",
            "SELECT id, grp, ROW_NUMBER() OVER (PARTITION BY grp ORDER BY val DESC, id ASC) AS rn "
            "FROM fc_tbl WHERE grp < 4 ORDER BY grp, rn LIMIT 64",
        ),
        ("topn_sort", "SELECT id, val, score FROM fc_tbl WHERE grp < 12 ORDER BY val DESC, id ASC LIMIT 50"),
        ("distinct_filter", "SELECT DISTINCT grp FROM fc_tbl WHERE val > 1000 ORDER BY grp"),
    ]

    oracle = duckdb.connect(str(fc_src), read_only=True, config={"threads": "2"})
    try:
        expected_map = {name: oracle.execute(sql).fetchall() for name, sql in suite}
    finally:
        oracle.close()

    con = tenzza.connect(
        str(fc_view), mode="gpu", device=device, require_native=True, read_only=True, cpu_threads=2
    )
    try:
        con.execute("SET tenzza_profile = true")
        con.execute("SET tenzza_disable_specializations = false")
        # Warm catalog/resident store once before measuring steady-state planning_us
        con.execute("SELECT COUNT(*)::BIGINT FROM fc_tbl").fetchall()

        planning_us_samples: list[int] = []
        for name, sql in suite:
            actual = con.execute(sql).fetchall()
            st = tenzza.status(con)
            prof = json.loads(con.execute("SELECT tenzza_last_profile_json()").fetchone()[0])
            assert st.get("selected_engine") == "tenzza", f"{name}: {st}"
            assert int(st.get("cpu_fallback_executions", 0)) == 0, f"{name}: {st}"
            _assert_rows_equal(actual, expected_map[name], f"SC05_{name}")
            plan_us = int(prof.get("planning_us", 0))
            assert plan_us > 0, f"{name}: expected positive planning_us in profile: {prof}"
            planning_us_samples.append(plan_us)

        median_us = statistics.median(planning_us_samples)
        assert median_us < 300.0, (
            f"SC-05 planning latency regression: median={median_us:.1f}us >= 300us "
            f"(samples={dict(zip([n for n, _ in suite], planning_us_samples))})"
        )
    finally:
        con.close()


def test_wave4_five_distribution_no_cliff_matrix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Wave 4 Initial 5-Distribution No-Cliff Matrix: 3-way exact parity + DS=0 <= 1.15 * DS=1 (5 ms floor)."""
    monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)
    device = _GPU_DEVICE
    assert device is not None
    db_path = tmp_path / "wave4_five_dist.duckdb"

    init_con = duckdb.connect(str(db_path), config={"threads": "4"})
    try:
        init_con.execute(
            """
            CREATE TABLE w4_dist AS
            SELECT
                i::INTEGER AS id,
                (i % 10)::INTEGER AS k_tiny,
                (i % 10000)::INTEGER AS k_med,
                (i % 500000)::INTEGER AS k_high,
                LEAST(
                    50000,
                    GREATEST(
                        1,
                        FLOOR(POWER(((((i * 2654435761::BIGINT) & 1048575) + 0.5) / 1048576.0), -1.25))
                    )
                )::INTEGER AS k_zipf,
                (i % 1000)::INTEGER AS sel_col,
                ((i * 13) % 10000)::BIGINT AS val,
                ((i % 500) * 0.5)::DOUBLE AS amt
            FROM range(0, 600000) t(i);
            CHECKPOINT;
            """
        )
        zipf_ndv, zipf_max = init_con.execute(
            "SELECT COUNT(*), MAX(c) FROM (SELECT k_zipf, COUNT(*) AS c FROM w4_dist GROUP BY k_zipf)"
        ).fetchone()
        assert zipf_ndv >= 200 and zipf_max >= 200000, (
            f"Expected heavy Zipf s~1.8 skew (hot key >= 200K, tail >= 200 keys), got ndv={zipf_ndv}, max={zipf_max}"
        )
    finally:
        init_con.close()

    # Same grouped-aggregation shape across 5 distinct distributions; outer summary
    # checks exact parity over ALL groups (up to 500K) while keeping GPU timing free of
    # Python 500K-tuple marshalling noise.
    def _agg_shape(key_col: str, where_clause: str = "") -> str:
        where_sql = f" WHERE {where_clause}" if where_clause else ""
        return (
            f"SELECT COUNT(*)::BIGINT AS n_groups, SUM(cnt)::BIGINT AS total_rows, "
            f"SUM(s_val)::BIGINT AS total_val, ROUND(SUM(a_amt), 2) AS sum_avg_amt "
            f"FROM ("
            f"  SELECT {key_col} AS k, COUNT(*)::BIGINT AS cnt, SUM(val)::BIGINT AS s_val, AVG(amt) AS a_amt "
            f"  FROM w4_dist{where_sql} GROUP BY {key_col}"
            f") g"
        )

    distributions = [
        ("1_tiny_ndv_10", _agg_shape("k_tiny")),
        ("2_med_ndv_10k", _agg_shape("k_med")),
        ("3_high_ndv_500k", _agg_shape("k_high")),
        ("4_heavy_zipf_s18", _agg_shape("k_zipf")),
        ("5a_sel_0_1pct", _agg_shape("k_med", "sel_col = 0")),
        ("5b_sel_99pct", _agg_shape("k_med", "sel_col >= 10")),
    ]

    oracle = duckdb.connect(str(db_path), read_only=True, config={"threads": "2"})
    try:
        refs = {label: oracle.execute(sql).fetchall() for label, sql in distributions}
    finally:
        oracle.close()

    # Sanity-check that the 5 distributions actually span expected cardinalities/selectivities.
    assert refs["1_tiny_ndv_10"][0][0] == 10
    assert refs["2_med_ndv_10k"][0][0] == 10000
    assert refs["3_high_ndv_500k"][0][0] == 500000
    assert refs["5a_sel_0_1pct"][0][1] == 600
    assert refs["5b_sel_99pct"][0][1] == 594000

    con = tenzza.connect(
        str(db_path), mode="gpu", device=device, require_native=True, read_only=True, cpu_threads=2
    )
    try:
        # Short GPU clock-warmup query before timing (WSL2 WDDM P8 -> P0 ramp)
        con.execute("SET tenzza_disable_specializations = false")
        for _ in range(3):
            con.execute("SELECT COUNT(*)::BIGINT, SUM(val)::BIGINT FROM w4_dist").fetchall()

        timings: list[str] = []
        for label, sql in distributions:
            ref = refs[label]

            # Warm both modes once (loads resident store + populates AQE cache cleanly)
            con.execute("SET tenzza_disable_specializations = false")
            r0 = con.execute(sql).fetchall()
            st0 = tenzza.status(con)
            assert st0.get("selected_engine") == "tenzza", f"[{label}] DS=0 engine: {st0}"
            assert int(st0.get("cpu_fallback_executions", 0)) == 0, f"[{label}] DS=0 fallback: {st0}"

            con.execute("SET tenzza_disable_specializations = true")
            r1 = con.execute(sql).fetchall()
            st1 = tenzza.status(con)
            assert st1.get("selected_engine") == "tenzza", f"[{label}] DS=1 engine: {st1}"
            assert int(st1.get("cpu_fallback_executions", 0)) == 0, f"[{label}] DS=1 fallback: {st1}"

            # Interleaved 3 hot runs per mode to cancel WDDM clock/thermal jitter
            best_ds0_ms = float("inf")
            best_ds1_ms = float("inf")
            for idx in range(3):
                order = (False, True) if (idx % 2 == 0) else (True, False)
                for disable_spec in order:
                    con.execute(
                        f"SET tenzza_disable_specializations = {'true' if disable_spec else 'false'}"
                    )
                    t0 = time.perf_counter()
                    rows = con.execute(sql).fetchall()
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    if disable_spec:
                        r1 = rows
                        st1 = tenzza.status(con)
                        if dt_ms < best_ds1_ms:
                            best_ds1_ms = dt_ms
                    else:
                        r0 = rows
                        st0 = tenzza.status(con)
                        if dt_ms < best_ds0_ms:
                            best_ds0_ms = dt_ms

            assert int(st0.get("cpu_fallback_executions", 0)) == 0, f"[{label}] DS=0 fallback: {st0}"
            assert int(st1.get("cpu_fallback_executions", 0)) == 0, f"[{label}] DS=1 fallback: {st1}"
            _assert_rows_equal(r0, ref, f"[Wave4 {label}] DS0 vs CPU")
            _assert_rows_equal(r1, ref, f"[Wave4 {label}] DS1 vs CPU")
            _assert_rows_equal(r0, r1, f"[Wave4 {label}] DS0 vs DS1")

            ratio = best_ds0_ms / best_ds1_ms if best_ds1_ms > 0.0 else 0.0
            timings.append(f"{label}: DS0={best_ds0_ms:.2f}ms DS1={best_ds1_ms:.2f}ms (ratio={ratio:.3f})")
            if best_ds0_ms - best_ds1_ms > 5.0:
                assert best_ds0_ms <= 1.15 * best_ds1_ms, (
                    f"[Wave4 {label}] No-Cliff violation: DS=0 ({best_ds0_ms:.2f} ms) > "
                    f"1.15 * DS=1 ({best_ds1_ms:.2f} ms); all={timings}"
                )
        print("WAVE4_5DIST_TIMINGS: " + " | ".join(timings))
    finally:
        con.close()


def test_sparse_column_chunked_distinct_preserve_pruned(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression for GatherTablePreservePruned on sparse chunks (ops_agg_partitioned_distinct & chunked_varchar_ops).

    Uses >4M skewed rows with a WHERE-only filter column and sibling decomposable agg column so
    GatherCompactTableSubset / EvalProjectedChunkOnGpu leave unreferenced columns as 0-row
    placeholders before FILTER, non-NULL, and sub-partition gathers in BOTH DS=0 and DS=1.
    """
    device = _GPU_DEVICE
    assert device is not None
    db_path = tmp_path / "sparse_chunked_distinct.duckdb"
    init_con = duckdb.connect(str(db_path), config={"threads": "4"})
    try:
        init_con.execute(
            """
            CREATE TABLE sparse_dist AS
            SELECT
                (CASE WHEN i % 100000 = 0 THEN 1 ELSE 0 END)::INTEGER AS grp,
                (i % 10)::INTEGER AS filt_col,
                (i % 5)::INTEGER AS flag_col,
                (i % 17)::BIGINT AS extra_i,
                (CASE WHEN i % 7 = 0 THEN NULL ELSE 'K_' || (i % 512)::VARCHAR END)::VARCHAR AS s
            FROM range(0, 4150000) t(i);
            CHECKPOINT;
            """
        )
    finally:
        init_con.close()

    queries = [
        (
            "grouped_skewed_distinct_filter_nulls_sparse",
            """
            SELECT grp,
                   COUNT(*)::BIGINT AS cnt,
                   SUM(extra_i)::BIGINT AS s_extra,
                   COUNT(DISTINCT lower(s)) FILTER (WHERE flag_col <> 0)::BIGINT AS cd_s
            FROM sparse_dist
            WHERE filt_col >= 0
            GROUP BY grp
            ORDER BY grp
            """,
        ),
        (
            "ungrouped_chunked_distinct_filter_nulls_sparse",
            """
            SELECT COUNT(*)::BIGINT AS cnt,
                   SUM(extra_i)::BIGINT AS s_extra,
                   COUNT(DISTINCT lower(s)) FILTER (WHERE flag_col = 1)::BIGINT AS cd_s
            FROM sparse_dist
            WHERE filt_col >= 0
            """,
        ),
        (
            "topn_partitioned_distinct_unmasked_below_proj_sparse",
            """
            SELECT UPPER(TRIM(s)) AS s_norm,
                   COUNT(*)::BIGINT AS cnt,
                   COUNT(DISTINCT extra_i)::BIGINT AS d_extra
            FROM sparse_dist
            GROUP BY s_norm
            ORDER BY cnt DESC, s_norm ASC
            LIMIT 10
            """,
        ),
    ]

    oracle = duckdb.connect(str(db_path), read_only=True, config={"threads": "2"})
    try:
        expected_map = {name: oracle.execute(sql).fetchall() for name, sql in queries}
    finally:
        oracle.close()

    for disable_spec in (False, True):
        _configure_mode_env(monkeypatch, disable_spec)
        con_gpu = tenzza.connect(
            str(db_path), mode="gpu", device=device, require_native=True, read_only=True, cpu_threads=2
        )
        try:
            con_gpu.execute(
                f"SET tenzza_disable_specializations = {'true' if disable_spec else 'false'}"
            )
            for name, sql in queries:
                actual = con_gpu.execute(sql).fetchall()
                st = tenzza.status(con_gpu)
                assert st.get("selected_engine") == "tenzza", f"[DS={int(disable_spec)}] {name}: {st}"
                assert int(st.get("cpu_fallback_executions", 0)) == 0, f"[DS={int(disable_spec)}] {name}: {st}"
                assert _extract_host_scalar_rows(st) == 0, f"[DS={int(disable_spec)}] {name}: {st}"
                _assert_rows_equal(actual, expected_map[name], f"[DS={int(disable_spec)}] {name}")
        finally:
            con_gpu.close()


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
def test_equi_plus_non_equi_join_parity_and_null_semantics(
    tmp_path: Path,
    disable_spec: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression for 1-equi + 1..3 non-equi (<, <=, >, >=, <>) INNER/LEFT/RIGHT/FULL/SEMI/ANTI joins.

    Exercises both forward hash-probe and reverse-probe L2-Bloom SEMI/ANTI (builds >> probes),
    verifies exact probe-vs-build operand order, NULL-as-UNKNOWN semantics on equi & non-equi keys,
    and zero Metal Shader Validation / CPU fallback issues in BOTH DS=0 and DS=1.
    """
    _configure_mode_env(monkeypatch, disable_spec)
    device = _GPU_DEVICE
    assert device is not None
    db_path = tmp_path / f"equi_nonequi_ds{int(disable_spec)}.duckdb"

    init_con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        init_con.execute(
            """
            CREATE TABLE j_probe AS
            SELECT
                i::INTEGER AS id,
                (CASE WHEN i % 19 = 0 THEN NULL ELSE (i % 60)::INTEGER END) AS k,
                (CASE WHEN i % 13 = 0 THEN NULL ELSE ((i % 15) - 7)::INTEGER END) AS v,
                (CASE WHEN i % 17 = 0 THEN NULL ELSE ((i % 9) * 1.5 - 4.5)::DOUBLE END) AS dv
            FROM range(0, 400) t(i);

            CREATE TABLE j_build AS
            SELECT
                i::INTEGER AS bid,
                (CASE WHEN i % 23 = 0 THEN NULL ELSE (i % 60)::INTEGER END) AS k,
                (CASE WHEN i % 11 = 0 THEN NULL ELSE ((i % 15) - 7)::INTEGER END) AS v,
                (CASE WHEN i % 29 = 0 THEN NULL ELSE ((i % 9) * 1.5 - 4.5)::DOUBLE END) AS dv
            FROM range(0, 600) t(i);

            -- Large build table (builds > 4 * probes) to trigger reverse-probe L2-Bloom SEMI/ANTI
            CREATE TABLE j_big_build AS
            SELECT
                i::INTEGER AS bid,
                (CASE WHEN i % 31 = 0 THEN NULL ELSE (i % 60)::INTEGER END) AS k,
                (CASE WHEN i % 17 = 0 THEN NULL ELSE ((i % 15) - 7)::INTEGER END) AS v
            FROM range(0, 4000) t(i);
            CHECKPOINT;
            """
        )
    finally:
        init_con.close()

    queries = [
        (
            "inner_lt",
            "SELECT COUNT(*)::BIGINT, COALESCE(SUM(p.id), 0)::BIGINT, COALESCE(SUM(b.bid), 0)::BIGINT "
            "FROM j_probe p INNER JOIN j_build b ON p.k = b.k AND p.v < b.v",
        ),
        (
            "inner_le",
            "SELECT COUNT(*)::BIGINT, COALESCE(SUM(p.id), 0)::BIGINT, COALESCE(SUM(b.bid), 0)::BIGINT "
            "FROM j_probe p INNER JOIN j_build b ON p.k = b.k AND p.v <= b.v",
        ),
        (
            "inner_gt",
            "SELECT COUNT(*)::BIGINT, COALESCE(SUM(p.id), 0)::BIGINT, COALESCE(SUM(b.bid), 0)::BIGINT "
            "FROM j_probe p INNER JOIN j_build b ON p.k = b.k AND p.v > b.v",
        ),
        (
            "inner_ge",
            "SELECT COUNT(*)::BIGINT, COALESCE(SUM(p.id), 0)::BIGINT, COALESCE(SUM(b.bid), 0)::BIGINT "
            "FROM j_probe p INNER JOIN j_build b ON p.k = b.k AND p.v >= b.v",
        ),
        (
            "inner_neq",
            "SELECT COUNT(*)::BIGINT, COALESCE(SUM(p.id), 0)::BIGINT, COALESCE(SUM(b.bid), 0)::BIGINT "
            "FROM j_probe p INNER JOIN j_build b ON p.k = b.k AND p.v <> b.v",
        ),
        (
            "inner_multi_nonequi_mixed_types",
            "SELECT COUNT(*)::BIGINT, COALESCE(SUM(p.id), 0)::BIGINT, COALESCE(SUM(b.bid), 0)::BIGINT "
            "FROM j_probe p INNER JOIN j_build b ON p.k = b.k AND p.v < b.v AND p.dv >= b.dv AND p.id <> b.bid",
        ),
        (
            "left_lt_nulls",
            "SELECT COUNT(*)::BIGINT, COALESCE(SUM(p.id), 0)::BIGINT, COUNT(b.bid)::BIGINT "
            "FROM j_probe p LEFT JOIN j_build b ON p.k = b.k AND p.v < b.v",
        ),
        (
            "right_gt_nulls",
            "SELECT COUNT(*)::BIGINT, COUNT(p.id)::BIGINT, COALESCE(SUM(b.bid), 0)::BIGINT "
            "FROM j_probe p RIGHT JOIN j_build b ON p.k = b.k AND p.v > b.v",
        ),
        (
            "full_neq_nulls",
            "SELECT COUNT(*)::BIGINT, COUNT(p.id)::BIGINT, COUNT(b.bid)::BIGINT "
            "FROM j_probe p FULL OUTER JOIN j_build b ON p.k = b.k AND p.v <> b.v",
        ),
        (
            "semi_fwd_lt",
            "SELECT p.id FROM j_probe p "
            "WHERE EXISTS (SELECT 1 FROM j_build b WHERE b.k = p.k AND p.v < b.v) ORDER BY p.id",
        ),
        (
            "semi_fwd_gt",
            "SELECT p.id FROM j_probe p "
            "WHERE EXISTS (SELECT 1 FROM j_build b WHERE b.k = p.k AND p.v > b.v) ORDER BY p.id",
        ),
        (
            "anti_fwd_neq",
            "SELECT p.id FROM j_probe p "
            "WHERE NOT EXISTS (SELECT 1 FROM j_build b WHERE b.k = p.k AND b.v <> p.v) ORDER BY p.id",
        ),
        (
            "semi_rev_bloom_neq_q21_shape",
            "SELECT p.id FROM j_probe p "
            "WHERE EXISTS (SELECT 1 FROM j_big_build b WHERE b.k = p.k AND b.v <> p.v) ORDER BY p.id",
        ),
        (
            "anti_rev_bloom_lt_q21_shape",
            "SELECT p.id FROM j_probe p "
            "WHERE NOT EXISTS (SELECT 1 FROM j_big_build b WHERE b.k = p.k AND p.v < b.v) ORDER BY p.id",
        ),
        (
            "anti_rev_bloom_gt_nulls",
            "SELECT p.id FROM j_probe p "
            "WHERE NOT EXISTS (SELECT 1 FROM j_big_build b WHERE b.k = p.k AND p.v > b.v) ORDER BY p.id",
        ),
    ]

    oracle = duckdb.connect(str(db_path), read_only=True, config={"threads": "2"})
    try:
        expected_map = {name: oracle.execute(sql).fetchall() for name, sql in queries}
    finally:
        oracle.close()

    con_gpu = tenzza.connect(
        str(db_path), mode="gpu", device=device, require_native=True, read_only=True, cpu_threads=2
    )
    try:
        con_gpu.execute(
            f"SET tenzza_disable_specializations = {'true' if disable_spec else 'false'}"
        )
        for name, sql in queries:
            actual = con_gpu.execute(sql).fetchall()
            st = tenzza.status(con_gpu)
            assert st.get("selected_engine") == "tenzza", f"[DS={int(disable_spec)}] {name}: {st}"
            assert int(st.get("cpu_fallback_executions", 0)) == 0, f"[DS={int(disable_spec)}] {name}: {st}"
            assert _extract_host_scalar_rows(st) == 0, f"[DS={int(disable_spec)}] {name}: {st}"
            _assert_rows_equal(actual, expected_map[name], f"[DS={int(disable_spec)}] {name}")
    finally:
        con_gpu.close()


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
def test_outer_join_window_over_vnative_indexed_null_sentinel(
    tmp_path: Path,
    disable_spec: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression for P0-1: Metal ColReader::resolveRow OOB segfault on IndexedStoreRef -1 NULL sentinel.

    Creates both a persistent DuckDB resident-store VARCHAR_NATIVE_REF table (`r` joined with `l`)
    and a persistent `.tzdb` VARCHAR_NATIVE_REF table (`r_tz` self-outer-joined), runs LEFT JOIN
    and FULL OUTER JOIN into ROW_NUMBER / FIRST_VALUE / COUNT window functions over unmatched
    NULL-sentinel rows, and asserts exact DuckDB parity with zero CPU fallbacks or host-scalar rows
    in BOTH DS=0 and DS=1.
    """
    _configure_mode_env(monkeypatch, disable_spec)
    device = _GPU_DEVICE
    assert device is not None

    # 1. Persistent DuckDB DB with two tables: l (left) and r (resident compressed VARCHAR_NATIVE_REF)
    db_path = tmp_path / f"outer_join_win_vnative_ds{int(disable_spec)}.duckdb"
    init_con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        init_con.execute(
            """
            CREATE TABLE r AS
            SELECT
                i::INTEGER AS id,
                CASE
                    WHEN i % 11 = 0 THEN NULL
                    ELSE 'val_' || CAST((i % 37) AS VARCHAR) || '_tag'
                END AS s
            FROM range(0, 4096) t(i);

            CREATE TABLE l AS
            SELECT
                i::INTEGER AS id,
                (i % 13)::INTEGER AS grp,
                CASE
                    WHEN i % 3 = 0 THEN (i + 50000)::INTEGER   -- unmatched in r -> -1 sentinel
                    WHEN i % 17 = 0 THEN NULL                  -- NULL join key -> -1 sentinel
                    ELSE (i * 2)::INTEGER                      -- matches even ids in r
                END AS rk
            FROM range(0, 400) t(i);
            CHECKPOINT;
            """
        )
    finally:
        init_con.close()

    # 2. Companion .tzdb table guaranteeing TENZZA_STORAGE_VARCHAR_NATIVE_REF on both CUDA and Metal
    tz_src_db = tmp_path / f"outer_join_win_tz_src_ds{int(disable_spec)}.duckdb"
    tz_view_db = tmp_path / f"outer_join_win_tz_view_ds{int(disable_spec)}.duckdb"
    tz_file = tz_view_db.with_suffix(".tzdb")
    con_src = duckdb.connect(str(tz_src_db), config={"threads": "2"})
    try:
        con_src.execute(
            """
            CREATE TABLE r_tz AS
            SELECT
                i::INTEGER AS id,
                (i % 9)::INTEGER AS grp,
                CASE
                    WHEN i % 3 = 0 THEN (i + 20000)::INTEGER
                    WHEN i % 19 = 0 THEN NULL
                    ELSE (i % 500)::INTEGER
                END AS rk,
                CASE
                    WHEN i % 13 = 0 THEN NULL
                    ELSE 'tz_str_' || CAST((i % 29) AS VARCHAR)
                END AS s
            FROM range(0, 4096) t(i);
            CHECKPOINT;
            """
        )
    finally:
        con_src.close()

    con_sh = duckdb.connect(str(tz_view_db), config={"threads": "2"})
    try:
        con_sh.execute(
            "CREATE TABLE r_tz (id INTEGER, grp INTEGER, rk INTEGER, s VARCHAR)"
        )
        con_sh.execute("CHECKPOINT")
    finally:
        con_sh.close()

    con_exp = tenzza.connect(str(tz_src_db), mode="auto", device=device, read_only=True, cpu_threads=2)
    try:
        con_exp.execute(
            f"COPY (SELECT * FROM r_tz) TO '{tz_file}' (FORMAT tenzza, RG_SIZE 1024)"
        )
    finally:
        con_exp.close()

    lr_queries = [
        (
            "left_join_win_vnative",
            """
            SELECT
                l.id,
                r.s,
                ROW_NUMBER() OVER (PARTITION BY r.s ORDER BY l.id) AS rn,
                FIRST_VALUE(r.s) OVER (PARTITION BY l.grp ORDER BY l.id) AS fv,
                COUNT(r.s) OVER (PARTITION BY l.grp ORDER BY l.id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS cnt_s
            FROM l
            LEFT JOIN r ON l.rk = r.id
            ORDER BY l.id
            """,
        ),
        (
            "full_outer_join_win_vnative",
            """
            SELECT
                COALESCE(l.id, -1000000 - r.id) AS sort_k,
                r.s,
                ROW_NUMBER() OVER (PARTITION BY r.s ORDER BY l.id NULLS LAST, r.id NULLS LAST) AS rn,
                FIRST_VALUE(r.s) OVER (PARTITION BY COALESCE(l.grp, -1) ORDER BY l.id NULLS LAST, r.id NULLS LAST) AS fv,
                COUNT(r.s) OVER (PARTITION BY COALESCE(l.grp, -1)) AS cnt_s
            FROM l
            FULL OUTER JOIN (SELECT id, s FROM r WHERE id < 320) r ON l.rk = r.id
            ORDER BY sort_k
            """,
        ),
    ]

    tz_queries = [
        (
            "tzdb_left_join_win_vnative",
            """
            SELECT
                a.id,
                b.s,
                ROW_NUMBER() OVER (PARTITION BY a.grp ORDER BY a.id) AS rn,
                FIRST_VALUE(b.s) OVER (PARTITION BY a.grp ORDER BY a.id) AS fv_grp,
                FIRST_VALUE(b.s IGNORE NULLS) OVER (PARTITION BY b.s ORDER BY a.id) AS fv_bs_ign,
                FIRST_VALUE(b.s IGNORE NULLS) OVER (PARTITION BY a.grp ORDER BY a.id) AS fv_grp_ign,
                COUNT(b.s) OVER (PARTITION BY a.grp ORDER BY a.id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS cnt_grp,
                COUNT(b.s) OVER (PARTITION BY b.s ORDER BY a.id) AS cnt_bs,
                MIN(b.s) OVER (PARTITION BY a.grp) AS min_s,
                MAX(b.s) OVER (PARTITION BY b.s) AS max_bs,
                LAG(b.s, 1) OVER (PARTITION BY a.grp ORDER BY a.id) AS lag_s
            FROM (SELECT id, grp, rk FROM r_tz WHERE id < 350) a
            LEFT JOIN r_tz b ON a.rk = b.id
            ORDER BY a.id
            """,
        ),
        (
            "tzdb_full_outer_join_win_vnative",
            """
            SELECT
                COALESCE(a.id, -1000000 - b.id) AS sort_k,
                b.s,
                ROW_NUMBER() OVER (PARTITION BY COALESCE(a.grp, -1) ORDER BY a.id NULLS LAST, b.id NULLS LAST) AS rn,
                FIRST_VALUE(b.s) OVER (PARTITION BY COALESCE(a.grp, -1) ORDER BY a.id NULLS LAST, b.id NULLS LAST) AS fv_grp,
                FIRST_VALUE(b.s IGNORE NULLS) OVER (PARTITION BY b.s ORDER BY a.id NULLS LAST, b.id NULLS LAST) AS fv_bs_ign,
                COUNT(b.s) OVER (PARTITION BY COALESCE(a.grp, -1)) AS cnt_grp,
                COUNT(b.s) OVER (PARTITION BY b.s) AS cnt_bs
            FROM (SELECT id, grp, rk FROM r_tz WHERE id < 250) a
            FULL OUTER JOIN (SELECT id, s FROM r_tz WHERE id < 300) b ON a.rk = b.id
            ORDER BY sort_k
            """,
        ),
        (
            "tzdb_left_join_row_number_part_vnative",
            """
            SELECT
                a.id,
                ROW_NUMBER() OVER (PARTITION BY b.s ORDER BY a.id) AS rn,
                FIRST_VALUE(b.s) OVER (PARTITION BY b.s ORDER BY a.id) AS fv_bs
            FROM (SELECT id, rk FROM r_tz WHERE id < 350) a
            LEFT JOIN r_tz b ON a.rk = b.id
            ORDER BY a.id
            """,
        ),
        (
            "tzdb_direct_scan_row_number_part_vnative",
            """
            SELECT id, ROW_NUMBER() OVER (PARTITION BY s ORDER BY id) AS rn
            FROM r_tz
            ORDER BY id
            """,
        ),
        (
            "tzdb_direct_scan_first_value_part_fixed_comp",
            """
            SELECT id, FIRST_VALUE(s) OVER (PARTITION BY grp ORDER BY id) AS fv
            FROM r_tz
            ORDER BY id
            """,
        ),
        (
            "tzdb_qualify_topk_part_vnative",
            """
            SELECT id, s
            FROM r_tz
            QUALIFY ROW_NUMBER() OVER (PARTITION BY s ORDER BY id) <= 2
            ORDER BY id
            """,
        ),
    ]

    for ref_path, gpu_path, qlist in (
        (db_path, db_path, lr_queries),
        (tz_src_db, tz_view_db, tz_queries),
    ):
        oracle = duckdb.connect(str(ref_path), read_only=True, config={"threads": "2"})
        try:
            expected_map = {name: oracle.execute(sql).fetchall() for name, sql in qlist}
        finally:
            oracle.close()

        con_gpu = tenzza.connect(
            str(gpu_path), mode="gpu", device=device, require_native=True, read_only=True, cpu_threads=2
        )
        try:
            con_gpu.execute(
                f"SET tenzza_disable_specializations = {'true' if disable_spec else 'false'}"
            )
            for name, sql in qlist:
                actual = con_gpu.execute(sql).fetchall()
                st = tenzza.status(con_gpu)
                assert st.get("selected_engine") == "tenzza", f"[DS={int(disable_spec)}] {name}: {st}"
                assert int(st.get("cpu_fallback_executions", 0)) == 0, f"[DS={int(disable_spec)}] {name}: {st}"
                assert _extract_host_scalar_rows(st) == 0, f"[DS={int(disable_spec)}] {name}: {st}"
                _assert_rows_equal(actual, expected_map[name], f"[DS={int(disable_spec)}] {name}")
        finally:
            con_gpu.close()


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
def test_fused_lower_upper_contains_prefix_suffix_and_kelvin_ilike(
    tmp_path: Path,
    disable_spec: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression for P0-2: Metal evalChainBool slice_mode dispatch (CONTAINS/PREFIX/SUFFIX) + Kelvin ILIKE.

    Verifies CONTAINS/PREFIX/SUFFIX over LOWER(s)/UPPER(s), literal '%' and '_' inside CONTAINS,
    and s ILIKE '%\u212a%' (Kelvin sign U+212A folding to 'k') with NULLs and mixed ASCII/Unicode
    strings across both flat and dict-pushdown tables in BOTH DS=0 and DS=1.
    """
    _configure_mode_env(monkeypatch, disable_spec)
    device = _GPU_DEVICE
    assert device is not None
    db_path = tmp_path / f"fused_str_slice_mode_ds{int(disable_spec)}.duckdb"

    base_rows = [
        (0, None), (1, ""), (2, "Hello World"), (3, "HELLO_WORLD"), (4, "prefix_HELLO_suffix"),
        (5, "say hello to the WORLD!"), (6, "100% legit"), (7, "no_percent_here"),
        (8, "plain text without symbols"), (9, "hello k world"), (10, "hello K world"),
        (11, "hello \u212a world"), (12, "Caf\u00e9 WORLD"), (13, "\u00dcber_test%"), (14, "hello"),
        (15, "world"), (16, "  Hello World  "), (17, "a_b"), (18, "axb"), (19, "%"),
    ]
    # Also populate a 512-row ASCII-only dict-friendly table so Metal O(|dict|) fused chain path executes.
    ascii_seed = [
        None, "", "Hello World", "HELLO_WORLD", "100% legit", "say hello to the WORLD!",
        "hello k world", "hello K world", "plain text", "  Hello World  ", "world", "hello",
    ]

    init_con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        init_con.execute("CREATE TABLE s_mix (id INTEGER, s VARCHAR)")
        init_con.executemany("INSERT INTO s_mix VALUES (?, ?)", base_rows)
        init_con.execute("CREATE TABLE s_ascii (id INTEGER, s VARCHAR)")
        init_con.executemany("INSERT INTO s_ascii VALUES (?, ?)", [(i, ascii_seed[i % len(ascii_seed)]) for i in range(512)])
        init_con.execute("CHECKPOINT")
    finally:
        init_con.close()

    queries = [
        ("mix_contains_prefix_suffix_pct_underscore",
         "SELECT id, CONTAINS(LOWER(s), 'world') AS c_world, PREFIX(LOWER(s), 'hello') AS p_hello, "
         "SUFFIX(LOWER(s), 'world') AS s_world, CONTAINS(LOWER(s), '%') AS c_pct, CONTAINS(UPPER(s), '_') AS c_und, "
         "PREFIX(UPPER(s), 'HELLO') AS pu_hello, SUFFIX(UPPER(s), 'WORLD') AS su_world, "
         "CONTAINS(LOWER(TRIM(s)), 'world') AS ct_world, s ILIKE '%\u212a%' AS ilike_kelvin FROM s_mix ORDER BY id"),
        ("ascii_contains_prefix_suffix_pct_underscore",
         "SELECT id, CONTAINS(LOWER(s), 'world') AS c_world, PREFIX(LOWER(s), 'hello') AS p_hello, "
         "SUFFIX(LOWER(s), 'world') AS s_world, CONTAINS(LOWER(s), '%') AS c_pct, CONTAINS(UPPER(s), '_') AS c_und, "
         "CONTAINS(LOWER(s), '') AS c_empty, PREFIX(LOWER(s), '') AS p_empty, SUFFIX(LOWER(s), '') AS s_empty, "
         "s ILIKE '%world%' AS ilike_world FROM s_ascii WHERE id < 32 ORDER BY id"),
        ("ascii_filter_contains_pct_and_suffix",
         "SELECT COUNT(*)::BIGINT, COALESCE(SUM(id), 0)::BIGINT FROM s_ascii "
         "WHERE CONTAINS(LOWER(s), '%') OR SUFFIX(LOWER(s), 'world') OR PREFIX(LOWER(s), 'hello')"),
        ("mix_filter_kelvin", "SELECT id FROM s_mix WHERE s ILIKE '%\u212a%' ORDER BY id"),
    ]

    oracle = duckdb.connect(str(db_path), read_only=True, config={"threads": "2"})
    try:
        expected_map = {name: oracle.execute(sql).fetchall() for name, sql in queries}
    finally:
        oracle.close()

    con_gpu = tenzza.connect(str(db_path), mode="gpu", device=device, require_native=True, read_only=True, cpu_threads=2)
    try:
        con_gpu.execute(f"SET tenzza_disable_specializations = {'true' if disable_spec else 'false'}")
        for name, sql in queries:
            actual = con_gpu.execute(sql).fetchall()
            st = tenzza.status(con_gpu)
            assert st.get("selected_engine") == "tenzza", f"[DS={int(disable_spec)}] {name}: {st}"
            assert int(st.get("cpu_fallback_executions", 0)) == 0, f"[DS={int(disable_spec)}] {name}: {st}"
            assert _extract_host_scalar_rows(st) == 0, f"[DS={int(disable_spec)}] {name}: {st}"
            _assert_rows_equal(actual, expected_map[name], f"[DS={int(disable_spec)}] {name}")
    finally:
        con_gpu.close()


def test_law4_six_layer_attribution_locked_status_and_aqe_triggers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Law 4: locked 26-col status, all-4-surface attribution, 0 phantom join triggers, & AQE direction."""
    device = _GPU_DEVICE
    assert device is not None
    monkeypatch.setenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", "1")
    monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)
    setup_sql = (
        "CREATE TEMP TABLE law4_t AS SELECT i::INTEGER AS id, (i % 16)::TINYINT AS tiny_k, "
        "(i * 3 + 7)::BIGINT AS val, ('str_' || (i % 1000)::VARCHAR) AS s FROM range(100000) t(i); "
        "CREATE TEMP TABLE dim_t AS SELECT i::TINYINT AS dk, (i * 10 + 1)::BIGINT AS dv FROM range(16) t(i)"
    )
    sql_a1 = "SELECT tiny_k, SUM(val)::BIGINT AS sv FROM law4_t WHERE val > 0 GROUP BY tiny_k"
    sql_topn = "SELECT tiny_k, SUM(val)::BIGINT AS sv FROM law4_t WHERE val > 0 GROUP BY tiny_k ORDER BY sv DESC, tiny_k ASC LIMIT 5"
    sql_scan = "SELECT id, (val * 2 + 5)::BIGINT AS x FROM law4_t WHERE val > 100 LIMIT 16"
    sql_join = "SELECT t.tiny_k, SUM(t.val + d.dv)::BIGINT AS sv FROM law4_t t JOIN dim_t d ON t.tiny_k = d.dk GROUP BY t.tiny_k"
    sql_mad = "SELECT LOWER(s) AS ls, MAD(val) AS m FROM law4_t GROUP BY LOWER(s) ORDER BY ls LIMIT 8"

    oracle = duckdb.connect(":memory:", config={"threads": "2"})
    try:
        oracle.execute(setup_sql)
        exp_a1 = sorted(oracle.execute(sql_a1).fetchall())
        exp_topn = oracle.execute(sql_topn).fetchall()
        exp_join = sorted(oracle.execute(sql_join).fetchall())
        exp_mad = oracle.execute(sql_mad).fetchall()
    finally:
        oracle.close()

    def _find_plan_op(node: dict[str, Any], target_op: str) -> dict[str, Any] | None:
        if node.get("op") == target_op:
            return node
        for ch in node.get("children") or []:
            found = _find_plan_op(ch, target_op)
            if found is not None:
                return found
        return None

    def _extract_gpu_extra(phys_json: str) -> dict[str, Any]:
        def _walk(obj: Any) -> dict[str, Any] | None:
            if isinstance(obj, list):
                for it in obj:
                    got = _walk(it)
                    if got is not None:
                        return got
            elif isinstance(obj, dict):
                if "TENZZA_GPU_FRAGMENT" in str(obj.get("name", "")) and isinstance(obj.get("extra_info"), dict):
                    return obj["extra_info"]
                return _walk(obj.get("children") or [])
            return None
        res = _walk(json.loads(phys_json))
        assert res is not None, f"Missing TENZZA_GPU_FRAGMENT extra_info in {phys_json}"
        return res

    con = tenzza.connect(":memory:", mode="gpu", device=device, require_native=True, cpu_threads=2)
    try:
        con.execute(setup_sql)
        con.execute("SET tenzza_profile = true")
        con.execute("SET explain_output = 'all'")
        con.execute("SET tenzza_disable_specializations = false")
        con.execute("SET tenzza_disable_rule = 'SubtreeMultiAggRecognize'")

        def _assert_4surfaces(sql: str, label: str) -> tuple[list[Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
            phys_text = "\n".join(str(v) for k, v in con.execute("EXPLAIN (FORMAT JSON) " + sql).fetchall() if k == "physical_plan")
            ex_info = _extract_gpu_extra(phys_text)
            ea_text = "\n".join(str(v) for _, v in con.execute("EXPLAIN ANALYZE " + sql).fetchall())
            st0 = tenzza.status(con)
            rows = con.execute(sql).fetchall()
            cur = con.execute("SELECT * FROM tenzza_status()")
            cols = [d[0] for d in cur.description]
            assert len(cols) == 26, f"Expected locked 26-column tenzza_status(), got {len(cols)}: {cols}"
            st = dict(zip(cols, cur.fetchone()))
            assert int(st["captured_plans"]) == int(st0["captured_plans"]) + 1, f"{label}: captured_plans delta != 1"
            assert st.get("selected_engine") == "tenzza" and int(st.get("cpu_fallback_executions", 0)) == 0, st
            assert _extract_host_scalar_rows(st) == 0, st
            lp = json.loads(str(st["last_plan_json"]))
            prof = json.loads(str(con.execute("SELECT tenzza_last_profile_json()").fetchone()[0]))
            for k in ("dispatch", "aot_gate_class", "data_feature_trust", "owner_component"):
                assert ex_info.get(k) and ex_info.get(k) == lp.get(k) == prof.get(k), (
                    f"{label}: 4-surface mismatch on {k}: ex={ex_info.get(k)!r} lp={lp.get(k)!r} prof={prof.get(k)!r}"
                )
                assert str(ex_info[k]) in ea_text, f"{label}: missing {k}={ex_info[k]!r} in EXPLAIN ANALYZE"
            dkeys = [k for k in ex_info if k.endswith("_dispatch")]
            for dk in dkeys:
                assert ex_info[dk] == lp.get(dk) == prof.get(dk) == ex_info["dispatch"], (
                    f"{label}: 4-surface mismatch on {dk}: ex={ex_info.get(dk)!r} lp={lp.get(dk)!r} prof={prof.get(dk)!r}"
                )
                assert dk in ea_text, f"{label}: missing {dk!r} in EXPLAIN ANALYZE"
            return rows, ex_info, lp, prof

        # 1. Core A1 HardDomainBound query across ALL 4 surfaces + HASH_GROUP_BY child
        rows_a1, ex_a1, lp_a1, prof_a1 = _assert_4surfaces(sql_a1, "law4_a1")
        _assert_rows_equal(sorted(rows_a1), exp_a1, "law4_a1_hard_domain")
        for tok in ("agg.a1_smem_direct",):
            assert tok in str(ex_a1.get("physical_strategies", "")) and ex_a1.get("stages") and ex_a1.get("distribution_policy"), ex_a1
        agg_node = _find_plan_op(lp_a1, "HASH_GROUP_BY")
        assert agg_node is not None, lp_a1
        for obj in (lp_a1, agg_node, prof_a1):
            assert obj.get("agg_dispatch") and obj.get("dispatch") == obj.get("agg_dispatch"), obj
            assert obj.get("aot_gate_class") == "DataFeatureDependent" and obj.get("data_feature_trust") == "HardDomainBound", obj
            assert obj.get("owner_component") == "[OWNER:OPTIMIZER_ROUTE]", obj
        assert isinstance(prof_a1.get("aqe_triggers"), list), prof_a1

        # 2. Fast-stage pipelines (TopN-over-Agg & Filtered Scan TinyAlu): exact 4-surface agreement
        rows_topn, _, _, _ = _assert_4surfaces(sql_topn, "law4_fast_topn_agg")
        _assert_rows_equal(rows_topn, exp_topn, "law4_fast_topn_agg")
        con.execute("SET tenzza_disable_rule = ''")
        rows_scan, _, _, _ = _assert_4surfaces(sql_scan, "law4_fast_scan_alu")
        assert len(rows_scan) == 16 and all(x == (rid * 3 + 7) * 2 + 5 for rid, x in rows_scan), rows_scan[:4]

        # 3. P1-1 live check + 4-surface agreement on 16-row dim_t JOIN 100K law4_t in BOTH DS=0 and DS=1
        _assert_rows_equal(sorted(con.execute(sql_join).fetchall()), exp_join, "law4_dim16_join_100k_cold")
        for ds_flag in (False, True):
            con.execute(f"SET tenzza_disable_specializations = {'true' if ds_flag else 'false'}")
            rows_j, _, lp_j, prof_j = _assert_4surfaces(sql_join, f"law4_join_ds{int(ds_flag)}")
            _assert_rows_equal(sorted(rows_j), exp_join, f"law4_dim16_join_100k_ds{int(ds_flag)}")
            assert prof_j.get("agg_dispatch") == lp_j.get("agg_dispatch"), (prof_j, lp_j)
            for tr in prof_j.get("aqe_triggers", []):
                assert int(tr.get("actual_rows", 0)) != 88889, f"Phantom static-estimate AQE trigger: {tr}"
                assert tr.get("trigger_kind") != "join_side_swap", f"Bogus join_side_swap on 16-row dim_t: {tr}"
                assert tr.get("from_strategy") != tr.get("to_strategy"), f"Self-transition AQE trigger: {tr}"

        # 4. DS=1 partitioned/chunked MAD must emit [OWNER:AQE_RUNTIME] trigger with 0 self-transitions
        _assert_rows_equal(con.execute(sql_mad).fetchall(), exp_mad, "law4_ds1_aqe_mad")
        st_mad = tenzza.status(con)
        assert int(st_mad.get("cpu_fallback_executions", 0)) == 0 and _extract_host_scalar_rows(st_mad) == 0, st_mad
        prof_mad = json.loads(str(con.execute("SELECT tenzza_last_profile_json()").fetchone()[0]))
        triggers = prof_mad.get("aqe_triggers", [])
        assert len(triggers) >= 1, f"Expected [OWNER:AQE_RUNTIME] trigger under DS=1: {prof_mad}"
        for tr in triggers:
            assert "[OWNER:AQE_RUNTIME]" in str(tr.get("reason", "")), tr
            assert tr.get("from_strategy") != tr.get("to_strategy"), f"Self-transition AQE trigger: {tr}"
    finally:
        con.close()


def test_law3_conservative_aot_runtime_proof(monkeypatch: pytest.MonkeyPatch) -> None:
    """Law 3: low-NDV UnverifiedEstimate refuses Class-B (A1/A2) while Class-A & HardDomainBound activate."""
    device = _GPU_DEVICE
    assert device is not None
    monkeypatch.setenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", "1")
    monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)
    setup_sql = (
        "CREATE TEMP TABLE law3_t AS SELECT i::INTEGER AS id, (i % 16)::TINYINT AS tiny_k, "
        "((i % 16) * 100000)::INTEGER AS low_i32_k, (i * 3 + 7)::BIGINT AS val FROM range(100000) t(i)"
    )
    sql_unv_leaf = "SELECT low_i32_k, SUM(val)::BIGINT AS sv FROM law3_t GROUP BY low_i32_k"
    sql_unv_flt = "SELECT low_i32_k, SUM(val)::BIGINT AS sv FROM law3_t WHERE (val % 11) < 6 GROUP BY low_i32_k"
    sql_tiny_flt = "SELECT tiny_k, SUM(val)::BIGINT AS sv FROM law3_t WHERE (val % 11) < 6 GROUP BY tiny_k"
    sql_alu = "SELECT id, (val * 2 + 5)::BIGINT AS x FROM law3_t WHERE val > 100"

    oracle = duckdb.connect(":memory:", config={"threads": "2"})
    try:
        oracle.execute(setup_sql)
        exp_ul = sorted(oracle.execute(sql_unv_leaf).fetchall())
        exp_uf = sorted(oracle.execute(sql_unv_flt).fetchall())
        exp_tf = sorted(oracle.execute(sql_tiny_flt).fetchall())
        exp_alu = oracle.execute(sql_alu + " ORDER BY id LIMIT 64").fetchall()
    finally:
        oracle.close()

    con = tenzza.connect(":memory:", mode="gpu", device=device, require_native=True, cpu_threads=2)
    try:
        con.execute(setup_sql)
        con.execute("SET tenzza_profile = true")
        con.execute("SET explain_output = 'all'")
        con.execute("SET tenzza_disable_specializations = false")
        con.execute("SET tenzza_disable_rule = 'SubtreeMultiAggRecognize'")

        def _explain_phys(sql: str) -> str:
            return "\n".join(str(v) for k, v in con.execute("EXPLAIN (FORMAT JSON) " + sql).fetchall() if k == "physical_plan")

        # 1. Low-NDV (16 <= 4096) wide INTEGER on UnverifiedEstimate: Class-B (A1/A2) refused,
        #    general agg.a4_global_hash selected, AND Class-A ShapeOrEncodingOnly (AggTinyAlu) activates.
        p_ul = _explain_phys(sql_unv_leaf)
        assert "agg.a1_smem_direct" not in p_ul and "agg.a2_smem_spill" not in p_ul, p_ul
        assert "agg.a4_global_hash" in p_ul and "AOT:AggTinyAlu" in p_ul, p_ul
        _assert_rows_equal(sorted(con.execute(sql_unv_leaf).fetchall()), exp_ul, "law3_low_ndv_unv_leaf")
        prof_ul = json.loads(str(con.execute("SELECT tenzza_last_profile_json()").fetchone()[0]))
        st_ul = tenzza.status(con)
        assert prof_ul.get("data_feature_trust") == "UnverifiedEstimate" and prof_ul.get("aot_gate_class") == "ShapeOrEncodingOnly", prof_ul
        assert int(st_ul.get("cpu_fallback_executions", 0)) == 0 and _extract_host_scalar_rows(st_ul) == 0, st_ul

        # 2. Low-NDV (16 <= 4096) post-filter INTEGER also refuses Class-B (A1/A2) and runs agg.a4_global_hash.
        p_uf = _explain_phys(sql_unv_flt)
        assert "agg.a1_smem_direct" not in p_uf and "agg.a2_smem_spill" not in p_uf and "agg.a4_global_hash" in p_uf, p_uf
        _assert_rows_equal(sorted(con.execute(sql_unv_flt).fetchall()), exp_uf, "law3_low_ndv_unv_filter")
        prof_uf = json.loads(str(con.execute("SELECT tenzza_last_profile_json()").fetchone()[0]))
        st_uf = tenzza.status(con)
        assert prof_uf.get("data_feature_trust") == "UnverifiedEstimate" and prof_uf.get("aot_gate_class") != "DataFeatureDependent", prof_uf
        assert int(st_uf.get("cpu_fallback_executions", 0)) == 0 and _extract_host_scalar_rows(st_uf) == 0, st_uf

        # 3. Same post-filter on HardDomainBound (TINYINT) activates Class-B A1 SMEM; TinyAlu runs cleanly.
        p_tf = _explain_phys(sql_tiny_flt)
        assert "agg.a1_smem_direct" in p_tf, p_tf
        _assert_rows_equal(sorted(con.execute(sql_tiny_flt).fetchall()), exp_tf, "law3_hard_domain_tinyint")
        prof_tf = json.loads(str(con.execute("SELECT tenzza_last_profile_json()").fetchone()[0]))
        st_tf = tenzza.status(con)
        assert prof_tf.get("data_feature_trust") == "HardDomainBound" and prof_tf.get("aot_gate_class") == "DataFeatureDependent", prof_tf
        assert int(st_tf.get("cpu_fallback_executions", 0)) == 0 and _extract_host_scalar_rows(st_tf) == 0, st_tf

        con.execute("SET tenzza_disable_rule = ''")
        _assert_rows_equal(sorted(con.execute(sql_alu).fetchall())[:64], exp_alu, "law3_shape_tiny_alu")
        st_alu = tenzza.status(con)
        assert st_alu.get("physical_variant") == "expr.tiny_alu", st_alu
        assert int(st_alu.get("cpu_fallback_executions", 0)) == 0 and _extract_host_scalar_rows(st_alu) == 0, st_alu
    finally:
        con.close()
