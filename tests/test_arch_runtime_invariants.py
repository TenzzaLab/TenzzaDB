# SPDX-License-Identifier: Apache-2.0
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
import sys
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
    reason="Runtime architectural invariants suite requires a CUDA or ROCm/HIP GPU",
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
        jit_before = _read_jit_counters()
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
            8,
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
        jit_before = _read_jit_counters()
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
    candidates = (
        PROJECT_ROOT / "engine/build/libtenzza_engine.so",
        PROJECT_ROOT / "build/engine/libtenzza_engine.so",
        PROJECT_ROOT / "build/libtenzza_engine.so",
    )
    so_path = next((c for c in candidates if c.exists()), None)
    assert so_path is not None, f"Could not locate libtenzza_engine.so under {PROJECT_ROOT}"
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
