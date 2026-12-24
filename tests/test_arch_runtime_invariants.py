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
import math
import os
from pathlib import Path
import re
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
