# SPDX-License-Identifier: Apache-2.0
"""M7.2 E5 Async Whole-Stage JIT SQL parity, cache reuse, and specialization-bypass tests."""

from __future__ import annotations

import ctypes as ct
import time
from typing import Any

import duckdb
import pytest
import tenzza
from tenzza._probe import find_engine_library, is_gpu_available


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


def _load_jit_lib() -> ct.CDLL:
    if not is_gpu_available():
        pytest.skip("GPU unavailable")
    lib_path = find_engine_library()
    if lib_path is None:
        pytest.skip("libtenzza_engine not built")
    lib = ct.CDLL(str(lib_path))
    lib.tenzza_expr_jit_stats.argtypes = [ct.POINTER(_JitStats)]
    lib.tenzza_expr_jit_stats.restype = ct.c_int32
    lib.tenzza_expr_jit_clear_cache.argtypes = []
    lib.tenzza_expr_jit_clear_cache.restype = None
    return lib


def _read_stats(lib: ct.CDLL) -> _JitStats:
    st = _JitStats()
    assert lib.tenzza_expr_jit_stats(ct.byref(st)) == 0
    return st


def _setup_tables(con: duckdb.DuckDBPyConnection, rows: int = 8192) -> None:
    con.execute(
        f"""
        CREATE OR REPLACE TABLE t_jit AS
        SELECT
            CAST(i AS BIGINT) AS id,
            CASE WHEN i % 19 = 0 THEN NULL ELSE CAST((i % 97) - 48 AS BIGINT) END AS a,
            CASE WHEN i % 23 = 0 THEN NULL ELSE CAST((i % 41) + 1 AS BIGINT) END AS b,
            CASE WHEN i % 29 = 0 THEN NULL ELSE CAST((i % 17) * 0.75 - 4.5 AS DOUBLE) END AS f,
            CAST(i % 11 AS INTEGER) AS c,
            CAST((i % 500) - 250 AS DECIMAL(18, 2)) AS dec_v
        FROM range({rows}) t(i)
        """
    )


def _assert_rows_close(actual: list[tuple[Any, ...]], expected: list[tuple[Any, ...]]) -> None:
    assert len(actual) == len(expected)
    for idx, (a_row, e_row) in enumerate(zip(actual, expected)):
        assert len(a_row) == len(e_row), idx
        for col, (av, ev) in enumerate(zip(a_row, e_row)):
            if ev is None:
                assert av is None, (idx, col, av, ev)
            elif isinstance(ev, float):
                assert av is not None and abs(float(av) - ev) <= 1e-6 * max(1.0, abs(ev)), (
                    idx,
                    col,
                    av,
                    ev,
                )
            else:
                assert av == ev, (idx, col, av, ev)


@pytest.mark.parametrize(
    "expr_sql",
    [
        "((a * 7 + b * 3) - (c * 5)) + (a // 2)",
        "CASE WHEN a > 10 AND b < 30 THEN a * 3 + b ELSE COALESCE(a, 0) - COALESCE(b, 0) + c * 2 END",
        "((f * 2.5 + CAST(a AS DOUBLE)) / (CAST(b AS DOUBLE) + 1.0)) + CAST(c AS DOUBLE) * 0.25",
        "((a > -5 AND b > 5) OR (c >= 4 AND a IS NOT NULL)) AND (b <> 17)",
        "(dec_v + dec_v + 1.50::DECIMAL(18, 2)) - (dec_v * 2::DECIMAL(18, 0))",
    ],
)
def test_e5_jit_matches_tiny_alu_e3_e4_and_duckdb(monkeypatch: pytest.MonkeyPatch, expr_sql: str):
    lib = _load_jit_lib()
    lib.tenzza_expr_jit_clear_cache()

    ref = duckdb.connect(":memory:", config={"threads": "2"})
    _setup_tables(ref, rows=4096)
    query = f"SELECT id, ({expr_sql}) AS val FROM t_jit ORDER BY id"
    expected = ref.execute(query).fetchall()
    ref.close()

    for variant in ("expr.e5_jit", "expr.tiny_alu", "expr.e3_bytecode_vm", "expr.e4_microtile"):
        monkeypatch.setenv("TENZZA_FORCE_VARIANT", variant)
        con = tenzza.connect(":memory:", mode="gpu", cpu_threads=2)
        try:
            _setup_tables(con, rows=4096)
            con.execute("SET tenzza_profile=true")
            actual = con.execute(query).fetchall()
            _assert_rows_close(actual, expected)
            if variant == "expr.e5_jit":
                prof = con.execute("SELECT tenzza_last_profile_text()").fetchone()[0]
                if _read_stats(lib).rtc_available:
                    assert "expr.e5_jit" in prof, prof
        finally:
            con.close()


def test_e5_jit_nonblocking_cold_miss_and_literal_perturbation_reuse(
    monkeypatch: pytest.MonkeyPatch,
):
    lib = _load_jit_lib()
    monkeypatch.delenv("TENZZA_FORCE_VARIANT", raising=False)
    monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)
    lib.tenzza_expr_jit_clear_cache()

    con = tenzza.connect(":memory:", mode="gpu", cpu_threads=2)
    ref = duckdb.connect(":memory:", config={"threads": "2"})
    try:
        _setup_tables(con, rows=16384)
        _setup_tables(ref, rows=16384)
        con.execute("SET tenzza_profile=true")

        q1 = (
            "SELECT id, ((a * 7 + b * 3) - (c * 5) + COALESCE(a, 11) * 2) AS v "
            "FROM t_jit WHERE (a * 3 + b * 2 - c * 4 + 10) > 5 ORDER BY id LIMIT 32"
        )
        t0 = time.perf_counter()
        r1 = con.execute(q1).fetchall()
        cold_ms = (time.perf_counter() - t0) * 1000.0
        _assert_rows_close(r1, ref.execute(q1).fetchall())
        # Cold miss must be non-blocking (never wait on synchronous NVRTC compile).
        assert cold_ms < 250.0, f"cold non-blocking query too slow: {cold_ms:.2f}ms"

        st0 = _read_stats(lib)
        if not st0.rtc_available:
            pytest.skip("libnvrtc/libhiprtc unavailable on host")

        # Wait until ALL background compile jobs enqueued by q1 have finished so
        # no in-flight job completes mid-q2 and skews compile_succeeded.
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            st = _read_stats(lib)
            if (
                st.async_enqueued >= 1
                and st.resident_modules >= 1
                and (st.compile_succeeded + st.compile_failed) >= st.async_enqueued
            ):
                break
            time.sleep(0.02)
        st_warm = _read_stats(lib)
        assert st_warm.resident_modules >= 1, st_warm
        assert (st_warm.compile_succeeded + st_warm.compile_failed) >= st_warm.async_enqueued
        compiled_before = st_warm.compile_succeeded

        # Perturb EVERY literal constant while keeping the expression structure identical.
        q2 = (
            "SELECT id, ((a * 13 + b * 9) - (c * 2) + COALESCE(a, 29) * 5) AS v "
            "FROM t_jit WHERE (a * 6 + b * 4 - c * 7 + 31) > 17 ORDER BY id LIMIT 32"
        )
        r2 = con.execute(q2).fetchall()
        _assert_rows_close(r2, ref.execute(q2).fetchall())
        prof = con.execute("SELECT tenzza_last_profile_text()").fetchone()[0]
        assert "expr.e5_jit" in prof, prof

        st_after = _read_stats(lib)
        assert st_after.cache_hits >= 1, st_after
        assert st_after.compile_succeeded == compiled_before, (
            "Literal perturbation must reuse the cached structural JIT module without recompiling"
        )
    finally:
        con.close()
        ref.close()


def test_e5_jit_bypassed_when_specializations_disabled(monkeypatch: pytest.MonkeyPatch):
    lib = _load_jit_lib()
    monkeypatch.delenv("TENZZA_FORCE_VARIANT", raising=False)
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1")
    lib.tenzza_expr_jit_clear_cache()
    st_before = _read_stats(lib)

    con = tenzza.connect(":memory:", mode="gpu", cpu_threads=2)
    try:
        _setup_tables(con, rows=8192)
        con.execute("SET tenzza_profile=true")
        con.execute(
            "SELECT id, ((a * 7 + b * 3) - (c * 5) + COALESCE(a, 11) * 2) AS v "
            "FROM t_jit ORDER BY id LIMIT 16"
        ).fetchall()
        prof = con.execute("SELECT tenzza_last_profile_text()").fetchone()[0]
        assert "expr.e5_jit" not in prof, prof
        st_after = _read_stats(lib)
        assert st_after.cache_hits == st_before.cache_hits
        assert st_after.async_enqueued == st_before.async_enqueued
    finally:
        con.close()


def test_e5_jit_overflow_error_matches_duckdb(monkeypatch: pytest.MonkeyPatch):
    _load_jit_lib()
    monkeypatch.setenv("TENZZA_FORCE_VARIANT", "expr.e5_jit")
    con = tenzza.connect(":memory:", mode="gpu", cpu_threads=2)
    try:
        con.execute("CREATE TABLE t_ovf AS SELECT 9223372036854775800::BIGINT AS x FROM range(16)")
        with pytest.raises(duckdb.OutOfRangeException):
            con.execute("SELECT x + 100::BIGINT FROM t_ovf").fetchall()
    finally:
        con.close()


@pytest.mark.parametrize(
    "expr_sql",
    [
        "NULLIF(a, 0) + COALESCE(b, 7)",
        "GREATEST(a, b, CAST(c AS BIGINT)) - LEAST(a, b, CAST(c AS BIGINT))",
        "CASE WHEN a IS DISTINCT FROM b THEN (a & 15) | (b & 7) ELSE (c << 2) >> 1 END",
        "CAST(dec_v AS DECIMAL(38, 4)) + CAST(dec_v AS DECIMAL(38, 4)) * CAST(3 AS DECIMAL(38, 0))",
        "CASE WHEN f = f AND f > -2.0 THEN ROUND(f, 1) ELSE 0.0 END",
    ],
)
def test_e5_jit_extended_opcodes_match_e3_e4_and_duckdb(
    monkeypatch: pytest.MonkeyPatch, expr_sql: str
):
    lib = _load_jit_lib()
    lib.tenzza_expr_jit_clear_cache()

    ref = duckdb.connect(":memory:", config={"threads": "2"})
    _setup_tables(ref, rows=2048)
    query = f"SELECT id, ({expr_sql}) AS val FROM t_jit ORDER BY id"
    expected = ref.execute(query).fetchall()
    ref.close()

    variants = ("expr.e5_jit", "expr.e4_microtile") if "DECIMAL(38" in expr_sql else ("expr.e5_jit", "expr.e3_bytecode_vm", "expr.e4_microtile")
    for variant in variants:
        monkeypatch.setenv("TENZZA_FORCE_VARIANT", variant)
        con = tenzza.connect(":memory:", mode="gpu", cpu_threads=2)
        try:
            _setup_tables(con, rows=2048)
            actual = con.execute(query).fetchall()
            _assert_rows_close(actual, expected)
        finally:
            con.close()


def test_untaken_case_and_coalesce_branch_overflow_suppressed_all_variants(
    monkeypatch: pytest.MonkeyPatch,
):
    """Guided differential round-6 regression: untaken CASE/COALESCE overflow must not fail."""
    _load_jit_lib()
    setup = """
        CREATE TABLE aux (rid BIGINT NOT NULL, v SMALLINT, p BOOLEAN, h HUGEINT);
        INSERT INTO aux VALUES
            (2::BIGINT, 9999::SMALLINT, TRUE, '-42535295865117307933129045541491282848'::HUGEINT);
    """
    queries = [
        (
            "SELECT sum(CASE WHEN v > 0 THEN a0 + a1 ELSE 2147483647 + v END) "
            "FROM (SELECT rid, v, p, coalesce(try_cast(h AS SMALLINT)::BIGINT, 1) + rid % 35 AS a0, "
            "coalesce(p::BIGINT, 2) + rid % 36 AS a1 FROM aux) AS inputs"
        ),
        (
            "SELECT sum(coalesce(CASE WHEN v > 0 THEN a0 + a1 END, 2147483647 + v)) "
            "FROM (SELECT rid, v, p, coalesce(try_cast(h AS SMALLINT)::BIGINT, 1) + rid % 35 AS a0, "
            "coalesce(p::BIGINT, 2) + rid % 36 AS a1 FROM aux) AS inputs"
        ),
    ]
    ref = duckdb.connect(":memory:", config={"threads": "2"})
    ref.execute(setup)
    expected = [ref.execute(q).fetchall() for q in queries]
    ref.close()

    for variant in (None, "expr.tiny_alu", "expr.e5_jit", "expr.e3_bytecode_vm", "expr.e4_microtile"):
        if variant is None:
            monkeypatch.delenv("TENZZA_FORCE_VARIANT", raising=False)
        else:
            monkeypatch.setenv("TENZZA_FORCE_VARIANT", variant)
        con = tenzza.connect(":memory:", mode="gpu", cpu_threads=2)
        try:
            con.execute(setup)
            for q, exp in zip(queries, expected):
                assert con.execute(q).fetchall() == exp, (variant, q)
        finally:
            con.close()
