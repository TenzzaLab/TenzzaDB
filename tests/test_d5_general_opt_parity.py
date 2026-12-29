# SPDX-License-Identifier: Apache-2.0
"""Differential DuckDB CPU parity suite for D5 general optimizations:
  1. Text normalization & TransientDict chains (LOWER/TRIM/LEFT in WHERE, PROJECTION,
     GROUP BY) across VARCHAR_DICT_REF and VARCHAR_NATIVE_REF (incl. ALL_NULL RowGroups
     and nullable strings), verified in both default GPU mode and
     TENZZA_DISABLE_SPECIALIZATIONS=1.
  2. COUNT(DISTINCT) over low-cardinality dictionary VARCHAR (<= 256, nullable, grouped &
     ungrouped, with & without ORDER BY ... LIMIT) and integer/bool columns (with & without
     filter bitmask, including empty filtered set -> 0) on both resident DuckDB tables and
     resident .tzdb companion tables.
"""

from __future__ import annotations

from decimal import Decimal
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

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
        m = re.fullmatch(r"(?:cuda|gpu|rocm|hip):(\d+)", raw)
        if m:
            return f"cuda:{m.group(1)}" if raw.startswith("cuda:") else f"gpu:{m.group(1)}"
    from tenzza._probe import detect_gpu_device

    return detect_gpu_device()


_GPU_DEVICE = _detect_gpu_device()
pytestmark = pytest.mark.skipif(
    _GPU_DEVICE is None,
    reason="D5 general optimization parity suite requires a CUDA or ROCm/HIP GPU",
)


def _assert_rows_equal(
    actual: list[tuple[Any, ...]],
    expected: list[tuple[Any, ...]],
    ctx: str,
) -> None:
    assert len(actual) == len(expected), (
        f"{ctx}: row count mismatch {len(actual)} != {len(expected)}\n"
        f"actual={actual[:10]}\nexpected={expected[:10]}"
    )
    for idx, (a_row, e_row) in enumerate(zip(actual, expected)):
        assert len(a_row) == len(e_row), f"{ctx}: row {idx} width mismatch"
        for ci, (av, ev) in enumerate(zip(a_row, e_row)):
            if isinstance(av, float) and isinstance(ev, float):
                assert av == pytest.approx(ev, rel=1e-9, abs=1e-9), (
                    f"{ctx}: row {idx} col {ci}: {av!r} != {ev!r}"
                )
            else:
                assert av == ev, f"{ctx}: row {idx} col {ci}: {av!r} != {ev!r}"


def _create_shell_db(shell_db: Path, ref_db: Path, table_name: str) -> None:
    ref = duckdb.connect(str(ref_db), read_only=True, config={"threads": "2"})
    try:
        cols = ref.execute(f"DESCRIBE {table_name}").fetchall()
    finally:
        ref.close()
    col_defs = ", ".join(
        f'"{c[0]}" {c[1]}' + (" NOT NULL" if c[2] == "NO" else "") for c in cols
    )
    sh = duckdb.connect(str(shell_db), config={"threads": "2"})
    try:
        sh.execute(f"CREATE TABLE {table_name} ({col_defs})")
        sh.execute("CHECKPOINT")
    finally:
        sh.close()


def _export_companion_tzdb(
    ref_db: Path, shell_db: Path, table_name: str, device: str, rg_size: int = 1024
) -> Path:
    _create_shell_db(shell_db, ref_db, table_name)
    tzdb_path = shell_db.with_suffix(".tzdb")
    writer = tenzza.connect(str(ref_db), mode="auto", device=device)
    try:
        writer.execute(
            f"COPY (SELECT * FROM {table_name}) TO '{tzdb_path}' "
            f"(FORMAT tenzza, RG_SIZE {rg_size})"
        )
    finally:
        writer.close()
    return tzdb_path


def _build_text_norm_db(db_path: Path, rg_size: int = 1024, num_rgs: int = 6) -> None:
    """Create a multi-RG table containing low-card dictionary and native strings,
    mixed case, leading/trailing whitespace, empty strings, nullable rows, an
    entire ALL_NULL RowGroup (rg == 2), and a 100% ALL_NULL column.
    """
    n_rows = rg_size * num_rgs
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            """
            CREATE TABLE text_norm (
                id INTEGER NOT NULL,
                val INTEGER NOT NULL,
                s_dict VARCHAR,
                s_native VARCHAR,
                s_all_null VARCHAR
            )
            """
        )
        con.execute(
            f"""
            INSERT INTO text_norm
            SELECT
                i::INTEGER AS id,
                ((i % 97) - 48)::INTEGER AS val,
                CASE
                    WHEN (i // {rg_size}) = 2 THEN NULL
                    WHEN i % 19 = 0 THEN NULL
                    WHEN i % 17 = 0 THEN ''
                    WHEN i % 5 = 0 THEN '  Alpha_One  '
                    WHEN i % 5 = 1 THEN 'ALPHA_ONE'
                    WHEN i % 5 = 2 THEN '  PreBeta_Two '
                    WHEN i % 5 = 3 THEN 'PreGamma_' || CAST(i % 12 AS VARCHAR)
                    ELSE '  delta_' || CAST(i % 16 AS VARCHAR) || '  '
                END AS s_dict,
                CASE
                    WHEN (i // {rg_size}) = 2 THEN NULL
                    WHEN i % 23 = 0 THEN NULL
                    WHEN i % 13 = 0 THEN ''
                    ELSE CASE (i % 4)
                        WHEN 0 THEN '  MixCase_' || CAST(i % 40 AS VARCHAR) || '  '
                        WHEN 1 THEN 'MIXCASE_' || CAST(i % 40 AS VARCHAR)
                        WHEN 2 THEN 'PreTag_' || CAST(i % 60 AS VARCHAR) || '_beta'
                        ELSE '  TrimVal_' || CAST(i % 30 AS VARCHAR) || ' '
                    END
                END AS s_native,
                CAST(NULL AS VARCHAR) AS s_all_null
            FROM range({n_rows}) t(i)
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()


def _build_distinct_db(db_path: Path, rg_size: int = 1024, num_rgs: int = 8) -> None:
    """Create a multi-RG table exercising COUNT(DISTINCT) across low-card dict VARCHAR
    (<= 64 and 65..256), ALL_NULL columns, signed/unsigned integer widths, 8-byte
    small-span BIGINT, BOOL, and selective/empty filter predicates.
    """
    n_rows = rg_size * num_rgs
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            """
            CREATE TABLE distinct_t (
                id INTEGER NOT NULL,
                grp INTEGER NOT NULL,
                filt INTEGER NOT NULL,
                dict_s64 VARCHAR,
                dict_s256 VARCHAR,
                dict_allnull VARCHAR,
                i8_col TINYINT,
                i16_col SMALLINT,
                i32_col INTEGER,
                i64_small_span BIGINT,
                u16_col USMALLINT,
                u32_col UINTEGER,
                bool_col BOOLEAN,
                i32_allnull INTEGER
            )
            """
        )
        con.execute(
            f"""
            INSERT INTO distinct_t
            SELECT
                i::INTEGER AS id,
                (i % 64)::INTEGER AS grp,
                (i % 1000)::INTEGER AS filt,
                CASE
                    WHEN (i // {rg_size}) = 3 THEN NULL
                    WHEN i % 11 = 0 THEN NULL
                    WHEN i % 29 = 0 THEN ''
                    ELSE 'Cat_' || CAST((i + (i // 64)) % 36 AS VARCHAR)
                END AS dict_s64,
                CASE
                    WHEN i % 13 = 0 THEN NULL
                    WHEN i % 37 = 0 THEN ''
                    ELSE 'Code_' || CAST((i * 7 + (i // 32)) % 140 AS VARCHAR)
                END AS dict_s256,
                CAST(NULL AS VARCHAR) AS dict_allnull,
                CASE WHEN i % 17 = 0 THEN NULL ELSE ((i % 40) - 20)::TINYINT END AS i8_col,
                CASE WHEN i % 19 = 0 THEN NULL ELSE ((i % 180) - 90)::SMALLINT END AS i16_col,
                CASE WHEN i % 23 = 0 THEN NULL ELSE ((i % 50) + 1000)::INTEGER END AS i32_col,
                CASE
                    WHEN i % 29 = 0 THEN NULL
                    ELSE (10000000000 + (i % 45))::BIGINT
                END AS i64_small_span,
                CASE WHEN i % 31 = 0 THEN NULL ELSE ((i % 200) + 500)::USMALLINT END AS u16_col,
                CASE WHEN i % 37 = 0 THEN NULL ELSE ((i % 35) + 40000)::UINTEGER END AS u32_col,
                CASE WHEN i % 41 = 0 THEN NULL ELSE ((i % 2) = 0) END AS bool_col,
                CAST(NULL AS INTEGER) AS i32_allnull
            FROM range({n_rows}) t(i)
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()


def _run_parity_matrix(
    queries: list[tuple[str, str]],
    ref_db: Path,
    tzdb_shell: Path,
    device: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    oracle = duckdb.connect(str(ref_db), read_only=True, config={"threads": "2"})
    try:
        expected = {name: oracle.execute(sql).fetchall() for name, sql in queries}
    finally:
        oracle.close()

    for disable_spec in ("0", "1"):
        if disable_spec == "1":
            monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1")
        else:
            monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)
        for backend_label, db_path in [("duckdb", ref_db), ("tzdb", tzdb_shell)]:
            con = tenzza.connect(str(db_path), mode="gpu", device=device, read_only=True)
            try:
                for name, sql in queries:
                    actual = con.execute(sql).fetchall()
                    _assert_rows_equal(
                        actual,
                        expected[name],
                        f"{backend_label}/disable_spec={disable_spec}/{name}",
                    )
            finally:
                con.close()


def test_text_norm_transient_dict_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    device = _GPU_DEVICE
    assert device is not None
    ref_db = tmp_path / "text_norm_ref.db"
    tzdb_shell = tmp_path / "text_norm_tzdb.db"
    _build_text_norm_db(ref_db, rg_size=1024, num_rgs=6)
    _export_companion_tzdb(ref_db, tzdb_shell, "text_norm", device, rg_size=1024)

    queries = [
        ("where_lower_dict", "SELECT COUNT(*), COALESCE(SUM(val), 0) FROM text_norm WHERE LOWER(s_dict) = 'alpha_one'"),
        ("where_lower_native", "SELECT COUNT(*), COALESCE(SUM(val), 0) FROM text_norm WHERE LOWER(s_native) = 'mixcase_7'"),
        ("where_trim_like_dict", "SELECT COUNT(*), COALESCE(SUM(val), 0) FROM text_norm WHERE TRIM(s_dict) LIKE '%Beta%'"),
        ("where_trim_like_native", "SELECT COUNT(*), COALESCE(SUM(val), 0) FROM text_norm WHERE TRIM(s_native) LIKE 'TrimVal_%'"),
        ("where_left_dict", "SELECT COUNT(*), COALESCE(SUM(val), 0) FROM text_norm WHERE LEFT(s_dict, 3) = 'Pre'"),
        ("where_left_native", "SELECT COUNT(*), COALESCE(SUM(val), 0) FROM text_norm WHERE LEFT(s_native, 3) = 'Pre'"),
        ("where_chain_dict", "SELECT COUNT(*), COALESCE(SUM(val), 0) FROM text_norm WHERE LEFT(LOWER(TRIM(s_dict)), 5) = 'alpha'"),
        ("where_left_neg_fallback", "SELECT COUNT(*) FROM text_norm WHERE LEFT(s_dict, -2) = 'ALPHA_O'"),
        ("where_all_null_col", "SELECT COUNT(*), COUNT(LOWER(s_all_null)) FROM text_norm WHERE LOWER(s_all_null) = 'x'"),
        (
            "groupby_lower_dict",
            "SELECT LOWER(s_dict) AS k, COUNT(*), SUM(val) FROM text_norm GROUP BY LOWER(s_dict) ORDER BY k NULLS LAST",
        ),
        (
            "groupby_trim_dict",
            "SELECT TRIM(s_dict) AS k, COUNT(*), SUM(val) FROM text_norm GROUP BY TRIM(s_dict) ORDER BY k NULLS LAST",
        ),
        (
            "groupby_lower_native",
            "SELECT LOWER(s_native) AS k, COUNT(*), SUM(val) FROM text_norm GROUP BY LOWER(s_native) ORDER BY k NULLS LAST",
        ),
        (
            "groupby_trim_native",
            "SELECT TRIM(s_native) AS k, COUNT(*), SUM(val) FROM text_norm GROUP BY TRIM(s_native) ORDER BY k NULLS LAST",
        ),
        (
            "groupby_left_trim_native",
            "SELECT LEFT(TRIM(s_native), 3) AS k, COUNT(*) FROM text_norm GROUP BY LEFT(TRIM(s_native), 3) ORDER BY k NULLS LAST",
        ),
        (
            "groupby_all_null",
            "SELECT LOWER(s_all_null) AS k, COUNT(*) FROM text_norm GROUP BY LOWER(s_all_null)",
        ),
        (
            "proj_noncanon_chain",
            "SELECT id, LOWER(s_dict), TRIM(s_native), LEFT(s_dict, 3) FROM text_norm WHERE id < 40 ORDER BY id",
        ),
    ]
    _run_parity_matrix(queries, ref_db, tzdb_shell, device, monkeypatch)


def test_count_distinct_dict_and_int_domain_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    device = _GPU_DEVICE
    assert device is not None
    ref_db = tmp_path / "distinct_ref.db"
    tzdb_shell = tmp_path / "distinct_tzdb.db"
    _build_distinct_db(ref_db, rg_size=1024, num_rgs=8)
    _export_companion_tzdb(ref_db, tzdb_shell, "distinct_t", device, rg_size=1024)

    queries = [
        (
            "ungrouped_dict_all",
            "SELECT COUNT(DISTINCT dict_s64), COUNT(DISTINCT dict_s256), COUNT(DISTINCT dict_allnull) FROM distinct_t",
        ),
        (
            "grouped_dict_s64",
            "SELECT grp, COUNT(DISTINCT dict_s64) AS cd, COUNT(*) AS cnt FROM distinct_t GROUP BY grp ORDER BY grp",
        ),
        (
            "grouped_dict_s256",
            "SELECT grp, COUNT(DISTINCT dict_s256) AS cd FROM distinct_t GROUP BY grp ORDER BY grp",
        ),
        (
            "grouped_dict_allnull",
            "SELECT grp, COUNT(DISTINCT dict_allnull) AS cd FROM distinct_t GROUP BY grp ORDER BY grp",
        ),
        (
            "grouped_dict_cse_with_min",
            "SELECT grp, COUNT(DISTINCT dict_s64) AS cd, MIN(dict_s64) AS mn FROM distinct_t GROUP BY grp ORDER BY grp",
        ),
        (
            "grouped_dict_order_limit",
            "SELECT grp, COUNT(DISTINCT dict_s64) AS cd FROM distinct_t GROUP BY grp ORDER BY cd DESC, grp ASC LIMIT 10",
        ),
        (
            "grouped_dict_s256_order_limit_offset",
            "SELECT grp, COUNT(DISTINCT dict_s256) AS cd FROM distinct_t GROUP BY grp ORDER BY cd DESC, grp ASC LIMIT 8 OFFSET 3",
        ),
        (
            "grouped_noncanon_lower_dict",
            "SELECT grp, COUNT(DISTINCT LOWER(dict_s64)) AS cd FROM distinct_t GROUP BY grp ORDER BY grp",
        ),
        (
            "ungrouped_int_domains",
            "SELECT COUNT(DISTINCT i8_col), COUNT(DISTINCT i16_col), COUNT(DISTINCT i32_col), "
            "COUNT(DISTINCT i64_small_span), COUNT(DISTINCT u16_col), COUNT(DISTINCT u32_col), "
            "COUNT(DISTINCT bool_col), COUNT(DISTINCT i32_allnull) FROM distinct_t",
        ),
        (
            "grouped_int_domains",
            "SELECT grp, COUNT(DISTINCT i8_col), COUNT(DISTINCT i32_col), "
            "COUNT(DISTINCT i64_small_span), COUNT(DISTINCT u32_col), COUNT(DISTINCT bool_col) "
            "FROM distinct_t GROUP BY grp ORDER BY grp",
        ),
        (
            "filtered_ungrouped_int_and_dict",
            "SELECT COUNT(DISTINCT i32_col), COUNT(DISTINCT i64_small_span), COUNT(DISTINCT dict_s64) "
            "FROM distinct_t WHERE filt < 250",
        ),
        (
            "filtered_grouped_int_limit",
            "SELECT grp, COUNT(DISTINCT i32_col) AS cd FROM distinct_t WHERE filt < 300 "
            "GROUP BY grp ORDER BY cd DESC, grp ASC LIMIT 12",
        ),
        (
            "empty_filter_ungrouped",
            "SELECT COUNT(DISTINCT i32_col), COUNT(DISTINCT i64_small_span), "
            "COUNT(DISTINCT u32_col), COUNT(DISTINCT dict_s64), COUNT(DISTINCT bool_col) "
            "FROM distinct_t WHERE filt = -999",
        ),
        (
            "empty_filter_grouped",
            "SELECT grp, COUNT(DISTINCT i32_col), COUNT(DISTINCT dict_s64) "
            "FROM distinct_t WHERE filt = -999 GROUP BY grp ORDER BY grp",
        ),
    ]
    _run_parity_matrix(queries, ref_db, tzdb_shell, device, monkeypatch)


def _build_policy_db(db_path: Path, table_name: str = "policy_t", n_rows: int = 8192) -> None:
    """Create a checkpointed DuckDB table suitable for E5 JIT and resident multi-agg tests."""
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            f"""
            CREATE TABLE {table_name} AS
            SELECT
                i::BIGINT AS id,
                (i % 16)::INTEGER AS g1,
                (i % 29)::INTEGER AS g2,
                CASE WHEN i % 19 = 0 THEN NULL ELSE ((i * 3) % 100)::INTEGER END AS a,
                CASE WHEN i % 23 = 0 THEN NULL ELSE ((i * 7) % 100)::INTEGER END AS b,
                CASE WHEN i % 17 = 0 THEN NULL ELSE ((i * 11) % 100)::INTEGER END AS c,
                CASE WHEN i % 13 = 0 THEN NULL ELSE (((i * 17) % 500) - 200)::BIGINT END AS val
            FROM range(0, {n_rows}) r(i);
            CHECKPOINT;
            """
        )
    finally:
        con.close()


def _run_isolated_python(
    script: str,
    env_overrides: dict[str, str],
    unset_vars: tuple[str, ...] = ("TENZZA_DISABLE_SPECIALIZATIONS",),
) -> dict[str, Any]:
    env = os.environ.copy()
    for key in unset_vars:
        env.pop(key, None)
    py_entries = [str(PROJECT_ROOT), str(PROJECT_ROOT / "python")]
    existing_py = env.get("PYTHONPATH", "")
    if existing_py:
        py_entries.append(existing_py)
    env["PYTHONPATH"] = os.pathsep.join(py_entries)
    env.update(env_overrides)

    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(PROJECT_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=180,
    )
    assert proc.returncode == 0, (
        f"Subprocess failed with rc={proc.returncode}\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    marker = "RESULT_JSON:"
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith(marker):
            return json.loads(line[len(marker):])
    raise AssertionError(
        f"Missing {marker} line in subprocess stdout.\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )


def _dec_json_val(val: Any) -> Any:
    if isinstance(val, dict) and "__decimal__" in val:
        return Decimal(val["__decimal__"])
    return val


def _norm_rows(rows: list[Any]) -> list[tuple[Any, ...]]:
    return [tuple(_dec_json_val(v) for v in r) for r in rows]


_JIT_STATS_HELPER_SNIPPET = """
import ctypes as ct
from decimal import Decimal
import json
import time
from pathlib import Path
import tenzza

def _enc_val(v):
    if isinstance(v, Decimal):
        return {"__decimal__": str(v)}
    return v

def _enc_rows(rows):
    return [[_enc_val(v) for v in row] for row in rows]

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

def _load_engine_lib(so_path: str):
    lib = ct.CDLL(so_path)
    lib.tenzza_runtime_set_disable_specializations_thread.argtypes = [ct.c_uint32]
    lib.tenzza_runtime_set_disable_specializations_thread.restype = ct.c_uint32
    lib.tenzza_runtime_get_disable_specializations_thread.argtypes = []
    lib.tenzza_runtime_get_disable_specializations_thread.restype = ct.c_uint32
    lib.tenzza_expr_jit_stats.argtypes = [ct.POINTER(_JitStats)]
    lib.tenzza_expr_jit_stats.restype = ct.c_int32
    return lib

def _read_stats(lib) -> dict:
    st = _JitStats()
    rc = lib.tenzza_expr_jit_stats(ct.byref(st))
    assert rc == 0, f"tenzza_expr_jit_stats returned {rc}"
    return {
        "cache_hits": int(st.cache_hits),
        "cache_misses": int(st.cache_misses),
        "async_enqueued": int(st.async_enqueued),
        "compile_succeeded": int(st.compile_succeeded),
        "compile_failed": int(st.compile_failed),
        "evictions": int(st.evictions),
        "resident_modules": int(st.resident_modules),
        "rtc_available": int(st.rtc_available),
    }
"""


def test_monotonic_caller_tls_composition_single_and_worker_threads(
    tmp_path: Path,
) -> None:
    """Caller TLS disable_specializations=1 must compose monotonically with
    SET tenzza_disable_specializations = false (env unset) on BOTH SET threads = 1 and
    SET threads = 8 (worker-thread handoff), leaving 0 JIT activity and caller TLS intact;
    restoring TLS=0 must allow worker threads on SET threads = 8 to resume JIT cleanly.
    """
    device = _GPU_DEVICE
    assert device is not None
    so_path = PROJECT_ROOT / "engine" / "build" / "libtenzza_engine.so"
    if not so_path.exists():
        pytest.skip("libtenzza_engine.so not present")

    db_path = tmp_path / "monotonic_tls.duckdb"
    jit_cache_dir = tmp_path / "monotonic_tls_jit_cache"
    jit_cache_dir.mkdir(parents=True, exist_ok=True)
    _build_policy_db(db_path, table_name="policy_t", n_rows=8192)

    q_scalar = (
        "SELECT "
        "SUM(((a * 3 + b * 5) - (c * 2)) + "
        "CASE WHEN a > 20 THEN (b * 2 - 5) ELSE (a * 2 + 1) END) AS s1, "
        "COUNT(*) AS cnt "
        "FROM policy_t "
        "WHERE a > 5 AND b < 90 AND ((a + b + c) % 5) <> 0"
    )
    q_grouped = (
        "SELECT "
        "(g1 % 7) AS k1, "
        "(g2 % 5) AS k2, "
        "COUNT(*) AS cnt, "
        "SUM(val) AS sv, "
        "SUM(((a * 3 + b * 5) - (c * 2)) + CASE WHEN a > 20 THEN b ELSE c END) AS se "
        "FROM policy_t "
        "WHERE a >= 5 AND b <= 90 "
        "GROUP BY 1, 2 "
        "ORDER BY 1, 2"
    )
    q_expr_jit = (
        "SELECT id, ((a * 7 + b * 3) - (c * 5) + (a * 11 - b * 2) + (c * 3 + 17)) AS v "
        "FROM (SELECT id, a, b, c FROM policy_t UNION ALL SELECT id + 8192 AS id, a, b, c FROM policy_t) u "
        "WHERE (a * 3 + b * 2 - c * 4 + 10) > 5"
    )

    oracle = duckdb.connect(str(db_path), read_only=True, config={"threads": "2"})
    try:
        exp_scalar = oracle.execute(q_scalar).fetchall()
        exp_grouped = oracle.execute(q_grouped).fetchall()
        exp_expr = oracle.execute(q_expr_jit).fetchall()
    finally:
        oracle.close()

    script = (
        _JIT_STATS_HELPER_SNIPPET
        + f"""
db_path = {str(db_path)!r}
so_path = {str(so_path)!r}
device = {device!r}
jit_cache_dir = Path({str(jit_cache_dir)!r})
q_scalar = {q_scalar!r}
q_grouped = {q_grouped!r}
q_expr_jit = {q_expr_jit!r}

con = tenzza.connect(db_path, mode="gpu", device=device, read_only=True)
lib = _load_engine_lib(so_path)
results = {{"suppressed": {{}}, "resumed": {{}}}}
try:
    # Warm up engine with suppression enabled so GetPrimitivesApi() fast path is active with 0 JIT.
    con.execute("SET tenzza_disable_specializations = true")
    warm_cnt = con.execute("SELECT COUNT(*) FROM policy_t").fetchall()
    assert warm_cnt == [(8192,)], warm_cnt

    assert lib.tenzza_runtime_get_disable_specializations_thread() == 0
    prev = lib.tenzza_runtime_set_disable_specializations_thread(1)
    assert prev == 0
    assert lib.tenzza_runtime_get_disable_specializations_thread() == 1

    # Explicitly turn session setting OFF while env is unset; caller TLS=1 must win monotonically.
    con.execute("SET tenzza_disable_specializations = false")

    for threads in (1, 8):
        con.execute(f"SET threads = {{threads}}")
        r_scalar = con.execute(q_scalar).fetchall()
        r_grouped = con.execute(q_grouped).fetchall()
        r_expr = con.execute(q_expr_jit).fetchall()
        tls_after = int(lib.tenzza_runtime_get_disable_specializations_thread())
        stats = _read_stats(lib)
        bin_count = len(list(jit_cache_dir.rglob("*.bin")))
        results["suppressed"][str(threads)] = {{
            "scalar": _enc_rows(r_scalar),
            "grouped": _enc_rows(r_grouped),
            "expr": _enc_rows(r_expr),
            "tls_after": tls_after,
            "stats": stats,
            "bin_count": bin_count,
        }}

    # Restore caller TLS to 0 and prove worker threads (threads=8) cleanly resume BOTH E5 expr & fused-agg JIT.
    prev_restore = lib.tenzza_runtime_set_disable_specializations_thread(0)
    assert prev_restore == 1
    assert lib.tenzza_runtime_get_disable_specializations_thread() == 0

    con.execute("SET threads = 8")
    r_res_scalar = con.execute(q_scalar).fetchall()
    r_res_grouped = con.execute(q_grouped).fetchall()
    r_res_expr = con.execute(q_expr_jit).fetchall()
    stats_mid = _read_stats(lib)
    if stats_mid["rtc_available"] != 0:
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            stats_mid = _read_stats(lib)
            if stats_mid["compile_succeeded"] > 0 and stats_mid["resident_modules"] > 0:
                break
            time.sleep(0.05)
            con.execute(q_expr_jit).fetchall()
        # Run once more on threads=8 to confirm warm JIT cache hit on worker threads.
        r_res_scalar = con.execute(q_scalar).fetchall()
        r_res_grouped = con.execute(q_grouped).fetchall()
        r_res_expr = con.execute(q_expr_jit).fetchall()
    stats_after = _read_stats(lib)
    results["resumed"] = {{
        "scalar": _enc_rows(r_res_scalar),
        "grouped": _enc_rows(r_res_grouped),
        "expr": _enc_rows(r_res_expr),
        "tls_after": int(lib.tenzza_runtime_get_disable_specializations_thread()),
        "stats": stats_after,
        "bin_count": len(list(jit_cache_dir.rglob("*.bin"))),
    }}
finally:
    lib.tenzza_runtime_set_disable_specializations_thread(0)
    con.close()

print("RESULT_JSON:" + json.dumps(results))
"""
    )

    out = _run_isolated_python(
        script,
        env_overrides={
            "TENZZA_E5_FUSED_AGG_MIN_ROWS": "1000",
            "TENZZA_JIT_DISK_CACHE_DIR": str(jit_cache_dir),
        },
    )

    for threads in ("1", "8"):
        entry = out["suppressed"][threads]
        _assert_rows_equal(_norm_rows(entry["scalar"]), exp_scalar, f"tls_suppressed_t{threads}_scalar")
        _assert_rows_equal(_norm_rows(entry["grouped"]), exp_grouped, f"tls_suppressed_t{threads}_grouped")
        _assert_rows_equal(sorted(_norm_rows(entry["expr"])), sorted(exp_expr), f"tls_suppressed_t{threads}_expr")
        assert entry["tls_after"] == 1, f"Caller TLS was clobbered on threads={threads}: {entry}"
        st = entry["stats"]
        assert st["cache_hits"] == 0, f"Unexpected JIT cache_hits on threads={threads}: {st}"
        assert st["cache_misses"] == 0, f"Unexpected JIT cache_misses on threads={threads}: {st}"
        assert st["async_enqueued"] == 0, f"Unexpected JIT async_enqueued on threads={threads}: {st}"
        assert st["compile_succeeded"] == 0, f"Unexpected JIT compile_succeeded on threads={threads}: {st}"
        assert st["resident_modules"] == 0, f"Unexpected JIT resident_modules on threads={threads}: {st}"
        assert entry["bin_count"] == 0, f"Unexpected JIT disk cache files on threads={threads}: {entry}"

    res = out["resumed"]
    _assert_rows_equal(_norm_rows(res["scalar"]), exp_scalar, "tls_resumed_t8_scalar")
    _assert_rows_equal(_norm_rows(res["grouped"]), exp_grouped, "tls_resumed_t8_grouped")
    _assert_rows_equal(sorted(_norm_rows(res["expr"])), sorted(exp_expr), "tls_resumed_t8_expr")
    assert res["tls_after"] == 0, f"Caller TLS not 0 after restore: {res}"
    res_st = res["stats"]
    if res_st["rtc_available"] != 0:
        assert res_st["compile_succeeded"] > 0, f"Worker threads did not resume JIT compile: {res_st}"
        assert res_st["resident_modules"] > 0, f"Worker threads did not retain JIT module: {res_st}"
        assert res_st["cache_hits"] > 0, f"Worker threads did not hit resumed JIT cache: {res_st}"
        assert res["bin_count"] > 0, f"Worker threads did not resume E5 fused-agg disk cache: {res}"


def test_cold_start_rtld_noload_caller_tls_suppression(tmp_path: Path) -> None:
    """Cold-start RTLD_NOLOAD probe: loading libtenzza_engine.so via ctypes.CDLL and
    setting caller TLS=1 BEFORE the very first GPU query (env unset) must suppress E5 JIT
    on worker threads (threads=4) with 0 compiles and 0 cache hits/misses.
    """
    device = _GPU_DEVICE
    assert device is not None
    so_path = PROJECT_ROOT / "engine" / "build" / "libtenzza_engine.so"
    if not so_path.exists():
        pytest.skip("libtenzza_engine.so not present")

    db_path = tmp_path / "cold_start_tls.duckdb"
    jit_cache_dir = tmp_path / "cold_start_jit_cache"
    jit_cache_dir.mkdir(parents=True, exist_ok=True)
    _build_policy_db(db_path, table_name="policy_cold_t", n_rows=8192)

    q_e5 = (
        "SELECT "
        "SUM(((a * 3 + b * 5) - (c * 2)) + "
        "CASE WHEN a > 20 THEN (b * 2 - 5) ELSE (a * 2 + 1) END) AS s1, "
        "COUNT(*) AS cnt "
        "FROM policy_cold_t "
        "WHERE a > 5 AND b < 90 AND ((a + b + c) % 5) <> 0"
    )
    q_expr_jit = (
        "SELECT id, ((a * 7 + b * 3) - (c * 5) + (a * 11 - b * 2) + (c * 3 + 17)) AS v "
        "FROM (SELECT id, a, b, c FROM policy_cold_t UNION ALL SELECT id + 8192 AS id, a, b, c FROM policy_cold_t) u "
        "WHERE (a * 3 + b * 2 - c * 4 + 10) > 5"
    )
    oracle = duckdb.connect(str(db_path), read_only=True, config={"threads": "2"})
    try:
        expected = oracle.execute(q_e5).fetchall()
        expected_expr = oracle.execute(q_expr_jit).fetchall()
    finally:
        oracle.close()

    script = (
        _JIT_STATS_HELPER_SNIPPET
        + f"""
db_path = {str(db_path)!r}
so_path = {str(so_path)!r}
device = {device!r}
jit_cache_dir = Path({str(jit_cache_dir)!r})
q_e5 = {q_e5!r}
q_expr_jit = {q_expr_jit!r}

# Cold-start: load libtenzza_engine.so directly via ctypes.CDLL and set TLS=1
# BEFORE opening any Tenzza connection or running any GPU query.
lib = _load_engine_lib(so_path)
assert lib.tenzza_runtime_get_disable_specializations_thread() == 0
lib.tenzza_runtime_set_disable_specializations_thread(1)
assert lib.tenzza_runtime_get_disable_specializations_thread() == 1

con = tenzza.connect(db_path, mode="gpu", device=device, read_only=True)
try:
    con.execute("SET threads = 4")
    con.execute("SET tenzza_disable_specializations = false")
    r1 = con.execute(q_e5).fetchall()
    r2 = con.execute(q_e5).fetchall()
    r_expr = con.execute(q_expr_jit).fetchall()
    payload = {{
        "r1": _enc_rows(r1),
        "r2": _enc_rows(r2),
        "r_expr": _enc_rows(r_expr),
        "tls_after": int(lib.tenzza_runtime_get_disable_specializations_thread()),
        "stats": _read_stats(lib),
        "bin_count": len(list(jit_cache_dir.rglob("*.bin"))),
    }}
finally:
    lib.tenzza_runtime_set_disable_specializations_thread(0)
    con.close()

print("RESULT_JSON:" + json.dumps(payload))
"""
    )

    out = _run_isolated_python(
        script,
        env_overrides={
            "TENZZA_E5_FUSED_AGG_MIN_ROWS": "1000",
            "TENZZA_JIT_DISK_CACHE_DIR": str(jit_cache_dir),
        },
    )
    _assert_rows_equal(_norm_rows(out["r1"]), expected, "cold_start_rtld_noload_r1")
    _assert_rows_equal(_norm_rows(out["r2"]), expected, "cold_start_rtld_noload_r2")
    _assert_rows_equal(sorted(_norm_rows(out["r_expr"])), sorted(expected_expr), "cold_start_rtld_noload_expr")
    assert out["tls_after"] == 1, f"Cold-start caller TLS was clobbered: {out}"
    st = out["stats"]
    assert st["cache_hits"] == 0, f"Unexpected cold-start JIT cache_hits: {st}"
    assert st["cache_misses"] == 0, f"Unexpected cold-start JIT cache_misses: {st}"
    assert st["async_enqueued"] == 0, f"Unexpected cold-start JIT async_enqueued: {st}"
    assert st["compile_succeeded"] == 0, f"Unexpected cold-start JIT compile_succeeded: {st}"
    assert st["resident_modules"] == 0, f"Unexpected cold-start JIT resident_modules: {st}"
    assert out["bin_count"] == 0, f"Unexpected cold-start JIT disk cache files: {out}"


def test_prepared_statement_rebind_under_caller_tls_suppression(tmp_path: Path) -> None:
    """PREPARE native GPU multi-agg queries with suppression OFF, then set caller TLS=1 and
    EXECUTE them: GuardPreparedPolicy must rebind from Tier2Spec (FusedExprAgg) to Tier1Base
    (StandardAgg) with native GPU execution, 0 JIT activity under TLS=1, exact DuckDB parity,
    and zero routing through retired SubtreeMultiAgg.
    """
    device = _GPU_DEVICE
    assert device is not None
    so_path = PROJECT_ROOT / "engine" / "build" / "libtenzza_engine.so"
    if not so_path.exists():
        pytest.skip("libtenzza_engine.so not present")

    db_path = tmp_path / "prepared_rebind_tls.duckdb"
    jit_cache_dir = tmp_path / "prepared_rebind_jit_cache"
    jit_cache_dir.mkdir(parents=True, exist_ok=True)
    _build_policy_db(db_path, table_name="prep_t", n_rows=8192)

    native_agg_sql = (
        "SELECT g1, COUNT(*) AS c, SUM(val) AS sv "
        "FROM prep_t GROUP BY g1 ORDER BY g1"
    )
    mixed_window_sql = (
        "SELECT g1, c, "
        "SUM(sv) OVER (ORDER BY g1 ASC ROWS BETWEEN g1 PRECEDING AND CURRENT ROW) AS rolling_s "
        "FROM ("
        "  SELECT g1, COUNT(*) AS c, SUM(val) AS sv "
        "  FROM prep_t GROUP BY g1"
        ") g ORDER BY g1 LIMIT 20"
    )
    gpu_e5_agg_sql = (
        "SELECT "
        "(g1 % 7) AS k1, "
        "COUNT(*) AS cnt, "
        "SUM(val) AS sv, "
        "SUM(((a * 3 + b * 5) - (c * 2)) + CASE WHEN a > 20 THEN b ELSE c END) AS se "
        "FROM prep_t "
        "WHERE a >= 5 AND b <= 90 "
        "GROUP BY 1 "
        "ORDER BY 1"
    )

    oracle = duckdb.connect(str(db_path), read_only=True, config={"threads": "2"})
    try:
        exp_native = oracle.execute(native_agg_sql).fetchall()
        exp_mixed = oracle.execute(mixed_window_sql).fetchall()
        exp_gpu_agg = oracle.execute(gpu_e5_agg_sql).fetchall()
    finally:
        oracle.close()

    script = (
        _JIT_STATS_HELPER_SNIPPET
        + f"""
db_path = {str(db_path)!r}
so_path = {str(so_path)!r}
device = {device!r}
jit_cache_dir = Path({str(jit_cache_dir)!r})
native_agg_sql = {native_agg_sql!r}
mixed_window_sql = {mixed_window_sql!r}
gpu_e5_agg_sql = {gpu_e5_agg_sql!r}

lib = _load_engine_lib(so_path)
payload = {{}}

# Part 1: Whole-query E5-eligible multi-agg prepared with suppression OFF, executed with TLS=1.
# Runs first so JIT counters & disk cache start strictly at 0.
con_gpu = tenzza.connect(db_path, mode="gpu", device=device, read_only=True)
try:
    con_gpu.execute("SET threads = 4")
    con_gpu.execute("SET tenzza_profile = true")
    con_gpu.execute("SET tenzza_disable_specializations = false")
    con_gpu.execute("PREPARE p_gpu_agg AS " + gpu_e5_agg_sql)

    lib.tenzza_runtime_set_disable_specializations_thread(1)
    assert lib.tenzza_runtime_get_disable_specializations_thread() == 1

    r_gpu_1 = con_gpu.execute("EXECUTE p_gpu_agg").fetchall()
    r_gpu_2 = con_gpu.execute("EXECUTE p_gpu_agg").fetchall()
    st_gpu = tenzza.status(con_gpu)
    prof_gpu = json.loads(str(con_gpu.execute("SELECT tenzza_last_profile_json()").fetchone()[0]))
    payload["gpu_agg"] = {{
        "rows_1": _enc_rows(r_gpu_1),
        "rows_2": _enc_rows(r_gpu_2),
        "engine": st_gpu["selected_engine"],
        "cpu_fallback": int(st_gpu["cpu_fallback_executions"]),
        "native_execs": int(st_gpu["native_query_executions"]),
        "family": st_gpu["operator_family"],
        "dispatch": prof_gpu.get("dispatch"),
        "aot_gate": prof_gpu.get("aot_gate_class"),
        "tls_after": int(lib.tenzza_runtime_get_disable_specializations_thread()),
        "stats": _read_stats(lib),
        "bin_count": len(list(jit_cache_dir.rglob("*.bin"))),
    }}
finally:
    lib.tenzza_runtime_set_disable_specializations_thread(0)
    con_gpu.close()

# Part 2: Prepared native multi-agg in mode="auto" runs Tier2Spec (TLS=0), then rebinds to
# Tier1Base (TLS=1) cleanly; unsupported dynamic-frame window falls back cleanly without
# retired SubtreeMultiAgg.
con_auto = tenzza.connect(db_path, mode="auto", device=device, read_only=True)
try:
    con_auto.execute("SET threads = 4")
    con_auto.execute("SET tenzza_profile = true")
    con_auto.execute("PREPARE p_native AS " + native_agg_sql)
    con_auto.execute("PREPARE p_mixed AS " + mixed_window_sql)

    r_nat_off = con_auto.execute("EXECUTE p_native").fetchall()
    st_nat_off = tenzza.status(con_auto)
    prof_nat_off = json.loads(str(con_auto.execute("SELECT tenzza_last_profile_json()").fetchone()[0]))

    r_mix_off = con_auto.execute("EXECUTE p_mixed").fetchall()
    st_mix_off = tenzza.status(con_auto)

    st_nat_pre_on = tenzza.status(con_auto)
    stats_before_tls = _read_stats(lib)
    lib.tenzza_runtime_set_disable_specializations_thread(1)
    assert lib.tenzza_runtime_get_disable_specializations_thread() == 1

    r_nat_on = con_auto.execute("EXECUTE p_native").fetchall()
    st_nat_on = tenzza.status(con_auto)
    prof_nat_on = json.loads(str(con_auto.execute("SELECT tenzza_last_profile_json()").fetchone()[0]))
    stats_after_tls = _read_stats(lib)

    r_mix_on = con_auto.execute("EXECUTE p_mixed").fetchall()
    st_mix_on = tenzza.status(con_auto)

    payload["native"] = {{
        "rows_off": _enc_rows(r_nat_off),
        "rows_on": _enc_rows(r_nat_on),
        "engine_off": st_nat_off["selected_engine"],
        "engine_on": st_nat_on["selected_engine"],
        "cpu_fb_off": int(st_nat_off["cpu_fallback_executions"]),
        "cpu_fb_on": int(st_nat_on["cpu_fallback_executions"]),
        "native_off": int(st_nat_off["native_query_executions"]),
        "native_pre_on": int(st_nat_pre_on["native_query_executions"]),
        "native_on": int(st_nat_on["native_query_executions"]),
        "family_off": st_nat_off["operator_family"],
        "family_on": st_nat_on["operator_family"],
        "dispatch_off": prof_nat_off.get("dispatch"),
        "dispatch_on": prof_nat_on.get("dispatch"),
        "aot_gate_off": prof_nat_off.get("aot_gate_class"),
        "aot_gate_on": prof_nat_on.get("aot_gate_class"),
        "tls_after": int(lib.tenzza_runtime_get_disable_specializations_thread()),
        "stats_before_tls": stats_before_tls,
        "stats_after_tls": stats_after_tls,
    }}
    payload["mixed"] = {{
        "rows_off": _enc_rows(r_mix_off),
        "rows_on": _enc_rows(r_mix_on),
        "family_off": st_mix_off["operator_family"],
        "family_on": st_mix_on["operator_family"],
    }}
finally:
    lib.tenzza_runtime_set_disable_specializations_thread(0)
    con_auto.close()

print("RESULT_JSON:" + json.dumps(payload))
"""
    )

    out = _run_isolated_python(
        script,
        env_overrides={
            "TENZZA_E5_FUSED_AGG_MIN_ROWS": "1000",
            "TENZZA_JIT_DISK_CACHE_DIR": str(jit_cache_dir),
        },
    )

    ga = out["gpu_agg"]
    _assert_rows_equal(_norm_rows(ga["rows_1"]), exp_gpu_agg, "prepared_gpu_agg_tls_r1")
    _assert_rows_equal(_norm_rows(ga["rows_2"]), exp_gpu_agg, "prepared_gpu_agg_tls_r2")
    assert ga["engine"] == "tenzza" and ga["cpu_fallback"] == 0 and ga["native_execs"] >= 2, ga
    assert not str(ga["family"]).startswith("subtree_"), ga
    assert ga["dispatch"] == "StandardAgg" and ga["aot_gate"] == "None", ga
    assert ga["tls_after"] == 1
    ga_st = ga["stats"]
    assert ga_st["cache_hits"] == 0, f"Unexpected JIT cache_hits on prepared GPU agg: {ga_st}"
    assert ga_st["cache_misses"] == 0, f"Unexpected JIT cache_misses on prepared GPU agg: {ga_st}"
    assert ga_st["async_enqueued"] == 0, f"Unexpected JIT async_enqueued on prepared GPU agg: {ga_st}"
    assert ga_st["compile_succeeded"] == 0, f"Unexpected JIT compile_succeeded on prepared GPU agg: {ga_st}"
    assert ga_st["resident_modules"] == 0, f"Unexpected JIT resident_modules on prepared GPU agg: {ga_st}"
    assert ga["bin_count"] == 0

    nat = out["native"]
    _assert_rows_equal(_norm_rows(nat["rows_off"]), exp_native, "prepared_native_suppression_off")
    _assert_rows_equal(_norm_rows(nat["rows_on"]), exp_native, "prepared_native_suppression_on")
    assert nat["engine_off"] == "tenzza" and nat["engine_on"] == "tenzza", nat
    assert nat["cpu_fb_off"] == 0 and nat["cpu_fb_on"] == 0, nat
    assert nat["native_off"] >= 1 and nat["native_on"] == nat["native_pre_on"] + 1, nat
    assert not str(nat["family_off"]).startswith("subtree_"), nat
    assert not str(nat["family_on"]).startswith("subtree_"), nat
    assert nat["dispatch_off"] == "FusedExprAgg" and nat["aot_gate_off"] != "None", nat
    assert nat["dispatch_on"] == "StandardAgg" and nat["aot_gate_on"] == "None", nat
    assert nat["tls_after"] == 1
    for metric in ("cache_hits", "cache_misses", "async_enqueued"):
        assert nat["stats_after_tls"][metric] == nat["stats_before_tls"][metric], (
            f"Unexpected JIT activity on {metric} after TLS=1 rebind: {nat}"
        )
    if nat["stats_before_tls"]["async_enqueued"] == 0:
        assert nat["stats_after_tls"]["compile_succeeded"] == nat["stats_before_tls"]["compile_succeeded"], (
            f"Unexpected JIT compile_succeeded after TLS=1 rebind: {nat}"
        )

    mx = out["mixed"]
    _assert_rows_equal(_norm_rows(mx["rows_off"]), exp_mixed, "prepared_mixed_suppression_off")
    _assert_rows_equal(_norm_rows(mx["rows_on"]), exp_mixed, "prepared_mixed_suppression_on")
    assert not str(mx["family_off"]).startswith("subtree_"), mx
    assert not str(mx["family_on"]).startswith("subtree_"), mx


def _build_empty_string_db(db_path: Path, rg_size: int = 1024, num_rgs: int = 4) -> None:
    """Create a multi-RG table containing empty strings, whitespace-only strings, single-'a'
    strings, mixed strings, true SQL NULLs, and an ALL_NULL RowGroup across dict & native VARCHAR.
    """
    n_rows = rg_size * num_rgs
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            """
            CREATE TABLE empty_str_t (
                rid INTEGER NOT NULL,
                s_dict VARCHAR,
                s_native VARCHAR
            )
            """
        )
        con.execute(
            f"""
            INSERT INTO empty_str_t
            SELECT
                i::INTEGER AS rid,
                CASE
                    WHEN (i // {rg_size}) = 2 THEN NULL
                    WHEN i % 7 = 0 THEN NULL
                    WHEN i % 7 = 1 THEN ''
                    WHEN i % 7 = 2 THEN '   '
                    WHEN i % 7 = 3 THEN 'a'
                    WHEN i % 7 = 4 THEN '  AbC  '
                    WHEN i % 7 = 5 THEN 'aaa'
                    ELSE 'hello'
                END AS s_dict,
                CASE
                    WHEN (i // {rg_size}) = 2 THEN NULL
                    WHEN i % 7 = 0 THEN NULL
                    WHEN i % 7 = 1 THEN ''
                    WHEN i % 7 = 2 THEN '   '
                    WHEN i % 7 = 3 THEN 'a'
                    WHEN i % 7 = 4 THEN '  Mix_' || CAST(i % 64 AS VARCHAR) || '  '
                    WHEN i % 7 = 5 THEN 'aaa'
                    ELSE 'val_' || CAST(i % 80 AS VARCHAR)
                END AS s_native
            FROM range({n_rows}) t(i)
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()


def test_empty_string_validity_preservation_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Defensive regression test ensuring empty strings ('', TRIM('   '), LEFT(s, 0),
    SUBSTRING(s, 999), REPLACE('a', 'a', ''), LOWER(''), UPPER('')) strictly preserve
    non-NULL validity (val == '', IS NULL == False, OCTET_LENGTH == 0) alongside true SQL
    NULL across both DuckDB and .tzdb tables and disable_spec=0/1.
    """
    device = _GPU_DEVICE
    assert device is not None
    ref_db = tmp_path / "empty_str_ref.db"
    tzdb_shell = tmp_path / "empty_str_tzdb.db"
    _build_empty_string_db(ref_db, rg_size=1024, num_rgs=4)
    _export_companion_tzdb(ref_db, tzdb_shell, "empty_str_t", device, rg_size=1024)

    expr_cases = [
        ("direct_dict", "s_dict"),
        ("direct_native", "s_native"),
        ("trim_dict", "TRIM(s_dict)"),
        ("trim_native", "TRIM(s_native)"),
        ("left0_dict", "LEFT(s_dict, 0)"),
        ("left0_native", "LEFT(s_native, 0)"),
        ("substr999_dict", "SUBSTRING(s_dict, 999)"),
        ("substr999_native", "SUBSTRING(s_native, 999)"),
        ("replace_a_empty_dict", "REPLACE(s_dict, 'a', '')"),
        ("replace_a_empty_native", "REPLACE(s_native, 'a', '')"),
        ("lower_dict", "LOWER(s_dict)"),
        ("lower_native", "LOWER(s_native)"),
        ("upper_dict", "UPPER(s_dict)"),
        ("upper_native", "UPPER(s_native)"),
        (
            "case_literal_replace_a",
            "CASE WHEN s_dict IS NULL THEN NULL ELSE REPLACE('a', 'a', '') END",
        ),
        (
            "case_literal_lower_empty",
            "CASE WHEN s_dict IS NULL THEN NULL ELSE LOWER('') END",
        ),
        (
            "case_literal_upper_empty",
            "CASE WHEN s_dict IS NULL THEN NULL ELSE UPPER('') END",
        ),
        (
            "case_literal_trim_spaces",
            "CASE WHEN s_dict IS NULL THEN NULL ELSE TRIM('   ') END",
        ),
    ]

    proj_queries = [
        (
            f"proj_{name}",
            f"SELECT rid, ({expr}) IS NULL AS is_null, STRLEN({expr}) AS byte_len, "
            f"({expr}) AS val FROM empty_str_t WHERE rid < 70 ORDER BY rid",
        )
        for name, expr in expr_cases
    ]
    agg_queries = [
        (
            f"agg_{name}",
            f"SELECT COUNT(*), COUNT({expr}), "
            f"SUM(CASE WHEN ({expr}) = '' THEN 1 ELSE 0 END), "
            f"SUM(CASE WHEN ({expr}) IS NULL THEN 1 ELSE 0 END) "
            f"FROM empty_str_t",
        )
        for name, expr in expr_cases[:14]
    ]

    oracle = duckdb.connect(str(ref_db), read_only=True, config={"threads": "2"})
    try:
        exp_proj = {name: oracle.execute(sql).fetchall() for name, sql in proj_queries}
        exp_agg = {name: oracle.execute(sql).fetchall() for name, sql in agg_queries}
    finally:
        oracle.close()

    for disable_spec in ("0", "1"):
        if disable_spec == "1":
            monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1")
        else:
            monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)
        for backend_label, db_path in [("duckdb", ref_db), ("tzdb", tzdb_shell)]:
            con = tenzza.connect(str(db_path), mode="gpu", device=device, read_only=True)
            try:
                for name, sql in proj_queries:
                    actual = con.execute(sql).fetchall()
                    expected = exp_proj[name]
                    ctx = f"{backend_label}/disable_spec={disable_spec}/{name}"
                    _assert_rows_equal(actual, expected, ctx)
                    seen_empty = 0
                    seen_null = 0
                    for (a_rid, a_null, a_len, a_val), (e_rid, e_null, e_len, e_val) in zip(
                        actual, expected
                    ):
                        assert a_rid == e_rid
                        if e_val == "":
                            seen_empty += 1
                            assert a_null is False, f"{ctx}: rid={a_rid} empty string marked NULL"
                            assert a_len == 0, f"{ctx}: rid={a_rid} empty string byte_len={a_len}"
                            assert a_val == "" and a_val is not None and isinstance(a_val, str), (
                                f"{ctx}: rid={a_rid} expected strict '' got {a_val!r}"
                            )
                        elif e_val is None:
                            seen_null += 1
                            assert a_null is True, f"{ctx}: rid={a_rid} NULL marked non-NULL"
                            assert a_len is None, f"{ctx}: rid={a_rid} NULL byte_len={a_len}"
                            assert a_val is None, f"{ctx}: rid={a_rid} expected None got {a_val!r}"
                    assert seen_empty > 0, f"{ctx}: test saw 0 empty-string rows"
                    assert seen_null > 0, f"{ctx}: test saw 0 NULL rows"

                for name, sql in agg_queries:
                    actual = con.execute(sql).fetchall()
                    _assert_rows_equal(
                        actual,
                        exp_agg[name],
                        f"{backend_label}/disable_spec={disable_spec}/{name}",
                    )
            finally:
                con.close()
