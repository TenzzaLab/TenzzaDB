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

import os
import re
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
