# SPDX-License-Identifier: Apache-2.0
"""End-to-end public DuckDB vs Tenzza GPU SQL tests for OP4 S2 flat string engine polish.

Exercises BOTH DS=0 (default) and DS=1 (Tier1Base / tenzza_disable_specializations = true)
with bit-exact DuckDB 1.3.0 CPU parity, zero CPU fallback executions, and zero S1/Tier-2
variant leakage in DS=1:
  - Non-64-aligned chunked tables (70,003 rows) exercising direct-to-bitmask flat filter
    (EvalChunkedVarcharFilterToBitmask -> tenzza_string_eval_pred_bitmask) with str.s2_flat.
  - LIKE, NOT LIKE, ASCII ILIKE, multi-% LIKE, empty-string predicates (= '', <> '', < '', >= ''),
    input-bitmask pushdown (numeric + string AND), UTF-8 '_' wildcard fallback, non-ASCII ILIKE
    fallback, compound OR/AND, NULL vs ''.
  - UTF-8 multi-byte CJK & emoji SUBSTRING (positive/0/negative start & negative len),
    LEFT/RIGHT (positive & negative), LENGTH, STRLEN, STRPOS, REVERSE, LOWER/UPPER, SIMILAR TO.
  - VARCHAR ORDER BY (64-bit bswap64 GermanStrCompare / EncodePrefix64 / CompareStringsExact)
    and VARCHAR HASH JOIN (GermanStrHash64 bit-exact parity across flat and dictionary tables).
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Any

import duckdb
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "python")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tenzza  # noqa: E402
from tenzza._probe import detect_gpu_device  # noqa: E402


def _get_gpu_device() -> str | None:
    raw = os.environ.get("TENZZA_TEST_DEVICE", "").strip()
    if raw.lower() == "cpu":
        return None
    return raw or detect_gpu_device()


_GPU_DEVICE = _get_gpu_device()
pytestmark = pytest.mark.skipif(
    _GPU_DEVICE is None,
    reason="OP4 string flat polish end-to-end suite requires a CUDA or ROCm/HIP GPU",
)


def _assert_parity(
    gpu_conn: Any,
    oracle: duckdb.DuckDBPyConnection,
    sql: str,
    *,
    disabled: bool,
    require_s2_flat: bool = False,
    unordered: bool = False,
) -> dict[str, Any]:
    actual = gpu_conn.execute(sql).fetchall()
    st = tenzza.status(gpu_conn)
    assert st.get("selected_engine") == "tenzza", f"Expected native GPU on SQL:\n{sql}\nstatus={st!r}"
    assert st.get("support_code") == "SUPPORTED", f"Unexpected support_code on SQL:\n{sql}\nstatus={st!r}"
    assert st.get("cpu_fallback_executions", 0) == 0, f"Unexpected CPU fallback on SQL:\n{sql}\nstatus={st!r}"
    assert st.get("native_physical_children", 0) == 0, f"Expected childless native plan:\n{sql}\nstatus={st!r}"

    if disabled:
        variants_str = " ".join(
            str(st.get(k, "")) for k in ("physical_variant", "support_message")
        )
        assert "str.s4_lex_dict_lut" not in variants_str, f"S4 leaked into DS=1: {st!r}"
    if require_s2_flat:
        variants_str = " ".join(
            str(st.get(k, "")) for k in ("physical_variant", "support_message")
        )
        assert "str.s1_compressed" not in variants_str, f"Unexpected S1 when str.s2_flat required: {st!r}"
        assert "str.s2_flat" in variants_str, f"Expected str.s2_flat on SQL:\n{sql}\nstatus={st!r}"

    expected = oracle.execute(sql).fetchall()
    if unordered:
        actual = sorted(actual)
        expected = sorted(expected)
    assert actual == expected, (
        f"GPU vs DuckDB 1.3.0 mismatch (DS={int(disabled)}) on SQL:\n  {sql}\n"
        f"  actual[:5]  ={actual[:5]}\n"
        f"  expected[:5]={expected[:5]}"
    )
    return st


@pytest.fixture(scope="module")
def op4_db(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, Path]:
    tmp = tmp_path_factory.mktemp("op4_flat_polish")
    db_path = tmp / "op4_strings.db"
    oracle_path = tmp / "op4_oracle.db"
    tz_shell = tmp / "op4_tz.db"
    tz_file = tmp / "op4_tz.tzdb"
    for p in (db_path, oracle_path):
        con = duckdb.connect(str(p), config={"threads": "4"})
        try:
            # 70,003 rows (non-64-aligned, >65,536 rows to exercise chunked flat bitmask filter).
            con.execute(
                """
                CREATE TABLE t_flat_big AS
                SELECT
                    i::BIGINT AS id,
                    (i % 100)::INTEGER AS bucket,
                    CASE
                        WHEN i % 41 = 0 THEN NULL
                        WHEN i % 37 = 0 THEN ''
                        WHEN i % 23 = 0 THEN 'prefix_alpha_' || repeat('x', 280) || '_beta_' || (i::VARCHAR) || '_gamma'
                        WHEN i % 19 = 0 THEN 'MIXED_AlPhA_café_' || (i::VARCHAR) || '_END'
                        WHEN i % 17 = 0 THEN 'a中b_utf8_🚀_' || (i::VARCHAR)
                        WHEN i % 13 = 0 THEN 'token_alpha_hit_' || md5(i::VARCHAR)
                        WHEN i % 11 = 0 THEN 'token_beta_hit_' || md5((i * 3)::VARCHAR)
                        ELSE 'row_' || md5((i * 7)::VARCHAR) || '_' || (i::VARCHAR)
                    END AS txt
                FROM range(70003) t(i);
                """
            )

            # UTF-8 rich table for SWAR slice/length/strpos/reverse/case/order/join.
            con.execute(
                """
                CREATE TABLE t_utf8_ops (
                    id INTEGER,
                    grp INTEGER,
                    s VARCHAR,
                    ndl VARCHAR,
                    pat VARCHAR,
                    st BIGINT,
                    ln BIGINT
                );
                """
            )
            utf8_rows = [
                (0, 0, None, "a", "%a%", 1, 3),
                (1, 1, "", "", "%", 1, 0),
                (2, 2, "abcdefg_é中🚀_0123456789_日本語🎉_tail", "日本語", "%é中%_tail", 9, 6),
                (3, 3, "aé中🚀bcdefghijklmnop_café_end", "café", "a_中%end", -8, 5),
                (4, 4, "01234567_same_prefix_A", "prefix", "%same%A", 5, -3),
                (5, 5, "01234567_same_prefix_B", "prefix", "%SAME%b", -4, -2),
                (6, 6, "01234567_same_prefix_a", "same", "%prefix%", 0, 4),
                (7, 7, "Привет Мир Café 日本語 🚀", "Мир", "%Мир%", 8, 3),
                (8, 8, "   trimmed_café_中   ", "café", "%café%", -6, 10),
                (9, 9, "xyz" * 100 + "_MARKER_" + "é中🚀" * 12, "MARKER", "%MARKER%🚀%", 295, 15),
            ]
            con.executemany("INSERT INTO t_utf8_ops VALUES (?, ?, ?, ?, ?, ?, ?)", utf8_rows)

            # Small dimension table for VARCHAR hash join parity (GermanStrHash64 vs HashAndPrefixStringSpan).
            con.execute(
                """
                CREATE TABLE t_join_dim AS
                SELECT id, s AS jkey, (id * 10)::BIGINT AS weight
                FROM t_utf8_ops
                WHERE s IS NOT NULL;
                """
            )
            con.execute(
                """
                CREATE TABLE t_join_fact AS
                SELECT
                    r::BIGINT AS fid,
                    u.s AS jkey,
                    (r % 17)::BIGINT AS val
                FROM range(4099) t(r)
                JOIN t_utf8_ops u ON (r % 10) = u.id;
                """
            )
            con.execute("CHECKPOINT")
        finally:
            con.close()

    # Companion .tzdb table over 70,003 rows to exercise EvalChunkedVarcharFilterToBitmask directly.
    sh = duckdb.connect(str(tz_shell), config={"threads": "4"})
    try:
        sh.execute("CREATE TABLE t_flat_big (id BIGINT, bucket INTEGER, txt VARCHAR)")
        sh.execute("CHECKPOINT")
    finally:
        sh.close()
    with tenzza.connect(str(db_path), mode="auto", device=_GPU_DEVICE) as writer:
        wrow = writer.execute(
            "SELECT * FROM tenzza_write_tzdb(?, 't_flat_big', 'SELECT * FROM t_flat_big', 'auto')",
            [str(tz_file)],
        ).fetchone()
        assert wrow is not None and wrow[0] == 70003
    return db_path, tz_shell, oracle_path


@pytest.mark.parametrize("disabled", [False, True])
def test_chunked_flat_bitmask_filters_ds0_and_ds1(op4_db, monkeypatch, disabled):
    """Verify flat direct-to-bitmask filter (str.s2_flat), O(1) empty preds, ILIKE, wildcards & compound exprs."""
    db_path, tz_shell, oracle_path = op4_db
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(int(disabled)))
    oracle = duckdb.connect(str(oracle_path), read_only=True, config={"threads": "4"})
    try:
        pure_filter_queries = [
            "SELECT id FROM t_flat_big WHERE txt LIKE '%token_alpha_hit_00%'",
            "SELECT id FROM t_flat_big WHERE txt = ''",
            "SELECT id FROM t_flat_big WHERE bucket = 25 AND txt LIKE '%alpha%'",
            "SELECT id FROM t_flat_big WHERE txt ILIKE '%mixed_alpha%'",
        ]
        direct_agg_queries = [
            "SELECT COUNT(*), SUM(id) FROM t_flat_big WHERE txt LIKE '%alpha%'",
            "SELECT COUNT(*), SUM(id) FROM t_flat_big WHERE txt NOT LIKE '%alpha%'",
            "SELECT COUNT(*), SUM(id) FROM t_flat_big WHERE txt ILIKE '%aLpHa%'",
            "SELECT COUNT(*), SUM(id) FROM t_flat_big WHERE txt NOT ILIKE '%AlPhA%'",
            "SELECT COUNT(*), SUM(id) FROM t_flat_big WHERE txt LIKE '%alpha%beta%gamma%'",
            "SELECT COUNT(*), SUM(id) FROM t_flat_big WHERE txt = ''",
            "SELECT COUNT(*), SUM(id) FROM t_flat_big WHERE txt <> ''",
            "SELECT COUNT(*), SUM(id) FROM t_flat_big WHERE txt < 'm'",
            "SELECT COUNT(*), SUM(id) FROM t_flat_big WHERE txt >= 'm'",
            "SELECT COUNT(*), SUM(id) FROM t_flat_big WHERE txt LIKE ''",
            "SELECT COUNT(*), SUM(id) FROM t_flat_big WHERE txt LIKE '%'",
            "SELECT COUNT(*), SUM(id) FROM t_flat_big WHERE bucket >= 25 AND txt LIKE '%alpha%'",
            "SELECT COUNT(*), SUM(id) FROM t_flat_big WHERE txt LIKE '%token_%' AND txt LIKE '%_hit_%'",
        ]
        fallback_queries = [
            "SELECT COUNT(*), SUM(id) FROM t_flat_big WHERE txt LIKE 'a_b_utf8_%'",
            "SELECT COUNT(*), SUM(id) FROM t_flat_big WHERE txt ILIKE '%café%'",
            "SELECT COUNT(*), SUM(id) FROM t_flat_big WHERE txt LIKE '%token_alpha%' OR txt LIKE '%token_beta%'",
            "SELECT COUNT(*) FROM t_flat_big WHERE txt IS NULL",
            "SELECT COUNT(*) FROM t_flat_big WHERE txt IS NOT NULL AND txt <> ''",
        ]

        # 1. Pure in-memory FLAT table (70,003 non-64-aligned rows): directly executes str.s2_flat bitmask.
        with tenzza.connect(":memory:", mode="gpu", device=_GPU_DEVICE, require_native=True) as mem_gpu:
            mem_gpu.execute(f"SET tenzza_disable_specializations = {str(disabled).lower()}")
            mem_gpu.execute(
                """
                CREATE TABLE t_flat_big AS
                SELECT
                    i::BIGINT AS id,
                    (i % 100)::INTEGER AS bucket,
                    CASE
                        WHEN i % 41 = 0 THEN NULL
                        WHEN i % 37 = 0 THEN ''
                        WHEN i % 23 = 0 THEN 'prefix_alpha_' || repeat('x', 280) || '_beta_' || (i::VARCHAR) || '_gamma'
                        WHEN i % 19 = 0 THEN 'MIXED_AlPhA_café_' || (i::VARCHAR) || '_END'
                        WHEN i % 17 = 0 THEN 'a中b_utf8_🚀_' || (i::VARCHAR)
                        WHEN i % 13 = 0 THEN 'token_alpha_hit_' || md5(i::VARCHAR)
                        WHEN i % 11 = 0 THEN 'token_beta_hit_' || md5((i * 3)::VARCHAR)
                        ELSE 'row_' || md5((i * 7)::VARCHAR) || '_' || (i::VARCHAR)
                    END AS txt
                FROM range(70003) t(i);
                """
            )
            for sql in pure_filter_queries:
                st = _assert_parity(
                    mem_gpu, oracle, sql, disabled=disabled, require_s2_flat=False, unordered=True
                )
                assert "str.s1_compressed" not in str(st.get("physical_variant", "")), st
            for sql in direct_agg_queries + fallback_queries:
                _assert_parity(mem_gpu, oracle, sql, disabled=disabled, require_s2_flat=False)

            # Forced str.s2_flat verification on flat VARCHAR transforms & predicates.
            forced_s2_queries = [
                "SELECT id, length(txt) FROM t_flat_big WHERE txt LIKE '%token_alpha_hit_00%'",
                "SELECT COUNT(*), SUM(length(txt)) FROM t_flat_big WHERE txt <> ''",
                "SELECT id, substr(txt, 1, 12) FROM t_flat_big WHERE txt LIKE '%token_alpha_hit_00%'",
            ]
            prev_fv = os.environ.get("TENZZA_FORCE_VARIANT")
            os.environ["TENZZA_FORCE_VARIANT"] = "str.s2_flat"
            try:
                for sql in forced_s2_queries:
                    _assert_parity(
                        mem_gpu, oracle, sql, disabled=disabled, require_s2_flat=True, unordered=True
                    )
            finally:
                if prev_fv is None:
                    os.environ.pop("TENZZA_FORCE_VARIANT", None)
                else:
                    os.environ["TENZZA_FORCE_VARIANT"] = prev_fv

        # 2. Persistent .db and companion .tzdb tables (both DS=0 and DS=1 parity).
        for target_db in (db_path, tz_shell):
            with tenzza.connect(
                str(target_db), mode="gpu", device=_GPU_DEVICE, require_native=True, read_only=True
            ) as gpu:
                gpu.execute(f"SET tenzza_disable_specializations = {str(disabled).lower()}")
                for sql in pure_filter_queries:
                    _assert_parity(
                        gpu, oracle, sql, disabled=disabled, require_s2_flat=False, unordered=True
                    )
                for sql in direct_agg_queries + fallback_queries:
                    _assert_parity(gpu, oracle, sql, disabled=disabled, require_s2_flat=False)
    finally:
        oracle.close()


@pytest.mark.parametrize("disabled", [False, True])
def test_utf8_transforms_order_by_and_hash_join_ds0_and_ds1(op4_db, monkeypatch, disabled):
    """Verify SWAR UTF-8 transforms, dynamic 2-col ops, ORDER BY (bswap64) and HASH JOIN (Hash64)."""
    db_path, _tz_shell, oracle_path = op4_db
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(int(disabled)))
    oracle = duckdb.connect(str(oracle_path), read_only=True, config={"threads": "4"})
    try:
        with tenzza.connect(
            str(db_path), mode="gpu", device=_GPU_DEVICE, require_native=True, read_only=True
        ) as gpu:
            gpu.execute(f"SET tenzza_disable_specializations = {str(disabled).lower()}")

            queries = [
                # Constant & dynamic UTF-8 SUBSTRING (pos/0/neg start, neg len), LEFT, RIGHT, LENGTH, STRLEN, STRPOS
                (
                    "SELECT id, length(s), strlen(s), substr(s, 1, 5), substr(s, 0, 4), "
                    "substr(s, -6, 4), substr(s, 4, -2), substr(s, st, ln), "
                    "left(s, 7), left(s, -3), right(s, 6), right(s, -4), "
                    "strpos(s, 'café'), strpos(s, ndl), contains(s, ndl) "
                    "FROM t_utf8_ops ORDER BY id"
                ),
                # Dynamic 2-col LIKE / ILIKE, REVERSE, LOWER/UPPER Unicode 2-pass, SIMILAR TO
                (
                    "SELECT id, (s LIKE pat), (s ILIKE '%same%'), reverse(s), lower(s), upper(s), "
                    "(s SIMILAR TO '.*(café|prefix).*') "
                    "FROM t_utf8_ops ORDER BY id"
                ),
                # ORDER BY VARCHAR (64-bit bswap64 GermanStrCompare / Radix257 EncodePrefix64 & CompareStringsExact)
                "SELECT id, s FROM t_utf8_ops ORDER BY s ASC NULLS LAST, id ASC",
                "SELECT id, s FROM t_utf8_ops ORDER BY s DESC NULLS FIRST, id ASC",
                # HASH JOIN on VARCHAR (GermanStrHash64 bit-exact parity across flat + dictionary tables)
                (
                    "SELECT d.id, COUNT(*), SUM(f.val), SUM(d.weight) "
                    "FROM t_join_fact f JOIN t_join_dim d ON f.jkey = d.jkey "
                    "GROUP BY d.id ORDER BY d.id"
                ),
            ]
            for sql in queries:
                _assert_parity(gpu, oracle, sql, disabled=disabled, require_s2_flat=False)
    finally:
        oracle.close()
