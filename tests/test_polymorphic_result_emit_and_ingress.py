# SPDX-License-Identifier: Apache-2.0
"""Phase 2 Slice P2-3 (AC-4.3):
Polymorphic 64K-slab DirectResultEmitCursor, DuckDB Ingress DictionaryVector /
ConstantVector Preservation, and DagCteCache Verified Full-Superset Sharing.

Verifies in BOTH DS=0 (Tier2Spec) and DS=1 (Tier1Base), with 0 CPU fallbacks,
0 evictions, and query_live_bytes == 0:
  1. Polymorphic DirectResultEmitCursor over .tzdb & .duckdb tables mixing
     VARCHAR_DICT_REF / LOCAL_DICT + FIXED_COMP_REF + VARCHAR_NATIVE_REF +
     DeferredLineage + SQLNULL + computed flat columns (verifying
     dict_vector_cols_emitted > 0 and kMaxDictVectorEntries=65536 / 4 MiB
     overcap fallback parity & telemetry).
  2. Lazy 64K-slab streaming over filtered (> 200K rows) tables across 0-row,
     1-row, < 64K, exact 65536, 65537, 131072, and > 200K surviving row counts
     plus early cursor close with 0 VRAM leaks.
  3. DuckDB ingress DictionaryVector & ConstantVector preservation (in-memory,
     Parquet single- & multi-dictionary with NULLs/selection vectors, constant
     VARCHAR/NULL columns, and Arrow DictionaryArray when pyarrow is installed).
  4. DagCteCache verified full-superset sharing across multi-reference CTE
     self-joins and UNION ALL branches (subset vs superset projections,
     reordered projections, disjoint fail-closed branches, and 0 leaks).
"""

from __future__ import annotations

import json
import math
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

_TIER2_LEAK_TOKENS = (
    "join.j1_broadcast",
    "join.j1_smem_broadcast",
    "join.j4_semi_bloom",
    "join.j7_sort_merge_range",
    "join.partitioned_zeromat",
    "sort.tiny_alu_topn",
)


def _require_gpu() -> str:
    dev = detect_gpu_device()
    if dev is None:
        pytest.skip("No GPU device available")
    return str(dev)


def _create_companion_shell_db(shell_db: Path, ref_db: Path, tables: list[str]) -> None:
    ref = duckdb.connect(str(ref_db), read_only=True, config={"threads": "4"})
    schemas: list[tuple[str, str]] = []
    try:
        for tbl in tables:
            cols = ref.execute(f"DESCRIBE {tbl}").fetchall()
            col_defs = ", ".join(
                f'"{c[0]}" {c[1]}' + (" NOT NULL" if c[2] == "NO" else "") for c in cols
            )
            schemas.append((tbl, col_defs))
    finally:
        ref.close()
    shell = duckdb.connect(str(shell_db), config={"threads": "4"})
    try:
        for tbl, col_defs in schemas:
            shell.execute(f"CREATE TABLE {tbl} ({col_defs})")
        shell.execute("CHECKPOINT")
    finally:
        shell.close()


def _export_companion_tzdb(
    device: str, src_db: Path, tzdb_dir: Path, tables: list[str]
) -> Path:
    tzdb_dir.mkdir(parents=True, exist_ok=True)
    shell_db = tzdb_dir / f"{tables[0]}.db"
    _create_companion_shell_db(shell_db, src_db, tables)
    con = tenzza.connect(str(src_db), mode="gpu", device=device)
    try:
        for tbl in tables:
            out_path = tzdb_dir / f"{tbl}.tzdb"
            con.execute(
                f"SELECT * FROM tenzza_write_tzdb(?, '{tbl}', 'SELECT * FROM {tbl}', 'auto')",
                [str(out_path)],
            ).fetchall()
    finally:
        con.close()
    return shell_db


def _memory_stats(con) -> dict[str, int]:
    row = con.execute("SELECT * FROM tenzza_memory_stats()").fetchone()
    cols = [d[0] for d in con.description]
    return {cols[i]: int(row[i]) for i in range(len(cols))}


def _assert_rows_equal(got: list[tuple[Any, ...]], exp: list[tuple[Any, ...]], label: str) -> None:
    assert len(got) == len(exp), f"{label}: row count mismatch got={len(got)} exp={len(exp)}"
    for idx, (gr, er) in enumerate(zip(got, exp)):
        if gr == er:
            continue
        assert len(gr) == len(er), f"{label}: row {idx} arity mismatch"
        for col_i, (gv, ev) in enumerate(zip(gr, er)):
            if isinstance(gv, float) and isinstance(ev, float):
                if math.isnan(gv) and math.isnan(ev):
                    continue
                assert math.isclose(gv, ev, rel_tol=1e-9, abs_tol=1e-9), (
                    f"{label}: row {idx} col {col_i} float mismatch got={gv!r} exp={ev!r}"
                )
            else:
                assert gv == ev, f"{label}: row {idx} col {col_i} mismatch got={gv!r} exp={ev!r}"


def _assert_clean_gpu_query(con, evictions_before: int, disable_spec: bool) -> dict[str, Any]:
    st = tenzza.status(con)
    assert int(st["cpu_fallback_executions"]) == 0, f"Unexpected CPU fallback: {st}"
    storage = tenzza.storage_stats(con)
    assert int(storage["eviction_count"]) == evictions_before, (
        f"Unexpected eviction: before={evictions_before}, after={storage}"
    )
    mem = _memory_stats(con)
    assert mem["query_live_bytes"] == 0, f"VRAM leak: query_live_bytes={mem['query_live_bytes']}"
    assert mem["store_pinned_bytes"] == 0, (
        f"StoreRef pin leak: store_pinned_bytes={mem['store_pinned_bytes']}"
    )
    raw_prof = con.execute("SELECT tenzza_last_profile_json()").fetchone()[0]
    prof = json.loads(raw_prof) if raw_prof else {}
    if disable_spec and raw_prof and (prof.get("nodes") or prof.get("stages")):
        assert prof.get("execution_tier") == "Tier1Base", f"Expected Tier1Base under DS=1: {prof}"
        for tok in _TIER2_LEAK_TOKENS:
            assert tok not in raw_prof, f"Tier-2 token {tok!r} leaked under DS=1: {raw_prof}"
        stages_json = json.dumps(prof.get("stages", []))
        assert "expr.e4_microtile" not in stages_json, f"Tier-2 stage token leaked under DS=1: {stages_json}"
    return prof


def _configure_ds(con, monkeypatch: pytest.MonkeyPatch, disable_spec: bool) -> None:
    if disable_spec:
        monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1")
    else:
        monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)
    con.execute(f"SET tenzza_disable_specializations = {'true' if disable_spec else 'false'}")
    con.execute("SET tenzza_profile = true")


@pytest.fixture(scope="module")
def p2_3_fixture(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    device = _require_gpu()
    base = tmp_path_factory.mktemp("p2_3_emit_ingress")

    # 1. Mixed polymorphic .duckdb + .tzdb tables (260K rows -> > 200K / 4 slabs).
    main_db = base / "poly_main.db"
    con = duckdb.connect(str(main_db), config={"threads": "4"})
    try:
        con.execute(
            """
            CREATE TABLE poly_tbl AS
            SELECT
                CAST(i AS BIGINT) AS id,
                CAST(i % 2000 AS INTEGER) AS fk,
                CASE
                    WHEN i % 23 = 0 THEN NULL
                    WHEN i % 37 = 0 THEN ''
                    ELSE 'cat_' || CAST(i % 64 AS VARCHAR)
                END AS s_dict,
                CASE
                    WHEN i % 29 = 0 THEN NULL
                    ELSE 'https://tenzza.local/u/' || CAST(i AS VARCHAR) || '_payload_0123456789abcdef'
                END AS s_native,
                CASE WHEN i % 17 = 0 THEN NULL ELSE (i % 2 = 0) END AS flag,
                CASE WHEN i % 19 = 0 THEN NULL ELSE CAST((i % 100000) / 100.0 AS DECIMAL(18, 2)) END AS dec_v,
                CASE WHEN i % 31 = 0 THEN NULL ELSE CAST(i * 1000000007 AS HUGEINT) END AS big_v,
                CAST((i * 7) % 1000 AS DOUBLE) / 3.0 AS dbl_v
            FROM range(260000) t(i)
            """
        )
        con.execute(
            """
            CREATE TABLE poly_dim AS
            SELECT
                CAST(i * 2 AS INTEGER) AS dk,
                CASE
                    WHEN i % 13 = 0 THEN NULL
                    ELSE 'dim_grp_' || CAST(i % 32 AS VARCHAR)
                END AS d_dict,
                CAST(i * 11 AS BIGINT) AS d_val
            FROM range(1000) t(i)
            """
        )
        con.execute(
            """
            CREATE TABLE cte_tbl AS
            SELECT
                CAST(i % 64 AS INTEGER) AS k,
                CAST((i * 3) % 500 AS BIGINT) AS v1,
                CAST((i * 7) % 900 AS BIGINT) AS v2,
                CAST((i % 10) - 2 AS INTEGER) AS flag,
                CASE WHEN i % 11 = 0 THEN NULL ELSE 'tag_' || CAST(i % 16 AS VARCHAR) END AS s_tag
            FROM range(100000) t(i)
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()

    tzdb_shell = _export_companion_tzdb(
        device, main_db, base / "tzdb_poly", ["poly_tbl", "poly_dim", "cte_tbl"]
    )

    # 2. Parquet files for under-cap dict, >65536 entry overcap, >4 MiB byte overcap,
    #    and multi-RG distinct-dictionary ingress.
    pq_under = base / "dict_under.parquet"
    pq_over_entries = base / "dict_over_entries.parquet"
    pq_over_bytes = base / "dict_over_bytes.parquet"
    pq_multi_rg = base / "dict_multi_rg.parquet"

    pcon = duckdb.connect(":memory:", config={"threads": "4"})
    try:
        pcon.execute(
            f"""
            COPY (
                SELECT
                    CAST(i AS INTEGER) AS id,
                    CASE
                        WHEN i % 19 = 0 THEN NULL
                        WHEN i % 23 = 0 THEN ''
                        ELSE 'region_' || CAST(i % 128 AS VARCHAR)
                    END AS s
                FROM range(70000) t(i)
            ) TO '{pq_under}' (FORMAT PARQUET, COMPRESSION SNAPPY, ROW_GROUP_SIZE 100000)
            """
        )
        pcon.execute(
            f"""
            COPY (
                SELECT
                    CAST(i AS INTEGER) AS id,
                    CASE
                        WHEN i % 29 = 0 THEN NULL
                        ELSE 'e' || CAST(i % 70000 AS VARCHAR)
                    END AS s
                FROM range(140000) t(i)
            ) TO '{pq_over_entries}' (
                FORMAT PARQUET,
                COMPRESSION SNAPPY,
                ROW_GROUP_SIZE 200000,
                DICTIONARY_SIZE_LIMIT 100000
            )
            """
        )
        pcon.execute(
            f"""
            COPY (
                SELECT
                    CAST(i AS INTEGER) AS id,
                    CASE
                        WHEN i % 23 = 0 THEN NULL
                        ELSE repeat('x', 2200) || '_' || CAST(i % 2500 AS VARCHAR)
                    END AS s
                FROM range(30000) t(i)
            ) TO '{pq_over_bytes}' (FORMAT PARQUET, COMPRESSION SNAPPY, ROW_GROUP_SIZE 100000)
            """
        )
        # Multi-RG Parquet where RG 0 and RG 1 have disjoint dictionaries + NULLs.
        pcon.execute(
            f"""
            COPY (
                SELECT
                    CAST(i AS INTEGER) AS id,
                    CASE
                        WHEN i % 17 = 0 THEN NULL
                        WHEN i < 10000 THEN 'rg0_k_' || CAST(i % 40 AS VARCHAR)
                        ELSE 'rg1_m_' || CAST(i % 55 AS VARCHAR)
                    END AS s
                FROM range(20000) t(i)
            ) TO '{pq_multi_rg}' (FORMAT PARQUET, COMPRESSION SNAPPY, ROW_GROUP_SIZE 10000)
            """
        )
    finally:
        pcon.close()

    return {
        "device": device,
        "main_db": main_db,
        "tzdb_shell": tzdb_shell,
        "pq_under": pq_under,
        "pq_over_entries": pq_over_entries,
        "pq_over_bytes": pq_over_bytes,
        "pq_multi_rg": pq_multi_rg,
    }


# ---------------------------------------------------------------------------
# 1. Polymorphic DirectResultEmitCursor (.tzdb & .duckdb + overcap fallback)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
@pytest.mark.parametrize("storage_kind", ["tzdb", "duckdb"])
def test_polymorphic_result_emit_mixed_columns(
    p2_3_fixture: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    storage_kind: str,
    disable_spec: bool,
) -> None:
    """Verify polymorphic DictionaryVector emission alongside StoreRef, DeferredLineage, SQLNULL, and flat cols."""
    device = p2_3_fixture["device"]
    ref_db = p2_3_fixture["main_db"]
    target_db = p2_3_fixture["tzdb_shell"] if storage_kind == "tzdb" else ref_db

    queries = [
        # Direct multi-column scan mixing VARCHAR_DICT_*/LOCAL_DICT + FIXED_COMP_REF +
        # VARCHAR_NATIVE_REF + BOOL + DECIMAL + computed flat + SQLNULL.
        (
            "poly_unfiltered",
            """
            SELECT
                id,
                s_dict,
                s_native,
                flag,
                dec_v,
                id * 2 + 1 AS computed_flat,
                NULL AS sql_null_col
            FROM poly_tbl
            WHERE id < 90000
            """,
            True,
        ),
        # Filtered scan with lazy filter_bitmask (> 1 slab surviving) + mixed dict/native/fixed/computed.
        (
            "poly_filtered_bitmask",
            """
            SELECT
                id,
                s_dict,
                s_native,
                flag,
                dec_v,
                id + 7 AS calc_id
            FROM poly_tbl
            WHERE id < 150000 AND (id % 2 = 0)
            """,
            True,
        ),
        # Full-type parity check including HUGEINT (I128) + DECIMAL + BOOL + VARCHAR + computed flat.
        (
            "poly_with_i128",
            """
            SELECT
                id,
                s_dict,
                s_native,
                flag,
                dec_v,
                big_v,
                id * 2 + 1 AS computed_flat
            FROM poly_tbl
            WHERE id < 90000
            """,
            storage_kind == "duckdb",
        ),
        # Late-mat LEFT JOIN producing IndexedStoreRef + DeferredLineage + -1 NULL sentinels + dict cols.
        (
            "poly_left_join_deferred",
            """
            SELECT
                f.id,
                f.s_dict,
                f.s_native,
                d.d_dict,
                d.d_val,
                f.id + COALESCE(d.d_val, -1) AS calc_flat
            FROM poly_tbl f
            LEFT JOIN poly_dim d ON f.fk = d.dk
            WHERE f.id < 75000
            ORDER BY f.id ASC
            """,
            True,
        ),
    ]

    ref = duckdb.connect(str(ref_db), read_only=True, config={"threads": "4"})
    try:
        expected = {name: ref.execute(sql).fetchall() for name, sql, _ in queries}
    finally:
        ref.close()

    con = tenzza.connect(str(target_db), read_only=True, mode="gpu", device=device, require_native=True)
    try:
        _configure_ds(con, monkeypatch, disable_spec)
        # Warm resident store cleanly before measuring evictions.
        con.execute("SELECT COUNT(*) FROM poly_tbl").fetchall()
        con.execute("SELECT COUNT(*) FROM poly_dim").fetchall()
        ev_before = int(tenzza.storage_stats(con)["eviction_count"])

        for name, sql, expect_dict_emit in queries:
            got = con.execute(sql).fetchall()
            prof = _assert_clean_gpu_query(con, ev_before, disable_spec)
            if "ORDER BY" not in sql:
                got_cmp = sorted(got, key=lambda r: r[0])
                exp_cmp = sorted(expected[name], key=lambda r: r[0])
            else:
                got_cmp = got
                exp_cmp = expected[name]
            _assert_rows_equal(got_cmp, exp_cmp, f"{storage_kind}:{name}")
            if expect_dict_emit:
                assert int(prof.get("dict_vector_cols_emitted", 0)) >= 1, (
                    f"{storage_kind}:{name} expected dict_vector_cols_emitted >= 1, got {prof}"
                )
    finally:
        con.close()


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
def test_polymorphic_dict_overcap_and_early_close(
    p2_3_fixture: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    disable_spec: bool,
) -> None:
    """Verify 65536-entry / 4 MiB overcap fallback telemetry, mixed sibling columns, and early close."""
    device = p2_3_fixture["device"]
    pq_under = p2_3_fixture["pq_under"]
    pq_over_entries = p2_3_fixture["pq_over_entries"]
    pq_over_bytes = p2_3_fixture["pq_over_bytes"]

    oracle = duckdb.connect(":memory:", config={"threads": "4"})
    try:
        exp_under = oracle.execute(
            f"SELECT id, s, id * 3 AS calc FROM read_parquet('{pq_under}')"
        ).fetchall()
        exp_over_entries = oracle.execute(
            f"SELECT id, s, id + 1 AS calc FROM read_parquet('{pq_over_entries}')"
        ).fetchall()
        exp_over_bytes = oracle.execute(
            f"SELECT id, s, id + 1 AS calc FROM read_parquet('{pq_over_bytes}')"
        ).fetchall()
    finally:
        oracle.close()

    con = tenzza.connect(":memory:", mode="gpu", device=device, require_native=True, cpu_threads=2)
    try:
        _configure_ds(con, monkeypatch, disable_spec)
        ev_before = int(tenzza.storage_stats(con)["eviction_count"])

        # Under-cap with computed sibling column -> dict emitted.
        got_under = con.execute(
            f"SELECT id, s, id * 3 AS calc FROM read_parquet('{pq_under}')"
        ).fetchall()
        prof_under = _assert_clean_gpu_query(con, ev_before, disable_spec)
        _assert_rows_equal(got_under, exp_under, "pq_under")
        assert int(prof_under.get("dict_vector_cols_emitted", 0)) >= 1, prof_under
        assert int(prof_under.get("dict_vector_overcap_fallbacks", 0)) == 0, prof_under

        # Over-cap entries (>65536 distinct, <4 MiB) -> flat fallback with exact telemetry.
        got_entries = con.execute(
            f"SELECT id, s, id + 1 AS calc FROM read_parquet('{pq_over_entries}')"
        ).fetchall()
        prof_entries = _assert_clean_gpu_query(con, ev_before, disable_spec)
        _assert_rows_equal(got_entries, exp_over_entries, "pq_over_entries")
        assert int(prof_entries.get("dict_vector_overcap_fallbacks", 0)) >= 1, prof_entries
        assert int(prof_entries.get("dict_vector_cols_emitted", 0)) == 0, prof_entries

        # Over-cap bytes (>4 MiB, <=65536 distinct) -> flat fallback with exact telemetry.
        got_bytes = con.execute(
            f"SELECT id, s, id + 1 AS calc FROM read_parquet('{pq_over_bytes}')"
        ).fetchall()
        prof_bytes = _assert_clean_gpu_query(con, ev_before, disable_spec)
        _assert_rows_equal(got_bytes, exp_over_bytes, "pq_over_bytes")
        assert int(prof_bytes.get("dict_vector_overcap_fallbacks", 0)) >= 1, prof_bytes
        assert int(prof_bytes.get("dict_vector_cols_emitted", 0)) == 0, prof_bytes

        # Partial cursor fetch + close mid-stream -> 0 VRAM leaks & 0 pinned bytes.
        sub = con.cursor()
        sub.execute(f"SELECT id, s, id * 3 AS calc FROM read_parquet('{pq_under}')")
        partial = sub.fetchmany(25)
        sub.close()
        _assert_rows_equal(partial, exp_under[:25], "pq_under_partial")
        mem = _memory_stats(con)
        assert mem["query_live_bytes"] == 0, f"VRAM leak after early close: {mem}"
        assert mem["store_pinned_bytes"] == 0, f"Store pin leak after early close: {mem}"
    finally:
        con.close()


# ---------------------------------------------------------------------------
# 2. Lazy 64K-Slab Streaming Across Exact Boundary Row Counts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
@pytest.mark.parametrize("storage_kind", ["tzdb", "duckdb"])
def test_lazy_64k_slab_streaming_boundary_row_counts(
    p2_3_fixture: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    storage_kind: str,
    disable_spec: bool,
) -> None:
    """Verify lazy 64K-slab streaming over filtered tables for 0, 1, <64K, 65536, 65537, 131072, and >200K rows."""
    device = p2_3_fixture["device"]
    ref_db = p2_3_fixture["main_db"]
    target_db = p2_3_fixture["tzdb_shell"] if storage_kind == "tzdb" else ref_db

    cases = [
        ("rows_0_zm", "WHERE id < 0", 0),
        ("rows_0_gpu_mask", "WHERE (id * 2 + 1) % 2 = 0", 0),
        ("rows_1", "WHERE id = 12345", 1),
        ("rows_4095", "WHERE id >= 100 AND id < 4195", 4095),
        ("rows_65536", "WHERE id < 65536", 65536),
        ("rows_65537", "WHERE id < 65537", 65537),
        ("rows_131072", "WHERE id < 131072", 131072),
        ("rows_210000", "WHERE id >= 10000 AND id < 220000", 210000),
    ]

    ref = duckdb.connect(str(ref_db), read_only=True, config={"threads": "4"})
    try:
        expected = {}
        for label, where_clause, exp_n in cases:
            sql = (
                "SELECT id, s_dict, s_native, flag, dec_v, big_v, dbl_v "
                f"FROM poly_tbl {where_clause}"
            )
            rows = ref.execute(sql).fetchall()
            assert len(rows) == exp_n
            expected[label] = (sql, rows)
    finally:
        ref.close()

    con = tenzza.connect(str(target_db), read_only=True, mode="gpu", device=device, require_native=True)
    try:
        _configure_ds(con, monkeypatch, disable_spec)
        con.execute("SELECT COUNT(*) FROM poly_tbl").fetchall()
        ev_before = int(tenzza.storage_stats(con)["eviction_count"])

        for label, _, exp_n in cases:
            sql, exp_rows = expected[label]
            got = con.execute(sql).fetchall()
            _assert_clean_gpu_query(con, ev_before, disable_spec)
            assert len(got) == exp_n, f"{storage_kind}:{label}"
            _assert_rows_equal(
                sorted(got, key=lambda r: r[0]),
                sorted(exp_rows, key=lambda r: r[0]),
                f"{storage_kind}:{label}",
            )

        # Early cursor close over >200K filtered result -> 0 leaks & 0 pinned bytes.
        sql_210k, exp_210k = expected["rows_210000"]
        exp_by_id = {r[0]: r for r in exp_210k}
        sub = con.cursor()
        sub.execute(sql_210k)
        head_rows = sub.fetchmany(50)
        sub.close()
        assert len(head_rows) == 50
        _assert_rows_equal(
            head_rows, [exp_by_id[r[0]] for r in head_rows], f"{storage_kind}:early_close_210k"
        )
        mem = _memory_stats(con)
        assert mem["query_live_bytes"] == 0, f"VRAM leak after early close: {mem}"
        assert mem["store_pinned_bytes"] == 0, f"Store pin leak after early close: {mem}"

        # Resident StoreRef streaming pin + deterministic early-close unpin verification.
        sql_pin_210k = (
            "SELECT id, s_dict, s_native, flag, dec_v, dbl_v "
            "FROM poly_tbl WHERE id >= 10000 AND id < 220000"
        )
        # If pyarrow is installed, stream a single 2048-row batch via DuckDB's StreamQueryResult
        # (`fetch_record_batch`) and close early before slab 1 so DirectEmitStorePinGuard is
        # exercised live mid-stream (`store_pinned_bytes > 0`) and on early cursor destruction.
        try:
            import pyarrow  # noqa: F401
            has_pyarrow = True
        except ImportError:
            has_pyarrow = False
        if has_pyarrow:
            sub_stream = con.cursor()
            sub_stream.execute(sql_pin_210k)
            reader = sub_stream.fetch_record_batch(2048)
            first_batch = next(iter(reader))
            assert first_batch.num_rows > 0
            del reader
            sub_stream.close()
            post_mem = _memory_stats(con)
            assert post_mem["query_live_bytes"] == 0, f"VRAM leak after stream early close: {post_mem}"
            assert post_mem["store_pinned_bytes"] == 0, (
                f"StoreRef pin leak after stream early close: {post_mem}"
            )
        else:
            sub_pin = con.cursor()
            sub_pin.execute(sql_pin_210k)
            pin_head = sub_pin.fetchmany(50)
            assert len(pin_head) == 50
            sub_pin.close()
            post_mem = _memory_stats(con)
            assert post_mem["query_live_bytes"] == 0, f"VRAM leak after StoreRef early close: {post_mem}"
            assert post_mem["store_pinned_bytes"] == 0, (
                f"StoreRef pin leak after early close: {post_mem}"
            )
    finally:
        con.close()


# ---------------------------------------------------------------------------
# 3. DuckDB Ingress DictionaryVector & ConstantVector Preservation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
def test_duckdb_ingress_dict_and_constant_vector_preservation(
    p2_3_fixture: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    disable_spec: bool,
) -> None:
    """Verify live DataChunk ingress preservation of ConstantVector & DictionaryVector -> VARCHAR_DICT_TRANSIENT."""
    device = p2_3_fixture["device"]
    pq_under = p2_3_fixture["pq_under"]
    pq_multi_rg = p2_3_fixture["pq_multi_rg"]

    # 3a. Checkpointed DuckDB table with uncommitted MVCC delete: forces live DuckDB MVCC scan
    #     (GpuScanSource::NextDuckDbMvccMorsel -> DataChunkTableUploader) with real DictionaryVectors
    #     and SelectionVector deletes on `c_str` & `s_low`.
    mvcc_db = tmp_path / f"mem_ingress_mvcc_{'ds1' if disable_spec else 'ds0'}.db"
    seed = duckdb.connect(str(mvcc_db), config={"threads": "2"})
    try:
        seed.execute(
            """
            CREATE TABLE mem_ingress AS
            SELECT
                CAST(i AS INTEGER) AS id,
                'const_lbl' AS c_str,
                CAST(NULL AS VARCHAR) AS c_null,
                CASE
                    WHEN i % 13 = 0 THEN NULL
                    WHEN i % 19 = 0 THEN ''
                    ELSE 'dict_val_' || CAST(i % 25 AS VARCHAR)
                END AS s_low
            FROM range(12288) t(i)
            """
        )
        seed.execute("CHECKPOINT")
    finally:
        seed.close()

    con = tenzza.connect(str(mvcc_db), mode="gpu", device=device, require_native=True, cpu_threads=2)
    ref = duckdb.connect(":memory:", config={"threads": "2"})
    try:
        ref.execute(
            """
            CREATE TABLE mem_ingress AS
            SELECT
                CAST(i AS INTEGER) AS id,
                'const_lbl' AS c_str,
                CAST(NULL AS VARCHAR) AS c_null,
                CASE
                    WHEN i % 13 = 0 THEN NULL
                    WHEN i % 19 = 0 THEN ''
                    ELSE 'dict_val_' || CAST(i % 25 AS VARCHAR)
                END AS s_low
            FROM range(12288) t(i)
            """
        )
        # Apply an uncommitted MVCC delete on both connections so DuckDB's seq_scan streams live
        # DictionaryVectors + SelectionVector through NextDuckDbMvccMorsel (not resident store).
        con.execute("DELETE FROM mem_ingress WHERE id = 12287")
        ref.execute("DELETE FROM mem_ingress WHERE id = 12287")

        _configure_ds(con, monkeypatch, disable_spec)
        ev_before = int(tenzza.storage_stats(con)["eviction_count"])

        # Live MVCC DictionaryVector & ConstantVector preservation -> VARCHAR_DICT_TRANSIENT -> DictionaryVector egress.
        for label, sql, min_dict_cols in (
            (
                "mem_ingress_c_str_dict_emit",
                "SELECT id, c_str FROM mem_ingress WHERE id % 3 <> 0",
                1,
            ),
            (
                "mem_ingress_c_str_and_s_low_dict_emit",
                "SELECT id, c_str, c_null, s_low, 'lit_out' AS lit_col FROM mem_ingress WHERE id % 3 <> 0",
                1,
            ),
            # Live DuckDB ConstantVector ingress via EXPRESSION_GET (`VALUES` with constant VARCHAR + NULL).
            (
                "expr_get_constant_vector_varchar",
                "SELECT id, cv, cnull FROM (VALUES (1, 'const_v', CAST(NULL AS VARCHAR)), (2, 'const_v', CAST(NULL AS VARCHAR)), (3, 'const_v', CAST(NULL AS VARCHAR))) t(id, cv, cnull)",
                1,
            ),
        ):
            exp = ref.execute(sql).fetchall()
            got = con.execute(sql).fetchall()
            prof = _assert_clean_gpu_query(con, ev_before, disable_spec)
            _assert_rows_equal(
                sorted(got, key=lambda r: r[0]),
                sorted(exp, key=lambda r: r[0]),
                label,
            )
            assert int(prof.get("dict_vector_cols_emitted", 0)) >= min_dict_cols, (
                f"{label}: expected dict_vector_cols_emitted >= {min_dict_cols}, got {prof}"
            )

        # Live fail-closed ConstantVector mismatch (`VALUES` with changing strings -> TransitionToFlat).
        sql_const_mismatch = (
            "SELECT id, cv FROM (VALUES (1, 'const_a'), (2, 'const_b'), (3, 'const_a')) t(id, cv)"
        )
        exp_cm = ref.execute(sql_const_mismatch).fetchall()
        got_cm = con.execute(sql_const_mismatch).fetchall()
        prof_cm = _assert_clean_gpu_query(con, ev_before, disable_spec)
        _assert_rows_equal(sorted(got_cm, key=lambda r: r[0]), sorted(exp_cm, key=lambda r: r[0]), "expr_get_const_mismatch")
        assert int(prof_cm.get("dict_vector_cols_emitted", 0)) == 0, prof_cm

        # Multi-row-group checkpointed DuckDB table (> 122880 rows = 2 RGs with disjoint Dictionary
        # segments) + uncommitted MVCC delete: exercises LIVE multi-chunk mixed-dictionary
        # TransitionToFlat inside DataChunkTableUploader with exact parity & 0 corruption.
        con.execute(
            """
            CREATE TABLE mvcc_multi_rg_dict AS
            SELECT
                CAST(i AS INTEGER) AS id,
                CASE
                    WHEN i < 122880 THEN 'rg0_str_' || CAST(i % 32 AS VARCHAR)
                    ELSE 'rg1_str_' || CAST(i % 48 AS VARCHAR)
                END AS s_rg_mixed
            FROM range(130000) t(i)
            """
        )
        con.execute("CHECKPOINT")
        con.execute("DELETE FROM mvcc_multi_rg_dict WHERE id = 129999")
        ref.execute(
            """
            CREATE TABLE mvcc_multi_rg_dict AS
            SELECT
                CAST(i AS INTEGER) AS id,
                CASE
                    WHEN i < 122880 THEN 'rg0_str_' || CAST(i % 32 AS VARCHAR)
                    ELSE 'rg1_str_' || CAST(i % 48 AS VARCHAR)
                END AS s_rg_mixed
            FROM range(129999) t(i)
            """
        )
        sql_mvcc_mixed = "SELECT id, s_rg_mixed FROM mvcc_multi_rg_dict WHERE id % 5 = 0"
        exp_mm = ref.execute(sql_mvcc_mixed).fetchall()
        got_mm = con.execute(sql_mvcc_mixed).fetchall()
        prof_mm = _assert_clean_gpu_query(con, ev_before, disable_spec)
        _assert_rows_equal(
            sorted(got_mm, key=lambda r: r[0]),
            sorted(exp_mm, key=lambda r: r[0]),
            "mvcc_multi_rg_mixed_dict_fail_closed",
        )
        assert int(prof_mm.get("dict_vector_cols_emitted", 0)) == 0, prof_mm

        # Ordered & grouped downstream queries over MVCC / Parquet multi-RG inputs.
        for label, sql in (
            (
                "mem_const_and_low_ordered",
                """
                SELECT id, c_str, c_null, s_low, 'lit_out' AS lit_col
                FROM mem_ingress
                WHERE id % 3 <> 0
                ORDER BY id ASC
                """,
            ),
            (
                "mem_const_dict_groupby",
                """
                SELECT c_str, s_low, COUNT(*) AS cnt, SUM(id) AS sum_id
                FROM mem_ingress
                WHERE id >= 1000
                GROUP BY c_str, s_low
                ORDER BY s_low NULLS LAST
                """,
            ),
            (
                "pq_multi_rg_distinct_dicts",
                f"""
                SELECT id, s, 'const_pq' AS tag
                FROM read_parquet('{pq_multi_rg}')
                WHERE id % 2 = 0
                ORDER BY id ASC
                """,
            ),
            (
                "pq_dict_groupby",
                f"""
                SELECT s, COUNT(*) AS cnt
                FROM read_parquet('{pq_under}')
                WHERE id < 50000
                GROUP BY s
                ORDER BY s NULLS LAST
                """,
            ),
        ):
            exp = ref.execute(sql).fetchall()
            got = con.execute(sql).fetchall()
            _assert_clean_gpu_query(con, ev_before, disable_spec)
            _assert_rows_equal(got, exp, label)

        # Live Arrow DictionaryArray ingress:
        # - `s_same`: single 8000-row Arrow DictionaryArray spanning 4 DuckDB 2048-row chunks sharing
        #   one Arrow dictionary buffer -> preserved as VARCHAR_DICT_TRANSIENT (dict_vector_cols_emitted >= 1).
        # - `s_mixed`: 2-chunk Arrow chunked_array with distinct dictionaries -> fail-closed flat upload.
        try:
            import pyarrow as pa  # type: ignore[no-redef]
        except ImportError:
            pa = None
        if pa is not None:
            d0 = pa.array(["alpha", "beta", "gamma", "", "delta"], type=pa.string())
            i0_4k = pa.array([0, 1, None, 2, 3, 4, 0, None] * 500, type=pa.int32())
            i0_8k = pa.array([0, 1, None, 2, 3, 4, 0, None] * 1000, type=pa.int32())
            arr_same = pa.DictionaryArray.from_arrays(i0_8k, d0)
            d1 = pa.array(["omega", "psi", "chi"], type=pa.string())
            i1_4k = pa.array([0, None, 1, 2] * 1000, type=pa.int32())
            arr_mixed = pa.chunked_array(
                [pa.DictionaryArray.from_arrays(i0_4k, d0), pa.DictionaryArray.from_arrays(i1_4k, d1)]
            )
            ids = pa.array(list(range(8000)), type=pa.int32())
            arrow_tbl = pa.table({"id": ids, "s_same": arr_same, "s_mixed": arr_mixed})
            con.register("arrow_dict_tbl", arrow_tbl)
            ref.register("arrow_dict_tbl", arrow_tbl)

            # Unordered projection preserves VARCHAR_DICT_TRANSIENT on `s_same` end-to-end
            # (ORDER BY triggers DuckDB compressed_materialization string packing), while
            # `s_mixed` cleanly falls back to flat with exact parity.
            sql_arrow_preserve = (
                "SELECT id, s_same, s_mixed, 'arrow_const' AS c "
                "FROM arrow_dict_tbl WHERE id % 5 <> 0"
            )
            exp_ap = ref.execute(sql_arrow_preserve).fetchall()
            got_ap = con.execute(sql_arrow_preserve).fetchall()
            prof_ap = _assert_clean_gpu_query(con, ev_before, disable_spec)
            _assert_rows_equal(
                sorted(got_ap, key=lambda r: r[0]),
                sorted(exp_ap, key=lambda r: r[0]),
                "arrow_dict_preserve",
            )
            assert int(prof_ap.get("dict_vector_cols_emitted", 0)) >= 1, (
                f"arrow_dict_preserve: expected dict_vector_cols_emitted >= 1 for s_same, got {prof_ap}"
            )

            for label, sql in (
                (
                    "arrow_dict_select_ordered",
                    "SELECT id, s_same, s_mixed, 'arrow_const' AS c FROM arrow_dict_tbl WHERE id % 5 <> 0 ORDER BY id",
                ),
                (
                    "arrow_dict_agg",
                    "SELECT s_same, s_mixed, COUNT(*) AS cnt FROM arrow_dict_tbl GROUP BY s_same, s_mixed ORDER BY s_same NULLS LAST, s_mixed NULLS LAST",
                ),
            ):
                exp = ref.execute(sql).fetchall()
                got = con.execute(sql).fetchall()
                _assert_clean_gpu_query(con, ev_before, disable_spec)
                _assert_rows_equal(got, exp, label)
    finally:
        con.close()
        ref.close()


# ---------------------------------------------------------------------------
# 4. DagCteCache Verified Full-Superset Sharing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("disable_spec", [False, True], ids=["DS0", "DS1"])
@pytest.mark.parametrize("storage_kind", ["tzdb", "duckdb"])
def test_dag_cte_cache_superset_sharing(
    p2_3_fixture: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    storage_kind: str,
    disable_spec: bool,
) -> None:
    """Verify DagCteCache superset sharing across CTE self-joins & UNION ALL (0 leaks, exact parity)."""
    device = p2_3_fixture["device"]
    ref_db = p2_3_fixture["main_db"]
    target_db = p2_3_fixture["tzdb_shell"] if storage_kind == "tzdb" else ref_db

    # 4a. CTE self-join: branch A projects subset (k, cnt, s1), branch B projects superset (k, cnt, s1, s2).
    sql_self_join_sub_sup = """
        WITH cte AS (
            SELECT
                k,
                COUNT(*) AS cnt,
                SUM(v1) AS s1,
                SUM(v2) AS s2
            FROM cte_tbl
            WHERE flag >= 0
            GROUP BY k
        )
        SELECT
            a.k,
            a.cnt AS a_cnt,
            a.s1 AS a_s1,
            b.cnt AS b_cnt,
            b.s1 AS b_s1,
            b.s2 AS b_s2
        FROM cte a
        JOIN cte b ON a.k = ((b.k + 1) % 64)
        ORDER BY a.k ASC
    """

    # 4b. Reversed join order & reordered column subset: branch A projects superset, branch B projects (k, s2, cnt).
    sql_self_join_sup_reordered = """
        WITH cte AS (
            SELECT
                k,
                COUNT(*) AS cnt,
                SUM(v1) AS s1,
                SUM(v2) AS s2
            FROM cte_tbl
            WHERE flag >= 0
            GROUP BY k
        )
        SELECT
            a.k,
            a.cnt AS a_cnt,
            a.s1 AS a_s1,
            a.s2 AS a_s2,
            b.s2 AS b_s2,
            b.cnt AS b_cnt
        FROM cte a
        JOIN cte b ON a.k = ((b.k + 3) % 64)
        ORDER BY a.k ASC
    """

    # 4c. 3-way UNION ALL where Branch 1 is full superset (k, cnt, s1, s2),
    #     Branch 2 projects subset (k, cnt, s1), and Branch 3 projects subset (k, s2).
    sql_union_superset_first = """
        SELECT 1 AS br, k, CAST(COUNT(*) + SUM(v1) + SUM(v2) AS BIGINT) AS metric
        FROM cte_tbl WHERE flag >= 0 GROUP BY k
        UNION ALL
        SELECT 2 AS br, k, CAST(COUNT(*) + SUM(v1) AS BIGINT) AS metric
        FROM cte_tbl WHERE flag >= 0 GROUP BY k
        UNION ALL
        SELECT 3 AS br, k, CAST(SUM(v2) AS BIGINT) AS metric
        FROM cte_tbl WHERE flag >= 0 GROUP BY k
        ORDER BY br ASC, k ASC
    """

    # 4d. 3-way UNION ALL where a strict subset appears FIRST, followed by full superset, followed by subset.
    sql_union_subset_first = """
        SELECT 1 AS br, k, CAST(SUM(v1) AS BIGINT) AS metric
        FROM cte_tbl WHERE flag >= 0 GROUP BY k
        UNION ALL
        SELECT 2 AS br, k, CAST(COUNT(*) + SUM(v1) + SUM(v2) AS BIGINT) AS metric
        FROM cte_tbl WHERE flag >= 0 GROUP BY k
        UNION ALL
        SELECT 3 AS br, k, CAST(COUNT(*) + SUM(v2) AS BIGINT) AS metric
        FROM cte_tbl WHERE flag >= 0 GROUP BY k
        ORDER BY br ASC, k ASC
    """

    # 4e. Disjoint aggregate branches (neither is a full superset -> fail-closed cleanly, 0 corruption).
    sql_union_disjoint_fail_closed = """
        SELECT 1 AS br, k, CAST(SUM(v1) AS BIGINT) AS metric
        FROM cte_tbl WHERE flag >= 0 GROUP BY k
        UNION ALL
        SELECT 2 AS br, k, CAST(SUM(v2) AS BIGINT) AS metric
        FROM cte_tbl WHERE flag >= 0 GROUP BY k
        ORDER BY br ASC, k ASC
    """

    # 4f. Non-aggregate CTE self-join with subset (k, v1) vs superset (k, v1, v2, s_tag) + filter.
    sql_non_agg_cte_self_join = """
        WITH cte AS (
            SELECT k, v1, v2, s_tag
            FROM cte_tbl
            WHERE flag = 1 AND v1 < 40
        )
        SELECT
            a.k,
            COUNT(*) AS pair_cnt,
            SUM(a.v1) AS sum_a_v1,
            SUM(b.v1 + b.v2) AS sum_b_v12,
            COUNT(b.s_tag) AS non_null_tags
        FROM cte a
        JOIN cte b ON a.k = b.k AND a.v1 = b.v1
        GROUP BY a.k
        ORDER BY a.k ASC
    """

    queries = [
        ("self_join_sub_sup", sql_self_join_sub_sup, False),
        ("self_join_sup_reordered", sql_self_join_sup_reordered, False),
        ("union_superset_first", sql_union_superset_first, True),
        ("union_subset_first", sql_union_subset_first, False),
        ("union_disjoint_fail_closed", sql_union_disjoint_fail_closed, False),
        ("non_agg_cte_self_join", sql_non_agg_cte_self_join, False),
    ]

    ref = duckdb.connect(str(ref_db), read_only=True, config={"threads": "4"})
    try:
        expected = {name: ref.execute(sql).fetchall() for name, sql, _ in queries}
    finally:
        ref.close()

    con = tenzza.connect(str(target_db), read_only=True, mode="gpu", device=device, require_native=True)
    try:
        _configure_ds(con, monkeypatch, disable_spec)
        con.execute("SELECT COUNT(*) FROM cte_tbl").fetchall()
        ev_before = int(tenzza.storage_stats(con)["eviction_count"])

        for name, sql, check_single_agg_exec in queries:
            got = con.execute(sql).fetchall()
            prof = _assert_clean_gpu_query(con, ev_before, disable_spec)
            _assert_rows_equal(got, expected[name], f"{storage_kind}:{name}")
            if check_single_agg_exec:
                # Branch 1 (superset) caches the aggregate; Branches 2 & 3 hit DagCteCache O(1)
                # so the underlying scan subtree executes strictly ONCE instead of 3 times.
                nodes = prof.get("nodes", [])
                scan_nodes = [
                    n for n in nodes if str(n.get("op", "")) in ("SEQ_SCAN", "DIRECT_STORAGE_SCAN")
                ]
                assert len(scan_nodes) <= 1, (
                    f"{storage_kind}:{name} expected superset sharing to execute <=1 scan, got {scan_nodes}"
                )
    finally:
        con.close()
