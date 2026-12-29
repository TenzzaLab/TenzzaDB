# SPDX-License-Identifier: Apache-2.0
"""Differential GPU vs live DuckDB 1.3.0 tests for generalized REGEXP_REPLACE capture (AC-5.2, AC-5.3).

Covers every WS5 / AC-5.2 & AC-5.3 requirement:
  - All 7+ required anchored delimited capture patterns on BOTH:
      * Read-only checkpointed DuckDB tables with BOTH FSST-compressed AND dictionary-encoded segments
        (mode='gpu', require_native=True, 0 fallbacks)
      * Writable / in-memory tables via String Engine S1/S2/S4 _v2 (mode='auto', 0 fallbacks)
  - Patterns tested:
      1. ^https?://(?:www\\.)?([^/]+)/.*$ -> \\1
      2. ^https://([^/]+)/.*$ -> \\1
      3. ^ftp://(?:pub\\.)?([^/]+)/.*$ -> \\1
      4. ^/([^/]+)/.*$ -> \\1
      5. ^([^@]+)@.*$ -> \\1  (INCLUDING MIN(col) aggregate with short keys < 7 bytes!)
      6. ^user:([^-]+)-.*$ -> \\1
      7. ^a?([^/]+)/.*$ -> \\1 AND ^a?b?([^/]+)/.*$ -> \\1 (prefix backtracking!)
  - Edge cases: non-matching rows unchanged, opt_prefix backtrack (http://www./a -> 'www.'),
    empty strings, NULLs, UTF-8 multi-byte chars, '\\n' before and after delimiter,
    sequential queries Pattern A -> Pattern B on the SAME column (proving zero VarcharHashIndex
    poisoning), and two distinct regexes on the SAME column in ONE query.
  - General GPU regex native parity:
      * Thompson-NFA capture shapes (mode='gpu', require_native=True): port capture
        (`port_group`), opt_lit containing stop_char (`opt_lit_has_stop`), and delim != stop
        (`delim_ne_stop`).
      * Out-of-range capture reference (`replacement '\\2'` against 1 capture, single and global
        `'g'` forms) leaving input unchanged with exact DuckDB parity in mode='auto' and strict
        mode='gpu' across DS=0/1 with 0 CPU fallbacks and 0 host scalar rows.
  - AC-5.3 unsupported patterns failing closed cleanly to DuckDB in mode='auto' (100% parity)
    and raising in strict mode='gpu' (require_native=True): unicode property class (`\\p{L}`),
    non-binary collation (`COLLATE NOCASE`).
"""

from __future__ import annotations

import ctypes
import math
import os
from pathlib import Path
import re
import sys
from typing import Any

import duckdb
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "python")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tenzza  # noqa: E402

def _open_pure_oracle(db_path: Path) -> duckdb.DuckDBPyConnection:
    import shutil
    oracle_path = db_path.with_name(db_path.stem + "_oracle" + db_path.suffix)
    if not oracle_path.exists():
        shutil.copy2(db_path, oracle_path)
    return duckdb.connect(str(oracle_path), read_only=True, config={"threads": "4"})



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
    reason="Generalized REGEXP_REPLACE differential suite requires a CUDA or ROCm/HIP GPU",
)

SUPPORTED_PATTERNS = [
    ("url_default", r"^https?://(?:www\.)?([^/]+)/.*$"),
    ("https_only", r"^https://([^/]+)/.*$"),
    ("ftp_opt_pub", r"^ftp://(?:pub\.)?([^/]+)/.*$"),
    ("leading_slash", r"^/([^/]+)/.*$"),
    ("email_local", r"^([^@]+)@.*$"),
    ("user_dash", r"^user:([^-]+)-.*$"),
    ("opt_a_backtrack", r"^a?([^/]+)/.*$"),
    ("opt_ab_backtrack", r"^a?b?([^/]+)/.*$"),
]

# Diverse rows covering all 8 patterns, non-matches, opt_prefix backtrack, prefix backtrack,
# empty strings, NULLs, UTF-8 multi-byte chars, and newline before/after delimiter.
CORPUS_STRINGS: list[str | None] = [
    # Default URL & https-only + opt_prefix backtrack
    "https://www.example.com/path/to/page",
    "http://www.example.com/other/page",
    "https://docs.tenzza.io/v1/guide",
    "http://plain.org/index.html",
    "http://www./a",
    "https://www./b/c",
    "https://www.渚嬨亪.jp/璺緞/娴嬭瘯",
    "https://a\nb/after",
    "https://host.ok/line1\nline2",
    "https://nodelimiter",
    "https:///emptycapture",
    # FTP with optional pub.
    "ftp://pub.mirror.org/releases/latest",
    "ftp://archive.net/files/data.tar",
    "ftp://pub./only_opt",
    "ftp://pub.host/bad\nnewline",
    # Leading slash
    "/api/v2/users",
    "/v1/items/42",
    "/caf茅/menu",
    "//double_slash",
    "/noslash_end",
    # Email local part (including short < 7 byte keys for MIN(col) test!)
    "a@short.io",
    "a@zzzzz.io",
    "ab@example.com",
    "ab@alpha.com",
    "alice@company.org",
    "眉ser@dom盲in.de",
    "line1\nline2@domain.com",
    "user@bad\nline",
    "@missing_local",
    # user:([^-]+)-.*
    "user:bob-admin-2026",
    "user:bob-guest-2025",
    "user:zoe-editor",
    "user:鏃ユ湰瑾?tag",
    "user:-empty",
    "user:nodash",
    # Prefix backtracking ^a?([^/]+)/.*$ and ^a?b?([^/]+)/.*$
    "a/x",
    "ab/x",
    "abc/y",
    "b/x",
    "bc/z",
    "c/w",
    "/x",
    "a/line1\nline2",
    # Empty, NULL, plain unmatched
    "",
    None,
    "plain_unmatched_token",
]


def _sql_lit(s: str) -> str:
    return "'" + s.replace("'", "''") + "'"


def _assert_zero_fallbacks(status: dict[str, Any], sql: str) -> None:
    assert status.get("selected_engine") == "tenzza", (
        f"Expected selected_engine='tenzza' on SQL: {sql}\nstatus={status!r}"
    )
    assert status.get("support_code") == "SUPPORTED", (
        f"Expected support_code='SUPPORTED' on SQL: {sql}\nstatus={status!r}"
    )
    assert status.get("cpu_fallback_executions", 0) == 0, (
        f"Unexpected CPU fallback on SQL: {sql}\nstatus={status!r}"
    )
    assert status.get("native_physical_children", 0) == 0, (
        f"Expected childless native plan (native_physical_children == 0) on SQL: {sql}\n"
        f"status={status!r}"
    )


def _extract_host_scalar_rows(status: dict[str, Any]) -> int:
    msg = str(status.get("support_message") or "")
    m = re.search(r"host_scalar_rows=(\d+)", msg)
    return int(m.group(1)) if m else 0


def _assert_rows_close(
    actual: list[tuple[Any, ...]], expected: list[tuple[Any, ...]], sql: str
) -> None:
    assert len(actual) == len(expected), (
        f"Row count mismatch on SQL: {sql}\nactual={actual!r}\nexpected={expected!r}"
    )
    for idx, (ra, re_row) in enumerate(zip(actual, expected)):
        assert len(ra) == len(re_row)
        for col, (va, ve) in enumerate(zip(ra, re_row)):
            if isinstance(va, float) and isinstance(ve, float):
                assert math.isclose(va, ve, rel_tol=1e-9, abs_tol=1e-9), (
                    f"Float mismatch at ({idx}, {col}) on SQL: {sql}: {va!r} vs {ve!r}"
                )
            else:
                assert va == ve, (
                    f"Value mismatch at ({idx}, {col}) on SQL: {sql}: {va!r} vs {ve!r}"
                )


def _assert_q28_topk_oracle(
    actual: list[tuple[Any, ...]],
    oracle: duckdb.DuckDBPyConnection,
    full_sql_no_limit: str,
    limit: int,
    sql_desc: str,
) -> None:
    """Tie-aware oracle verification for ORDER BY avg_len DESC LIMIT K."""

    full_rows = oracle.execute(full_sql_no_limit).fetchall()
    expected_top = full_rows[:limit]
    assert len(actual) == len(expected_top), (
        f"Top-K row count mismatch on {sql_desc}: got {len(actual)}, expected {len(expected_top)}"
    )
    full_by_key = {r[0]: r for r in full_rows}
    for idx, row in enumerate(actual):
        key = row[0]
        assert key in full_by_key, f"Emitted unknown key {key!r} on {sql_desc}"
        ref = full_by_key[key]
        # Exact count, exact avg_len, exact MIN(col) for every emitted group key!
        assert math.isclose(row[1], ref[1], rel_tol=1e-9, abs_tol=1e-9), (
            f"AVG(LENGTH) mismatch for key {key!r}: {row[1]} vs {ref[1]}"
        )
        assert row[2] == ref[2], f"COUNT(*) mismatch for key {key!r}: {row[2]} vs {ref[2]}"
        if len(row) > 3:
            assert row[3] == ref[3], f"MIN(col) mismatch for key {key!r}: {row[3]!r} vs {ref[3]!r}"
        # Sort metric at rank idx must match oracle rank idx (ties allowed in any order).
        assert math.isclose(row[1], expected_top[idx][1], rel_tol=1e-9, abs_tol=1e-9), (
            f"Sort key mismatch at rank {idx} on {sql_desc}: {row[1]} vs {expected_top[idx][1]}"
        )


@pytest.fixture(scope="module")
def regexp_db_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Create checkpointed DuckDB DB with BOTH FSST-compressed and DICTIONARY-encoded VARCHAR tables."""

    db_path = tmp_path_factory.mktemp("regexp_cap_gen") / "regexp_capture_generalized.duckdb"
    con = duckdb.connect(str(db_path), config={"threads": "4"})
    try:
        # Table 1: Dictionary-encoded low-cardinality VARCHAR table (explicitly forced).
        con.execute("PRAGMA force_compression='dictionary';")
        con.execute("CREATE TABLE t_dict (id INTEGER, s VARCHAR);")
        dict_rows: list[tuple[int, str | None]] = []
        row_id = 0
        # Repeat corpus with varying frequencies so every group has distinct/non-trivial counts.
        for rep in range(120):
            for idx, val in enumerate(CORPUS_STRINGS):
                # Repeat some strings extra times so group counts differ across keys.
                if rep < 40 + (idx % 17) * 4:
                    dict_rows.append((row_id, val))
                    row_id += 1
        con.executemany("INSERT INTO t_dict VALUES (?, ?)", dict_rows)
        con.execute("CHECKPOINT;")

        # Table 2: FSST-compressed high-cardinality VARCHAR table (explicitly forced).
        con.execute("PRAGMA force_compression='fsst';")
        con.execute("CREATE TABLE t_fsst (id INTEGER, s VARCHAR);")
        fsst_rows: list[tuple[int, str | None]] = []
        fid = 0
        # Include all exact corpus rows (multiples for HAVING COUNT(*) > 1) plus unique long payloads.
        for rep in range(5):
            for val in CORPUS_STRINGS:
                fsst_rows.append((fid, val))
                fid += 1
        for i in range(4000):
            k = i % 25
            suffix = f"item_{i:05d}_payload_text_segment_data_{i * 7 % 997:03d}"
            kind = i % 7
            if kind == 0:
                s = f"https://www.host{k:02d}.example.com/{suffix}"
            elif kind == 1:
                s = f"http://sub{k:02d}.site.org/{suffix}"
            elif kind == 2:
                s = f"ftp://pub.mirror{k:02d}.net/{suffix}"
            elif kind == 3:
                s = f"/svc{k:02d}/{suffix}"
            elif kind == 4:
                # Short <7 byte keys with varied full payloads to stress exact MIN(col)!
                s = f"u{k % 9}@mail{k:02d}.example.org/{suffix}"
            elif kind == 5:
                s = f"user:acct{k:02d}-{suffix}"
            else:
                s = ("a/" if k % 3 == 0 else ("ab/" if k % 3 == 1 else f"ab_p{k}/")) + suffix
            fsst_rows.append((fid, s))
            fid += 1
        con.executemany("INSERT INTO t_fsst VALUES (?, ?)", fsst_rows)
        con.execute("CHECKPOINT;")

        # Verify that t_dict genuinely uses Dictionary and t_fsst genuinely uses FSST!
        dict_comp = {
            r[0]
            for r in con.execute(
                "SELECT compression FROM pragma_storage_info('t_dict') WHERE column_name = 's'"
            ).fetchall()
        }
        fsst_comp = {
            r[0]
            for r in con.execute(
                "SELECT compression FROM pragma_storage_info('t_fsst') WHERE column_name = 's'"
            ).fetchall()
        }
        assert "Dictionary" in dict_comp, f"Expected Dictionary compression on t_dict, got {dict_comp}"
        assert "FSST" in fsst_comp, f"Expected FSST compression on t_fsst, got {fsst_comp}"
    finally:
        con.close()
    return db_path


@pytest.mark.parametrize("table_name", ["t_dict", "t_fsst"])
@pytest.mark.parametrize("pat_name,pattern", SUPPORTED_PATTERNS)
def test_regexp_capture_readonly_gpu_q28_and_projection(
    regexp_db_path: Path, table_name: str, pat_name: str, pattern: str
) -> None:
    """AC-5.2: Read-only FSST + Dict tables in mode='gpu' (res_string_key_agg_v2 + S2 v2)."""

    oracle = _open_pure_oracle(regexp_db_path)
    pat_sql = _sql_lit(pattern)
    try:
        with tenzza.connect(
            regexp_db_path,
            mode="gpu",
            device=_GPU_DEVICE,
            require_native=True,
            read_only=True,
        ) as gpu_conn:

            # 1. Q28-shaped resident GPU string_key_agg_v2 WITH MIN(s)!
            q28_sql = (
                f"SELECT REGEXP_REPLACE(s, {pat_sql}, '\\1') AS k, "
                f"AVG(LENGTH(s)) AS avg_l, COUNT(*) AS cnt, MIN(s) AS min_s "
                f"FROM {table_name} WHERE s <> '' "
                f"GROUP BY 1 HAVING COUNT(*) > 1 "
                f"ORDER BY 2 DESC LIMIT 15"
            )
            q28_full_sql = (
                f"SELECT REGEXP_REPLACE(s, {pat_sql}, '\\1') AS k, "
                f"AVG(LENGTH(s)) AS avg_l, COUNT(*) AS cnt, MIN(s) AS min_s "
                f"FROM {table_name} WHERE s <> '' "
                f"GROUP BY 1 HAVING COUNT(*) > 1 "
                f"ORDER BY 2 DESC, 1 ASC"
            )
            actual_q28 = gpu_conn.execute(q28_sql).fetchall()
            _assert_zero_fallbacks(tenzza.status(gpu_conn), q28_sql)
            _assert_q28_topk_oracle(actual_q28, oracle, q28_full_sql, 15, f"{table_name}:{pat_name}")

            # 2. Exact row-by-row projection (exercises String S2 on every edge row).
            proj_sql = (
                f"SELECT id, REGEXP_REPLACE(s, {pat_sql}, '\\1') AS cap "
                f"FROM {table_name} WHERE id < {len(CORPUS_STRINGS)} ORDER BY id"
            )
            expected_proj = oracle.execute(proj_sql).fetchall()
            actual_proj = gpu_conn.execute(proj_sql).fetchall()
            _assert_zero_fallbacks(tenzza.status(gpu_conn), proj_sql)
            _assert_rows_close(actual_proj, expected_proj, proj_sql)
    finally:
        oracle.close()


@pytest.mark.parametrize("table_name", ["t_dict", "t_fsst"])
def test_regexp_capture_sequential_no_hash_cache_poisoning_and_multi_regex(
    regexp_db_path: Path, table_name: str
) -> None:
    """AC-5.2: Pattern A -> Pattern B on SAME column (zero VarcharHashIndex poisoning) + 2 regexes in 1 query."""

    oracle = _open_pure_oracle(regexp_db_path)
    try:
        with tenzza.connect(
            regexp_db_path,
            mode="gpu",
            device=_GPU_DEVICE,
            require_native=True,
            read_only=True,
        ) as gpu_conn:

            # Run Pattern A, then Pattern B, then Pattern C, then Pattern A again on the EXACT same column!
            seq_patterns = [
                r"^https?://(?:www\.)?([^/]+)/.*$",
                r"^([^@]+)@.*$",
                r"^user:([^-]+)-.*$",
                r"^a?b?([^/]+)/.*$",
                r"^https?://(?:www\.)?([^/]+)/.*$",
            ]
            for pat in seq_patterns:
                pat_sql = _sql_lit(pat)
                q_sql = (
                    f"SELECT REGEXP_REPLACE(s, {pat_sql}, '\\1') AS k, "
                    f"AVG(LENGTH(s)) AS avg_l, COUNT(*) AS cnt, MIN(s) AS min_s "
                    f"FROM {table_name} WHERE s <> '' "
                    f"GROUP BY 1 HAVING COUNT(*) > 1 ORDER BY 2 DESC LIMIT 12"
                )
                full_sql = (
                    f"SELECT REGEXP_REPLACE(s, {pat_sql}, '\\1') AS k, "
                    f"AVG(LENGTH(s)) AS avg_l, COUNT(*) AS cnt, MIN(s) AS min_s "
                    f"FROM {table_name} WHERE s <> '' "
                    f"GROUP BY 1 HAVING COUNT(*) > 1 ORDER BY 2 DESC, 1 ASC"
                )
                actual = gpu_conn.execute(q_sql).fetchall()
                _assert_zero_fallbacks(tenzza.status(gpu_conn), q_sql)
                _assert_q28_topk_oracle(actual, oracle, full_sql, 12, f"seq:{table_name}:{pat}")

            # Two distinct regexes on the SAME column in ONE query.
            dual_sql = (
                f"SELECT id, "
                f"REGEXP_REPLACE(s, {_sql_lit(r'^https://([^/]+)/.*$')}, '\\1') AS c1, "
                f"REGEXP_REPLACE(s, {_sql_lit(r'^([^@]+)@.*$')}, '\\1') AS c2 "
                f"FROM {table_name} WHERE id < {len(CORPUS_STRINGS)} ORDER BY id"
            )
            expected_dual = oracle.execute(dual_sql).fetchall()
            actual_dual = gpu_conn.execute(dual_sql).fetchall()
            _assert_zero_fallbacks(tenzza.status(gpu_conn), dual_sql)
            _assert_rows_close(actual_dual, expected_dual, dual_sql)
    finally:
        oracle.close()


def test_regexp_capture_writable_in_memory_mode_auto() -> None:
    """AC-5.2: Writable / in-memory table in mode='auto' executes all 7+ patterns via S1/S2/S4 v2."""

    oracle = duckdb.connect(":memory:", config={"threads": "4"})
    try:
        with tenzza.connect(":memory:", mode="auto", device=_GPU_DEVICE) as gpu_conn:
            for conn in (oracle, gpu_conn):
                conn.execute("CREATE TABLE t_mem (id INTEGER, s VARCHAR);")
                conn.executemany(
                    "INSERT INTO t_mem VALUES (?, ?)",
                    [(i, s) for i, s in enumerate(CORPUS_STRINGS)],
                )

            for pat_name, pat in SUPPORTED_PATTERNS:
                pat_sql = _sql_lit(pat)
                sql = f"SELECT id, REGEXP_REPLACE(s, {pat_sql}, '\\1') FROM t_mem ORDER BY id"
                expected = oracle.execute(sql).fetchall()
                actual = gpu_conn.execute(sql).fetchall()
                _assert_zero_fallbacks(tenzza.status(gpu_conn), f"{pat_name}: {sql}")
                _assert_rows_close(actual, expected, sql)

            # Explicitly assert prefix backtracking values and opt_prefix backtrack on in-memory GPU.
            bt_sql = (
                "SELECT s, "
                "REGEXP_REPLACE(s, '^a?([^/]+)/.*$', '\\1'), "
                "REGEXP_REPLACE(s, '^a?b?([^/]+)/.*$', '\\1'), "
                "REGEXP_REPLACE(s, '^https?://(?:www\\.)?([^/]+)/.*$', '\\1') "
                "FROM t_mem WHERE s IN ('a/x', 'ab/x', 'http://www./a') ORDER BY s"
            )
            bt_rows = dict((r[0], r[1:]) for r in gpu_conn.execute(bt_sql).fetchall())
            _assert_zero_fallbacks(tenzza.status(gpu_conn), bt_sql)
            assert bt_rows["a/x"][0] == "a"
            assert bt_rows["ab/x"][1] == "b"
            assert bt_rows["http://www./a"][2] == "www."
    finally:
        oracle.close()


@pytest.mark.parametrize(
    "case_name,expr_sql",
    [
        ("unicode_property_class", r"REGEXP_REPLACE(s, '^(\p{L}+)/.*$', '\1')"),
        ("non_binary_collation", r"REGEXP_REPLACE(s COLLATE NOCASE, '^https://([^/]+)/.*$', '\1')"),
    ],
)
def test_regexp_capture_unsupported_patterns_fail_closed(
    regexp_db_path: Path, case_name: str, expr_sql: str
) -> None:
    """AC-5.3: Unsupported regex shapes and non-binary collations fail closed cleanly to DuckDB."""

    oracle = _open_pure_oracle(regexp_db_path)
    try:
        with tenzza.connect(
            regexp_db_path,
            mode="auto",
            device=_GPU_DEVICE,
            require_native=False,
            read_only=True,
        ) as auto_conn:
            sql = f"SELECT id, {expr_sql} FROM t_dict WHERE id < {len(CORPUS_STRINGS)} ORDER BY id"
            expected = oracle.execute(sql).fetchall()
            actual = auto_conn.execute(sql).fetchall()
            st = tenzza.status(auto_conn)
            assert st.get("selected_engine") == "duckdb", (
                f"Expected clean DuckDB fallback in mode='auto' for {case_name}, got {st!r}"
            )
            _assert_rows_close(actual, expected, f"{case_name}: {sql}")

        with tenzza.connect(
            regexp_db_path,
            mode="gpu",
            device=_GPU_DEVICE,
            require_native=True,
            read_only=True,
        ) as strict_conn:
            sql = f"SELECT id, {expr_sql} FROM t_dict WHERE id < {len(CORPUS_STRINGS)} ORDER BY id"
            with pytest.raises(duckdb.Error):
                strict_conn.execute(sql).fetchall()
    finally:
        oracle.close()


@pytest.mark.parametrize("disable_spec", [False, True], ids=["ds0", "ds1"])
@pytest.mark.parametrize(
    "mode,require_native",
    [("auto", False), ("gpu", True)],
    ids=["auto", "strict_gpu"],
)
@pytest.mark.parametrize(
    "case_name,expr_sql",
    [
        ("replacement_2", r"REGEXP_REPLACE(s, '^https://([^/]+)/.*$', '\2')"),
        ("replacement_2_global", r"REGEXP_REPLACE(s, '^https://([^/]+)/.*$', '\2', 'g')"),
    ],
    ids=["single", "global"],
)
def test_regexp_replace_out_of_range_capture_ref_gpu_parity(
    regexp_db_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case_name: str,
    expr_sql: str,
    mode: str,
    require_native: bool,
    disable_spec: bool,
) -> None:
    """Out-of-range capture ref ('\\2' against 1 capture) runs natively on GPU and leaves input unchanged."""

    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1" if disable_spec else "0")
    monkeypatch.setenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", "1")
    sql = f"SELECT id, {expr_sql} FROM t_dict WHERE id < {len(CORPUS_STRINGS)} ORDER BY id"
    orig_sql = f"SELECT id, s FROM t_dict WHERE id < {len(CORPUS_STRINGS)} ORDER BY id"
    ctx = f"{case_name} [mode={mode}, require_native={require_native}, ds={int(disable_spec)}]: {sql}"

    oracle = _open_pure_oracle(regexp_db_path)
    try:
        expected = oracle.execute(sql).fetchall()
        unchanged = oracle.execute(orig_sql).fetchall()
        assert len(expected) == len(CORPUS_STRINGS), (
            f"Expected {len(CORPUS_STRINGS)} corpus rows on {ctx}, got {len(expected)}"
        )
        assert unchanged == list(enumerate(CORPUS_STRINGS)), (
            f"Corpus fixture rows drifted on {ctx}"
        )
        assert expected == unchanged, (
            f"Live DuckDB oracle did not leave input unchanged on {ctx}"
        )

        with tenzza.connect(
            regexp_db_path,
            mode=mode,
            device=_GPU_DEVICE,
            require_native=require_native,
            read_only=True,
        ) as gpu_conn:
            gpu_conn.execute(
                f"SET tenzza_disable_specializations = {'true' if disable_spec else 'false'}"
            )
            actual = gpu_conn.execute(sql).fetchall()
            st = tenzza.status(gpu_conn)
            _assert_zero_fallbacks(st, ctx)
            assert st.get("native_query_executions", 0) >= 1, (
                f"Expected native_query_executions >= 1 on {ctx}\nstatus={st!r}"
            )
            assert _extract_host_scalar_rows(st) == 0, (
                f"Unexpected host_scalar_rows on {ctx}\nstatus={st!r}"
            )
            _assert_rows_close(actual, expected, ctx)
            _assert_rows_close(actual, unchanged, f"{ctx} (unchanged)")
    finally:
        oracle.close()



@pytest.mark.parametrize(
    "case_name,expr_sql",
    [
        ("port_group", r"REGEXP_REPLACE(s, '^https?://([^/]+):[0-9]+/.*$', '\1')"),
        ("opt_lit_has_stop", r"REGEXP_REPLACE(s, '^https?://(?:foo/bar)?([^/]+)/.*$', '\1')"),
        ("delim_ne_stop", r"REGEXP_REPLACE(s, '^([^/]+):.*$', '\1')"),
    ],
)
def test_regexp_replace_general_nfa_gpu_parity(
    regexp_db_path: Path, case_name: str, expr_sql: str
) -> None:
    """General RE2 capture patterns execute natively on GPU Thompson-NFA REGEXP_REPLACE with exact parity."""
    oracle = _open_pure_oracle(regexp_db_path)
    try:
        with tenzza.connect(
            regexp_db_path,
            mode="gpu",
            device=_GPU_DEVICE,
            require_native=True,
            read_only=True,
        ) as strict_conn:
            sql = f"SELECT id, {expr_sql} FROM t_dict WHERE id < {len(CORPUS_STRINGS)} ORDER BY id"
            expected = oracle.execute(sql).fetchall()
            actual = strict_conn.execute(sql).fetchall()
            st = tenzza.status(strict_conn)
            assert st.get("selected_engine") == "tenzza", f"Expected native GPU for {case_name}, got {st!r}"
            _assert_rows_close(actual, expected, f"{case_name}: {sql}")
    finally:
        oracle.close()
