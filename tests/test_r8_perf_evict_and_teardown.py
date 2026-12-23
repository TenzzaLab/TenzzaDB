# SPDX-License-Identifier: Apache-2.0
"""Regression tests for R8:
1. Async JIT process-exit teardown stability (10 trials with TENZZA_JIT_DISK_CACHE=0 ->
   0 SIGABRT / 0 SIGSEGV).
2. UTF-8 LIKE/ILIKE correctness on flat and .tzdb (LOCAL_DICT / DICT_FSST):
   - Non-ASCII ILIKE (e.g. Cyrillic) routed to Unicode-aware case folding.
   - UTF-8 codepoint-aware `_` wildcard LIKE in both Default and DS=1 modes.
3. DICT_FSST fast paths: alternation regex prefilter, direct O(|dict|) filtered COUNT(*),
   streaming A3 targeted Pass-2, early-stop SELECT DISTINCT LIMIT K, 2-col DICT_FSST compare,
   DICT_FSST join pre-probe, and STRFTIME narrowed group key restoration.
4. DS=1 zero-eviction memory-bounded paths: partitioned WINDOW / QUALIFY, partitioned
   GROUP BY ... COUNT(DISTINCT ...), ungrouped chunked wide-VARCHAR aggregates, and
   ordered DISTINCT aggregate with 18 ORDER BY keys (>16 GPU sort keys via CompositeKeyLayout).
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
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
    reason="R8 perf, zero-eviction, UTF-8 LIKE, and JIT teardown suite requires a GPU",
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
                if math.isnan(ev):
                    assert math.isnan(av), f"{ctx}: row {idx} col {ci}: {av!r} != NaN"
                else:
                    assert av == pytest.approx(ev, rel=1e-9, abs=1e-9), (
                        f"{ctx}: row {idx} col {ci}: {av!r} != {ev!r}"
                    )
            else:
                assert av == ev, f"{ctx}: row {idx} col {ci}: {av!r} != {ev!r}"


def _create_shell_db(shell_db: Path, ref_db: Path, tables: list[str]) -> None:
    ref = duckdb.connect(str(ref_db), read_only=True, config={"threads": "2"})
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

    sh = duckdb.connect(str(shell_db), config={"threads": "2"})
    try:
        for tbl, col_defs in schemas:
            sh.execute(f"CREATE TABLE {tbl} ({col_defs})")
        sh.execute("CHECKPOINT")
    finally:
        sh.close()


def _export_companion_tzdb(
    ref_db: Path, shell_db: Path, table_name: str, device: str, rg_size: int = 16384
) -> Path:
    _create_shell_db(shell_db, ref_db, [table_name])
    tzdb_path = shell_db.with_suffix(".tzdb")
    writer = tenzza.connect(str(ref_db), mode="auto", device=device, cpu_threads=2)
    try:
        writer.execute(
            f"COPY (SELECT * FROM {table_name}) TO '{tzdb_path}' "
            f"(FORMAT tenzza, RG_SIZE {rg_size})"
        )
    finally:
        writer.close()
    return tzdb_path


def _build_r8_dataset(db_path: Path, n_rows: int = 163_840) -> None:
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            f"""
            CREATE TABLE web_events AS
            SELECT
                i::BIGINT AS row_id,
                (i % 64)::INTEGER AS region_id,
                (i % 1024)::BIGINT AS user_id,
                TIMESTAMP '2024-01-01 00:00:00' + INTERVAL (i % 864000) SECOND AS event_ts,
                CASE
                    WHEN i % 41 = 0 THEN NULL
                    WHEN i % 37 = 0 THEN ''
                    WHEN i % 5 = 0 THEN 'https://Example.COM/google/search?q=item_' || (i % 1500)::VARCHAR || '&ref=top'
                    WHEN i % 5 = 1 THEN 'https://yandex.ru/news/page_' || (i % 1500)::VARCHAR || '/index.html'
                    WHEN i % 5 = 2 THEN 'https://example.org/docs/section_' || (i % 1500)::VARCHAR || '/guide'
                    ELSE 'https://cdn.site.net/assets/v' || (i % 900)::VARCHAR || '/bundle.js'
                END AS url,
                CASE
                    WHEN i % 43 = 0 THEN NULL
                    WHEN i % 7 = 0 THEN 'https://Example.COM/google/search?q=item_' || (i % 1500)::VARCHAR || '&ref=top'
                    WHEN i % 5 = 1 THEN 'https://yandex.ru/news/page_' || (i % 1500)::VARCHAR || '/index.html'
                    ELSE 'https://referrer.other.org/path_' || (i % 1200)::VARCHAR
                END AS referer,
                CASE
                    WHEN i % 29 = 0 THEN NULL
                    WHEN i % 7 = 0 THEN 'Новости Москва сегодня ' || (i % 50)::VARCHAR
                    WHEN i % 7 = 1 THEN 'москва центр погода ' || (i % 50)::VARCHAR
                    WHEN i % 7 = 2 THEN 'Город Москвы карта ' || (i % 50)::VARCHAR
                    WHEN i % 7 = 3 THEN 'Москвa латиница ' || (i % 50)::VARCHAR
                    WHEN i % 7 = 4 THEN '東京 大阪 ガイド ' || (i % 50)::VARCHAR
                    WHEN i % 7 = 5 THEN 'Cafe 😀 test ' || (i % 50)::VARCHAR
                    ELSE 'Plain ASCII Title ' || (i % 50)::VARCHAR
                END AS title
            FROM range({n_rows}) t(i);
            """
        )
        con.execute(
            """
            CREATE TABLE dim_urls AS
            SELECT DISTINCT
                url,
                (abs(hash(url)) % 16)::INTEGER AS url_bucket
            FROM web_events
            WHERE url IS NOT NULL
            LIMIT 256;
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()


@pytest.fixture(scope="module")
def r8_fixture(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    base = tmp_path_factory.mktemp("r8_suite")
    ref_db = base / "ref.duckdb"
    shell_db = base / "shell.duckdb"
    _build_r8_dataset(ref_db)
    _export_companion_tzdb(ref_db, shell_db, "web_events", str(_GPU_DEVICE), rg_size=16384)
    # Also copy dim_urls into shell_db for join tests.
    ref = duckdb.connect(str(ref_db), read_only=True, config={"threads": "2"})
    dim_rows = ref.execute("SELECT url, url_bucket FROM dim_urls").fetchall()
    ref.close()
    sh = duckdb.connect(str(shell_db), config={"threads": "2"})
    try:
        sh.execute("CREATE TABLE dim_urls (url VARCHAR, url_bucket INTEGER)")
        sh.executemany("INSERT INTO dim_urls VALUES (?, ?)", dim_rows)
        sh.execute("CHECKPOINT")
    finally:
        sh.close()
    return ref_db, shell_db


def _run_cpu_queries(ref_db: Path, queries: dict[str, str]) -> dict[str, list[tuple[Any, ...]]]:
    con = duckdb.connect(str(ref_db), read_only=True, config={"threads": "2"})
    try:
        return {name: con.execute(sql).fetchall() for name, sql in queries.items()}
    finally:
        con.close()


_SUBPROC_JIT_TEARDOWN_SCRIPT = r"""
import sys
from pathlib import Path

project_root = Path(sys.argv[1])
shell_db = sys.argv[2]
device = sys.argv[3]
trial = int(sys.argv[4])

for p in (str(project_root), str(project_root / "python")):
    if p not in sys.path:
        sys.path.insert(0, p)

import tenzza

con = tenzza.connect(shell_db, read_only=True, mode="gpu", require_native=True, device=device, cpu_threads=2)
# Enqueue distinct expression graphs so async NVRTC compilation is actively in flight at exit.
for k in range(4):
    off = trial * 17 + k * 3 + 1
    _ = con.execute(
        f"SELECT SUM(((row_id * {off} + region_id * {k + 2}) % 997) + user_id) "
        f"FROM web_events WHERE region_id > {k} AND (row_id + {off}) % 3 != 0"
    ).fetchall()
con.close()
sys.exit(0)
"""


def test_async_jit_teardown_zero_sigabrt_sigsegv(r8_fixture: tuple[Path, Path]) -> None:
    """Stress-test process exit while async NVRTC JIT worker is compiling (10 trials -> 0 crashes)."""
    _, shell_db = r8_fixture
    env = os.environ.copy()
    env["TENZZA_JIT_DISK_CACHE"] = "0"
    env.pop("TENZZA_DISABLE_SPECIALIZATIONS", None)

    for trial in range(10):
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                _SUBPROC_JIT_TEARDOWN_SCRIPT,
                str(PROJECT_ROOT),
                str(shell_db),
                str(_GPU_DEVICE),
                str(trial),
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, (
            f"JIT teardown trial {trial} crashed with rc={proc.returncode}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )


_SUBPROC_QUERY_RUNNER_SCRIPT = r"""
import ctypes as ct
import json
import sys
from pathlib import Path

project_root = Path(sys.argv[1])
shell_db = sys.argv[2]
device = sys.argv[3]
queries = json.loads(sys.argv[4])

for p in (str(project_root), str(project_root / "python")):
    if p not in sys.path:
        sys.path.insert(0, p)

import tenzza


class _JitStats(ct.Structure):
    _fields_ = [
        ("compile_attempted", ct.c_uint64),
        ("compile_succeeded", ct.c_uint64),
        ("compile_failed", ct.c_uint64),
        ("cache_hits", ct.c_uint64),
        ("async_enqueued", ct.c_uint64),
        ("disk_cache_hits", ct.c_uint64),
        ("disk_cache_writes", ct.c_uint64),
        ("resident_modules", ct.c_uint32),
        ("rtc_available", ct.c_uint8),
        ("_pad", ct.c_uint8 * 3),
    ]


def _find_engine_so(root: Path) -> Path:
    for cand in (
        root / "engine" / "build" / "libtenzza_engine.so",
        root / "build" / "engine" / "libtenzza_engine.so",
        root / "build" / "libtenzza_engine.so",
    ):
        if cand.exists():
            return cand
    raise FileNotFoundError("libtenzza_engine.so not found")


con = tenzza.connect(shell_db, read_only=True, mode="gpu", require_native=True, device=device, cpu_threads=2)
try:
    results = {}
    for name, sql in queries.items():
        rows = con.execute(sql).fetchall()
        results[name] = [
            [(str(v) if not isinstance(v, (int, float, str, bool, type(None))) else v) for v in r]
            for r in rows
        ]
    sstats = tenzza.storage_stats(con)
finally:
    con.close()

lib = ct.CDLL(str(_find_engine_so(project_root)))
lib.tenzza_expr_jit_stats.argtypes = [ct.POINTER(_JitStats)]
lib.tenzza_expr_jit_stats.restype = ct.c_int32
jst = _JitStats()
assert lib.tenzza_expr_jit_stats(ct.byref(jst)) == 0

print(json.dumps({
    "results": results,
    "storage_stats": sstats,
    "jit_stats": {
        "compile_succeeded": int(jst.compile_succeeded),
        "compile_failed": int(jst.compile_failed),
        "async_enqueued": int(jst.async_enqueued),
        "cache_hits": int(jst.cache_hits),
        "resident_modules": int(jst.resident_modules),
    },
}))
"""


@pytest.mark.parametrize("disable_spec", [False, True])
def test_utf8_ilike_and_underscore_like_default_and_ds1(
    r8_fixture: tuple[Path, Path],
    disable_spec: bool,
) -> None:
    """Verify non-ASCII ILIKE and UTF-8 codepoint-aware `_` LIKE on .tzdb and computed flat strings."""
    ref_db, shell_db = r8_fixture
    queries = {
        "cyrillic_ilike_lower": "SELECT COUNT(*) FROM web_events WHERE title ILIKE '%москва%'",
        "cyrillic_ilike_upper": "SELECT COUNT(*) FROM web_events WHERE title ILIKE '%МОСКВА%'",
        "cyrillic_not_ilike": "SELECT COUNT(*) FROM web_events WHERE title NOT ILIKE '%москва%'",
        "utf8_underscore_cyrillic": "SELECT COUNT(*) FROM web_events WHERE title LIKE '%Москв_ %'",
        "utf8_underscore_not_like": "SELECT COUNT(*) FROM web_events WHERE title NOT LIKE '%Москв_ %'",
        "utf8_underscore_cjk": "SELECT COUNT(*) FROM web_events WHERE title LIKE '東_ 大阪%'",
        "utf8_underscore_emoji": "SELECT COUNT(*) FROM web_events WHERE title LIKE 'Cafe _ test%'",
        "utf8_underscore_double_prefix": "SELECT COUNT(*) FROM web_events WHERE title LIKE '__%'",
        "utf8_underscore_trailing": "SELECT COUNT(*) FROM web_events WHERE title LIKE '%_'",
        "computed_flat_utf8_underscore_proj": """
            SELECT cp, ('a' || chr(cp) || 'b') LIKE 'a_b' AS matched
            FROM (VALUES (65), (1052), (20013), (128512)) v(cp)
            ORDER BY cp
        """,
        "computed_flat_utf8_underscore_filter": """
            SELECT COUNT(*)
            FROM (VALUES (65), (1052), (20013), (128512)) v(cp)
            WHERE ('a' || chr(cp) || 'b') LIKE 'a_b'
        """,
    }
    expected_raw = _run_cpu_queries(ref_db, queries)
    expected = {
        name: [
            [(str(v) if not isinstance(v, (int, float, str, bool, type(None))) else v) for v in r]
            for r in rows
        ]
        for name, rows in expected_raw.items()
    }

    env = os.environ.copy()
    if disable_spec:
        env["TENZZA_DISABLE_SPECIALIZATIONS"] = "1"
    else:
        env.pop("TENZZA_DISABLE_SPECIALIZATIONS", None)
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            _SUBPROC_QUERY_RUNNER_SCRIPT,
            str(PROJECT_ROOT),
            str(shell_db),
            str(_GPU_DEVICE),
            json.dumps(queries),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"UTF-8 LIKE/ILIKE (DS={disable_spec}) failed rc={proc.returncode}:\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    data = json.loads([ln for ln in proc.stdout.splitlines() if ln.strip()][-1])
    for name in queries:
        _assert_rows_equal(
            [tuple(r) for r in data["results"][name]],
            [tuple(r) for r in expected[name]],
            f"DS={disable_spec} {name}",
        )


def test_dict_fsst_a3_distinct_limit_and_2col_cmp(r8_fixture: tuple[Path, Path]) -> None:
    """Verify DICT_FSST regex alternation, A3 targeted Pass-2, DISTINCT LIMIT, 2-col cmp, join, strftime."""
    ref_db, shell_db = r8_fixture
    queries = {
        "regex_alternation_count": "SELECT COUNT(*) FROM web_events WHERE REGEXP_MATCHES(url, 'google|yandex')",
        "lower_like_count": "SELECT COUNT(*) FROM web_events WHERE LOWER(url) LIKE '%example%'",
        "lower_url_groupby_top20": """
            SELECT LOWER(url) AS lu, COUNT(*) AS c
            FROM web_events
            GROUP BY 1
            ORDER BY c DESC, lu ASC NULLS LAST
            LIMIT 20
        """,
        "two_col_eq_count": "SELECT COUNT(*) FROM web_events WHERE url = referer",
        "two_col_lt_count": "SELECT COUNT(*) FROM web_events WHERE url < referer",
        "two_col_proj_counts": """
            SELECT
                COUNT(*) FILTER (WHERE url = referer) AS eq_c,
                COUNT(*) FILTER (WHERE url != referer) AS neq_c,
                COUNT(*) FILTER (WHERE url >= referer) AS ge_c
            FROM web_events
        """,
        "dict_fsst_join_agg": """
            SELECT d.url_bucket, COUNT(*) AS cnt
            FROM web_events w
            INNER JOIN dim_urls d ON w.url = d.url
            GROUP BY d.url_bucket
            ORDER BY d.url_bucket
        """,
        "strftime_narrowed_group": """
            SELECT strftime(event_ts, '%Y-%m-%d') AS day_s, COUNT(*) AS cnt
            FROM web_events
            GROUP BY 1
            ORDER BY 1
        """,
    }
    expected_raw = _run_cpu_queries(ref_db, queries)
    expected = {
        name: [
            [(str(v) if not isinstance(v, (int, float, str, bool, type(None))) else v) for v in r]
            for r in rows
        ]
        for name, rows in expected_raw.items()
    }

    cpu_con = duckdb.connect(str(ref_db), read_only=True, config={"threads": "2"})
    try:
        all_distinct_urls = {r[0] for r in cpu_con.execute("SELECT DISTINCT url FROM web_events").fetchall()}
    finally:
        cpu_con.close()

    gpu_con = tenzza.connect(
        str(shell_db), read_only=True, mode="gpu", require_native=True, device=str(_GPU_DEVICE), cpu_threads=2
    )
    try:
        for name, sql in queries.items():
            rows = gpu_con.execute(sql).fetchall()
            norm = [
                tuple(str(v) if not isinstance(v, (int, float, str, bool, type(None))) else v for v in r)
                for r in rows
            ]
            _assert_rows_equal(norm, [tuple(r) for r in expected[name]], name)

        dist_rows = gpu_con.execute("SELECT DISTINCT url FROM web_events LIMIT 20").fetchall()
        assert len(dist_rows) == 20, f"Expected 20 distinct rows, got {len(dist_rows)}"
        vals = [r[0] for r in dist_rows]
        assert len(set(vals)) == 20, f"Duplicate values returned by SELECT DISTINCT LIMIT 20: {vals}"
        assert set(vals).issubset(all_distinct_urls), "Returned DISTINCT value not in base table"
    finally:
        gpu_con.close()


def test_partitioned_window_distinct_chunked_varchar_and_ds1_zero_evict(
    r8_fixture: tuple[Path, Path],
) -> None:
    """Verify partitioned WINDOW, partitioned GROUP BY COUNT(DISTINCT), and ungrouped chunked
    wide-VARCHAR aggs under TENZZA_DISABLE_SPECIALIZATIONS=1 with 0 JIT & 0 evictions."""
    ref_db, shell_db = r8_fixture
    queries = {
        "partitioned_window_qualify": """
            SELECT region_id, row_id, rn
            FROM (
                SELECT
                    region_id,
                    row_id,
                    ROW_NUMBER() OVER (PARTITION BY region_id ORDER BY event_ts DESC, row_id ASC) AS rn
                FROM web_events
            ) t
            WHERE rn <= 3
            ORDER BY region_id, rn, row_id
        """,
        "partitioned_window_standalone_agg": """
            SELECT
                region_id,
                SUM(rn) AS sum_rn,
                MAX(rn) AS max_rn
            FROM (
                SELECT
                    region_id,
                    ROW_NUMBER() OVER (PARTITION BY region_id ORDER BY event_ts DESC, row_id ASC) AS rn
                FROM web_events
            ) t
            GROUP BY region_id
            ORDER BY region_id
        """,
        "partitioned_groupby_count_distinct_top15": """
            SELECT url, COUNT(DISTINCT user_id) AS ucnt
            FROM web_events
            GROUP BY url
            ORDER BY ucnt DESC, url ASC NULLS LAST
            LIMIT 15
        """,
        "partitioned_groupby_count_distinct_all": """
            SELECT region_id, COUNT(DISTINCT user_id) AS ucnt, COUNT(DISTINCT url) AS durl
            FROM web_events
            GROUP BY region_id
            ORDER BY region_id
        """,
        "ungrouped_chunked_wide_varchar": """
            SELECT
                SUM(STRLEN(CONCAT(LEFT(url, 12), RIGHT(url, 12)))) AS concat_len_sum,
                SUM(STRLEN(LOWER(url))) AS lower_len_sum,
                COUNT(*) AS cnt
            FROM web_events
            WHERE LOWER(url) LIKE '%example%'
        """,
    }
    expected_raw = _run_cpu_queries(ref_db, queries)
    expected = {
        name: [
            [(str(v) if not isinstance(v, (int, float, str, bool, type(None))) else v) for v in r]
            for r in rows
        ]
        for name, rows in expected_raw.items()
    }

    env = os.environ.copy()
    env["TENZZA_DISABLE_SPECIALIZATIONS"] = "1"
    env["TENZZA_VRAM_BUDGET_MB"] = "2048"
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            _SUBPROC_QUERY_RUNNER_SCRIPT,
            str(PROJECT_ROOT),
            str(shell_db),
            str(_GPU_DEVICE),
            json.dumps(queries),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"DS=1 zero-evict subprocess failed rc={proc.returncode}:\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    data = json.loads([ln for ln in proc.stdout.splitlines() if ln.strip()][-1])
    for name in queries:
        _assert_rows_equal(
            [tuple(r) for r in data["results"][name]],
            [tuple(r) for r in expected[name]],
            f"DS=1 {name}",
        )

    jit = data["jit_stats"]
    assert jit["compile_succeeded"] == 0, f"Expected compile == 0 under DS=1: {jit}"
    assert jit["async_enqueued"] == 0, f"Expected async_enqueued == 0 under DS=1: {jit}"
    assert jit["cache_hits"] == 0, f"Expected cache_hits == 0 under DS=1: {jit}"

    sstats = data["storage_stats"]
    assert int(sstats.get("eviction_count", 0)) == 0, (
        f"Expected 0 evictions under DS=1 + 2048 MiB budget: {sstats}"
    )


def test_ordered_distinct_agg_18_order_keys(tmp_path: Path) -> None:
    """Verify ordered DISTINCT aggregate with 18 ORDER BY keys (>16 GPU sort keys via CompositeKeyLayout)."""
    db_path = tmp_path / "ord18.duckdb"
    setup_sql = """
        CREATE TABLE ord18 AS
        SELECT
            (i % 5)::INTEGER AS grp,
            (i % 7)::INTEGER AS val,
            'v' || (i % 7)::VARCHAR AS sval,
            (i % 2)::INTEGER AS k1,
            (i % 3)::INTEGER AS k2,
            (i % 4)::INTEGER AS k3,
            (i % 5)::INTEGER AS k4,
            (i % 6)::INTEGER AS k5,
            (i % 7)::INTEGER AS k6,
            (i % 8)::INTEGER AS k7,
            (i % 9)::INTEGER AS k8,
            (i % 10)::INTEGER AS k9,
            (i % 11)::INTEGER AS k10,
            (i % 12)::INTEGER AS k11,
            (i % 13)::INTEGER AS k12,
            (i % 14)::INTEGER AS k13,
            (i % 15)::INTEGER AS k14,
            (i % 16)::INTEGER AS k15,
            (i % 17)::INTEGER AS k16,
            CASE WHEN i % 19 = 0 THEN NULL ELSE (i % 18)::INTEGER END AS k17,
            i::INTEGER AS k18
        FROM range(2048) t(i);
    """
    order_clause = (
        "k1 ASC, k2 DESC, k3 ASC, k4 DESC, k5 ASC, k6 DESC, "
        "k7 ASC, k8 DESC, k9 ASC, k10 DESC, k11 ASC, k12 DESC, "
        "k13 ASC, k14 DESC, k15 ASC, k16 DESC, k17 ASC NULLS FIRST, k18 DESC"
    )
    distinct_ord18 = ", ".join(
        ["sval ASC NULLS FIRST" if j % 2 == 0 else "val DESC NULLS LAST" for j in range(18)]
    )
    mode_ord18 = ", ".join(
        ["val ASC NULLS FIRST" if j % 2 == 0 else "val DESC NULLS LAST" for j in range(18)]
    )
    query = f"""
        SELECT
            grp,
            ARG_MIN(DISTINCT sval, val ORDER BY {distinct_ord18}) AS first_min_s,
            ARG_MAX(DISTINCT sval, val ORDER BY {distinct_ord18}) AS first_max_s,
            MODE(DISTINCT val ORDER BY {mode_ord18}) AS mode_v,
            ARG_MIN(sval, val ORDER BY {order_clause}) AS ord18_arg_min_s,
            ARG_MAX(sval, val ORDER BY {order_clause}) AS ord18_arg_max_s
        FROM ord18
        GROUP BY grp
        ORDER BY grp
    """

    cpu = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        cpu.execute(setup_sql)
        expected = cpu.execute(query).fetchall()
    finally:
        cpu.close()

    gpu = tenzza.connect(
        str(db_path), read_only=True, mode="gpu", require_native=True, device=str(_GPU_DEVICE), cpu_threads=2
    )
    try:
        actual = gpu.execute(query).fetchall()
    finally:
        gpu.close()

    _assert_rows_equal(actual, expected, "ordered_distinct_agg_18_order_keys")
