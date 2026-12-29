# SPDX-License-Identifier: Apache-2.0
"""Deterministic seeded Random Schema & Random SQL differential fuzzer.

Verifies Tenzza native execution against a DuckDB CPU oracle using the 3-stage
tie-aware verifier (``benchmarks.clickbench.verify_oracle.compare_query_results``)
over randomly generated non-benchmark schemas containing mixed numeric, date,
timestamp, ASCII, multi-byte UTF-8, empty-string, URL, and SQL NULL values.

Execution profiles (controlled by ``TENZZA_TEST_DEVICE``):
- Default / ``cpu`` (CI profile):
    >= 30 randomized queries across >= 2 random schemas under
    ``mode="tenzza-hybrid", device="cpu", read_only=True, require_native=True``
    in < 60 s, plus >= 2 explicit ``mode="auto"`` unsupported-SQL fallback checks.
- ``cuda:N`` (GPU local profile):
    >= 60 randomized queries across >= 3 random schemas including >= 200,000-row
    random tables under ``mode="gpu", device="cuda:N", read_only=True,
    require_native=True``, asserting 0 oracle mismatches, 0 fallbacks, 0 physical
    children, and >= 6 distinct ``operator_family`` values with
    ``kernel_tier == "fused"``, plus >= 2 ``mode="auto"`` fallback checks.
"""

from __future__ import annotations

import dataclasses
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import duckdb

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "python")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from benchmarks.clickbench.verify_oracle import compare_query_results  # noqa: E402
import tenzza  # noqa: E402


DEFAULT_FUZZ_SEED = 20261206
FUZZ_DUCKDB_THREADS = 4
FORBIDDEN_BENCHMARK_TABLE_NAMES = frozenset(
    {
        "hits",
        "lineitem",
        "part",
        "orders",
        "customer",
        "supplier",
        "nation",
        "region",
        "partsupp",
    }
)
URL_HOST_REGEX = r"^https?://(?:www\.)?([^/]+)/.*$"

_TABLE_PREFIXES = (
    "tbl_alpha",
    "metric_events",
    "telemetry_stream",
    "ledger_records",
    "sensor_audit",
    "catalog_activity",
    "pipeline_spans",
    "signal_batches",
)

_ASCII_TOKENS = (
    "promo",
    "alpha",
    "widget",
    "checkout",
    "search",
    "archive",
    "signal",
    "ledger",
    "metrics",
    "portal",
)

_UTF8_FRAGMENTS = (
    "café",
    "東京",
    "αβγ",
    "naïve",
    "大阪",
    "λμν",
)

_URL_HOSTS = (
    "shop.example.org",
    "www.news.example.net",
    "docs.alpha.io",
    "blog.café.test",
    "cdn.portal.dev",
    "www.metrics.example.com",
    "api.東京.jp",
    "store.αβγ.org",
)


@dataclasses.dataclass(frozen=True)
class RandomSchemaSpec:
    """Metadata describing one randomly generated non-benchmark table."""

    schema_index: int
    row_count: int
    table_name: str
    col_id: str
    col_grp: str
    col_grp_nullable: str
    col_flag1: str
    col_flag2: str
    col_tier: str
    col_val: str
    col_val_nullable: str
    col_dt: str
    col_ts: str
    col_txt: str
    col_txt_nullable: str
    col_url: str
    col_url_nullable: str
    id_base: int
    id_cardinality: int
    grp_cardinality: int
    like_tokens: tuple[str, ...]
    not_like_tokens: tuple[str, ...]
    utf8_token: str
    sample_existing_id: int
    sample_missing_id: int
    sample_grp: int
    date_start: str
    date_mid_lo: str
    date_mid_hi: str
    column_order: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class FuzzQuery:
    """One generated SQL query with its operator-family tag."""

    family_tag: str
    sql: str


def _resolve_fuzz_seed() -> int:
    raw = os.environ.get("TENZZA_FUZZ_SEED", "").strip()
    return int(raw) if raw else DEFAULT_FUZZ_SEED


def _gpu_backend_available() -> bool:
    """Return True when a supported GPU backend is available."""

    from tenzza._probe import is_gpu_available

    return is_gpu_available()


def _is_gpu_device(device: str) -> bool:
    return device == "gpu" or device.startswith(("cuda:", "gpu:", "rocm:", "hip:"))


def _resolve_target_device() -> str:
    from tenzza._probe import detect_gpu_device

    raw = os.environ.get("TENZZA_TEST_DEVICE", "").strip().lower()
    if not raw or raw == "cpu":
        return "cpu"
    if raw in ("auto", "gpu"):
        detected = detect_gpu_device()
        return detected if detected is not None else "cpu"
    match = re.fullmatch(r"(?:cuda|gpu|rocm|hip):(\d+)", raw)
    if match:
        return f"cuda:{match.group(1)}" if raw.startswith("cuda:") else f"gpu:{match.group(1)}"
    raise ValueError(
        f"Unsupported TENZZA_TEST_DEVICE={raw!r}; "
        "expected unset, 'cpu', 'auto', 'gpu', 'cuda:N', 'gpu:N', 'rocm:N', or 'hip:N'"
    )


def _rand_ident(rng: random.Random, prefix: str) -> str:
    suffix = "".join(rng.choices("abcdefghjkmnpqrstuvwxyz0123456789", k=5))
    return f"{prefix}_{suffix}"


def _sql_quote(text: str) -> str:
    return "'" + text.replace("'", "''") + "'"


def generate_random_schema(
    rng: random.Random,
    *,
    schema_index: int,
    row_count: int,
) -> RandomSchemaSpec:
    """Generate a deterministic randomized non-benchmark table schema."""

    prefix = rng.choice(_TABLE_PREFIXES)
    table_name = _rand_ident(rng, f"{prefix}_{schema_index}")
    assert table_name.lower() not in FORBIDDEN_BENCHMARK_TABLE_NAMES

    col_id = _rand_ident(rng, "c_id")
    col_grp = _rand_ident(rng, "c_grp")
    col_grp_nullable = _rand_ident(rng, "c_grp_opt")
    col_flag1 = _rand_ident(rng, "c_flag_a")
    col_flag2 = _rand_ident(rng, "c_flag_b")
    col_tier = _rand_ident(rng, "c_tier")
    col_val = _rand_ident(rng, "c_val")
    col_val_nullable = _rand_ident(rng, "c_val_opt")
    col_dt = _rand_ident(rng, "c_dt")
    col_ts = _rand_ident(rng, "c_ts")
    col_txt = _rand_ident(rng, "c_txt")
    col_txt_nullable = _rand_ident(rng, "c_txt_opt")
    col_url = _rand_ident(rng, "c_url")
    col_url_nullable = _rand_ident(rng, "c_url_opt")

    all_cols = [
        col_id,
        col_grp,
        col_grp_nullable,
        col_flag1,
        col_flag2,
        col_tier,
        col_val,
        col_val_nullable,
        col_dt,
        col_ts,
        col_txt,
        col_txt_nullable,
        col_url,
        col_url_nullable,
    ]
    assert len(set(all_cols)) == len(all_cols)
    rng.shuffle(all_cols)

    # Use > 2^53 BIGINT base so exact 64-bit integer precision is exercised.
    id_base = 4_500_000_000_000_000_000 + rng.randint(10_000, 999_999)
    id_cardinality = min(max(row_count // 3, 257), 65_521)
    grp_cardinality = rng.randint(18, 42)

    picked_tokens = rng.sample(_ASCII_TOKENS, 4)
    utf8_token = rng.choice(_UTF8_FRAGMENTS)
    like_tokens = (picked_tokens[0], picked_tokens[1], utf8_token)
    not_like_tokens = (picked_tokens[2], picked_tokens[3])

    sample_existing_id = id_base + rng.randint(1, min(id_cardinality - 1, row_count - 1))
    sample_missing_id = id_base + id_cardinality + rng.randint(5_000, 50_000)
    sample_grp = rng.randint(1, min(6, grp_cardinality - 1))

    year = rng.choice((2021, 2022, 2023, 2024))
    month = rng.randint(1, 10)
    date_start = f"{year:04d}-{month:02d}-01"
    date_mid_lo = f"{year:04d}-{month:02d}-04"
    date_mid_hi = f"{year:04d}-{month:02d}-18"

    return RandomSchemaSpec(
        schema_index=schema_index,
        row_count=row_count,
        table_name=table_name,
        col_id=col_id,
        col_grp=col_grp,
        col_grp_nullable=col_grp_nullable,
        col_flag1=col_flag1,
        col_flag2=col_flag2,
        col_tier=col_tier,
        col_val=col_val,
        col_val_nullable=col_val_nullable,
        col_dt=col_dt,
        col_ts=col_ts,
        col_txt=col_txt,
        col_txt_nullable=col_txt_nullable,
        col_url=col_url,
        col_url_nullable=col_url_nullable,
        id_base=id_base,
        id_cardinality=id_cardinality,
        grp_cardinality=grp_cardinality,
        like_tokens=like_tokens,
        not_like_tokens=not_like_tokens,
        utf8_token=utf8_token,
        sample_existing_id=sample_existing_id,
        sample_missing_id=sample_missing_id,
        sample_grp=sample_grp,
        date_start=date_start,
        date_mid_lo=date_mid_lo,
        date_mid_hi=date_mid_hi,
        column_order=tuple(all_cols),
    )


def populate_random_table(
    db_path: Path,
    spec: RandomSchemaSpec,
    rng: random.Random,
) -> None:
    """Create and cleanly checkpoint one randomized DuckDB table with mixed SQL types."""

    hosts = list(_URL_HOSTS)
    rng.shuffle(hosts)
    tok_a, tok_b, tok_u = spec.like_tokens
    ntok_a, ntok_b = spec.not_like_tokens
    val_mult = rng.choice((13, 17, 29, 37, 43))
    val_bias = rng.randint(50, 250)
    ts_step_sec = rng.choice((7, 13, 19, 23))

    col_exprs: dict[str, str] = {
        spec.col_id: (
            f"CAST(CASE WHEN i = 0 THEN {spec.sample_existing_id} "
            f"ELSE {spec.id_base} + ((i * 7 + (i // 11)) % {spec.id_cardinality}) END AS BIGINT)"
        ),
        spec.col_grp: (
            f"CAST(CASE WHEN i % 19 = 0 THEN {spec.sample_grp} "
            f"ELSE (i * 5 + 3) % {spec.grp_cardinality} END AS INTEGER)"
        ),
        spec.col_grp_nullable: (
            f"CAST(CASE WHEN i % 11 = 0 THEN NULL ELSE (i * 3) % {spec.grp_cardinality} END AS INTEGER)"
        ),
        spec.col_flag1: "CAST(CASE WHEN i % 5 = 0 THEN 0 WHEN i % 5 = 1 THEN -1 ELSE (i % 4) END AS SMALLINT)",
        spec.col_flag2: "CAST(CASE WHEN i % 7 IN (0, 1) THEN 0 ELSE (i % 5) END AS SMALLINT)",
        spec.col_tier: "CAST(CASE WHEN i % 4 = 0 THEN -1 WHEN i % 4 = 1 THEN 6 ELSE (i % 6) END AS SMALLINT)",
        spec.col_val: f"CAST(((i * {val_mult}) % 20000) - {val_bias} AS BIGINT)",
        spec.col_val_nullable: (
            f"CAST(CASE WHEN i % 9 = 0 THEN NULL ELSE ((i * {val_mult}) % 10000) END AS INTEGER)"
        ),
        spec.col_dt: f"CAST(DATE '{spec.date_start}' + CAST(i % 25 AS INTEGER) AS DATE)",
        spec.col_ts: (
            f"CAST(TIMESTAMP '{spec.date_start} 00:00:00' "
            f"+ INTERVAL '1 second' * ((i * {ts_step_sec}) % 172800) AS TIMESTAMP)"
        ),
        spec.col_txt: (
            "CAST(CASE "
            "WHEN i % 12 = 0 THEN '' "
            f"WHEN i % 12 IN (1, 2) THEN {_sql_quote(tok_a + '_')} || CAST(i % 24 AS VARCHAR) "
            f"WHEN i % 12 IN (3, 4) THEN {_sql_quote('café_' + tok_u + '_')} || CAST(i % 18 AS VARCHAR) "
            f"WHEN i % 12 = 5 THEN {_sql_quote('東京_' + tok_b + '_')} || CAST(i % 16 AS VARCHAR) "
            f"WHEN i % 12 = 6 THEN {_sql_quote('αβγ_item_')} || CAST(i % 20 AS VARCHAR) "
            f"WHEN i % 12 = 7 THEN {_sql_quote(ntok_a + '_tag_')} || CAST(i % 14 AS VARCHAR) "
            f"ELSE {_sql_quote('entry_' + tok_b + '_')} || CAST(i % 32 AS VARCHAR) "
            "END AS VARCHAR)"
        ),
        spec.col_txt_nullable: (
            "CAST(CASE "
            "WHEN i % 13 = 0 THEN NULL "
            "WHEN i % 13 = 1 THEN '' "
            f"WHEN i % 13 IN (2, 3) THEN {_sql_quote('café_' + tok_a + '_')} || CAST(i % 12 AS VARCHAR) "
            f"WHEN i % 13 IN (4, 5) THEN {_sql_quote('東京_' + tok_u + '_')} || CAST(i % 10 AS VARCHAR) "
            f"WHEN i % 13 = 6 THEN {_sql_quote('αβγ_' + tok_b + '_')} || CAST(i % 15 AS VARCHAR) "
            f"ELSE {_sql_quote('label_')} || CAST(i % 25 AS VARCHAR) "
            "END AS VARCHAR)"
        ),
        spec.col_url: (
            "CAST(CASE "
            "WHEN i % 15 = 0 THEN '' "
            f"WHEN i % 15 IN (1, 2, 3) THEN {_sql_quote('https://' + hosts[0] + '/' + tok_a + '/item/')} || CAST(i % 40 AS VARCHAR) "
            f"WHEN i % 15 IN (4, 5) THEN {_sql_quote('http://' + hosts[1] + '/' + tok_b + '/' + ntok_a + '/')} || CAST(i % 30 AS VARCHAR) "
            f"WHEN i % 15 IN (6, 7) THEN {_sql_quote('https://' + hosts[2] + '/' + tok_u + '/page/')} || CAST(i % 25 AS VARCHAR) "
            f"WHEN i % 15 IN (8, 9) THEN {_sql_quote('https://' + hosts[3] + '/café/' + tok_a + '/')} || CAST(i % 20 AS VARCHAR) "
            f"WHEN i % 15 IN (10, 11) THEN {_sql_quote('https://' + hosts[4] + '/東京/' + ntok_b + '/')} || CAST(i % 18 AS VARCHAR) "
            f"WHEN i % 15 = 12 THEN {_sql_quote('https://' + hosts[5] + '/αβγ/ref/')} || CAST(i % 22 AS VARCHAR) "
            f"ELSE {_sql_quote('https://' + hosts[6] + '/view/')} || CAST(i % 35 AS VARCHAR) "
            "END AS VARCHAR)"
        ),
        spec.col_url_nullable: (
            "CAST(CASE "
            "WHEN i % 17 = 0 THEN NULL "
            "WHEN i % 17 = 1 THEN '' "
            f"WHEN i % 17 IN (2, 3, 4) THEN {_sql_quote('https://' + hosts[0] + '/' + tok_a + '/doc/')} || CAST(i % 20 AS VARCHAR) "
            f"WHEN i % 17 IN (5, 6) THEN {_sql_quote('http://' + hosts[7] + '/αβγ/' + tok_b + '/')} || CAST(i % 16 AS VARCHAR) "
            f"ELSE {_sql_quote('https://' + hosts[2] + '/café/feed/')} || CAST(i % 24 AS VARCHAR) "
            "END AS VARCHAR)"
        ),
    }

    select_list = ",\n                ".join(
        f"{col_exprs[col]} AS {col}" for col in spec.column_order
    )

    con = duckdb.connect(str(db_path), config={"threads": str(FUZZ_DUCKDB_THREADS)})
    try:
        con.execute(
            f"""
            CREATE TABLE {spec.table_name} AS
            SELECT
                {select_list}
            FROM range(0, {spec.row_count}) AS _gen(i);
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()


def generate_random_queries(
    spec: RandomSchemaSpec,
    rng: random.Random,
    *,
    target_count: int,
    include_gpu_only: bool = True,
) -> list[FuzzQuery]:
    """Generate randomized SQL queries spanning all major Tenzza operator families."""

    t = spec.table_name
    tok_a, tok_b, tok_u = spec.like_tokens
    ntok_a, ntok_b = spec.not_like_tokens
    lim_s = rng.randint(5, 12)
    lim_m = rng.randint(8, 18)
    off_s = rng.randint(1, 4)
    having_k = max(2, spec.row_count // max(spec.grp_cardinality * 3, 1))
    having_host_k = max(2, spec.row_count // 30)
    val_thresh = rng.randint(100, 4000)

    # Core suite covering every required SQL operator family (26 distinct templates).
    queries: list[FuzzQuery] = [
        # 1. Filtered COUNT(*) and COUNT(nullable_col)
        FuzzQuery(
            "filtered_count_star",
            f"SELECT COUNT(*) FROM {t} WHERE {spec.col_flag1} <> 0",
        ),
        FuzzQuery(
            "filtered_count_nullable_col",
            f"SELECT COUNT(*), COUNT({spec.col_val_nullable}), COUNT({spec.col_grp_nullable}) "
            f"FROM {t} WHERE {spec.col_grp} >= {spec.sample_grp}",
        ),
        # 2. Fixed reductions: SUM, MIN, MAX, AVG, COUNT
        FuzzQuery(
            "fixed_reductions_sum_count_avg",
            f"SELECT SUM({spec.col_flag1}), COUNT(*), AVG({spec.col_val}) FROM {t}",
        ),
        FuzzQuery(
            "fixed_reductions_multi",
            f"SELECT SUM({spec.col_flag1}), COUNT(*), AVG({spec.col_val}), "
            f"MIN({spec.col_val}), MAX({spec.col_val}) FROM {t}",
        ),
        FuzzQuery(
            "fixed_reductions_date_minmax",
            f"SELECT MIN({spec.col_dt}), MAX({spec.col_dt}) FROM {t}",
        ),
        FuzzQuery(
            "fixed_reductions_nullable_avg_sum",
            f"SELECT COUNT(*), COUNT({spec.col_val_nullable}), "
            f"SUM({spec.col_val_nullable}), AVG({spec.col_val_nullable}) "
            f"FROM {t} WHERE {spec.col_dt} >= DATE '{spec.date_mid_lo}'",
        ),
        # 3. COUNT(DISTINCT int_col) & COUNT(DISTINCT str_col)
        FuzzQuery(
            "count_distinct_int",
            f"SELECT COUNT(DISTINCT {spec.col_id}) FROM {t}",
        ),
        FuzzQuery(
            "count_distinct_str",
            f"SELECT COUNT(DISTINCT {spec.col_txt}) FROM {t}",
        ),
        FuzzQuery(
            "count_distinct_nullable_str",
            f"SELECT COUNT(DISTINCT {spec.col_url_nullable}) FROM {t}",
        ),
        FuzzQuery(
            "grouped_count_distinct_int",
            f"SELECT {spec.col_grp}, COUNT(DISTINCT {spec.col_id}) AS u "
            f"FROM {t} GROUP BY {spec.col_grp} ORDER BY u DESC LIMIT {lim_s}",
        ),
        FuzzQuery(
            "grouped_str_distinct_id",
            f"SELECT {spec.col_txt}, COUNT(DISTINCT {spec.col_id}) AS u "
            f"FROM {t} WHERE {spec.col_txt} <> '' "
            f"GROUP BY {spec.col_txt} ORDER BY u DESC LIMIT {lim_s}",
        ),
        # 4. LIKE '%tok%' / NOT LIKE '%tok%' filtered counts & grouped aggregations
        FuzzQuery(
            "like_filtered_count",
            f"SELECT COUNT(*) FROM {t} WHERE {spec.col_url} LIKE {_sql_quote('%' + tok_a + '%')}",
        ),
        FuzzQuery(
            "like_utf8_filtered_count",
            f"SELECT COUNT(*) FROM {t} WHERE {spec.col_txt} LIKE {_sql_quote('%' + tok_u + '%')}",
        ),
        FuzzQuery(
            "not_like_filtered_count",
            f"SELECT COUNT(*) FROM {t} "
            f"WHERE {spec.col_url} NOT LIKE {_sql_quote('%' + ntok_b + '%')} "
            f"AND {spec.col_flag2} = 0",
        ),
        FuzzQuery(
            "like_not_like_grouped_agg",
            f"SELECT {spec.col_txt}, MIN({spec.col_url}), COUNT(*) AS c, "
            f"COUNT(DISTINCT {spec.col_id}) AS u "
            f"FROM {t} "
            f"WHERE {spec.col_url} LIKE {_sql_quote('%' + tok_a + '%')} "
            f"AND {spec.col_url} NOT LIKE {_sql_quote('%' + ntok_a + '%')} "
            f"AND {spec.col_txt} <> '' "
            f"GROUP BY {spec.col_txt} ORDER BY c DESC LIMIT {lim_s}",
        ),
        # 5. Single-key & multi-key GROUP BY ... ORDER BY ... LIMIT ... [OFFSET ...]
        FuzzQuery(
            "single_key_grouped_unfiltered_topn",
            f"SELECT {spec.col_grp}, COUNT(*) AS c "
            f"FROM {t} GROUP BY {spec.col_grp} ORDER BY c DESC LIMIT {lim_s}",
        ),
        FuzzQuery(
            "single_key_str_unfiltered_topn",
            f"SELECT {spec.col_url}, COUNT(*) AS c "
            f"FROM {t} GROUP BY {spec.col_url} ORDER BY c DESC LIMIT {lim_s}",
        ),
        FuzzQuery(
            "single_key_str_grouped_offset",
            f"SELECT {spec.col_url}, COUNT(*) AS c "
            f"FROM {t} WHERE {spec.col_dt} >= DATE '{spec.date_mid_lo}' "
            f"AND {spec.col_dt} <= DATE '{spec.date_mid_hi}' AND {spec.col_url} <> '' "
            f"GROUP BY {spec.col_url} ORDER BY c DESC LIMIT {lim_s} OFFSET {off_s}",
        ),
        FuzzQuery(
            "multi_key_grouped_order_limit",
            f"SELECT {spec.col_flag1}, {spec.col_txt}, COUNT(*) AS c "
            f"FROM {t} WHERE {spec.col_txt} <> '' "
            f"GROUP BY {spec.col_flag1}, {spec.col_txt} ORDER BY c DESC LIMIT {lim_m}",
        ),
        FuzzQuery(
            "multi_key_numeric_heavy_agg",
            f"SELECT {spec.col_grp}, SUM({spec.col_flag1}), COUNT(*) AS c, "
            f"AVG({spec.col_val}), COUNT(DISTINCT {spec.col_id}) "
            f"FROM {t} GROUP BY {spec.col_grp} ORDER BY c DESC LIMIT {lim_s}",
        ),
        # 6. GROUP BY ... HAVING COUNT(*) > k + AVG(STRLEN(str_col))
        FuzzQuery(
            "grouped_having_avg_strlen",
            f"SELECT {spec.col_grp}, AVG(STRLEN({spec.col_url})) AS avg_len, COUNT(*) AS c "
            f"FROM {t} WHERE {spec.col_url} <> '' "
            f"GROUP BY {spec.col_grp} HAVING COUNT(*) > {having_k} "
            f"ORDER BY avg_len DESC LIMIT {lim_s}",
        ),
        # 7. URL host extraction (REGEXP_REPLACE) grouped counts + AVG(STRLEN) + MIN
        FuzzQuery(
            "url_host_extract_grouped",
            f"SELECT REGEXP_REPLACE({spec.col_url}, {_sql_quote(URL_HOST_REGEX)}, '\\1') AS host_k, "
            f"AVG(STRLEN({spec.col_url})) AS avg_len, COUNT(*) AS c, MIN({spec.col_url}) "
            f"FROM {t} WHERE {spec.col_url} <> '' "
            f"GROUP BY host_k HAVING COUNT(*) > {having_host_k} "
            f"ORDER BY avg_len DESC LIMIT {lim_m}",
        ),
        # 8. CASE WHEN ... THEN ... ELSE ... END conditional grouped aggregation
        FuzzQuery(
            "case_when_grouped_agg",
            f"SELECT {spec.col_tier}, {spec.col_flag1}, {spec.col_flag2}, "
            f"CASE WHEN ({spec.col_flag1} = 0 AND {spec.col_flag2} = 0) THEN {spec.col_url} ELSE '' END AS src_k, "
            f"{spec.col_txt} AS dst_k, COUNT(*) AS c "
            f"FROM {t} "
            f"WHERE {spec.col_dt} >= DATE '{spec.date_mid_lo}' AND {spec.col_dt} <= DATE '{spec.date_mid_hi}' "
            f"GROUP BY {spec.col_tier}, {spec.col_flag1}, {spec.col_flag2}, src_k, dst_k "
            f"ORDER BY c DESC LIMIT {lim_s} OFFSET {off_s}",
        ),
        # 9. DATE_TRUNC('minute', ts_col) & EXTRACT(MINUTE FROM ts_col) grouped counts
        FuzzQuery(
            "date_trunc_minute_grouped",
            f"SELECT DATE_TRUNC('minute', {spec.col_ts}) AS minute_bucket, COUNT(*) AS c "
            f"FROM {t} "
            f"WHERE {spec.col_dt} >= DATE '{spec.date_mid_lo}' AND {spec.col_dt} <= DATE '{spec.date_mid_hi}' "
            f"GROUP BY DATE_TRUNC('minute', {spec.col_ts}) "
            f"ORDER BY DATE_TRUNC('minute', {spec.col_ts}) LIMIT {lim_m} OFFSET {off_s}",
        ),
        FuzzQuery(
            "extract_minute_grouped",
            f"SELECT {spec.col_grp}, EXTRACT(MINUTE FROM {spec.col_ts}) AS m, "
            f"{spec.col_txt}, COUNT(*) AS c "
            f"FROM {t} GROUP BY {spec.col_grp}, m, {spec.col_txt} "
            f"ORDER BY c DESC LIMIT {lim_s}",
        ),
        # 10. Point selection (hit & miss) + filtered ORDER BY ... LIMIT
        FuzzQuery(
            "point_select_hit",
            f"SELECT {spec.col_id} FROM {t} WHERE {spec.col_id} = {spec.sample_existing_id}",
        ),
        FuzzQuery(
            "filtered_order_by_ts_limit",
            f"SELECT {spec.col_txt} FROM {t} WHERE {spec.col_txt} <> '' "
            f"ORDER BY {spec.col_ts} LIMIT {lim_s}",
        ),
    ]

    # Additional randomized variant pool to diversify queries across schemas.
    extra_builders = [
        lambda: FuzzQuery(
            "point_select_miss",
            f"SELECT {spec.col_id} FROM {t} WHERE {spec.col_id} = {spec.sample_missing_id}",
        ),
        lambda: FuzzQuery(
            "filtered_order_by_val_desc_limit",
            f"SELECT {spec.col_grp}, {spec.col_val} FROM {t} "
            f"WHERE {spec.col_flag1} <> 0 AND {spec.col_val} > {val_thresh} "
            f"ORDER BY {spec.col_val} DESC LIMIT {rng.randint(5, 12)}",
        ),
        lambda: FuzzQuery(
            "grouped_nullable_str_count",
            f"SELECT {spec.col_txt_nullable}, COUNT(*) AS c "
            f"FROM {t} GROUP BY {spec.col_txt_nullable} "
            f"ORDER BY c DESC LIMIT {rng.randint(5, 12)}",
        ),
        lambda: FuzzQuery(
            "grouped_nullable_grp_sum",
            f"SELECT {spec.col_grp_nullable}, COUNT(*) AS c, SUM({spec.col_val_nullable}) "
            f"FROM {t} GROUP BY {spec.col_grp_nullable} "
            f"ORDER BY c DESC LIMIT {rng.randint(5, 12)}",
        ),
        lambda: FuzzQuery(
            "like_grouped_min_url",
            f"SELECT {spec.col_txt}, MIN({spec.col_url}), COUNT(*) AS c "
            f"FROM {t} WHERE {spec.col_url} LIKE {_sql_quote('%' + tok_b + '%')} "
            f"AND {spec.col_txt} <> '' "
            f"GROUP BY {spec.col_txt} ORDER BY c DESC LIMIT {rng.randint(5, 12)}",
        ),
        lambda: FuzzQuery(
            "single_key_filtered_grouped_topn",
            f"SELECT {spec.col_grp}, COUNT(*) AS c "
            f"FROM {t} WHERE {spec.col_flag1} <> 0 "
            f"GROUP BY {spec.col_grp} ORDER BY c DESC LIMIT {rng.randint(5, 12)}",
        ),
        lambda: FuzzQuery(
            "multi_key_date_tier_offset",
            f"SELECT {spec.col_grp}, {spec.col_dt}, COUNT(*) AS c "
            f"FROM {t} WHERE {spec.col_tier} IN (-1, 6) "
            f"AND {spec.col_dt} >= DATE '{spec.date_mid_lo}' "
            f"GROUP BY {spec.col_grp}, {spec.col_dt} "
            f"ORDER BY c DESC LIMIT {rng.randint(4, 10)} OFFSET {rng.randint(1, 3)}",
        ),
        lambda: FuzzQuery(
            "multi_key_int_str_distinct",
            f"SELECT {spec.col_flag2}, {spec.col_txt}, COUNT(DISTINCT {spec.col_id}) AS u "
            f"FROM {t} WHERE {spec.col_txt} <> '' "
            f"GROUP BY {spec.col_flag2}, {spec.col_txt} ORDER BY u DESC LIMIT {rng.randint(4, 10)}",
        ),
        lambda: FuzzQuery(
            "filtered_order_by_str_limit",
            f"SELECT {spec.col_txt} FROM {t} WHERE {spec.col_txt} <> '' "
            f"ORDER BY {spec.col_txt} LIMIT {rng.randint(5, 12)}",
        ),
        lambda: FuzzQuery(
            "like_order_by_ts_limit",
            f"SELECT {spec.col_id}, {spec.col_url} FROM {t} "
            f"WHERE {spec.col_url} LIKE {_sql_quote('%' + tok_a + '%')} "
            f"ORDER BY {spec.col_ts} LIMIT {rng.randint(5, 12)}",
        ),
        lambda: FuzzQuery(
            "grouped_unordered_limit",
            f"SELECT {spec.col_id}, {spec.col_txt}, COUNT(*) AS c "
            f"FROM {t} GROUP BY {spec.col_id}, {spec.col_txt} LIMIT {rng.randint(5, 12)}",
        ),
        lambda: FuzzQuery(
            "grouped_having_strlen_utf8_txt",
            f"SELECT {spec.col_flag1}, AVG(STRLEN({spec.col_txt})) AS avg_len, COUNT(*) AS c "
            f"FROM {t} WHERE {spec.col_txt} <> '' "
            f"GROUP BY {spec.col_flag1} HAVING COUNT(*) > {max(2, spec.row_count // 40)} "
            f"ORDER BY avg_len DESC LIMIT {rng.randint(4, 10)}",
        ),
        lambda: FuzzQuery(
            "selective_grouped_topn_offset",
            f"SELECT {spec.col_url}, COUNT(*) AS c "
            f"FROM {t} WHERE {spec.col_grp} = {spec.sample_grp} "
            f"AND {spec.col_dt} >= DATE '{spec.date_mid_lo}' "
            f"AND {spec.col_dt} <= DATE '{spec.date_mid_hi}' "
            f"AND {spec.col_flag1} = 0 AND {spec.col_url} <> '' "
            f"GROUP BY {spec.col_url} ORDER BY c DESC LIMIT {rng.randint(4, 10)}",
        ),
        lambda: FuzzQuery(
            "avg_bigint_id",
            f"SELECT AVG({spec.col_id}) FROM {t}",
        ),
    ]

    # Parameterized delimited capture (REGEXP_REPLACE) and generalized string CASE are owned
    # exclusively by the unified zero-LibTorch GPU FragmentExecutor (legacy hardcoded CPU
    # LibTorch paths were retired).
    if not include_gpu_only:
        queries = [
            q
            for q in queries
            if q.family_tag not in {"url_host_extract_grouped", "case_when_grouped_agg"}
        ]

    if target_count <= len(queries):
        # Shuffle and slice cleanly while rotating extra builders when small.
        pool = list(queries)
        rng.shuffle(pool)
        return pool[:target_count]

    selected = list(queries)
    idx = 0
    while len(selected) < target_count:
        selected.append(extra_builders[idx % len(extra_builders)]())
        idx += 1
    rng.shuffle(selected)
    return selected


def _run_reference_oracle(
    db_path: Path, queries: list[FuzzQuery]
) -> list[list[tuple[Any, ...]]]:
    ref_con = duckdb.connect(
        str(db_path),
        read_only=True,
        config={"threads": str(FUZZ_DUCKDB_THREADS)},
    )
    try:
        return [ref_con.execute(q.sql).fetchall() for q in queries]
    finally:
        ref_con.close()


def _run_tenzza_batch(
    db_path: Path,
    queries: list[FuzzQuery],
    *,
    mode: str,
    device: str,
    exercise_direct_store: bool = False,
) -> list[tuple[list[tuple[Any, ...]], dict[str, Any]]]:
    outputs: list[tuple[list[tuple[Any, ...]], dict[str, Any]]] = []
    with tenzza.connect(
        db_path,
        mode=mode,
        device=device,
        read_only=True,
        require_native=(mode == "gpu"),
    ) as conn:
        _ = exercise_direct_store
        for q in queries:
            rows = conn.execute(q.sql).fetchall()
            status = tenzza.status(conn)
            outputs.append((rows, status))
    return outputs


def test_random_schema_generator_is_deterministic_and_non_benchmark(tmp_path: Path):
    """Verify seeded reproducibility, zero benchmark names, and mixed SQL types/NULLs/UTF-8."""

    seed = _resolve_fuzz_seed()
    spec_a = generate_random_schema(random.Random(seed), schema_index=0, row_count=512)
    spec_b = generate_random_schema(random.Random(seed), schema_index=0, row_count=512)
    assert spec_a == spec_b
    assert spec_a.table_name.lower() not in FORBIDDEN_BENCHMARK_TABLE_NAMES

    db_path = tmp_path / "schema_check.duckdb"
    populate_random_table(db_path, spec_a, random.Random(seed + 1))

    con = duckdb.connect(
        str(db_path),
        read_only=True,
        config={"threads": str(FUZZ_DUCKDB_THREADS)},
    )
    try:
        cols = con.execute(f"DESCRIBE {spec_a.table_name}").fetchall()
        type_set = {str(row[1]).upper() for row in cols}
        assert {"SMALLINT", "INTEGER", "BIGINT", "DATE", "TIMESTAMP", "VARCHAR"}.issubset(
            type_set
        )
        t = spec_a.table_name
        assert con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] == 512
        assert con.execute(f"SELECT COUNT(*) FROM {t} WHERE {spec_a.col_txt} = ''").fetchone()[0] > 0
        assert con.execute(f"SELECT COUNT(*) FROM {t} WHERE {spec_a.col_txt_nullable} IS NULL").fetchone()[0] > 0
        assert con.execute(f"SELECT COUNT(*) FROM {t} WHERE {spec_a.col_val_nullable} IS NULL").fetchone()[0] > 0
        assert con.execute(f"SELECT COUNT(*) FROM {t} WHERE {spec_a.col_txt} LIKE '%café%'").fetchone()[0] > 0
        assert con.execute(f"SELECT COUNT(*) FROM {t} WHERE {spec_a.col_txt} LIKE '%東京%'").fetchone()[0] > 0
        assert con.execute(f"SELECT COUNT(*) FROM {t} WHERE {spec_a.col_txt} LIKE '%αβγ%'").fetchone()[0] > 0
        assert con.execute(f"SELECT COUNT(*) FROM {t} WHERE {spec_a.col_url} LIKE 'https://%'").fetchone()[0] > 0
    finally:
        con.close()


def test_random_sql_differential_fuzz_native(tmp_path: Path):
    """Run seeded random-schema differential fuzzing in CPU CI or GPU local profile."""

    seed = _resolve_fuzz_seed()
    device = _resolve_target_device()
    is_gpu = _is_gpu_device(device)
    rng = random.Random(seed)

    if is_gpu:
        mode = "gpu"
        # >= 3 random schemas including >= 200,000-row tables, >= 60 total queries.
        # Schema 0 directly exercises GPU resident column-store fused fast paths
        # (dictionary, Bloom, ZoneMap) on 204,800 rows; schemas 1 and 2 run with
        # 100% default settings (zero SET overrides).
        schema_plan = [
            (204_800, 30, True),
            (204_800, 22, False),
            (12_288, 20, False),
        ]
    else:
        mode = "auto"
        # CPU CI mode: >= 2 random schemas, >= 30 total queries, completes in < 60 s.
        schema_plan = [
            (2_048, 26, False),
            (1_536, 16, False),
        ]

    started = time.perf_counter()
    total_queries = 0
    fused_families: set[str] = set()
    all_families: set[str] = set()

    for schema_idx, (row_count, query_count, disable_cache) in enumerate(schema_plan):
        spec = generate_random_schema(rng, schema_index=schema_idx, row_count=row_count)
        assert spec.table_name.lower() not in FORBIDDEN_BENCHMARK_TABLE_NAMES

        db_path = tmp_path / f"fuzz_schema_{schema_idx}.duckdb"
        populate_random_table(db_path, spec, rng)
        queries = generate_random_queries(
            spec, rng, target_count=query_count, include_gpu_only=is_gpu
        )

        # Collect DuckDB CPU oracle results first, then close before opening Tenzza.
        ref_results = _run_reference_oracle(db_path, queries)
        cand_results = _run_tenzza_batch(
            db_path,
            queries,
            mode=mode,
            device=device,
            exercise_direct_store=disable_cache,
        )

        # Verify every query AFTER closing Tenzza so Stage 3 tie checks can open db_path cleanly.
        for q_idx, (query, ref_rows, (cand_rows, status)) in enumerate(
            zip(queries, ref_results, cand_results)
        ):
            ok, reason = compare_query_results(
                cand_rows, ref_rows, query.sql, db_path=db_path
            )
            assert ok, (
                f"Oracle mismatch on schema={schema_idx} ({spec.table_name}, rows={row_count}) "
                f"q#{q_idx} [{query.family_tag}]: {reason}\n"
                f"SQL: {query.sql}\n"
                f"cand[:5]={cand_rows[:5]!r}\n"
                f"ref[:5]={ref_rows[:5]!r}"
            )
            if is_gpu:
                assert status["selected_engine"] == "tenzza", (
                    f"Expected selected_engine='tenzza' on [{query.family_tag}] {query.sql}, got {status}"
                )
                assert status["cpu_fallback_executions"] == 0, (
                    f"Unexpected CPU fallback on [{query.family_tag}] {query.sql}: {status}"
                )
                assert status["native_physical_children"] == 0, (
                    f"Unexpected physical children on [{query.family_tag}] {query.sql}: {status}"
                )
                tier = str(status["kernel_tier"])
                family = str(status["operator_family"])
                assert tier not in ("", "none", "duckdb_fallback"), (
                    f"Unexpected kernel_tier={tier!r} on [{query.family_tag}] {query.sql}"
                )
                assert family, (
                    f"Expected non-empty operator_family on [{query.family_tag}] {query.sql}"
                )
                all_families.add(family)
                if tier == "fused":
                    fused_families.add(family)
            total_queries += 1

    elapsed_s = time.perf_counter() - started
    print(
        f"[fuzz-summary] mode={mode} device={device} seed={seed} "
        f"schemas={len(schema_plan)} rows={[r for r, _, _ in schema_plan]} "
        f"queries={total_queries} elapsed={elapsed_s:.2f}s "
        f"fused_families({len(fused_families)})={sorted(fused_families)}"
    )

    if is_gpu:
        assert len(schema_plan) >= 3
        assert any(rows >= 200_000 for rows, _, _ in schema_plan)
        assert total_queries >= 60
        assert len(fused_families) >= 6, (
            f"Expected >= 6 distinct fused operator_family values on GPU, "
            f"got {len(fused_families)}: {sorted(fused_families)} "
            f"(all families: {sorted(all_families)})"
        )
    else:
        assert len(schema_plan) >= 2
        assert total_queries >= 30
        assert elapsed_s < 60.0, (
            f"CPU CI fuzz exceeded 60s budget: {elapsed_s:.2f}s for {total_queries} queries"
        )


def test_random_sql_auto_mode_unsupported_queries_fall_back_cleanly(tmp_path: Path):
    """Verify unsupported SQL shapes in mode='auto' fall back cleanly to DuckDB with exact match."""

    seed = _resolve_fuzz_seed() + 99
    device = _resolve_target_device()
    rng = random.Random(seed)
    spec = generate_random_schema(rng, schema_index=99, row_count=512)
    db_path = tmp_path / "fuzz_auto_fallback.duckdb"
    populate_random_table(db_path, spec, rng)

    t = spec.table_name
    unsupported_queries = [
        FuzzQuery(
            "window_row_number",
            f"SELECT {spec.col_grp}, {spec.col_val}, "
            f"ROW_NUMBER() OVER (PARTITION BY {spec.col_grp} ORDER BY {spec.col_val} DESC, {spec.col_id} ASC) AS rn "
            f"FROM {t} WHERE {spec.col_flag1} <> 0 "
            f"ORDER BY {spec.col_grp} ASC, rn ASC LIMIT 20",
        ),
        FuzzQuery(
            "recursive_cte",
            "WITH RECURSIVE seq(n) AS ("
            "  SELECT 1 "
            "  UNION ALL "
            "  SELECT n + 1 FROM seq WHERE n < 12"
            ") "
            f"SELECT seq.n, COUNT({t}.{spec.col_id}) AS cnt "
            f"FROM seq LEFT JOIN {t} ON ({t}.{spec.col_grp} = seq.n) "
            "GROUP BY seq.n ORDER BY seq.n ASC",
        ),
        FuzzQuery(
            "window_bounded_frame",
            f"SELECT {spec.col_id}, {spec.col_grp}, {spec.col_val}, "
            f"SUM({spec.col_val}) OVER (PARTITION BY {spec.col_grp} ORDER BY {spec.col_id} ASC, {spec.col_val} ASC "
            "ROWS BETWEEN 2 PRECEDING AND 2 FOLLOWING) AS win_sum "
            f"FROM {t} ORDER BY {spec.col_grp} ASC, {spec.col_id} ASC, {spec.col_val} ASC, win_sum ASC LIMIT 20",
        ),
        FuzzQuery(
            "window_running_sum",
            f"SELECT {spec.col_dt}, COUNT(*) AS daily_cnt, "
            "SUM(COUNT(*)) OVER (ORDER BY "
            f"{spec.col_dt} ASC ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS cum_cnt "
            f"FROM {t} GROUP BY {spec.col_dt} ORDER BY {spec.col_dt} ASC LIMIT 10",
        ),
        FuzzQuery(
            "regexp_non_binary_collation",
            f"SELECT {spec.col_id}, "
            f"REGEXP_REPLACE({spec.col_url} COLLATE NOCASE, '^https://([^/]+)/.*$', '\\1') AS host "
            f"FROM {t} ORDER BY {spec.col_id} ASC, host ASC LIMIT 20",
        ),
    ]

    is_gpu = _is_gpu_device(device)
    ref_results = _run_reference_oracle(db_path, unsupported_queries)
    cand_results: list[tuple[list[tuple[Any, ...]], dict[str, Any], int, int]] = []
    with tenzza.connect(
        db_path,
        mode="auto",
        device=device,
        read_only=True,
        require_native=False,
    ) as conn:
        for q in unsupported_queries:
            st_before = tenzza.status(conn)
            fb_before = int(st_before["cpu_fallback_executions"])
            native_before = int(st_before["native_query_executions"])
            rows = conn.execute(q.sql).fetchall()
            status = tenzza.status(conn)
            cand_results.append((rows, status, fb_before, native_before))

    assert len(unsupported_queries) >= 2
    must_fallback_tags = {"recursive_cte", "regexp_non_binary_collation"}
    covered_fallback_tags: set[str] = set()
    for query, ref_rows, (cand_rows, status, fb_before, native_before) in zip(
        unsupported_queries, ref_results, cand_results
    ):
        ok, reason = compare_query_results(
            cand_rows, ref_rows, query.sql, db_path=db_path
        )
        assert ok, f"Auto-fallback oracle mismatch on [{query.family_tag}]: {reason}"
        if query.family_tag in must_fallback_tags:
            assert status["selected_engine"] == "duckdb", (
                f"Expected duckdb fallback on [{query.family_tag}], got {status}"
            )
            assert status["kernel_tier"] == "duckdb_fallback", (
                f"Expected kernel_tier='duckdb_fallback' on [{query.family_tag}], got {status}"
            )
            assert status["operator_family"] == "duckdb", (
                f"Expected operator_family='duckdb' on [{query.family_tag}], got {status}"
            )
            covered_fallback_tags.add(query.family_tag)
        elif query.family_tag == "window_bounded_frame":
            if is_gpu:
                assert status["selected_engine"] == "tenzza", (
                    f"Expected native GPU routing on [{query.family_tag}], got {status}"
                )
                assert status["kernel_tier"] == "fused", (
                    f"Expected kernel_tier='fused' on [{query.family_tag}], got {status}"
                )
                assert status["operator_family"] == "window_native_gpu", (
                    f"Expected operator_family='window_native_gpu' on [{query.family_tag}], got {status}"
                )
                assert status["physical_variant"] == "window.native_gpu", (
                    f"Expected physical_variant='window.native_gpu' on [{query.family_tag}], got {status}"
                )
                assert int(status["cpu_fallback_executions"]) == fb_before, (
                    f"Unexpected CPU fallback on [{query.family_tag}]: "
                    f"before={fb_before} after={status['cpu_fallback_executions']} status={status}"
                )
                assert int(status["native_query_executions"]) > native_before, (
                    f"Expected native_query_executions increment on [{query.family_tag}]: "
                    f"before={native_before} after={status['native_query_executions']} status={status}"
                )
                assert int(status["native_physical_children"]) == 0, (
                    f"Expected native_physical_children=0 on [{query.family_tag}], got {status}"
                )
            else:
                assert status["selected_engine"] == "duckdb", (
                    f"Expected duckdb fallback on [{query.family_tag}], got {status}"
                )
                assert status["kernel_tier"] == "duckdb_fallback", (
                    f"Expected kernel_tier='duckdb_fallback' on [{query.family_tag}], got {status}"
                )
                assert status["operator_family"] == "duckdb", (
                    f"Expected operator_family='duckdb' on [{query.family_tag}], got {status}"
                )
        else:
            # Native GPU GpuWindow accelerates ROW_NUMBER/running SUM on GPU while CPU falls back cleanly.
            assert status["selected_engine"] in {"tenzza", "duckdb"}, status
    assert covered_fallback_tags == must_fallback_tags and len(covered_fallback_tags) >= 2


def test_random_sql_gpu_subtree_pushdown_200k(tmp_path: Path):
    """Verify general GPU subtree pushdown on a randomized 200K-row non-benchmark schema."""

    device = _resolve_target_device()
    if not _is_gpu_device(device):
        import pytest

        pytest.skip(
            "GPU subtree pushdown test requires a CUDA or ROCm/HIP GPU device "
            "(set TENZZA_TEST_DEVICE=cuda:0 or rocm:0)"
        )

    seed = _resolve_fuzz_seed() + 202
    rng = random.Random(seed)
    spec = generate_random_schema(rng, schema_index=77, row_count=204_800)
    assert spec.table_name.lower() not in FORBIDDEN_BENCHMARK_TABLE_NAMES

    db_path = tmp_path / "fuzz_gpu_subtree_200k.duckdb"
    populate_random_table(db_path, spec, rng)

    t = spec.table_name
    queries = [
        FuzzQuery(
            "subtree_window_case_distinct",
            f"SELECT dev, {spec.col_tier}, u FROM ("
            f"  SELECT dev, {spec.col_tier}, u, "
            f"         ROW_NUMBER() OVER (PARTITION BY dev ORDER BY u DESC, {spec.col_tier} ASC) AS rn "
            f"  FROM ("
            f"    SELECT CASE WHEN {spec.col_flag1} <> 0 THEN 'mobile' ELSE 'desktop' END AS dev, "
            f"           {spec.col_tier}, COUNT(DISTINCT {spec.col_id}) AS u "
            f"    FROM {t} GROUP BY 1, {spec.col_tier}"
            f"  ) g"
            f") r WHERE rn <= 3 ORDER BY dev, rn",
        ),
        FuzzQuery(
            "subtree_union_all_3",
            f"SELECT tag, k, u, c FROM ("
            f"  SELECT 'a' AS tag, {spec.col_grp} AS k, COUNT(DISTINCT {spec.col_id}) AS u, COUNT(*) AS c "
            f"  FROM {t} WHERE {spec.col_grp} > 0 GROUP BY {spec.col_grp} HAVING COUNT(*) >= 100 "
            f"  UNION ALL "
            f"  SELECT 'b' AS tag, {spec.col_tier} AS k, COUNT(DISTINCT {spec.col_id}) AS u, COUNT(*) AS c "
            f"  FROM {t} WHERE {spec.col_tier} > 0 GROUP BY {spec.col_tier} HAVING COUNT(*) >= 100 "
            f"  UNION ALL "
            f"  SELECT 'c' AS tag, {spec.col_flag2} AS k, COUNT(DISTINCT {spec.col_id}) AS u, COUNT(*) AS c "
            f"  FROM {t} WHERE {spec.col_flag1} <> 0 GROUP BY {spec.col_flag2} HAVING COUNT(*) >= 50"
            f") x ORDER BY tag, u DESC, k LIMIT 40",
        ),
        FuzzQuery(
            "subtree_having_scalar_avg",
            f"SELECT {spec.col_grp}, COUNT(*) AS c, AVG({spec.col_val}) AS a "
            f"FROM {t} GROUP BY {spec.col_grp} "
            f"HAVING COUNT(*) >= 100 AND AVG({spec.col_val}) > (SELECT AVG({spec.col_val}) FROM {t}) "
            f"ORDER BY a DESC, {spec.col_grp} ASC LIMIT 20",
        ),
        FuzzQuery(
            "subtree_cte_distinct_max",
            f"WITH per_id AS ("
            f"  SELECT {spec.col_id}, COUNT(DISTINCT {spec.col_dt}) AS d_cnt, MAX({spec.col_flag2}) AS max_f "
            f"  FROM {t} GROUP BY {spec.col_id}"
            f") "
            f"SELECT max_f, COUNT(*) AS n, SUM(d_cnt) AS sum_d "
            f"FROM per_id GROUP BY max_f ORDER BY max_f",
        ),
        FuzzQuery(
            "subtree_left_join_two_ctes",
            f"WITH lhs AS ("
            f"  SELECT {spec.col_grp}, COUNT(*) AS c1, SUM({spec.col_val}) AS s1 "
            f"  FROM {t} GROUP BY {spec.col_grp}"
            f"), rhs AS ("
            f"  SELECT {spec.col_grp}, COUNT(*) AS c2, AVG({spec.col_val}) AS a2 "
            f"  FROM {t} WHERE {spec.col_flag1} <> 0 GROUP BY {spec.col_grp}"
            f") "
            f"SELECT lhs.{spec.col_grp}, lhs.c1, lhs.s1, COALESCE(rhs.c2, 0) AS c2, rhs.a2 "
            f"FROM lhs LEFT JOIN rhs ON lhs.{spec.col_grp} = rhs.{spec.col_grp} "
            f"ORDER BY lhs.{spec.col_grp}",
        ),
        FuzzQuery(
            "subtree_cond_sum_and_extract",
            f"SELECT EXTRACT(HOUR FROM {spec.col_ts}) AS hr, "
            f"       EXTRACT(DAY FROM {spec.col_dt}) AS dy, "
            f"       SUM(CASE WHEN {spec.col_flag1} <> 0 THEN 1 ELSE 0 END) AS f1_cnt, "
            f"       MIN(EXTRACT(DAY FROM {spec.col_dt})) AS min_dy, "
            f"       COUNT(*) AS total "
            f"FROM {t} GROUP BY 1, 2 "
            f"HAVING COUNT(*) > (SELECT COUNT(*) / 1000 FROM {t}) "
            f"ORDER BY hr, dy LIMIT 30",
        ),
        FuzzQuery(
            "subtree_in_topn_100",
            f"SELECT {spec.col_grp}, COUNT(*) AS hits "
            f"FROM {t} "
            f"WHERE {spec.col_id} IN ("
            f"  SELECT {spec.col_id} FROM ("
            f"    SELECT {spec.col_id}, COUNT(*) AS c FROM {t} "
            f"    GROUP BY {spec.col_id} ORDER BY c DESC, {spec.col_id} ASC LIMIT 100"
            f"  ) top_k"
            f") GROUP BY {spec.col_grp} ORDER BY hits DESC, {spec.col_grp} ASC LIMIT 20",
        ),
        FuzzQuery(
            "subtree_intersect_date_range",
            f"SELECT {spec.col_flag1}, COUNT(*) AS n FROM ("
            f"  SELECT {spec.col_id}, {spec.col_flag1} FROM {t} "
            f"  WHERE {spec.col_dt} >= DATE '{spec.date_start}' AND {spec.col_dt} <= DATE '{spec.date_mid_lo}' "
            f"  GROUP BY {spec.col_id}, {spec.col_flag1} "
            f"  INTERSECT "
            f"  SELECT {spec.col_id}, {spec.col_flag1} FROM {t} "
            f"  WHERE {spec.col_dt} >= DATE '{spec.date_mid_lo}' AND {spec.col_dt} <= DATE '{spec.date_mid_hi}' "
            f"  GROUP BY {spec.col_id}, {spec.col_flag1}"
            f") x GROUP BY {spec.col_flag1} ORDER BY {spec.col_flag1}",
        ),
    ]

    ref_results = _run_reference_oracle(db_path, queries)
    cand_results: list[tuple[list[tuple[Any, ...]], dict[str, Any]]] = []
    with tenzza.connect(
        db_path,
        mode="auto",
        device=device,
        read_only=True,
        require_native=False,
    ) as conn:
        conn.execute("SET TimeZone='UTC'")
        for q in queries:
            rows = conn.execute(q.sql).fetchall()
            status = tenzza.status(conn)
            cand_results.append((rows, status))

    unified_complex_families = {
        "window_native_gpu",
        "setop_native_gpu",
        "grouped_agg_bloom_topk",
        "grouped_fixed_count_topn",
        "grouped_agg_smem_spill",
        "grouped_agg_compressed_preagg",
        "grouped_agg_l2_radix_bitmask",
        "grouped_pair_heavy_agg",
        "grouped_aggregate_scan",
        "ungrouped_fixed_aggregate",
        "subtree_grouped_fixed_multi_agg",
    }
    for query, ref_rows, (cand_rows, status) in zip(queries, ref_results, cand_results):
        ok, reason = compare_query_results(cand_rows, ref_rows, query.sql, db_path=db_path)
        assert ok, f"GPU subtree fuzz oracle mismatch on [{query.family_tag}]: {reason}"
        assert status["selected_engine"] == "tenzza", f"[{query.family_tag}] {status}"
        assert status["kernel_tier"] == "fused", f"[{query.family_tag}] {status}"
        assert status["operator_family"] in unified_complex_families, (
            f"[{query.family_tag}] {status}"
        )
        if status["operator_family"] == "grouped_agg_l2_radix_bitmask":
            assert status["physical_variant"] == "agg.l2_radix_bitmask_distinct", (
                f"[{query.family_tag}] {status}"
            )
        assert status["cpu_fallback_executions"] == 0, f"[{query.family_tag}] {status}"


def test_random_sql_gpu_compressed_all7_encodings_200k(tmp_path: Path):
    """Verify GPU compressed execution on a >=200K-row checkpointed 7-encoding non-benchmark table."""

    device = _resolve_target_device()
    if not _is_gpu_device(device):
        import pytest

        pytest.skip(
            "GPU 7-encoding compressed fuzz test requires a CUDA or ROCm/HIP GPU device "
            "(set TENZZA_TEST_DEVICE=cuda:0 or rocm:0)"
        )

    seed = _resolve_fuzz_seed() + 303
    rng = random.Random(seed)
    table_name = _rand_ident(rng, "comp7_events")
    assert table_name.lower() not in FORBIDDEN_BENCHMARK_TABLE_NAMES

    c_const = _rand_ident(rng, "k_const")
    c_rle = _rand_ident(rng, "k_rle")
    c_rle_null = _rand_ident(rng, "k_rle_opt")
    c_bp_for = _rand_ident(rng, "k_bp_for")
    c_bp_delta = _rand_ident(rng, "k_bp_cd")
    c_bp_dfor = _rand_ident(rng, "k_bp_df")
    c_uncomp = _rand_ident(rng, "k_uncomp")
    c_rg = _rand_ident(rng, "k_rg")
    c_alp = _rand_ident(rng, "v_alp")
    c_dict = _rand_ident(rng, "s_dict")
    c_fsst = _rand_ident(rng, "s_fsst")
    c_vuncomp = _rand_ident(rng, "s_vuncomp")

    row_count = 260_000
    db_path = tmp_path / "fuzz_gpu_all7_260k.duckdb"
    con = duckdb.connect(str(db_path), config={"threads": str(FUZZ_DUCKDB_THREADS)})
    try:
        con.execute(
            f"""
            CREATE TABLE {table_name} AS
            SELECT
                42::INTEGER AS {c_const},
                (i // 1000)::INTEGER AS {c_rle},
                CASE WHEN i % 37 = 0 THEN NULL::INTEGER ELSE (i // 1000)::INTEGER END AS {c_rle_null},
                (i % 120)::INTEGER AS {c_bp_for},
                ((i * 3) + 500)::BIGINT AS {c_bp_delta},
                ((i * 9) + (i % 7))::BIGINT AS {c_bp_dfor},
                CAST(hash(i) >> 1 AS BIGINT) AS {c_uncomp},
                CASE
                    WHEN i < 122880 THEN i::INTEGER
                    WHEN i < 245760 THEN (i + 100000)::INTEGER
                    ELSE (i + 200000)::INTEGER
                END AS {c_rg},
                round(((i % 5000) * 0.125) + 1.5, 3)::DOUBLE AS {c_alp},
                CASE
                    WHEN i % 40 = 0 THEN NULL
                    WHEN i % 40 = 1 THEN ''
                    ELSE 'catval' || ((i % 25)::VARCHAR)
                END AS {c_dict},
                CASE
                    WHEN i % 50 = 0 THEN NULL
                    WHEN i % 50 = 1 THEN ''
                    WHEN i % 5 = 0 THEN 'https://svc.example.org/café/東京/🚀/' || lpad(i::VARCHAR, 7, '0') || '/end'
                    ELSE 'https://svc.example.org/catalog/alpha/' || lpad(i::VARCHAR, 7, '0') || '/detail'
                END AS {c_fsst},
                CASE
                    WHEN i % 2000 = 0 THEN NULL
                    WHEN i % 2000 = 1 THEN ''
                    ELSE md5((i * 11)::VARCHAR) || md5((i * 19 + 5)::VARCHAR)
                END AS {c_vuncomp}
            FROM range({row_count}) AS _gen(i);
            CHECKPOINT;
            """
        )
        storage_rows = con.execute(
            f"SELECT column_name, compression FROM pragma_storage_info('{table_name}') "
            "WHERE segment_type <> 'VALIDITY'"
        ).fetchall()
    finally:
        con.close()

    observed_encodings = {str(comp) for _, comp in storage_rows}
    required_encodings = {
        "Constant",
        "RLE",
        "BitPacking",
        "Dictionary",
        "FSST",
        "Uncompressed",
        "ALP",
    }
    assert required_encodings.issubset(observed_encodings), (
        f"Missing required encodings in 260K GPU fuzz table: {required_encodings - observed_encodings}"
    )

    lim = rng.randint(6, 12)
    t = table_name
    queries = [
        FuzzQuery("comp7_const_sum", f"SELECT SUM({c_const}), COUNT({c_const}) FROM {t}"),
        FuzzQuery("comp7_rle_sum", f"SELECT SUM({c_rle}), COUNT({c_rle}) FROM {t}"),
        FuzzQuery("comp7_rle_null_sum", f"SELECT COUNT(*), COUNT({c_rle_null}), SUM({c_rle_null}) FROM {t}"),
        FuzzQuery("comp7_rle_null_distinct", f"SELECT COUNT(DISTINCT {c_rle_null}) FROM {t}"),
        FuzzQuery("comp7_bp_for_sum", f"SELECT SUM({c_bp_for}), AVG({c_bp_for}) FROM {t}"),
        FuzzQuery("comp7_bp_cd_sum", f"SELECT SUM({c_bp_delta}), COUNT({c_bp_delta}) FROM {t}"),
        FuzzQuery("comp7_bp_df_sum", f"SELECT SUM({c_bp_dfor}), COUNT({c_bp_dfor}) FROM {t}"),
        FuzzQuery("comp7_uncomp_fixed_sum", f"SELECT SUM({c_uncomp}), COUNT({c_uncomp}) FROM {t}"),
        FuzzQuery("comp7_dict_like", f"SELECT COUNT(*) FROM {t} WHERE {c_dict} LIKE '%catval%'"),
        FuzzQuery("comp7_fsst_like_ascii", f"SELECT COUNT(*) FROM {t} WHERE {c_fsst} LIKE '%catalog%'"),
        FuzzQuery("comp7_fsst_like_utf8", f"SELECT COUNT(*) FROM {t} WHERE {c_fsst} LIKE '%東京%'"),
        FuzzQuery(
            "comp7_fsst_strlen_avg",
            f"SELECT {c_bp_for}, AVG(STRLEN({c_fsst})) AS a, COUNT(*) AS c FROM {t} "
            f"WHERE {c_fsst} <> '' GROUP BY {c_bp_for} HAVING COUNT(*) > 100 ORDER BY a DESC LIMIT {lim}",
        ),
        FuzzQuery(
            "comp7_fsst_length_avg",
            f"SELECT {c_bp_for}, AVG(LENGTH({c_fsst})) AS a, COUNT(*) AS c FROM {t} "
            f"WHERE {c_fsst} <> '' GROUP BY {c_bp_for} HAVING COUNT(*) > 100 ORDER BY a DESC LIMIT {lim}",
        ),
        FuzzQuery("comp7_vuncomp_like", f"SELECT COUNT(*) FROM {t} WHERE {c_vuncomp} LIKE '%ab%'"),
        FuzzQuery("comp7_dict_distinct", f"SELECT COUNT(DISTINCT {c_dict}) FROM {t}"),
        FuzzQuery(
            "comp7_sparse_rg_selective",
            f"SELECT {c_bp_for}, {c_dict}, COUNT(*) AS c FROM {t} "
            f"WHERE {c_rg} >= 450000 AND {c_rg} <= 460000 AND {c_dict} <> '' "
            f"GROUP BY {c_bp_for}, {c_dict} ORDER BY c DESC LIMIT {lim}",
        ),
        FuzzQuery(
            "comp7_unord_limit",
            f"SELECT {c_rle_null}, {c_dict}, COUNT(*) AS c FROM {t} "
            f"GROUP BY {c_rle_null}, {c_dict} LIMIT {lim}",
        ),
        FuzzQuery(
            "comp7_alp_sum_avg",
            f"SELECT SUM({c_alp}), AVG({c_alp}), COUNT({c_alp}) FROM {t}",
        ),
    ]

    ref_results = _run_reference_oracle(db_path, queries)
    cand_results: list[tuple[list[tuple[Any, ...]], dict[str, Any], dict[str, Any]]] = []
    with tenzza.connect(
        db_path,
        mode="gpu",
        device=device,
        read_only=True,
        require_native=True,
    ) as conn:
        for q in queries:
            rows = conn.execute(q.sql).fetchall()
            status = tenzza.status(conn)
            srow = conn.execute("SELECT * FROM tenzza_storage_stats()").fetchone()
            sstats = dict(zip((d[0] for d in conn.description), srow))
            assert tenzza.status(conn) == status, (
                f"tenzza_storage_stats() mutated tenzza_status() on [{q.family_tag}]"
            )
            cand_results.append((rows, status, sstats))

    seen_compressed_layouts: set[str] = set()
    for query, ref_rows, (cand_rows, status, sstats) in zip(queries, ref_results, cand_results):
        ok, reason = compare_query_results(cand_rows, ref_rows, query.sql, db_path=db_path)
        assert ok, (
            f"7-encoding GPU fuzz oracle mismatch on [{query.family_tag}]: {reason}\n"
            f"SQL: {query.sql}\ncand[:5]={cand_rows[:5]!r}\nref[:5]={ref_rows[:5]!r}"
        )
        assert status["selected_engine"] == "tenzza", f"[{query.family_tag}] {status}"
        assert status["cpu_fallback_executions"] == 0, f"[{query.family_tag}] {status}"
        assert status["native_physical_children"] == 0, f"[{query.family_tag}] {status}"
        if query.family_tag == "comp7_alp_sum_avg":
            assert status["kernel_tier"] in {"fused", "native_pipeline"}, f"[{query.family_tag}] {status}"
        else:
            assert status["kernel_tier"] == "fused", f"[{query.family_tag}] {status}"
            assert sstats["rg_scan_fallback_count"] == 0, (
                f"Unexpected rg_scan_fallback_count on [{query.family_tag}]: {sstats}"
            )
            if sstats["col_layout"] in {"COL_FIXED_COMP", "COL_VARCHAR_NATIVE_COMP"}:
                seen_compressed_layouts.add(sstats["col_layout"])
            else:
                # Warm VRAM hit on already-resident compressed columns keeps resident_bytes > 0.
                assert sstats["col_layout"] == "COL_ABSENT" and sstats["resident_bytes"] > 0, (
                    f"Unexpected col_layout on [{query.family_tag}]: {sstats}"
                )
    assert {"COL_FIXED_COMP", "COL_VARCHAR_NATIVE_COMP"}.issubset(seen_compressed_layouts), (
        f"Expected both compressed fixed & varchar layouts across batch, got {seen_compressed_layouts}"
    )


