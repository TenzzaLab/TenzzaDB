# SPDX-License-Identifier: Apache-2.0
"""Level 3 Whole-Plan Differential Fuzzer, Scoped SQLancer TLP, and State/Concurrency Invariance.

Features:
1. Seeded synthetic schema & query generator (``--seed``) using strictly neutral
   identifiers (e.g. ``t_rel_0_*``, ``k_id_*``, ``k_int_*``, ``v_dbl_*``, ``s_txt_*``).
2. Whole-plan differential parity against DuckDB 1.3.0 Oracle via the 3-stage
   tie-aware comparator.
3. Strictly scoped SQLancer Ternary Logic Partitioning (TLP):
   - ONLY applied to non-``LIMIT`` row queries
     (``Q(all) == Q(P) UNION ALL Q(NOT P) UNION ALL Q(P IS NULL)``)
     and strictly decomposable aggregates (``COUNT``, ``SUM``, ``MIN``, ``MAX``).
   - Explicitly REJECTS ``AVG``, ``COUNT(DISTINCT)``, ``DISTINCT``, ``LIMIT``,
     ``OFFSET``, ``HAVING``, window functions, and set operations to prevent
     false positives.
4. State & Concurrency Invariance verifying:
   ``Cold == Hot == TightBudget(256MB)-Evicted == parallel=4``
   (shared read-only connection with 4 concurrent ``conn.cursor()`` threads).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import datetime
import decimal
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Sequence

import duckdb

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for _entry in (str(PROJECT_ROOT / "python"), str(PROJECT_ROOT)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import tenzza  # noqa: E402
from verification.variants.harness import (  # noqa: E402
    DEFAULT_ABS_TOL,
    DEFAULT_CPU_THREADS,
    DEFAULT_REL_TOL,
    cell_matches,
    compare_query_results,
    is_gpu_device,
    normalize_row,
    normalize_value,
    parse_sql_structure,
    resolve_device,
    rows_match_multiset,
)

TIGHT_VRAM_BUDGET_BYTES = 268_435_456  # 256 MiB

_NEUTRAL_TABLE_RE = re.compile(r"^t_rel_\d+_[a-z0-9]{4,}$")
_NEUTRAL_COL_RE = re.compile(r"^(?:k|v|d|ts|s)_[a-z0-9_]+$")

_ASCII_TOKENS: tuple[str, ...] = (
    "alpha",
    "bravo",
    "delta",
    "gamma",
    "omega",
    "sigma",
    "kappa",
    "theta",
)

_UTF8_TOKENS: tuple[str, ...] = (
    "café",
    "東京",
    "αβγ",
    "naïve",
    "大阪",
    "λμν",
)

_NON_DECOMPOSABLE_AGG_RE = re.compile(
    r"\b(AVG|STDDEV|STDDEV_POP|STDDEV_SAMP|VARIANCE|VAR_POP|VAR_SAMP|"
    r"MEDIAN|QUANTILE|QUANTILE_CONT|QUANTILE_DISC|STRING_AGG|ARRAY_AGG|"
    r"LIST|FIRST|LAST|ANY_VALUE|MODE|BIT_XOR|PRODUCT)\s*\(",
    flags=re.IGNORECASE,
)

_SIMPLE_DECOMPOSABLE_AGG_RE = re.compile(
    r"^\s*(COUNT|SUM|MIN|MAX)\s*\(\s*([^()]+?)\s*\)\s*$",
    flags=re.IGNORECASE,
)

_ANY_AGG_RE = re.compile(
    r"\b(COUNT|SUM|MIN|MAX|AVG|STDDEV|VARIANCE|MEDIAN|QUANTILE|STRING_AGG|ARRAY_AGG)\s*\(",
    flags=re.IGNORECASE,
)


def _rand_suffix(rng: random.Random, length: int = 4) -> str:
    return "".join(rng.choices("abcdefghjkmnpqrstuvwxyz0123456789", k=length))


def _sql_quote(text: str) -> str:
    return "'" + text.replace("'", "''") + "'"


# ---------------------------------------------------------------------------
# Synthetic Non-Benchmark Schema & Table Generator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SyntheticSchemaSpec:
    schema_index: int
    row_count: int
    table_name: str
    col_id: str
    col_int: str
    col_opt_int: str
    col_flag: str
    col_v_i64: str
    col_v_dbl: str
    col_v_opt: str
    col_day: str
    col_ts: str
    col_txt: str
    col_txt_opt: str
    group_cardinality: int
    sample_id: int
    missing_id: int
    ascii_tokens: tuple[str, str]
    utf8_token: str
    date_start: str
    date_mid: str

    def all_columns(self) -> tuple[str, ...]:
        return (
            self.col_id,
            self.col_int,
            self.col_opt_int,
            self.col_flag,
            self.col_v_i64,
            self.col_v_dbl,
            self.col_v_opt,
            self.col_day,
            self.col_ts,
            self.col_txt,
            self.col_txt_opt,
        )


def generate_synthetic_schema(
    rng: random.Random,
    *,
    schema_index: int = 0,
    row_count: int = 4_096,
) -> SyntheticSchemaSpec:
    """Generate a deterministic neutral synthetic table schema."""
    table_name = f"t_rel_{schema_index}_{_rand_suffix(rng, 5)}"
    col_id = f"k_id_{_rand_suffix(rng)}"
    col_int = f"k_int_{_rand_suffix(rng)}"
    col_opt_int = f"k_opt_{_rand_suffix(rng)}"
    col_flag = f"k_flag_{_rand_suffix(rng)}"
    col_v_i64 = f"v_i64_{_rand_suffix(rng)}"
    col_v_dbl = f"v_dbl_{_rand_suffix(rng)}"
    col_v_opt = f"v_opt_{_rand_suffix(rng)}"
    col_day = f"d_day_{_rand_suffix(rng)}"
    col_ts = f"ts_evt_{_rand_suffix(rng)}"
    col_txt = f"s_txt_{_rand_suffix(rng)}"
    col_txt_opt = f"s_opt_{_rand_suffix(rng)}"

    assert _NEUTRAL_TABLE_RE.fullmatch(table_name), f"invalid neutral table name: {table_name}"
    all_cols = (
        col_id,
        col_int,
        col_opt_int,
        col_flag,
        col_v_i64,
        col_v_dbl,
        col_v_opt,
        col_day,
        col_ts,
        col_txt,
        col_txt_opt,
    )
    assert len(set(all_cols)) == len(all_cols)
    for col in all_cols:
        assert _NEUTRAL_COL_RE.fullmatch(col), f"invalid neutral column name: {col}"

    group_cardinality = rng.randint(12, 28)
    toks = rng.sample(_ASCII_TOKENS, 2)
    utf8_tok = rng.choice(_UTF8_TOKENS)
    year = rng.choice((2022, 2023, 2024))
    month = rng.randint(1, 9)
    date_start = f"{year:04d}-{month:02d}-01"
    date_mid = f"{year:04d}-{month:02d}-10"

    sample_id = rng.randint(0, max(0, row_count - 1))
    missing_id = row_count + rng.randint(1000, 9999)

    return SyntheticSchemaSpec(
        schema_index=schema_index,
        row_count=row_count,
        table_name=table_name,
        col_id=col_id,
        col_int=col_int,
        col_opt_int=col_opt_int,
        col_flag=col_flag,
        col_v_i64=col_v_i64,
        col_v_dbl=col_v_dbl,
        col_v_opt=col_v_opt,
        col_day=col_day,
        col_ts=col_ts,
        col_txt=col_txt,
        col_txt_opt=col_txt_opt,
        group_cardinality=group_cardinality,
        sample_id=sample_id,
        missing_id=missing_id,
        ascii_tokens=(toks[0], toks[1]),
        utf8_token=utf8_tok,
        date_start=date_start,
        date_mid=date_mid,
    )


def populate_synthetic_table(
    db_path: str | os.PathLike[str],
    spec: SyntheticSchemaSpec,
    rng: random.Random,
) -> Path:
    """Populate and checkpoint one synthetic DuckDB table."""
    dest = Path(db_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tok_a, tok_b = spec.ascii_tokens
    tok_u = spec.utf8_token
    mult = rng.choice((11, 13, 17, 19, 23))
    bias = rng.randint(50, 300)

    con = duckdb.connect(os.fspath(dest), config={"threads": "4"})
    try:
        con.execute(
            f"""
            CREATE OR REPLACE TABLE {spec.table_name} AS
            SELECT
                i::BIGINT AS {spec.col_id},
                ((i * 5 + 1) % {spec.group_cardinality})::INTEGER AS {spec.col_int},
                CASE WHEN i % 9 = 0 THEN NULL ELSE ((i * 3) % {spec.group_cardinality})::INTEGER END AS {spec.col_opt_int},
                CASE WHEN i % 5 = 0 THEN 0 WHEN i % 5 = 1 THEN -1 ELSE (i % 4) END::SMALLINT AS {spec.col_flag},
                CAST(((i * {mult}) % 5000) - {bias} AS BIGINT) AS {spec.col_v_i64},
                CASE
                    WHEN i % 17 = 0 THEN NULL
                    WHEN i % 19 = 0 THEN CAST(-0.0 AS DOUBLE)
                    WHEN i % 23 = 0 THEN CAST(0.0 AS DOUBLE)
                    ELSE CAST(((i % 400) * 0.25) - 20.0 AS DOUBLE)
                END AS {spec.col_v_dbl},
                CASE WHEN i % 11 = 0 THEN NULL ELSE CAST(((i * {mult}) % 2000) - 500 AS INTEGER) END AS {spec.col_v_opt},
                CAST(DATE '{spec.date_start}' + CAST(i % 24 AS INTEGER) AS DATE) AS {spec.col_day},
                CAST(TIMESTAMP '{spec.date_start} 00:00:00' + INTERVAL '1 second' * ((i * 13) % 86400) AS TIMESTAMP) AS {spec.col_ts},
                CASE
                    WHEN i % 12 = 0 THEN ''
                    WHEN i % 12 IN (1, 2) THEN {_sql_quote(tok_a + '_')} || ((i % 20)::VARCHAR)
                    WHEN i % 12 IN (3, 4) THEN {_sql_quote(tok_u + '_')} || ((i % 16)::VARCHAR)
                    ELSE {_sql_quote(tok_b + '_')} || ((i % 24)::VARCHAR)
                END AS {spec.col_txt},
                CASE
                    WHEN i % 13 = 0 THEN NULL
                    WHEN i % 13 = 1 THEN ''
                    WHEN i % 13 IN (2, 3) THEN {_sql_quote(tok_a + '_opt_')} || ((i % 14)::VARCHAR)
                    WHEN i % 13 = 4 THEN {_sql_quote(tok_u + '_opt_')} || ((i % 10)::VARCHAR)
                    ELSE {_sql_quote('item_')} || ((i % 18)::VARCHAR)
                END AS {spec.col_txt_opt}
            FROM range({spec.row_count}) tbl(i);
            CHECKPOINT;
            """
        )
    finally:
        con.close()
    return dest


# ---------------------------------------------------------------------------
# Whole-Plan Differential Query Generator & Runner
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FuzzedSqlQuery:
    query_id: str
    category: str
    sql: str


@dataclass
class DifferentialCheckResult:
    query_id: str
    category: str
    sql: str
    mode: str
    device: str
    passed: bool
    skipped: bool
    reason: str
    row_count: int
    oracle_row_count: int
    elapsed_ms: float
    error: str | None = None


def generate_differential_queries(
    spec: SyntheticSchemaSpec,
    rng: random.Random,
    *,
    count: int = 16,
) -> list[FuzzedSqlQuery]:
    """Generate diverse whole-plan differential SQL queries for a synthetic table."""
    t = spec.table_name
    tok_a, tok_b = spec.ascii_tokens
    tok_u = spec.utf8_token
    lim = rng.randint(5, 12)
    off = rng.randint(1, 3)
    thresh = rng.randint(-100, 1200)

    templates: list[tuple[str, str]] = [
        ("ungrouped_fixed_agg", f"SELECT COUNT(*), SUM({spec.col_v_i64}), MIN({spec.col_v_i64}), MAX({spec.col_v_i64}) FROM {t}"),
        ("ungrouped_nullable_agg", f"SELECT COUNT(*), COUNT({spec.col_v_opt}), SUM({spec.col_v_opt}), AVG({spec.col_v_dbl}) FROM {t} WHERE {spec.col_flag} <> 0"),
        ("count_distinct_int", f"SELECT COUNT(DISTINCT {spec.col_int}), COUNT(DISTINCT {spec.col_opt_int}) FROM {t}"),
        ("count_distinct_str", f"SELECT COUNT(DISTINCT {spec.col_txt}), COUNT(DISTINCT {spec.col_txt_opt}) FROM {t}"),
        ("like_ascii", f"SELECT COUNT(*) FROM {t} WHERE {spec.col_txt} LIKE {_sql_quote('%' + tok_a + '%')}"),
        ("like_utf8", f"SELECT COUNT(*) FROM {t} WHERE {spec.col_txt} LIKE {_sql_quote('%' + tok_u + '%')}"),
        ("not_like_and_flag", f"SELECT COUNT(*) FROM {t} WHERE {spec.col_txt} NOT LIKE {_sql_quote('%' + tok_b + '%')} AND {spec.col_flag} >= 0"),
        ("grouped_topn", f"SELECT {spec.col_int}, COUNT(*) AS c, SUM({spec.col_v_i64}) AS s FROM {t} GROUP BY {spec.col_int} ORDER BY c DESC, {spec.col_int} ASC LIMIT {lim}"),
        ("grouped_offset", f"SELECT {spec.col_int}, COUNT(*) AS c FROM {t} WHERE {spec.col_day} >= DATE '{spec.date_mid}' GROUP BY {spec.col_int} ORDER BY c DESC, {spec.col_int} ASC LIMIT {lim} OFFSET {off}"),
        ("grouped_having", f"SELECT {spec.col_int}, AVG(STRLEN({spec.col_txt})) AS al, COUNT(*) AS c FROM {t} WHERE {spec.col_txt} <> '' GROUP BY {spec.col_int} HAVING COUNT(*) > 5 ORDER BY al DESC, {spec.col_int} ASC LIMIT {lim}"),
        ("grouped_multi_key", f"SELECT {spec.col_flag}, {spec.col_txt}, COUNT(*) AS c FROM {t} WHERE {spec.col_txt} <> '' GROUP BY {spec.col_flag}, {spec.col_txt} ORDER BY c DESC, {spec.col_flag} ASC, {spec.col_txt} ASC LIMIT {lim}"),
        ("case_when_grouped", f"SELECT {spec.col_flag}, CASE WHEN {spec.col_v_i64} > {thresh} THEN 'hi' ELSE 'lo' END AS band, COUNT(*) AS c, SUM({spec.col_v_i64}) AS s FROM {t} GROUP BY {spec.col_flag}, band ORDER BY c DESC, {spec.col_flag} ASC, band ASC"),
        ("date_trunc_grouped", f"SELECT DATE_TRUNC('minute', {spec.col_ts}) AS mb, COUNT(*) AS c FROM {t} WHERE {spec.col_day} >= DATE '{spec.date_mid}' GROUP BY mb ORDER BY mb ASC LIMIT {lim}"),
        ("point_lookup_hit", f"SELECT {spec.col_id}, {spec.col_v_i64}, {spec.col_txt} FROM {t} WHERE {spec.col_id} = {spec.sample_id}"),
        ("point_lookup_miss", f"SELECT {spec.col_id}, {spec.col_v_i64} FROM {t} WHERE {spec.col_id} = {spec.missing_id}"),
        ("filtered_rows_no_limit", f"SELECT {spec.col_id}, {spec.col_int}, {spec.col_v_i64}, {spec.col_txt_opt} FROM {t} WHERE {spec.col_v_i64} > {thresh} AND {spec.col_flag} <> -1 ORDER BY {spec.col_id} ASC"),
        ("grouped_nullable_key", f"SELECT {spec.col_opt_int}, COUNT(*) AS c, MIN({spec.col_v_opt}) AS mn, MAX({spec.col_v_opt}) AS mx FROM {t} GROUP BY {spec.col_opt_int} ORDER BY c DESC, {spec.col_opt_int} ASC NULLS LAST"),
        ("extract_minute_grouped", f"SELECT {spec.col_flag}, EXTRACT(MINUTE FROM {spec.col_ts}) AS mn, COUNT(*) AS c FROM {t} GROUP BY {spec.col_flag}, mn ORDER BY c DESC, {spec.col_flag} ASC, mn ASC LIMIT {lim}"),
    ]

    if count <= len(templates):
        picked = list(templates[:count])
    else:
        picked = list(templates)
        while len(picked) < count:
            cat, tmpl = rng.choice(templates)
            picked.append((cat, tmpl))

    return [
        FuzzedSqlQuery(query_id=f"diff_{i:02d}_{cat}", category=cat, sql=sql)
        for i, (cat, sql) in enumerate(picked)
    ]


def _is_expected_strict_unsupported(exc: Exception) -> bool:
    msg = str(exc)
    return (
        "NATIVE_PLAN_UNAVAILABLE" in msg
        or "UNSUPPORTED_" in msg
        or "NotImplementedException" in type(exc).__name__
    )


def run_differential_parity(
    db_path: str | os.PathLike[str],
    queries: Sequence[FuzzedSqlQuery],
    *,
    device: str | None = None,
    modes: Sequence[str] | None = None,
    cpu_threads: int = DEFAULT_CPU_THREADS,
    rel_tol: float = DEFAULT_REL_TOL,
    abs_tol: float = DEFAULT_ABS_TOL,
) -> list[DifferentialCheckResult]:
    """Compare all generated queries across modes against DuckDB 1.3.0 Oracle."""
    target_device = resolve_device(device)
    eff_modes = (
        tuple(modes)
        if modes is not None
        else (("auto", "gpu") if is_gpu_device(target_device) else ("auto",))
    )

    oracle_map: dict[str, list[tuple[Any, ...]]] = {}
    with tenzza.connect(
        db_path, mode="duckdb", device="cpu", read_only=True, cpu_threads=cpu_threads
    ) as oracle_conn:
        for q in queries:
            oracle_map[q.query_id] = oracle_conn.execute(q.sql).fetchall()

    results: list[DifferentialCheckResult] = []
    for mode in eff_modes:
        if mode == "gpu" and not is_gpu_device(target_device):
            continue
        raw_runs: list[
            tuple[FuzzedSqlQuery, list[tuple[Any, ...]] | None, float, Exception | None]
        ] = []
        with tenzza.connect(
            db_path,
            mode=mode,
            device=target_device,
            read_only=True,
            cpu_threads=cpu_threads,
        ) as conn:
            for q in queries:
                t0 = time.perf_counter()
                try:
                    cand = conn.execute(q.sql).fetchall()
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    raw_runs.append((q, cand, elapsed_ms, None))
                except Exception as exc:
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    raw_runs.append((q, None, elapsed_ms, exc))

        for q, cand, elapsed_ms, exc in raw_runs:
            ref = oracle_map[q.query_id]
            if exc is None:
                assert cand is not None
                ok, reason = compare_query_results(
                    cand, ref, q.sql, db_path=db_path, rel_tol=rel_tol, abs_tol=abs_tol
                )
                results.append(
                    DifferentialCheckResult(
                        query_id=q.query_id,
                        category=q.category,
                        sql=q.sql,
                        mode=mode,
                        device=target_device,
                        passed=ok,
                        skipped=False,
                        reason=reason,
                        row_count=len(cand),
                        oracle_row_count=len(ref),
                        elapsed_ms=round(elapsed_ms, 3),
                    )
                )
            else:
                can_skip = mode != "auto" and _is_expected_strict_unsupported(exc)
                results.append(
                    DifferentialCheckResult(
                        query_id=q.query_id,
                        category=q.category,
                        sql=q.sql,
                        mode=mode,
                        device=target_device,
                        passed=can_skip,
                        skipped=can_skip,
                        reason=(
                            f"skipped_unsupported_in_{mode}"
                            if can_skip
                            else f"error: {type(exc).__name__}"
                        ),
                        row_count=-1,
                        oracle_row_count=len(ref),
                        elapsed_ms=round(elapsed_ms, 3),
                        error=f"{type(exc).__name__}: {exc}",
                    )
                )
    return results


# ---------------------------------------------------------------------------
# Strictly Scoped SQLancer Ternary Logic Partitioning (TLP)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TlpEligibility:
    eligible: bool
    kind: str  # "row", "aggregate", or "rejected"
    reason: str
    agg_kinds: tuple[str | None, ...] = ()  # None for group key, else "COUNT"/"SUM"/"MIN"/"MAX"


@dataclass
class TlpCheckResult:
    sql: str
    predicate: str
    eligible: bool
    kind: str
    passed: bool
    skipped: bool
    reason: str
    all_row_count: int = 0
    partition_row_count: int = 0


def is_tlp_eligible(sql: str) -> TlpEligibility:
    """Strictly validate whether a SQL query is eligible for false-positive-free TLP.

    Allowed:
      1. Non-LIMIT row queries (no GROUP BY, no aggregates, no DISTINCT, no LIMIT/OFFSET).
      2. Strictly decomposable aggregates using ONLY ``COUNT``, ``SUM``, ``MIN``, ``MAX``
         (never ``AVG``, never ``COUNT(DISTINCT)``, never ``LIMIT``/``OFFSET``/``HAVING``).
    """
    cleaned = (sql or "").strip().rstrip(";").strip()
    if not cleaned:
        return TlpEligibility(False, "rejected", "empty SQL")

    parsed = parse_sql_structure(cleaned)
    if parsed["limit"] is not None or parsed["offset"] > 0:
        return TlpEligibility(False, "rejected", "LIMIT/OFFSET is not partition-invariant")
    if parsed["has_with"] or parsed["has_set_op"]:
        return TlpEligibility(False, "rejected", "CTE/set-op is outside TLP scope")
    if parsed["having_clause"]:
        return TlpEligibility(False, "rejected", "HAVING is not partition-decomposable")
    if re.search(r"\bOVER\s*\(", cleaned, flags=re.IGNORECASE):
        return TlpEligibility(False, "rejected", "window function is not partition-decomposable")

    select_clause = parsed["select_clause"]
    if not select_clause or not parsed["from_clause"]:
        return TlpEligibility(False, "rejected", "missing SELECT or FROM clause")
    if re.search(r"\bDISTINCT\b", select_clause, flags=re.IGNORECASE):
        return TlpEligibility(
            False, "rejected", "DISTINCT / COUNT(DISTINCT) is not partition-decomposable"
        )
    if _NON_DECOMPOSABLE_AGG_RE.search(select_clause):
        return TlpEligibility(
            False, "rejected", "non-decomposable aggregate (e.g. AVG) rejected by TLP guard"
        )

    if parsed["is_star"]:
        if parsed["has_group"]:
            return TlpEligibility(False, "rejected", "SELECT * with GROUP BY is invalid for TLP")
        return TlpEligibility(True, "row", "eligible non-LIMIT row query (SELECT *)")

    has_any_agg = any(bool(_ANY_AGG_RE.search(it["expr"])) for it in parsed["select_items"])
    if not has_any_agg and not parsed["has_group"]:
        return TlpEligibility(True, "row", "eligible non-LIMIT row query")

    agg_kinds: list[str | None] = []
    for item in parsed["select_items"]:
        expr = item["expr"].strip()
        if _ANY_AGG_RE.search(expr):
            match = _SIMPLE_DECOMPOSABLE_AGG_RE.fullmatch(expr)
            if not match:
                return TlpEligibility(
                    False,
                    "rejected",
                    f"complex or non-decomposable aggregate expression: {expr}",
                )
            func_name = match.group(1).upper()
            inner_arg = match.group(2)
            if re.search(r"\bDISTINCT\b", inner_arg, flags=re.IGNORECASE):
                return TlpEligibility(
                    False, "rejected", "COUNT(DISTINCT) is not partition-decomposable"
                )
            agg_kinds.append(func_name)
        else:
            if not parsed["has_group"]:
                return TlpEligibility(
                    False, "rejected", "mixed non-aggregate projection without GROUP BY"
                )
            agg_kinds.append(None)

    return TlpEligibility(
        True,
        "aggregate",
        "eligible strictly decomposable aggregate query (COUNT/SUM/MIN/MAX)",
        agg_kinds=tuple(agg_kinds),
    )


def _with_additional_where(parsed: dict[str, Any], extra_pred: str) -> str:
    """Rebuild query without ORDER BY, conjoining extra_pred into WHERE."""
    select_clause = parsed["select_clause"]
    from_clause = parsed["from_clause"]
    base_where = parsed["where_clause"]
    group_clause = parsed["group_clause"]

    if base_where:
        where_sql = f" WHERE ({base_where}) AND ({extra_pred})"
    else:
        where_sql = f" WHERE ({extra_pred})"
    group_sql = f" GROUP BY {group_clause}" if group_clause else ""
    return f"SELECT {select_clause} FROM {from_clause}{where_sql}{group_sql}"


def _rebuild_without_order(parsed: dict[str, Any]) -> str:
    select_clause = parsed["select_clause"]
    from_clause = parsed["from_clause"]
    where_sql = f" WHERE {parsed['where_clause']}" if parsed["where_clause"] else ""
    group_sql = f" GROUP BY {parsed['group_clause']}" if parsed["group_clause"] else ""
    return f"SELECT {select_clause} FROM {from_clause}{where_sql}{group_sql}"


def _combine_decomposable_values(kind: str, values: Sequence[Any]) -> Any:
    non_null = [normalize_value(v) for v in values if v is not None]
    if kind == "COUNT":
        return sum(int(v) for v in non_null) if non_null else 0
    if not non_null:
        return None
    if kind == "SUM":
        if all(isinstance(v, int) and not isinstance(v, bool) for v in non_null):
            return sum(non_null)
        if all(isinstance(v, (int, decimal.Decimal)) and not isinstance(v, bool) for v in non_null):
            total_dec = decimal.Decimal(0)
            for v in non_null:
                total_dec += v if isinstance(v, decimal.Decimal) else decimal.Decimal(v)
            return total_dec
        return sum(float(v) for v in non_null)
    if kind == "MIN":
        return min(non_null)
    if kind == "MAX":
        return max(non_null)
    raise ValueError(f"Unsupported decomposable aggregate kind: {kind}")


def _key_tuple(row: Sequence[Any], key_indices: Sequence[int]) -> tuple[Any, ...]:
    out = []
    for idx in key_indices:
        nv = normalize_value(row[idx])
        if nv is None:
            out.append((0, ""))
        elif isinstance(nv, bool):
            out.append((1, int(nv)))
        elif isinstance(nv, int):
            out.append((2, nv))
        elif isinstance(nv, float):
            if math.isnan(nv):
                out.append((3, "nan"))
            else:
                out.append((3, 0.0 if nv == 0.0 else nv))
        else:
            out.append((4, str(nv)))
    return tuple(out)


def run_tlp_check(
    conn: Any,
    sql: str,
    predicate: str,
    *,
    rel_tol: float = DEFAULT_REL_TOL,
    abs_tol: float = DEFAULT_ABS_TOL,
) -> TlpCheckResult:
    """Execute one scoped SQLancer TLP check on ``conn`` (skipping ineligible queries)."""
    elig = is_tlp_eligible(sql)
    if not elig.eligible:
        return TlpCheckResult(
            sql=sql,
            predicate=predicate,
            eligible=False,
            kind=elig.kind,
            passed=True,
            skipped=True,
            reason=elig.reason,
        )

    parsed = parse_sql_structure(sql)
    q_all = _rebuild_without_order(parsed)
    q_true = _with_additional_where(parsed, predicate)
    q_false = _with_additional_where(parsed, f"NOT ({predicate})")
    q_null = _with_additional_where(parsed, f"({predicate}) IS NULL")

    if elig.kind == "row":
        rows_all = conn.execute(q_all).fetchall()
        q_union = f"({q_true}) UNION ALL ({q_false}) UNION ALL ({q_null})"
        rows_tlp = conn.execute(q_union).fetchall()
        ok = rows_match_multiset(rows_all, rows_tlp, rel_tol=rel_tol, abs_tol=abs_tol)
        return TlpCheckResult(
            sql=sql,
            predicate=predicate,
            eligible=True,
            kind="row",
            passed=ok,
            skipped=False,
            reason="tlp_row_match" if ok else "tlp_row_mismatch",
            all_row_count=len(rows_all),
            partition_row_count=len(rows_tlp),
        )

    # Strictly decomposable aggregate TLP (COUNT / SUM / MIN / MAX)
    rows_all = [normalize_row(r) for r in conn.execute(q_all).fetchall()]
    part_rows = [
        [normalize_row(r) for r in conn.execute(q_part).fetchall()]
        for q_part in (q_true, q_false, q_null)
    ]
    key_indices = [i for i, ak in enumerate(elig.agg_kinds) if ak is None]
    agg_indices = [i for i, ak in enumerate(elig.agg_kinds) if ak is not None]

    if not key_indices:
        # Ungrouped aggregate: 1 row from each partition.
        combined_row: list[Any] = [None] * len(elig.agg_kinds)
        for col_i in agg_indices:
            ak = elig.agg_kinds[col_i]
            assert ak is not None
            col_vals = [pr[0][col_i] for pr in part_rows if pr]
            combined_row[col_i] = _combine_decomposable_values(ak, col_vals)
        recombined = [combined_row]
    else:
        grouped_buckets: dict[tuple[Any, ...], list[list[Any]]] = {}
        key_rep: dict[tuple[Any, ...], list[Any]] = {}
        for pr in part_rows:
            for row in pr:
                kt = _key_tuple(row, key_indices)
                grouped_buckets.setdefault(kt, []).append(row)
                if kt not in key_rep:
                    key_rep[kt] = [row[k] for k in key_indices]
        recombined = []
        for kt, bucket_rows in grouped_buckets.items():
            out_row: list[Any] = [None] * len(elig.agg_kinds)
            for pos, k_idx in enumerate(key_indices):
                out_row[k_idx] = key_rep[kt][pos]
            for col_i in agg_indices:
                ak = elig.agg_kinds[col_i]
                assert ak is not None
                out_row[col_i] = _combine_decomposable_values(
                    ak, [r[col_i] for r in bucket_rows]
                )
            recombined.append(out_row)

    ok = rows_match_multiset(rows_all, recombined, rel_tol=rel_tol, abs_tol=abs_tol)
    return TlpCheckResult(
        sql=sql,
        predicate=predicate,
        eligible=True,
        kind="aggregate",
        passed=ok,
        skipped=False,
        reason="tlp_agg_match" if ok else "tlp_agg_mismatch",
        all_row_count=len(rows_all),
        partition_row_count=len(recombined),
    )


def generate_tlp_test_cases(
    spec: SyntheticSchemaSpec, rng: random.Random
) -> list[tuple[str, str]]:
    """Generate eligible row + strictly decomposable aggregate TLP (sql, predicate) pairs."""
    t = spec.table_name
    tok_a, _ = spec.ascii_tokens
    preds = [
        f"{spec.col_v_opt} > 0",
        f"{spec.col_opt_int} >= {spec.group_cardinality // 2}",
        f"{spec.col_txt_opt} LIKE {_sql_quote('%' + tok_a + '%')}",
        f"({spec.col_v_i64} >= 200) AND ({spec.col_v_opt} IS NOT NULL)",
        f"({spec.col_v_dbl} > 0.0) OR ({spec.col_flag} = 0)",
    ]
    queries = [
        # Non-LIMIT row queries
        f"SELECT {spec.col_id}, {spec.col_int}, {spec.col_v_i64}, {spec.col_txt_opt} FROM {t}",
        f"SELECT {spec.col_id}, {spec.col_opt_int}, {spec.col_v_dbl}, {spec.col_txt} FROM {t} WHERE {spec.col_flag} <> -1",
        # Ungrouped strictly decomposable aggregates
        f"SELECT COUNT(*), COUNT({spec.col_v_opt}), SUM({spec.col_v_i64}), MIN({spec.col_v_i64}), MAX({spec.col_v_i64}) FROM {t}",
        f"SELECT COUNT(*), SUM({spec.col_v_opt}), MIN({spec.col_v_opt}), MAX({spec.col_v_opt}) FROM {t} WHERE {spec.col_txt} <> ''",
        # Grouped strictly decomposable aggregates
        f"SELECT {spec.col_int}, COUNT(*) AS c, SUM({spec.col_v_i64}) AS s, MIN({spec.col_v_i64}) AS mn, MAX({spec.col_v_i64}) AS mx FROM {t} GROUP BY {spec.col_int}",
        f"SELECT {spec.col_opt_int}, COUNT(*) AS c, COUNT({spec.col_v_opt}) AS cn, SUM({spec.col_v_opt}) AS s FROM {t} GROUP BY {spec.col_opt_int}",
    ]
    return [(q, preds[i % len(preds)]) for i, q in enumerate(queries)]


# ---------------------------------------------------------------------------
# State & Concurrency Invariance:
#   Cold == Hot == TightBudget(256MB)-Evicted == parallel=4
# ---------------------------------------------------------------------------


def _encode_rows_json(rows: Sequence[Sequence[Any]]) -> list[list[list[Any]]]:
    encoded: list[list[list[Any]]] = []
    for row in rows:
        erow: list[list[Any]] = []
        for raw in row:
            v = normalize_value(raw)
            if v is None:
                erow.append(["null", None])
            elif isinstance(v, bool):
                erow.append(["bool", v])
            elif isinstance(v, int):
                erow.append(["int", v])
            elif isinstance(v, decimal.Decimal):
                erow.append(["decimal", str(v)])
            elif isinstance(v, float):
                if math.isnan(v):
                    erow.append(["float", "nan"])
                elif math.isinf(v):
                    erow.append(["float", "+inf" if v > 0 else "-inf"])
                else:
                    erow.append(["float", v])
            else:
                erow.append(["str", str(v)])
        encoded.append(erow)
    return encoded


def _decode_rows_json(encoded: Sequence[Sequence[Sequence[Any]]]) -> list[list[Any]]:
    rows: list[list[Any]] = []
    for erow in encoded:
        row: list[Any] = []
        for tag, val in erow:
            if tag == "null":
                row.append(None)
            elif tag == "bool":
                row.append(bool(val))
            elif tag == "int":
                row.append(int(val))
            elif tag == "decimal":
                row.append(decimal.Decimal(str(val)))
            elif tag == "float":
                if val == "nan":
                    row.append(float("nan"))
                elif val == "+inf":
                    row.append(float("inf"))
                elif val == "-inf":
                    row.append(float("-inf"))
                else:
                    row.append(float(val))
            else:
                row.append(str(val))
        rows.append(row)
    return rows


def _build_eviction_pressure_db(pressure_db_path: Path) -> Path:
    """Create a fast ~340 MiB incompressible BIGINT table to force 256 MiB LRU eviction on GPU."""
    con = duckdb.connect(os.fspath(pressure_db_path), config={"threads": "4"})
    try:
        cols_sql = ",\n".join(
            f"CAST(hash(i + {c * 1_000_003}) >> 1 AS BIGINT) AS p_col_{c}"
            for c in range(40)
        )
        con.execute(
            f"CREATE OR REPLACE TABLE t_evict_pressure AS "
            f"SELECT {cols_sql} FROM range(1000000) tbl(i); "
            f"CHECKPOINT;"
        )
    finally:
        con.close()
    return pressure_db_path


_TIGHT_BUDGET_SUBPROCESS_SCRIPT = r"""
import decimal, json, math, os, sys
from pathlib import Path

repo_root = sys.argv[1]
db_path = sys.argv[2]
mode = sys.argv[3]
device = sys.argv[4]
queries = json.loads(sys.argv[5])
pressure_db = sys.argv[6]
cpu_threads = int(sys.argv[7])
budget_bytes = int(os.environ["TENZZA_GPU_STORE_BUDGET_BYTES"])

sys.path.insert(0, os.path.join(repo_root, "python"))
sys.path.insert(0, repo_root)
import tenzza
from verification.variants.harness import normalize_value, read_storage_stats

def encode_rows(rows):
    out = []
    for row in rows:
        erow = []
        for raw in row:
            v = normalize_value(raw)
            if v is None:
                erow.append(["null", None])
            elif isinstance(v, bool):
                erow.append(["bool", v])
            elif isinstance(v, int):
                erow.append(["int", v])
            elif isinstance(v, decimal.Decimal):
                erow.append(["decimal", str(v)])
            elif isinstance(v, float):
                if math.isnan(v):
                    erow.append(["float", "nan"])
                elif math.isinf(v):
                    erow.append(["float", "+inf" if v > 0 else "-inf"])
                else:
                    erow.append(["float", v])
            else:
                erow.append(["str", str(v)])
        out.append(erow)
    return out

is_gpu = device.startswith(("cuda:", "rocm:", "hip:"))
mem_limit = "6GB" if is_gpu else "256MB"
max_resident = 0
eviction_count = 0

# Phase 1: warm target queries in resident store
with tenzza.connect(
    db_path, mode=mode, device=device, read_only=True, cpu_threads=cpu_threads, memory_limit=mem_limit
) as conn:
    for q in queries:
        conn.execute(q["sql"]).fetchall()
        st = read_storage_stats(conn)
        max_resident = max(max_resident, int(st.get("resident_bytes", 0)))
        eviction_count = max(eviction_count, int(st.get("eviction_count", 0)))

# Phase 2: on GPU, sweep >320 MiB pressure columns under 256 MiB budget to trigger real LRU evictions
if is_gpu and pressure_db:
    with tenzza.connect(
        pressure_db, mode="auto", device=device, read_only=True, cpu_threads=cpu_threads, memory_limit=mem_limit
    ) as pconn:
        for idx in range(0, 40, 2):
            pconn.execute(f"SELECT SUM(p_col_{idx}), SUM(p_col_{idx + 1}) FROM t_evict_pressure").fetchall()
            st = read_storage_stats(pconn)
            max_resident = max(max_resident, int(st.get("resident_bytes", 0)))
            eviction_count = max(eviction_count, int(st.get("eviction_count", 0)))

# Phase 3: re-execute target queries AFTER tight-budget eviction & reload
results = {}
with tenzza.connect(
    db_path, mode=mode, device=device, read_only=True, cpu_threads=cpu_threads, memory_limit=mem_limit
) as conn:
    for q in queries:
        rows = conn.execute(q["sql"]).fetchall()
        st = read_storage_stats(conn)
        max_resident = max(max_resident, int(st.get("resident_bytes", 0)))
        eviction_count = max(eviction_count, int(st.get("eviction_count", 0)))
        results[q["query_id"]] = encode_rows(rows)

print(json.dumps({
    "budget_bytes": budget_bytes,
    "max_resident_bytes": max_resident,
    "eviction_count": eviction_count,
    "results": results,
}))
"""


@dataclass
class StateInvarianceReport:
    device: str
    mode: str
    query_count: int
    passed: bool
    failures: list[str] = field(default_factory=list)
    eviction_count: int = 0
    max_resident_bytes: int = 0
    budget_bytes: int = TIGHT_VRAM_BUDGET_BYTES
    parallel_threads: int = 4
    elapsed_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def verify_state_and_concurrency_invariance(
    db_path: str | os.PathLike[str],
    queries: Sequence[FuzzedSqlQuery],
    *,
    device: str | None = None,
    mode: str = "auto",
    cpu_threads: int = DEFAULT_CPU_THREADS,
    parallel_threads: int = 4,
    budget_bytes: int = TIGHT_VRAM_BUDGET_BYTES,
    trigger_gpu_eviction: bool = True,
    rel_tol: float = DEFAULT_REL_TOL,
    abs_tol: float = DEFAULT_ABS_TOL,
) -> StateInvarianceReport:
    """Verify Cold == Hot == TightBudget(256MB)-Evicted == parallel=4 invariance."""
    t_start = time.perf_counter()
    target_device = resolve_device(device)
    gpu_enabled = is_gpu_device(target_device)
    failures: list[str] = []

    # 0. DuckDB 1.3.0 Oracle ground truth
    oracle_map: dict[str, list[tuple[Any, ...]]] = {}
    with tenzza.connect(
        db_path, mode="duckdb", device="cpu", read_only=True, cpu_threads=cpu_threads
    ) as oracle_conn:
        for q in queries:
            oracle_map[q.query_id] = oracle_conn.execute(q.sql).fetchall()

    # 1. Cold & 2. Hot on a fresh read-only connection
    cold_map: dict[str, list[tuple[Any, ...]]] = {}
    hot_map: dict[str, list[tuple[Any, ...]]] = {}
    with tenzza.connect(
        db_path, mode=mode, device=target_device, read_only=True, cpu_threads=cpu_threads
    ) as conn:
        for q in queries:
            cold_map[q.query_id] = conn.execute(q.sql).fetchall()
        for q in queries:
            hot_map[q.query_id] = conn.execute(q.sql).fetchall()

    # 3. TightBudget(256MB)-Evicted in isolated child subprocess
    eviction_count = 0
    max_resident_bytes = 0
    evicted_map: dict[str, list[list[Any]]] = {}
    with tempfile.TemporaryDirectory(prefix="tenzza_evict_") as tmp_evict:
        pressure_arg = ""
        if gpu_enabled and trigger_gpu_eviction:
            pressure_path = Path(tmp_evict) / "evict_pressure.duckdb"
            _build_eviction_pressure_db(pressure_path)
            pressure_arg = str(pressure_path)

        env = os.environ.copy()
        env["TENZZA_GPU_STORE_BUDGET_BYTES"] = str(budget_bytes)
        env["TENZZA_LOCK_ORDER_STRICT"] = "1"
        payload_queries = json.dumps([{"query_id": q.query_id, "sql": q.sql} for q in queries])
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                _TIGHT_BUDGET_SUBPROCESS_SCRIPT,
                str(PROJECT_ROOT),
                os.fspath(db_path),
                mode,
                target_device,
                payload_queries,
                pressure_arg,
                str(cpu_threads),
            ],
            cwd=str(PROJECT_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        if proc.returncode != 0:
            failures.append(
                f"tight_budget_subprocess failed (rc={proc.returncode}): "
                f"stdout={proc.stdout[-400:]!r} stderr={proc.stderr[-400:]!r}"
            )
        else:
            summary = json.loads(proc.stdout.strip().splitlines()[-1])
            eviction_count = int(summary["eviction_count"])
            max_resident_bytes = int(summary["max_resident_bytes"])
            if max_resident_bytes > budget_bytes:
                failures.append(
                    f"tight_budget resident_bytes={max_resident_bytes} exceeded budget={budget_bytes}"
                )
            if gpu_enabled and trigger_gpu_eviction and eviction_count <= 0:
                failures.append(
                    f"tight_budget expected eviction_count > 0 on GPU, got {eviction_count}"
                )
            for qid, enc_rows in summary["results"].items():
                evicted_map[qid] = _decode_rows_json(enc_rows)

    # 4. parallel=4 via shared read-only connection + per-thread conn.cursor()
    parallel_round0: list[dict[str, list[tuple[Any, ...]]]] = [
        {} for _ in range(parallel_threads)
    ]
    parallel_results: list[dict[str, list[tuple[Any, ...]]]] = [
        {} for _ in range(parallel_threads)
    ]
    thread_errors: list[str] = []
    err_lock = threading.Lock()
    barrier = threading.Barrier(parallel_threads)

    with tenzza.connect(
        db_path, mode=mode, device=target_device, read_only=True, cpu_threads=cpu_threads
    ) as shared_conn:
        def _worker(tid: int) -> None:
            cur = shared_conn.cursor()
            try:
                barrier.wait(timeout=20.0)
                n = len(queries)
                for round_idx in range(2):
                    for step in range(n):
                        q = queries[(step + tid + round_idx) % n]
                        rows = cur.execute(q.sql).fetchall()
                        if round_idx == 0:
                            parallel_round0[tid][q.query_id] = rows
                        else:
                            parallel_results[tid][q.query_id] = rows
            except Exception as exc:
                with err_lock:
                    thread_errors.append(f"thread-{tid}: {type(exc).__name__}: {exc}")
            finally:
                cur.close()

        threads = [threading.Thread(target=_worker, args=(tid,)) for tid in range(parallel_threads)]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=60.0)
            if th.is_alive():
                failures.append(f"parallel worker {th.name} timed out")
        failures.extend(thread_errors)

    # 5. Cross-verify Oracle == Cold == Hot == TightBudget(256MB)-Evicted == parallel=4
    for q in queries:
        oracle_rows = oracle_map[q.query_id]
        state_pairs: list[tuple[str, Sequence[Sequence[Any]] | None]] = [
            ("cold", cold_map.get(q.query_id)),
            ("hot", hot_map.get(q.query_id)),
            ("tight_budget_evicted", evicted_map.get(q.query_id)),
        ]
        for tid in range(parallel_threads):
            state_pairs.append((f"parallel_t{tid}_r0", parallel_round0[tid].get(q.query_id)))
            state_pairs.append((f"parallel_t{tid}_r1", parallel_results[tid].get(q.query_id)))

        for state_name, cand_rows in state_pairs:
            if cand_rows is None:
                failures.append(f"{q.query_id}: missing result for state '{state_name}'")
                continue
            ok_oracle, reason_o = compare_query_results(
                cand_rows, oracle_rows, q.sql, db_path=db_path, rel_tol=rel_tol, abs_tol=abs_tol
            )
            if not ok_oracle:
                failures.append(f"{q.query_id}: {state_name} != oracle ({reason_o})")
            ok_cold, reason_c = compare_query_results(
                cand_rows,
                cold_map[q.query_id],
                q.sql,
                db_path=db_path,
                rel_tol=rel_tol,
                abs_tol=abs_tol,
            )
            if not ok_cold:
                failures.append(f"{q.query_id}: {state_name} != cold ({reason_c})")

    return StateInvarianceReport(
        device=target_device,
        mode=mode,
        query_count=len(queries),
        passed=(len(failures) == 0),
        failures=failures,
        eviction_count=eviction_count,
        max_resident_bytes=max_resident_bytes,
        budget_bytes=budget_bytes,
        parallel_threads=parallel_threads,
        elapsed_s=time.perf_counter() - t_start,
    )


# ---------------------------------------------------------------------------
# End-to-End Level 3 Runner & CLI
# ---------------------------------------------------------------------------


@dataclass
class Level3FuzzReport:
    seed: int
    device: str
    table_name: str
    row_count: int
    differential_results: list[DifferentialCheckResult]
    tlp_results: list[TlpCheckResult]
    state_report: StateInvarianceReport | None
    elapsed_s: float
    morsel_report: Any | None = None

    @property
    def passed(self) -> bool:
        diff_ok = all(r.passed for r in self.differential_results)
        tlp_ok = all(r.passed for r in self.tlp_results)
        state_ok = True if self.state_report is None else self.state_report.passed
        morsel_ok = True if self.morsel_report is None else bool(self.morsel_report.passed)
        return diff_ok and tlp_ok and state_ok and morsel_ok


def run_level3_fuzzer(
    *,
    seed: int = 20261207,
    device: str | None = None,
    row_count: int = 4_096,
    query_count: int = 16,
    verify_state: bool = True,
    trigger_gpu_eviction: bool = True,
    check_morsel_equiv: bool = False,
    morsel_rows: int = 16_384,
    cpu_threads: int = DEFAULT_CPU_THREADS,
) -> Level3FuzzReport:
    """Run whole-plan differential parity, scoped TLP, state invariance, and optional morsel equiv."""
    t_start = time.perf_counter()
    target_device = resolve_device(device)
    rng = random.Random(seed)
    spec = generate_synthetic_schema(rng, schema_index=0, row_count=row_count)

    with tempfile.TemporaryDirectory(prefix="tenzza_lvl3_") as td:
        db_path = Path(td) / f"fuzz_{seed}.duckdb"
        populate_synthetic_table(db_path, spec, rng)

        queries = generate_differential_queries(spec, rng, count=query_count)
        diff_results = run_differential_parity(
            db_path, queries, device=target_device, cpu_threads=cpu_threads
        )

        tlp_cases = generate_tlp_test_cases(spec, rng)
        tlp_results: list[TlpCheckResult] = []
        with tenzza.connect(
            db_path,
            mode="auto",
            device=target_device,
            read_only=True,
            cpu_threads=cpu_threads,
        ) as tlp_conn:
            for sql, pred in tlp_cases:
                tlp_results.append(run_tlp_check(tlp_conn, sql, pred))

        state_report: StateInvarianceReport | None = None
        if verify_state:
            state_queries = queries[: min(8, len(queries))]
            state_report = verify_state_and_concurrency_invariance(
                db_path,
                state_queries,
                device=target_device,
                mode="auto",
                cpu_threads=cpu_threads,
                trigger_gpu_eviction=trigger_gpu_eviction,
            )

    morsel_report: Any | None = None
    if check_morsel_equiv:
        from verification.plan_fuzz.morsel_equiv import run_morsel_equivalence_fuzz

        morsel_table_rows = max(row_count, 65_536) if is_gpu_device(target_device) else row_count
        eff_morsel_rows = (
            min(morsel_rows, max(1_024, morsel_table_rows // 4))
            if morsel_rows >= morsel_table_rows
            else morsel_rows
        )
        morsel_report = run_morsel_equivalence_fuzz(
            device=target_device,
            seed=seed,
            rows=morsel_table_rows,
            morsel_rows=eff_morsel_rows,
            cpu_threads=cpu_threads,
        )

    return Level3FuzzReport(
        seed=seed,
        device=target_device,
        table_name=spec.table_name,
        row_count=row_count,
        differential_results=diff_results,
        tlp_results=tlp_results,
        state_report=state_report,
        elapsed_s=time.perf_counter() - t_start,
        morsel_report=morsel_report,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Level 3 Whole-Plan Differential + Scoped TLP + State/Concurrency Fuzzer"
    )
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--rows", type=int, default=4_096)
    parser.add_argument("--queries", type=int, default=16)
    parser.add_argument("--skip-state", action="store_true")
    parser.add_argument(
        "--check-morsel-equiv",
        action="store_true",
        help="Also run Morsel == FullTable == DuckDB CPU equivalence fuzzer",
    )
    parser.add_argument(
        "--morsel-rows",
        type=int,
        default=16_384,
        help="Morsel row size for --check-morsel-equiv (default: 16384)",
    )
    args = parser.parse_args(argv)

    report = run_level3_fuzzer(
        seed=args.seed,
        device=args.device,
        row_count=args.rows,
        query_count=args.queries,
        verify_state=not args.skip_state,
        check_morsel_equiv=args.check_morsel_equiv,
        morsel_rows=args.morsel_rows,
    )
    diff_fail = [r for r in report.differential_results if not r.passed]
    tlp_fail = [r for r in report.tlp_results if not r.passed]
    morsel_status = (
        f"{report.morsel_report.passed} (fail={len(report.morsel_report.failures)})"
        if report.morsel_report is not None
        else "skipped"
    )
    print(
        f"Level 3 PlanFuzzer: passed={report.passed} seed={report.seed} device={report.device} "
        f"diff={len(report.differential_results)} (fail={len(diff_fail)}) "
        f"tlp={len(report.tlp_results)} (fail={len(tlp_fail)}) "
        f"state_ok={report.state_report.passed if report.state_report else 'skipped'} "
        f"morsel_ok={morsel_status} "
        f"elapsed={report.elapsed_s:.2f}s"
    )
    if not report.passed:
        for r in diff_fail:
            print(f"DIFF FAIL [{r.mode}] {r.query_id}: {r.reason} {r.error or ''}", file=sys.stderr)
        for r in tlp_fail:
            print(f"TLP FAIL {r.kind}: {r.reason} sql={r.sql} pred={r.predicate}", file=sys.stderr)
        if report.state_report and not report.state_report.passed:
            for msg in report.state_report.failures:
                print(f"STATE FAIL: {msg}", file=sys.stderr)
        if report.morsel_report is not None and not report.morsel_report.passed:
            for fail in report.morsel_report.failures:
                print(
                    f"MORSEL FAIL {fail.query_id} ({fail.family}): {fail.reason} "
                    f"{fail.error or ''}",
                    file=sys.stderr,
                )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
