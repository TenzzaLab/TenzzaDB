# SPDX-License-Identifier: Apache-2.0
"""MorselPipeline == FullTable Resident == DuckDB CPU Oracle Equivalence Fuzzer.

Generates deterministic seeded synthetic fact + dimension tables and randomized
SQL workloads spanning Scan, Filter, Project, Agg, Join, Sort, TopN, and Window
operators, then verifies 100% tie-aware exact equivalence across:
  1. DuckDB 1.3.0 CPU Oracle (``mode="duckdb", device="cpu"``)
  2. FullTable resident GPU execution (``SET tenzza_morsel_rows = 0``)
  3. MorselPipeline multi-morsel GPU execution (``SET tenzza_morsel_rows = N``)

Asserts ``Morsel == FullTable == DuckDB CPU`` and ``selected_engine == 'tenzza'``
on GPU devices for every executed query.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import os
from pathlib import Path
import random
import sys
import tempfile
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
    compare_query_results,
    is_gpu_device,
    read_status,
    resolve_device,
)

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


def _rand_suffix(rng: random.Random, length: int = 4) -> str:
    return "".join(rng.choices("abcdefghjkmnpqrstuvwxyz0123456789", k=length))


def _sql_quote(text: str) -> str:
    return "'" + text.replace("'", "''") + "'"


@dataclass(frozen=True)
class MorselSchemaSpec:
    """Deterministic neutral fact + dimension schema for morsel equivalence fuzzing."""

    fact_table: str
    dim_table: str
    row_count: int
    dim_count: int
    group_cardinality: int
    ascii_tokens: tuple[str, str]
    utf8_token: str
    date_start: str
    date_mid: str


@dataclass(frozen=True)
class MorselFuzzQuery:
    """Single randomized SQL query tagged by operator family."""

    query_id: str
    family: str
    sql: str


@dataclass
class MorselQueryRecord:
    """Comparison record for one query across Oracle, FullTable, and Morsel paths."""

    query_id: str
    family: str
    sql: str
    passed: bool
    reason: str
    oracle_rows: int
    fulltable_rows: int
    morsel_rows_out: int
    fulltable_engine: str = ""
    morsel_engine: str = ""
    fulltable_ms: float = 0.0
    morsel_ms: float = 0.0
    error: str | None = None


@dataclass
class MorselEquivReport:
    """Aggregate report for a Morsel == FullTable == Oracle fuzz run."""

    seed: int
    device: str
    rows: int
    morsel_rows: int
    records: list[MorselQueryRecord] = field(default_factory=list)
    elapsed_s: float = 0.0

    @property
    def passed(self) -> bool:
        return len(self.records) > 0 and all(rec.passed for rec in self.records)

    @property
    def failures(self) -> list[MorselQueryRecord]:
        return [rec for rec in self.records if not rec.passed]

    @property
    def families_covered(self) -> tuple[str, ...]:
        return tuple(sorted({rec.family for rec in self.records}))

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "device": self.device,
            "rows": self.rows,
            "morsel_rows": self.morsel_rows,
            "passed": self.passed,
            "total": len(self.records),
            "failures": len(self.failures),
            "families_covered": list(self.families_covered),
            "elapsed_s": round(self.elapsed_s, 4),
            "records": [asdict(rec) for rec in self.records],
        }


def generate_morsel_schema(
    rng: random.Random,
    *,
    rows: int = 65_536,
) -> MorselSchemaSpec:
    """Generate neutral fact + dimension table names and distribution parameters."""
    suf = _rand_suffix(rng, 5)
    dim_count = max(32, min(2048, rows // 32))
    group_cardinality = rng.randint(16, 48)
    toks = rng.sample(_ASCII_TOKENS, 2)
    utf8_tok = rng.choice(_UTF8_TOKENS)
    year = rng.choice((2022, 2023, 2024))
    month = rng.randint(1, 9)
    return MorselSchemaSpec(
        fact_table=f"t_morsel_fact_{suf}",
        dim_table=f"t_morsel_dim_{suf}",
        row_count=int(rows),
        dim_count=int(dim_count),
        group_cardinality=int(group_cardinality),
        ascii_tokens=(toks[0], toks[1]),
        utf8_token=utf8_tok,
        date_start=f"{year:04d}-{month:02d}-01",
        date_mid=f"{year:04d}-{month:02d}-10",
    )


def populate_morsel_tables(
    db_path: str | os.PathLike[str],
    spec: MorselSchemaSpec,
    rng: random.Random,
) -> Path:
    """Populate checkpointed synthetic fact and dimension tables for morsel equivalence."""
    dest = Path(db_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tok_a, tok_b = spec.ascii_tokens
    tok_u = spec.utf8_token
    mult = rng.choice((11, 13, 17, 19, 23))
    bias = rng.randint(50, 350)

    con = duckdb.connect(os.fspath(dest), config={"threads": "4"})
    try:
        con.execute(
            f"""
            CREATE OR REPLACE TABLE {spec.fact_table} AS
            SELECT
                i::BIGINT AS k_id,
                ((i * 5 + 1) % {spec.group_cardinality})::INTEGER AS k_grp,
                (i % {spec.dim_count})::INTEGER AS k_dim,
                CASE WHEN i % 9 = 0 THEN NULL ELSE ((i * 3) % {spec.group_cardinality})::INTEGER END AS k_opt,
                CASE WHEN i % 5 = 0 THEN 0 WHEN i % 5 = 1 THEN -1 ELSE (i % 4) END::SMALLINT AS k_flag,
                CAST(((i * {mult}) % 5000) - {bias} AS BIGINT) AS v_i64,
                CASE
                    WHEN i % 17 = 0 THEN NULL
                    WHEN i % 19 = 0 THEN CAST(-0.0 AS DOUBLE)
                    WHEN i % 23 = 0 THEN CAST(0.0 AS DOUBLE)
                    ELSE CAST(((i % 400) * 0.25) - 20.0 AS DOUBLE)
                END AS v_dbl,
                CASE WHEN i % 11 = 0 THEN NULL ELSE CAST(((i * {mult}) % 2000) - 500 AS INTEGER) END AS v_opt,
                CAST(DATE '{spec.date_start}' + CAST(i % 24 AS INTEGER) AS DATE) AS d_day,
                CAST(TIMESTAMP '{spec.date_start} 00:00:00' + INTERVAL '1 second' * ((i * 13) % 86400) AS TIMESTAMP) AS ts_evt,
                CASE
                    WHEN i % 12 = 0 THEN ''
                    WHEN i % 12 IN (1, 2) THEN {_sql_quote(tok_a + '_')} || ((i % 20)::VARCHAR)
                    WHEN i % 12 IN (3, 4) THEN {_sql_quote(tok_u + '_')} || ((i % 16)::VARCHAR)
                    ELSE {_sql_quote(tok_b + '_')} || ((i % 24)::VARCHAR)
                END AS s_txt,
                CASE
                    WHEN i % 13 = 0 THEN NULL
                    WHEN i % 13 = 1 THEN ''
                    WHEN i % 13 IN (2, 3) THEN {_sql_quote(tok_a + '_opt_')} || ((i % 14)::VARCHAR)
                    ELSE {_sql_quote('item_')} || ((i % 18)::VARCHAR)
                END AS s_opt
            FROM range({spec.row_count}) tbl(i);
            """
        )
        # Keep ~85% of dim keys present so LEFT JOIN exercises both matched and NULL-extended rows.
        present_dims = max(16, (spec.dim_count * 85) // 100)
        con.execute(
            f"""
            CREATE OR REPLACE TABLE {spec.dim_table} AS
            SELECT
                i::INTEGER AS k_dim,
                (i % 16)::INTEGER AS region_id,
                'region_' || ((i % 16)::VARCHAR) AS region_name,
                CAST(((i % 50) + 1) * 0.5 AS DOUBLE) AS dim_weight
            FROM range({present_dims}) tbl(i);
            CHECKPOINT;
            """
        )
    finally:
        con.close()
    return dest


def generate_morsel_queries(
    spec: MorselSchemaSpec,
    rng: random.Random,
    *,
    count: int = 20,
) -> list[MorselFuzzQuery]:
    """Generate randomized SQL queries spanning Scan/Filter/Project/Agg/Join/Sort/TopN/Window."""
    f = spec.fact_table
    d = spec.dim_table
    tok_a, tok_b = spec.ascii_tokens
    tok_u = spec.utf8_token
    lim = rng.randint(8, 20)
    off = rng.randint(1, 5)
    thresh = rng.randint(-50, 1400)
    win_lim = rng.randint(2, 4)

    templates: list[tuple[str, str]] = [
        # Scan & Filter
        (
            "scan",
            f"SELECT k_id, k_grp, v_i64, s_txt FROM {f} "
            f"WHERE k_id < 250 ORDER BY k_id ASC",
        ),
        (
            "filter",
            f"SELECT COUNT(*), SUM(v_i64) FROM {f} "
            f"WHERE v_i64 > {thresh} AND k_flag >= 0 AND v_opt IS NOT NULL",
        ),
        (
            "filter",
            f"SELECT COUNT(*), MIN(k_id), MAX(k_id) FROM {f} "
            f"WHERE s_txt LIKE {_sql_quote('%' + tok_a + '%')} "
            f"OR s_txt LIKE {_sql_quote('%' + tok_u + '%')}",
        ),
        (
            "filter",
            f"SELECT COUNT(*) FROM {f} "
            f"WHERE s_txt NOT LIKE {_sql_quote('%' + tok_b + '%')} AND s_opt IS NOT NULL",
        ),
        # Project (including unfiltered equal-row-count morsel projection & expr-agg P0-2 guards)
        (
            "project",
            f"SELECT k_id + 1 AS x_plus_1, (v_i64 * 2 + 1) AS y_expr "
            f"FROM {f} ORDER BY x_plus_1 ASC",
        ),
        (
            "agg",
            f"SELECT k_grp, COUNT(*) AS c, SUM(v_opt + 1) AS s_opt, AVG(v_opt + 1) AS a_opt "
            f"FROM {f} GROUP BY k_grp ORDER BY k_grp ASC",
        ),
        (
            "project",
            f"SELECT k_id, (v_i64 * 3 + 7) AS scaled_v, "
            f"CASE WHEN v_i64 > {thresh} THEN 'hi' ELSE 'lo' END AS band, "
            f"STRLEN(s_txt) AS txt_len "
            f"FROM {f} WHERE k_id < 300 AND k_flag <> -1 ORDER BY k_id ASC",
        ),
        # Agg (ungrouped, grouped, nullable key, multi-key, HAVING, COUNT DISTINCT, DATE_TRUNC)
        (
            "agg",
            f"SELECT COUNT(*), COUNT(v_opt), SUM(v_i64), MIN(v_i64), MAX(v_i64), AVG(v_dbl) "
            f"FROM {f} WHERE k_flag <> 0",
        ),
        (
            "agg",
            f"SELECT k_grp, COUNT(*) AS c, SUM(v_i64) AS s, MIN(v_opt) AS mn, MAX(v_opt) AS mx "
            f"FROM {f} GROUP BY k_grp ORDER BY k_grp ASC",
        ),
        (
            "agg",
            f"SELECT k_opt, COUNT(*) AS c, SUM(v_i64) AS s, AVG(v_dbl) AS a "
            f"FROM {f} GROUP BY k_opt ORDER BY c DESC, k_opt ASC NULLS LAST",
        ),
        (
            "agg",
            f"SELECT k_flag, s_txt, COUNT(*) AS c, SUM(v_i64) AS s "
            f"FROM {f} WHERE s_txt <> '' "
            f"GROUP BY k_flag, s_txt ORDER BY c DESC, k_flag ASC, s_txt ASC LIMIT {lim}",
        ),
        (
            "agg",
            f"SELECT k_grp, COUNT(*) AS c, AVG(STRLEN(s_txt)) AS avg_len "
            f"FROM {f} WHERE s_txt <> '' "
            f"GROUP BY k_grp HAVING COUNT(*) > 10 ORDER BY avg_len DESC, k_grp ASC LIMIT {lim}",
        ),
        (
            "agg",
            f"SELECT COUNT(DISTINCT k_grp), COUNT(DISTINCT k_opt), COUNT(DISTINCT s_txt) "
            f"FROM {f}",
        ),
        (
            "agg",
            f"SELECT DATE_TRUNC('minute', ts_evt) AS mb, COUNT(*) AS c, SUM(v_i64) AS s "
            f"FROM {f} WHERE d_day >= DATE '{spec.date_mid}' "
            f"GROUP BY mb ORDER BY mb ASC LIMIT {lim}",
        ),
        # Join (INNER + LEFT + filtered TopN)
        (
            "join",
            f"SELECT d.region_id, d.region_name, COUNT(*) AS c, "
            f"SUM(f.v_i64) AS sum_i64, SUM(f.v_dbl * d.dim_weight) AS wsum "
            f"FROM {f} f JOIN {d} d ON f.k_dim = d.k_dim "
            f"WHERE f.k_flag >= 0 "
            f"GROUP BY d.region_id, d.region_name ORDER BY d.region_id ASC",
        ),
        (
            "join",
            f"SELECT f.k_grp, COUNT(*) AS total_rows, COUNT(d.region_id) AS matched_rows, "
            f"SUM(f.v_i64) AS sum_v "
            f"FROM {f} f LEFT JOIN {d} d ON f.k_dim = d.k_dim "
            f"GROUP BY f.k_grp ORDER BY f.k_grp ASC",
        ),
        (
            "join",
            f"SELECT f.k_id, d.region_name, f.v_i64, f.v_dbl "
            f"FROM {f} f JOIN {d} d ON f.k_dim = d.k_dim "
            f"WHERE f.v_i64 > {thresh} "
            f"ORDER BY f.v_i64 DESC, f.k_id ASC LIMIT {lim}",
        ),
        # Sort & TopN
        (
            "sort",
            f"SELECT k_id, k_opt, v_i64, v_dbl FROM {f} "
            f"WHERE k_id < 512 "
            f"ORDER BY k_opt ASC NULLS LAST, v_i64 DESC, k_id ASC",
        ),
        (
            "topn",
            f"SELECT k_id, k_grp, v_i64, s_txt FROM {f} "
            f"WHERE v_opt IS NOT NULL "
            f"ORDER BY v_i64 DESC, k_id ASC LIMIT {lim} OFFSET {off}",
        ),
        (
            "topn",
            f"SELECT k_grp, COUNT(*) AS c, SUM(v_i64) AS s FROM {f} "
            f"WHERE d_day >= DATE '{spec.date_mid}' "
            f"GROUP BY k_grp ORDER BY c DESC, k_grp ASC LIMIT {lim} OFFSET {off}",
        ),
        # Window
        (
            "window",
            f"SELECT k_grp, k_id, v_i64, "
            f"ROW_NUMBER() OVER (PARTITION BY k_grp ORDER BY v_i64 DESC, k_id ASC) AS rn "
            f"FROM (SELECT k_grp, k_id, v_i64 FROM {f} WHERE k_id < 4096) sub "
            f"ORDER BY k_grp ASC, rn ASC LIMIT 64",
        ),
        (
            "window",
            f"SELECT k_grp, k_id, v_i64, rn FROM ("
            f"SELECT k_grp, k_id, v_i64, "
            f"ROW_NUMBER() OVER (PARTITION BY k_grp ORDER BY v_i64 DESC, k_id ASC) AS rn "
            f"FROM {f} WHERE k_flag >= 0"
            f") w WHERE rn <= {win_lim} ORDER BY k_grp ASC, rn ASC",
        ),
    ]

    if count <= len(templates):
        picked = list(templates[:count])
    else:
        picked = list(templates)
        while len(picked) < count:
            picked.append(rng.choice(templates))

    return [
        MorselFuzzQuery(query_id=f"morsel_{idx:02d}_{fam}", family=fam, sql=sql)
        for idx, (fam, sql) in enumerate(picked)
    ]


def verify_morsel_equivalence_on_db(
    db_path: str | os.PathLike[str],
    queries: Sequence[MorselFuzzQuery],
    *,
    device: str | None = "cuda:0",
    seed: int = 20261220,
    rows: int = 65_536,
    morsel_rows: int = 16_384,
    cpu_threads: int = DEFAULT_CPU_THREADS,
    require_native_on_gpu: bool = True,
    rel_tol: float = DEFAULT_REL_TOL,
    abs_tol: float = DEFAULT_ABS_TOL,
) -> MorselEquivReport:
    """Execute ``queries`` across DuckDB CPU Oracle, FullTable (0), and Morsel (morsel_rows)."""
    t_start = time.perf_counter()
    target_device = resolve_device(device)
    gpu_enabled = is_gpu_device(target_device)
    exec_mode = "gpu" if gpu_enabled else "auto"
    req_native = bool(gpu_enabled and require_native_on_gpu)
    eff_morsel = max(1, int(morsel_rows))

    # 1. Ground-truth DuckDB 1.3.0 CPU Oracle
    oracle_map: dict[str, list[tuple[Any, ...]]] = {}
    with tenzza.connect(
        db_path,
        mode="duckdb",
        device="cpu",
        read_only=True,
        cpu_threads=cpu_threads,
    ) as oracle_conn:
        for q in queries:
            oracle_map[q.query_id] = oracle_conn.execute(q.sql).fetchall()

    # 2. FullTable resident path (SET tenzza_morsel_rows = 0)
    full_runs: dict[str, tuple[list[tuple[Any, ...]] | None, str, float, Exception | None]] = {}
    with tenzza.connect(
        db_path,
        mode=exec_mode,
        device=target_device,
        read_only=True,
        require_native=req_native,
        cpu_threads=cpu_threads,
    ) as full_conn:
        full_conn.execute("SET tenzza_morsel_rows = 0")
        for q in queries:
            t0 = time.perf_counter()
            try:
                out_rows = full_conn.execute(q.sql).fetchall()
                dt_ms = (time.perf_counter() - t0) * 1000.0
                st = read_status(full_conn)
                full_runs[q.query_id] = (
                    out_rows,
                    str(st.get("selected_engine", "")),
                    dt_ms,
                    None,
                )
            except Exception as exc:
                dt_ms = (time.perf_counter() - t0) * 1000.0
                full_runs[q.query_id] = (None, "", dt_ms, exc)

    # 3. MorselPipeline multi-morsel path (SET tenzza_morsel_rows = eff_morsel)
    morsel_runs: dict[str, tuple[list[tuple[Any, ...]] | None, str, float, Exception | None]] = {}
    with tenzza.connect(
        db_path,
        mode=exec_mode,
        device=target_device,
        read_only=True,
        require_native=req_native,
        cpu_threads=cpu_threads,
    ) as morsel_conn:
        morsel_conn.execute(f"SET tenzza_morsel_rows = {eff_morsel}")
        for q in queries:
            t0 = time.perf_counter()
            try:
                out_rows = morsel_conn.execute(q.sql).fetchall()
                dt_ms = (time.perf_counter() - t0) * 1000.0
                st = read_status(morsel_conn)
                morsel_runs[q.query_id] = (
                    out_rows,
                    str(st.get("selected_engine", "")),
                    dt_ms,
                    None,
                )
            except Exception as exc:
                dt_ms = (time.perf_counter() - t0) * 1000.0
                morsel_runs[q.query_id] = (None, "", dt_ms, exc)

    # 4. Cross-compare Morsel == FullTable == DuckDB CPU Oracle + GPU engine check
    records: list[MorselQueryRecord] = []
    for q in queries:
        ref = oracle_map[q.query_id]
        f_rows, f_eng, f_ms, f_exc = full_runs[q.query_id]
        m_rows, m_eng, m_ms, m_exc = morsel_runs[q.query_id]

        if f_exc is not None or m_exc is not None:
            err_parts: list[str] = []
            if f_exc is not None:
                err_parts.append(f"fulltable={type(f_exc).__name__}: {f_exc}")
            if m_exc is not None:
                err_parts.append(f"morsel={type(m_exc).__name__}: {m_exc}")
            records.append(
                MorselQueryRecord(
                    query_id=q.query_id,
                    family=q.family,
                    sql=q.sql,
                    passed=False,
                    reason="execution_error",
                    oracle_rows=len(ref),
                    fulltable_rows=-1 if f_rows is None else len(f_rows),
                    morsel_rows_out=-1 if m_rows is None else len(m_rows),
                    fulltable_engine=f_eng,
                    morsel_engine=m_eng,
                    fulltable_ms=round(f_ms, 3),
                    morsel_ms=round(m_ms, 3),
                    error="; ".join(err_parts),
                )
            )
            continue

        assert f_rows is not None and m_rows is not None
        ok_fo, rsn_fo = compare_query_results(
            f_rows, ref, q.sql, db_path=db_path, rel_tol=rel_tol, abs_tol=abs_tol
        )
        ok_mo, rsn_mo = compare_query_results(
            m_rows, ref, q.sql, db_path=db_path, rel_tol=rel_tol, abs_tol=abs_tol
        )
        ok_mf, rsn_mf = compare_query_results(
            m_rows, f_rows, q.sql, db_path=db_path, rel_tol=rel_tol, abs_tol=abs_tol
        )

        engine_ok = True
        engine_reason = ""
        if gpu_enabled:
            if f_eng != "tenzza" or m_eng != "tenzza":
                engine_ok = False
                engine_reason = (
                    f"expected selected_engine='tenzza' on GPU "
                    f"(fulltable={f_eng!r}, morsel={m_eng!r})"
                )

        passed = ok_fo and ok_mo and ok_mf and engine_ok
        if passed:
            reason = "morsel_fulltable_oracle_exact_match"
        elif not engine_ok:
            reason = engine_reason
        elif not ok_fo:
            reason = f"fulltable_vs_oracle_mismatch: {rsn_fo}"
        elif not ok_mo:
            reason = f"morsel_vs_oracle_mismatch: {rsn_mo}"
        else:
            reason = f"morsel_vs_fulltable_mismatch: {rsn_mf}"

        records.append(
            MorselQueryRecord(
                query_id=q.query_id,
                family=q.family,
                sql=q.sql,
                passed=passed,
                reason=reason,
                oracle_rows=len(ref),
                fulltable_rows=len(f_rows),
                morsel_rows_out=len(m_rows),
                fulltable_engine=f_eng,
                morsel_engine=m_eng,
                fulltable_ms=round(f_ms, 3),
                morsel_ms=round(m_ms, 3),
            )
        )

    return MorselEquivReport(
        seed=seed,
        device=target_device,
        rows=rows,
        morsel_rows=eff_morsel,
        records=records,
        elapsed_s=time.perf_counter() - t_start,
    )


def run_morsel_equivalence_fuzz(
    device: str | None = "cuda:0",
    seed: int = 20261220,
    rows: int = 65_536,
    morsel_rows: int = 16_384,
    *,
    query_count: int = 20,
    cpu_threads: int = DEFAULT_CPU_THREADS,
    require_native_on_gpu: bool = True,
    rel_tol: float = DEFAULT_REL_TOL,
    abs_tol: float = DEFAULT_ABS_TOL,
) -> MorselEquivReport:
    """Build synthetic fact+dim tables and verify Morsel == FullTable == DuckDB CPU."""
    rng = random.Random(seed)
    spec = generate_morsel_schema(rng, rows=rows)
    queries = generate_morsel_queries(spec, rng, count=query_count)

    with tempfile.TemporaryDirectory(prefix="tenzza_morsel_equiv_") as td:
        db_path = Path(td) / f"morsel_equiv_{seed}.duckdb"
        populate_morsel_tables(db_path, spec, rng)
        return verify_morsel_equivalence_on_db(
            db_path,
            queries,
            device=device,
            seed=seed,
            rows=rows,
            morsel_rows=morsel_rows,
            cpu_threads=cpu_threads,
            require_native_on_gpu=require_native_on_gpu,
            rel_tol=rel_tol,
            abs_tol=abs_tol,
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="MorselPipeline == FullTable == DuckDB CPU Oracle Equivalence Fuzzer"
    )
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--rows", type=int, default=65_536)
    parser.add_argument("--morsel-rows", type=int, default=16_384)
    parser.add_argument("--queries", type=int, default=20)
    args = parser.parse_args(argv)

    report = run_morsel_equivalence_fuzz(
        device=args.device,
        seed=args.seed,
        rows=args.rows,
        morsel_rows=args.morsel_rows,
        query_count=args.queries,
    )
    print(
        f"MorselEquiv: passed={report.passed} seed={report.seed} device={report.device} "
        f"rows={report.rows} morsel_rows={report.morsel_rows} "
        f"total={len(report.records)} failures={len(report.failures)} "
        f"families={list(report.families_covered)} elapsed={report.elapsed_s:.2f}s"
    )
    if not report.passed:
        for fail in report.failures:
            print(
                f"MORSEL FAIL {fail.query_id} ({fail.family}): {fail.reason} "
                f"{fail.error or ''}\n  SQL: {fail.sql}",
                file=sys.stderr,
            )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
