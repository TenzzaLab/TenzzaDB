# SPDX-License-Identifier: Apache-2.0
"""Level 2 Subplan Pushdown-Boundary Equivalence Verifier.

Generates deterministic seeded random SQL subplans (``SELECT`` + ``WHERE`` +
``GROUP BY`` + ``ORDER BY`` + ``LIMIT`` over synthetic multi-type tables) and
wraps each subplan inside outer relational boundary wrappers:
  - ``cte``: ``WITH sub AS (...) SELECT ... FROM sub``
  - ``window``: ``SELECT *, ROW_NUMBER() OVER (...) FROM (...)``
  - ``union_all``: ``(...) UNION ALL (...)``
  - ``intersect``: ``(...) INTERSECT (...)``
  - ``outer_having``: outer ``GROUP BY ... HAVING ...`` aggregation over subplan

Verifies 100% result equivalence across:
  1. ``mode="duckdb"`` (ground-truth DuckDB 1.3.0 CPU Oracle)
  2. ``mode="auto"`` with ``TQEX_GPU_SUBTREE_PUSHDOWN=1`` (leaf/fragment pushdown ON)
  3. ``mode="auto"`` with ``TQEX_GPU_SUBTREE_PUSHDOWN=0`` (leaf pushdown OFF)
  4. ``mode="tqex-gpu"`` (on GPU devices, whenever supported; fail-closed skip otherwise)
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
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import tqex  # noqa: E402
from verification.variant_oracle_matrix.harness import (  # noqa: E402
    DEFAULT_ABS_TOL,
    DEFAULT_CPU_THREADS,
    DEFAULT_REL_TOL,
    compare_query_results,
    is_gpu_device,
    resolve_device,
    scoped_env,
)

WRAPPER_KINDS: tuple[str, ...] = (
    "cte",
    "window",
    "union_all",
    "intersect",
    "outer_having",
)

_ASCII_TAGS: tuple[str, ...] = (
    "alpha",
    "beta",
    "gamma",
    "delta",
    "sigma",
    "omega",
)


@dataclass(frozen=True)
class SubplanSpec:
    """Generated inner SQL subplan with schema metadata for deterministic wrapping."""

    sql: str
    kind: str  # "grouped_single", "grouped_pair", or "filtered_rows"
    key_cols: tuple[str, ...]
    sort_col: str
    all_cols: tuple[str, ...]
    has_limit: bool


@dataclass(frozen=True)
class WrappedSubplanQuery:
    """One inner subplan wrapped inside an outer relational boundary."""

    query_id: str
    wrapper_kind: str
    inner_sql: str
    wrapped_sql: str
    subplan_kind: str


@dataclass
class ModeExecutionRecord:
    config_name: str
    mode: str
    device: str
    subtree_pushdown: str | None
    passed: bool
    skipped: bool
    reason: str
    row_count: int
    elapsed_ms: float
    kernel_tier: str = ""
    operator_family: str = ""
    error: str | None = None


@dataclass
class SubplanCheckRecord:
    query_id: str
    wrapper_kind: str
    sql: str
    oracle_row_count: int
    executions: list[ModeExecutionRecord] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(ex.passed for ex in self.executions)


@dataclass
class SubplanEquivReport:
    seed: int
    device: str
    row_count: int
    records: list[SubplanCheckRecord] = field(default_factory=list)
    elapsed_s: float = 0.0

    @property
    def passed(self) -> bool:
        return all(rec.passed for rec in self.records)

    @property
    def failures(self) -> list[SubplanCheckRecord]:
        return [rec for rec in self.records if not rec.passed]

    def wrapper_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for rec in self.records:
            counts[rec.wrapper_kind] = counts.get(rec.wrapper_kind, 0) + 1
        return counts

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "device": self.device,
            "row_count": self.row_count,
            "passed": self.passed,
            "total": len(self.records),
            "failures": len(self.failures),
            "wrapper_counts": self.wrapper_counts(),
            "elapsed_s": round(self.elapsed_s, 4),
            "records": [
                {
                    "query_id": r.query_id,
                    "wrapper_kind": r.wrapper_kind,
                    "passed": r.passed,
                    "oracle_row_count": r.oracle_row_count,
                    "executions": [asdict(ex) for ex in r.executions],
                }
                for r in self.records
            ],
        }


def build_subplan_table(
    db_path: str | os.PathLike[str],
    *,
    seed: int = 20261207,
    table_name: str = "t_subplan_0",
    row_count: int = 130_000,
) -> Path:
    """Create a checkpointed synthetic multi-type table for Level 2 boundary tests."""
    rng = random.Random(seed)
    mult = rng.choice((13, 17, 19, 23, 29))
    bias = rng.randint(100, 400)
    dest = Path(db_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(os.fspath(dest), config={"threads": "4"})
    try:
        con.execute(
            f"""
            CREATE OR REPLACE TABLE {table_name} AS
            SELECT
                i::BIGINT AS k_id,
                ((i * 5 + 3) % 32)::INTEGER AS k_grp,
                (i % 8)::SMALLINT AS k_sub,
                (i % 4)::SMALLINT AS k_flag,
                CAST(((i * {mult}) % 4000) - {bias} AS BIGINT) AS v_i64,
                CASE WHEN i % 11 = 0 THEN NULL ELSE CAST(((i * {mult}) % 1000) - 250 AS INTEGER) END AS v_opt,
                CASE WHEN i % 13 = 0 THEN NULL ELSE CAST(((i % 200) * 0.25) - 10.0 AS DOUBLE) END AS v_dbl,
                CAST(DATE '2024-03-01' + CAST(i % 28 AS INTEGER) AS DATE) AS d_day,
                CASE
                    WHEN i % 15 = 0 THEN ''
                    WHEN i % 15 IN (1, 2) THEN 'alpha_' || ((i % 16)::VARCHAR)
                    WHEN i % 15 IN (3, 4) THEN 'café_beta_' || ((i % 12)::VARCHAR)
                    WHEN i % 15 IN (5, 6) THEN '東京_gamma_' || ((i % 12)::VARCHAR)
                    ELSE 'delta_' || ((i % 20)::VARCHAR)
                END AS s_txt,
                CASE
                    WHEN i % 17 = 0 THEN NULL
                    WHEN i % 17 = 1 THEN ''
                    ELSE 'sigma_' || ((i % 18)::VARCHAR)
                END AS s_opt
            FROM range({int(row_count)}) tbl(i);
            CHECKPOINT;
            """
        )
    finally:
        con.close()
    return dest


def _random_where_clause(rng: random.Random, *, allow_varchar: bool = True) -> str:
    predicates: list[str] = []
    choices = [
        lambda: f"v_i64 > {rng.randint(-300, 1200)}",
        lambda: f"v_i64 <= {rng.randint(1500, 3500)}",
        lambda: f"k_flag <> {rng.randint(0, 3)}",
        lambda: f"k_grp >= {rng.randint(0, 8)}",
        lambda: f"k_sub IN ({rng.randint(0, 3)}, {rng.randint(4, 7)})",
        lambda: "v_opt IS NOT NULL",
        lambda: f"d_day >= DATE '2024-03-{rng.randint(2, 12):02d}'",
    ]
    if allow_varchar:
        choices.extend(
            [
                lambda: "s_txt <> ''",
                lambda: f"s_txt LIKE '%{rng.choice(_ASCII_TAGS[:4])}%'",
            ]
        )

    n_preds = rng.randint(1, 2)
    picked = rng.sample(choices, k=n_preds)
    for fn in picked:
        predicates.append(fn())
    return " AND ".join(predicates)


def generate_random_subplan(
    rng: random.Random,
    *,
    table_name: str = "t_subplan_0",
    force_kind: str | None = None,
    allow_varchar_filter: bool = True,
) -> SubplanSpec:
    """Generate a valid deterministic SQL subplan (SELECT + WHERE + GROUP BY + ORDER BY + LIMIT)."""
    kind = force_kind or rng.choice(("grouped_single", "grouped_pair", "filtered_rows"))
    where_expr = _random_where_clause(rng, allow_varchar=allow_varchar_filter)
    where_sql = f" WHERE {where_expr}" if where_expr else ""

    if kind == "grouped_single":
        include_limit = rng.choice((True, True, False))
        lim = rng.randint(6, 16)
        sort_col = rng.choice(("cnt", "sum_v"))
        order_lim = (
            f" ORDER BY {sort_col} DESC, k_grp ASC LIMIT {lim}" if include_limit else ""
        )
        sql = (
            f"SELECT k_grp, COUNT(*) AS cnt, SUM(v_i64) AS sum_v, "
            f"MIN(v_i64) AS min_v, MAX(v_i64) AS max_v "
            f"FROM {table_name}{where_sql} GROUP BY k_grp{order_lim}"
        )
        return SubplanSpec(
            sql=sql,
            kind="grouped_single",
            key_cols=("k_grp",),
            sort_col=sort_col,
            all_cols=("k_grp", "cnt", "sum_v", "min_v", "max_v"),
            has_limit=include_limit,
        )

    if kind == "grouped_pair":
        include_limit = rng.choice((True, True, False))
        lim = rng.randint(8, 20)
        sort_col = rng.choice(("cnt", "sum_v"))
        order_lim = (
            f" ORDER BY {sort_col} DESC, k_grp ASC, k_sub ASC LIMIT {lim}"
            if include_limit
            else ""
        )
        sql = (
            f"SELECT k_grp, k_sub, COUNT(*) AS cnt, SUM(v_i64) AS sum_v "
            f"FROM {table_name}{where_sql} GROUP BY k_grp, k_sub{order_lim}"
        )
        return SubplanSpec(
            sql=sql,
            kind="grouped_pair",
            key_cols=("k_grp", "k_sub"),
            sort_col=sort_col,
            all_cols=("k_grp", "k_sub", "cnt", "sum_v"),
            has_limit=include_limit,
        )

    # filtered_rows
    lim = rng.randint(10, 25)
    sql = (
        f"SELECT k_id, k_grp, k_sub, v_i64, s_txt "
        f"FROM {table_name}{where_sql} "
        f"ORDER BY v_i64 DESC, k_id ASC LIMIT {lim}"
    )
    return SubplanSpec(
        sql=sql,
        kind="filtered_rows",
        key_cols=("k_id",),
        sort_col="v_i64",
        all_cols=("k_id", "k_grp", "k_sub", "v_i64", "s_txt"),
        has_limit=True,
    )


def wrap_subplan(
    subplan: SubplanSpec,
    wrapper_kind: str,
    rng: random.Random,
    *,
    query_id: str,
    table_name: str = "t_subplan_0",
) -> WrappedSubplanQuery:
    """Wrap an inner subplan inside one of the 5 outer relational boundary wrappers."""
    tie_order = ", ".join(f"{c} ASC" for c in subplan.key_cols)
    all_order = ", ".join(f"{c} ASC" for c in subplan.all_cols)

    if wrapper_kind == "cte":
        if subplan.kind in ("grouped_single", "grouped_pair"):
            wrapped = (
                f"WITH sub AS ({subplan.sql}) "
                f"SELECT * FROM sub WHERE cnt > 0 ORDER BY {subplan.sort_col} DESC, {tie_order}"
            )
        else:
            wrapped = (
                f"WITH sub AS ({subplan.sql}) "
                f"SELECT * FROM sub WHERE v_i64 IS NOT NULL ORDER BY v_i64 DESC, {tie_order}"
            )
    elif wrapper_kind == "window":
        if subplan.kind == "grouped_pair":
            wrapped = (
                f"SELECT *, ROW_NUMBER() OVER (PARTITION BY k_sub ORDER BY {subplan.sort_col} DESC, {tie_order}) AS rn "
                f"FROM ({subplan.sql}) AS sub_win "
                f"ORDER BY k_sub ASC, rn ASC"
            )
        else:
            wrapped = (
                f"SELECT *, ROW_NUMBER() OVER (ORDER BY {subplan.sort_col} DESC, {tie_order}) AS rn "
                f"FROM ({subplan.sql}) AS sub_win "
                f"ORDER BY rn ASC"
            )
    elif wrapper_kind in ("union_all", "intersect"):
        partner = generate_random_subplan(
            rng,
            table_name=table_name,
            force_kind=subplan.kind,
            allow_varchar_filter=False,
        )
        set_op = "UNION ALL" if wrapper_kind == "union_all" else "INTERSECT"
        wrapped = (
            f"SELECT * FROM (({subplan.sql}) {set_op} ({partner.sql})) AS sub_set "
            f"ORDER BY {all_order}"
        )
    elif wrapper_kind == "outer_having":
        if subplan.kind == "grouped_pair":
            wrapped = (
                f"SELECT k_sub, COUNT(*) AS grp_cnt, SUM(cnt) AS total_cnt, SUM(sum_v) AS total_v "
                f"FROM ({subplan.sql}) AS sub_h "
                f"GROUP BY k_sub "
                f"HAVING SUM(cnt) > 0 "
                f"ORDER BY total_cnt DESC, k_sub ASC"
            )
        elif subplan.kind == "grouped_single":
            wrapped = (
                f"SELECT (k_grp % 4) AS mod_bucket, COUNT(*) AS grp_cnt, SUM(cnt) AS total_cnt, SUM(sum_v) AS total_v "
                f"FROM ({subplan.sql}) AS sub_h "
                f"GROUP BY (k_grp % 4) "
                f"HAVING COUNT(*) >= 1 "
                f"ORDER BY mod_bucket ASC"
            )
        else:
            wrapped = (
                f"SELECT k_grp, COUNT(*) AS outer_cnt, SUM(v_i64) AS outer_sum "
                f"FROM ({subplan.sql}) AS sub_h "
                f"GROUP BY k_grp "
                f"HAVING COUNT(*) >= 1 "
                f"ORDER BY outer_cnt DESC, k_grp ASC"
            )
    else:
        raise ValueError(f"Unknown wrapper_kind {wrapper_kind!r}; expected one of {WRAPPER_KINDS}")

    return WrappedSubplanQuery(
        query_id=query_id,
        wrapper_kind=wrapper_kind,
        inner_sql=subplan.sql,
        wrapped_sql=wrapped,
        subplan_kind=subplan.kind,
    )


def generate_wrapped_subplan_suite(
    *,
    seed: int = 20261207,
    table_name: str = "t_subplan_0",
    queries_per_wrapper: int = 2,
) -> list[WrappedSubplanQuery]:
    """Generate a balanced suite covering all 5 outer relational wrappers."""
    rng = random.Random(seed)
    suite: list[WrappedSubplanQuery] = []
    idx = 0
    for wrapper_kind in WRAPPER_KINDS:
        for rep in range(queries_per_wrapper):
            # First repetition per wrapper uses fixed-width filter so GPU subtree
            # pushdown is guaranteed eligible on grouped subplans.
            allow_vchar = rep > 0
            force_kind = "grouped_single" if rep == 0 else None
            subplan = generate_random_subplan(
                rng,
                table_name=table_name,
                force_kind=force_kind,
                allow_varchar_filter=allow_vchar,
            )
            suite.append(
                wrap_subplan(
                    subplan,
                    wrapper_kind,
                    rng,
                    query_id=f"subplan_{wrapper_kind}_{idx:02d}",
                    table_name=table_name,
                )
            )
            idx += 1
    return suite


def _is_unsupported_in_strict_mode(exc: Exception) -> bool:
    msg = str(exc)
    return (
        "NATIVE_PLAN_UNAVAILABLE" in msg
        or "UNSUPPORTED_" in msg
        or "NotImplementedException" in type(exc).__name__
    )


def verify_subplan_equivalence(
    db_path: str | os.PathLike[str],
    queries: Sequence[WrappedSubplanQuery],
    *,
    seed: int = 20261207,
    row_count: int = 0,
    device: str | None = None,
    cpu_threads: int = DEFAULT_CPU_THREADS,
    include_raw_inner_for_gpu: bool = True,
    rel_tol: float = DEFAULT_REL_TOL,
    abs_tol: float = DEFAULT_ABS_TOL,
) -> SubplanEquivReport:
    """Compare all wrapped subplans across oracle, auto(pushdown=1), auto(pushdown=0), and tqex-gpu."""
    t_start = time.perf_counter()
    target_device = resolve_device(device)
    gpu_enabled = is_gpu_device(target_device)

    # Build the execution worklist: all wrapped queries (+ optionally unique inner subplans
    # so strict mode="tqex-gpu" executes supported subplans end-to-end as well).
    work_items: list[tuple[str, str, str]] = [
        (q.query_id, q.wrapper_kind, q.wrapped_sql) for q in queries
    ]
    if include_raw_inner_for_gpu:
        for q in queries[:3]:
            work_items.append((f"{q.query_id}_inner", "inner_subplan", q.inner_sql))

    # 1. Ground-truth DuckDB 1.3.0 Oracle
    oracle_rows: dict[str, list[tuple[Any, ...]]] = {}
    with tqex.connect(
        db_path,
        mode="duckdb",
        device="cpu",
        read_only=True,
        cpu_threads=cpu_threads,
    ) as oracle_conn:
        for qid, _wkind, sql in work_items:
            oracle_rows[qid] = oracle_conn.execute(sql).fetchall()

    # 2. Candidate configurations
    configs: list[tuple[str, str, str, str | None]] = [
        ("auto_pushdown_on", "auto", target_device, "1"),
        ("auto_pushdown_off", "auto", target_device, "0"),
    ]
    if gpu_enabled:
        configs.append(("tqex_gpu", "tqex-gpu", target_device, "1"))

    records_by_id: dict[str, SubplanCheckRecord] = {
        qid: SubplanCheckRecord(
            query_id=qid,
            wrapper_kind=wkind,
            sql=sql,
            oracle_row_count=len(oracle_rows[qid]),
        )
        for qid, wkind, sql in work_items
    }

    for cfg_name, mode, dev, pushdown_val in configs:
        raw_runs: list[
            tuple[str, str, list[tuple[Any, ...]] | None, float, dict[str, Any], Exception | None]
        ] = []
        with scoped_env({"TQEX_GPU_SUBTREE_PUSHDOWN": pushdown_val}):
            with tqex.connect(
                db_path,
                mode=mode,
                device=dev,
                read_only=True,
                cpu_threads=cpu_threads,
            ) as conn:
                if mode == "tqex-gpu":
                    conn.execute("SET tqex_execution_cache=false")
                for qid, _wkind, sql in work_items:
                    q_t0 = time.perf_counter()
                    try:
                        cand = conn.execute(sql).fetchall()
                        elapsed_ms = (time.perf_counter() - q_t0) * 1000.0
                        status = conn.status()
                        raw_runs.append((qid, sql, cand, elapsed_ms, status, None))
                    except Exception as exc:
                        elapsed_ms = (time.perf_counter() - q_t0) * 1000.0
                        raw_runs.append((qid, sql, None, elapsed_ms, {}, exc))

        for qid, sql, cand, elapsed_ms, status, exc in raw_runs:
            ref = oracle_rows[qid]
            if exc is None:
                assert cand is not None
                ok, reason = compare_query_results(
                    cand,
                    ref,
                    sql,
                    db_path=db_path,
                    rel_tol=rel_tol,
                    abs_tol=abs_tol,
                )
                records_by_id[qid].executions.append(
                    ModeExecutionRecord(
                        config_name=cfg_name,
                        mode=mode,
                        device=dev,
                        subtree_pushdown=pushdown_val,
                        passed=ok,
                        skipped=False,
                        reason=reason,
                        row_count=len(cand),
                        elapsed_ms=round(elapsed_ms, 3),
                        kernel_tier=str(status.get("kernel_tier", "")),
                        operator_family=str(status.get("operator_family", "")),
                    )
                )
            else:
                can_skip = mode == "tqex-gpu" and _is_unsupported_in_strict_mode(exc)
                records_by_id[qid].executions.append(
                    ModeExecutionRecord(
                        config_name=cfg_name,
                        mode=mode,
                        device=dev,
                        subtree_pushdown=pushdown_val,
                        passed=can_skip,
                        skipped=can_skip,
                        reason=(
                            "skipped_unsupported_in_tqex_gpu"
                            if can_skip
                            else f"error: {type(exc).__name__}"
                        ),
                        row_count=-1,
                        elapsed_ms=round(elapsed_ms, 3),
                        error=f"{type(exc).__name__}: {exc}",
                    )
                )

    return SubplanEquivReport(
        seed=seed,
        device=target_device,
        row_count=row_count,
        records=[records_by_id[qid] for qid, _, _ in work_items],
        elapsed_s=time.perf_counter() - t_start,
    )


def run_subplan_equivalence(
    *,
    seed: int = 20261207,
    device: str | None = None,
    row_count: int | None = None,
    queries_per_wrapper: int = 2,
    work_dir: str | os.PathLike[str] | None = None,
) -> SubplanEquivReport:
    """End-to-end helper building a synthetic table and verifying all 5 boundary wrappers."""
    target_device = resolve_device(device)
    eff_rows = row_count if row_count is not None else (130_000 if is_gpu_device(target_device) else 4_096)

    if work_dir is not None:
        db_path = Path(work_dir) / f"subplan_{seed}.duckdb"
        build_subplan_table(db_path, seed=seed, row_count=eff_rows)
        suite = generate_wrapped_subplan_suite(
            seed=seed, queries_per_wrapper=queries_per_wrapper
        )
        return verify_subplan_equivalence(
            db_path, suite, seed=seed, row_count=eff_rows, device=target_device
        )

    with tempfile.TemporaryDirectory(prefix="tenzza_subplan_") as td:
        db_path = Path(td) / f"subplan_{seed}.duckdb"
        build_subplan_table(db_path, seed=seed, row_count=eff_rows)
        suite = generate_wrapped_subplan_suite(
            seed=seed, queries_per_wrapper=queries_per_wrapper
        )
        return verify_subplan_equivalence(
            db_path, suite, seed=seed, row_count=eff_rows, device=target_device
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Level 2 Subplan Pushdown-Boundary Equivalence Verifier"
    )
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--rows", type=int, default=None)
    parser.add_argument("--queries-per-wrapper", type=int, default=2)
    args = parser.parse_args(argv)

    report = run_subplan_equivalence(
        seed=args.seed,
        device=args.device,
        row_count=args.rows,
        queries_per_wrapper=args.queries_per_wrapper,
    )
    print(
        f"Level 2 SubplanEquiv: passed={report.passed} total={len(report.records)} "
        f"failures={len(report.failures)} device={report.device} elapsed={report.elapsed_s:.2f}s"
    )
    if not report.passed:
        for fail in report.failures:
            print(f"FAIL {fail.query_id} ({fail.wrapper_kind}): {fail.sql}", file=sys.stderr)
            for ex in fail.executions:
                if not ex.passed:
                    print(f"  [{ex.config_name}] {ex.reason} {ex.error or ''}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
