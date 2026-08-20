import contextlib
import json
import os
import re
import subprocess
import sys
import time
import argparse
from decimal import Decimal
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd
import torch

# Ensure repo root is on sys.path when this script is executed directly.
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import config
from src.storage.column import CharColumn
from src.storage.tensor_string import init_TCR_String, compute_str_encode
from test_workloads.TPCH import tpch_config
from test_workloads.TPCH.info.sqls import sqls
from src.Metadata_Controller import MetadataManager
from src.Query_Context import Table_Manager, DB_Context
from src.planner import TqexPlannerSession, get_tqex_plan_with_profile, execute_tqex_plan
from test_workloads.TPCH.info.ddl import table_info

# GPU executor can't consume the plan shapes these optimizers produce:
#  - statistics_propagation folds empty/min-max results (EMPTY_RESULT) and
#    no-overflow SUM variants that the TQEx executor does not implement;
#  - filter_pushdown moves predicates into scan table_filters that the plan
#    exporter does not serialize yet (re-enabled together with zonemap pruning);
#  - late_materialization rewrites ORDER BY ... LIMIT into a self SEMI JOIN on
#    virtual columns the executor drops (Sirius disables the same ones).
DISABLED_OPTIMIZERS = "statistics_propagation,filter_pushdown,late_materialization"


def _new_planner_session(base_scan_context) -> TqexPlannerSession:
    session = TqexPlannerSession(context=base_scan_context, enable_optimizer=True)
    session.con.execute(f"PRAGMA disabled_optimizers='{DISABLED_OPTIMIZERS}';")
    return session


def _series_to_enum_char_column(series: pd.Series, template_col: CharColumn) -> CharColumn:
    clean = pd.Series(series).fillna("").astype(str)
    tcr = init_TCR_String(clean, device=template_col.device)
    codes, categories = compute_str_encode(clean, device=template_col.device)
    encode = torch.tensor(codes, dtype=torch.int32, device=template_col.device)
    category_series = pd.Series(categories)
    raw_max = max(len(category_series) - 1, 0)
    return CharColumn(
        dtype=template_col.dtype,
        data=tcr,
        pd_series=category_series,
        device=template_col.device,
        isnull=None,
        enum=True,
        raw_min_max=[0, raw_max],
        encode=encode,
    )


def regexp_extract(col, pattern, group_idx=0):
    if isinstance(col, CharColumn):
        src = pd.Series(col.get_result_cpu_strings())
        regex = re.compile(pattern)
        group_i = int(group_idx)

        def _extract_one(x: str) -> str:
            m = regex.search(x if x is not None else "")
            if not m:
                return ""
            try:
                return m.group(group_i) or ""
            except IndexError:
                return ""

        out = src.apply(_extract_one)
        return _series_to_enum_char_column(out, col)

    m = re.search(pattern, str(col) if col is not None else "")
    if not m:
        return ""
    try:
        return m.group(int(group_idx)) or ""
    except IndexError:
        return ""


def extract_cols_from_create_table(ddl: str):
    inside = ddl.split("(", 1)[1].rsplit(")", 1)[0]
    cols = []
    for line in inside.splitlines():
        line = line.strip().rstrip(",")
        if not line or line.upper().startswith("CREATE") or line.startswith(")"):
            continue
        cols.append(line.split()[0])
    return cols


def import_clickbench_hits_csv(con, hits_csv_path: str):
    con.execute("DROP TABLE IF EXISTS hits_raw;")
    con.execute("DROP TABLE IF EXISTS hits;")

    con.execute(f"""
           CREATE TABLE hits_raw AS
           SELECT *
           FROM read_csv(
               '{hits_csv_path}',
               header=false,
               delim=',',
               quote='\"'
           );
       """)

    raw_cols = [r[0] for r in con.execute("""
        SELECT column_name
        FROM information_schema.columns
        WHERE table_name = 'hits_raw'
        ORDER BY ordinal_position
    """).fetchall()]

    HITS_COLS = extract_cols_from_create_table(table_info["hits"])


    for raw_name, target_name in zip(raw_cols[:len(HITS_COLS)], HITS_COLS):
        con.execute(f'ALTER TABLE hits_raw RENAME COLUMN "{raw_name}" TO "{target_name}";')

    con.execute("ALTER TABLE hits_raw RENAME TO hits;")



def _parse_query_ids(raw: str) -> List[int]:
    if raw is None:
        return list(range(1, len(sqls) + 1))
    txt = raw.strip().lower()
    if txt in ("all", "*", ""):
        return list(range(1, len(sqls) + 1))

    ids: List[int] = []
    for token in raw.split(","):
        t = token.strip()
        if not t:
            continue
        qid = int(t)
        if qid < 1 or qid > len(sqls):
            raise ValueError(f"query id out of range: {qid}")
        ids.append(qid)
    if not ids:
        raise ValueError("empty query id list")
    return ids

def _resolve_device(preferred: str) -> str:
    if preferred == "gpu":
        preferred = "cuda:0"
    elif preferred == "cuda":
        preferred = "cuda:0"
    if isinstance(preferred, str) and preferred.startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    return preferred

def _build_runtime_env() -> Dict[str, Any]:
    return {
        "Decimal": Decimal,
        "torch": torch,
        "re": re,
        "regexp_extract": regexp_extract,
    }


def _build_base_scan_context(table_buffer: Table_Manager, device: str) -> DB_Context:
    return table_buffer.create_new_context_from_sql("SELECT * FROM hits", device=device)


def _synchronize_device(device: str) -> None:
    if isinstance(device, str) and device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize(device)


@dataclass
class QueryTiming:
    qid: int
    duckdb_frontend_time: Optional[float] = None
    tqex_convert_time: Optional[float] = None
    bridge_time: Optional[float] = None
    connect_load_time: Optional[float] = None
    schema_register_time: Optional[float] = None
    function_fetch_time: Optional[float] = None
    json_load_time: Optional[float] = None
    plan_time: Optional[float] = None
    execution_time: Optional[float] = None
    materialize_time: Optional[float] = None

    @property
    def total_time(self) -> Optional[float]:
        parts = (self.plan_time, self.execution_time, self.materialize_time)
        if any(part is None for part in parts):
            return None
        return sum(part for part in parts if part is not None)


@dataclass
class QueryRun:
    qid: int
    run: int
    runtime: Optional[float] = None
    error: Optional[str] = None


def _format_ms(value: Optional[float]) -> str:
    if value is None:
        return "-"
    return f"{value * 1000:.3f}ms"


def _profile_total_time(timing: QueryTiming) -> Optional[float]:
    parts = (
        timing.duckdb_frontend_time,
        timing.tqex_convert_time,
        timing.bridge_time,
        timing.execution_time,
        timing.materialize_time,
    )
    if any(part is None for part in parts):
        return None
    return sum(part for part in parts if part is not None)


def _execute_single_query(
    qid: int,
    con: Any,
    base_scan_context: DB_Context,
    *,
    planner_session: Optional[TqexPlannerSession] = None,
    verbose: bool = True,
) -> Tuple[bool, Optional[str], QueryTiming]:
    sql = sqls[qid - 1]
    timing = QueryTiming(qid=qid)

    if verbose:
        print(f"==================== Query-{qid} ====================")
    try:
        plan_start = time.perf_counter()
        ctx = base_scan_context.clone()
        if planner_session is not None:
            plan, profile = planner_session.get_tqex_plan_with_profile(sql)
        else:
            plan, profile = get_tqex_plan_with_profile(sql, context=ctx)
        timing.plan_time = time.perf_counter() - plan_start
        timing.duckdb_frontend_time = profile.get("duckdb_frontend_time")
        timing.tqex_convert_time = profile.get("tqex_convert_time")
        timing.bridge_time = profile.get("bridge_time")
        timing.connect_load_time = profile.get("connect_load_time")
        timing.schema_register_time = profile.get("schema_register_time")
        timing.function_fetch_time = profile.get("function_fetch_time")
        timing.json_load_time = profile.get("json_load_time")

        device = getattr(base_scan_context, "device", config.master_device)
        _synchronize_device(device)
        start = time.perf_counter()
        result_table = execute_tqex_plan(ctx, plan)
        _synchronize_device(device)
        end = time.perf_counter()
        timing.execution_time = end - start

        _synchronize_device(device)
        materialize_start = time.perf_counter()
        result_df = result_table.get_Dataframe()
        _synchronize_device(device)
        timing.materialize_time = time.perf_counter() - materialize_start

        if verbose:
            pd.set_option("display.max_columns", None)
            print(result_df)
            print(
                f"duckdb_frontend_time = {_format_ms(timing.duckdb_frontend_time)}, "
                f"duckdb_json_export_time = {_format_ms(timing.tqex_convert_time)}, "
                f"bridge_time = {_format_ms(timing.bridge_time)}, "
                f"runtime_adapt_execute_time = {_format_ms(timing.execution_time)}, "
                f"materialize_time = {_format_ms(timing.materialize_time)}, "
                f"total_time = {_format_ms(_profile_total_time(timing))}"
            )
        return True, None, timing
    except Exception as e:
        if timing.plan_time is None and "plan_start" in locals():
            timing.plan_time = time.perf_counter() - plan_start
        if verbose:
            print(f"[FAIL] Query-{qid}: {e}")
        return False, str(e), timing


def _print_summary(
    query_ids: List[int],
    passed: List[int],
    failed: List[Tuple[int, str]],
    timings: List[QueryTiming],
) -> None:
    print("\n" + "=" * 80)
    print("[SUMMARY]")
    print(f"total={len(query_ids)}, passed={len(passed)}, failed={len(failed)}")
    if passed:
        print(f"passed_queries={passed}")
    if failed:
        print("failed_queries=" + str([q for q, _ in failed]))
    print("\n[TIMING]")
    print(
        "query\tduckdb_frontend_time\tduckdb_json_export_time\tbridge_time\t"
        "runtime_adapt_execute_time\tmaterialize_time\ttotal_time"
    )
    for timing in timings:
        print(
            f"Query-{timing.qid}\t"
            f"{_format_ms(timing.duckdb_frontend_time)}\t"
            f"{_format_ms(timing.tqex_convert_time)}\t"
            f"{_format_ms(timing.bridge_time)}\t"
            f"{_format_ms(timing.execution_time)}\t"
            f"{_format_ms(timing.materialize_time)}\t"
            f"{_format_ms(_profile_total_time(timing))}"
        )


def _default_hits_csv_path() -> str:
    return os.path.join(tpch_config.original_path, "hits.csv")


def _dir_size_bytes(path: str) -> int:
    total = 0
    if not os.path.exists(path):
        return 0
    for root, _, files in os.walk(path):
        for name in files:
            file_path = os.path.join(root, name)
            try:
                total += os.path.getsize(file_path)
            except OSError:
                pass
    return total


def _data_size_bytes(database_name: str) -> int:
    metadata_manager = MetadataManager()
    storage_path = metadata_manager.get_database_storage_path(database_name)
    size = _dir_size_bytes(storage_path) if storage_path else 0
    size += _dir_size_bytes(os.path.join(config.metadata_root, database_name.upper()))
    return size


def _load_tqex_database(hits_csv_path: str, rebuild: bool) -> float:
    metadata_manager = MetadataManager()
    database_name = tpch_config.database_name

    if metadata_manager.exists_database(database_name):
        if not rebuild:
            return 0.0
        metadata_manager.drop_database(database_name, force=True)

    start = time.perf_counter()
    metadata_manager.create_database(database_name)
    for table_name in table_info:
        metadata_manager.create_table_using_DDL(database_name, ddl=table_info[table_name])
        metadata_manager.load_table(database_name, table_name, hits_csv_path)
    return time.perf_counter() - start


def _format_clickbench_value(value: Optional[float]) -> str:
    if value is None:
        return "null"
    return f"{value:.6f}".rstrip("0").rstrip(".")


def _format_clickbench_row(values: Sequence[Optional[float]]) -> str:
    return "[" + ", ".join(_format_clickbench_value(v) for v in values) + "]"


def _run_query_once(
    qid: int,
    run_no: int,
    con: Any,
    base_scan_context: DB_Context,
    planner_session: Optional[TqexPlannerSession],
    verbose: bool,
) -> QueryRun:
    output_stream = sys.stdout if verbose else sys.stderr
    with contextlib.redirect_stdout(output_stream):
        ok, err, timing = _execute_single_query(
            qid,
            con,
            base_scan_context,
            planner_session=planner_session,
            verbose=verbose,
        )
    return QueryRun(
        qid=qid,
        run=run_no,
        runtime=_profile_total_time(timing) if ok else None,
        error=None if ok else (err or "unknown error"),
    )


def _query_runs_from_worker_output(
    qid: int,
    result: subprocess.CompletedProcess,
) -> List[QueryRun]:
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if not lines:
        err = result.stderr.strip() or f"worker exited with code {result.returncode}"
        return [QueryRun(qid=qid, run=1, error=err)]

    try:
        payload = json.loads(lines[-1])
    except json.JSONDecodeError:
        err = result.stderr.strip() or lines[-1]
        return [QueryRun(qid=qid, run=1, error=err)]

    runs = []
    for run_payload in payload.get("runs", []):
        runs.append(
            QueryRun(
                qid=qid,
                run=run_payload.get("run", len(runs) + 1),
                runtime=run_payload.get("runtime"),
                error=run_payload.get("error"),
            )
        )

    if result.returncode != 0 and runs and not runs[-1].error:
        runs[-1].error = f"worker exited with code {result.returncode}"
    elif result.returncode != 0 and not runs:
        runs.append(QueryRun(qid=qid, run=1, error=f"worker exited with code {result.returncode}"))
    return runs


def _run_query_in_worker(args: argparse.Namespace, qid: int) -> List[QueryRun]:
    cmd = [
        sys.executable,
        os.path.abspath(__file__),
        "--_worker-query",
        str(qid),
        "--runs",
        str(args.runs),
        "--device",
        args.device,
        "--hits-csv",
        args.hits_csv,
    ]
    if args.verbose:
        cmd.append("--verbose")
    if args.stop_on_error:
        cmd.append("--stop-on-error")

    result = subprocess.run(
        cmd,
        cwd=_REPO_ROOT,
        text=True,
        capture_output=True,
    )

    if args.verbose or result.returncode != 0:
        if result.stderr:
            print(result.stderr, file=sys.stderr, end="")

    return _query_runs_from_worker_output(qid, result)


def _run_isolated_worker(args: argparse.Namespace) -> None:
    qid = args._worker_query
    payload = {"qid": qid, "runs": []}
    has_error = False

    try:
        with contextlib.redirect_stdout(sys.stderr):
            device = _resolve_device(args.device)
            table_buffer = Table_Manager(tpch_config.database_name)
            base_scan_context = _build_base_scan_context(table_buffer, device)
            planner_session = _new_planner_session(base_scan_context)
            for run_no in range(1, args.runs + 1):
                query_run = _run_query_once(
                    qid,
                    run_no,
                    None,
                    base_scan_context,
                    planner_session,
                    verbose=args.verbose,
                )
                payload["runs"].append(
                    {
                        "run": query_run.run,
                        "runtime": query_run.runtime,
                        "error": query_run.error,
                    }
                )
                if query_run.error:
                    has_error = True
                    if args.stop_on_error:
                        break
    except Exception as e:
        has_error = True
        payload["runs"].append(
            {
                "run": len(payload["runs"]) + 1,
                "runtime": None,
                "error": str(e),
            }
        )
    finally:
        if torch.cuda.is_available():
            with contextlib.suppress(Exception):
                torch.cuda.empty_cache()

    print(json.dumps(payload, ensure_ascii=True))
    if has_error:
        raise SystemExit(1)


def _print_clickbench_results(load_time: float, data_size: int, rows: List[List[Optional[float]]]) -> None:
    print(f"Load time: {_format_clickbench_value(load_time)}")
    print(f"Data size: {data_size}")
    for row in rows:
        print(_format_clickbench_row(row))


def _run_clickbench(args: argparse.Namespace) -> None:
    with contextlib.redirect_stdout(sys.stderr):
        load_time = _load_tqex_database(args.hits_csv, rebuild=args.rebuild)
        data_size = _data_size_bytes(tpch_config.database_name)

        device = _resolve_device(args.device)

        table_buffer = Table_Manager(tpch_config.database_name)
        base_scan_context = _build_base_scan_context(table_buffer, device)
        planner_session = _new_planner_session(base_scan_context)
        if args.verbose:
            print(
                f"[SESSION_SETUP] session_setup_time="
                f"{_format_ms(planner_session.connect_load_time + planner_session.schema_register_time)} "
                f"(connect_load_time={_format_ms(planner_session.connect_load_time)}, "
                f"schema_register_time={_format_ms(planner_session.schema_register_time)})",
                file=sys.stderr,
            )

    query_ids = _parse_query_ids(args.queries)
    row_by_qid: Dict[int, List[Optional[float]]] = {
        qid: [None, None, None] for qid in range(1, len(sqls) + 1)
    }
    failures: List[QueryRun] = []

    for qid in query_ids:
        for run_no in range(1, args.runs + 1):
            query_run = _run_query_once(
                qid,
                run_no,
                None,
                base_scan_context,
                planner_session,
                verbose=args.verbose,
            )
            if run_no <= 3:
                row_by_qid[qid][run_no - 1] = query_run.runtime
            if query_run.error:
                failures.append(query_run)
                if args.stop_on_error:
                    raise RuntimeError(f"Query-{qid} run-{run_no} failed: {query_run.error}")

    rows = [row_by_qid[qid] for qid in range(1, len(sqls) + 1)]
    _print_clickbench_results(load_time, data_size, rows)

    if failures:
        print("\n[FAILED RUNS]", file=sys.stderr)
        for failed in failures:
            print(f"Query-{failed.qid} run-{failed.run}: {failed.error}", file=sys.stderr)


def _run_clickbench_isolated(args: argparse.Namespace) -> None:
    with contextlib.redirect_stdout(sys.stderr):
        load_time = _load_tqex_database(args.hits_csv, rebuild=args.rebuild)
        data_size = _data_size_bytes(tpch_config.database_name)

    query_ids = _parse_query_ids(args.queries)
    row_by_qid: Dict[int, List[Optional[float]]] = {
        qid: [None, None, None] for qid in range(1, len(sqls) + 1)
    }
    failures: List[QueryRun] = []

    for qid in query_ids:
        query_runs = _run_query_in_worker(args, qid)
        for query_run in query_runs:
            if query_run.run <= 3:
                row_by_qid[qid][query_run.run - 1] = query_run.runtime
            if query_run.error:
                failures.append(query_run)
                if args.stop_on_error:
                    raise RuntimeError(f"Query-{qid} run-{query_run.run} failed: {query_run.error}")

    rows = [row_by_qid[qid] for qid in range(1, len(sqls) + 1)]
    _print_clickbench_results(load_time, data_size, rows)

    if failures:
        print("\n[FAILED RUNS]", file=sys.stderr)
        for failed in failures:
            print(f"Query-{failed.qid} run-{failed.run}: {failed.error}", file=sys.stderr)


def _run_debug(args: argparse.Namespace) -> None:
    device = _resolve_device(args.device)

    db = tpch_config.database_name
    table_buffer = Table_Manager(db)
    print(f"[RUN] device={device}, queries={_parse_query_ids(args.queries)}")
    base_scan_context = _build_base_scan_context(table_buffer, device)
    planner_session = TqexPlannerSession(context=base_scan_context)
    print(
        f"[SESSION_SETUP] session_setup_time="
        f"{_format_ms(planner_session.connect_load_time + planner_session.schema_register_time)} "
        f"(connect_load_time={_format_ms(planner_session.connect_load_time)}, "
        f"schema_register_time={_format_ms(planner_session.schema_register_time)})"
    )

    passed: List[int] = []
    failed: List[Tuple[int, str]] = []
    timings: List[QueryTiming] = []

    for qid in _parse_query_ids(args.queries):
        ok, err, timing = _execute_single_query(
            qid,
            None,
            base_scan_context,
            planner_session=planner_session,
            verbose=True,
        )
        timings.append(timing)
        if ok:
            passed.append(qid)
        else:
            failed.append((qid, err or "unknown error"))

    _print_summary(_parse_query_ids(args.queries), passed, failed, timings)
    if failed:
        raise RuntimeError("Some queries failed. See logs above.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--queries",
        type=str,
        default="all",
        help="Comma-separated 1-based query ids (e.g. 19,29,35), or 'all'",
    )
    parser.add_argument(
        "--format",
        choices=("clickbench", "debug"),
        default="clickbench",
        help="Output ClickBench submission format by default; use debug for verbose query output.",
    )
    parser.add_argument(
        "--hits-csv",
        default=_default_hits_csv_path(),
        help="Path to the decompressed ClickBench hits.csv file.",
    )
    parser.add_argument(
        "--device",
        default=config.master_device,
        help="Execution device, e.g. cuda:0 or cpu. Defaults to config.master_device.",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=3,
        help="Number of runs per query. ClickBench requires 3.",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Drop and reload the TQEx database before running; required to measure load time.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print execution logs while running ClickBench format.",
    )
    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Abort on the first failed query instead of printing null for that run.",
    )
    parser.add_argument(
        "--isolate-runs",
        action="store_true",
        help=(
            "Run each query in a fresh Python process while keeping all runs for that "
            "query in the same process; useful for local embedded runs that need to "
            "release GPU memory between queries."
        ),
    )
    parser.add_argument("--_worker-query", type=int, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.runs < 1:
        raise ValueError("--runs must be >= 1")

    if args._worker_query is not None:
        _run_isolated_worker(args)
    elif args.format == "debug":
        if args.isolate_runs:
            raise ValueError("--isolate-runs is only supported with --format clickbench")
        _run_debug(args)
    elif args.isolate_runs:
        _run_clickbench_isolated(args)
    else:
        _run_clickbench(args)


if __name__ == "__main__":
    main()
