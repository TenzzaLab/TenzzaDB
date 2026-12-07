import contextlib
import gc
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

MAX_CPU_CORES = 8
os.environ["OMP_NUM_THREADS"] = str(MAX_CPU_CORES)
os.environ["MKL_NUM_THREADS"] = str(MAX_CPU_CORES)
os.environ["TQEX_MAX_CPU_THREADS"] = str(MAX_CPU_CORES)

import duckdb
import pandas as pd
import torch

torch.set_num_threads(MAX_CPU_CORES)
if torch.get_num_interop_threads() > MAX_CPU_CORES:
    torch.set_num_interop_threads(MAX_CPU_CORES)

# Ensure repo root is on sys.path when this script is executed directly.
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import config
import tqex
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
DEFAULT_CLICKBENCH_DATABASE = os.path.join(
    os.path.dirname(__file__),
    "generate_data",
    "clickbench.duckdb",
)
DUCKDB_TEMP_DIRECTORY = os.path.join(_REPO_ROOT, ".duckdb-tmp", "clickbench-main")


def _quote_sql_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _new_planner_session(base_scan_context) -> TqexPlannerSession:
    session = TqexPlannerSession(
        context=base_scan_context,
        enable_optimizer=True,
        cpu_threads=MAX_CPU_CORES,
    )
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


def import_clickbench_hits_csv(con, hits_csv_path: str | os.PathLike[str]):
    hits_csv_path = os.fspath(hits_csv_path)
    con.execute("DROP TABLE IF EXISTS hits_raw;")
    con.execute("DROP TABLE IF EXISTS hits;")

    con.execute(f"""
           CREATE TABLE hits_raw AS
           SELECT *
           FROM read_csv(
               {_quote_sql_literal(hits_csv_path)},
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


def _prepare_clickbench_database(database_path: str | os.PathLike[str], hits_csv_path: str | os.PathLike[str], rebuild: bool) -> float:
    database_path = os.fspath(database_path)
    hits_csv_path = os.fspath(hits_csv_path)
    if os.path.exists(database_path):
        if not rebuild:
            return 0.0
        os.remove(database_path)

    os.makedirs(os.path.dirname(database_path) or ".", exist_ok=True)
    os.makedirs(DUCKDB_TEMP_DIRECTORY, exist_ok=True)
    start = time.perf_counter()
    connection = duckdb.connect(
        database_path,
        config={
            "allow_unsigned_extensions": "true",
            "threads": str(MAX_CPU_CORES),
            "memory_limit": "6GB",
            "temp_directory": DUCKDB_TEMP_DIRECTORY,
        },
    )
    try:
        import_clickbench_hits_csv(connection, hits_csv_path)
    finally:
        connection.close()
    return time.perf_counter() - start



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
    preferred = preferred.lower()
    if preferred == "gpu":
        preferred = "cuda:0"
    elif preferred == "cuda":
        preferred = "cuda:0"
    if preferred not in ("auto", "cpu") and not re.fullmatch(r"cuda:\d+", preferred):
        raise ValueError("device must be auto, cpu, or cuda:N")
    return preferred

def _build_runtime_env() -> Dict[str, Any]:
    return {
        "Decimal": Decimal,
        "torch": torch,
        "re": re,
        "regexp_extract": regexp_extract,
    }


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


@dataclass
class QueryResidency:
    qid: int
    plan: Dict[str, Any]
    context: Optional[DB_Context]
    setup_time: float


def _format_ms(value: Optional[float]) -> str:
    if value is None:
        return "-"
    return f"{value * 1000:.3f}ms"


def _execute_single_query(
    qid: int,
    con: Any,
    execution_context: DB_Context,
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
        ctx = execution_context.clone()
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

        device = getattr(execution_context, "device", config.master_device)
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
                f"plan_time = {_format_ms(timing.plan_time)}, "
                f"runtime_adapt_execute_time = {_format_ms(timing.execution_time)}, "
                f"materialize_time = {_format_ms(timing.materialize_time)}, "
                f"total_time = {_format_ms(timing.total_time)}"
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
        "plan_time\truntime_adapt_execute_time\tmaterialize_time\ttotal_time"
    )
    for timing in timings:
        print(
            f"Query-{timing.qid}\t"
            f"{_format_ms(timing.duckdb_frontend_time)}\t"
            f"{_format_ms(timing.tqex_convert_time)}\t"
            f"{_format_ms(timing.bridge_time)}\t"
            f"{_format_ms(timing.plan_time)}\t"
            f"{_format_ms(timing.execution_time)}\t"
            f"{_format_ms(timing.materialize_time)}\t"
            f"{_format_ms(timing.total_time)}"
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


def _load_tqex_database(database_name: str, hits_csv_path: str, rebuild: bool) -> float:
    metadata_manager = MetadataManager()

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


def _build_cpu_schema_context(table_buffer: Table_Manager) -> DB_Context:
    return table_buffer.create_new_context_from_sql("SELECT * FROM hits", device="cpu")


def _prepare_query_residency(
    qid: int,
    table_buffer: Table_Manager,
    planner_session: TqexPlannerSession,
    device: str,
    sql: Optional[str] = None,
    verbose: bool = False,
) -> QueryResidency:
    if sql is None:
        sql = sqls[qid - 1]
    setup_start = time.perf_counter()
    plan, _ = planner_session.get_tqex_plan_with_profile(sql)
    context = table_buffer.create_new_context_from_plan(plan, device=device)
    setup_time = time.perf_counter() - setup_start
    if verbose:
        root = plan.get("op") or plan.get("tqex_op")
        print(
            f"[RESIDENCY_SETUP] Query-{qid} root={root} "
            f"setup_time={_format_ms(setup_time)}"
        )
    return QueryResidency(qid=qid, plan=plan, context=context, setup_time=setup_time)


def _release_query_context(context: Optional[DB_Context]) -> None:
    if context is None:
        return
    if hasattr(context, "dict") and isinstance(getattr(context, "dict"), dict):
        context.dict.clear()
    if hasattr(context, "context_list") and isinstance(getattr(context, "context_list"), list):
        context.context_list.clear()
    if hasattr(context, "context_metadata") and isinstance(getattr(context, "context_metadata"), dict):
        context.context_metadata.clear()
    gc.collect()
    if torch.cuda.is_available():
        with contextlib.suppress(Exception):
            torch.cuda.empty_cache()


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
        runtime=timing.total_time if ok else None,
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


def _clickbench_native_requirement_error(
    selected_engine: str,
    support_code: str,
    native_physical_children: int,
    fallback_delta: int,
    require_native: bool,
) -> Optional[str]:
    if not require_native:
        return None
    if selected_engine != "tqex":
        return f"required native execution but selected_engine={selected_engine}"
    if support_code != "SUPPORTED":
        return f"required native execution but support_code={support_code}"
    if native_physical_children != 0:
        return (
            "required native execution but "
            f"native_physical_children={native_physical_children}"
        )
    if fallback_delta != 0:
        return f"required native execution but cpu_fallback_executions increased by {fallback_delta}"
    return None


def _run_clickbench_sql_once(
    connection: tqex.TqexConnection,
    sql: str,
    *,
    mode: str,
    require_native: bool,
) -> QueryRun:
    before_fallbacks = (
        int(connection.status()["cpu_fallback_executions"])
        if mode != "duckdb"
        else 0
    )
    started = time.perf_counter()
    try:
        connection.execute(sql).fetchall()
    except Exception as exception:  # noqa: BLE001 - benchmark records per-query execution failures
        return QueryRun(qid=0, run=0, runtime=None, error=f"{type(exception).__name__}: {exception}")

    runtime = time.perf_counter() - started
    snapshot = connection.status()
    selected_engine = snapshot["selected_engine"]
    support_code = snapshot.get("support_code", "")
    native_physical_children = int(snapshot.get("native_physical_children", 0))
    fallback_delta = int(snapshot["cpu_fallback_executions"]) - before_fallbacks
    error = _clickbench_native_requirement_error(
        selected_engine,
        support_code,
        native_physical_children,
        fallback_delta,
        require_native,
    )
    if error:
        error = (
            f"{error}; selected_engine={selected_engine}; support_code={support_code}; "
            f"native_physical_children={native_physical_children}; "
            f"cpu_fallback_executions+={fallback_delta}"
        )
    return QueryRun(qid=0, run=0, runtime=runtime, error=error)


def _run_query_in_worker(args: argparse.Namespace, qid: int) -> List[QueryRun]:
    cmd = [
        sys.executable,
        os.path.abspath(__file__),
        "--_worker-query",
        str(qid),
        "--database",
        args.database,
        "--runs",
        str(args.runs),
        "--device",
        args.device,
        "--hits-csv",
        args.hits_csv,
        "--mode",
        args.mode,
    ]
    if args.require_native:
        cmd.append("--require-native")
    if args.read_write:
        cmd.append("--read-write")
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
            database_path = _clickbench_database_path(args.database)
            native_device = _resolve_device(args.device)
            connection = tqex.connect(
                database_path,
                mode=args.mode,
                device=native_device,
                require_native=args.require_native,
                read_only=not args.read_write,
            )
            try:
                sql = sqls[qid - 1]
                for run_no in range(1, args.runs + 1):
                    query_run = _run_clickbench_sql_once(
                        connection,
                        sql,
                        mode=args.mode,
                        require_native=args.require_native,
                    )
                    payload["runs"].append(
                        {
                            "run": run_no,
                            "runtime": query_run.runtime,
                            "error": query_run.error,
                        }
                    )
                    if query_run.error:
                        has_error = True
                        if args.stop_on_error:
                            break
            finally:
                connection.close()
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


def _clickbench_database_path(database_argument: str | os.PathLike[str]) -> str:
    database_text = os.fspath(database_argument)
    if database_text == tpch_config.database_name:
        return DEFAULT_CLICKBENCH_DATABASE
    return database_text


def _run_clickbench(args: argparse.Namespace) -> None:
    with contextlib.redirect_stdout(sys.stderr):
        database_path = _clickbench_database_path(args.database)
        load_time = _prepare_clickbench_database(database_path, args.hits_csv, rebuild=args.rebuild)
        data_size = os.path.getsize(database_path) if os.path.exists(database_path) else 0
        native_device = _resolve_device(args.device)
        connection = tqex.connect(
            database_path,
            mode=args.mode,
            device=native_device,
            require_native=args.require_native,
            read_only=not args.read_write,
        )

    query_ids = _parse_query_ids(args.queries)
    row_by_qid: Dict[int, List[Optional[float]]] = {
        qid: [None, None, None] for qid in range(1, len(sqls) + 1)
    }
    failures: List[QueryRun] = []

    try:
        for qid in query_ids:
            sql = sqls[qid - 1]
            for run_no in range(1, args.runs + 1):
                query_run = _run_clickbench_sql_once(
                    connection,
                    sql,
                    mode=args.mode,
                    require_native=args.require_native,
                )
                query_run.qid = qid
                query_run.run = run_no
                if run_no <= 3:
                    row_by_qid[qid][run_no - 1] = query_run.runtime
                if query_run.error:
                    failures.append(query_run)
                    if args.stop_on_error:
                        raise RuntimeError(f"Query-{qid} run-{run_no} failed: {query_run.error}")
    finally:
        connection.close()

    rows = [row_by_qid[qid] for qid in range(1, len(sqls) + 1)]
    _print_clickbench_results(load_time, data_size, rows)

    if failures:
        print("\n[FAILED RUNS]", file=sys.stderr)
        for failed in failures:
            print(f"Query-{failed.qid} run-{failed.run}: {failed.error}", file=sys.stderr)


def _run_clickbench_isolated(args: argparse.Namespace) -> None:
    with contextlib.redirect_stdout(sys.stderr):
        database_path = _clickbench_database_path(args.database)
        load_time = _prepare_clickbench_database(database_path, args.hits_csv, rebuild=args.rebuild)
        data_size = os.path.getsize(database_path) if os.path.exists(database_path) else 0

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

    load_time = _load_tqex_database(tpch_config.database_name, args.hits_csv, rebuild=args.rebuild)
    table_buffer = Table_Manager(tpch_config.database_name)
    schema_context = _build_cpu_schema_context(table_buffer)
    print(f"[RUN] device={device}, queries={_parse_query_ids(args.queries)}")
    planner_session = _new_planner_session(schema_context)
    print(
        f"[SESSION_SETUP] session_setup_time="
        f"{_format_ms(planner_session.connect_load_time + planner_session.schema_register_time)} "
        f"(connect_load_time={_format_ms(planner_session.connect_load_time)}, "
        f"schema_register_time={_format_ms(planner_session.schema_register_time)})"
    )
    if args.rebuild:
        print(f"[SETUP] load_time={_format_ms(load_time)}")

    passed: List[int] = []
    failed: List[Tuple[int, str]] = []
    timings: List[QueryTiming] = []

    for qid in _parse_query_ids(args.queries):
        residency = None
        try:
            residency = _prepare_query_residency(qid, table_buffer, planner_session, device, verbose=True)
            ok, err, timing = _execute_single_query(
                qid,
                None,
                residency.context,
                planner_session=planner_session,
                verbose=True,
            )
            timings.append(timing)
            if ok:
                passed.append(qid)
            else:
                failed.append((qid, err or "unknown error"))
        finally:
            _release_query_context(residency.context if residency is not None else None)
            if residency is not None:
                residency.context = None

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
        help=(
            "Output ClickBench submission format through the public SQL API by default; "
            "use debug for the legacy Python runner."
        ),
    )
    parser.add_argument(
        "--hits-csv",
        default=_default_hits_csv_path(),
        help="Path to the decompressed ClickBench hits.csv file.",
    )
    parser.add_argument(
        "--database",
        default=tpch_config.database_name,
        help=(
            "Legacy TQEX database name for debug mode. ClickBench public SQL mode uses "
            "a DuckDB database file and falls back to a repository-local default when this "
            "argument is left at the legacy TPCH name."
        ),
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
        "--read-write",
        action="store_true",
        help=(
            "Open the ClickBench SQL database read-write. Read-only is the default because "
            "the snapshot-proof native fast paths require it; read-write reproduces the "
            "legacy numbers that silently disable them."
        ),
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print execution logs while running ClickBench format.",
    )
    parser.add_argument(
        "--mode",
        choices=tqex.MODE_VALUES,
        default="tqex-gpu",
        help="Whole-query execution mode for the public ClickBench SQL path.",
    )
    parser.add_argument(
        "--require-native",
        action="store_true",
        help="Fail ClickBench public SQL runs that fall back to DuckDB or mix execution engines.",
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
        tpch_config.database_name = args.database
        if args.isolate_runs:
            raise ValueError("--isolate-runs is only supported with --format clickbench")
        _run_debug(args)
    elif args.isolate_runs:
        _run_clickbench_isolated(args)
    else:
        _run_clickbench(args)


if __name__ == "__main__":
    main()
