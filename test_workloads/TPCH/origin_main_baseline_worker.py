"""Isolated JSON-lines server for the pinned ``origin/main`` TQEX source tree."""

from __future__ import annotations

import argparse
import base64
import contextlib
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import types
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Sequence


PROTOCOL_VERSION = 1
MAX_CPU_CORES = 8
DUCKDB_MEMORY_LIMIT = "6GB"
TIMING_SCOPE = (
    "origin_main_sql_plan_execute_materialize_to_python_tuples_from_workload_"
    "resident_context_excluding_init_clone_and_protocol_transport"
)
_TYPE_TAG = "__tqex_json_type__"


class _PandasCompatCodes:
    def __init__(self, codes):
        self._codes = codes

    @property
    def values_host(self):
        return self._codes.values


class _PandasCompatCategories:
    def __init__(self, categories):
        self._categories = categories

    def to_pandas(self):
        return self._categories.copy()


class _PandasCompatCategoryAccessor:
    def __init__(self, categorical_series):
        self._categorical_series = categorical_series

    @property
    def codes(self):
        return _PandasCompatCodes(self._categorical_series.cat.codes)

    @property
    def categories(self):
        return _PandasCompatCategories(self._categorical_series.cat.categories)


class _PandasCompatCategoricalSeries:
    def __init__(self, categorical_series):
        self._categorical_series = categorical_series

    @property
    def cat(self):
        return _PandasCompatCategoryAccessor(self._categorical_series)


class _PandasCompatSeries:
    def __init__(self, series):
        self._series = series

    def astype(self, dtype):
        if str(dtype) != "category":
            raise TypeError("pinned cudf compatibility supports only astype('category')")
        return _PandasCompatCategoricalSeries(self._series.astype("category"))


class _PandasCudfCompatModule(types.ModuleType):
    """Exact pandas fallback for origin/main's excluded storage-load encoding."""

    def __init__(self, pandas_module):
        super().__init__("cudf")
        self._pandas = pandas_module

    def from_pandas(self, series):
        if not isinstance(series, self._pandas.Series):
            raise TypeError("pinned cudf compatibility expects pandas.Series")
        return _PandasCompatSeries(series)


def _install_cudf_backend(pandas_module) -> str:
    try:
        __import__("cudf")
    except ImportError:
        sys.modules["cudf"] = _PandasCudfCompatModule(pandas_module)
        return "pandas-compat-excluded-load"
    return "cudf"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _git_sha(worktree: Path) -> str:
    result = subprocess.run(
        ["git", "-C", str(worktree), "rev-parse", "HEAD^{commit}"],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError((result.stderr or result.stdout).strip())
    return result.stdout.strip().lower()


def _configure_cpu_affinity() -> int:
    if hasattr(os, "sched_getaffinity") and hasattr(os, "sched_setaffinity"):
        allowed = sorted(os.sched_getaffinity(0))
        selected = set(allowed[:MAX_CPU_CORES])
        if selected:
            os.sched_setaffinity(0, selected)
            return len(os.sched_getaffinity(0))
    return min(os.cpu_count() or 1, MAX_CPU_CORES)


def _quote_sql_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _encode_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if getattr(value.__class__, "__name__", "") == "NaTType":
        return None
    if hasattr(value, "item") and type(value).__module__.startswith("numpy"):
        try:
            return _encode_value(value.item())
        except (TypeError, ValueError):
            pass
    if isinstance(value, float):
        if math.isnan(value):
            return {_TYPE_TAG: "float", "value": "nan"}
        if math.isinf(value):
            return {_TYPE_TAG: "float", "value": "+inf" if value > 0 else "-inf"}
        return value
    if isinstance(value, Decimal):
        return {_TYPE_TAG: "decimal", "value": str(value)}
    if isinstance(value, datetime):
        return {_TYPE_TAG: "datetime", "value": value.isoformat()}
    if isinstance(value, date):
        return {_TYPE_TAG: "date", "value": value.isoformat()}
    if isinstance(value, bytes):
        return {
            _TYPE_TAG: "bytes",
            "value": base64.b64encode(value).decode("ascii"),
        }
    if isinstance(value, tuple):
        return [_encode_value(item) for item in value]
    if isinstance(value, list):
        return [_encode_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _encode_value(item) for key, item in value.items()}
    if hasattr(value, "to_pydatetime"):
        return _encode_value(value.to_pydatetime())
    raise TypeError(f"unsupported result scalar type: {type(value).__module__}.{type(value).__name__}")


def _write_message(payload: dict[str, Any]) -> None:
    sys.stdout.write(
        json.dumps(_encode_value(payload), ensure_ascii=True, separators=(",", ":"))
        + "\n"
    )
    sys.stdout.flush()


def _load_origin_modules(arguments: argparse.Namespace) -> dict[str, Any]:
    worktree = Path(arguments.worktree).resolve()
    observed_sha = _git_sha(worktree)
    if observed_sha != arguments.expected_sha.lower():
        raise RuntimeError(
            "pinned worktree SHA mismatch: "
            f"requested={arguments.expected_sha}, observed={observed_sha}"
        )
    sys.path[:] = [str(worktree), *[path for path in sys.path if path != str(worktree)]]
    os.chdir(worktree)
    affinity_cpu_count = _configure_cpu_affinity()

    import config

    state_root = Path(arguments.state_root).resolve()
    metadata_root = state_root / "metadata"
    storage_root = state_root / "storage"
    temp_root = state_root / "duckdb-tmp"
    metadata_root.mkdir(parents=True, exist_ok=True)
    storage_root.mkdir(parents=True, exist_ok=True)
    temp_root.mkdir(parents=True, exist_ok=True)
    config.metadata_root = str(metadata_root)
    config.storage_root = str(storage_root)
    config.master_device = arguments.device

    import duckdb
    import numpy
    import pandas
    import torch

    cudf_backend = _install_cudf_backend(pandas)

    torch.set_num_threads(MAX_CPU_CORES)
    try:
        torch.set_num_interop_threads(MAX_CPU_CORES)
    except RuntimeError:
        if torch.get_num_interop_threads() > MAX_CPU_CORES:
            raise

    extension = Path(arguments.planner_extension).resolve()
    if arguments.workload == "clickbench" and not extension.is_file():
        raise FileNotFoundError(
            f"pinned origin/main planner extension is missing: {extension}"
        )

    state: dict[str, Any] = {
        "worktree": worktree,
        "commit_sha": observed_sha,
        "workload": arguments.workload,
        "device": arguments.device,
        "state_root": state_root,
        "temp_root": temp_root,
        "extension": extension,
        "torch": torch,
        "duckdb": duckdb,
        "numpy": numpy,
        "pandas": pandas,
        "cudf_backend": cudf_backend,
        "config": config,
        "affinity_cpu_count": affinity_cpu_count,
        "module_paths": [str(Path(config.__file__).resolve())],
        "source_sha256": "",
        "legacy_database_name": "",
        "legacy_storage_path": "",
        "duckdb_threads": None,
        "duckdb_memory_limit": None,
        "sql_digest": "",
        "query_count": 22 if arguments.workload == "tpch" else 0,
        "capability": "unsupported" if arguments.workload == "tpch" else "supported",
    }

    if arguments.workload == "tpch":
        return state
    if arguments.workload != "clickbench":
        raise ValueError(f"unsupported workload: {arguments.workload}")
    if arguments.rows is None or arguments.rows <= 0:
        raise ValueError("ClickBench origin/main baseline requires a positive --rows")

    hits_csv = Path(arguments.hits_csv).resolve() if arguments.hits_csv else None
    source_available = hits_csv is not None and hits_csv.is_file()
    if not source_available and (not arguments.legacy_database_name or arguments.rebuild):
        if hits_csv is None:
            raise ValueError("ClickBench origin/main baseline requires --hits-csv")
        raise FileNotFoundError(f"ClickBench hits.csv is missing: {hits_csv}")

    source_sha256 = _sha256_file(hits_csv) if source_available else ""
    database_name = arguments.legacy_database_name or (
        f"CLICKBENCH_{arguments.rows}_{source_sha256[:24].upper()}"
    )

    from src import planner as origin_planner
    from test_workloads.TPCH import main as tpch_main
    from test_workloads.TPCH import tpch_config
    from test_workloads.TPCH.info.sqls import sqls

    state["module_paths"].extend(
        [
            str(Path(origin_planner.__file__).resolve()),
            str(Path(tpch_main.__file__).resolve()),
        ]
    )
    state["source_sha256"] = source_sha256
    state["legacy_database_name"] = database_name
    state["sqls"] = tuple(sqls)
    state["query_count"] = len(sqls)
    state["sql_digest"] = hashlib.sha256(
        "\0".join(sqls).encode("utf-8")
    ).hexdigest()

    tpch_config.database_name = database_name
    if source_available:
        tpch_main._load_tqex_database(str(hits_csv), rebuild=arguments.rebuild)
    metadata = tpch_main.MetadataManager()
    tables = {str(table).upper() for table in metadata.list_tables(database_name)}
    storage_path = str(metadata.get_database_storage_path(database_name) or "")
    hits_storage = Path(storage_path) / "HITS.tt"
    if tables != {"HITS"} or not hits_storage.is_file() or hits_storage.stat().st_size <= 0:
        raise RuntimeError(
            "pinned origin/main ClickBench cache is incomplete; rerun with --rebuild"
        )
    state["legacy_storage_path"] = storage_path

    table_buffer = tpch_main.Table_Manager(database_name)
    base_context = table_buffer.create_new_context_from_sql(
        "SELECT * FROM hits", device=arguments.device
    )
    planner_session = tpch_main.TqexPlannerSession(
        extension_path=extension,
        enable_optimizer=True,
        context=base_context,
    )
    planner_session.con.execute(
        f"PRAGMA disabled_optimizers='{tpch_main.DISABLED_OPTIMIZERS}';"
    )
    planner_session.con.execute(f"SET threads={MAX_CPU_CORES}")
    planner_session.con.execute(f"SET memory_limit='{DUCKDB_MEMORY_LIMIT}'")
    planner_session.con.execute(
        "SET temp_directory=" + _quote_sql_literal(str(temp_root))
    )
    state["duckdb_threads"] = int(
        planner_session.con.execute("SELECT current_setting('threads')").fetchone()[0]
    )
    state["duckdb_memory_limit"] = str(
        planner_session.con.execute(
            "SELECT current_setting('memory_limit')"
        ).fetchone()[0]
    )
    state["table_buffer"] = table_buffer
    state["base_context"] = base_context
    state["planner_session"] = planner_session
    state["execute_tqex_plan"] = tpch_main.execute_tqex_plan
    return state


def _synchronize(state: dict[str, Any]) -> None:
    device = str(state["device"])
    torch = state["torch"]
    if device.startswith("cuda:"):
        torch.cuda.synchronize(device)


def _execute_once(
    state: dict[str, Any], sql: str
) -> tuple[float, list[dict[str, str]], tuple[tuple[Any, ...], ...], dict[str, float]]:
    query_context = state["base_context"].clone()
    _synchronize(state)
    phase = "plan"
    total_start = time.perf_counter()
    try:
        plan_start = time.perf_counter()
        plan, _profile = state["planner_session"].get_tqex_plan_with_profile(sql)
        plan_seconds = time.perf_counter() - plan_start

        phase = "execute"
        _synchronize(state)
        execute_start = time.perf_counter()
        result_table = state["execute_tqex_plan"](query_context, plan)
        _synchronize(state)
        execute_seconds = time.perf_counter() - execute_start

        phase = "materialize"
        materialize_start = time.perf_counter()
        frame = result_table.get_Dataframe()
        schema = [
            {"name": str(name), "dtype": str(dtype)}
            for name, dtype in zip(frame.columns, frame.dtypes)
        ]
        rows = tuple(
            tuple(value for value in row)
            for row in frame.itertuples(index=False, name=None)
        )
        _synchronize(state)
        materialize_seconds = time.perf_counter() - materialize_start
        elapsed = time.perf_counter() - total_start
        return elapsed, schema, rows, {
            "plan": plan_seconds,
            "execute": execute_seconds,
            "materialize": materialize_seconds,
        }
    except Exception as exception:
        setattr(exception, "_origin_main_phase", phase)
        raise


def _execute_request(
    state: dict[str, Any], request: dict[str, Any]
) -> dict[str, Any]:
    request_id = request.get("id")
    if state["workload"] == "tpch":
        return {
            "v": PROTOCOL_VERSION,
            "type": "result",
            "id": request_id,
            "status": "unsupported",
            "support_code": "BASELINE_UNSUPPORTED",
            "detail": "ORIGIN_MAIN_HAS_NO_CANONICAL_TPCH_SQL_RUNNER",
            "commit_sha": state["commit_sha"],
            "samples": [],
            "schema": [],
            "rows": [],
        }

    qid = int(request.get("qid", 0))
    sql = str(request.get("sql", ""))
    warmups = int(request.get("warmups", 0))
    runs = int(request.get("runs", 0))
    if qid < 1 or qid > len(state["sqls"]):
        raise ValueError(f"ClickBench query id is out of range: {qid}")
    if sql != state["sqls"][qid - 1]:
        raise ValueError(f"ClickBench Q{qid} SQL differs from pinned origin/main")
    if warmups < 0 or runs < 1:
        raise ValueError("execute requires warmups >= 0 and runs >= 1")

    for _ in range(warmups):
        _execute_once(state, sql)
    samples: list[float] = []
    schema: list[dict[str, str]] = []
    rows: tuple[tuple[Any, ...], ...] = tuple()
    components: list[dict[str, float]] = []
    for _ in range(runs):
        elapsed, schema, rows, timing = _execute_once(state, sql)
        samples.append(elapsed)
        components.append(timing)
    return {
        "v": PROTOCOL_VERSION,
        "type": "result",
        "id": request_id,
        "status": "ok",
        "support_code": "SUPPORTED",
        "commit_sha": state["commit_sha"],
        "timing_scope": TIMING_SCOPE,
        "samples": samples,
        "timing_components": components,
        "schema": schema,
        "rows": rows,
    }


def _ready_message(state: dict[str, Any], setup_seconds: float) -> dict[str, Any]:
    torch = state["torch"]
    return {
        "v": PROTOCOL_VERSION,
        "type": "ready",
        "commit_sha": state["commit_sha"],
        "workload": state["workload"],
        "capability": state["capability"],
        "query_count": state["query_count"],
        "sql_digest": state["sql_digest"],
        "source_sha256": state["source_sha256"],
        "legacy_database_name": state["legacy_database_name"],
        "legacy_storage_path": state["legacy_storage_path"],
        "planner_extension_sha256": (
            _sha256_file(state["extension"])
            if state["extension"].is_file()
            else ""
        ),
        "module_paths": state["module_paths"],
        "setup_seconds": setup_seconds,
        "timing_scope": TIMING_SCOPE,
        "affinity_cpu_count": state["affinity_cpu_count"],
        "torch_intraop_threads": int(torch.get_num_threads()),
        "torch_interop_threads": int(torch.get_num_interop_threads()),
        "duckdb_threads": state["duckdb_threads"],
        "duckdb_memory_limit": state["duckdb_memory_limit"],
        "cudf_backend": state["cudf_backend"],
        "runtime": {
            "python": sys.version.split()[0],
            "torch": str(torch.__version__),
            "duckdb": str(state["duckdb"].__version__),
            "pandas": str(state["pandas"].__version__),
            "numpy": str(state["numpy"].__version__),
            "cuda": str(torch.version.cuda or ""),
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worktree", required=True)
    parser.add_argument("--expected-sha", required=True)
    parser.add_argument("--workload", required=True, choices=("clickbench", "tpch"))
    parser.add_argument("--device", required=True)
    parser.add_argument("--state-root", required=True)
    parser.add_argument("--planner-extension", required=True)
    parser.add_argument("--hits-csv")
    parser.add_argument("--rows", type=int)
    parser.add_argument("--legacy-database-name")
    parser.add_argument("--rebuild", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    setup_started = time.perf_counter()
    try:
        with contextlib.redirect_stdout(sys.stderr):
            state = _load_origin_modules(arguments)
        _write_message(_ready_message(state, time.perf_counter() - setup_started))
    except Exception as exception:  # noqa: BLE001 - startup must stay machine-readable
        _write_message(
            {
                "v": PROTOCOL_VERSION,
                "type": "ready",
                "commit_sha": _git_sha(Path(arguments.worktree).resolve()),
                "workload": arguments.workload,
                "capability": "error",
                "module_paths": [],
                "error": {
                    "phase": "init",
                    "type": type(exception).__name__,
                    "message": str(exception),
                },
            }
        )
        return 2

    try:
        for line in sys.stdin:
            if not line.strip():
                continue
            request: dict[str, Any] = {}
            try:
                request = json.loads(line)
                if request.get("v") != PROTOCOL_VERSION:
                    raise ValueError("protocol version mismatch")
                if request.get("type") == "shutdown":
                    _write_message(
                        {
                            "v": PROTOCOL_VERSION,
                            "type": "shutdown",
                            "id": request.get("id"),
                            "status": "ok",
                        }
                    )
                    break
                if request.get("type") != "execute":
                    raise ValueError(f"unsupported request type: {request.get('type')!r}")
                with contextlib.redirect_stdout(sys.stderr):
                    response = _execute_request(state, request)
            except Exception as exception:  # noqa: BLE001 - query-level failure response
                response = {
                    "v": PROTOCOL_VERSION,
                    "type": "result",
                    "id": request.get("id"),
                    "status": "error",
                    "support_code": "ORIGIN_MAIN_QUERY_ERROR",
                    "commit_sha": state["commit_sha"],
                    "samples": [],
                    "schema": [],
                    "rows": [],
                    "error": {
                        "phase": getattr(exception, "_origin_main_phase", "request"),
                        "type": type(exception).__name__,
                        "message": str(exception),
                    },
                }
            _write_message(response)
    finally:
        planner_session = state.get("planner_session")
        if planner_session is not None:
            with contextlib.suppress(Exception):
                planner_session.close()
        torch = state["torch"]
        if torch.cuda.is_available():
            with contextlib.suppress(Exception):
                torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
