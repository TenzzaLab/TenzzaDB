import json
import time
from pathlib import Path

import duckdb

from src.storage import DataType


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EXTENSION_PATH = (
    PROJECT_ROOT
    / "duckdb_extension"
    / "build"
    / "release"
    / "extension"
    / "tqex_planner"
    / "tqex_planner.duckdb_extension"
)
MAX_CPU_THREADS = 8


def _validated_cpu_threads(cpu_threads: int) -> str:
    if (
        isinstance(cpu_threads, bool)
        or not isinstance(cpu_threads, int)
        or not 1 <= cpu_threads <= MAX_CPU_THREADS
    ):
        raise ValueError(
            f"cpu_threads must be between 1 and {MAX_CPU_THREADS}; got {cpu_threads!r}"
        )
    return str(cpu_threads)


def _quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


_TIMESTAMP_COLUMNS = {"EVENTTIME", "CLIENTEVENTTIME", "LOCALEVENTTIME"}


def _duckdb_type(dtype, column_name: str | None = None) -> str:
    if column_name is not None and column_name.upper() in _TIMESTAMP_COLUMNS:
        return "TIMESTAMP"
    if dtype == DataType.int:
        return "BIGINT"
    if dtype == DataType.float:
        return "DOUBLE"
    if dtype == DataType.date:
        return "DATE"
    if dtype == DataType.timestamp:
        return "TIMESTAMP"
    return "VARCHAR"


def _register_context_schema(con, context) -> None:
    if context is None:
        return
    for table_name, table in context.dict.items():
        columns = []
        for column_name, column in zip(table.column_names, table.columns):
            columns.append(f"{_quote_ident(column_name)} {_duckdb_type(column.dtype, column_name)}")
        con.execute(f"CREATE TABLE {_quote_ident(table_name)} ({', '.join(columns)})")


class TqexPlannerSession:
    def __init__(self, extension_path: str | Path = DEFAULT_EXTENSION_PATH,
                 enable_optimizer: bool = False, context=None,
                 cpu_threads: int = MAX_CPU_THREADS):
        self.extension_path = Path(extension_path)
        self.enable_optimizer = enable_optimizer

        connect_load_start = time.perf_counter()
        self.con = duckdb.connect(
            config={
                "allow_unsigned_extensions": "true",
                "threads": _validated_cpu_threads(cpu_threads),
                "memory_limit": "6GB",
            }
        )
        self.con.execute(f"LOAD '{self.extension_path}'")
        self.connect_load_time = time.perf_counter() - connect_load_start

        schema_register_start = time.perf_counter()
        _register_context_schema(self.con, context)
        self.schema_register_time = time.perf_counter() - schema_register_start

    def get_tqex_plan_json_with_profile(self, sql: str) -> tuple[str, dict]:
        function_fetch_start = time.perf_counter()
        row = self.con.sql(
            "SELECT * FROM get_tqex_plan_json(?, enable_optimizer := ?)",
            params=[sql, self.enable_optimizer],
        ).fetchone()
        function_fetch_time = time.perf_counter() - function_fetch_start

        plan_json = row[0]
        duckdb_frontend_time = float(row[1]) / 1000.0 if len(row) > 1 and row[1] is not None else 0.0
        tqex_convert_time = float(row[2]) / 1000.0 if len(row) > 2 and row[2] is not None else 0.0
        function_fetch_bridge_time = max(0.0, function_fetch_time - duckdb_frontend_time - tqex_convert_time)

        bridge_time = function_fetch_bridge_time
        return plan_json, {
            "duckdb_frontend_time": duckdb_frontend_time,
            "tqex_convert_time": tqex_convert_time,
            "connect_load_time": 0.0,
            "schema_register_time": 0.0,
            "function_fetch_time": function_fetch_bridge_time,
            "json_load_time": 0.0,
            "bridge_time": bridge_time,
        }

    def get_tqex_plan_with_profile(self, sql: str) -> tuple[dict, dict]:
        plan_json, profile = self.get_tqex_plan_json_with_profile(sql)
        json_start = time.perf_counter()
        plan = json.loads(plan_json)
        json_time = time.perf_counter() - json_start
        profile["json_load_time"] = json_time
        profile["bridge_time"] += json_time
        return plan, profile

    def close(self) -> None:
        self.con.close()


def get_tqex_plan_json(sql: str, extension_path: str | Path = DEFAULT_EXTENSION_PATH,
                       enable_optimizer: bool = False, context=None,
                       cpu_threads: int = MAX_CPU_THREADS) -> str:
    plan_json, _ = get_tqex_plan_json_with_profile(
        sql, extension_path, enable_optimizer, context, cpu_threads
    )
    return plan_json


def get_tqex_plan_json_with_profile(sql: str, extension_path: str | Path = DEFAULT_EXTENSION_PATH,
                                    enable_optimizer: bool = False, context=None,
                                    cpu_threads: int = MAX_CPU_THREADS) -> tuple[str, dict]:
    connect_load_start = time.perf_counter()
    con = duckdb.connect(
        config={
            "allow_unsigned_extensions": "true",
            "threads": _validated_cpu_threads(cpu_threads),
            "memory_limit": "6GB",
        }
    )
    con.execute(f"LOAD '{Path(extension_path)}'")
    connect_load_time = time.perf_counter() - connect_load_start

    schema_register_start = time.perf_counter()
    _register_context_schema(con, context)
    schema_register_time = time.perf_counter() - schema_register_start

    function_fetch_start = time.perf_counter()
    row = con.sql(
        "SELECT * FROM get_tqex_plan_json(?, enable_optimizer := ?)",
        params=[sql, enable_optimizer],
    ).fetchone()
    function_fetch_time = time.perf_counter() - function_fetch_start

    plan_json = row[0]
    duckdb_frontend_time = float(row[1]) / 1000.0 if len(row) > 1 and row[1] is not None else 0.0
    tqex_convert_time = float(row[2]) / 1000.0 if len(row) > 2 and row[2] is not None else 0.0
    function_fetch_bridge_time = max(0.0, function_fetch_time - duckdb_frontend_time - tqex_convert_time)
    bridge_time = connect_load_time + schema_register_time + function_fetch_bridge_time
    return plan_json, {
        "duckdb_frontend_time": duckdb_frontend_time,
        "tqex_convert_time": tqex_convert_time,
        "connect_load_time": connect_load_time,
        "schema_register_time": schema_register_time,
        "function_fetch_time": function_fetch_bridge_time,
        "json_load_time": 0.0,
        "bridge_time": bridge_time,
    }


def get_tqex_plan(sql: str, extension_path: str | Path = DEFAULT_EXTENSION_PATH,
                  enable_optimizer: bool = False, context=None,
                  cpu_threads: int = MAX_CPU_THREADS) -> dict:
    return json.loads(
        get_tqex_plan_json(sql, extension_path, enable_optimizer, context, cpu_threads)
    )


def get_tqex_plan_with_profile(sql: str, extension_path: str | Path = DEFAULT_EXTENSION_PATH,
                               enable_optimizer: bool = False, context=None,
                               cpu_threads: int = MAX_CPU_THREADS) -> tuple[dict, dict]:
    plan_json, profile = get_tqex_plan_json_with_profile(
        sql, extension_path, enable_optimizer, context, cpu_threads
    )
    json_start = time.perf_counter()
    plan = json.loads(plan_json)
    json_time = time.perf_counter() - json_start
    profile["json_load_time"] = json_time
    profile["bridge_time"] += json_time
    return plan, profile
