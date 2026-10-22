"""Compare native public SQL with legacy Python TQEX and DuckDB CPU.

Correctness uses an independent DuckDB oracle connection. DuckDB performance is
measured through a separate runner with the same warm-up, sample, and result-
materialization contract as the legacy and native runners; oracle execution is
never reused as a zero-cost timing sample.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Iterable, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

MAX_CPU_CORES = 8
DUCKDB_MEMORY_LIMIT = "6GB"
os.environ["OMP_NUM_THREADS"] = str(MAX_CPU_CORES)
os.environ["MKL_NUM_THREADS"] = str(MAX_CPU_CORES)
os.environ["TQEX_MAX_CPU_THREADS"] = str(MAX_CPU_CORES)

import duckdb
import tqex
import torch

torch.set_num_threads(MAX_CPU_CORES)
if torch.get_num_interop_threads() > MAX_CPU_CORES:
    torch.set_num_interop_threads(MAX_CPU_CORES)

from test_workloads.TPCH import tpch_config
from test_workloads.TPCH import verify_clickbench as clickbench_verifier
from test_workloads.TPCH.info.ddl import table_info
from test_workloads.TPCH.info.sqls import sqls as clickbench_sqls
from test_workloads.TPCH.legacy_result_normalization import normalize_temporal_rows
from test_workloads.TPCH.origin_main_baseline import (
    ORIGIN_MAIN_TIMING_SCOPE,
    PINNED_ORIGIN_MAIN_SHA,
    OriginMainBaselineExecutor,
    OriginMainBaselineUnsupported,
)
from test_workloads.tpch.prepare_tpch import prepare_tpch


CLICKBENCH_ACCEPTANCE_ROWS = {1_000_000}
CLICKBENCH_CANONICAL_QUERY_COUNT = 43
TPCH_ACCEPTANCE_SCALE_FACTORS = {1.0}
TPCH_CANONICAL_QUERY_COUNT = 22
DEFAULT_THRESHOLD = 2.0
DEFAULT_WARMUPS = 2
DEFAULT_RUNS = 3
DEFAULT_NATIVE_MODE = "tqex-gpu"
DEFAULT_BASELINE_MODE = "origin-main"
TIMING_SCOPE = (
    "sql_to_python_tuple_rows_with_warm_residency_reuse_and_materialization_"
    "excluding_one_time_setup_and_validation_status"
)
DUCKDB_TEMP_ROOT = _REPO_ROOT / ".duckdb-tmp" / "benchmark"


def _duckdb_temp_directory(role: str) -> str:
    path = (DUCKDB_TEMP_ROOT / role).resolve()
    path.mkdir(parents=True, exist_ok=True)
    return str(path)


def _synchronize_cuda(device: str) -> None:
    if str(device).startswith("cuda:"):
        torch.cuda.synchronize(device)


def _memory_limit_bytes(value: str) -> int:
    match = re.fullmatch(
        r"\s*([0-9]+(?:\.[0-9]+)?)\s*([kmgt]?i?b)\s*",
        str(value),
        flags=re.IGNORECASE,
    )
    if not match:
        raise ValueError(f"cannot parse DuckDB memory limit: {value!r}")
    unit = match.group(2).casefold()
    decimal_units = {"b": 1, "kb": 1000, "mb": 1000**2, "gb": 1000**3, "tb": 1000**4}
    binary_units = {"kib": 1024, "mib": 1024**2, "gib": 1024**3, "tib": 1024**4}
    multiplier = decimal_units.get(unit, binary_units.get(unit))
    if multiplier is None:
        raise ValueError(f"unsupported DuckDB memory-limit unit: {unit}")
    return int(Decimal(match.group(1)) * multiplier)

TIE_POLICIES: dict[int, tuple[int | None, int, int]] = {
    9: (1, 10, 0),
    10: (2, 10, 0),
    11: (1, 10, 0),
    12: (2, 10, 0),
    13: (1, 10, 0),
    14: (1, 10, 0),
    15: (2, 10, 0),
    16: (1, 10, 0),
    17: (2, 10, 0),
    18: (None, 10, 0),
    19: (3, 10, 0),
    22: (2, 10, 0),
    23: (3, 10, 0),
    24: (4, 10, 0),
    25: (None, 10, 0),
    28: (1, 25, 0),
    29: (1, 25, 0),
    31: (2, 10, 0),
    32: (2, 10, 0),
    33: (2, 10, 0),
    34: (1, 10, 0),
    35: (2, 10, 0),
    36: (4, 10, 0),
    37: (1, 10, 0),
    38: (1, 10, 0),
    39: (1, 10, 1000),
    40: (5, 10, 1000),
    41: (2, 10, 100),
    42: (2, 10, 10000),
}

_Q25_ORDERED_CANDIDATES_SQL = (
    "SELECT SearchPhrase, EventTime FROM hits WHERE SearchPhrase <> '' ORDER BY EventTime;"
)


@dataclass(frozen=True)
class QuerySpec:
    qid: int
    sql: str


RunnerSamples = tuple[
    list[float],
    list[str],
    tuple[tuple[Any, ...], ...],
    dict[str, Any],
    str,
]


@dataclass(frozen=True)
class _StoredBaselineQuery:
    oracle_description: tuple[tuple[Any, ...], ...]
    oracle_rows: tuple[tuple[Any, ...], ...]
    oracle_error: str
    legacy_output: RunnerSamples


@dataclass
class RunnerOutcome:
    samples: list[float]
    median: float | None
    row_count: int
    timing_scope: str
    selected_engine: str
    support_code: str
    native_physical_children: int
    cpu_fallback_executions: int
    native_scan_time_ns: int
    native_append_time_ns: int
    native_compute_time_ns: int
    stage_scan_cache_bytes: int
    stage_scan_cache_hit: bool
    joined_result_cache_bytes: int
    joined_result_cache_hit: bool
    # Optional instrumentation: zero bytes is unknown/not applicable, not a hit.
    aggregate_batch_cache_bytes: int = 0
    aggregate_batch_cache_hit: bool = False
    cuda_graph_captured: bool = False
    cuda_graph_hit: bool = False
    cuda_graph_replay_count: int = 0
    cuda_graph_reason: str = ""


@dataclass
class QueryOutcome:
    qid: int
    sql: str
    oracle_row_count: int
    oracle_schema: list[str]
    oracle_status: str
    oracle_detail: str
    legacy: RunnerOutcome
    duckdb: RunnerOutcome
    native: RunnerOutcome
    legacy_ms: float | None
    duckdb_ms: float | None
    native_ms: float | None
    speedup_vs_legacy: float | None
    speedup_vs_duckdb: float | None
    passes_legacy_gate: bool
    passes_duckdb_gate: bool
    status: str
    detail: str


@dataclass
class BenchmarkReport:
    schema_version: int
    workload: str
    database: str
    device: str
    timing_scope: str
    native_mode: str
    baseline_mode: str
    legacy_baseline: str
    legacy_database_name: str
    legacy_source_sha256: str
    legacy_storage_path: str
    legacy_requested_sha: str
    legacy_commit_sha: str
    legacy_protocol_version: int | None
    legacy_sql_digest: str
    legacy_setup_seconds: float
    legacy_runtime: dict[str, str]
    legacy_cudf_backend: str
    duckdb_baseline: str
    warmups: int
    runs: int
    threshold: float
    acceptance: bool
    rows: int | None
    scale_factor: float | None
    query_count: int
    max_cpu_cores: int
    duckdb_memory_limit: str
    observed_native_duckdb_threads: int
    observed_legacy_duckdb_threads: int | None
    observed_duckdb_baseline_threads: int
    observed_oracle_duckdb_threads: int
    observed_native_duckdb_memory_limit: str
    observed_legacy_duckdb_memory_limit: str | None
    observed_duckdb_baseline_memory_limit: str
    observed_oracle_duckdb_memory_limit: str
    observed_torch_intraop_threads: int
    observed_torch_interop_threads: int
    database_access: str
    residency_policy: str
    results: list[QueryOutcome]

    @property
    def passed(self) -> bool:
        if not self.results:
            return False
        if self.acceptance:
            expected = {
                "clickbench": CLICKBENCH_CANONICAL_QUERY_COUNT,
                "tpch": TPCH_CANONICAL_QUERY_COUNT,
            }.get(self.workload)
            if expected is None or len(self.results) != expected:
                return False
        return all(result.status == "PASS" for result in self.results)


def _quote_sql_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _resolve_device(preferred: str) -> str:
    preferred = preferred.lower()
    if preferred in ("gpu", "cuda"):
        preferred = "cuda:0"
    if preferred not in ("auto", "cpu") and not re.fullmatch(r"cuda:\d+", preferred):
        raise ValueError("device must be auto, cpu, or cuda:N")
    return preferred


def _synchronize_device(device: str) -> None:
    if isinstance(device, str) and device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _normalize_query_selector(raw: str, available_qids: Iterable[int]) -> list[int]:
    available = list(available_qids)
    if raw is None:
        return available
    txt = raw.strip().lower()
    if txt in ("", "all", "*"):
        return available
    requested = [int(token.strip()) for token in raw.split(",") if token.strip()]
    missing = sorted(set(requested) - set(available))
    if missing:
        raise ValueError(f"unknown query ids: {missing}")
    wanted = set(requested)
    return [qid for qid in available if qid in wanted]


def _load_clickbench_queries() -> list[QuerySpec]:
    return [QuerySpec(qid=index + 1, sql=sql) for index, sql in enumerate(clickbench_sqls)]


def _load_tpch_queries() -> list[QuerySpec]:
    from test_workloads.tpch.queries import load_tpch_queries

    return [QuerySpec(qid=query.qid, sql=query.sql) for query in load_tpch_queries()]


def _load_queries(workload: str) -> list[QuerySpec]:
    if workload == "clickbench":
        return _load_clickbench_queries()
    if workload == "tpch":
        return _load_tpch_queries()
    raise ValueError(f"unsupported workload: {workload}")


def _default_database_path(workload: str) -> Path:
    root = Path(__file__).resolve().parent / "generate_data"
    if workload == "clickbench":
        return root / "clickbench-small-1000000.duckdb"
    if workload == "tpch":
        return Path(__file__).resolve().parents[1] / "tpch" / "tpch-sf1.duckdb"
    raise ValueError(f"unsupported workload: {workload}")


def _source_file_sha256(source_path: str | os.PathLike[str]) -> str:
    source = Path(source_path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"benchmark source file is missing: {source}")
    digest = hashlib.sha256()
    with source.open("rb") as input_file:
        while block := input_file.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _normalize_result_value(value: Any) -> Any:
    if value is None:
        return None
    if hasattr(value, "to_pydatetime"):
        try:
            value = value.to_pydatetime()
        except Exception:  # noqa: BLE001
            pass
    if hasattr(value, "item") and type(value).__module__.startswith("numpy"):
        try:
            return value.item()
        except Exception:  # noqa: BLE001
            pass
    if getattr(value.__class__, "__name__", "") == "NaTType":
        return None
    return value


def _materialize_result_rows(result_table) -> tuple[list[str], tuple[tuple[Any, ...], ...]]:
    frame = result_table.get_Dataframe()
    column_names = [str(name) for name in frame.columns]
    rows = tuple(
        tuple(_normalize_result_value(value) for value in row)
        for row in frame.itertuples(index=False, name=None)
    )
    return column_names, rows


def _write_json_atomic(path: str | os.PathLike[str], payload: Any) -> None:
    destination = Path(path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, destination)
    finally:
        if os.path.exists(temporary_name):
            with contextlib.suppress(FileNotFoundError):
                os.unlink(temporary_name)


def _validate_acceptance_query_coverage(
    *,
    workload: str,
    selector: str,
    total_query_count: int,
    selected_query_count: int,
) -> None:
    expected_query_count = {
        "clickbench": CLICKBENCH_CANONICAL_QUERY_COUNT,
        "tpch": TPCH_CANONICAL_QUERY_COUNT,
    }.get(workload)
    if expected_query_count is None:
        raise ValueError(f"unsupported workload: {workload}")
    if selector.strip().lower() not in ("", "all", "*"):
        raise ValueError("acceptance mode requires queries=all")
    if total_query_count != expected_query_count:
        raise ValueError(
            f"acceptance mode requires canonical query coverage for {workload}: "
            f"loaded={total_query_count}, expected={expected_query_count}"
        )
    if selected_query_count != total_query_count:
        raise ValueError(
            f"acceptance mode requires full canonical coverage for {workload}: "
            f"selected={selected_query_count}, canonical={total_query_count}"
        )


def _validate_threshold(threshold: float, *, acceptance: bool) -> None:
    if not math.isfinite(threshold) or threshold <= 0:
        raise ValueError("threshold must be a finite value greater than zero")
    if acceptance and threshold < DEFAULT_THRESHOLD:
        raise ValueError(
            f"acceptance mode requires a threshold of at least {DEFAULT_THRESHOLD:g}"
        )


def _scale_factor_sql(scale_factor: float) -> str:
    value = float(scale_factor)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("scale_factor must be a finite value greater than zero")
    return format(value, ".15g")


def _prepare_clickbench_database(
    database_path: str | os.PathLike[str],
    hits_csv_path: str | os.PathLike[str],
    rebuild: bool,
) -> Path:
    destination = Path(database_path).expanduser().resolve()
    hits_csv_path = os.fspath(hits_csv_path)
    if destination.exists() and not rebuild:
        return destination
    if destination.exists():
        destination.unlink()
    destination.parent.mkdir(parents=True, exist_ok=True)
    connection = duckdb.connect(
        str(destination),
        config={
            "allow_unsigned_extensions": "true",
            "threads": str(MAX_CPU_CORES),
            "memory_limit": DUCKDB_MEMORY_LIMIT,
            "temp_directory": _duckdb_temp_directory("prepare"),
        },
    )
    try:
        import_clickbench_hits_csv(connection, hits_csv_path)
        connection.execute("CHECKPOINT")
    finally:
        connection.close()
    return destination


def _clickbench_row_count(database_path: Path) -> int:
    connection = duckdb.connect(
        str(database_path),
        read_only=True,
        config={
            "allow_unsigned_extensions": "true",
            "threads": "1",
            "memory_limit": "1GB",
            "temp_directory": _duckdb_temp_directory("scale-preflight"),
        },
    )
    try:
        row = connection.execute(
            "SELECT estimated_size FROM duckdb_tables() "
            "WHERE lower(table_name) = 'hits' LIMIT 1"
        ).fetchone()
    finally:
        connection.close()
    if row is None:
        raise ValueError("ClickBench database does not contain a hits table")
    return int(row[0])


def import_clickbench_hits_csv(con, hits_csv_path: str | os.PathLike[str]) -> None:
    hits_csv_path = os.fspath(hits_csv_path)
    con.execute("DROP TABLE IF EXISTS hits_raw;")
    con.execute("DROP TABLE IF EXISTS hits;")
    con.execute(
        f"""
           CREATE TABLE hits_raw AS
           SELECT *
           FROM read_csv(
               {_quote_sql_literal(hits_csv_path)},
               header=false,
               delim=',',
               quote='\"'
           );
       """
    )

    raw_cols = [
        row[0]
        for row in con.execute(
            """
        SELECT column_name
        FROM information_schema.columns
        WHERE table_name = 'hits_raw'
        ORDER BY ordinal_position
    """
        ).fetchall()
    ]

    ddl = table_info["hits"]
    inside = ddl.split("(", 1)[1].rsplit(")", 1)[0]
    target_cols = []
    for line in inside.splitlines():
        line = line.strip().rstrip(",")
        if not line or line.upper().startswith("CREATE") or line.startswith(")"):
            continue
        target_cols.append(line.split()[0])

    for raw_name, target_name in zip(raw_cols[: len(target_cols)], target_cols):
        con.execute(f'ALTER TABLE hits_raw RENAME COLUMN "{raw_name}" TO "{target_name}";')
    con.execute("ALTER TABLE hits_raw RENAME TO hits;")


def _prepare_tpch_database(
    database_path: str | os.PathLike[str],
    scale_factor: float,
    rebuild: bool,
) -> Path:
    destination = Path(database_path).expanduser().resolve()
    if destination.exists() and not rebuild:
        return destination
    return prepare_tpch(destination, scale_factor=scale_factor, force=rebuild)


def _value_equal(left: Any, right: Any) -> bool:
    left = _normalize_result_value(left)
    right = _normalize_result_value(right)
    if left is None or right is None:
        return left is right
    if isinstance(left, datetime) and isinstance(right, date) and not isinstance(right, datetime):
        return left.date() == right
    if isinstance(right, datetime) and isinstance(left, date) and not isinstance(left, datetime):
        return right.date() == left
    if isinstance(left, float) or isinstance(right, float):
        left_value = float(left)
        right_value = float(right)
        if math.isnan(left_value) or math.isnan(right_value):
            return math.isnan(left_value) and math.isnan(right_value)
        return math.isclose(left_value, right_value, rel_tol=1e-9, abs_tol=1e-9)
    if isinstance(left, Decimal) or isinstance(right, Decimal):
        return Decimal(left) == Decimal(right)
    return left == right


def _row_equal(left_row: Sequence[Any], right_row: Sequence[Any]) -> bool:
    if len(left_row) != len(right_row):
        return False
    return all(_value_equal(left, right) for left, right in zip(left_row, right_row))


def _schema_equal(candidate_names: Sequence[str], oracle_description: Sequence[tuple[Any, ...]]) -> bool:
    oracle_names = [str(column[0]).casefold() for column in oracle_description]
    return [str(name).casefold() for name in candidate_names] == oracle_names


def _compare_exact(candidate_rows: Sequence[Sequence[Any]], oracle_rows: Sequence[Sequence[Any]]) -> bool:
    if len(candidate_rows) != len(oracle_rows):
        return False
    return all(_row_equal(candidate, oracle) for candidate, oracle in zip(candidate_rows, oracle_rows))


def _rows_subset(candidate_rows: Sequence[Sequence[Any]], universe_rows: Sequence[Sequence[Any]]) -> bool:
    used = [False] * len(universe_rows)
    for candidate_row in candidate_rows:
        for index, universe_row in enumerate(universe_rows):
            if not used[index] and _row_equal(candidate_row, universe_row):
                used[index] = True
                break
        else:
            return False
    return True


def _validate_tie_window(
    candidate_rows: Sequence[Sequence[Any]],
    full_oracle_rows: Sequence[Sequence[Any]],
    order_column: int | None,
    limit: int,
    offset: int,
) -> tuple[bool, str]:
    expected_window = list(full_oracle_rows[offset : offset + limit])
    if len(candidate_rows) != len(expected_window):
        return False, f"tie window rows: tqex={len(candidate_rows)} expected={len(expected_window)}"
    if not _rows_subset(candidate_rows, full_oracle_rows):
        return False, "tie window contains a row outside the complete oracle result"
    if order_column is not None:
        candidate_keys = [row[order_column] for row in candidate_rows]
        expected_keys = [row[order_column] for row in expected_window]
        if not all(_value_equal(left, right) for left, right in zip(candidate_keys, expected_keys)):
            return False, "tie window ORDER BY key sequence differs from oracle"
    return True, f"valid nondeterministic window, {len(candidate_rows)} rows"


def _validate_q25_window(
    candidate_rows: Sequence[Sequence[Any]],
    ordered_candidates: Sequence[Sequence[Any]],
    limit: int = 10,
) -> tuple[bool, str]:
    expected_window = list(ordered_candidates[:limit])
    if len(candidate_rows) != len(expected_window):
        return False, f"Q25 window rows: tqex={len(candidate_rows)} expected={len(expected_window)}"
    if not expected_window:
        return True, "valid Q25 empty window"

    boundary_time = expected_window[-1][1]
    required = [row[0] for row in ordered_candidates if row[1] < boundary_time]
    boundary = [row[0] for row in ordered_candidates if row[1] == boundary_time]
    remaining = Counter(str(value) for value in [row[0] for row in candidate_rows])
    required_counts = Counter(str(value) for value in required)
    boundary_counts = Counter(str(value) for value in boundary)
    if any(remaining[value] < count for value, count in required_counts.items()):
        return False, "Q25 result omits a row strictly before the boundary timestamp"
    remaining.subtract(required_counts)
    remaining += Counter()
    if any(remaining[value] > boundary_counts[value] for value in remaining):
        return False, "Q25 result contains a row outside the boundary timestamp candidates"
    return True, f"valid nondeterministic EventTime boundary, {len(candidate_rows)} rows"


def _without_limit_offset(sql: str) -> str:
    return re.sub(
        r"\s+LIMIT\s+\d+(?:\s+OFFSET\s+\d+)?\s*;?\s*$",
        ";",
        sql,
        flags=re.IGNORECASE,
    )


def _compare_with_oracle(
    workload: str,
    qid: int,
    candidate_names: Sequence[str],
    candidate_rows: Sequence[Sequence[Any]],
    oracle_description: Sequence[tuple[Any, ...]],
    oracle_rows: Sequence[Sequence[Any]],
    *,
    oracle_connection: duckdb.DuckDBPyConnection,
    compare_schema_labels: bool = True,
) -> tuple[bool, str]:
    oracle_names = [str(column[0]) for column in oracle_description]
    if len(candidate_names) != len(oracle_names):
        return False, f"schema differs: target={list(candidate_names)}, oracle={oracle_names}"
    if compare_schema_labels and not _schema_equal(candidate_names, oracle_description):
        return False, f"schema differs: target={list(candidate_names)}, oracle={oracle_names}"
    expected_width = len(oracle_names)
    if any(len(row) != expected_width for row in candidate_rows):
        return False, f"row width differs from oracle schema width={expected_width}"

    schema_detail = "exact schema" if compare_schema_labels else "legacy schema labels ignored"
    if not compare_schema_labels:
        try:
            candidate_rows = normalize_temporal_rows(
                candidate_rows, oracle_description, oracle_rows)
        except ValueError as error:
            return False, str(error)
    if _compare_exact(candidate_rows, oracle_rows):
        return True, f"{schema_detail} and exact {len(candidate_rows)} rows"

    if workload != "clickbench" or qid not in TIE_POLICIES:
        return False, f"rows differ: tqex={len(candidate_rows)} oracle={len(oracle_rows)}"

    validation_rows = [tuple(row) for row in candidate_rows]

    try:
        matches, detail = clickbench_verifier.validate_nondeterministic_result(
            qid,
            validation_rows,
            oracle_connection,
        )
    except Exception as exception:  # noqa: BLE001 - isolate one baseline query
        matches = False
        detail = (
            "tie validation failed: "
            f"{type(exception).__name__}: {exception}"
        )
    if not compare_schema_labels:
        detail = f"legacy schema labels ignored; {detail}"
    return matches, detail


def _runner_requirement_error(
    *,
    selected_engine: str,
    support_code: str,
    native_physical_children: int,
    fallback_delta: int,
    require_native: bool,
) -> str | None:
    if not require_native:
        return None
    if selected_engine != "tqex":
        return f"required native execution but selected_engine={selected_engine}"
    if support_code != "SUPPORTED":
        return f"required native execution but support_code={support_code}"
    if native_physical_children != 0:
        return f"required native execution but native_physical_children={native_physical_children}"
    if fallback_delta != 0:
        return f"required native execution but cpu_fallback_executions increased by {fallback_delta}"
    return None


class _BaseExecutor:
    def execute(self, qid: int, sql: str) -> tuple[list[str], tuple[tuple[Any, ...], ...], dict[str, Any]]:
        raise NotImplementedError

    def measure(
        self, qid: int, sql: str
    ) -> tuple[float, list[str], tuple[tuple[Any, ...], ...], dict[str, Any]]:
        started = time.perf_counter()
        column_names, rows, status = self.execute(qid, sql)
        return time.perf_counter() - started, column_names, rows, status

    def close(self) -> None:
        return None

    def duckdb_threads(self) -> int | None:
        return None

    def duckdb_memory_limit(self) -> str | None:
        return None


class _DuckDBExecutor(_BaseExecutor):
    def __init__(self, database_path: str | os.PathLike[str]):
        self.connection = duckdb.connect(
            str(Path(database_path).expanduser().resolve()),
            read_only=True,
            config={
                "allow_unsigned_extensions": "true",
                "threads": str(MAX_CPU_CORES),
                "memory_limit": DUCKDB_MEMORY_LIMIT,
                "temp_directory": _duckdb_temp_directory("shared"),
            },
        )

    def execute(self, qid: int, sql: str) -> tuple[list[str], tuple[tuple[Any, ...], ...], dict[str, Any]]:
        cursor = self.connection.execute(sql)
        description = [str(item[0]) for item in cursor.description]
        rows = tuple(cursor.fetchall())
        return description, rows, {
            "selected_engine": "duckdb",
            "support_code": "MODE_DUCKDB",
            "native_physical_children": 0,
            "cpu_fallback_executions": 0,
        }

    def measure(
        self, qid: int, sql: str
    ) -> tuple[float, list[str], tuple[tuple[Any, ...], ...], dict[str, Any]]:
        started = time.perf_counter()
        cursor = self.connection.execute(sql)
        rows = tuple(cursor.fetchall())
        description = [str(item[0]) for item in cursor.description]
        elapsed = time.perf_counter() - started
        return elapsed, description, rows, {
            "selected_engine": "duckdb",
            "support_code": "MODE_DUCKDB",
            "native_physical_children": 0,
            "cpu_fallback_executions": 0,
        }

    def close(self) -> None:
        self.connection.close()

    def duckdb_threads(self) -> int:
        return int(self.connection.execute("SELECT current_setting('threads')").fetchone()[0])

    def duckdb_memory_limit(self) -> str:
        return str(
            self.connection.execute("SELECT current_setting('memory_limit')").fetchone()[0]
        )


class _TqexSqlExecutor(_BaseExecutor):
    def __init__(
        self,
        *,
        database_path: str | os.PathLike[str],
        mode: str,
        device: str,
        require_native: bool,
    ):
        self.mode = mode
        self.device = device
        self.require_native = require_native
        self.connection = tqex.connect(
            str(Path(database_path).expanduser().resolve()),
            mode=mode,
            device=device,
            require_native=require_native,
            cpu_threads=MAX_CPU_CORES,
            read_only=True,
            memory_limit=DUCKDB_MEMORY_LIMIT,
            temp_directory=_duckdb_temp_directory("shared"),
        )

    def measure(
        self, qid: int, sql: str
    ) -> tuple[float, list[str], tuple[tuple[Any, ...], ...], dict[str, Any]]:
        # Support counters are validation instrumentation, not part of the
        # public SQL request.  Keep them outside the timed region so native is
        # compared with DuckDB and legacy Python on the same SQL-to-tuples
        # boundary.
        before_fallbacks = (
            int(self.connection.status()["cpu_fallback_executions"])
            if self.mode != "duckdb"
            else 0
        )
        _synchronize_cuda(self.device)
        started = time.perf_counter()
        cursor = self.connection.execute(sql)
        rows = tuple(cursor.fetchall())
        description = [str(item[0]) for item in cursor.description]
        elapsed = time.perf_counter() - started
        # Drain the device after the reported boundary.  The SQL-to-Python
        # tuples interval ends when the tuples exist, which is already
        # synchronous for DuckDB and the legacy worker; charging native the
        # extra drain made the boundary asymmetric.  The drain still runs so
        # the next sample starts from an idle device.
        _synchronize_cuda(self.device)
        if self.mode == "duckdb":
            snapshot = {
                "selected_engine": "duckdb",
                "support_code": "MODE_DUCKDB",
                "native_physical_children": 0,
                "cpu_fallback_executions": 0,
            }
        else:
            status = self.connection.status()
            snapshot = {
                "selected_engine": str(status.get("selected_engine", "none")),
                "support_code": str(status.get("support_code", "UNKNOWN")),
                "native_physical_children": int(status.get("native_physical_children", 0)),
                "cpu_fallback_executions": int(status.get("cpu_fallback_executions", 0)) - before_fallbacks,
                "native_scan_time_ns": int(status.get("native_scan_time_ns", 0)),
                "native_append_time_ns": int(status.get("native_append_time_ns", 0)),
                "native_compute_time_ns": int(status.get("native_compute_time_ns", 0)),
                "stage_scan_cache_bytes": int(status.get("stage_scan_cache_bytes", 0)),
                "stage_scan_cache_hit": bool(status.get("stage_scan_cache_hit", False)),
                "joined_result_cache_bytes": int(status.get("joined_result_cache_bytes", 0)),
                "joined_result_cache_hit": bool(status.get("joined_result_cache_hit", False)),
                "aggregate_batch_cache_bytes": int(status.get("aggregate_batch_cache_bytes", 0)),
                "aggregate_batch_cache_hit": bool(status.get("aggregate_batch_cache_hit", False)),
                "cuda_graph_captured": bool(status.get("cuda_graph_captured", False)),
                "cuda_graph_hit": bool(status.get("cuda_graph_hit", False)),
                "cuda_graph_replay_count": int(status.get("cuda_graph_replay_count", 0)),
                "cuda_graph_reason": str(status.get("cuda_graph_reason", "")),
            }
        return elapsed, description, rows, snapshot

    def execute(self, qid: int, sql: str) -> tuple[list[str], tuple[tuple[Any, ...], ...], dict[str, Any]]:
        _, description, rows, snapshot = self.measure(qid, sql)
        return description, rows, snapshot

    def close(self) -> None:
        self.connection.close()

    def duckdb_threads(self) -> int:
        return int(self.connection.execute("SELECT current_setting('threads')").fetchone()[0])

    def duckdb_memory_limit(self) -> str:
        return str(
            self.connection.execute("SELECT current_setting('memory_limit')").fetchone()[0]
        )


def _build_executor(
    *,
    workload: str,
    role: str,
    database_path: str | os.PathLike[str],
    device: str,
    native_mode: str,
    baseline_mode: str,
    hits_csv_path: str | os.PathLike[str] | None,
    rebuild: bool,
    require_native: bool,
    rows: int | None = None,
    legacy_database_name: str | None = None,
    origin_main_worktree: str | os.PathLike[str] | None = None,
    origin_main_sha: str = PINNED_ORIGIN_MAIN_SHA,
    origin_main_python: str | os.PathLike[str] | None = None,
    origin_main_extension: str | os.PathLike[str] | None = None,
    origin_main_state_root: str | os.PathLike[str] | None = None,
    origin_main_timeout_seconds: float = 600.0,
) -> _BaseExecutor:
    if role == "native":
        return _TqexSqlExecutor(
            database_path=database_path,
            mode=native_mode,
            device=device,
            require_native=require_native,
        )
    if role == "duckdb":
        return _DuckDBExecutor(database_path)
    if role == "legacy" and baseline_mode == "origin-main":
        if origin_main_worktree is None:
            raise ValueError(
                "origin/main legacy baseline requires --origin-main-worktree"
            )
        return OriginMainBaselineExecutor(
            workload=workload,
            worktree=origin_main_worktree,
            expected_sha=origin_main_sha,
            device=device,
            hits_csv_path=hits_csv_path,
            rows=rows,
            rebuild=rebuild,
            legacy_database_name=legacy_database_name,
            python_executable=origin_main_python,
            planner_extension=origin_main_extension,
            state_root=origin_main_state_root,
            timeout_seconds=origin_main_timeout_seconds,
        )
    if role == "legacy":
        raise ValueError(f"unsupported baseline mode: {baseline_mode}")
    raise ValueError(f"unsupported executor role: {role}")


def _measure_executor(
    executor: _BaseExecutor,
    *,
    qid: int,
    sql: str,
) -> tuple[float, list[str], tuple[tuple[Any, ...], ...], dict[str, Any]]:
    measure = getattr(executor, "measure", None)
    if callable(measure):
        return measure(qid, sql)
    started = time.perf_counter()
    column_names, rows, status = executor.execute(qid, sql)
    elapsed = time.perf_counter() - started
    return elapsed, column_names, rows, status


def _merge_runner_status(
    accumulated: dict[str, Any], observed: dict[str, Any]
) -> dict[str, Any]:
    if not accumulated:
        return dict(observed)
    merged = dict(observed)
    for counter in (
        "cpu_fallback_executions",
        "native_physical_children",
        "native_scan_time_ns",
        "native_append_time_ns",
        "stage_scan_cache_bytes",
        "joined_result_cache_bytes",
        "aggregate_batch_cache_bytes",
        "cuda_graph_replay_count",
    ):
        merged[counter] = max(
            int(accumulated.get(counter, 0)), int(observed.get(counter, 0))
        )
    for field, mixed_value in (
        ("selected_engine", "mixed"),
        ("support_code", "MIXED_SUPPORT"),
    ):
        previous = str(accumulated.get(field, ""))
        current = str(observed.get(field, ""))
        if previous and current and previous != current:
            merged[field] = mixed_value
        elif previous and not current:
            merged[field] = previous
    for field in (
        "stage_scan_cache_hit", "joined_result_cache_hit", "aggregate_batch_cache_hit",
        "cuda_graph_captured", "cuda_graph_hit",
    ):
        merged[field] = bool(accumulated.get(field, False)) and bool(
            observed.get(field, False)
        )
    previous_reason = str(accumulated.get("cuda_graph_reason", ""))
    current_reason = str(observed.get("cuda_graph_reason", ""))
    merged["cuda_graph_reason"] = (
        previous_reason if previous_reason == current_reason else "MIXED_CUDA_GRAPH_REASON"
    )
    return merged


def _pure_gpu_residency_error(
    native_mode: str, status: RunnerOutcome
) -> str | None:
    if native_mode != "tqex-gpu":
        return None
    if status.stage_scan_cache_bytes > 0 and not status.stage_scan_cache_hit:
        return (
            "pure-GPU timed sample missed the stage scan cache: "
            f"bytes={status.stage_scan_cache_bytes}"
        )
    if (
        status.joined_result_cache_bytes > 0
        and not status.joined_result_cache_hit
    ):
        return (
            "pure-GPU timed sample missed the joined-result cache: "
            f"bytes={status.joined_result_cache_bytes}"
        )
    if status.aggregate_batch_cache_bytes > 0 and not status.aggregate_batch_cache_hit:
        return (
            "pure-GPU timed sample missed the aggregate batch cache: "
            f"bytes={status.aggregate_batch_cache_bytes}"
        )
    # Older/partial instrumentation can report zero bytes. Do not invent a
    # cache hit or reject that unknown state; retain the scan/append gate.
    if status.native_scan_time_ns == 0 and status.native_append_time_ns == 0:
        return None
    return (
        "pure-GPU timed sample missed resident data: "
        f"scan_time_ns={status.native_scan_time_ns}, "
        f"append_time_ns={status.native_append_time_ns}"
    )


def _run_samples(
    executor: _BaseExecutor,
    *,
    qid: int,
    sql: str,
    warmups: int,
    runs: int,
) -> tuple[list[float], list[str], tuple[tuple[Any, ...], ...], dict[str, Any], str]:
    if warmups < 0:
        raise ValueError("warmups must be >= 0")
    if runs < 1:
        raise ValueError("runs must be >= 1")
    bulk_runner = getattr(executor, "run_samples", None)
    if callable(bulk_runner):
        try:
            return bulk_runner(
                qid=qid,
                sql=sql,
                warmups=warmups,
                runs=runs,
            )
        except OriginMainBaselineUnsupported as exception:
            return (
                [],
                [],
                tuple(),
                {
                    "timing_scope": ORIGIN_MAIN_TIMING_SCOPE,
                    "selected_engine": "none",
                    "support_code": exception.support_code,
                    "native_physical_children": 0,
                    "cpu_fallback_executions": 0,
                },
                f"{exception.support_code}: {exception.detail}",
            )
        except Exception as exception:  # noqa: BLE001 - isolate one worker query
            return (
                [],
                [],
                tuple(),
                {
                    "timing_scope": ORIGIN_MAIN_TIMING_SCOPE,
                    "selected_engine": "none",
                    "support_code": "ORIGIN_MAIN_QUERY_ERROR",
                    "native_physical_children": 0,
                    "cpu_fallback_executions": 0,
                },
                f"{type(exception).__name__}: {exception}",
            )
    sampled: list[float] = []
    last_columns: list[str] = []
    last_rows: tuple[tuple[Any, ...], ...] = tuple()
    accumulated_status: dict[str, Any] = {}
    timed_status: dict[str, Any] = {}
    error = ""

    try:
        for _ in range(warmups):
            _, _, _, warmup_status = _measure_executor(
                executor, qid=qid, sql=sql
            )
            accumulated_status = _merge_runner_status(
                accumulated_status, warmup_status
            )
        for _ in range(runs):
            elapsed, last_columns, last_rows, observed_status = _measure_executor(
                executor, qid=qid, sql=sql
            )
            accumulated_status = _merge_runner_status(
                accumulated_status, observed_status
            )
            timed_status = _merge_runner_status(timed_status, observed_status)
            sampled.append(elapsed)
    except Exception as exception:  # noqa: BLE001 - benchmark records executor-level failures
        error = f"{type(exception).__name__}: {exception}"
    accumulated_status = _finalize_timed_status(accumulated_status, timed_status)
    return sampled, last_columns, last_rows, accumulated_status, error


# Counters accumulate over warmups and timed samples, but these instrumented
# fields describe the timed samples a gate reads, so warmup transfers must not
# be reported as if a timed sample had produced them.
_TIMED_STATUS_FIELDS = (
    "native_scan_time_ns",
    "native_append_time_ns",
    "native_compute_time_ns",
    "stage_scan_cache_bytes",
    "stage_scan_cache_hit",
    "joined_result_cache_bytes",
    "joined_result_cache_hit",
    "aggregate_batch_cache_bytes",
    "aggregate_batch_cache_hit",
    "cuda_graph_captured",
    "cuda_graph_hit",
    "cuda_graph_replay_count",
    "cuda_graph_reason",
)


def _finalize_timed_status(
    accumulated_status: dict[str, Any], timed_status: dict[str, Any]
) -> dict[str, Any]:
    if accumulated_status:
        for field in _TIMED_STATUS_FIELDS:
            accumulated_status[field] = timed_status.get(
                field, "" if field == "cuda_graph_reason" else 0
            )
    return accumulated_status


def _run_interleaved_samples(
    executors: dict[str, _BaseExecutor],
    *,
    qid: int,
    sql: str,
    warmups: int,
    runs: int,
    leader: str,
) -> dict[str, RunnerSamples]:
    """Times two in-process engines with the leader flipping every round.

    One block per engine charges whatever the machine did between the blocks to
    whichever engine ran second, and on this workload that drift is as large as
    the effects under test. Alternating inside one loop keeps both engines under
    the same machine state, and flipping the leader every round stops either
    engine from owning the transient that opens the measurement. A failing
    engine drops out of the alternation so the other one still completes all of
    its samples instead of losing them with the block.

    Both engines must be sampleable one statement at a time in this process;
    the origin/main baseline's bulk worker protocol stays on ``_run_samples``.
    """

    if warmups < 0:
        raise ValueError("warmups must be >= 0")
    if runs < 1:
        raise ValueError("runs must be >= 1")
    names = tuple(executors)
    if len(names) != 2 or leader not in names:
        raise ValueError("interleaving needs exactly two engines and a leader")
    follower = names[0] if leader == names[1] else names[1]

    sampled: dict[str, list[float]] = {name: [] for name in names}
    columns: dict[str, list[str]] = {name: [] for name in names}
    rows: dict[str, tuple[tuple[Any, ...], ...]] = {name: tuple() for name in names}
    accumulated: dict[str, dict[str, Any]] = {name: {} for name in names}
    timed: dict[str, dict[str, Any]] = {name: {} for name in names}
    errors: dict[str, str] = {name: "" for name in names}

    round_index = 0
    for timed_sample, count in ((False, warmups), (True, runs)):
        for _ in range(count):
            order = (
                (leader, follower)
                if round_index % 2 == 0
                else (follower, leader)
            )
            round_index += 1
            for name in order:
                if errors[name]:
                    continue
                try:
                    elapsed, observed_columns, observed_rows, status = (
                        _measure_executor(executors[name], qid=qid, sql=sql)
                    )
                except Exception as exception:  # noqa: BLE001 - one engine must not hide the other
                    errors[name] = f"{type(exception).__name__}: {exception}"
                    continue
                accumulated[name] = _merge_runner_status(accumulated[name], status)
                columns[name] = observed_columns
                rows[name] = observed_rows
                if timed_sample:
                    timed[name] = _merge_runner_status(timed[name], status)
                    sampled[name].append(elapsed)

    return {
        name: (
            sampled[name],
            columns[name],
            rows[name],
            _finalize_timed_status(accumulated[name], timed[name]),
            errors[name],
        )
        for name in names
    }


def _close_legacy_phase(executor: _BaseExecutor) -> None:
    """Close the isolated worker and prove it cannot overlap native residency."""

    executor.close()
    worker = getattr(executor, "worker", None)
    process = getattr(worker, "process", None)
    if process is not None and process.poll() is None:
        raise RuntimeError("origin/main worker is still running after close")


def _summarize_samples(
    samples: list[float],
    row_count: int,
    status: dict[str, Any],
) -> RunnerOutcome:
    median = statistics.median(samples) if samples else None
    return RunnerOutcome(
        samples=samples,
        median=median,
        row_count=row_count,
        timing_scope=str(status.get("timing_scope", TIMING_SCOPE)),
        selected_engine=str(status.get("selected_engine", "")),
        support_code=str(status.get("support_code", "")),
        native_physical_children=int(status.get("native_physical_children", 0)),
        cpu_fallback_executions=int(status.get("cpu_fallback_executions", 0)),
        native_scan_time_ns=int(status.get("native_scan_time_ns", 0)),
        native_append_time_ns=int(status.get("native_append_time_ns", 0)),
        native_compute_time_ns=int(status.get("native_compute_time_ns", 0)),
        stage_scan_cache_bytes=int(status.get("stage_scan_cache_bytes", 0)),
        stage_scan_cache_hit=bool(status.get("stage_scan_cache_hit", False)),
        joined_result_cache_bytes=int(status.get("joined_result_cache_bytes", 0)),
        joined_result_cache_hit=bool(status.get("joined_result_cache_hit", False)),
        aggregate_batch_cache_bytes=int(status.get("aggregate_batch_cache_bytes", 0)),
        aggregate_batch_cache_hit=bool(status.get("aggregate_batch_cache_hit", False)),
        cuda_graph_captured=bool(status.get("cuda_graph_captured", False)),
        cuda_graph_hit=bool(status.get("cuda_graph_hit", False)),
        cuda_graph_replay_count=int(status.get("cuda_graph_replay_count", 0)),
        cuda_graph_reason=str(status.get("cuda_graph_reason", "")),
    )


def _acceptance_label(workload: str, rows: int | None, scale_factor: float | None) -> str:
    if workload == "clickbench":
        if rows is None:
            return "clickbench"
        return f"clickbench-{rows // 1_000_000}M"
    if workload == "tpch":
        if scale_factor is None:
            return "tpch"
        return f"tpch-SF{scale_factor:g}"
    return workload


def _validate_acceptance_target(
    *,
    workload: str,
    rows: int | None,
    scale_factor: float | None,
    acceptance: bool,
) -> None:
    if not acceptance:
        return
    if workload == "clickbench":
        if rows not in CLICKBENCH_ACCEPTANCE_ROWS:
            raise ValueError("acceptance mode only allows ClickBench 1M")
    elif workload == "tpch":
        if scale_factor is None or float(scale_factor) not in TPCH_ACCEPTANCE_SCALE_FACTORS:
            raise ValueError("acceptance mode only allows TPC-H SF1")
    else:
        raise ValueError(f"unsupported workload: {workload}")


def _validate_cuda_health(device: str) -> None:
    if not device.startswith("cuda:"):
        return
    try:
        nvml = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        if nvml.returncode != 0:
            detail = (nvml.stderr or nvml.stdout).strip() or f"exit={nvml.returncode}"
            raise RuntimeError(f"nvidia-smi failed: {detail}")
        if not torch.cuda.is_available():
            raise RuntimeError("torch.cuda.is_available() is false")
        probe = torch.arange(1024, dtype=torch.float32, device=device)
        probe.square().sum().item()
        torch.cuda.synchronize(device)
        del probe
    except Exception as exception:
        raise RuntimeError(
            "CUDA preflight failed. Check `nvidia-smi`; if WSL dxg/vsock is unhealthy, "
            "run `wsl --shutdown`, update WSL/Windows NVIDIA drivers, and retry only "
            f"after a small CUDA smoke test. Cause: {exception}"
        ) from exception


def _select_queries(queries: list[QuerySpec], selector: str) -> list[QuerySpec]:
    wanted = set(_normalize_query_selector(selector, [query.qid for query in queries]))
    return [query for query in queries if query.qid in wanted]


def _validate_origin_main_commit(requested_sha: str, observed_sha: str) -> None:
    if str(observed_sha).lower() != str(requested_sha).lower():
        raise RuntimeError(
            "origin/main baseline SHA mismatch: "
            f"requested={requested_sha}, observed={observed_sha or '<missing>'}"
        )


def run_benchmark(
    *,
    workload: str,
    database: str | os.PathLike[str] | None,
    device: str,
    native_mode: str,
    baseline_mode: str,
    hits_csv: str | os.PathLike[str] | None,
    legacy_database_name: str | None,
    rows: int | None,
    scale_factor: float | None,
    queries: str,
    warmups: int,
    runs: int,
    threshold: float,
    acceptance: bool,
    rebuild: bool,
    require_native: bool,
    origin_main_worktree: str | os.PathLike[str] | None = None,
    origin_main_sha: str = PINNED_ORIGIN_MAIN_SHA,
    origin_main_python: str | os.PathLike[str] | None = None,
    origin_main_extension: str | os.PathLike[str] | None = None,
    origin_main_state_root: str | os.PathLike[str] | None = None,
    origin_main_timeout_seconds: float = 600.0,
) -> BenchmarkReport:
    if warmups < 0:
        raise ValueError("warmups must be >= 0")
    if runs < 1:
        raise ValueError("runs must be >= 1")
    _validate_threshold(threshold, acceptance=acceptance)
    if acceptance and not require_native:
        raise ValueError("acceptance mode requires native execution with zero fallback")
    if acceptance and native_mode not in ("tqex-gpu", "tqex-hybrid"):
        raise ValueError("acceptance mode requires tqex-gpu or tqex-hybrid")
    if acceptance and not str(device).startswith("cuda:"):
        raise ValueError(
            "acceptance mode requires an explicit cuda:N device for synchronized GPU timing"
        )
    if acceptance and legacy_database_name is not None:
        raise ValueError(
            "acceptance requires the source-bound legacy cache; "
            "omit --legacy-database-name"
        )
    baseline_mode = _resolve_baseline_mode(workload, baseline_mode)
    if acceptance and baseline_mode != "origin-main":
        raise ValueError("acceptance requires the pinned origin/main baseline")
    _validate_cuda_health(device)
    if workload == "tpch" and scale_factor is None:
        scale_factor = 1.0
    if acceptance and (workload != "clickbench" or rows is not None):
        _validate_acceptance_target(
            workload=workload,
            rows=rows,
            scale_factor=scale_factor,
            acceptance=True,
        )

    queries_all = _load_queries(workload)
    selected_queries = _select_queries(queries_all, queries)
    if acceptance:
        _validate_acceptance_query_coverage(
            workload=workload,
            selector=queries,
            total_query_count=len(queries_all),
            selected_query_count=len(selected_queries),
        )
        if origin_main_worktree is None:
            raise ValueError("acceptance requires --origin-main-worktree")
    database_path = Path(database).expanduser().resolve() if database is not None else _default_database_path(workload)

    if workload == "clickbench":
        if rows is not None and rows <= 0:
            raise ValueError("ClickBench rows must be greater than zero")
        if hits_csv is None:
            hits_csv = Path(tpch_config.original_path) / "hits.csv"
        _prepare_clickbench_database(database_path, hits_csv, rebuild=rebuild)
        actual_rows = _clickbench_row_count(database_path)
        if rows is not None and rows != actual_rows:
            raise ValueError(
                f"--rows={rows:,} does not match the database row count {actual_rows:,}"
            )
        rows = actual_rows
    elif workload == "tpch":
        _scale_factor_sql(scale_factor)
        _prepare_tpch_database(database_path, scale_factor=scale_factor, rebuild=rebuild)
    else:
        raise ValueError(f"unsupported workload: {workload}")
    _validate_acceptance_target(
        workload=workload,
        rows=rows,
        scale_factor=scale_factor,
        acceptance=acceptance,
    )

    oracle: duckdb.DuckDBPyConnection | None = None
    try:
        legacy_executor = _build_executor(
            workload=workload,
            role="legacy",
            database_path=database_path,
            device=device,
            native_mode=native_mode,
            baseline_mode=baseline_mode,
            hits_csv_path=hits_csv,
            rebuild=rebuild,
            require_native=require_native,
            rows=rows,
            legacy_database_name=legacy_database_name,
            origin_main_worktree=origin_main_worktree,
            origin_main_sha=origin_main_sha,
            origin_main_python=origin_main_python,
            origin_main_extension=origin_main_extension,
            origin_main_state_root=origin_main_state_root,
            origin_main_timeout_seconds=origin_main_timeout_seconds,
        )
        try:
            oracle = duckdb.connect(
                str(database_path),
                read_only=True,
                config={
                    "allow_unsigned_extensions": "true",
                    "threads": str(MAX_CPU_CORES),
                    "memory_limit": DUCKDB_MEMORY_LIMIT,
                    "temp_directory": _duckdb_temp_directory("shared"),
                },
            )
            observed_legacy_duckdb_threads = legacy_executor.duckdb_threads()
            observed_legacy_duckdb_memory_limit = legacy_executor.duckdb_memory_limit()
            observed_oracle_duckdb_threads = int(
                oracle.execute("SELECT current_setting('threads')").fetchone()[0]
            )
            observed_oracle_duckdb_memory_limit = str(
                oracle.execute("SELECT current_setting('memory_limit')").fetchone()[0]
            )
            actual_legacy_database_name = str(
                getattr(legacy_executor, "legacy_database_name", "")
            )
            legacy_source_sha256 = str(
                getattr(legacy_executor, "source_sha256", "")
            )
            legacy_storage_path = str(
                getattr(legacy_executor, "legacy_storage_path", "")
            )
            legacy_commit_sha = str(
                getattr(legacy_executor, "commit_sha", origin_main_sha)
            )
            _validate_origin_main_commit(origin_main_sha, legacy_commit_sha)
            legacy_protocol_version = getattr(
                legacy_executor, "protocol_version", None
            )
            legacy_sql_digest = str(getattr(legacy_executor, "sql_digest", ""))
            legacy_setup_seconds = float(
                getattr(legacy_executor, "setup_seconds", 0.0)
            )
            legacy_runtime = {
                str(key): str(value)
                for key, value in dict(
                    getattr(legacy_executor, "runtime", {})
                ).items()
            }
            legacy_cudf_backend = str(
                getattr(legacy_executor, "cudf_backend", "")
            )

            stored_baseline_queries: dict[int, _StoredBaselineQuery] = {}
            for query in selected_queries:
                oracle_description: tuple[tuple[Any, ...], ...] = tuple()
                oracle_rows: tuple[tuple[Any, ...], ...] = tuple()
                oracle_error = ""
                try:
                    oracle_cursor = oracle.execute(query.sql)
                    oracle_description = tuple(oracle_cursor.description)
                    oracle_rows = tuple(oracle_cursor.fetchall())
                except Exception as exception:  # noqa: BLE001 - isolate one query
                    oracle_error = f"{type(exception).__name__}: {exception}"
                stored_baseline_queries[query.qid] = _StoredBaselineQuery(
                    oracle_description=oracle_description,
                    oracle_rows=oracle_rows,
                    oracle_error=oracle_error,
                    legacy_output=_run_samples(
                        legacy_executor,
                        qid=query.qid,
                        sql=query.sql,
                        warmups=warmups,
                        runs=runs,
                    ),
                )
        finally:
            _close_legacy_phase(legacy_executor)
    except Exception:
        if oracle is not None:
            oracle.close()
        raise

    assert oracle is not None
    startup_cleanup = contextlib.ExitStack()
    startup_cleanup.callback(oracle.close)
    try:
        duckdb_executor = _build_executor(
            workload=workload,
            role="duckdb",
            database_path=database_path,
            device=device,
            native_mode=native_mode,
            baseline_mode=baseline_mode,
            hits_csv_path=hits_csv,
            rebuild=rebuild,
            require_native=require_native,
            rows=rows,
            legacy_database_name=legacy_database_name,
            origin_main_worktree=origin_main_worktree,
            origin_main_sha=origin_main_sha,
            origin_main_python=origin_main_python,
            origin_main_extension=origin_main_extension,
            origin_main_state_root=origin_main_state_root,
            origin_main_timeout_seconds=origin_main_timeout_seconds,
        )
        startup_cleanup.callback(duckdb_executor.close)
        native_executor = _build_executor(
            workload=workload,
            role="native",
            database_path=database_path,
            device=device,
            native_mode=native_mode,
            baseline_mode=baseline_mode,
            hits_csv_path=hits_csv,
            rebuild=rebuild,
            require_native=require_native,
            rows=rows,
            legacy_database_name=legacy_database_name,
            origin_main_worktree=origin_main_worktree,
            origin_main_sha=origin_main_sha,
            origin_main_python=origin_main_python,
            origin_main_extension=origin_main_extension,
            origin_main_state_root=origin_main_state_root,
            origin_main_timeout_seconds=origin_main_timeout_seconds,
        )
        startup_cleanup.callback(native_executor.close)
        observed_native_duckdb_threads = native_executor.duckdb_threads()
        observed_native_duckdb_memory_limit = native_executor.duckdb_memory_limit()
        observed_duckdb_baseline_threads = duckdb_executor.duckdb_threads()
        observed_duckdb_baseline_memory_limit = duckdb_executor.duckdb_memory_limit()
        observed_torch_intraop_threads = int(torch.get_num_threads())
        observed_torch_interop_threads = int(torch.get_num_interop_threads())
        observed_thread_counts = {
            "legacy planner DuckDB": observed_legacy_duckdb_threads,
            "native DuckDB": observed_native_duckdb_threads,
            "timed DuckDB baseline": observed_duckdb_baseline_threads,
            "oracle DuckDB": observed_oracle_duckdb_threads,
            "PyTorch intra-op": observed_torch_intraop_threads,
            "PyTorch inter-op": observed_torch_interop_threads,
        }
        for owner, observed in observed_thread_counts.items():
            if observed is None and owner == "legacy planner DuckDB" and workload == "tpch":
                continue
            if observed is None or not 1 <= observed <= MAX_CPU_CORES:
                raise RuntimeError(
                    f"{owner} reports {observed!r} CPU threads; expected 1..{MAX_CPU_CORES}"
                )
        observed_memory_limits = {
            "legacy planner DuckDB": observed_legacy_duckdb_memory_limit,
            "native DuckDB": observed_native_duckdb_memory_limit,
            "timed DuckDB baseline": observed_duckdb_baseline_memory_limit,
            "oracle DuckDB": observed_oracle_duckdb_memory_limit,
        }
        configured_memory_limit_bytes = _memory_limit_bytes(DUCKDB_MEMORY_LIMIT)
        for owner, observed in observed_memory_limits.items():
            if observed is None and owner == "legacy planner DuckDB" and workload == "tpch":
                continue
            if not observed:
                raise RuntimeError(f"{owner} memory-limit observation is missing")
            try:
                observed_bytes = _memory_limit_bytes(observed)
            except ValueError as exception:
                raise RuntimeError(
                    f"{owner} reports an invalid memory limit: {observed!r}"
                ) from exception
            if observed_bytes > configured_memory_limit_bytes:
                raise RuntimeError(
                    f"{owner} reports memory_limit={observed}; expected <= "
                    f"{DUCKDB_MEMORY_LIMIT}"
                )
        execution_cleanup = startup_cleanup.pop_all()
    except Exception:
        startup_cleanup.close()
        raise

    results: list[QueryOutcome] = []
    try:
        for query in selected_queries:
            stored_baseline = stored_baseline_queries[query.qid]
            oracle_description = stored_baseline.oracle_description
            oracle_rows = stored_baseline.oracle_rows
            oracle_error = stored_baseline.oracle_error

            runner_order = (
                ("duckdb", "native")
                if query.qid % 2
                else ("native", "duckdb")
            )
            executors = {
                "duckdb": duckdb_executor,
                "native": native_executor,
            }
            runner_outputs: dict[str, RunnerSamples] = {
                "legacy": stored_baseline.legacy_output
            }
            # These two share one process, so they are sampled in one
            # alternation instead of two blocks that would each absorb the
            # drift the other one caused. Which engine leads still alternates
            # per query so the choice itself cannot favour one baseline.
            runner_outputs.update(
                _run_interleaved_samples(
                    executors,
                    qid=query.qid,
                    sql=query.sql,
                    warmups=warmups,
                    runs=runs,
                    leader=runner_order[0],
                )
            )

            legacy_samples, legacy_columns, legacy_rows, legacy_status, legacy_error = runner_outputs["legacy"]
            duckdb_samples, duckdb_columns, duckdb_rows, duckdb_status, duckdb_error = runner_outputs["duckdb"]
            native_samples, native_columns, native_rows, native_status, native_error = runner_outputs["native"]

            legacy_summary = _summarize_samples(
                legacy_samples,
                len(legacy_rows),
                legacy_status,
            )
            duckdb_summary = _summarize_samples(
                duckdb_samples,
                len(duckdb_rows),
                duckdb_status,
            )
            native_summary = _summarize_samples(
                native_samples,
                len(native_rows),
                native_status,
            )
            legacy_unsupported = (
                legacy_summary.support_code == "BASELINE_UNSUPPORTED"
            )

            comparisons: dict[str, tuple[bool, str]] = {}
            runner_results = {
                "legacy": (legacy_columns, legacy_rows, legacy_error),
                "duckdb": (duckdb_columns, duckdb_rows, duckdb_error),
                "native": (native_columns, native_rows, native_error),
            }
            for runner_name, (columns, rows_result, runner_error) in runner_results.items():
                if oracle_error:
                    comparisons[runner_name] = (False, f"oracle failed: {oracle_error}")
                elif runner_error:
                    comparisons[runner_name] = (False, f"{runner_name} failed: {runner_error}")
                else:
                    comparisons[runner_name] = _compare_with_oracle(
                        workload,
                        query.qid,
                        columns,
                        rows_result,
                        oracle_description,
                        oracle_rows,
                        oracle_connection=oracle,
                        compare_schema_labels=runner_name != "legacy",
                    )

            legacy_ok, legacy_detail = comparisons["legacy"]
            duckdb_ok, duckdb_detail = comparisons["duckdb"]
            native_ok, native_detail = comparisons["native"]

            selected_engine = native_summary.selected_engine
            support_code = native_summary.support_code
            fallback_delta = native_summary.cpu_fallback_executions
            native_requirement_error = _runner_requirement_error(
                selected_engine=selected_engine,
                support_code=support_code,
                native_physical_children=native_summary.native_physical_children,
                fallback_delta=fallback_delta,
                require_native=require_native,
            )
            pure_gpu_residency_error = _pure_gpu_residency_error(
                native_mode, native_summary
            )

            legacy_ms = legacy_summary.median * 1000.0 if legacy_summary.median is not None else None
            duckdb_ms = duckdb_summary.median * 1000.0 if duckdb_summary.median is not None else None
            native_ms = native_summary.median * 1000.0 if native_summary.median is not None else None
            speedup_vs_legacy = None
            speedup_vs_duckdb = None
            passes_legacy_gate = False
            passes_duckdb_gate = False
            detail_parts: list[str] = []
            if oracle_error:
                detail_parts.append(f"oracle failed: {oracle_error}")
            if legacy_error and legacy_unsupported:
                detail_parts.append(f"legacy baseline unsupported: {legacy_error}")
            elif legacy_error:
                detail_parts.append(f"legacy failed: {legacy_error}")
            if duckdb_error:
                detail_parts.append(f"DuckDB failed: {duckdb_error}")
            if native_error:
                detail_parts.append(f"native failed: {native_error}")
            if not legacy_ok and not legacy_error and not oracle_error:
                detail_parts.append(f"legacy oracle mismatch: {legacy_detail}")
            if not duckdb_ok and not duckdb_error and not oracle_error:
                detail_parts.append(f"DuckDB oracle mismatch: {duckdb_detail}")
            if not native_ok:
                if not native_error and not oracle_error:
                    detail_parts.append(f"native oracle mismatch: {native_detail}")
            if native_requirement_error is not None:
                detail_parts.append(native_requirement_error)
            if pure_gpu_residency_error is not None:
                detail_parts.append(pure_gpu_residency_error)
            if (
                native_ok
                and native_requirement_error is None
                and pure_gpu_residency_error is None
            ):
                if (
                    native_summary.median is None
                    or native_summary.median <= 0
                    or not math.isfinite(native_summary.median)
                ):
                    detail_parts.append("native median is not positive")
                else:
                    if legacy_ok and (
                        legacy_summary.median is None
                        or not math.isfinite(legacy_summary.median)
                    ):
                        detail_parts.append("legacy median is missing or non-finite")
                    elif legacy_ok:
                        speedup_vs_legacy = legacy_summary.median / native_summary.median
                        passes_legacy_gate = speedup_vs_legacy >= threshold
                        relation = ">=" if passes_legacy_gate else "below"
                        detail_parts.append(
                            f"legacy speedup={speedup_vs_legacy:.3f} {relation} threshold={threshold:.3f}"
                        )
                    if duckdb_ok and (
                        duckdb_summary.median is None
                        or not math.isfinite(duckdb_summary.median)
                    ):
                        detail_parts.append("DuckDB median is missing or non-finite")
                    elif duckdb_ok:
                        speedup_vs_duckdb = duckdb_summary.median / native_summary.median
                        passes_duckdb_gate = speedup_vs_duckdb >= threshold
                        relation = ">=" if passes_duckdb_gate else "below"
                        detail_parts.append(
                            f"DuckDB speedup={speedup_vs_duckdb:.3f} {relation} threshold={threshold:.3f}"
                        )

            if legacy_unsupported:
                status = "BASELINE_UNSUPPORTED"
            else:
                status = "PASS" if passes_legacy_gate and passes_duckdb_gate else "FAIL"
            oracle_ok = legacy_ok and duckdb_ok and native_ok

            results.append(
                QueryOutcome(
                    qid=query.qid,
                    sql=query.sql,
                    oracle_row_count=len(oracle_rows),
                    oracle_schema=[str(item[0]) for item in oracle_description],
                    oracle_status="PASS" if oracle_ok else "FAIL",
                    oracle_detail="; ".join(
                        [
                            f"legacy: {legacy_detail}",
                            f"DuckDB: {duckdb_detail}",
                            f"native: {native_detail}",
                        ]
                    ),
                    legacy=legacy_summary,
                    duckdb=duckdb_summary,
                    native=native_summary,
                    legacy_ms=legacy_ms,
                    duckdb_ms=duckdb_ms,
                    native_ms=native_ms,
                    speedup_vs_legacy=speedup_vs_legacy,
                    speedup_vs_duckdb=speedup_vs_duckdb,
                    passes_legacy_gate=passes_legacy_gate,
                    passes_duckdb_gate=passes_duckdb_gate,
                    status=status,
                    detail="; ".join(part for part in detail_parts if part),
                )
            )
    finally:
        execution_cleanup.close()

    return BenchmarkReport(
        schema_version=5,
        workload=workload,
        database=str(database_path),
        device=device,
        timing_scope=TIMING_SCOPE,
        native_mode=native_mode,
        baseline_mode=baseline_mode,
        legacy_baseline=f"origin-main-python-tqex@{legacy_commit_sha}",
        legacy_database_name=actual_legacy_database_name,
        legacy_source_sha256=legacy_source_sha256,
        legacy_storage_path=legacy_storage_path,
        legacy_requested_sha=origin_main_sha,
        legacy_commit_sha=legacy_commit_sha,
        legacy_protocol_version=legacy_protocol_version,
        legacy_sql_digest=legacy_sql_digest,
        legacy_setup_seconds=legacy_setup_seconds,
        legacy_runtime=legacy_runtime,
        legacy_cudf_backend=legacy_cudf_backend,
        duckdb_baseline=f"duckdb-{duckdb.__version__}-cpu",
        warmups=warmups,
        runs=runs,
        threshold=threshold,
        acceptance=acceptance,
        rows=rows,
        scale_factor=scale_factor,
        query_count=len(results),
        max_cpu_cores=MAX_CPU_CORES,
        duckdb_memory_limit=DUCKDB_MEMORY_LIMIT,
        observed_legacy_duckdb_threads=observed_legacy_duckdb_threads,
        observed_native_duckdb_threads=observed_native_duckdb_threads,
        observed_duckdb_baseline_threads=observed_duckdb_baseline_threads,
        observed_oracle_duckdb_threads=observed_oracle_duckdb_threads,
        observed_legacy_duckdb_memory_limit=observed_legacy_duckdb_memory_limit,
        observed_native_duckdb_memory_limit=observed_native_duckdb_memory_limit,
        observed_duckdb_baseline_memory_limit=observed_duckdb_baseline_memory_limit,
        observed_oracle_duckdb_memory_limit=observed_oracle_duckdb_memory_limit,
        observed_torch_intraop_threads=observed_torch_intraop_threads,
        observed_torch_interop_threads=observed_torch_interop_threads,
        database_access="read_only",
        residency_policy="origin_main_workload_resident_before_timing",
        results=results,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark native public SQL against legacy Python TQEX and DuckDB CPU"
    )
    parser.add_argument("--workload", choices=("clickbench", "tpch"), required=True)
    parser.add_argument("--database")
    parser.add_argument("--hits-csv", help="ClickBench hits.csv source for the Python and target database paths")
    parser.add_argument(
        "--legacy-database-name",
        help="Explicit TQEX metadata database name for the legacy Python ClickBench baseline",
    )
    parser.add_argument("--rows", type=int, help="ClickBench row-count metadata")
    parser.add_argument("--scale-factor", type=float, help="TPC-H scale factor metadata")
    parser.add_argument(
        "--queries",
        default="all",
        help="Comma-separated 1-based query ids (or 'all')",
    )
    parser.add_argument("--device", default="auto", help="Execution device for the native backend")
    parser.add_argument("--native-mode", default=DEFAULT_NATIVE_MODE, choices=("auto", "tqex-gpu", "tqex-hybrid"))
    parser.add_argument(
        "--baseline-mode",
        default=DEFAULT_BASELINE_MODE,
        choices=("auto", "origin-main", "python"),
        help="Pinned origin/main baseline; 'python' is a deprecated alias",
    )
    parser.add_argument(
        "--origin-main-worktree",
        help="Detached worktree containing the exact historical source commit",
    )
    parser.add_argument(
        "--origin-main-sha",
        default=PINNED_ORIGIN_MAIN_SHA,
        help="Required full commit SHA for the detached historical worktree",
    )
    parser.add_argument("--origin-main-python", help="Python executable for the isolated worker")
    parser.add_argument(
        "--origin-main-extension",
        help="Planner extension built from the same pinned historical commit",
    )
    parser.add_argument("--origin-main-state-root")
    parser.add_argument("--origin-main-timeout-seconds", type=float, default=600.0)
    parser.add_argument("--warmups", type=int, default=DEFAULT_WARMUPS)
    parser.add_argument("--runs", type=int, default=DEFAULT_RUNS)
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help="Per-query speedup required against both legacy Python TQEX and DuckDB (acceptance minimum: 2.0)",
    )
    parser.add_argument("--acceptance", action="store_true")
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--require-native", action="store_true", default=True)
    parser.add_argument("--results-json")
    return parser


def _resolve_baseline_mode(workload: str, requested: str) -> str:
    if requested in ("auto", "python"):
        return "origin-main"
    return requested


def main(argv: Sequence[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    device = _resolve_device(arguments.device)
    baseline_mode = _resolve_baseline_mode(arguments.workload, arguments.baseline_mode)
    if arguments.workload == "clickbench" and arguments.hits_csv is None:
        arguments.hits_csv = os.path.join(tpch_config.original_path, "hits.csv")
    if arguments.database is None:
        arguments.database = str(_default_database_path(arguments.workload))

    report = run_benchmark(
        workload=arguments.workload,
        database=arguments.database,
        device=device,
        native_mode=arguments.native_mode,
        baseline_mode=baseline_mode,
        hits_csv=arguments.hits_csv,
        legacy_database_name=arguments.legacy_database_name,
        rows=arguments.rows,
        scale_factor=arguments.scale_factor,
        queries=arguments.queries,
        warmups=arguments.warmups,
        runs=arguments.runs,
        threshold=arguments.threshold,
        acceptance=arguments.acceptance,
        rebuild=arguments.rebuild,
        require_native=arguments.require_native,
        origin_main_worktree=arguments.origin_main_worktree,
        origin_main_sha=arguments.origin_main_sha,
        origin_main_python=arguments.origin_main_python,
        origin_main_extension=arguments.origin_main_extension,
        origin_main_state_root=arguments.origin_main_state_root,
        origin_main_timeout_seconds=arguments.origin_main_timeout_seconds,
    )

    print(
        f"workload={report.workload} database={report.database} device={report.device} "
        f"legacy={report.legacy_baseline} duckdb={report.duckdb_baseline} "
        f"native={report.native_mode} "
        f"warmups={report.warmups} runs={report.runs} threshold={report.threshold:.3f} "
        f"cpu_cores<={report.max_cpu_cores} "
        f"observed_threads=legacy:{report.observed_legacy_duckdb_threads},"
        f"native:{report.observed_native_duckdb_threads},"
        f"duckdb-baseline:{report.observed_duckdb_baseline_threads},"
        f"oracle:{report.observed_oracle_duckdb_threads},"
        f"torch:{report.observed_torch_intraop_threads}/"
        f"{report.observed_torch_interop_threads} memory_limit={report.duckdb_memory_limit} "
        f"legacy_cache={report.legacy_database_name or '-'} "
        f"acceptance={report.acceptance} "
        f"label={_acceptance_label(report.workload, report.rows, report.scale_factor)}"
    )
    for result in report.results:
        legacy_times = ", ".join(f"{sample:.6f}" for sample in result.legacy.samples) or "-"
        duckdb_times = ", ".join(f"{sample:.6f}" for sample in result.duckdb.samples) or "-"
        native_times = ", ".join(f"{sample:.6f}" for sample in result.native.samples) or "-"
        legacy_speedup = "-" if result.speedup_vs_legacy is None else f"{result.speedup_vs_legacy:.3f}"
        duckdb_speedup = "-" if result.speedup_vs_duckdb is None else f"{result.speedup_vs_duckdb:.3f}"
        print(
            f"Q{result.qid:02} {result.status:<20} "
            f"speedup_vs_legacy={legacy_speedup} speedup_vs_duckdb={duckdb_speedup} "
            f"legacy=[{legacy_times}] duckdb=[{duckdb_times}] native=[{native_times}] "
            f"engine={result.native.selected_engine} support={result.native.support_code} "
            f"children={result.native.native_physical_children} fallbacks={result.native.cpu_fallback_executions} "
            f"detail={result.detail}"
        )

    if arguments.results_json:
        _write_json_atomic(arguments.results_json, asdict(report))

    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
