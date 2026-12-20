# SPDX-License-Identifier: Apache-2.0
"""Shared helpers, 27-slot C-ABI column store mirror, and oracle utilities for chaos tests."""

from __future__ import annotations

from collections import Counter
import ctypes
import datetime
import decimal
import math
import os
from pathlib import Path
import re
import sys
from typing import Any, Sequence

import duckdb
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for _entry in (str(PROJECT_ROOT / "python"), str(PROJECT_ROOT)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import tenzza  # noqa: E402
from verification.core.gpu_probe import (  # noqa: E402
    detect_gpu_device,
    engine_library_name,
    find_engine_library,
)
from verification.core.oracle import (  # noqa: E402
    TENZZA_STATUS_COLUMNS,
    TENZZA_STORAGE_STATS_COLUMNS,
    read_status,
    read_storage_stats,
)

CHAOS_SEED = int(os.environ.get("TENZZA_CHAOS_SEED", "20261216"))
CHAOS_DUCKDB_THREADS = 4
EXPECTED_STATUS_COLUMNS = len(TENZZA_STATUS_COLUMNS)
TIGHT_VRAM_BUDGET_BYTES = 268_435_456  # 256 MiB minimum honored by GpuStoreManager
RELAXED_VRAM_BUDGET_BYTES = 1_073_741_824  # 1 GiB recovery budget

INT64_MIN = -(1 << 63)
INT64_MAX = (1 << 63) - 1
INT32_MIN = -(1 << 31)
INT32_MAX = (1 << 31) - 1

ENGINE_LIB_PATH = find_engine_library() or (PROJECT_ROOT / "engine" / "build" / engine_library_name())

STORAGE_STATS_COLUMNS: tuple[str, ...] = TENZZA_STORAGE_STATS_COLUMNS

STICKY_GPU_ERROR_MARKERS: tuple[str, ...] = (
    "status -4",
    "status=-4",
    "hipError",
    "HIP_ERROR",
    "cudaError",
    "CUDA_ERROR",
    "illegal memory access",
    "device-side assert",
)

_ISO_TS_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2})[ T](\d{2}:\d{2}:\d{2})(?:\.(\d+))?(?:Z|\+00:00)?$"
)


def _detect_gpu_device() -> str | None:
    """Detect an available GPU device via tenzza._probe (zero PyTorch)."""
    return detect_gpu_device()


_GPU_DEVICE = _detect_gpu_device()


def _require_gpu_device() -> str:
    if _GPU_DEVICE is None:
        pytest.skip("GPU device unavailable")
    return _GPU_DEVICE


class _ColKey(ctypes.Structure):
    _fields_ = [
        ("table_hash", ctypes.c_uint64),
        ("row_count", ctypes.c_uint64),
        ("col_idx", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
    ]


class _TenzzaColumnStoreAPI(ctypes.Structure):
    """Exact 27-slot mirror of TenzzaColumnStoreAPI (engine/include/tenzza_storage_api.h)."""

    _fields_ = [
        ("has_col", ctypes.CFUNCTYPE(ctypes.c_int32, _ColKey)),
        ("upload_fixed", ctypes.c_void_p),
        ("upload_varchar_flat", ctypes.c_void_p),
        ("upload_varchar_comp", ctypes.c_void_p),
        ("clear_all", ctypes.CFUNCTYPE(None)),
        ("resident_bytes", ctypes.CFUNCTYPE(ctypes.c_uint64)),
        ("_pad_slots", ctypes.c_void_p * 12),
        (
            "invalidate_table",
            ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64)),
        ),
        (
            "evict_to_free",
            ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64)),
        ),
        (
            "set_table_pinned",
            ctypes.CFUNCTYPE(
                ctypes.c_int,
                ctypes.c_uint64,
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.c_uint32,
                ctypes.c_int32,
                ctypes.POINTER(ctypes.c_uint64),
            ),
        ),
        ("pinned_bytes", ctypes.CFUNCTYPE(ctypes.c_uint64)),
        ("_tail_slots", ctypes.c_void_p * 5),
    ]


assert ctypes.sizeof(_TenzzaColumnStoreAPI) == 27 * ctypes.sizeof(ctypes.c_void_p)


def _load_gpu_store_api() -> _TenzzaColumnStoreAPI | None:
    lib_path = find_engine_library() or ENGINE_LIB_PATH
    if not lib_path.is_file():
        return None
    try:
        lib = ctypes.CDLL(str(lib_path))
        get_api = lib.tenzza_storage_column_store_api
        get_api.restype = ctypes.POINTER(_TenzzaColumnStoreAPI)
        api_ptr = get_api()
        if not bool(api_ptr):
            return None
        return api_ptr.contents
    except Exception:
        return None


def _clear_gpu_column_store() -> bool:
    api = _load_gpu_store_api()
    if api is None or not bool(api.clear_all):
        return False
    api.clear_all()
    return True


def _evict_gpu_column_store_bytes(target_bytes: int) -> tuple[bool, int]:
    api = _load_gpu_store_api()
    if api is None or not bool(api.evict_to_free):
        return False, 0
    freed = ctypes.c_uint64(0)
    rc = int(api.evict_to_free(ctypes.c_uint64(max(0, target_bytes)), ctypes.byref(freed)))
    return rc == 0, int(freed.value)


def _fetch_storage_stats(conn: Any) -> dict[str, Any]:
    cur = conn.execute("SELECT * FROM tenzza_storage_stats()")
    rows = cur.fetchall()
    cols = tuple(desc[0] for desc in cur.description)
    assert len(rows) == 1, f"Expected 1 row from tenzza_storage_stats(), got {len(rows)}"
    assert cols == STORAGE_STATS_COLUMNS, (
        f"Unexpected tenzza_storage_stats() schema: {cols} != {STORAGE_STATS_COLUMNS}"
    )
    return dict(zip(cols, rows[0]))


def _assert_no_sticky_gpu_error(status: dict[str, Any], label: str = "") -> None:
    text = str(status.get("last_error", "") or "")
    for marker in STICKY_GPU_ERROR_MARKERS:
        assert marker.lower() not in text.lower(), (
            f"[{label}] sticky GPU error marker {marker!r} found in last_error={text!r}"
        )


def _verify_status_and_storage_stats(
    conn: Any, label: str = ""
) -> tuple[dict[str, Any], dict[str, Any]]:
    st_before = read_status(conn)
    assert len(st_before) == EXPECTED_STATUS_COLUMNS, (
        f"[{label}] expected {EXPECTED_STATUS_COLUMNS} columns in tenzza_status(), "
        f"got {len(st_before)}"
    )
    sstats = _fetch_storage_stats(conn)
    st_after = read_status(conn)
    assert st_after == st_before, (
        f"[{label}] tenzza_storage_stats() unexpectedly mutated tenzza_status()"
    )
    _assert_no_sticky_gpu_error(st_before, label=label)
    return st_before, sstats


def _normalize_ts_text(text: str) -> str:
    match = _ISO_TS_RE.match(text)
    if not match:
        return text
    date_part, time_part, frac = match.groups()
    if frac:
        frac = frac.rstrip("0")
        if frac:
            return f"{date_part} {time_part}.{frac}"
    return f"{date_part} {time_part}"


def _normalize_cell(value: Any) -> Any:
    """Canonicalize a SQL cell while preserving NULL != '', bool != int, and 64-bit ints."""
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value
    if isinstance(value, decimal.Decimal):
        if value.is_nan():
            return float("nan")
        if value.is_infinite():
            return float("inf") if value > 0 else float("-inf")
        return value
    if isinstance(value, datetime.datetime):
        return _normalize_ts_text(value.isoformat(sep=" "))
    if isinstance(value, datetime.date):
        return value.isoformat()
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value).decode("utf-8", errors="replace")
    if isinstance(value, list):
        return [_normalize_cell(item) for item in value]
    if isinstance(value, dict):
        return {
            _normalize_cell(k): _normalize_cell(v)
            for k, v in sorted(value.items(), key=lambda kv: repr(kv[0]))
        }
    if isinstance(value, str):
        return _normalize_ts_text(value)
    return value


def _is_numeric_non_bool(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float, decimal.Decimal))


def _cells_equal(
    actual: Any,
    expected: Any,
    *,
    rel_tol: float = 1e-6,
    abs_tol: float = 1e-6,
) -> bool:
    na = _normalize_cell(actual)
    nb = _normalize_cell(expected)
    if na is None or nb is None:
        return na is None and nb is None
    if isinstance(na, bool) or isinstance(nb, bool):
        return isinstance(na, bool) and isinstance(nb, bool) and na == nb
    if isinstance(na, int) and isinstance(nb, int):
        return na == nb
    if _is_numeric_non_bool(na) and _is_numeric_non_bool(nb):
        fa = float(na)
        fb = float(nb)
        if math.isnan(fa) or math.isnan(fb):
            return math.isnan(fa) and math.isnan(fb)
        if math.isinf(fa) or math.isinf(fb):
            return fa == fb
        return math.isclose(fa, fb, rel_tol=rel_tol, abs_tol=abs_tol)
    if isinstance(na, list) and isinstance(nb, list):
        return len(na) == len(nb) and all(
            _cells_equal(x, y, rel_tol=rel_tol, abs_tol=abs_tol) for x, y in zip(na, nb)
        )
    if isinstance(na, dict) and isinstance(nb, dict):
        if set(na.keys()) != set(nb.keys()):
            return False
        return all(
            _cells_equal(na[k], nb[k], rel_tol=rel_tol, abs_tol=abs_tol) for k in na
        )
    if type(na) is not type(nb):
        return False
    return na == nb


def _rows_equal(
    actual: Sequence[Sequence[Any]],
    expected: Sequence[Sequence[Any]],
    *,
    rel_tol: float = 1e-6,
    abs_tol: float = 1e-6,
) -> bool:
    if len(actual) != len(expected):
        return False
    for ra, rb in zip(actual, expected):
        if len(ra) != len(rb):
            return False
        if not all(_cells_equal(a, b, rel_tol=rel_tol, abs_tol=abs_tol) for a, b in zip(ra, rb)):
            return False
    return True


def _canonical_hash_cell(value: Any) -> Any:
    nv = _normalize_cell(value)
    if nv is None:
        return ("null",)
    if isinstance(nv, bool):
        return ("bool", nv)
    if isinstance(nv, int):
        return ("int", nv)
    if isinstance(nv, float):
        if math.isnan(nv):
            return ("float", "nan")
        if math.isinf(nv):
            return ("float", "inf" if nv > 0 else "-inf")
        return ("float", round(nv, 6))
    if isinstance(nv, decimal.Decimal):
        return ("dec", round(float(nv), 6))
    if isinstance(nv, list):
        return ("list", tuple(_canonical_hash_cell(x) for x in nv))
    if isinstance(nv, dict):
        return (
            "dict",
            tuple(
                (_canonical_hash_cell(k), _canonical_hash_cell(v))
                for k, v in sorted(nv.items(), key=lambda kv: repr(kv[0]))
            ),
        )
    return (type(nv).__name__, nv)


def _canonical_row_key(row: Sequence[Any]) -> tuple[Any, ...]:
    return tuple(_canonical_hash_cell(cell) for cell in row)


def _assert_oracle_parity(
    actual: Sequence[tuple[Any, ...]],
    expected: Sequence[tuple[Any, ...]],
    *,
    ordered: bool = True,
    tie_key_indices: tuple[int, ...] | None = None,
    full_oracle_rows: Sequence[tuple[Any, ...]] | None = None,
    label: str = "",
) -> None:
    """Strictly verify TenzzaDB output against DuckDB CPU oracle rows."""
    assert len(actual) == len(expected), (
        f"[{label}] row count mismatch: actual={len(actual)} expected={len(expected)}\n"
        f"actual[:5]={actual[:5]!r}\nexpected[:5]={expected[:5]!r}"
    )
    if not actual:
        return

    if ordered and tie_key_indices is None:
        if not _rows_equal(actual, expected):
            for idx, (ra, re_row) in enumerate(zip(actual, expected)):
                if not _rows_equal([ra], [re_row]):
                    raise AssertionError(
                        f"[{label}] ordered mismatch at row {idx}:\n"
                        f"  actual  ={ra!r}\n"
                        f"  expected={re_row!r}"
                    )
        return

    if tie_key_indices is not None:
        # 1. Exact sort-key tuple sequence at every row position.
        act_keys = [tuple(row[i] for i in tie_key_indices) for row in actual]
        exp_keys = [tuple(row[i] for i in tie_key_indices) for row in expected]
        assert _rows_equal(act_keys, exp_keys), (
            f"[{label}] sort-key sequence mismatch:\n"
            f"  actual_keys  ={act_keys[:10]!r}\n"
            f"  expected_keys={exp_keys[:10]!r}"
        )
        # 2. Group rows by canonical sort key: interior tiers must match as exact multisets;
        #    the final boundary tier must be a valid sub-multiset of full_oracle_rows.
        boundary_key = _canonical_row_key(exp_keys[-1])
        act_by_key: dict[tuple[Any, ...], Counter[tuple[Any, ...]]] = {}
        exp_by_key: dict[tuple[Any, ...], Counter[tuple[Any, ...]]] = {}
        for row, sk in zip(actual, act_keys):
            ck = _canonical_row_key(sk)
            act_by_key.setdefault(ck, Counter())[_canonical_row_key(row)] += 1
        for row, sk in zip(expected, exp_keys):
            ck = _canonical_row_key(sk)
            exp_by_key.setdefault(ck, Counter())[_canonical_row_key(row)] += 1

        for ck, exp_counter in exp_by_key.items():
            act_counter = act_by_key.get(ck, Counter())
            if ck != boundary_key or full_oracle_rows is None:
                assert act_counter == exp_counter, (
                    f"[{label}] interior tie-tier multiset mismatch for key {ck!r}:\n"
                    f"  actual  ={act_counter!r}\n"
                    f"  expected={exp_counter!r}"
                )
            else:
                valid_pool: Counter[tuple[Any, ...]] = Counter()
                for row in full_oracle_rows:
                    rsk = _canonical_row_key(tuple(row[i] for i in tie_key_indices))
                    if rsk == boundary_key:
                        valid_pool[_canonical_row_key(row)] += 1
                assert sum(act_counter.values()) == sum(exp_counter.values())
                for row_k, cnt in act_counter.items():
                    assert cnt <= valid_pool[row_k], (
                        f"[{label}] boundary tie row {row_k!r} multiplicity {cnt} "
                        f"exceeds oracle pool {valid_pool[row_k]}"
                    )
        return

    # Unordered exact multiset comparison.
    act_multiset = Counter(_canonical_row_key(row) for row in actual)
    exp_multiset = Counter(_canonical_row_key(row) for row in expected)
    assert act_multiset == exp_multiset, (
        f"[{label}] unordered multiset mismatch:\n"
        f"  only_in_actual  ={(act_multiset - exp_multiset).most_common(5)!r}\n"
        f"  only_in_expected={(exp_multiset - act_multiset).most_common(5)!r}"
    )


def _create_empty_shell_from_ref(ref_db: Path, shell_db: Path, table_name: str) -> None:
    ref = duckdb.connect(
        str(ref_db), read_only=True, config={"threads": "4"}
    )
    try:
        cols = ref.execute(f"DESCRIBE {table_name}").fetchall()
    finally:
        ref.close()
    col_defs = ", ".join(
        f'"{c[0]}" {c[1]}' + (" NOT NULL" if c[2] == "NO" else "") for c in cols
    )
    shell = duckdb.connect(str(shell_db), config={"threads": "4"})
    try:
        shell.execute(f"CREATE TABLE {table_name} ({col_defs})")
        shell.execute("CHECKPOINT")
    finally:
        shell.close()


def _build_companion_tzdb(
    case_dir: Path,
    table_name: str,
    create_sql: str,
    *,
    device: str,
    outer_codec: str = "auto",
) -> tuple[Path, Path, Path]:
    """Create (ref_db, shell_db, tzdb_path) with matching companion stem."""
    case_dir.mkdir(parents=True, exist_ok=True)
    ref_db = case_dir / f"{table_name}_ref.duckdb"
    shell_db = case_dir / f"{table_name}.duckdb"
    tzdb_path = case_dir / f"{table_name}.tzdb"

    builder = duckdb.connect(str(ref_db), config={"threads": "4"})
    try:
        builder.execute(create_sql)
        builder.execute("CHECKPOINT")
    finally:
        builder.close()

    _create_empty_shell_from_ref(ref_db, shell_db, table_name)

    writer = tenzza.connect(
        str(ref_db), mode="auto", device=device, cpu_threads=CHAOS_DUCKDB_THREADS
    )
    try:
        row = writer.execute(
            "SELECT * FROM tenzza_write_tzdb(?, ?, ?, ?)",
            [str(tzdb_path), table_name, f"SELECT * FROM {table_name}", outer_codec],
        ).fetchone()
        assert row is not None and int(row[0]) >= 0
    finally:
        writer.close()

    return ref_db, shell_db, tzdb_path


def _build_multi_rg_companion_tzdb(
    case_dir: Path,
    table_name: str,
    schema_sql: str,
    batch_select_sqls: Sequence[str],
    *,
    device: str,
    outer_codec: str = "auto",
) -> tuple[Path, Path, Path]:
    """Build a multi-RG companion .tzdb where each batch is written as a distinct RG/stripe."""
    assert len(batch_select_sqls) >= 1
    case_dir.mkdir(parents=True, exist_ok=True)
    ref_db = case_dir / f"{table_name}_ref.duckdb"
    shell_db = case_dir / f"{table_name}.duckdb"
    tzdb_path = case_dir / f"{table_name}.tzdb"

    builder = duckdb.connect(str(ref_db), config={"threads": "4"})
    try:
        builder.execute(f"CREATE TABLE {table_name} ({schema_sql})")
        for idx, select_sql in enumerate(batch_select_sqls):
            builder.execute(f"CREATE TABLE _rg_batch_{idx} AS {select_sql}")
            builder.execute(f"INSERT INTO {table_name} SELECT * FROM _rg_batch_{idx}")
        builder.execute("CHECKPOINT")
    finally:
        builder.close()

    _create_empty_shell_from_ref(ref_db, shell_db, table_name)

    writer = tenzza.connect(
        str(ref_db), mode="auto", device=device, cpu_threads=CHAOS_DUCKDB_THREADS
    )
    try:
        wrow = writer.execute(
            "SELECT * FROM tenzza_write_tzdb(?, ?, ?, ?)",
            [str(tzdb_path), table_name, "SELECT * FROM _rg_batch_0", outer_codec],
        ).fetchone()
        assert wrow is not None and int(wrow[0]) > 0
        for idx in range(1, len(batch_select_sqls)):
            arow = writer.execute(
                "SELECT * FROM tenzza_append_tzdb(?, ?, ?)",
                [str(tzdb_path), f"SELECT * FROM _rg_batch_{idx}", outer_codec],
            ).fetchone()
            assert arow is not None and int(arow[0]) > 0
    finally:
        writer.close()

    return ref_db, shell_db, tzdb_path


# =============================================================================
# Pillar 1: VRAM Pressure, Repeated LRU Eviction, and Budget Recovery
