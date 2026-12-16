# SPDX-License-Identifier: Apache-2.0
"""Chaos Engineering Test Suite for TenzzaDB / TQEX GPU Execution Engine.

Mercilessly exercises five deterministic chaos pillars against a live DuckDB CPU oracle:

1. ``TestChaosVramPressureAndEviction``:
   Multi-column ``.tzdb`` table (~400K rows, multi-RG) queried under tight VRAM budget
   (``TQEX_GPU_STORE_BUDGET_BYTES=268435456``) with randomized SQL workloads forcing
   repeated LRU evictions mid-workload, reload-after-eviction UAF/corruption checks,
   recovery after raising the VRAM budget, and mid-session C-ABI ``evict_to_free`` recovery.
2. ``TestChaosPathologicalDistributions``:
   Signed ``INT64_MIN..INT64_MAX`` & ``INT32_MIN..INT32_MAX`` wraparound hazards,
   degenerate cardinalities (0 rows, 1 row, 100% constant/RLE, 100% unique ``NDV == N``,
   extreme 90/10 Zipf skew), NULL regimes (100% NULL, 99.9% NULL + 1 non-NULL,
   50% alternating NULLs), pathological VARCHARs (empty, 1-char, >2 KB long strings,
   120-byte long-common-prefix strings, multi-byte UTF-8, regex/LIKE metacharacters),
   and heterogeneous multi-RG ``.tzdb`` tables with wildly different per-RG encodings.
3. ``TestChaosConcurrencyAndInterleaving``:
   6-thread barrier-synchronized concurrent storm over a shared ``.tzdb`` database,
   interleaving GPU-native queries, intentional DuckDB fallbacks (``MAP``/``STRUCT``/``LIST``
   and unsupported window frames), ``tqex_storage_stats()`` probes, and deterministic jitter.
4. ``TestChaosFaultInjectionAndRecovery``:
   Deliberately triggers unsupported nested types, invalid regex patterns,
   ``UNKNOWN_PHYSICAL_VARIANT`` / ``INELIGIBLE_FORCED_VARIANT`` forced overrides,
   boundary SQL (``LIMIT 0``, ``OFFSET 9999999``, ``WHERE 1 = 0``, empty ``HAVING``,
   division/cast edge cases, multi-key ties), asserting clean canary GPU execution
   immediately after every single fault with zero sticky GPU error state.
5. ``TestChaosRandomizedOrderAndColdWarmThrashing``:
   15 diverse queries across both companion ``.tzdb`` and native checkpointed DuckDB
   tables executed under two seeded randomized permutations with randomized cold GPU
   store clears, fresh connection reopens, execution-cache toggles, and randomized
   ``LIMIT``/filter constants, verifying zero state leakage and cold-vs-warm identity.
"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import ctypes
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
import threading
import time
from typing import Any, Sequence

import duckdb
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import tqex  # noqa: E402

CHAOS_SEED = int(os.environ.get("TQEX_CHAOS_SEED", "20261216"))
CHAOS_DUCKDB_THREADS = 4
EXPECTED_HOOK_STATUS_COLUMNS = 73
TIGHT_VRAM_BUDGET_BYTES = 268_435_456  # 256 MiB minimum honored by GpuStoreManager
RELAXED_VRAM_BUDGET_BYTES = 1_073_741_824  # 1 GiB recovery budget

INT64_MIN = -(1 << 63)
INT64_MAX = (1 << 63) - 1
INT32_MIN = -(1 << 31)
INT32_MAX = (1 << 31) - 1

FAST_LIB_PATH = PROJECT_ROOT / "native" / "build" / "libtqex_rocm_fast.so"
LIBTORCH_LIB_PATH = PROJECT_ROOT / "native" / "build" / "libtqex_libtorch.so"

STORAGE_STATS_COLUMNS: tuple[str, ...] = (
    "rg_pruned",
    "rg_loaded",
    "col_layout",
    "compressed_segs_loaded",
    "rg_scan_fallback_count",
    "eviction_count",
    "resident_bytes",
    "storage_backend",
    "io_transport",
)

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


# =============================================================================
# Device Detection, Telemetry, C-ABI Store Helpers, and DuckDB Oracle Verifier
# =============================================================================


def _detect_gpu_device() -> str | None:
    """Detect an available CUDA or ROCm/HIP GPU, honoring CPU-only overrides."""
    for env_key in ("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "TQEX_TEST_DEVICE"):
        raw = os.environ.get(env_key, "").strip().lower()
        if not raw:
            continue
        if raw == "cpu":
            return None
        match = re.fullmatch(r"(?:cuda|rocm|hip):(\d+)", raw)
        if match:
            return f"cuda:{match.group(1)}"

    try:
        import torch

        if torch.cuda.is_available():
            return "cuda:0"
    except Exception:
        pass

    if LIBTORCH_LIB_PATH.is_file():
        try:
            lib = ctypes.CDLL(str(LIBTORCH_LIB_PATH))
            lib.tqex_backend_available.argtypes = [
                ctypes.c_int32,
                ctypes.c_char_p,
                ctypes.c_size_t,
            ]
            lib.tqex_backend_available.restype = ctypes.c_int32
            err_buf = ctypes.create_string_buffer(256)
            if lib.tqex_backend_available(0, err_buf, len(err_buf)) == 1:
                return "cuda:0"
        except Exception:
            pass

    if FAST_LIB_PATH.is_file():
        for dev_node in ("/dev/kfd", "/dev/nvidiactl"):
            if os.path.exists(dev_node):
                return "cuda:0"
    return None


_GPU_DEVICE = _detect_gpu_device()
pytestmark = pytest.mark.skipif(
    _GPU_DEVICE is None,
    reason="Chaos engineering GPU suite requires an available CUDA or ROCm/HIP GPU device",
)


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


class _GpuColumnStoreAPI(ctypes.Structure):
    _fields_ = [
        ("has_col", ctypes.CFUNCTYPE(ctypes.c_int32, _ColKey)),
        ("upload_fixed", ctypes.c_void_p),
        ("upload_varchar_flat", ctypes.c_void_p),
        ("upload_varchar_comp", ctypes.c_void_p),
        ("clear_all", ctypes.CFUNCTYPE(None)),
        ("resident_bytes", ctypes.CFUNCTYPE(ctypes.c_uint64)),
        ("_pad_slots", ctypes.c_void_p * 36),
        (
            "invalidate_table",
            ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64)),
        ),
        (
            "evict_to_free",
            ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64)),
        ),
    ]


def _load_gpu_store_api() -> _GpuColumnStoreAPI | None:
    if not FAST_LIB_PATH.is_file():
        return None
    try:
        lib = ctypes.CDLL(str(FAST_LIB_PATH))
        get_api = lib.tqex_gpu_column_store_v1
        get_api.restype = ctypes.POINTER(_GpuColumnStoreAPI)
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
    cur = conn.execute("SELECT * FROM tqex_storage_stats()")
    rows = cur.fetchall()
    cols = tuple(desc[0] for desc in cur.description)
    assert len(rows) == 1, f"Expected 1 row from tqex_storage_stats(), got {len(rows)}"
    assert cols == STORAGE_STATS_COLUMNS, (
        f"Unexpected tqex_storage_stats() schema: {cols} != {STORAGE_STATS_COLUMNS}"
    )
    return dict(zip(cols, rows[0]))


def _assert_no_sticky_gpu_error(status: dict[str, Any], label: str = "") -> None:
    for field in ("last_native_error", "last_error"):
        text = str(status.get(field, "") or "")
        for marker in STICKY_GPU_ERROR_MARKERS:
            assert marker.lower() not in text.lower(), (
                f"[{label}] sticky GPU error marker {marker!r} found in {field}={text!r}"
            )


def _verify_status_and_storage_stats(
    conn: Any, label: str = ""
) -> tuple[dict[str, Any], dict[str, Any]]:
    st_before = conn.status()
    assert len(st_before) == EXPECTED_HOOK_STATUS_COLUMNS, (
        f"[{label}] expected {EXPECTED_HOOK_STATUS_COLUMNS} columns in tqex_hook_status(), "
        f"got {len(st_before)}"
    )
    sstats = _fetch_storage_stats(conn)
    st_after = conn.status()
    assert st_after == st_before, (
        f"[{label}] tqex_storage_stats() unexpectedly mutated tqex_hook_status()"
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
    """Strictly verify TQEX output against DuckDB CPU oracle rows."""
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
        str(ref_db), read_only=True, config={"threads": str(CHAOS_DUCKDB_THREADS)}
    )
    try:
        cols = ref.execute(f"DESCRIBE {table_name}").fetchall()
    finally:
        ref.close()
    col_defs = ", ".join(
        f'"{c[0]}" {c[1]}' + (" NOT NULL" if c[2] == "NO" else "") for c in cols
    )
    shell = duckdb.connect(str(shell_db), config={"threads": str(CHAOS_DUCKDB_THREADS)})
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

    builder = duckdb.connect(str(ref_db), config={"threads": str(CHAOS_DUCKDB_THREADS)})
    try:
        builder.execute(create_sql)
        builder.execute("CHECKPOINT")
    finally:
        builder.close()

    _create_empty_shell_from_ref(ref_db, shell_db, table_name)

    writer = tqex.connect(
        str(ref_db), mode="auto", device=device, cpu_threads=CHAOS_DUCKDB_THREADS
    )
    try:
        row = writer.execute(
            "SELECT * FROM tqex_write_tzdb(?, ?, ?, ?)",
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

    builder = duckdb.connect(str(ref_db), config={"threads": str(CHAOS_DUCKDB_THREADS)})
    try:
        builder.execute(f"CREATE TABLE {table_name} ({schema_sql})")
        for idx, select_sql in enumerate(batch_select_sqls):
            builder.execute(f"CREATE TABLE _rg_batch_{idx} AS {select_sql}")
            builder.execute(f"INSERT INTO {table_name} SELECT * FROM _rg_batch_{idx}")
        builder.execute("CHECKPOINT")
    finally:
        builder.close()

    _create_empty_shell_from_ref(ref_db, shell_db, table_name)

    writer = tqex.connect(
        str(ref_db), mode="auto", device=device, cpu_threads=CHAOS_DUCKDB_THREADS
    )
    try:
        wrow = writer.execute(
            "SELECT * FROM tqex_write_tzdb(?, ?, ?, ?)",
            [str(tzdb_path), table_name, "SELECT * FROM _rg_batch_0", outer_codec],
        ).fetchone()
        assert wrow is not None and int(wrow[0]) > 0
        for idx in range(1, len(batch_select_sqls)):
            arow = writer.execute(
                "SELECT * FROM tqex_append_tzdb(?, ?, ?)",
                [str(tzdb_path), f"SELECT * FROM _rg_batch_{idx}", outer_codec],
            ).fetchone()
            assert arow is not None and int(arow[0]) > 0
    finally:
        writer.close()

    return ref_db, shell_db, tzdb_path


# =============================================================================
# Pillar 1: VRAM Pressure, Repeated LRU Eviction, and Budget Recovery
# =============================================================================


class TestChaosVramPressureAndEviction:
    """Force repeated GPU column store LRU eviction mid-workload and verify clean recovery."""

    def test_tzdb_vram_pressure_randomized_eviction_and_recovery(self, tmp_path: Path) -> None:
        device = _require_gpu_device()
        case_dir = tmp_path / "pillar1_vram"

        # 400,000 rows (~4 RGs of 122,880 rows):
        # 10 wide 128-byte high-entropy VARCHAR columns (~52 MiB each -> ~520 MiB total)
        # + 6 high-entropy BIGINT columns (~19 MiB) + filter/grouping/URL payload columns.
        # Under TQEX_GPU_STORE_BUDGET_BYTES=268435456 (256 MiB), touching all columns +
        # reloads forces repeated LRU evictions mid-workload!
        wide_str_exprs = ",\n                ".join(
            f"md5((i + {k * 1000000})::VARCHAR) || md5((i + {k * 1000000 + 1})::VARCHAR) "
            f"|| md5((i + {k * 1000000 + 2})::VARCHAR) || md5((i + {k * 1000000 + 3})::VARCHAR) AS s{k}"
            for k in range(10)
        )
        wide_int_exprs = ",\n                ".join(
            f"CAST(hash(i + {k * 2000000}) >> 1 AS BIGINT) AS f{k}" for k in range(6)
        )
        create_sql = f"""
            CREATE TABLE chaos_vram AS
            SELECT
                CAST(i AS BIGINT) AS id,
                CAST(i % 48 AS INTEGER) AS grp_id,
                CAST(i % 19 AS SMALLINT) AS sub_id,
                CAST(i AS INTEGER) AS rg_key,
                CAST(1700000000000 + ((i * 7919) % 500000) AS BIGINT) AS ts_ms,
                CAST(((i % 1009) - 500) * 0.125 AS DOUBLE) AS metric,
                CAST(CASE WHEN i % 13 = 0 THEN 1 ELSE 0 END AS TINYINT) AS flag,
                CASE
                    WHEN i % 23 = 0 THEN NULL
                    WHEN i % 17 = 0 THEN ''
                    ELSE 'tag_' || CAST(i % 64 AS VARCHAR)
                END AS tag,
                'https://svc' || CAST(i % 30 AS VARCHAR) || '.internal.test/v'
                    || CAST(i % 5 AS VARCHAR) || '/item/' || CAST(i % 4000 AS VARCHAR)
                    || CASE WHEN i % 37 = 0 THEN '?needle=hit' ELSE '?needle=miss' END AS endpoint,
                {wide_int_exprs},
                {wide_str_exprs}
            FROM range(400000) t(i)
        """
        ref_db, shell_db, tzdb_path = _build_companion_tzdb(
            case_dir, "chaos_vram", create_sql, device=device, outer_codec="lz4"
        )

        # Verify multi-RG layout before running VRAM eviction pressure.
        check_con = tqex.connect(
            str(ref_db), mode="duckdb", cpu_threads=CHAOS_DUCKDB_THREADS
        )
        try:
            rg_count = int(
                check_con.execute(
                    "SELECT num_rgs FROM tqex_tzdb_info(?)", [str(tzdb_path)]
                ).fetchone()[0]
            )
            assert rg_count >= 3, f"Expected multi-RG .tzdb, got {rg_count} RGs"
        finally:
            check_con.close()

        # 20 diverse SQL queries: 10 wide string scans + fixed aggs + DISTINCT +
        # multi-key GROUP BY + LIKE/REGEX + wide SELECT * Top-K + post-eviction reloads.
        core_queries: list[tuple[str, str]] = [
            ("like_s0", "SELECT COUNT(*) FROM chaos_vram WHERE s0 LIKE '%ab%'"),
            ("like_s1", "SELECT COUNT(*) FROM chaos_vram WHERE s1 LIKE '%cd%'"),
            ("like_s2", "SELECT COUNT(*) FROM chaos_vram WHERE s2 LIKE '%ef%'"),
            ("like_s3", "SELECT COUNT(*) FROM chaos_vram WHERE s3 LIKE '%12%'"),
            ("like_s4", "SELECT COUNT(*) FROM chaos_vram WHERE s4 LIKE '%34%'"),
            ("like_s5", "SELECT COUNT(*) FROM chaos_vram WHERE s5 LIKE '%56%'"),
            ("like_s6", "SELECT COUNT(*) FROM chaos_vram WHERE s6 LIKE '%78%'"),
            ("like_s7", "SELECT COUNT(*) FROM chaos_vram WHERE s7 LIKE '%90%'"),
            ("like_s8", "SELECT COUNT(*) FROM chaos_vram WHERE s8 LIKE '%aa%'"),
            ("like_s9", "SELECT COUNT(*) FROM chaos_vram WHERE s9 LIKE '%ff%'"),
            (
                "ungrp_fixed_agg",
                "SELECT COUNT(*), SUM(f0), MIN(f1), MAX(f2), AVG(metric) FROM chaos_vram",
            ),
            (
                "distinct_id_tag",
                "SELECT COUNT(DISTINCT id), COUNT(DISTINCT tag) FROM chaos_vram",
            ),
            (
                "multi_key_grp",
                "SELECT grp_id, sub_id, COUNT(*) AS c, SUM(f3), AVG(metric) "
                "FROM chaos_vram GROUP BY grp_id, sub_id "
                "ORDER BY c DESC, grp_id ASC, sub_id ASC LIMIT 12",
            ),
            (
                "regex_host_grp",
                r"SELECT REGEXP_REPLACE(endpoint, '^https?://([^/]+)/.*$', '\1') AS host_k, "
                "COUNT(*) AS c, AVG(STRLEN(endpoint)) AS avg_l "
                "FROM chaos_vram WHERE endpoint LIKE '%needle=hit%' "
                "GROUP BY host_k ORDER BY c DESC, host_k ASC LIMIT 10",
            ),
            (
                "sparse_rg_topk",
                "SELECT tag, COUNT(*) AS c, SUM(f4) FROM chaos_vram "
                "WHERE rg_key >= 250000 AND rg_key < 275000 AND tag IS NOT NULL "
                "GROUP BY tag ORDER BY c DESC, tag ASC LIMIT 10",
            ),
            (
                "wide_point_select_star",
                "SELECT * FROM chaos_vram WHERE endpoint LIKE '%needle=hit%' "
                "ORDER BY ts_ms ASC, id ASC LIMIT 10",
            ),
            (
                "wide_filtered_topk_cols",
                "SELECT id, grp_id, s0, s5, s9 FROM chaos_vram "
                "WHERE grp_id = 7 AND flag = 1 ORDER BY ts_ms DESC, id ASC LIMIT 10",
            ),
        ]
        reload_queries: list[tuple[str, str]] = [
            ("reload_s0", "SELECT COUNT(*) FROM chaos_vram WHERE s0 LIKE '%ab%'"),
            ("reload_s1", "SELECT COUNT(*) FROM chaos_vram WHERE s1 LIKE '%cd%'"),
            ("reload_f0_f5", "SELECT SUM(f0), SUM(f5), COUNT(*) FROM chaos_vram"),
            (
                "reload_wide_star",
                "SELECT * FROM chaos_vram WHERE endpoint LIKE '%needle=hit%' "
                "ORDER BY ts_ms ASC, id ASC LIMIT 10",
            ),
        ]

        rng = random.Random(CHAOS_SEED)
        shuffled = list(core_queries)
        rng.shuffle(shuffled)
        workload = shuffled + reload_queries

        child_script = r"""
import json, math, os, sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
import tqex

ref_db = Path(sys.argv[2])
shell_db = Path(sys.argv[3])
device = sys.argv[4]
workload = json.loads(sys.argv[5])
budget = int(os.environ["TQEX_GPU_STORE_BUDGET_BYTES"])
enforce_cap = sys.argv[6] == "1"

def cell_eq(a, b):
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, float) or isinstance(b, float):
        fa, fb = float(a), float(b)
        if math.isnan(fa) or math.isnan(fb):
            return math.isnan(fa) and math.isnan(fb)
        return math.isclose(fa, fb, rel_tol=1e-6, abs_tol=1e-6)
    return a == b

def rows_eq(act, exp):
    if len(act) != len(exp):
        return False
    for ra, re_row in zip(act, exp):
        if len(ra) != len(re_row):
            return False
        if not all(cell_eq(x, y) for x, y in zip(ra, re_row)):
            return False
    return True

sticky_markers = ("status -4", "status=-4", "hiperror", "cudaerror", "illegal memory access")

oracle = tqex.connect(str(ref_db), mode="duckdb", read_only=True, cpu_threads=4)
records = []
try:
    with tqex.connect(str(shell_db), mode="tqex-gpu", device=device, read_only=True, cpu_threads=4) as gpu:
        gpu.execute("SET tqex_execution_cache=false")
        for name, sql in workload:
            exp = oracle.execute(sql).fetchall()
            act = gpu.execute(sql).fetchall()
            st_before = gpu.status()
            cur_s = gpu.execute("SELECT * FROM tqex_storage_stats()")
            sstats = dict(zip((d[0] for d in cur_s.description), cur_s.fetchone()))
            st_after = gpu.status()
            assert len(st_before) == 73, f"{name}: bad status len {len(st_before)}"
            assert st_before == st_after, f"{name}: storage_stats mutated status"
            err_blob = (str(st_before.get("last_native_error", "")) + " " + str(st_before.get("last_error", ""))).lower()
            for marker in sticky_markers:
                assert marker not in err_blob, f"{name}: sticky GPU error {marker}: {err_blob}"
            assert rows_eq(act, exp), f"{name}: oracle mismatch act[:3]={act[:3]!r} exp[:3]={exp[:3]!r}"
            if enforce_cap:
                assert sstats["resident_bytes"] <= budget, (
                    f"{name}: resident_bytes {sstats['resident_bytes']} > budget {budget}"
                )
            records.append({
                "name": name,
                "selected_engine": st_before["selected_engine"],
                "cpu_fallback_executions": int(st_before["cpu_fallback_executions"]),
                "eviction_count": int(sstats["eviction_count"]),
                "resident_bytes": int(sstats["resident_bytes"]),
            })
finally:
    oracle.close()

print(json.dumps({
    "budget": budget,
    "max_resident_bytes": max(r["resident_bytes"] for r in records),
    "final_eviction_count": records[-1]["eviction_count"],
    "gpu_queries": sum(1 for r in records if r["selected_engine"] == "tqex"),
    "records": records,
}))
"""

        # Phase A: Tight 256 MiB VRAM budget forcing repeated LRU eviction mid-workload.
        tight_env = os.environ.copy()
        tight_env["TQEX_GPU_STORE_BUDGET_BYTES"] = str(TIGHT_VRAM_BUDGET_BYTES)
        proc_tight = subprocess.run(
            [
                sys.executable,
                "-c",
                child_script,
                str(PROJECT_ROOT),
                str(ref_db),
                str(shell_db),
                device,
                json.dumps(workload),
                "1",
            ],
            cwd=str(PROJECT_ROOT),
            env=tight_env,
            capture_output=True,
            text=True,
            timeout=180,
        )
        assert proc_tight.returncode == 0, (
            f"Tight VRAM eviction subprocess failed (rc={proc_tight.returncode}):\n"
            f"STDOUT:\n{proc_tight.stdout}\nSTDERR:\n{proc_tight.stderr}"
        )
        tight_summary = json.loads(proc_tight.stdout.strip().splitlines()[-1])
        assert tight_summary["final_eviction_count"] > 0, (
            f"Expected eviction_count > 0 under 256 MiB cap, got {tight_summary}"
        )
        assert tight_summary["max_resident_bytes"] <= TIGHT_VRAM_BUDGET_BYTES, (
            f"resident_bytes exceeded 256 MiB cap: {tight_summary}"
        )
        assert tight_summary["gpu_queries"] >= 15, (
            f"Expected most queries to run natively on GPU, got {tight_summary}"
        )

        # Phase B: Recovery after raising VRAM budget back to 1 GiB.
        recovery_workload = [
            ("rec_ungrp", "SELECT COUNT(*), SUM(f0), MIN(f1), MAX(f2) FROM chaos_vram"),
            ("rec_like_s0", "SELECT COUNT(*) FROM chaos_vram WHERE s0 LIKE '%ab%'"),
            ("rec_like_s9", "SELECT COUNT(*) FROM chaos_vram WHERE s9 LIKE '%ff%'"),
            (
                "rec_grp",
                "SELECT grp_id, COUNT(*) AS c, SUM(f3) FROM chaos_vram "
                "GROUP BY grp_id ORDER BY c DESC, grp_id ASC LIMIT 10",
            ),
            (
                "rec_wide_star",
                "SELECT * FROM chaos_vram WHERE endpoint LIKE '%needle=hit%' "
                "ORDER BY ts_ms ASC, id ASC LIMIT 10",
            ),
        ]
        relaxed_env = os.environ.copy()
        relaxed_env["TQEX_GPU_STORE_BUDGET_BYTES"] = str(RELAXED_VRAM_BUDGET_BYTES)
        proc_rec = subprocess.run(
            [
                sys.executable,
                "-c",
                child_script,
                str(PROJECT_ROOT),
                str(ref_db),
                str(shell_db),
                device,
                json.dumps(recovery_workload),
                "0",
            ],
            cwd=str(PROJECT_ROOT),
            env=relaxed_env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert proc_rec.returncode == 0, (
            f"Post-eviction budget recovery subprocess failed (rc={proc_rec.returncode}):\n"
            f"STDOUT:\n{proc_rec.stdout}\nSTDERR:\n{proc_rec.stderr}"
        )
        rec_summary = json.loads(proc_rec.stdout.strip().splitlines()[-1])
        assert rec_summary["max_resident_bytes"] > 0, rec_summary
        assert rec_summary["final_eviction_count"] == 0, (
            f"Expected healthy 0 evictions after raising limit to 1 GiB, got {rec_summary}"
        )
        assert all(
            r["selected_engine"] == "tqex" and r["cpu_fallback_executions"] == 0
            for r in rec_summary["records"]
        ), rec_summary["records"]

    def test_mid_session_forced_evict_to_free_recovery(self, tmp_path: Path) -> None:
        device = _require_gpu_device()
        case_dir = tmp_path / "pillar1_mid_evict"
        create_sql = """
            CREATE TABLE chaos_evict_live AS
            SELECT
                CAST(i AS BIGINT) AS id,
                CAST(i % 32 AS INTEGER) AS grp_id,
                CAST((i * 17) % 10000 AS BIGINT) AS val_num,
                CASE WHEN i % 11 = 0 THEN NULL ELSE 'lbl_' || CAST(i % 120 AS VARCHAR) END AS lbl
            FROM range(180000) t(i)
        """
        ref_db, shell_db, _ = _build_companion_tzdb(
            case_dir, "chaos_evict_live", create_sql, device=device, outer_codec="lz4"
        )

        queries = [
            "SELECT COUNT(*), SUM(val_num), MIN(val_num), MAX(val_num) FROM chaos_evict_live",
            "SELECT COUNT(DISTINCT lbl) FROM chaos_evict_live",
            "SELECT grp_id, COUNT(*) AS c, SUM(val_num) FROM chaos_evict_live "
            "GROUP BY grp_id ORDER BY c DESC, grp_id ASC LIMIT 10",
            "SELECT COUNT(*) FROM chaos_evict_live WHERE lbl LIKE '%lbl_1%'",
            "SELECT id, grp_id, val_num, lbl FROM chaos_evict_live "
            "WHERE grp_id = 5 ORDER BY val_num DESC, id ASC LIMIT 10",
        ]
        oracle = duckdb.connect(
            str(ref_db), read_only=True, config={"threads": str(CHAOS_DUCKDB_THREADS)}
        )
        try:
            expected_map = {sql: oracle.execute(sql).fetchall() for sql in queries}
        finally:
            oracle.close()

        with tqex.connect(
            str(shell_db),
            mode="tqex-gpu",
            device=device,
            read_only=True,
            cpu_threads=CHAOS_DUCKDB_THREADS,
        ) as gpu:
            gpu.execute("SET tqex_execution_cache=false")
            # Warm cache on GPU.
            for sql in queries:
                got = gpu.execute(sql).fetchall()
                _assert_oracle_parity(got, expected_map[sql], ordered=True, label=f"warm:{sql}")
                _verify_status_and_storage_stats(gpu, label=f"warm:{sql}")

            before_stats = _fetch_storage_stats(gpu)
            before_bytes = int(before_stats["resident_bytes"])
            assert before_bytes > 0

            # Force full mid-session eviction via C-ABI while connection remains open.
            evicted_ok, freed_bytes = _evict_gpu_column_store_bytes(before_bytes)
            if evicted_ok:
                assert freed_bytes > 0
                after_evict_stats = _fetch_storage_stats(gpu)
                assert int(after_evict_stats["resident_bytes"]) < before_bytes

            # Immediately run every query again on the same live connection -> zero UAF/corruption!
            for sql in reversed(queries):
                got = gpu.execute(sql).fetchall()
                _assert_oracle_parity(got, expected_map[sql], ordered=True, label=f"reheat:{sql}")
                st, _ = _verify_status_and_storage_stats(gpu, label=f"reheat:{sql}")
                assert st["selected_engine"] == "tqex", st
                assert st["cpu_fallback_executions"] == 0, st


# =============================================================================
# Pillar 2: Pathological Data Distributions & Extreme Edge Cases
# =============================================================================


class TestChaosPathologicalDistributions:
    """Attack GPU hash/radix/sort/encoding assumptions with adversarial distributions."""

    def test_int64_and_int32_extremes_no_wraparound(self, tmp_path: Path) -> None:
        device = _require_gpu_device()
        case_dir = tmp_path / "pillar2_int_extremes"

        # Construct extreme signed integer boundary values spanning >1 RG (130,000 rows).
        # Avoid uint64 sign-bit wraparound bugs in GROUP BY, COUNT(DISTINCT), MIN/MAX,
        # ORDER BY ... LIMIT, and WHERE predicates!
        create_sql = """
            CREATE TABLE chaos_extremes AS
            SELECT
                CAST(i AS BIGINT) AS row_id,
                CASE (i % 13)
                    WHEN 0 THEN (-9223372036854775807::BIGINT - 1::BIGINT)
                    WHEN 1 THEN (-9223372036854775807::BIGINT)
                    WHEN 2 THEN 9223372036854775807::BIGINT
                    WHEN 3 THEN 9223372036854775806::BIGINT
                    WHEN 4 THEN 0::BIGINT
                    WHEN 5 THEN -1::BIGINT
                    WHEN 6 THEN 1::BIGINT
                    WHEN 7 THEN (-2147483647::BIGINT - 1::BIGINT)
                    WHEN 8 THEN 2147483647::BIGINT
                    WHEN 9 THEN -4294967296::BIGINT
                    WHEN 10 THEN 4294967296::BIGINT
                    WHEN 11 THEN NULL
                    ELSE CAST((i % 200) - 100 AS BIGINT)
                END AS k64,
                CASE (i % 9)
                    WHEN 0 THEN (-2147483647::INTEGER - 1::INTEGER)
                    WHEN 1 THEN (-2147483647::INTEGER)
                    WHEN 2 THEN 2147483647::INTEGER
                    WHEN 3 THEN 2147483646::INTEGER
                    WHEN 4 THEN 0::INTEGER
                    WHEN 5 THEN -1::INTEGER
                    WHEN 6 THEN 1::INTEGER
                    WHEN 7 THEN NULL
                    ELSE CAST((i % 64) - 32 AS INTEGER)
                END AS k32,
                CASE WHEN (i % 2) = 0 THEN 1000000000000::BIGINT ELSE -1000000000000::BIGINT END AS balanced_big,
                CAST((i % 50) - 25 AS INTEGER) AS small_v
            FROM range(130000) t(i)
        """
        ref_db, shell_db, _ = _build_companion_tzdb(
            case_dir, "chaos_extremes", create_sql, device=device, outer_codec="auto"
        )

        queries: list[tuple[str, str, bool]] = [
            ("minmax_k64_k32", "SELECT MIN(k64), MAX(k64), MIN(k32), MAX(k32), COUNT(k64), COUNT(*) FROM chaos_extremes", True),
            ("distinct_k64_k32", "SELECT COUNT(DISTINCT k64), COUNT(DISTINCT k32) FROM chaos_extremes", True),
            ("sum_balanced_and_extreme", "SELECT SUM(balanced_big), SUM(small_v), SUM(k64) FROM chaos_extremes", True),
            (
                "grp_k64_asc",
                "SELECT k64, COUNT(*) AS c, SUM(small_v), MIN(k32), MAX(k32) "
                "FROM chaos_extremes GROUP BY k64 ORDER BY k64 ASC NULLS FIRST LIMIT 20",
                True,
            ),
            (
                "grp_k64_desc",
                "SELECT k64, COUNT(*) AS c, SUM(small_v) "
                "FROM chaos_extremes GROUP BY k64 ORDER BY k64 DESC NULLS LAST LIMIT 20",
                True,
            ),
            (
                "grp_k32_counts",
                "SELECT k32, COUNT(*) AS c, COUNT(DISTINCT k64) AS dk "
                "FROM chaos_extremes GROUP BY k32 ORDER BY c DESC, k32 ASC NULLS FIRST LIMIT 15",
                True,
            ),
            (
                "orderby_k64_asc_limit",
                "SELECT k64, row_id FROM chaos_extremes WHERE k64 IS NOT NULL "
                "ORDER BY k64 ASC, row_id ASC LIMIT 15",
                True,
            ),
            (
                "orderby_k64_desc_limit",
                "SELECT k64, row_id FROM chaos_extremes WHERE k64 IS NOT NULL "
                "ORDER BY k64 DESC, row_id ASC LIMIT 15",
                True,
            ),
            (
                "where_int64_min",
                "SELECT COUNT(*), MIN(row_id), MAX(row_id) FROM chaos_extremes "
                "WHERE k64 = (-9223372036854775807::BIGINT - 1::BIGINT)",
                True,
            ),
            (
                "where_int64_max_range",
                "SELECT COUNT(*), MIN(k64), MAX(k64) FROM chaos_extremes "
                "WHERE k64 >= 9223372036854775806::BIGINT",
                True,
            ),
            (
                "where_int64_min_range",
                "SELECT COUNT(*), MIN(k64), MAX(k64) FROM chaos_extremes "
                "WHERE k64 <= -9223372036854775807::BIGINT",
                True,
            ),
            (
                "where_int32_bounds",
                "SELECT k32, COUNT(*) AS c FROM chaos_extremes "
                "WHERE k32 = (-2147483647::INTEGER - 1::INTEGER) OR k32 = 2147483647::INTEGER "
                "GROUP BY k32 ORDER BY k32 ASC",
                True,
            ),
        ]

        oracle = duckdb.connect(
            str(ref_db), read_only=True, config={"threads": str(CHAOS_DUCKDB_THREADS)}
        )
        try:
            expected_map = {name: oracle.execute(sql).fetchall() for name, sql, _ in queries}
        finally:
            oracle.close()

        # Verify expected oracle truly includes exact INT64_MIN and INT64_MAX.
        assert expected_map["minmax_k64_k32"][0][0] == INT64_MIN
        assert expected_map["minmax_k64_k32"][0][1] == INT64_MAX
        assert expected_map["minmax_k64_k32"][0][2] == INT32_MIN
        assert expected_map["minmax_k64_k32"][0][3] == INT32_MAX

        with tqex.connect(
            str(shell_db),
            mode="tqex-gpu",
            device=device,
            read_only=True,
            cpu_threads=CHAOS_DUCKDB_THREADS,
        ) as gpu:
            gpu.execute("SET tqex_execution_cache=false")
            gpu_hits = 0
            for name, sql, ordered in queries:
                got = gpu.execute(sql).fetchall()
                _assert_oracle_parity(got, expected_map[name], ordered=ordered, label=name)
                st, _ = _verify_status_and_storage_stats(gpu, label=name)
                if st["selected_engine"] == "tqex":
                    gpu_hits += 1
            assert gpu_hits >= 8, f"Expected GPU execution across INT64 extreme queries, got {gpu_hits}"

    def test_degenerate_cardinalities_and_null_regimes(self, tmp_path: Path) -> None:
        device = _require_gpu_device()

        # --- Sub-case A: 0 rows (empty checkpointed DuckDB table) ---
        empty_db = tmp_path / "empty_table.duckdb"
        b_empty = duckdb.connect(str(empty_db), config={"threads": str(CHAOS_DUCKDB_THREADS)})
        try:
            b_empty.execute("CREATE TABLE t_empty (k BIGINT, s VARCHAR, v INTEGER)")
            b_empty.execute("CHECKPOINT")
        finally:
            b_empty.close()

        empty_queries = [
            "SELECT COUNT(*), COUNT(k), SUM(v), MIN(k), MAX(k), COUNT(DISTINCT s) FROM t_empty",
            "SELECT k, COUNT(*) AS c FROM t_empty GROUP BY k ORDER BY c DESC LIMIT 10",
            "SELECT k, s FROM t_empty ORDER BY k ASC LIMIT 10",
            "SELECT COUNT(*) FROM t_empty WHERE s LIKE '%abc%'",
        ]
        oracle_empty = duckdb.connect(
            str(empty_db), read_only=True, config={"threads": str(CHAOS_DUCKDB_THREADS)}
        )
        try:
            empty_expected = [oracle_empty.execute(sql).fetchall() for sql in empty_queries]
        finally:
            oracle_empty.close()

        with tqex.connect(
            str(empty_db),
            mode="tqex-gpu",
            device=device,
            read_only=True,
            cpu_threads=CHAOS_DUCKDB_THREADS,
        ) as gpu:
            gpu.execute("SET tqex_execution_cache=false")
            for idx, (sql, exp) in enumerate(zip(empty_queries, empty_expected)):
                got = gpu.execute(sql).fetchall()
                _assert_oracle_parity(got, exp, ordered=True, label=f"empty_{idx}")
                _verify_status_and_storage_stats(gpu, label=f"empty_{idx}")

        # --- Sub-case B: 1 row (companion .tzdb) ---
        ref_one, shell_one, _ = _build_companion_tzdb(
            tmp_path / "one_row",
            "t_one",
            "CREATE TABLE t_one AS SELECT 777::BIGINT AS k, 'solo'::VARCHAR AS s, 42::INTEGER AS v",
            device=device,
        )
        one_queries = [
            "SELECT COUNT(*), SUM(v), MIN(k), MAX(k), COUNT(DISTINCT s) FROM t_one",
            "SELECT k, s, COUNT(*) AS c FROM t_one GROUP BY k, s ORDER BY c DESC LIMIT 5",
            "SELECT k, s FROM t_one ORDER BY k DESC LIMIT 10 OFFSET 1",
            "SELECT COUNT(*) FROM t_one WHERE k = 777",
            "SELECT COUNT(*) FROM t_one WHERE k = 999",
        ]
        oracle_one = duckdb.connect(
            str(ref_one), read_only=True, config={"threads": str(CHAOS_DUCKDB_THREADS)}
        )
        try:
            with tqex.connect(
                str(shell_one),
                mode="tqex-gpu",
                device=device,
                read_only=True,
                cpu_threads=CHAOS_DUCKDB_THREADS,
            ) as gpu:
                gpu.execute("SET tqex_execution_cache=false")
                for idx, sql in enumerate(one_queries):
                    exp = oracle_one.execute(sql).fetchall()
                    got = gpu.execute(sql).fetchall()
                    _assert_oracle_parity(got, exp, ordered=True, label=f"one_row_{idx}")
                    _verify_status_and_storage_stats(gpu, label=f"one_row_{idx}")
        finally:
            oracle_one.close()

        # --- Sub-case C: 100% constant / RLE (50,000 rows, 1 distinct value) ---
        ref_const, shell_const, _ = _build_companion_tzdb(
            tmp_path / "all_const",
            "t_const",
            """
            CREATE TABLE t_const AS
            SELECT
                987654321::BIGINT AS k_const,
                'singleton_const_val'::VARCHAR AS s_const,
                7::INTEGER AS v_const
            FROM range(50000) t(i)
            """,
            device=device,
        )
        const_queries = [
            "SELECT COUNT(*), COUNT(DISTINCT k_const), COUNT(DISTINCT s_const), SUM(v_const), MIN(k_const), MAX(k_const) FROM t_const",
            "SELECT k_const, COUNT(*) AS c, SUM(v_const) FROM t_const GROUP BY k_const ORDER BY c DESC LIMIT 5",
            "SELECT s_const, COUNT(*) AS c FROM t_const GROUP BY s_const ORDER BY c DESC LIMIT 5",
            "SELECT COUNT(*) FROM t_const WHERE k_const = 987654321",
            "SELECT COUNT(*) FROM t_const WHERE k_const <> 987654321",
        ]
        oracle_const = duckdb.connect(
            str(ref_const), read_only=True, config={"threads": str(CHAOS_DUCKDB_THREADS)}
        )
        try:
            with tqex.connect(
                str(shell_const),
                mode="tqex-gpu",
                device=device,
                read_only=True,
                cpu_threads=CHAOS_DUCKDB_THREADS,
            ) as gpu:
                gpu.execute("SET tqex_execution_cache=false")
                for idx, sql in enumerate(const_queries):
                    exp = oracle_const.execute(sql).fetchall()
                    got = gpu.execute(sql).fetchall()
                    _assert_oracle_parity(got, exp, ordered=True, label=f"const_{idx}")
                    _verify_status_and_storage_stats(gpu, label=f"const_{idx}")
        finally:
            oracle_const.close()

        # --- Sub-case D: 100% unique (NDV == N = 100,000) + Extreme 90/10 Zipf skew ---
        ref_card, shell_card, _ = _build_companion_tzdb(
            tmp_path / "uniq_zipf",
            "t_card",
            """
            CREATE TABLE t_card AS
            SELECT
                CAST(i AS BIGINT) AS k_uniq,
                'u_key_' || printf('%06d', i) AS s_uniq,
                CASE WHEN i < 90000 THEN 42::BIGINT ELSE CAST(1000000 + i AS BIGINT) END AS zipf_k,
                CASE WHEN i < 90000 THEN 'hot_whale_key' ELSE 'tail_' || printf('%06d', i) END AS zipf_s,
                CAST((i % 100) + 1 AS INTEGER) AS metric
            FROM range(100000) t(i)
            """,
            device=device,
        )
        card_queries = [
            "SELECT COUNT(DISTINCT k_uniq), COUNT(DISTINCT s_uniq), COUNT(DISTINCT zipf_k), COUNT(DISTINCT zipf_s) FROM t_card",
            "SELECT k_uniq, COUNT(*) AS c, SUM(metric) FROM t_card GROUP BY k_uniq ORDER BY k_uniq DESC LIMIT 20",
            "SELECT s_uniq, COUNT(*) AS c FROM t_card GROUP BY s_uniq ORDER BY s_uniq ASC LIMIT 20",
            "SELECT k_uniq, COUNT(*) AS c FROM t_card GROUP BY k_uniq HAVING COUNT(*) = 1 ORDER BY k_uniq ASC LIMIT 15",
            "SELECT zipf_k, COUNT(*) AS c, SUM(metric) FROM t_card GROUP BY zipf_k ORDER BY c DESC, zipf_k ASC LIMIT 15",
            "SELECT zipf_k, COUNT(*) AS c FROM t_card GROUP BY zipf_k ORDER BY c ASC, zipf_k ASC LIMIT 15",
            "SELECT zipf_s, COUNT(*) AS c FROM t_card GROUP BY zipf_s ORDER BY c DESC, zipf_s ASC LIMIT 15",
        ]
        oracle_card = duckdb.connect(
            str(ref_card), read_only=True, config={"threads": str(CHAOS_DUCKDB_THREADS)}
        )
        try:
            with tqex.connect(
                str(shell_card),
                mode="tqex-gpu",
                device=device,
                read_only=True,
                cpu_threads=CHAOS_DUCKDB_THREADS,
            ) as gpu:
                gpu.execute("SET tqex_execution_cache=false")
                for idx, sql in enumerate(card_queries):
                    exp = oracle_card.execute(sql).fetchall()
                    got = gpu.execute(sql).fetchall()
                    _assert_oracle_parity(got, exp, ordered=True, label=f"card_{idx}")
                    _verify_status_and_storage_stats(gpu, label=f"card_{idx}")
        finally:
            oracle_card.close()

        # --- Sub-case E: NULL regimes (100% NULL, 99.9% NULL + 1 non-NULL, 50% alternating NULL) ---
        ref_nulls, shell_nulls, _ = _build_companion_tzdb(
            tmp_path / "null_regimes",
            "t_nulls",
            """
            CREATE TABLE t_nulls AS
            SELECT
                CAST(i AS BIGINT) AS id,
                CAST(NULL AS BIGINT) AS all_null_i64,
                CAST(NULL AS VARCHAR) AS all_null_str,
                CASE WHEN i = 33333 THEN 999999::BIGINT ELSE NULL END AS one_nonnull_i64,
                CASE WHEN i = 33333 THEN 'lone_survivor' ELSE NULL END AS one_nonnull_str,
                CASE WHEN i % 2 = 0 THEN NULL ELSE CAST(i % 17 AS BIGINT) END AS alt_null_i64,
                CASE WHEN i % 2 = 0 THEN NULL ELSE 'alt_' || CAST(i % 13 AS VARCHAR) END AS alt_null_str
            FROM range(60000) t(i)
            """,
            device=device,
        )
        null_queries = [
            "SELECT COUNT(*), COUNT(all_null_i64), SUM(all_null_i64), MIN(all_null_i64), MAX(all_null_i64), COUNT(DISTINCT all_null_i64) FROM t_nulls",
            "SELECT COUNT(*), COUNT(all_null_str), MIN(all_null_str), MAX(all_null_str), COUNT(DISTINCT all_null_str) FROM t_nulls",
            "SELECT COUNT(*), COUNT(one_nonnull_i64), SUM(one_nonnull_i64), MIN(one_nonnull_i64), MAX(one_nonnull_i64), COUNT(DISTINCT one_nonnull_i64) FROM t_nulls",
            "SELECT COUNT(*), COUNT(one_nonnull_str), MIN(one_nonnull_str), MAX(one_nonnull_str), COUNT(DISTINCT one_nonnull_str) FROM t_nulls",
            "SELECT all_null_i64, COUNT(*) AS c FROM t_nulls GROUP BY all_null_i64",
            "SELECT one_nonnull_i64, COUNT(*) AS c FROM t_nulls GROUP BY one_nonnull_i64 ORDER BY c DESC, one_nonnull_i64 ASC NULLS FIRST",
            "SELECT one_nonnull_str, COUNT(*) AS c FROM t_nulls GROUP BY one_nonnull_str ORDER BY c DESC, one_nonnull_str ASC NULLS FIRST",
            "SELECT alt_null_i64, COUNT(*) AS c, SUM(id) FROM t_nulls GROUP BY alt_null_i64 ORDER BY alt_null_i64 ASC NULLS FIRST",
            "SELECT alt_null_str, COUNT(*) AS c FROM t_nulls GROUP BY alt_null_str ORDER BY c DESC, alt_null_str ASC NULLS FIRST LIMIT 20",
            "SELECT COUNT(*) FROM t_nulls WHERE one_nonnull_i64 IS NULL",
            "SELECT COUNT(*) FROM t_nulls WHERE one_nonnull_i64 IS NOT NULL",
            "SELECT COUNT(*) FROM t_nulls WHERE all_null_str LIKE '%x%'",
            "SELECT id, one_nonnull_i64 FROM t_nulls ORDER BY one_nonnull_i64 ASC NULLS FIRST, id ASC LIMIT 10",
            "SELECT id, one_nonnull_i64 FROM t_nulls ORDER BY one_nonnull_i64 DESC NULLS LAST, id ASC LIMIT 10",
        ]
        oracle_nulls = duckdb.connect(
            str(ref_nulls), read_only=True, config={"threads": str(CHAOS_DUCKDB_THREADS)}
        )
        try:
            with tqex.connect(
                str(shell_nulls),
                mode="tqex-gpu",
                device=device,
                read_only=True,
                cpu_threads=CHAOS_DUCKDB_THREADS,
            ) as gpu:
                gpu.execute("SET tqex_execution_cache=false")
                for idx, sql in enumerate(null_queries):
                    exp = oracle_nulls.execute(sql).fetchall()
                    got = gpu.execute(sql).fetchall()
                    _assert_oracle_parity(got, exp, ordered=True, label=f"nulls_{idx}")
                    _verify_status_and_storage_stats(gpu, label=f"nulls_{idx}")
        finally:
            oracle_nulls.close()

    def test_pathological_varchars_long_prefix_utf8_and_metachars(self, tmp_path: Path) -> None:
        device = _require_gpu_device()
        case_dir = tmp_path / "pillar2_varchars"

        # 65,536 rows exercising:
        # - empty strings "" vs SQL NULL
        # - 1-char strings including LIKE wildcards '%' and '_'
        # - >2 KB long strings (~2,500 bytes) with distinct suffix tokens past byte 2400
        # - 120-byte long-common-prefix strings differing ONLY after byte 120 (breaks 8B/64B prefix hashing!)
        # - multi-byte UTF-8 (Chinese, emoji, accents where LENGTH != STRLEN)
        # - regex & LIKE metacharacters: .*+?[]()^$\_%
        create_sql = r"""
            CREATE TABLE chaos_strings AS
            SELECT
                CAST(i AS BIGINT) AS id,
                CAST(i % 16 AS INTEGER) AS grp_id,
                CASE (i % 7)
                    WHEN 0 THEN NULL
                    WHEN 1 THEN ''
                    WHEN 2 THEN 'a'
                    WHEN 3 THEN 'Z'
                    WHEN 4 THEN '%'
                    WHEN 5 THEN '_'
                    ELSE '0'
                END AS tiny_or_null,
                repeat('A', 120) || printf('%06d', i % 500) AS lcp_str,
                repeat('X', 2400) || '_tail_tok_' || CAST(i % 32 AS VARCHAR)
                    || CASE WHEN i % 47 = 0 THEN '_needle_end' ELSE '_plain_end' END AS long_str,
                CASE (i % 6)
                    WHEN 0 THEN NULL
                    WHEN 1 THEN ''
                    WHEN 2 THEN '数据引擎测试_' || CAST(i % 40 AS VARCHAR)
                    WHEN 3 THEN '🚀🔥⚡_emoji_' || CAST(i % 40 AS VARCHAR)
                    WHEN 4 THEN 'café_naïve_über_' || CAST(i % 40 AS VARCHAR)
                    ELSE 'mix_东京_🎯_λ_' || CAST(i % 40 AS VARCHAR)
                END AS utf8_str,
                CASE (i % 5)
                    WHEN 0 THEN 'val.*+?[]()^$\_%_' || CAST(i % 20 AS VARCHAR)
                    WHEN 1 THEN '100%_match[a-z](1)+$'
                    WHEN 2 THEN 'path\to\file_100%_ok'
                    WHEN 3 THEN '^start.(mid)?[0-9]+$'
                    ELSE 'plain_tok_' || CAST(i % 20 AS VARCHAR)
                END AS meta_str
            FROM range(65536) t(i)
        """
        ref_db, shell_db, _ = _build_companion_tzdb(
            case_dir, "chaos_strings", create_sql, device=device, outer_codec="auto"
        )

        queries = [
            # Strict NULL vs '' vs 1-char wildcard distinction
            "SELECT tiny_or_null, COUNT(*) AS c FROM chaos_strings GROUP BY tiny_or_null ORDER BY tiny_or_null ASC NULLS FIRST",
            "SELECT COUNT(*), COUNT(tiny_or_null), SUM(CASE WHEN tiny_or_null = '' THEN 1 ELSE 0 END) FROM chaos_strings",
            # Long-common-prefix (>120 identical leading bytes): GROUP BY, DISTINCT, MIN/MAX, ORDER BY
            "SELECT COUNT(DISTINCT lcp_str), MIN(lcp_str), MAX(lcp_str) FROM chaos_strings",
            "SELECT lcp_str, COUNT(*) AS c FROM chaos_strings GROUP BY lcp_str ORDER BY c DESC, lcp_str ASC LIMIT 20",
            "SELECT lcp_str, COUNT(*) AS c FROM chaos_strings GROUP BY lcp_str ORDER BY lcp_str DESC LIMIT 20",
            "SELECT id, lcp_str FROM chaos_strings WHERE lcp_str LIKE '%000499' ORDER BY id ASC LIMIT 10",
            # >2 KB long strings: GROUP BY, DISTINCT, and LIKE needle past byte 2400
            "SELECT COUNT(*) FROM chaos_strings WHERE long_str LIKE '%_needle_end%'",
            "SELECT COUNT(DISTINCT long_str), MIN(STRLEN(long_str)), MAX(STRLEN(long_str)) FROM chaos_strings",
            "SELECT long_str, COUNT(*) AS c FROM chaos_strings GROUP BY long_str ORDER BY c DESC, long_str ASC LIMIT 10",
            # Non-ASCII UTF-8: byte STRLEN vs codepoint LENGTH, GROUP BY, LIKE
            "SELECT grp_id, AVG(LENGTH(utf8_str)) AS avg_cp, AVG(STRLEN(utf8_str)) AS avg_bytes, COUNT(utf8_str) AS c "
            "FROM chaos_strings WHERE utf8_str IS NOT NULL AND utf8_str <> '' GROUP BY grp_id ORDER BY grp_id ASC",
            "SELECT utf8_str, COUNT(*) AS c FROM chaos_strings GROUP BY utf8_str ORDER BY c DESC, utf8_str ASC NULLS FIRST LIMIT 15",
            "SELECT COUNT(*) FROM chaos_strings WHERE utf8_str LIKE '%🚀🔥%' OR utf8_str LIKE '%引擎%'",
            # Regex & LIKE metacharacters
            "SELECT meta_str, COUNT(*) AS c FROM chaos_strings GROUP BY meta_str ORDER BY c DESC, meta_str ASC LIMIT 15",
            "SELECT COUNT(*) FROM chaos_strings WHERE meta_str LIKE '%[a-z]%'",
            "SELECT COUNT(*) FROM chaos_strings WHERE meta_str LIKE '%(1)+$%'",
            r"SELECT COUNT(*) FROM chaos_strings WHERE meta_str LIKE '%100\%%' ESCAPE '\'",
            r"SELECT COUNT(*) FROM chaos_strings WHERE REGEXP_MATCHES(meta_str, '\[a-z\]\(1\)\+\$')",
        ]

        oracle = duckdb.connect(
            str(ref_db), read_only=True, config={"threads": str(CHAOS_DUCKDB_THREADS)}
        )
        try:
            expected_map = {sql: oracle.execute(sql).fetchall() for sql in queries}
        finally:
            oracle.close()

        with tqex.connect(
            str(shell_db),
            mode="tqex-gpu",
            device=device,
            read_only=True,
            cpu_threads=CHAOS_DUCKDB_THREADS,
        ) as gpu:
            gpu.execute("SET tqex_execution_cache=false")
            gpu_hits = 0
            for idx, sql in enumerate(queries):
                got = gpu.execute(sql).fetchall()
                _assert_oracle_parity(got, expected_map[sql], ordered=True, label=f"vchar_{idx}")
                st, _ = _verify_status_and_storage_stats(gpu, label=f"vchar_{idx}")
                if st["selected_engine"] == "tqex":
                    gpu_hits += 1
            assert gpu_hits >= 10, f"Expected GPU execution across pathological VARCHAR queries, got {gpu_hits}"

    def test_mixed_encoding_heterogeneous_row_groups_tzdb(self, tmp_path: Path) -> None:
        device = _require_gpu_device()
        case_dir = tmp_path / "pillar2_mixed_rg"

        # 5 consecutive guaranteed distinct stripes/RGs (65,536 rows each = 327,680 total):
        #   RG0: 100% constant
        #   RG1: 100% NULL
        #   RG2: High-NDV unique keys & unique strings
        #   RG3: Wide INT64_MIN..INT64_MAX boundaries + 128B long-common-prefix strings
        #   RG4: Long >2.2 KB strings + UTF-8 + RLE integer runs
        schema_sql = "rg_id INTEGER NOT NULL, row_id BIGINT NOT NULL, k_int BIGINT, k_str VARCHAR, v_num INTEGER"
        batches = [
            # RG0: constant
            """
            SELECT
                0::INTEGER AS rg_id,
                CAST(i AS BIGINT) AS row_id,
                42::BIGINT AS k_int,
                'const_rg0'::VARCHAR AS k_str,
                100::INTEGER AS v_num
            FROM range(65536) t(i)
            """,
            # RG1: all-NULL
            """
            SELECT
                1::INTEGER AS rg_id,
                CAST(65536 + i AS BIGINT) AS row_id,
                CAST(NULL AS BIGINT) AS k_int,
                CAST(NULL AS VARCHAR) AS k_str,
                CAST(NULL AS INTEGER) AS v_num
            FROM range(65536) t(i)
            """,
            # RG2: high-NDV unique
            """
            SELECT
                2::INTEGER AS rg_id,
                CAST(131072 + i AS BIGINT) AS row_id,
                CAST(1000000 + i AS BIGINT) AS k_int,
                'uniq_rg2_' || printf('%06d', i) AS k_str,
                CAST((i * 31) % 997 AS INTEGER) AS v_num
            FROM range(65536) t(i)
            """,
            # RG3: wide INT64_MIN..INT64_MAX range + long-common-prefix strings
            """
            SELECT
                3::INTEGER AS rg_id,
                CAST(196608 + i AS BIGINT) AS row_id,
                CASE (i % 6)
                    WHEN 0 THEN (-9223372036854775807::BIGINT - 1::BIGINT)
                    WHEN 1 THEN 9223372036854775807::BIGINT
                    WHEN 2 THEN (-9223372036854775807::BIGINT)
                    WHEN 3 THEN 9223372036854775806::BIGINT
                    WHEN 4 THEN 0::BIGINT
                    ELSE -1::BIGINT
                END AS k_int,
                repeat('P', 128) || printf('%04d', i % 64) AS k_str,
                CAST((i % 201) - 100 AS INTEGER) AS v_num
            FROM range(65536) t(i)
            """,
            # RG4: long strings (>2.2 KB) + UTF-8 + RLE integer runs
            """
            SELECT
                4::INTEGER AS rg_id,
                CAST(262144 + i AS BIGINT) AS row_id,
                CAST((i // 512) - 50 AS BIGINT) AS k_int,
                repeat('L', 2200) || '_utf8_测试_' || CAST(i % 16 AS VARCHAR)
                    || CASE WHEN i % 29 = 0 THEN '_tail_rg4' ELSE '_end' END AS k_str,
                CAST((i // 512) AS INTEGER) AS v_num
            FROM range(65536) t(i)
            """,
        ]

        ref_db, shell_db, tzdb_path = _build_multi_rg_companion_tzdb(
            case_dir,
            "mixed_rg",
            schema_sql,
            batches,
            device=device,
            outer_codec="auto",
        )

        info_con = tqex.connect(str(ref_db), mode="duckdb", cpu_threads=CHAOS_DUCKDB_THREADS)
        try:
            num_rgs = int(
                info_con.execute(
                    "SELECT num_rgs FROM tqex_tzdb_info(?)", [str(tzdb_path)]
                ).fetchone()[0]
            )
            assert num_rgs >= 5, f"Expected >= 5 distinct RGs, got {num_rgs}"
        finally:
            info_con.close()

        queries = [
            "SELECT COUNT(*), COUNT(k_int), COUNT(k_str), COUNT(v_num), SUM(v_num), MIN(k_int), MAX(k_int) FROM mixed_rg",
            "SELECT COUNT(DISTINCT k_int), COUNT(DISTINCT k_str) FROM mixed_rg",
            "SELECT rg_id, COUNT(*) AS c, COUNT(k_int) AS non_null_k, SUM(v_num) AS s FROM mixed_rg GROUP BY rg_id ORDER BY rg_id ASC",
            "SELECT k_int, COUNT(*) AS c FROM mixed_rg GROUP BY k_int ORDER BY c DESC, k_int ASC NULLS FIRST LIMIT 15",
            "SELECT k_str, COUNT(*) AS c FROM mixed_rg GROUP BY k_str ORDER BY c DESC, k_str ASC NULLS FIRST LIMIT 15",
            "SELECT COUNT(*), COUNT(k_int), COUNT(k_str) FROM mixed_rg WHERE rg_id = 1",
            "SELECT rg_id, MIN(k_int), MAX(k_int), COUNT(*) FROM mixed_rg WHERE rg_id IN (0, 3) GROUP BY rg_id ORDER BY rg_id ASC",
            "SELECT COUNT(*) FROM mixed_rg WHERE k_str LIKE '%_tail_rg4%'",
            "SELECT rg_id, k_int, row_id FROM mixed_rg WHERE k_int IS NOT NULL ORDER BY k_int ASC, row_id ASC LIMIT 12",
            "SELECT rg_id, k_int, row_id FROM mixed_rg WHERE k_int IS NOT NULL ORDER BY k_int DESC, row_id ASC LIMIT 12",
            "SELECT rg_id, row_id, k_str FROM mixed_rg WHERE k_str IS NOT NULL AND rg_id = 4 ORDER BY row_id ASC LIMIT 8",
        ]

        oracle = duckdb.connect(
            str(ref_db), read_only=True, config={"threads": str(CHAOS_DUCKDB_THREADS)}
        )
        try:
            expected_map = {sql: oracle.execute(sql).fetchall() for sql in queries}
        finally:
            oracle.close()

        with tqex.connect(
            str(shell_db),
            mode="tqex-gpu",
            device=device,
            read_only=True,
            cpu_threads=CHAOS_DUCKDB_THREADS,
        ) as gpu:
            gpu.execute("SET tqex_execution_cache=false")
            for idx, sql in enumerate(queries):
                got = gpu.execute(sql).fetchall()
                _assert_oracle_parity(got, expected_map[sql], ordered=True, label=f"mixed_rg_{idx}")
                _verify_status_and_storage_stats(gpu, label=f"mixed_rg_{idx}")


# =============================================================================
# Pillar 3: 6-Thread Concurrency, Interleaved Fallbacks, and Jitter Storm
# =============================================================================


class TestChaosConcurrencyAndInterleaving:
    """Expose races in GpuColumnStore, stream pool, ephemeral dict buffers, and stats."""

    def test_six_thread_chaos_interleaving_gpu_and_fallback(self, tmp_path: Path) -> None:
        device = _require_gpu_device()
        case_dir = tmp_path / "pillar3_concurrency"

        create_sql = """
            CREATE TABLE chaos_conc AS
            SELECT
                CAST(i AS BIGINT) AS id,
                CAST(i % 32 AS INTEGER) AS grp_id,
                CAST(i % 13 AS SMALLINT) AS sub_id,
                CAST((i * 2654435761) % 40000 AS BIGINT) AS acct_tok,
                CAST(1700000000 + ((i * 997) % 80000) AS BIGINT) AS ts_val,
                CAST(((i % 503) - 250) AS INTEGER) AS val_num,
                CASE
                    WHEN i % 19 = 0 THEN NULL
                    WHEN i % 11 = 0 THEN ''
                    ELSE 'cat_' || CAST(i % 50 AS VARCHAR)
                END AS cat_str,
                'https://node' || CAST(i % 24 AS VARCHAR) || '.cluster.local/p/'
                    || CAST(i % 2500 AS VARCHAR)
                    || CASE WHEN i % 29 = 0 THEN '?mark=needle' ELSE '?mark=other' END AS endpoint
            FROM range(240000) t(i)
        """
        ref_db, shell_db, _ = _build_companion_tzdb(
            case_dir, "chaos_conc", create_sql, device=device, outer_codec="lz4"
        )

        # 9 GPU-native queries + 3 intentional DuckDB fallback queries (MAP, STRUCT/LIST, window frame)
        query_pool: list[tuple[str, str]] = [
            ("gpu_ungrp", "SELECT COUNT(*), SUM(val_num), MIN(ts_val), MAX(ts_val) FROM chaos_conc"),
            (
                "gpu_grp_single",
                "SELECT grp_id, COUNT(*) AS c, SUM(val_num) AS s FROM chaos_conc "
                "GROUP BY grp_id ORDER BY c DESC, grp_id ASC LIMIT 10",
            ),
            (
                "gpu_grp_multi",
                "SELECT grp_id, sub_id, COUNT(*) AS c, AVG(val_num) AS a FROM chaos_conc "
                "GROUP BY grp_id, sub_id ORDER BY c DESC, grp_id ASC, sub_id ASC LIMIT 12",
            ),
            ("gpu_distinct", "SELECT COUNT(DISTINCT acct_tok), COUNT(DISTINCT cat_str) FROM chaos_conc"),
            (
                "gpu_str_distinct",
                "SELECT cat_str, COUNT(DISTINCT acct_tok) AS u FROM chaos_conc "
                "WHERE cat_str IS NOT NULL AND cat_str <> '' "
                "GROUP BY cat_str ORDER BY u DESC, cat_str ASC LIMIT 10",
            ),
            ("gpu_like", "SELECT COUNT(*) FROM chaos_conc WHERE endpoint LIKE '%mark=needle%'"),
            (
                "gpu_regex_host",
                r"SELECT REGEXP_REPLACE(endpoint, '^https?://([^/]+)/.*$', '\1') AS host_k, "
                "COUNT(*) AS c, AVG(STRLEN(endpoint)) AS avg_len FROM chaos_conc "
                "GROUP BY host_k ORDER BY c DESC, host_k ASC LIMIT 10",
            ),
            (
                "gpu_topk_filtered",
                "SELECT id, grp_id, ts_val, endpoint FROM chaos_conc "
                "WHERE endpoint LIKE '%mark=needle%' ORDER BY ts_val ASC, id ASC LIMIT 10",
            ),
            ("gpu_point_lookup", "SELECT * FROM chaos_conc WHERE id = 123456"),
            # Intentional DuckDB fallback queries interleaved with GPU queries:
            (
                "fb_map",
                "SELECT grp_id, MAP {'cnt': COUNT(*), 'mx': MAX(val_num)} AS m "
                "FROM chaos_conc WHERE id < 5000 GROUP BY grp_id ORDER BY grp_id ASC LIMIT 10",
            ),
            (
                "fb_struct_list",
                "SELECT grp_id, {'n': COUNT(*), 'vals': LIST(val_num ORDER BY id)[:3]} AS st "
                "FROM chaos_conc WHERE id < 2000 GROUP BY grp_id ORDER BY grp_id ASC LIMIT 10",
            ),
            (
                "fb_window_frame",
                "SELECT id, grp_id, SUM(val_num) OVER ("
                "PARTITION BY grp_id ORDER BY id ROWS BETWEEN 2 PRECEDING AND 2 FOLLOWING"
                ") AS win_sum FROM chaos_conc WHERE id < 300 ORDER BY id ASC LIMIT 15",
            ),
        ]

        oracle = duckdb.connect(
            str(ref_db), read_only=True, config={"threads": str(CHAOS_DUCKDB_THREADS)}
        )
        try:
            expected_map = {name: oracle.execute(sql).fetchall() for name, sql in query_pool}
        finally:
            oracle.close()

        # Clear GPU store right before barrier so all 6 threads race cold uploads simultaneously!
        _clear_gpu_column_store()

        num_workers = 6
        queries_per_worker = 16
        start_barrier = threading.Barrier(num_workers)

        with tqex.connect(
            str(shell_db),
            mode="auto",
            device=device,
            read_only=True,
            cpu_threads=CHAOS_DUCKDB_THREADS,
        ) as shared_conn:
            def _worker(tid: int) -> int:
                rng = random.Random(CHAOS_SEED + tid * 997)
                cur = shared_conn.cursor()
                try:
                    cur.execute("SET tqex_execution_mode='auto'")
                    cur.execute(f"SET tqex_device='{device}'")
                    cur.execute("SET tqex_execution_cache=false")

                    # Synchronize cold burst across all 6 threads.
                    start_barrier.wait(timeout=30.0)

                    executed = 0
                    for step in range(queries_per_worker):
                        if step % 3 == 0:
                            q_name, sql = query_pool[(tid + step) % len(query_pool)]
                        else:
                            q_name, sql = rng.choice(query_pool)

                        got = cur.execute(sql).fetchall()
                        _assert_oracle_parity(
                            got,
                            expected_map[q_name],
                            ordered=True,
                            label=f"worker={tid} step={step} q={q_name}",
                        )
                        executed += 1

                        # Interleave storage_stats() probes and tiny random jitter to expose races.
                        if step % 4 == 1:
                            s_cur = cur.execute("SELECT * FROM tqex_storage_stats()")
                            s_row = s_cur.fetchone()
                            assert s_row is not None and len(s_row) == len(STORAGE_STATS_COLUMNS)
                        jitter_s = rng.uniform(0.0, 0.004)
                        if jitter_s > 0.0005:
                            time.sleep(jitter_s)
                    return executed
                finally:
                    cur.close()

            with ThreadPoolExecutor(max_workers=num_workers) as pool:
                futs = [pool.submit(_worker, tid) for tid in range(num_workers)]
                completed = [fut.result(timeout=90.0) for fut in futs]

            assert sum(completed) == num_workers * queries_per_worker

            # Post-storm health check: shared store and fresh strict GPU canary stay 100% healthy.
            post_stats = _fetch_storage_stats(shared_conn)
            assert int(post_stats["resident_bytes"]) > 0

        with tqex.connect(
            str(shell_db),
            mode="tqex-gpu",
            device=device,
            read_only=True,
            require_native=True,
            cpu_threads=CHAOS_DUCKDB_THREADS,
        ) as verify_gpu:
            verify_gpu.execute("SET tqex_execution_cache=false")
            canary_name, canary_sql = query_pool[1]
            got_canary = verify_gpu.execute(canary_sql).fetchall()
            _assert_oracle_parity(
                got_canary, expected_map[canary_name], ordered=True, label="post_concurrency_canary"
            )
            st, _ = _verify_status_and_storage_stats(verify_gpu, label="post_concurrency_canary")
            assert st["selected_engine"] == "tqex", st
            assert st["cpu_fallback_executions"] == 0, st


# =============================================================================
# Pillar 4: Fault Injection, Boundary SQL, and Non-Poisonous GPU Recovery
# =============================================================================


class TestChaosFaultInjectionAndRecovery:
    """Deliberately trigger error/edge paths and prove GPU context is NEVER poisoned."""

    @staticmethod
    def _build_fault_table(tmp_path: Path, name: str, device: str) -> tuple[Path, Path]:
        create_sql = """
            CREATE TABLE chaos_fault AS
            SELECT
                CAST(i AS BIGINT) AS id,
                CAST(i % 20 AS INTEGER) AS grp_id,
                CAST(i % 4 AS INTEGER) AS tie_k1,
                CAST((i // 4) % 5 AS INTEGER) AS tie_k2,
                CAST((i % 100) - 50 AS BIGINT) AS val_num,
                CAST(i % 7 AS INTEGER) AS denom,
                CAST(i % 2 AS TINYINT) AS small_flag,
                CASE
                    WHEN i % 15 = 0 THEN NULL
                    WHEN i % 5 = 0 THEN '42'
                    ELSE 'item_' || CAST(i % 80 AS VARCHAR)
                END AS txt
            FROM range(80000) t(i)
        """
        ref_db, shell_db, _ = _build_companion_tzdb(
            tmp_path / name, "chaos_fault", create_sql, device=device, outer_codec="lz4"
        )
        return ref_db, shell_db

    @staticmethod
    def _assert_gpu_canary_healthy(
        conn: Any,
        canary_sql: str,
        canary_expected: list[tuple[Any, ...]],
        *,
        label: str,
        check_fresh_db: Path | None = None,
        device: str | None = None,
    ) -> None:
        before_st = conn.status()
        before_fb = int(before_st["cpu_fallback_executions"])
        got = conn.execute(canary_sql).fetchall()
        _assert_oracle_parity(got, canary_expected, ordered=True, label=f"canary_after_{label}")
        st, _ = _verify_status_and_storage_stats(conn, label=f"canary_after_{label}")
        assert st["selected_engine"] == "tqex", (
            f"[canary_after_{label}] expected selected_engine='tqex', got {st['selected_engine']!r}"
        )
        assert int(st["cpu_fallback_executions"]) == before_fb, (
            f"[canary_after_{label}] canary incurred CPU fallback! before={before_fb} after={st['cpu_fallback_executions']}"
        )
        assert int(st["native_physical_children"]) == 0, st
        assert st["last_native_error"] == "", (
            f"[canary_after_{label}] stale last_native_error: {st['last_native_error']!r}"
        )

        if check_fresh_db is not None and device is not None:
            with tqex.connect(
                str(check_fresh_db),
                mode="tqex-gpu",
                device=device,
                read_only=True,
                require_native=True,
                cpu_threads=CHAOS_DUCKDB_THREADS,
            ) as fresh:
                fresh.execute("SET tqex_execution_cache=false")
                got_fresh = fresh.execute(canary_sql).fetchall()
                _assert_oracle_parity(
                    got_fresh, canary_expected, ordered=True, label=f"fresh_canary_after_{label}"
                )
                fst, _ = _verify_status_and_storage_stats(
                    fresh, label=f"fresh_canary_after_{label}"
                )
                assert fst["selected_engine"] == "tqex", fst
                assert int(fst["cpu_fallback_executions"]) == 0, fst

    def test_unsupported_nested_types_and_invalid_regex_recovery(self, tmp_path: Path) -> None:
        device = _require_gpu_device()
        ref_db, shell_db = self._build_fault_table(tmp_path, "fault_nested_regex", device)

        canary_sql = (
            "SELECT grp_id, COUNT(*) AS c, SUM(val_num) AS s FROM chaos_fault "
            "GROUP BY grp_id ORDER BY c DESC, grp_id ASC LIMIT 5"
        )
        nested_queries = [
            (
                "map_scan",
                "SELECT MAP {'a': id, 'b': grp_id} FROM chaos_fault WHERE id < 3 ORDER BY id ASC",
            ),
            (
                "struct_agg",
                "SELECT grp_id, {'k': grp_id, 'cnt': COUNT(*)} AS rec FROM chaos_fault "
                "GROUP BY grp_id ORDER BY grp_id ASC LIMIT 5",
            ),
            (
                "list_agg",
                "SELECT LIST(val_num ORDER BY id)[:5] FROM chaos_fault WHERE id < 50",
            ),
        ]
        invalid_regex_queries = [
            ("regex_unclosed", "SELECT COUNT(*) FROM chaos_fault WHERE REGEXP_MATCHES(txt, '[unclosed(')"),
            ("regex_bad_group", r"SELECT REGEXP_REPLACE(txt, '(?P<bad', '\1') FROM chaos_fault LIMIT 5"),
            ("regex_bad_quant", "SELECT COUNT(*) FROM chaos_fault WHERE REGEXP_MATCHES(txt, '*bad_quant')"),
        ]

        oracle = duckdb.connect(
            str(ref_db), read_only=True, config={"threads": str(CHAOS_DUCKDB_THREADS)}
        )
        try:
            canary_expected = oracle.execute(canary_sql).fetchall()
            nested_expected = {name: oracle.execute(sql).fetchall() for name, sql in nested_queries}
        finally:
            oracle.close()

        # 1. Nested types in mode="auto" (clean fallback) + immediate GPU canary recovery.
        with tqex.connect(
            str(shell_db),
            mode="auto",
            device=device,
            read_only=True,
            cpu_threads=CHAOS_DUCKDB_THREADS,
        ) as auto_con:
            auto_con.execute("SET tqex_execution_cache=false")
            for name, sql in nested_queries:
                got = auto_con.execute(sql).fetchall()
                _assert_oracle_parity(got, nested_expected[name], ordered=True, label=f"auto_{name}")
                self._assert_gpu_canary_healthy(
                    auto_con,
                    canary_sql,
                    canary_expected,
                    label=f"auto_{name}",
                    check_fresh_db=shell_db,
                    device=device,
                )

        # 2. Nested types under strict require_native=True (fail-closed) + invalid regex errors
        #    followed immediately by clean GPU canary execution on the SAME connection!
        with tqex.connect(
            str(shell_db),
            mode="tqex-gpu",
            device=device,
            read_only=True,
            require_native=True,
            cpu_threads=CHAOS_DUCKDB_THREADS,
        ) as strict_con:
            strict_con.execute("SET tqex_execution_cache=false")
            for name, sql in nested_queries:
                with pytest.raises(duckdb.Error):
                    strict_con.execute(sql).fetchall()
                self._assert_gpu_canary_healthy(
                    strict_con,
                    canary_sql,
                    canary_expected,
                    label=f"strict_{name}",
                    check_fresh_db=shell_db,
                    device=device,
                )

            for name, sql in invalid_regex_queries:
                with pytest.raises(duckdb.Error):
                    strict_con.execute(sql).fetchall()
                self._assert_gpu_canary_healthy(
                    strict_con,
                    canary_sql,
                    canary_expected,
                    label=name,
                    check_fresh_db=shell_db,
                    device=device,
                )

    def test_forced_physical_variant_faults_and_gpu_recovery(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        device = _require_gpu_device()
        monkeypatch.delenv("TQEX_FORCE_PHYSICAL_VARIANT", raising=False)
        ref_db, shell_db = self._build_fault_table(tmp_path, "fault_variants", device)

        canary_sql = (
            "SELECT grp_id, COUNT(*) AS c, SUM(val_num) AS s FROM chaos_fault "
            "GROUP BY grp_id ORDER BY c DESC, grp_id ASC LIMIT 5"
        )
        oracle = duckdb.connect(
            str(ref_db), read_only=True, config={"threads": str(CHAOS_DUCKDB_THREADS)}
        )
        try:
            canary_expected = oracle.execute(canary_sql).fetchall()
        finally:
            oracle.close()

        with tqex.connect(
            str(shell_db),
            mode="tqex-gpu",
            device=device,
            read_only=True,
            require_native=True,
            cpu_threads=CHAOS_DUCKDB_THREADS,
        ) as gpu:
            gpu.execute("SET tqex_execution_cache=false")

            # Fault A: UNKNOWN_PHYSICAL_VARIANT -> clean fail-closed error, then immediate recovery.
            monkeypatch.setenv("TQEX_FORCE_PHYSICAL_VARIANT", "chaos_nonexistent_variant_999")
            with pytest.raises(duckdb.Error, match="UNKNOWN_PHYSICAL_VARIANT"):
                gpu.execute("SELECT COUNT(*), SUM(val_num) FROM chaos_fault").fetchall()
            st_unk = gpu.status()
            assert st_unk["support_code"] == "UNSUPPORTED_OPERATION"
            assert "UNKNOWN_PHYSICAL_VARIANT" in st_unk["last_native_error"]

            monkeypatch.delenv("TQEX_FORCE_PHYSICAL_VARIANT", raising=False)
            self._assert_gpu_canary_healthy(
                gpu,
                canary_sql,
                canary_expected,
                label="unknown_physical_variant",
                check_fresh_db=shell_db,
                device=device,
            )

            # Fault B: INELIGIBLE_FORCED_VARIANT (join variant forced on non-join agg) -> recovery.
            monkeypatch.setenv("TQEX_FORCE_PHYSICAL_VARIANT", "join.j1_smem_broadcast")
            with pytest.raises(duckdb.Error, match="INELIGIBLE_FORCED_VARIANT"):
                gpu.execute("SELECT SUM(val_num) FROM chaos_fault").fetchall()
            st_inelig = gpu.status()
            assert st_inelig["support_code"] == "UNSUPPORTED_OPERATION"
            assert "INELIGIBLE_FORCED_VARIANT" in st_inelig["last_native_error"]

            monkeypatch.delenv("TQEX_FORCE_PHYSICAL_VARIANT", raising=False)
            self._assert_gpu_canary_healthy(
                gpu,
                canary_sql,
                canary_expected,
                label="ineligible_forced_variant",
                check_fresh_db=shell_db,
                device=device,
            )

        # Fault C: Unknown variant in mode="auto" falls back cleanly, then recovers on GPU.
        with tqex.connect(
            str(shell_db),
            mode="auto",
            device=device,
            read_only=True,
            require_native=False,
            cpu_threads=CHAOS_DUCKDB_THREADS,
        ) as auto_con:
            auto_con.execute("SET tqex_execution_cache=false")
            monkeypatch.setenv("TQEX_FORCE_PHYSICAL_VARIANT", "chaos_nonexistent_variant_999")
            got_fb = auto_con.execute(canary_sql).fetchall()
            _assert_oracle_parity(got_fb, canary_expected, ordered=True, label="auto_unk_variant")
            assert auto_con.status()["selected_engine"] == "duckdb"

            monkeypatch.delenv("TQEX_FORCE_PHYSICAL_VARIANT", raising=False)
            self._assert_gpu_canary_healthy(
                auto_con,
                canary_sql,
                canary_expected,
                label="auto_unknown_variant_recovery",
                check_fresh_db=shell_db,
                device=device,
            )

    def test_boundary_sql_and_tie_edge_cases_recovery(self, tmp_path: Path) -> None:
        device = _require_gpu_device()
        ref_db, shell_db = self._build_fault_table(tmp_path, "fault_boundary", device)

        canary_sql = (
            "SELECT grp_id, COUNT(*) AS c, SUM(val_num) AS s FROM chaos_fault "
            "GROUP BY grp_id ORDER BY c DESC, grp_id ASC LIMIT 5"
        )
        # Pure GPU boundary queries tested strictly in mode="tqex-gpu".
        gpu_boundary_queries: list[tuple[str, str, bool, tuple[int, ...] | None, str | None]] = [
            ("limit_zero_scan", "SELECT * FROM chaos_fault ORDER BY id ASC LIMIT 0", True, None, None),
            ("limit_zero_grp", "SELECT grp_id, COUNT(*) AS c FROM chaos_fault GROUP BY grp_id ORDER BY c DESC LIMIT 0", True, None, None),
            ("offset_huge_scan", "SELECT id, grp_id FROM chaos_fault ORDER BY id ASC LIMIT 10 OFFSET 9999999", True, None, None),
            ("offset_huge_grp", "SELECT grp_id, COUNT(*) AS c FROM chaos_fault GROUP BY grp_id ORDER BY c DESC LIMIT 10 OFFSET 9999999", True, None, None),
            ("where_unsat_scan", "SELECT COUNT(*), SUM(val_num) FROM chaos_fault WHERE val_num < -999999999", True, None, None),
            ("having_impossible", "SELECT grp_id, COUNT(*) AS c FROM chaos_fault GROUP BY grp_id HAVING COUNT(*) > 9999999", True, None, None),
            (
                "cast_small_flag_sum",
                "SELECT grp_id, SUM(CAST(small_flag AS BIGINT)) AS s FROM chaos_fault GROUP BY grp_id ORDER BY grp_id ASC",
                True,
                None,
                None,
            ),
            # Multi-key ties with identical sort keys (verified via tie-boundary oracle!)
            (
                "multikey_identical_ties_topk",
                "SELECT tie_k1, tie_k2, id, val_num FROM chaos_fault ORDER BY tie_k1 ASC, tie_k2 DESC LIMIT 15",
                True,
                (0, 1),
                "SELECT tie_k1, tie_k2, id, val_num FROM chaos_fault WHERE tie_k1 = 0 AND tie_k2 = 4",
            ),
            (
                "grouped_all_tied_counts",
                "SELECT grp_id, COUNT(*) AS c FROM chaos_fault GROUP BY grp_id ORDER BY c DESC LIMIT 5",
                True,
                (1,),
                "SELECT grp_id, COUNT(*) AS c FROM chaos_fault GROUP BY grp_id",
            ),
        ]
        # Edge SQL simplified by DuckDB's optimizer into constant/ambiguous provenance:
        # verify exact DuckDB Oracle parity under mode="auto" + immediate GPU canary recovery.
        auto_boundary_queries: list[tuple[str, str, bool, tuple[int, ...] | None, str | None]] = [
            ("where_1_eq_0_agg", "SELECT COUNT(*), SUM(val_num), MIN(val_num), MAX(val_num), COUNT(DISTINCT txt) FROM chaos_fault WHERE 1 = 0", True, None, None),
            ("where_1_eq_0_grp", "SELECT grp_id, COUNT(*) FROM chaos_fault WHERE 1 = 0 GROUP BY grp_id", True, None, None),
            (
                "div_nullif_zero",
                "SELECT COUNT(*), SUM(CASE WHEN denom = 0 THEN 1 ELSE 0 END) "
                "FROM chaos_fault WHERE (val_num / NULLIF(denom, 0)) > 1.0",
                True,
                None,
                None,
            ),
            (
                "try_cast_mixed",
                "SELECT COUNT(*), COUNT(TRY_CAST(txt AS BIGINT)), SUM(TRY_CAST(txt AS BIGINT)) FROM chaos_fault",
                True,
                None,
                None,
            ),
        ]
        all_boundary_queries = gpu_boundary_queries + auto_boundary_queries

        oracle = duckdb.connect(
            str(ref_db), read_only=True, config={"threads": str(CHAOS_DUCKDB_THREADS)}
        )
        try:
            canary_expected = oracle.execute(canary_sql).fetchall()
            expected_map = {
                name: oracle.execute(sql).fetchall()
                for name, sql, _, _, _ in all_boundary_queries
            }
            full_pool_map = {
                name: oracle.execute(pool_sql).fetchall()
                for name, _, _, _, pool_sql in all_boundary_queries
                if pool_sql is not None
            }
        finally:
            oracle.close()

        with tqex.connect(
            str(shell_db),
            mode="auto",
            device=device,
            read_only=True,
            cpu_threads=CHAOS_DUCKDB_THREADS,
        ) as auto_con:
            auto_con.execute("SET tqex_execution_cache=false")
            for name, sql, ordered, tie_idx, _ in auto_boundary_queries:
                got = auto_con.execute(sql).fetchall()
                _assert_oracle_parity(
                    got,
                    expected_map[name],
                    ordered=ordered,
                    tie_key_indices=tie_idx,
                    full_oracle_rows=full_pool_map.get(name),
                    label=f"auto_{name}",
                )
                self._assert_gpu_canary_healthy(
                    auto_con,
                    canary_sql,
                    canary_expected,
                    label=f"auto_{name}",
                    check_fresh_db=shell_db,
                    device=device,
                )

        with tqex.connect(
            str(shell_db),
            mode="tqex-gpu",
            device=device,
            read_only=True,
            cpu_threads=CHAOS_DUCKDB_THREADS,
        ) as gpu:
            gpu.execute("SET tqex_execution_cache=false")

            for name, sql, ordered, tie_idx, _ in gpu_boundary_queries:
                got = gpu.execute(sql).fetchall()
                _assert_oracle_parity(
                    got,
                    expected_map[name],
                    ordered=ordered,
                    tie_key_indices=tie_idx,
                    full_oracle_rows=full_pool_map.get(name),
                    label=name,
                )
                self._assert_gpu_canary_healthy(
                    gpu,
                    canary_sql,
                    canary_expected,
                    label=name,
                    check_fresh_db=shell_db,
                    device=device,
                )

            # Invalid runtime cast fault -> clean error, then immediate GPU canary recovery!
            with pytest.raises(duckdb.Error):
                gpu.execute("SELECT CAST(txt AS BIGINT) FROM chaos_fault WHERE txt IS NOT NULL LIMIT 5").fetchall()
            self._assert_gpu_canary_healthy(
                gpu,
                canary_sql,
                canary_expected,
                label="invalid_cast_fault",
                check_fresh_db=shell_db,
                device=device,
            )


# =============================================================================
# Pillar 5: Randomized Query Order & Cold/Warm Thrashing Across .tzdb + DuckDB
# =============================================================================


class TestChaosRandomizedOrderAndColdWarmThrashing:
    """Detect cross-query state leakage and cold-vs-warm discrepancies across permutations."""

    def test_randomized_permutations_and_cold_warm_thrashing(self, tmp_path: Path) -> None:
        device = _require_gpu_device()

        # 1. Companion .tzdb table (200,000 rows, multi-RG)
        tz_create_sql = """
            CREATE TABLE chaos_thrash_tz AS
            SELECT
                CAST(i AS BIGINT) AS id,
                CAST(i % 40 AS INTEGER) AS grp_id,
                CAST(i % 11 AS SMALLINT) AS sub_id,
                CAST(i AS INTEGER) AS rg_key,
                CAST(1700000000 + ((i * 1013) % 90000) AS BIGINT) AS ts_val,
                CAST(((i % 701) - 350) * 0.5 AS DOUBLE) AS score,
                CASE
                    WHEN i % 17 = 0 THEN NULL
                    WHEN i % 13 = 0 THEN ''
                    ELSE 'cat_' || CAST(i % 45 AS VARCHAR)
                END AS cat_str,
                'https://edge' || CAST(i % 20 AS VARCHAR) || '.domain.test/api/'
                    || CAST(i % 3000 AS VARCHAR)
                    || CASE WHEN i % 23 = 0 THEN '?hit=alpha' ELSE '?hit=beta' END AS endpoint,
                CASE
                    WHEN i % 29 = 0 THEN NULL
                    ELSE 'utf8_测试_' || CAST(i % 80 AS VARCHAR)
                END AS note
            FROM range(200000) t(i)
        """
        tz_ref_db, tz_shell_db, _ = _build_companion_tzdb(
            tmp_path / "thrash_tz",
            "chaos_thrash_tz",
            tz_create_sql,
            device=device,
            outer_codec="auto",
        )

        # 2. Native checkpointed DuckDB table (150,000 rows, mixed native encodings)
        dk_db = tmp_path / "thrash_dk.duckdb"
        dk_builder = duckdb.connect(str(dk_db), config={"threads": str(CHAOS_DUCKDB_THREADS)})
        try:
            dk_builder.execute(
                """
                CREATE TABLE chaos_thrash_dk AS
                SELECT
                    CAST(i AS BIGINT) AS id,
                    77::INTEGER AS c_const,
                    CAST(i // 500 AS INTEGER) AS c_rle,
                    CAST(i % 35 AS INTEGER) AS grp_id,
                    CAST((i * 37) % 10000 AS BIGINT) AS metric,
                    CASE
                        WHEN i % 19 = 0 THEN NULL
                        WHEN i % 11 = 0 THEN ''
                        ELSE 'lbl_' || CAST(i % 30 AS VARCHAR)
                    END AS lbl,
                    'https://host' || CAST(i % 15 AS VARCHAR) || '.org/res/'
                        || CAST(i % 1500 AS VARCHAR)
                        || CASE WHEN i % 31 = 0 THEN '?tok=gamma' ELSE '?tok=delta' END AS link
                FROM range(150000) t(i);
                CHECKPOINT;
                """
            )
        finally:
            dk_builder.close()

        def _build_15_queries(
            lim: int,
            tz_grp: int,
            dk_grp: int,
            tz_hit: str,
            dk_tok: str,
            target_id: int,
        ) -> list[tuple[str, str, str]]:
            # Returns list of (query_id, backend_tag ['tz'|'dk'], sql)
            return [
                ("tz_01_meta", "tz", "SELECT COUNT(*), MIN(ts_val), MAX(ts_val) FROM chaos_thrash_tz"),
                ("tz_02_ungrp", "tz", "SELECT SUM(grp_id), AVG(score), COUNT(note) FROM chaos_thrash_tz"),
                ("tz_03_dist_fixed", "tz", "SELECT COUNT(DISTINCT id), COUNT(DISTINCT grp_id) FROM chaos_thrash_tz"),
                ("tz_04_dist_str", "tz", "SELECT COUNT(DISTINCT cat_str), COUNT(DISTINCT endpoint) FROM chaos_thrash_tz"),
                (
                    "tz_05_grp_multi",
                    "tz",
                    f"SELECT grp_id, sub_id, COUNT(*) AS c, SUM(score) FROM chaos_thrash_tz "
                    f"GROUP BY grp_id, sub_id ORDER BY c DESC, grp_id ASC, sub_id ASC LIMIT {lim}",
                ),
                (
                    "tz_06_like_grp",
                    "tz",
                    f"SELECT cat_str, COUNT(*) AS c FROM chaos_thrash_tz "
                    f"WHERE endpoint LIKE '%hit={tz_hit}%' AND cat_str IS NOT NULL "
                    f"GROUP BY cat_str ORDER BY c DESC, cat_str ASC LIMIT {lim}",
                ),
                (
                    "tz_07_regex_host",
                    "tz",
                    r"SELECT REGEXP_REPLACE(endpoint, '^https?://([^/]+)/.*$', '\1') AS h, "
                    f"COUNT(*) AS c, AVG(STRLEN(endpoint)) FROM chaos_thrash_tz "
                    f"GROUP BY h ORDER BY c DESC, h ASC LIMIT {lim}",
                ),
                (
                    "tz_08_sparse_topk",
                    "tz",
                    f"SELECT id, grp_id, ts_val, note FROM chaos_thrash_tz "
                    f"WHERE grp_id = {tz_grp} AND rg_key >= 130000 AND rg_key < 160000 "
                    f"ORDER BY ts_val ASC, id ASC LIMIT {lim}",
                ),
                ("dk_09_meta", "dk", "SELECT COUNT(*), MIN(metric), MAX(metric), SUM(c_const) FROM chaos_thrash_dk"),
                ("dk_10_rle_grp", "dk", f"SELECT c_rle, COUNT(*) AS c, SUM(metric) FROM chaos_thrash_dk GROUP BY c_rle ORDER BY c DESC, c_rle ASC LIMIT {lim}"),
                ("dk_11_dist", "dk", "SELECT COUNT(DISTINCT lbl), COUNT(DISTINCT grp_id) FROM chaos_thrash_dk"),
                ("dk_12_like", "dk", f"SELECT COUNT(*) FROM chaos_thrash_dk WHERE link LIKE '%tok={dk_tok}%'"),
                (
                    "dk_13_lbl_grp",
                    "dk",
                    f"SELECT lbl, COUNT(*) AS c, AVG(metric) FROM chaos_thrash_dk "
                    f"WHERE lbl IS NOT NULL AND lbl <> '' GROUP BY lbl ORDER BY c DESC, lbl ASC LIMIT {lim}",
                ),
                (
                    "dk_14_point",
                    "dk",
                    f"SELECT id, grp_id, metric, lbl, link FROM chaos_thrash_dk WHERE id = {target_id}",
                ),
                (
                    "dk_15_filtered_topk",
                    "dk",
                    f"SELECT id, grp_id, metric, link FROM chaos_thrash_dk "
                    f"WHERE grp_id = {dk_grp} AND link LIKE '%tok={dk_tok}%' "
                    f"ORDER BY metric DESC, id ASC LIMIT {lim}",
                ),
            ]

        canonical_queries = _build_15_queries(
            lim=10, tz_grp=7, dk_grp=5, tz_hit="alpha", dk_tok="gamma", target_id=42424
        )
        assert len(canonical_queries) == 15

        param_rng = random.Random(CHAOS_SEED + 303)
        variant_queries = _build_15_queries(
            lim=param_rng.choice([5, 15, 25]),
            tz_grp=param_rng.randint(0, 39),
            dk_grp=param_rng.randint(0, 34),
            tz_hit=param_rng.choice(["alpha", "beta"]),
            dk_tok=param_rng.choice(["gamma", "delta"]),
            target_id=param_rng.randint(0, 149999),
        )

        # Pre-compute DuckDB CPU Oracle answers for both canonical and variant sets,
        # then CLOSE both oracle connections BEFORE opening tqex.connect on `dk_db`
        # (DuckDB disallows simultaneous connections with different configs on the same file).
        tz_oracle = duckdb.connect(
            str(tz_ref_db), read_only=True, config={"threads": str(CHAOS_DUCKDB_THREADS)}
        )
        dk_oracle = duckdb.connect(
            str(dk_db), read_only=True, config={"threads": str(CHAOS_DUCKDB_THREADS)}
        )
        try:
            canonical_expected: dict[str, list[tuple[Any, ...]]] = {
                qid: (tz_oracle if backend == "tz" else dk_oracle).execute(sql).fetchall()
                for qid, backend, sql in canonical_queries
            }
            variant_expected: dict[str, list[tuple[Any, ...]]] = {
                qid: (tz_oracle if backend == "tz" else dk_oracle).execute(sql).fetchall()
                for qid, backend, sql in variant_queries
            }
        finally:
            tz_oracle.close()
            dk_oracle.close()

        def _run_permutation(
            perm_seed: int,
            queries: list[tuple[str, str, str]],
            expected_override: dict[str, list[tuple[Any, ...]]],
        ) -> dict[str, list[tuple[Any, ...]]]:
            rng = random.Random(perm_seed)
            order = list(queries)
            rng.shuffle(order)

            results: dict[str, list[tuple[Any, ...]]] = {}
            conns: dict[str, Any] = {}

            def _open_conn(backend: str) -> Any:
                db_target = tz_shell_db if backend == "tz" else dk_db
                return tqex.connect(
                    str(db_target),
                    mode="tqex-gpu",
                    device=device,
                    read_only=True,
                    cpu_threads=CHAOS_DUCKDB_THREADS,
                )

            try:
                for step, (qid, backend, sql) in enumerate(order):
                    action = rng.choice(("keep_warm", "cold_clear", "reopen_conn", "toggle_cache"))
                    if action == "cold_clear":
                        _clear_gpu_column_store()
                    elif action == "reopen_conn" and backend in conns:
                        conns[backend].close()
                        del conns[backend]

                    if backend not in conns:
                        conns[backend] = _open_conn(backend)

                    gpu = conns[backend]
                    if action == "toggle_cache":
                        cache_flag = "true" if (step % 2 == 0) else "false"
                        gpu.execute(f"SET tqex_execution_cache={cache_flag}")
                    else:
                        gpu.execute("SET tqex_execution_cache=false")

                    got = gpu.execute(sql).fetchall()
                    _assert_oracle_parity(
                        got,
                        expected_override[qid],
                        ordered=True,
                        label=f"perm={perm_seed} step={step} q={qid} act={action}",
                    )
                    _verify_status_and_storage_stats(
                        gpu, label=f"perm={perm_seed} step={step} q={qid}"
                    )
                    results[qid] = got
            finally:
                for c in conns.values():
                    c.close()
            return results

        # Execute 2 distinct randomized permutations of the exact canonical 15-query set
        # and verify permutation-1 == permutation-2 == DuckDB Oracle!
        perm0_res = _run_permutation(CHAOS_SEED + 101, canonical_queries, canonical_expected)
        perm1_res = _run_permutation(CHAOS_SEED + 202, canonical_queries, canonical_expected)
        for qid, _, _ in canonical_queries:
            _assert_oracle_parity(
                perm0_res[qid],
                perm1_res[qid],
                ordered=True,
                label=f"perm0_vs_perm1:{qid}",
            )

        # Execute a 3rd permutation with randomized LIMIT and filter constants (parameter thrashing)
        # interleaved with explicit cold-vs-warm identity checks!
        _run_permutation(CHAOS_SEED + 404, variant_queries, variant_expected)

        # Explicit Cold-vs-Warm exactness check across a representative subset from both tables.
        cold_warm_subset = [canonical_queries[i] for i in (0, 4, 6, 7, 9, 12, 14)]
        for qid, backend, sql in cold_warm_subset:
            _clear_gpu_column_store()
            db_target = tz_shell_db if backend == "tz" else dk_db
            with tqex.connect(
                str(db_target),
                mode="tqex-gpu",
                device=device,
                read_only=True,
                cpu_threads=CHAOS_DUCKDB_THREADS,
            ) as gpu:
                gpu.execute("SET tqex_execution_cache=false")
                cold_rows = gpu.execute(sql).fetchall()
                _verify_status_and_storage_stats(gpu, label=f"cold:{qid}")
                warm_rows = gpu.execute(sql).fetchall()
                _verify_status_and_storage_stats(gpu, label=f"warm:{qid}")
                _assert_oracle_parity(
                    cold_rows, warm_rows, ordered=True, label=f"cold_vs_warm:{qid}"
                )
                _assert_oracle_parity(
                    cold_rows, canonical_expected[qid], ordered=True, label=f"cold_vs_oracle:{qid}"
                )
