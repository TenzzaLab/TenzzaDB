# SPDX-License-Identifier: Apache-2.0
"""WS2 tests for DirectReadOnlyFileView strict per-block checksum verification.

Covers:
- AC-2.1: Clean multi-block checkpointed DuckDB tables execute directly on GPU
  under ``TQEX_DIRECT_VERIFY_ALL_BLOCKS=1`` (and case-insensitive truthy values
  such as ``TRUE``) with bit-for-bit DuckDB 1.3.0 oracle parity, non-zero
  compressed segments / loaded row groups / resident VRAM, and
  ``rg_scan_fallback_count == 0``.
- AC-2.2: Corrupting 1 byte inside a non-first persistent data block of ``col_b``
  (strictly disjoint from ``col_a``) is caught fail-closed when
  ``TQEX_DIRECT_VERIFY_ALL_BLOCKS`` is toggled dynamically AFTER an earlier
  ``SELECT SUM(col_a)`` query warmed and cached ``DirectReadOnlyFileView`` at
  ``probe_state_ == 1`` in the same process. On mismatch, ``probe_state_``
  transitions atomically to ``-1`` and falls back to DuckDB's
  ``BufferManager::Pin``, raising DuckDB's authoritative checksum IOException.
"""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
import os
from pathlib import Path
import re
import sys
from typing import Any, Iterator

import duckdb
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import tqex  # noqa: E402

ENV_VERIFY_ALL = "TQEX_DIRECT_VERIFY_ALL_BLOCKS"
DUCKDB_FILE_HEADER_SIZE = 4096
DUCKDB_BLOCK_START_OFFSET = 3 * DUCKDB_FILE_HEADER_SIZE
DUCKDB_BLOCK_CHECKSUM_HEADER_BYTES = 8
CORRUPT_PAYLOAD_OFFSET = 128
NUM_ROWS = 600_000


def _detect_gpu_device() -> str | None:
    """Detect an available CUDA or ROCm/HIP GPU device, honoring CPU-only overrides."""

    raw = os.environ.get("TQEX_TEST_DUCKDB_NATIVE_DEVICE", "").strip().lower()
    if raw == "cpu":
        return None
    if raw:
        match = re.fullmatch(r"(?:cuda|rocm|hip):(\d+)", raw)
        if match:
            return f"cuda:{match.group(1)}"

    try:
        import torch

        if torch.cuda.is_available():
            return "cuda:0"
    except Exception:
        pass

    lib_path = PROJECT_ROOT / "native" / "build" / "libtqex_libtorch.so"
    if lib_path.is_file():
        try:
            lib = ctypes.CDLL(str(lib_path))
            lib.tqex_backend_available.argtypes = [
                ctypes.c_int32,
                ctypes.c_char_p,
                ctypes.c_size_t,
            ]
            lib.tqex_backend_available.restype = ctypes.c_int32
            err = ctypes.create_string_buffer(256)
            if lib.tqex_backend_available(0, err, len(err)) == 1:
                return "cuda:0"
        except Exception:
            pass
    return None


_GPU_DEVICE = _detect_gpu_device()
pytestmark = pytest.mark.skipif(
    _GPU_DEVICE is None,
    reason="DirectReadOnlyFileView per-block checksum tests require an available GPU device",
)


@contextmanager
def _temp_env(name: str, value: str | None) -> Iterator[None]:
    prev = os.environ.get(name)
    try:
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value
        yield
    finally:
        if prev is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = prev


def _build_multiblock_db(db_path: Path, table_name: str, num_rows: int = NUM_ROWS) -> dict[str, Any]:
    """Create a checkpointed multi-block DuckDB 1.3.0 DB and return block metadata + oracle."""

    con = duckdb.connect(str(db_path), config={"threads": "4"})
    try:
        con.execute(
            f"""
            CREATE TABLE {table_name} AS
            SELECT
                i::BIGINT AS rid,
                ((hash(i) >> 2)::BIGINT) AS col_a,
                ((hash(i + 7777777) >> 2)::BIGINT) AS col_b
            FROM range({int(num_rows)}) tbl(i)
            """
        )
        con.execute("CHECKPOINT")

        size_row = con.execute(
            "SELECT block_size, total_blocks FROM pragma_database_size()"
        ).fetchone()
        assert size_row is not None
        block_alloc_size = int(size_row[0])
        total_blocks = int(size_row[1])
        assert block_alloc_size > DUCKDB_BLOCK_CHECKSUM_HEADER_BYTES + CORRUPT_PAYLOAD_OFFSET

        storage_rows = con.execute(
            f"""
            SELECT column_name, row_group_id, segment_id, segment_type,
                   block_id, persistent, additional_block_ids
            FROM pragma_storage_info('{table_name}')
            ORDER BY column_name, row_group_id, segment_id
            """
        ).fetchall()

        expected_sum_a = con.execute(f"SELECT SUM(col_a) FROM {table_name}").fetchall()
        expected_sum_b = con.execute(f"SELECT SUM(col_b) FROM {table_name}").fetchall()
        expected_point_b = con.execute(
            f"SELECT rid, col_b FROM {table_name} WHERE rid = 150000"
        ).fetchall()
    finally:
        con.close()

    other_blocks: set[int] = set()
    col_a_blocks: list[int] = []
    col_b_blocks: list[int] = []
    for col_name, _rg_id, _seg_id, seg_type, bid, persistent, add_bids in storage_rows:
        if not persistent or bid is None or int(bid) < 0:
            continue
        bids = [int(bid)] + [int(x) for x in (add_bids or []) if x is not None and int(x) >= 0]
        if str(col_name) != "col_b":
            other_blocks.update(bids)
        if str(seg_type).upper() != "VALIDITY":
            if str(col_name) == "col_a" and int(bid) not in col_a_blocks:
                col_a_blocks.append(int(bid))
            elif str(col_name) == "col_b" and int(bid) not in col_b_blocks:
                col_b_blocks.append(int(bid))

    assert len(col_a_blocks) >= 4, (
        f"Expected col_a to span >= 4 persistent blocks, got {col_a_blocks}"
    )
    assert len(col_b_blocks) >= 4, (
        f"Expected col_b to span >= 4 persistent blocks, got {col_b_blocks}"
    )

    non_first_disjoint_b = [
        b for b in col_b_blocks[1:] if b > 0 and b not in other_blocks
    ]
    assert non_first_disjoint_b, (
        f"Expected a non-first persistent block of col_b disjoint from other columns; "
        f"col_b_blocks={col_b_blocks}, other_blocks={sorted(other_blocks)}"
    )

    file_size = db_path.stat().st_size
    expected_min_size = DUCKDB_BLOCK_START_OFFSET + total_blocks * block_alloc_size
    assert file_size >= expected_min_size, (
        f"Unexpected DuckDB file size {file_size} < {expected_min_size} "
        f"(total_blocks={total_blocks}, block_alloc_size={block_alloc_size})"
    )

    return {
        "block_alloc_size": block_alloc_size,
        "total_blocks": total_blocks,
        "col_a_blocks": col_a_blocks,
        "col_b_blocks": col_b_blocks,
        "target_col_b_block": non_first_disjoint_b[0],
        "expected_sum_a": expected_sum_a,
        "expected_sum_b": expected_sum_b,
        "expected_point_b": expected_point_b,
    }


def _corrupt_block_payload_byte(db_path: Path, block_id: int, block_alloc_size: int) -> int:
    """Flip 1 byte inside the persistent payload of `block_id` and return its file offset."""

    file_off = (
        DUCKDB_BLOCK_START_OFFSET
        + block_id * block_alloc_size
        + DUCKDB_BLOCK_CHECKSUM_HEADER_BYTES
        + CORRUPT_PAYLOAD_OFFSET
    )
    file_size = db_path.stat().st_size
    assert 0 <= file_off < file_size, (
        f"Computed corruption offset {file_off} out of range for file_size={file_size}"
    )
    with open(db_path, "r+b") as fh:
        fh.seek(file_off)
        orig = fh.read(1)
        assert len(orig) == 1
        fh.seek(file_off)
        fh.write(bytes([orig[0] ^ 0xFF]))
        fh.flush()
        os.fsync(fh.fileno())
    return file_off


def _fetch_storage_stats_subset(conn: Any) -> dict[str, Any]:
    row = conn.execute(
        "SELECT rg_loaded, compressed_segs_loaded, col_layout, "
        "resident_bytes, rg_scan_fallback_count FROM tqex_storage_stats()"
    ).fetchone()
    assert row is not None
    return {
        "rg_loaded": int(row[0]),
        "compressed_segs_loaded": int(row[1]),
        "col_layout": str(row[2]),
        "resident_bytes": int(row[3]),
        "rg_scan_fallback_count": int(row[4]),
    }


def _assert_checksum_error(exc: BaseException) -> None:
    msg = str(exc).lower()
    assert ("checksum" in msg) or ("corrupt" in msg), (
        f"Expected DuckDB checksum/corrupt IO error, got {type(exc).__name__}: {exc}"
    )


def test_verify_all_blocks_clean_direct_scan(tmp_path: Path) -> None:
    """AC-2.1: Clean multi-block direct scan succeeds with TQEX_DIRECT_VERIFY_ALL_BLOCKS=1."""

    db_path = tmp_path / "clean_verify_all.duckdb"
    meta = _build_multiblock_db(db_path, "t_clean")

    with _temp_env(ENV_VERIFY_ALL, "1"):
        with tqex.connect(
            str(db_path),
            mode="tqex-gpu",
            device=_GPU_DEVICE,
            read_only=True,
        ) as gpu_conn:
            gpu_conn.execute("SET tqex_execution_cache=false")

            # 1. Full-column multi-block scan (NOT storage_minmax): verifies every block lock-free.
            actual_a = gpu_conn.execute("SELECT SUM(col_a) FROM t_clean").fetchall()
            assert actual_a == meta["expected_sum_a"]

            status_a = gpu_conn.status()
            assert status_a["kernel_tier"] == "fused"
            assert status_a["operator_family"] == "ungrouped_fixed_aggregate"
            assert status_a["native_physical_children"] == 0
            assert status_a["cpu_fallback_executions"] == 0

            stats_a = _fetch_storage_stats_subset(gpu_conn)
            assert stats_a["compressed_segs_loaded"] >= 4, stats_a
            assert stats_a["col_layout"] == "COL_FIXED_COMP", stats_a
            assert stats_a["resident_bytes"] > 0, stats_a
            assert stats_a["rg_scan_fallback_count"] == 0, stats_a

            # 2. Case-insensitive truthy value ("TRUE") over multi-block col_b full scan
            #    while col_b is still cold (verifies every persistent block of col_b lock-free).
            os.environ[ENV_VERIFY_ALL] = "TRUE"
            actual_b = gpu_conn.execute("SELECT SUM(col_b) FROM t_clean").fetchall()
            assert actual_b == meta["expected_sum_b"]

            status_b = gpu_conn.status()
            assert status_b["selected_engine"] == "tqex"
            assert status_b["kernel_tier"] == "fused"
            assert status_b["operator_family"] == "ungrouped_fixed_aggregate"
            assert status_b["native_physical_children"] == 0
            assert status_b["cpu_fallback_executions"] == 0

            stats_b = _fetch_storage_stats_subset(gpu_conn)
            assert stats_b["compressed_segs_loaded"] >= 4, stats_b
            assert stats_b["col_layout"] == "COL_FIXED_COMP", stats_b
            assert stats_b["resident_bytes"] > 0, stats_b
            assert stats_b["rg_scan_fallback_count"] == 0, stats_b

            # 3. Point-select direct scan over cold rid column via unified TCR executor.
            os.environ[ENV_VERIFY_ALL] = "1"
            actual_pt = gpu_conn.execute(
                "SELECT rid, col_b FROM t_clean WHERE rid = 150000"
            ).fetchall()
            assert actual_pt == meta["expected_point_b"]

            status_pt = gpu_conn.status()
            assert status_pt["selected_engine"] == "tqex"
            assert status_pt["kernel_tier"] == "fused"
            assert status_pt["operator_family"] in {"tcr_expression_get", "point_select_fixed"}
            assert status_pt["native_physical_children"] == 0
            assert status_pt["cpu_fallback_executions"] == 0

            stats_pt = _fetch_storage_stats_subset(gpu_conn)
            assert stats_pt["compressed_segs_loaded"] >= 4, stats_pt
            assert stats_pt["resident_bytes"] > 0, stats_pt
            assert stats_pt["rg_scan_fallback_count"] == 0, stats_pt


def test_verify_all_blocks_dynamic_toggle_non_first_block_corruption(tmp_path: Path) -> None:
    """AC-2.2: Dynamic toggle on cached probe_state_==1 view catches non-first block corruption."""

    db_path = tmp_path / "corrupt_dynamic_toggle.duckdb"
    meta = _build_multiblock_db(db_path, "t_corrupt")
    _corrupt_block_payload_byte(
        db_path,
        meta["target_col_b_block"],
        meta["block_alloc_size"],
    )

    with _temp_env(ENV_VERIFY_ALL, None):
        with tqex.connect(
            str(db_path),
            mode="tqex-gpu",
            device=_GPU_DEVICE,
            read_only=True,
        ) as gpu_conn:
            gpu_conn.execute("SET tqex_execution_cache=false")

            # Step 1: With env unset (default first-block check), scan clean col_a.
            # This warms and caches DirectReadOnlyFileView at probe_state_ == 1 while
            # leaving col_b completely untouched and uncached in VRAM.
            actual_a = gpu_conn.execute("SELECT SUM(col_a) FROM t_corrupt").fetchall()
            assert actual_a == meta["expected_sum_a"]

            stats_a = _fetch_storage_stats_subset(gpu_conn)
            assert stats_a["compressed_segs_loaded"] >= 4, stats_a
            assert stats_a["col_layout"] == "COL_FIXED_COMP", stats_a
            assert stats_a["resident_bytes"] > 0, stats_a
            assert stats_a["rg_scan_fallback_count"] == 0, stats_a

            # Step 2: Dynamically enable strict per-block verification in the SAME process
            # and scan col_b on the already-cached DirectReadOnlyFileView.
            os.environ[ENV_VERIFY_ALL] = "1"
            with pytest.raises((duckdb.IOException, duckdb.Error)) as exc_info:
                gpu_conn.execute("SELECT SUM(col_b) FROM t_corrupt").fetchall()
            _assert_checksum_error(exc_info.value)

            # Step 3: Verify probe_state_ == -1 latched the corrupted view ineligible
            # even after toggling the env var back off ("0").
            os.environ[ENV_VERIFY_ALL] = "0"
            with pytest.raises((duckdb.IOException, duckdb.Error)) as exc_info2:
                gpu_conn.execute("SELECT SUM(col_b) FROM t_corrupt").fetchall()
            _assert_checksum_error(exc_info2.value)


def test_verify_all_blocks_auto_mode_case_insensitive_yes(tmp_path: Path) -> None:
    """AC-2.2: Dynamic toggle with case-insensitive 'YeS' fails closed in mode='auto'."""

    db_path = tmp_path / "corrupt_auto_yes.duckdb"
    meta = _build_multiblock_db(db_path, "t_corrupt_auto")
    _corrupt_block_payload_byte(
        db_path,
        meta["target_col_b_block"],
        meta["block_alloc_size"],
    )

    with _temp_env(ENV_VERIFY_ALL, "0"):
        with tqex.connect(
            str(db_path),
            mode="auto",
            device=_GPU_DEVICE,
            read_only=True,
        ) as gpu_conn:
            gpu_conn.execute("SET tqex_execution_cache=false")

            actual_a = gpu_conn.execute("SELECT SUM(col_a) FROM t_corrupt_auto").fetchall()
            assert actual_a == meta["expected_sum_a"]

            stats_a = _fetch_storage_stats_subset(gpu_conn)
            assert stats_a["compressed_segs_loaded"] >= 4, stats_a
            assert stats_a["resident_bytes"] > 0, stats_a
            assert stats_a["rg_scan_fallback_count"] == 0, stats_a

            os.environ[ENV_VERIFY_ALL] = "YeS"
            with pytest.raises((duckdb.IOException, duckdb.Error)) as exc_info:
                gpu_conn.execute("SELECT SUM(col_b) FROM t_corrupt_auto").fetchall()
            _assert_checksum_error(exc_info.value)
