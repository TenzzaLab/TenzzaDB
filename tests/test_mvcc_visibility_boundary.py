# SPDX-License-Identifier: Apache-2.0
"""Deterministic MVCC Visibility Boundary Test Suite (Slice S-4C2 / SC-18b).

Verifies that `CheckTableMvccForResidentCache` strictly gates `RESIDENT_STORE`
on `TableMvccCacheStatus::CLEAN_COMMITTED` and unconditionally routes any
uncommitted transaction state (INSERT via LocalStorage, DELETE via
COUNT_APPROXIMATE, UPDATE via has_updates) or uncheckpointed state through
`DUCKDB_MVCC_STREAM`, while keeping `.tzdb` strictly immutable/append-only:

  1. test_mvcc_uncommitted_insert_select_rollback
  2. test_mvcc_uncommitted_delete_select_rollback
  3. test_mvcc_uncommitted_update_select_rollback
  4. test_mvcc_commit_and_checkpoint_epoch_refresh
  5. test_mvcc_multi_connection_isolation
  6. test_mvcc_tzdb_companion_dirty_tx
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import sys

import duckdb
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "python")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tenzza  # noqa: E402


def _detect_gpu_device() -> str | None:
    raw = os.environ.get("TENZZA_TEST_DEVICE", "").strip().lower()
    if raw == "cpu":
        return None
    if raw:
        m = re.fullmatch(r"(?:cuda|gpu|rocm|hip|metal):(\d+)", raw)
        if m:
            if raw.startswith("cuda:"):
                return f"cuda:{m.group(1)}"
            if raw.startswith("metal:"):
                return f"metal:{m.group(1)}"
            return f"gpu:{m.group(1)}"
    from tenzza._probe import detect_gpu_device

    return detect_gpu_device()


_GPU_DEVICE = _detect_gpu_device()
pytestmark = pytest.mark.skipif(
    _GPU_DEVICE is None,
    reason="MVCC visibility boundary suite requires a CUDA or ROCm/HIP GPU",
)


def _create_checkpointed_table(db_path: Path, n_rows: int = 4096) -> None:
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            f"""
            CREATE TABLE items AS
            SELECT
                i::INTEGER AS id,
                (i % 16)::INTEGER AS grp,
                (i * 10)::BIGINT AS val,
                CASE WHEN i % 11 = 0 THEN NULL ELSE 'tag_' || (i % 64)::VARCHAR END AS tag
            FROM range({n_rows}) t(i)
            """
        )
        con.execute("CHECKPOINT")
    finally:
        con.close()


def _expected_summary(rows_ids: list[int], val_overrides: dict[int, int] | None = None,
                      tag_overrides: dict[int, str | None] | None = None) -> tuple[int, int, int]:
    val_overrides = val_overrides or {}
    tag_overrides = tag_overrides or {}
    cnt = len(rows_ids)
    total_val = sum(val_overrides.get(i, i * 10) for i in rows_ids)
    non_null_tags = sum(
        1
        for i in rows_ids
        if (tag_overrides[i] if i in tag_overrides else (None if i % 11 == 0 else f"tag_{i % 64}")) is not None
    )
    return (cnt, total_val, non_null_tags)


def _query_summary(con: duckdb.DuckDBPyConnection) -> tuple[int, int, int]:
    row = con.execute("SELECT COUNT(*)::BIGINT, SUM(val)::BIGINT, COUNT(tag)::BIGINT FROM items").fetchone()
    assert row is not None
    return (int(row[0]), int(row[1]), int(row[2]))


def _assert_gpu_native(con: duckdb.DuckDBPyConnection, label: str) -> None:
    st = tenzza.status(con)
    assert st.get("selected_engine") == "tenzza", f"{label}: expected GPU execution, got {st}"
    assert int(st.get("cpu_fallback_executions", 0)) == 0, f"{label}: unexpected CPU fallback: {st}"


def test_mvcc_uncommitted_insert_select_rollback(tmp_path: Path) -> None:
    """Uncommitted INSERT must route via DUCKDB_MVCC_STREAM; ROLLBACK restores baseline."""
    db_path = tmp_path / "mvcc_insert.db"
    n_rows = 4096
    _create_checkpointed_table(db_path, n_rows=n_rows)
    base_ids = list(range(n_rows))
    base_expected = _expected_summary(base_ids)

    device = _GPU_DEVICE
    assert device is not None
    con = tenzza.connect(str(db_path), mode="gpu", device=device, require_native=True, cpu_threads=2)
    try:
        # Warm resident store path on cleanly checkpointed table.
        assert _query_summary(con) == base_expected
        _assert_gpu_native(con, "insert_baseline")

        # Uncommitted INSERT inside explicit transaction.
        con.execute("BEGIN TRANSACTION")
        con.execute(
            """
            INSERT INTO items
            SELECT (4096 + i)::INTEGER, (i % 16)::INTEGER, ((4096 + i) * 10)::BIGINT, 'ins_' || i::VARCHAR
            FROM range(128) t(i)
            """
        )
        dirty_expected = (
            base_expected[0] + 128,
            base_expected[1] + sum((4096 + i) * 10 for i in range(128)),
            base_expected[2] + 128,
        )
        assert _query_summary(con) == dirty_expected
        _assert_gpu_native(con, "insert_dirty_agg")

        inserted_rows = con.execute(
            "SELECT id, val, tag FROM items WHERE id >= 4096 ORDER BY id LIMIT 5"
        ).fetchall()
        assert inserted_rows == [(4096 + i, (4096 + i) * 10, f"ins_{i}") for i in range(5)]
        _assert_gpu_native(con, "insert_dirty_filter")

        # ROLLBACK must restore original committed rows exactly.
        con.execute("ROLLBACK")
        assert _query_summary(con) == base_expected
        _assert_gpu_native(con, "insert_after_rollback")
        assert con.execute("SELECT COUNT(*) FROM items WHERE id >= 4096").fetchone() == (0,)
    finally:
        con.close()


def test_mvcc_uncommitted_delete_select_rollback(tmp_path: Path) -> None:
    """Uncommitted DELETE (COUNT_APPROXIMATE) must bypass RESIDENT_STORE; ROLLBACK restores."""
    db_path = tmp_path / "mvcc_delete.db"
    n_rows = 4096
    _create_checkpointed_table(db_path, n_rows=n_rows)
    base_ids = list(range(n_rows))
    base_expected = _expected_summary(base_ids)
    kept_ids = [i for i in base_ids if i % 3 != 0]
    dirty_expected = _expected_summary(kept_ids)

    device = _GPU_DEVICE
    assert device is not None
    con = tenzza.connect(str(db_path), mode="gpu", device=device, require_native=True, cpu_threads=2)
    try:
        # Warm resident store cache first.
        assert _query_summary(con) == base_expected
        _assert_gpu_native(con, "delete_baseline")

        # Uncommitted DELETE leaves partition stats COUNT_APPROXIMATE.
        con.execute("BEGIN TRANSACTION")
        con.execute("DELETE FROM items WHERE id % 3 = 0")
        assert _query_summary(con) == dirty_expected
        _assert_gpu_native(con, "delete_dirty_agg")

        zero_deleted = con.execute("SELECT COUNT(*) FROM items WHERE id % 3 = 0").fetchone()
        assert zero_deleted == (0,)
        _assert_gpu_native(con, "delete_dirty_filter")

        # ROLLBACK restores all deleted rows.
        con.execute("ROLLBACK")
        assert _query_summary(con) == base_expected
        _assert_gpu_native(con, "delete_after_rollback")
        assert con.execute("SELECT COUNT(*) FROM items WHERE id % 3 = 0").fetchone() == (
            len([i for i in base_ids if i % 3 == 0]),
        )
    finally:
        con.close()


def test_mvcc_uncommitted_update_select_rollback(tmp_path: Path) -> None:
    """Uncommitted UPDATE (segment has_updates) must bypass RESIDENT_STORE; ROLLBACK restores."""
    db_path = tmp_path / "mvcc_update.db"
    n_rows = 4096
    _create_checkpointed_table(db_path, n_rows=n_rows)
    base_ids = list(range(n_rows))
    base_expected = _expected_summary(base_ids)
    val_ov = {i: i * 10 + 1000 for i in base_ids if i % 4 == 0}
    tag_ov: dict[int, str | None] = {i: f"upd_{i}" for i in base_ids if i % 4 == 0}
    dirty_expected = _expected_summary(base_ids, val_overrides=val_ov, tag_overrides=tag_ov)

    device = _GPU_DEVICE
    assert device is not None
    con = tenzza.connect(str(db_path), mode="gpu", device=device, require_native=True, cpu_threads=2)
    try:
        # Warm resident store cache first.
        assert _query_summary(con) == base_expected
        _assert_gpu_native(con, "update_baseline")

        # Uncommitted UPDATE flips segment has_updates.
        con.execute("BEGIN TRANSACTION")
        con.execute("UPDATE items SET val = val + 1000, tag = 'upd_' || id::VARCHAR WHERE id % 4 = 0")
        assert _query_summary(con) == dirty_expected
        _assert_gpu_native(con, "update_dirty_agg")

        sample = con.execute(
            "SELECT id, val, tag FROM items WHERE id < 12 ORDER BY id"
        ).fetchall()
        expected_sample = [
            (
                i,
                val_ov.get(i, i * 10),
                tag_ov[i] if i in tag_ov else (None if i % 11 == 0 else f"tag_{i % 64}"),
            )
            for i in range(12)
        ]
        assert sample == expected_sample
        _assert_gpu_native(con, "update_dirty_point")

        # ROLLBACK restores pre-UPDATE values.
        con.execute("ROLLBACK")
        assert _query_summary(con) == base_expected
        _assert_gpu_native(con, "update_after_rollback")
        assert con.execute("SELECT COUNT(*) FROM items WHERE tag LIKE 'upd_%'").fetchone() == (0,)
    finally:
        con.close()


def test_mvcc_commit_and_checkpoint_epoch_refresh(tmp_path: Path) -> None:
    """COMMIT + CHECKPOINT must bump CommittedEpoch and refresh resident GPU cache cleanly."""
    db_path = tmp_path / "mvcc_checkpoint.db"
    n_rows = 4096
    _create_checkpointed_table(db_path, n_rows=n_rows)
    base_ids = list(range(n_rows))
    base_expected = _expected_summary(base_ids)

    device = _GPU_DEVICE
    assert device is not None
    con = tenzza.connect(str(db_path), mode="gpu", device=device, require_native=True, cpu_threads=2)
    try:
        # Epoch 0: warm resident cache.
        assert _query_summary(con) == base_expected
        _assert_gpu_native(con, "epoch0")

        # Mutate (INSERT + DELETE + UPDATE) and COMMIT (still uncheckpointed WAL).
        con.execute("BEGIN TRANSACTION")
        con.execute("DELETE FROM items WHERE id < 200")
        con.execute("UPDATE items SET val = val + 50 WHERE id >= 200 AND id < 600")
        con.execute(
            """
            INSERT INTO items
            SELECT (5000 + i)::INTEGER, (i % 16)::INTEGER, ((5000 + i) * 10)::BIGINT, 'ep1_' || i::VARCHAR
            FROM range(100) t(i)
            """
        )
        con.execute("COMMIT")

        kept_ids = list(range(200, n_rows))
        val_ov_1 = {i: i * 10 + 50 for i in range(200, 600)}
        s1 = _expected_summary(kept_ids, val_overrides=val_ov_1)
        ep1_expected = (
            s1[0] + 100,
            s1[1] + sum((5000 + i) * 10 for i in range(100)),
            s1[2] + 100,
        )
        assert _query_summary(con) == ep1_expected
        _assert_gpu_native(con, "post_commit_pre_checkpoint")

        # CHECKPOINT flushes WAL -> new clean CommittedEpoch; resident store must see ep1_expected.
        con.execute("CHECKPOINT")
        assert _query_summary(con) == ep1_expected
        _assert_gpu_native(con, "post_checkpoint_epoch1")

        # Second mutation + CHECKPOINT cycle to prove stale epoch1 cache is never reused.
        con.execute("UPDATE items SET val = val + 7 WHERE id >= 5000")
        con.execute("CHECKPOINT")
        ep2_expected = (ep1_expected[0], ep1_expected[1] + 700, ep1_expected[2])
        assert _query_summary(con) == ep2_expected
        _assert_gpu_native(con, "post_checkpoint_epoch2")
    finally:
        con.close()


def test_mvcc_multi_connection_isolation(tmp_path: Path) -> None:
    """Uncommitted DML on conn A must be invisible to conn B; snapshot isolation holds across commits."""
    db_path = tmp_path / "mvcc_multi_conn.db"
    n_rows = 2048
    _create_checkpointed_table(db_path, n_rows=n_rows)
    base_ids = list(range(n_rows))
    base_expected = _expected_summary(base_ids)

    device = _GPU_DEVICE
    assert device is not None
    con_a = tenzza.connect(str(db_path), mode="gpu", device=device, require_native=True, cpu_threads=2)
    con_b = tenzza.connect(str(db_path), mode="gpu", device=device, require_native=True, cpu_threads=2)
    try:
        # Both connections warm resident cache on committed baseline.
        assert _query_summary(con_a) == base_expected
        assert _query_summary(con_b) == base_expected

        # Conn A starts uncommitted INSERT + DELETE + UPDATE.
        con_a.execute("BEGIN TRANSACTION")
        con_a.execute("DELETE FROM items WHERE id < 50")
        con_a.execute("UPDATE items SET val = val + 200 WHERE id >= 50 AND id < 150")
        con_a.execute(
            "INSERT INTO items SELECT (3000 + i)::INTEGER, 1, 9999::BIGINT, 'txA' FROM range(10) t(i)"
        )
        s_a = _expected_summary(
            list(range(50, n_rows)),
            val_overrides={i: i * 10 + 200 for i in range(50, 150)},
        )
        tx_a_expected = (s_a[0] + 10, s_a[1] + 10 * 9999, s_a[2] + 10)

        # Conn A sees its own uncommitted changes; Conn B sees ONLY committed baseline (no dirty read).
        assert _query_summary(con_a) == tx_a_expected
        _assert_gpu_native(con_a, "multi_conn_a_dirty")
        assert _query_summary(con_b) == base_expected
        _assert_gpu_native(con_b, "multi_conn_b_isolated")

        # Conn B opens a snapshot transaction BEFORE Conn A commits.
        con_b.execute("BEGIN TRANSACTION")
        assert _query_summary(con_b) == base_expected

        # Conn A commits; Conn B's active snapshot MUST still see baseline.
        con_a.execute("COMMIT")
        assert _query_summary(con_b) == base_expected
        _assert_gpu_native(con_b, "multi_conn_b_snapshot")

        # Once Conn B finishes its snapshot tx, it must immediately observe Conn A's committed state.
        con_b.execute("COMMIT")
        assert _query_summary(con_b) == tx_a_expected
        _assert_gpu_native(con_b, "multi_conn_b_post_commit")
    finally:
        con_b.close()
        con_a.close()


def _build_tzdb_companion_db(base_dir: Path, stem: str, n_rows: int, device: str) -> Path:
    db_path = base_dir / f"{stem}.db"
    tzdb_path = base_dir / f"{stem}.tzdb"
    _create_checkpointed_table(db_path, n_rows=n_rows)
    writer = tenzza.connect(str(db_path), mode="auto", device=device, cpu_threads=2)
    try:
        res = writer.execute(
            "SELECT * FROM tenzza_write_tzdb(?, 'items', 'SELECT * FROM items', 'auto')",
            [str(tzdb_path)],
        ).fetchone()
        assert res is not None and int(res[0]) == n_rows
    finally:
        writer.close()
    assert tzdb_path.is_file() and tzdb_path.stat().st_size > 0
    return db_path


def test_mvcc_tzdb_companion_dirty_tx(tmp_path: Path) -> None:
    """Uncommitted DELETE/UPDATE/INSERT on fresh .tzdb-attached DBs never read stale .tzdb data."""
    n_rows = 4096
    base_ids = list(range(n_rows))
    base_expected = _expected_summary(base_ids)
    device = _GPU_DEVICE
    assert device is not None

    # 1. Fresh DB: verify .tzdb companion active, then uncommitted DELETE + ROLLBACK.
    db_del = _build_tzdb_companion_db(tmp_path, "comp_del", n_rows, device)
    con_del = tenzza.connect(str(db_del), mode="gpu", device=device, require_native=True, cpu_threads=2)
    try:
        assert _query_summary(con_del) == base_expected
        _assert_gpu_native(con_del, "tzdb_comp_del_clean")
        st_before = tenzza.storage_stats(con_del)
        assert st_before.get("storage_backend") == "tzdb", f"Expected tzdb before DELETE: {st_before}"

        con_del.execute("BEGIN TRANSACTION")
        con_del.execute("DELETE FROM items WHERE id < 256")
        del_expected = _expected_summary(list(range(256, n_rows)))
        assert _query_summary(con_del) == del_expected
        _assert_gpu_native(con_del, "tzdb_comp_dirty_delete")
        assert con_del.execute("SELECT COUNT(*) FROM items WHERE id < 256").fetchone() == (0,)
        con_del.execute("ROLLBACK")
        assert _query_summary(con_del) == base_expected
    finally:
        con_del.close()

    # 2. Fresh DB: verify .tzdb companion active, then uncommitted UPDATE + ROLLBACK.
    db_upd = _build_tzdb_companion_db(tmp_path, "comp_upd", n_rows, device)
    con_upd = tenzza.connect(str(db_upd), mode="gpu", device=device, require_native=True, cpu_threads=2)
    try:
        assert _query_summary(con_upd) == base_expected
        _assert_gpu_native(con_upd, "tzdb_comp_upd_clean")
        st_before = tenzza.storage_stats(con_upd)
        assert st_before.get("storage_backend") == "tzdb", f"Expected tzdb before UPDATE: {st_before}"

        con_upd.execute("BEGIN TRANSACTION")
        con_upd.execute("UPDATE items SET val = val + 500, tag = 'tz_upd' WHERE id < 100")
        upd_expected = _expected_summary(
            base_ids,
            val_overrides={i: i * 10 + 500 for i in range(100)},
            tag_overrides={i: "tz_upd" for i in range(100)},
        )
        assert _query_summary(con_upd) == upd_expected
        _assert_gpu_native(con_upd, "tzdb_comp_dirty_update")
        con_upd.execute("ROLLBACK")
        assert _query_summary(con_upd) == base_expected
    finally:
        con_upd.close()

    # 3. Fresh DB: verify .tzdb companion active, then uncommitted INSERT + ROLLBACK.
    db_ins = _build_tzdb_companion_db(tmp_path, "comp_ins", n_rows, device)
    con_ins = tenzza.connect(str(db_ins), mode="gpu", device=device, require_native=True, cpu_threads=2)
    try:
        assert _query_summary(con_ins) == base_expected
        _assert_gpu_native(con_ins, "tzdb_comp_ins_clean")
        st_before = tenzza.storage_stats(con_ins)
        assert st_before.get("storage_backend") == "tzdb", f"Expected tzdb before INSERT: {st_before}"

        con_ins.execute("BEGIN TRANSACTION")
        con_ins.execute(
            "INSERT INTO items SELECT (9000 + i)::INTEGER, 0, 1234::BIGINT, 'tz_ins' FROM range(64) t(i)"
        )
        ins_expected = (base_expected[0] + 64, base_expected[1] + 64 * 1234, base_expected[2] + 64)
        assert _query_summary(con_ins) == ins_expected
        _assert_gpu_native(con_ins, "tzdb_comp_dirty_insert")
        con_ins.execute("ROLLBACK")
        assert _query_summary(con_ins) == base_expected
        _assert_gpu_native(con_ins, "tzdb_comp_restored")
    finally:
        con_ins.close()


def test_mvcc_tzdb_zero_row_companion_shell_under_streaming_morsels(tmp_path: Path) -> None:
    """P0-3 regression: 0-row .tzdb shell must never lose rows under explicit morsel rows or tight VRAM."""
    src_db = tmp_path / "src_65k.db"
    shell_db = tmp_path / "shell_65k.db"
    tzdb_path = tmp_path / "shell_65k.tzdb"
    n_rows = 65536
    _create_checkpointed_table(src_db, n_rows=n_rows)
    base_expected = _expected_summary(list(range(n_rows)))

    # Create strictly 0-row schema-only DuckDB companion shell.
    sh = duckdb.connect(str(shell_db), config={"threads": "2"})
    try:
        sh.execute("CREATE TABLE items (id INTEGER, grp INTEGER, val BIGINT, tag VARCHAR)")
        sh.execute("CHECKPOINT")
    finally:
        sh.close()

    device = _GPU_DEVICE
    assert device is not None
    writer = tenzza.connect(str(src_db), mode="auto", device=device, read_only=True, cpu_threads=2)
    try:
        res = writer.execute(
            "SELECT * FROM tenzza_write_tzdb(?, 'items', 'SELECT * FROM items', 'auto')",
            [str(tzdb_path)],
        ).fetchone()
        assert res is not None and int(res[0]) == n_rows
    finally:
        writer.close()

    # 1. Explicit SET tenzza_morsel_rows on 0-row .tzdb companion shell (scan, filter, grouped agg).
    con = tenzza.connect(str(shell_db), mode="gpu", device=device, require_native=True, read_only=True, cpu_threads=2)
    try:
        con.execute("SET tenzza_morsel_rows = 8192")
        assert _query_summary(con) == base_expected
        _assert_gpu_native(con, "shell_morsel_agg")
        assert tenzza.storage_stats(con).get("storage_backend") == "tzdb"

        filt_rows = con.execute(
            "SELECT id, val FROM items WHERE id < 20 ORDER BY id"
        ).fetchall()
        assert filt_rows == [(i, i * 10) for i in range(20)]
        _assert_gpu_native(con, "shell_morsel_filter")

        grp_rows = con.execute(
            "SELECT grp, COUNT(*)::BIGINT, SUM(val)::BIGINT FROM items GROUP BY grp ORDER BY grp"
        ).fetchall()
        exp_grp = [
            (g, n_rows // 16, sum(i * 10 for i in range(g, n_rows, 16)))
            for g in range(16)
        ]
        assert grp_rows == exp_grp
        _assert_gpu_native(con, "shell_morsel_grouped")
    finally:
        con.close()

    # 2. Tight TENZZA_VRAM_BUDGET_MB subprocess on the same 0-row .tzdb companion shell.
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    work_pp = f"{PROJECT_ROOT / 'python'}:{PROJECT_ROOT}"
    env["PYTHONPATH"] = f"{work_pp}:{existing_pp}" if existing_pp else work_pp
    env["TENZZA_VRAM_BUDGET_MB"] = "256"
    code = f"""
import tenzza
con = tenzza.connect({str(shell_db)!r}, mode="gpu", device={device!r}, require_native=True, read_only=True, cpu_threads=2)
row = con.execute("SELECT COUNT(*)::BIGINT, SUM(val)::BIGINT, COUNT(tag)::BIGINT FROM items").fetchone()
assert row == {base_expected!r}, f"0-row .tzdb shell lost rows under tight VRAM: {{row}} != {base_expected!r}"
st = tenzza.storage_stats(con)
assert st.get("storage_backend") == "tzdb", st
con.close()
print("ZERO_ROW_TZDB_SHELL_TIGHT_VRAM_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(PROJECT_ROOT),
        env=env,
        text=True,
        capture_output=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert "ZERO_ROW_TZDB_SHELL_TIGHT_VRAM_OK" in proc.stdout
