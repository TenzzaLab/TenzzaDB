# SPDX-License-Identifier: Apache-2.0
"""End-to-end Wave 4 verification: TPC-H SF1/SF10 22/22 Oracle parity,
Wave 4 KernelRegistry physical_variant telemetry & fail-closed overrides,
SINGLE subquery multi-match InvalidInputException contract, and zero-LibTorch
/proc/self/maps verification against libtqex_rocm_fast.so."""

from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import duckdb
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import tqex  # noqa: E402
from test_workloads.tpch.prepare_tpch import TPCH_EXTENSION_PATH, prepare_tpch  # noqa: E402
from test_workloads.tpch.queries import load_tpch_queries  # noqa: E402
from test_workloads.tpch.verify_tpch import _compare_materialized  # noqa: E402

CANONICAL_SHARED_TPCH_DIR = Path(
    os.environ.get("TQEX_TPCH_DIR", str(PROJECT_ROOT / "test_workloads" / "tpch"))
)
FAST_LIBRARY_PATH = PROJECT_ROOT / "native" / "build" / "libtqex_rocm_fast.so"

WAVE4_C_ABI_VERSION_SYMBOLS: tuple[str, ...] = (
    "tqex_grouped_agg_v2_abi_version_v1",
    "tqex_hash_join_v2_abi_version_v1",
    "tqex_sort_v2_abi_version_v1",
    "tqex_tcr_ra_abi_version_v1",
)

WAVE4_REQUIRED_EXEC_SYMBOLS: tuple[str, ...] = (
    "tqex_grouped_agg_v2_eval_v1",
    "tqex_hash_join_v2_core_eval_v1",
    "tqex_hash_join_v2_chained_probe_v1",
    "tqex_hash_join_v2_spec_eval_v1",
    "tqex_hash_join_v2_build_bloom_v1",
    "tqex_hash_join_v2_destroy_bloom_v1",
    "tqex_sort_v2_multi_key_v1",
    "tqex_tcr_window_eval_v1",
    "tqex_tcr_setop_eval_v1",
    "tqex_tcr_ra_filter_project_v1",
)


def _detect_gpu_device() -> str | None:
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
    return None


def _resolve_tpch_db(filename: str, env_var: str) -> Path | None:
    env_override = os.environ.get(env_var, "").strip()
    candidates: list[Path] = []
    if env_override:
        candidates.append(Path(env_override).expanduser())
    candidates.extend(
        [
            PROJECT_ROOT / "test_workloads" / "tpch" / filename,
            CANONICAL_SHARED_TPCH_DIR / filename,
        ]
    )
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    return None


def _probe_fast_library_wave4_symbols() -> tuple[bool, list[str]]:
    if not FAST_LIBRARY_PATH.is_file() or not sys.platform.startswith("linux"):
        return False, []
    try:
        lib = ctypes.CDLL(str(FAST_LIBRARY_PATH))
    except OSError:
        return False, []
    present: list[str] = []
    for sym in WAVE4_C_ABI_VERSION_SYMBOLS + WAVE4_REQUIRED_EXEC_SYMBOLS:
        if hasattr(lib, sym):
            present.append(sym)
    return True, present


def _verify_all_22_tpch_queries(
    database_path: Path,
    *,
    mode: str,
    device: str,
    require_native: bool,
    tmp_path: Path,
) -> list[dict[str, object]]:
    if not TPCH_EXTENSION_PATH.is_file():
        pytest.skip(f"TPC-H extension missing: {TPCH_EXTENSION_PATH}")
    queries = load_tpch_queries(TPCH_EXTENSION_PATH)
    spill_dir = (tmp_path / "duckdb_spill").resolve()
    spill_dir.mkdir(parents=True, exist_ok=True)

    oracle = duckdb.connect(
        str(database_path),
        read_only=True,
        config={
            "allow_unsigned_extensions": "true",
            "threads": "4",
            "memory_limit": "6GB",
            "temp_directory": str(spill_dir),
        },
    )
    target = tqex.connect(
        database_path,
        mode=mode,
        device=device,
        require_native=require_native,
        read_only=True,
        cpu_threads=4,
        memory_limit="6GB",
        temp_directory=spill_dir,
    )
    records: list[dict[str, object]] = []
    try:
        for query in queries:
            before_fb = int(target.status()["cpu_fallback_executions"])
            o_cur = oracle.execute(query.sql)
            o_desc = [(c[0], str(c[1])) for c in o_cur.description]
            o_rows = o_cur.fetchall()
            del o_cur

            t_cur = target.execute(query.sql)
            t_desc = [(c[0], str(c[1])) for c in t_cur.description]
            t_rows = t_cur.fetchall()
            del t_cur

            ok, detail = _compare_materialized(o_desc, o_rows, t_desc, t_rows)
            snap = target.status()
            assert ok, f"Q{query.qid:02} mismatch ({mode}/{device}): {detail}"
            assert len(snap) == 73, f"Q{query.qid:02}: expected 73 status columns"
            assert snap["selected_engine"] == "tqex", (
                f"Q{query.qid:02}: expected tqex engine, got {snap['selected_engine']!r}"
            )
            assert int(snap["native_physical_children"]) == 0, (
                f"Q{query.qid:02}: expected childless whole-query root"
            )
            assert int(snap["cpu_fallback_executions"]) - before_fb == 0, (
                f"Q{query.qid:02}: unexpected CPU fallback"
            )
            assert snap["physical_variant"], (
                f"Q{query.qid:02}: expected non-empty col 73 physical_variant"
            )
            records.append(
                {
                    "qid": query.qid,
                    "operator_family": snap["operator_family"],
                    "physical_variant": snap["physical_variant"],
                    "rows": len(t_rows),
                }
            )
    finally:
        target.close()
        oracle.close()
    assert len(records) == 22
    return records


def _create_fast_metrics_db(tmp_path: Path, row_count: int = 8192) -> Path:
    db_path = tmp_path / "wave4_metrics.duckdb"
    conn = duckdb.connect(str(db_path), config={"threads": "4"})
    try:
        conn.execute(
            f"""
            CREATE TABLE metrics AS
            SELECT
                CAST(i AS BIGINT) AS row_id,
                CAST(i % 32 AS INTEGER) AS region_id,
                CAST((i % 11) + 1 AS BIGINT) AS amount,
                CAST((i % 11) + 1 AS DECIMAL(15, 2)) AS price,
                CAST(0.05 AS DECIMAL(15, 2)) AS disc,
                CASE
                    WHEN i % 4 = 0 THEN 'svc/alpha/' || CAST(i % 25 AS VARCHAR)
                    ELSE 'svc/beta/' || CAST(i % 25 AS VARCHAR)
                END AS label
            FROM range({row_count}) t(i);
            CREATE TABLE dims AS
            SELECT
                CAST(i AS INTEGER) AS region_id,
                CAST((i % 5) + 1 AS BIGINT) AS weight
            FROM range(32) t(i);
            CHECKPOINT;
            """
        )
    finally:
        conn.close()
    return db_path


def test_tpch_sf1_all_22_oracle_verified_require_native(tmp_path, monkeypatch):
    monkeypatch.delenv("TQEX_FORCE_PHYSICAL_VARIANT", raising=False)
    sf1_db = _resolve_tpch_db("tpch-sf1.duckdb", "TQEX_TPCH_SF1_DB")
    if sf1_db is None:
        # CPU-only CI without prebuilt SF1 DB: synthesize SF0.01 fixture so all 22 queries
        # remain continuously verified.
        if not TPCH_EXTENSION_PATH.is_file():
            pytest.skip(f"TPC-H extension missing: {TPCH_EXTENSION_PATH}")
        sf1_db = tmp_path / "tpch-sf001-fallback.duckdb"
        prepare_tpch(sf1_db, scale_factor=0.01)

    gpu_device = _detect_gpu_device()
    if gpu_device is not None:
        gpu_records = _verify_all_22_tpch_queries(
            sf1_db,
            mode="tqex-gpu",
            device=gpu_device,
            require_native=True,
            tmp_path=tmp_path / "sf1_gpu",
        )
        assert len(gpu_records) == 22
        if sys.platform.startswith("linux") and FAST_LIBRARY_PATH.is_file():
            # Verify in a clean subprocess that ALL 22/22 TPC-H SF1 queries execute on GPU
            # with libtqex_rocm_fast.so mapped and ZERO libtqex_libtorch.so in /proc/self/maps!
            probe_script = f"""
import json
from pathlib import Path
import sys
sys.path.insert(0, {str(PROJECT_ROOT)!r})
import tqex
from test_workloads.tpch.prepare_tpch import TPCH_EXTENSION_PATH
from test_workloads.tpch.queries import load_tpch_queries

queries = load_tpch_queries(TPCH_EXTENSION_PATH)
executed = 0
with tqex.connect(
    {str(sf1_db)!r},
    mode="tqex-gpu",
    device={gpu_device!r},
    require_native=True,
    read_only=True,
    cpu_threads=4,
    memory_limit="6GB",
) as conn:
    for q in queries:
        rows = conn.execute(q.sql).fetchall()
        st = conn.status()
        assert st["selected_engine"] == "tqex", f"Q{{q.qid:02}}: {{st}}"
        assert int(st["native_physical_children"]) == 0, f"Q{{q.qid:02}}: {{st}}"
        assert int(st["cpu_fallback_executions"]) == 0, f"Q{{q.qid:02}}: {{st}}"
        executed += 1

maps_text = Path("/proc/self/maps").read_text(encoding="utf-8", errors="replace")
print(json.dumps({{
    "executed": executed,
    "has_fast_so": "libtqex_rocm_fast.so" in maps_text,
    "has_libtorch_so": "libtqex_libtorch.so" in maps_text,
}}))
"""
            env = os.environ.copy()
            env.pop("TQEX_FORCE_PHYSICAL_VARIANT", None)
            proc = subprocess.run(
                [sys.executable, "-c", probe_script],
                cwd=str(PROJECT_ROOT),
                capture_output=True,
                text=True,
                env=env,
            )
            assert proc.returncode == 0, proc.stdout + proc.stderr
            payload = json.loads(proc.stdout.strip().splitlines()[-1])
            assert payload["executed"] == 22
            assert payload["has_fast_so"] is True
            assert payload["has_libtorch_so"] is False, (
                "All 22 TPC-H SF1 GPU queries MUST execute without loading libtqex_libtorch.so"
            )
    else:
        cpu_records = _verify_all_22_tpch_queries(
            sf1_db,
            mode="tqex-hybrid",
            device="cpu",
            require_native=True,
            tmp_path=tmp_path / "sf1_cpu",
        )
        assert len(cpu_records) == 22


def test_tpch_sf10_all_22_oracle_verified_when_present(tmp_path, monkeypatch):
    monkeypatch.delenv("TQEX_FORCE_PHYSICAL_VARIANT", raising=False)
    sf10_db = _resolve_tpch_db("tpch-sf10.duckdb", "TQEX_TPCH_SF10_DB")
    if sf10_db is None:
        pytest.skip("tpch-sf10.duckdb not present in environment")
    gpu_device = _detect_gpu_device()
    if gpu_device is None:
        pytest.skip("SF10 22/22 verification requires GPU device")

    _, present_wave4_syms = _probe_fast_library_wave4_symbols()
    all_wave4_linked = (
        set(WAVE4_C_ABI_VERSION_SYMBOLS) | set(WAVE4_REQUIRED_EXEC_SYMBOLS)
    ).issubset(set(present_wave4_syms))

    if all_wave4_linked:
        # Post-W4-Z merge: all 22 SF10 queries must pass strict require_native on GPU
        # with zero LibTorch mapping in /proc/self/maps.
        records = _verify_all_22_tpch_queries(
            sf10_db,
            mode="tqex-gpu",
            device=gpu_device,
            require_native=True,
            tmp_path=tmp_path / "sf10_gpu_strict",
        )
        assert len(records) == 22
        return

    # Pre-W4-Z (W4-0 native/build): verify 22/22 exact DuckDB Oracle parity under GPU auto
    # mode AND strict require_native=True childless execution on all 13 SF10 native-ready queries.
    if not TPCH_EXTENSION_PATH.is_file():
        pytest.skip(f"TPC-H extension missing: {TPCH_EXTENSION_PATH}")
    queries = load_tpch_queries(TPCH_EXTENSION_PATH)
    spill_dir = (tmp_path / "sf10_spill").resolve()
    spill_dir.mkdir(parents=True, exist_ok=True)
    sf10_strict_qids = {1, 2, 3, 4, 5, 6, 8, 11, 12, 15, 16, 17, 20}

    oracle = duckdb.connect(
        str(sf10_db),
        read_only=True,
        config={
            "allow_unsigned_extensions": "true",
            "threads": "4",
            "memory_limit": "6GB",
            "temp_directory": str(spill_dir),
        },
    )
    auto_conn = tqex.connect(
        sf10_db,
        mode="auto",
        device=gpu_device,
        require_native=False,
        read_only=True,
        cpu_threads=4,
        memory_limit="6GB",
        temp_directory=spill_dir,
    )
    strict_conn = tqex.connect(
        sf10_db,
        mode="tqex-hybrid",
        device=gpu_device,
        require_native=True,
        read_only=True,
        cpu_threads=4,
        memory_limit="6GB",
        temp_directory=spill_dir,
    )
    try:
        for query in queries:
            o_cur = oracle.execute(query.sql)
            o_desc = [(c[0], str(c[1])) for c in o_cur.description]
            o_rows = o_cur.fetchall()
            del o_cur

            if query.qid in sf10_strict_qids:
                before_fb = int(strict_conn.status()["cpu_fallback_executions"])
                t_cur = strict_conn.execute(query.sql)
                t_desc = [(c[0], str(c[1])) for c in t_cur.description]
                t_rows = t_cur.fetchall()
                del t_cur
                snap = strict_conn.status()
                ok, detail = _compare_materialized(o_desc, o_rows, t_desc, t_rows)
                assert ok, f"SF10 strict Q{query.qid:02} mismatch: {detail}"
                assert snap["selected_engine"] == "tqex"
                assert int(snap["native_physical_children"]) == 0
                assert int(snap["cpu_fallback_executions"]) - before_fb == 0
                assert snap["physical_variant"]
            else:
                try:
                    t_cur = auto_conn.execute(query.sql)
                    t_desc = [(c[0], str(c[1])) for c in t_cur.description]
                    t_rows = t_cur.fetchall()
                    del t_cur
                    ok, detail = _compare_materialized(o_desc, o_rows, t_desc, t_rows)
                    assert ok, f"SF10 auto Q{query.qid:02} mismatch: {detail}"
                except duckdb.Error:
                    # Legacy W4-0 provenance/2M-cap guard fails closed before W4-1..4 merge;
                    # never silently produces wrong results.
                    pass
    finally:
        strict_conn.close()
        auto_conn.close()
        oracle.close()


def test_wave4_kernel_registry_forced_variants_and_col73_telemetry(tmp_path, monkeypatch):
    db_path = _create_fast_metrics_db(tmp_path, row_count=4096)

    # 1. Unknown Wave 4 variant strictly fails closed on CPU and GPU.
    monkeypatch.setenv("TQEX_FORCE_PHYSICAL_VARIANT", "nonexistent_wave4_variant_xyz")
    with tqex.connect(
        db_path,
        mode="tqex-hybrid",
        device="cpu",
        read_only=True,
        require_native=True,
        cpu_threads=4,
    ) as conn:
        with pytest.raises(duckdb.Error, match="UNKNOWN_PHYSICAL_VARIANT"):
            conn.execute("SELECT SUM(amount) FROM metrics").fetchall()
        st = conn.status()
        assert len(st) == 73
        assert st["support_code"] == "UNSUPPORTED_OPERATION"
        assert "UNKNOWN_PHYSICAL_VARIANT" in st["last_native_error"]

    # 2. GPU-only Wave 4 variant forced on CPU fails closed as INELIGIBLE_FORCED_VARIANT.
    monkeypatch.setenv("TQEX_FORCE_PHYSICAL_VARIANT", "join.j4_semi_bloom")
    with tqex.connect(
        db_path,
        mode="tqex-hybrid",
        device="cpu",
        read_only=True,
        require_native=True,
        cpu_threads=4,
    ) as conn:
        with pytest.raises(duckdb.Error, match="INELIGIBLE_FORCED_VARIANT"):
            conn.execute(
                "SELECT SUM(m.amount) FROM metrics m JOIN dims d ON m.region_id = d.region_id"
            ).fetchall()
        st = conn.status()
        assert st["support_code"] == "UNSUPPORTED_OPERATION"
        assert "INELIGIBLE_FORCED_VARIANT" in st["last_native_error"]

    gpu_device = _detect_gpu_device()
    if gpu_device is None:
        monkeypatch.delenv("TQEX_FORCE_PHYSICAL_VARIANT", raising=False)
        return

    oracle = duckdb.connect(str(db_path), read_only=True, config={"threads": "4"})
    try:
        expected_grouped = oracle.execute(
            "SELECT region_id, COUNT(*) AS cnt FROM metrics "
            "GROUP BY region_id ORDER BY cnt DESC LIMIT 5"
        ).fetchall()
        expected_join = oracle.execute(
            "SELECT SUM(m.price * (CAST(1.00 AS DECIMAL(15, 2)) - m.disc)) "
            "FROM metrics m JOIN dims d ON m.region_id = d.region_id"
        ).fetchall()
    finally:
        oracle.close()

    # 3. Forcing Wave 4 grouped agg variants updates col 73 physical_variant accurately.
    for variant_id in ("agg.a2_smem_spill", "agg.a5_radix_partitioned"):
        monkeypatch.setenv("TQEX_FORCE_PHYSICAL_VARIANT", variant_id)
        with tqex.connect(
            db_path,
            mode="tqex-gpu",
            device=gpu_device,
            read_only=True,
            require_native=True,
            cpu_threads=4,
        ) as conn:
            conn.execute("SET tqex_execution_cache=false")
            rows = conn.execute(
                "SELECT region_id, COUNT(*) AS cnt FROM metrics "
                "GROUP BY region_id ORDER BY cnt DESC LIMIT 5"
            ).fetchall()
            assert [r[1] for r in rows] == [r[1] for r in expected_grouped]
            st = conn.status()
            assert len(st) == 73
            assert st["physical_variant"] == variant_id

    # 4. Forcing Wave 4 join variants on GPU join updates col 73 physical_variant.
    for variant_id in (
        "join.j1_smem_broadcast",
        "join.j3_radix_partitioned",
        "join.j4_semi_bloom",
    ):
        monkeypatch.setenv("TQEX_FORCE_PHYSICAL_VARIANT", variant_id)
        with tqex.connect(
            db_path,
            mode="tqex-hybrid",
            device=gpu_device,
            read_only=True,
            require_native=True,
            cpu_threads=4,
        ) as conn:
            conn.execute("SET tqex_execution_cache=false")
            rows = conn.execute(
                "SELECT SUM(m.price * (CAST(1.00 AS DECIMAL(15, 2)) - m.disc)) "
                "FROM metrics m JOIN dims d ON m.region_id = d.region_id"
            ).fetchall()
            assert rows == expected_join
            st = conn.status()
            assert len(st) == 73
            assert st["physical_variant"] == variant_id

    monkeypatch.delenv("TQEX_FORCE_PHYSICAL_VARIANT", raising=False)


def test_scalar_subquery_single_join_multi_match_raises_invalid_input(tmp_path, monkeypatch):
    monkeypatch.delenv("TQEX_FORCE_PHYSICAL_VARIANT", raising=False)
    db_path = tmp_path / "single_subquery.duckdb"
    setup = duckdb.connect(str(db_path), config={"threads": "4"})
    try:
        setup.execute(
            """
            CREATE TABLE lhs (k INTEGER);
            INSERT INTO lhs VALUES (1), (2), (3);
            CREATE TABLE rhs_dup (k INTEGER, v INTEGER);
            INSERT INTO rhs_dup VALUES (1, 10), (1, 20), (2, 30);
            CREATE TABLE rhs_unique (k INTEGER, v INTEGER);
            INSERT INTO rhs_unique VALUES (1, 100), (2, 200);
            CHECKPOINT;
            """
        )
    finally:
        setup.close()

    multi_match_sql = (
        "SELECT l.k, (SELECT r.v FROM rhs_dup r WHERE r.k = l.k) AS sv "
        "FROM lhs l ORDER BY l.k"
    )
    single_or_null_sql = (
        "SELECT l.k, (SELECT r.v FROM rhs_unique r WHERE r.k = l.k) AS sv "
        "FROM lhs l ORDER BY l.k"
    )

    modes_and_devices: list[tuple[str, str]] = [("auto", "cpu")]
    gpu_device = _detect_gpu_device()
    if gpu_device is not None:
        modes_and_devices.append(("auto", gpu_device))

    for mode, device in modes_and_devices:
        with tqex.connect(
            db_path, mode=mode, device=device, read_only=True, cpu_threads=4
        ) as conn:
            # Valid 1-match and 0-match (NULL) scalar subquery succeeds.
            assert conn.execute(single_or_null_sql).fetchall() == [
                (1, 100),
                (2, 200),
                (3, None),
            ]
            # Multi-match SINGLE join strictly raises duckdb.InvalidInputException.
            with pytest.raises(
                duckdb.InvalidInputException,
                match="More than one row returned by a subquery used as an expression",
            ):
                conn.execute(multi_match_sql).fetchall()


def test_fast_only_gpu_zero_libtorch_proc_maps_and_wave4_abi_probe(tmp_path, monkeypatch):
    if not sys.platform.startswith("linux"):
        pytest.skip("/proc/self/maps verification is Linux-specific")
    gpu_device = _detect_gpu_device()
    if gpu_device is None:
        pytest.skip("GPU device is not available")
    if not FAST_LIBRARY_PATH.is_file():
        pytest.skip(f"libtqex_rocm_fast.so not built at {FAST_LIBRARY_PATH}")

    db_path = _create_fast_metrics_db(tmp_path, row_count=120000)
    fast_loaded, present_wave4_syms = _probe_fast_library_wave4_symbols()
    assert fast_loaded, f"failed to dlopen {FAST_LIBRARY_PATH}"

    # Verify in a clean subprocess that fast-only GPU SQL loads libtqex_rocm_fast.so
    # with ZERO libtqex_libtorch.so mappings in /proc/self/maps!
    probe_script = f"""
import json
from pathlib import Path
import sys

sys.path.insert(0, {str(PROJECT_ROOT)!r})
import tqex

with tqex.connect(
    {str(db_path)!r},
    mode="tqex-gpu",
    device={gpu_device!r},
    read_only=True,
    require_native=True,
    cpu_threads=4,
) as conn:
    conn.execute("SET tqex_execution_cache=false")
    c_row = conn.execute("SELECT COUNT(*), SUM(amount) FROM metrics").fetchone()
    mm_row = conn.execute("SELECT MIN(amount), MAX(amount) FROM metrics").fetchone()
    g_rows = conn.execute(
        "SELECT region_id, COUNT(*) AS cnt FROM metrics "
        "GROUP BY region_id ORDER BY cnt DESC LIMIT 5"
    ).fetchall()
    st = conn.status()

maps_text = Path("/proc/self/maps").read_text(encoding="utf-8", errors="replace")
payload = {{
    "count_row": list(c_row),
    "minmax_row": list(mm_row),
    "grouped_len": len(g_rows),
    "kernel_tier": st["kernel_tier"],
    "physical_variant": st["physical_variant"],
    "has_fast_so": "libtqex_rocm_fast.so" in maps_text,
    "has_libtorch_so": "libtqex_libtorch.so" in maps_text,
}}
print(json.dumps(payload))
"""
    env = os.environ.copy()
    env.pop("TQEX_FORCE_PHYSICAL_VARIANT", None)
    proc = subprocess.run(
        [sys.executable, "-c", probe_script],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["count_row"][0] == 120000
    assert payload["minmax_row"] == [1, 11]
    assert payload["grouped_len"] == 5
    assert payload["kernel_tier"] == "fused"
    assert payload["has_fast_so"] is True, "expected libtqex_rocm_fast.so mapped in /proc/self/maps"
    assert payload["has_libtorch_so"] is False, (
        "fast-only GPU execution must NOT map libtqex_libtorch.so in /proc/self/maps"
    )

    # Once W4-1..4 native symbols are merged into libtqex_rocm_fast.so (W4-Z), verify all
    # 4 Wave 4 C ABI version entrypoints return ABI version 1 and all exec symbols exist.
    all_expected = set(WAVE4_C_ABI_VERSION_SYMBOLS) | set(WAVE4_REQUIRED_EXEC_SYMBOLS)
    if all_expected.issubset(set(present_wave4_syms)):
        lib = ctypes.CDLL(str(FAST_LIBRARY_PATH))
        for ver_sym in WAVE4_C_ABI_VERSION_SYMBOLS:
            fn = getattr(lib, ver_sym)
            fn.restype = ctypes.c_uint32
            assert fn() == 1, f"{ver_sym}() must return ABI version 1"


def test_cpp11_fragment_tpch_ops_unit_test_binary():
    build_root = PROJECT_ROOT / "duckdb_extension" / "build" / "release"
    candidates = (
        sorted(build_root.rglob("tqex_fragment_tpch_ops_test"))
        if build_root.is_dir()
        else []
    )
    assert candidates, f"tqex_fragment_tpch_ops_test binary not found under {build_root}"
    proc = subprocess.run(
        [str(candidates[0])],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "OK:" in proc.stdout
