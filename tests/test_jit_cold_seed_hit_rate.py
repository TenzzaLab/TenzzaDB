# SPDX-License-Identifier: Apache-2.0
"""Slice P1-6 / AC-3.3: Expanded offline seed catalog, cold seed hit-rate (>= 85%),
and 30/30 consecutive rapid-exit subprocess stability verification.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import time
from typing import Any

import duckdb
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "python"), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

PREWARM_BIN = REPO_ROOT / "engine" / "build" / "tenzza_jit_prewarm"
ENGINE_LIB = REPO_ROOT / "engine" / "build" / "libtenzza_engine.so"
EXTENSION_BIN = (
    REPO_ROOT / "extension" / "build" / "release" / "extension" / "tenzza" / "tenzza.duckdb_extension"
)


def _detect_gpu_device() -> str | None:
    raw = os.environ.get("TENZZA_TEST_DEVICE", "").strip().lower()
    if raw == "cpu":
        return None
    if raw:
        m = re.fullmatch(r"(?:cuda|gpu|rocm|hip):(\d+)", raw)
        if m:
            return f"cuda:{m.group(1)}" if raw.startswith("cuda:") else f"gpu:{m.group(1)}"
    try:
        from tenzza._probe import detect_gpu_device, find_engine_library

        return detect_gpu_device() if find_engine_library() is not None else None
    except Exception:
        return None


_GPU_DEVICE = _detect_gpu_device()
_REQUIRES_GPU = pytest.mark.skipif(
    _GPU_DEVICE is None or not PREWARM_BIN.is_file() or not ENGINE_LIB.is_file(),
    reason="Cold seed hit-rate GPU tests require built tenzza_jit_prewarm, libtenzza_engine.so, and GPU",
)


def _base_subproc_env(extra: dict[str, str | None]) -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{REPO_ROOT / 'python'}:{REPO_ROOT}"
    env["TENZZA_PROJECT_ROOT"] = str(REPO_ROOT)
    env["TENZZA_ENGINE_LIBRARY"] = str(ENGINE_LIB)
    if EXTENSION_BIN.is_file():
        env["TENZZA_EXTENSION_PATH"] = str(EXTENSION_BIN)
    for k in (
        "TENZZA_JIT_DISK_CACHE",
        "TENZZA_JIT_SEED_CACHE",
        "TENZZA_JIT_DISK_CACHE_DIR",
        "TENZZA_JIT_SEED_DIR",
        "TENZZA_JIT_DISK_CACHE_CLEAR",
        "TENZZA_JIT_SYNC_COMPILE",
        "TENZZA_E5_SYNC_COMPILE",
        "TENZZA_JIT_SYNC",
        "TENZZA_FORCE_VARIANT",
        "TENZZA_DISABLE_SPECIALIZATIONS",
    ):
        env.pop(k, None)
    for k, v in extra.items():
        if v is None:
            env.pop(k, None)
        else:
            env[k] = v
    return env


def _prewarm_into(seed_dir: Path) -> list[Path]:
    proc = subprocess.run(
        [str(PREWARM_BIN), "--arch", "auto", "--out-dir", str(seed_dir), "--jobs", "8"],
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert proc.returncode == 0, f"tenzza_jit_prewarm failed:\n{proc.stdout}\n{proc.stderr}"
    bins = sorted(seed_dir.rglob("*.bin"))
    assert len(bins) >= 115, f"Expected >= 115 prewarmed .bin files, found {len(bins)}"
    return bins


def _build_analytical_db(db_path: Path, n_rows: int = 65_536) -> None:
    con = duckdb.connect(str(db_path), config={"threads": "2"})
    try:
        con.execute(
            f"""
            CREATE TABLE ledger_t AS
            SELECT
                i::BIGINT AS id,
                (i % 16)::INTEGER AS g1,
                (i % 8)::INTEGER AS g2,
                (i % 4)::INTEGER AS g3,
                (i % 2)::INTEGER AS g4,
                (i % 100)::INTEGER AS a,
                ((i * 7) % 100)::INTEGER AS b,
                ((i * 13) % 20)::INTEGER AS c,
                CASE WHEN i % 19 = 0 THEN NULL ELSE (i % 100)::INTEGER END AS a_null,
                (i % 1000)::BIGINT AS k_i64,
                ((i * 11) % 500)::BIGINT AS val,
                CASE WHEN i % 17 = 0 THEN NULL ELSE ((i * 11) % 500)::BIGINT END AS val_null,
                ((i % 200) * 0.5)::DOUBLE AS fval,
                ((i % 10) * 0.01)::DOUBLE AS disc,
                (DATE '2020-01-01' + CAST(i % 1095 AS INTEGER)) AS ev_date,
                ('grp_' || (i % 24)::VARCHAR) AS cat,
                (i % 32)::BIGINT AS dim_k
            FROM range({n_rows}) t(i);

            CREATE TABLE region_dim_t AS
            SELECT
                i::BIGINT AS dim_k,
                (i % 8)::INTEGER AS region_id,
                ((i + 1) * 10)::BIGINT AS weight
            FROM range(32) t(i);

            CHECKPOINT;
            """
        )
    finally:
        con.close()


def _val_eq(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, float) and isinstance(b, float):
        if math.isnan(a) and math.isnan(b):
            return True
        return math.isclose(a, b, rel_tol=1e-7, abs_tol=1e-7)
    return a == b


def _assert_rows_eq(actual: list[Any], expected: list[tuple[Any, ...]], label: str) -> None:
    assert len(actual) == len(expected), f"{label}: row count {len(actual)} != {len(expected)}"
    for ri, (ar, er) in enumerate(zip(actual, expected)):
        assert len(ar) == len(er), f"{label}: row {ri} width mismatch"
        for ci, (av, ev) in enumerate(zip(ar, er)):
            assert _val_eq(av, ev), f"{label}: row {ri} col {ci}: {av!r} != {ev!r}"


def test_prewarm_zero_rtc_dt_needed_and_expanded_catalog(tmp_path: Path) -> None:
    """Verify 0 RTC/GPU DT_NEEDED, >= 115 unique validated skeletons, and valid TZJC .bin output."""
    if not PREWARM_BIN.is_file():
        pytest.skip(f"Missing {PREWARM_BIN}; build engine first")

    out = subprocess.check_output(["readelf", "-d", str(PREWARM_BIN)], text=True)
    needed = re.findall(r"\(NEEDED\)\s+Shared library:\s+\[([^\]]+)\]", out)
    assert needed, f"No DT_NEEDED parsed from readelf -d:\n{out}"
    forbidden = [
        lib
        for lib in needed
        if re.search(r"nvrtc|hiprtc|cudart|libcuda\.so|amdhip64", lib, re.IGNORECASE)
    ]
    assert not forbidden, f"Forbidden RTC/GPU DT_NEEDED in tenzza_jit_prewarm: {forbidden}"

    dry = subprocess.run(
        [str(PREWARM_BIN), "--dry-run", "--verbose"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert dry.returncode == 0, f"dry-run failed:\n{dry.stdout}\n{dry.stderr}"
    hashes = re.findall(r"ir_hash=([a-z0-9_]+)", dry.stdout)
    assert len(hashes) >= 115, f"Expected >= 115 unique skeletons, got {len(hashes)}"
    assert len(hashes) == len(set(hashes)), "Duplicate ir_hash collision detected in catalog"
    prefixes = {h.split("_", 1)[0] + "_" for h in hashes}
    for req in ("e5expr_", "e5filt_", "e5agg_", "e5topn_", "e5scat_"):
        assert req in prefixes, f"Catalog missing required prefix {req} (got {prefixes})"

    if _GPU_DEVICE is None:
        return

    seed_dir = tmp_path / "seed"
    bins = _prewarm_into(seed_dir)
    assert len(bins) == len(hashes), f"Expected {len(hashes)} .bin files, got {len(bins)}"
    for b in bins:
        data = b.read_bytes()
        assert len(data) > 48 and data[:4] == b"TZJC", f"Invalid TZJC binary {b}"
        ver, arch_len, kname_len = struct.unpack_from("<III", data, 4)
        payload_size = struct.unpack_from("<Q", data, 16)[0]
        assert ver == 1 and arch_len > 0 and kname_len > 0 and payload_size > 0
        assert len(data) == 48 + arch_len + kname_len + payload_size


_CORPUS_SUBPROC_SCRIPT = r"""
import ctypes as ct
import json
import os
import sys
import tenzza


class JitStats(ct.Structure):
    _fields_ = [
        ("cache_hits", ct.c_uint64),
        ("cache_misses", ct.c_uint64),
        ("async_enqueued", ct.c_uint64),
        ("compile_succeeded", ct.c_uint64),
        ("compile_failed", ct.c_uint64),
        ("evictions", ct.c_uint64),
        ("resident_modules", ct.c_uint32),
        ("rtc_available", ct.c_uint32),
        ("total_compile_us", ct.c_uint64),
    ]


class MemArbStats(ct.Structure):
    _fields_ = [("u", ct.c_uint64 * 17), ("um", ct.c_uint8), ("p", ct.c_uint8 * 7)]


lib = ct.CDLL(os.environ["TENZZA_ENGINE_LIBRARY"])
lib.tenzza_expr_jit_stats.argtypes = [ct.POINTER(JitStats)]
lib.tenzza_expr_jit_stats.restype = ct.c_int32
lib.tenzza_mem_arbitrator_stats.argtypes = [ct.c_int32, ct.POINTER(MemArbStats)]
lib.tenzza_mem_arbitrator_stats.restype = ct.c_int32


def get_jit():
    s = JitStats()
    assert lib.tenzza_expr_jit_stats(ct.byref(s)) == 0
    return {
        "hits": int(s.cache_hits),
        "misses": int(s.cache_misses),
        "enqueued": int(s.async_enqueued),
        "compiled": int(s.compile_succeeded),
        "failed": int(s.compile_failed),
        "evictions": int(s.evictions),
        "resident": int(s.resident_modules),
        "compile_us": int(s.total_compile_us),
    }


db_path = sys.argv[1]
device = sys.argv[2]
dev_id = int(device.split(":")[1]) if ":" in device else 0
queries = json.loads(sys.argv[3])

init_st = get_jit()
assert init_st["resident"] == 0 and init_st["hits"] == 0 and init_st["misses"] == 0

con = tenzza.connect(db_path, mode="gpu", device=device, read_only=True, require_native=True, cpu_threads=2)
per_q = []
rows_out = {}
try:
    for label, sql in queries:
        b = get_jit()
        rows = con.execute(sql).fetchall()
        a = get_jit()
        rows_out[label] = [[(v.isoformat() if hasattr(v, "isoformat") else v) for v in r] for r in rows]
        per_q.append({
            "label": label,
            "dhits": a["hits"] - b["hits"],
            "dmisses": a["misses"] - b["misses"],
            "denq": a["enqueued"] - b["enqueued"],
            "dcomp": a["compiled"] - b["compiled"],
            "dres": a["resident"] - b["resident"],
        })
    status = tenzza.status(con)
    sstats = tenzza.storage_stats(con)
finally:
    con.close()

final_jit = get_jit()
arb = MemArbStats()
assert lib.tenzza_mem_arbitrator_stats(dev_id, ct.byref(arb)) == 0

print("RESULT_JSON:" + json.dumps({
    "per_q": per_q,
    "final_jit": final_jit,
    "cpu_fallbacks": int(status.get("cpu_fallback_executions", 0)),
    "storage_evictions": int(sstats.get("eviction_count", 0)),
    "query_live_vram_bytes": int(arb.u[4]),
    "rows": rows_out,
}))
"""


@_REQUIRES_GPU
def test_cold_seed_hit_rate_ge_85_percent(tmp_path: Path) -> None:
    """Fresh cold subprocess with prewarmed TENZZA_JIT_SEED_DIR and empty user cache must
    achieve >= 85% cold seed hit rate, 100% DuckDB 1.3.0 parity, 0 CPU fallbacks,
    0 evictions, and query_live_vram_bytes == 0.
    """
    if not EXTENSION_BIN.is_file():
        pytest.skip(f"Missing {EXTENSION_BIN}; build extension first")

    seed_dir = tmp_path / "seed"
    empty_user_dir = tmp_path / "empty_user_cache"
    empty_user_dir.mkdir()
    db_path = tmp_path / "analytical_corpus.duckdb"

    _prewarm_into(seed_dir)
    _build_analytical_db(db_path, n_rows=65_536)

    corpus: list[tuple[str, str]] = [
        ("filt_eq_i32", "SELECT id FROM ledger_t WHERE a = 42 ORDER BY id"),
        ("filt_ne_i32", "SELECT id FROM ledger_t WHERE a <> 0 ORDER BY id"),
        ("filt_gt_i32", "SELECT id FROM ledger_t WHERE a > 90 ORDER BY id"),
        ("filt_range_hl_i32", "SELECT id FROM ledger_t WHERE a >= 10 AND a < 30 ORDER BY id"),
        ("filt_range_cl_i32", "SELECT id FROM ledger_t WHERE a >= 10 AND a <= 25 ORDER BY id"),
        ("filt_range_cl_i64", "SELECT id FROM ledger_t WHERE k_i64 >= 100 AND k_i64 <= 200 ORDER BY id"),
        ("filt_range_f64", "SELECT id FROM ledger_t WHERE fval > 10.0 AND fval < 20.0 ORDER BY id"),
        ("filt_2col_i32", "SELECT id FROM ledger_t WHERE a > 80 AND b < 25 ORDER BY id"),
        ("filt_3col_i32", "SELECT id FROM ledger_t WHERE a >= 10 AND a < 60 AND b > 20 AND c = 3 ORDER BY id"),
        ("filt_in4_i32", "SELECT id FROM ledger_t WHERE a IN (1, 3, 7, 11) ORDER BY id"),
        ("filt_not_in4_i32", "SELECT id FROM ledger_t WHERE c NOT IN (1, 2, 3, 4) ORDER BY id LIMIT 32"),
        ("filt_is_not_null", "SELECT id FROM ledger_t WHERE a_null IS NOT NULL ORDER BY id LIMIT 32"),
        ("filt_is_null", "SELECT id FROM ledger_t WHERE a_null IS NULL ORDER BY id"),
        ("filt_extract_year", "SELECT id FROM ledger_t WHERE EXTRACT(YEAR FROM ev_date) = 2021 ORDER BY id"),
        ("filt_str_like_prefix", "SELECT id FROM ledger_t WHERE cat LIKE 'grp_1%' ORDER BY id"),
        ("proj_add1", "SELECT val + 1 FROM ledger_t"),
        ("proj_affine", "SELECT val * 3 + 7 FROM ledger_t"),
        ("agg_u_cnt_filt", "SELECT COUNT(*) FROM ledger_t WHERE a > 20"),
        ("agg_u_sum_filt", "SELECT SUM(val) FROM ledger_t WHERE a > 20"),
        ("agg_u_cnt_sum_avg_filt", "SELECT COUNT(*), SUM(val), AVG(val) FROM ledger_t WHERE a > 20"),
        ("agg_u_minmax_filt", "SELECT MIN(val), MAX(val) FROM ledger_t WHERE a > 20"),
        ("agg_u_6agg_filt", "SELECT COUNT(*), SUM(val), AVG(val), MIN(val), MAX(val), SUM(fval) FROM ledger_t WHERE a > 20"),
        ("agg_g_1k_filt_cnt", "SELECT g1, COUNT(*) FROM ledger_t WHERE a > 20 GROUP BY g1 ORDER BY g1"),
        ("agg_g_1k_filt_cnt_sum", "SELECT g1, COUNT(*), SUM(val) FROM ledger_t WHERE a > 20 GROUP BY g1 ORDER BY g1"),
        ("agg_g_1k_filt_cnt_sum_avg", "SELECT g1, COUNT(*), SUM(val), AVG(val) FROM ledger_t WHERE a > 20 GROUP BY g1 ORDER BY g1"),
        ("agg_g_1k_filt_cnt_sum_mm", "SELECT g1, COUNT(*), SUM(val), MIN(val), MAX(val) FROM ledger_t WHERE a > 20 GROUP BY g1 ORDER BY g1"),
        ("agg_g_1k_filt_f64_4agg", "SELECT g1, SUM(fval), AVG(fval), MIN(fval), MAX(fval) FROM ledger_t WHERE a > 20 GROUP BY g1 ORDER BY g1"),
        ("agg_g_1k_filt_6agg", "SELECT g1, COUNT(*), SUM(val), AVG(val), MIN(val), MAX(val), SUM(fval) FROM ledger_t WHERE a > 20 GROUP BY g1 ORDER BY g1"),
        ("agg_g_2k_filt_cnt_sum", "SELECT g1, g2, COUNT(*), SUM(val) FROM ledger_t WHERE a > 20 GROUP BY g1, g2 ORDER BY g1, g2"),
        ("agg_g_3k_filt_cnt_sum", "SELECT g1, g2, g3, COUNT(*), SUM(val) FROM ledger_t WHERE a > 20 GROUP BY g1, g2, g3 ORDER BY g1, g2, g3"),
        ("agg_g_4k_filt_cnt_sum", "SELECT g1, g2, g3, g4, COUNT(*), SUM(val) FROM ledger_t WHERE a > 20 GROUP BY g1, g2, g3, g4 ORDER BY g1, g2, g3, g4"),
        ("agg_g_1k_dict_filt", "SELECT cat, COUNT(*), SUM(val) FROM ledger_t WHERE a > 20 GROUP BY cat ORDER BY cat"),
        ("agg_g_1k_mulsub", "SELECT g1, SUM(fval * (1.0 - disc)) FROM ledger_t GROUP BY g1 ORDER BY g1"),
        ("topn_1k_i64_desc", "SELECT id, val FROM ledger_t ORDER BY val DESC NULLS LAST LIMIT 15"),
        ("topn_1k_i64_asc", "SELECT id, val FROM ledger_t ORDER BY val ASC NULLS LAST LIMIT 15"),
        ("topn_1k_i32_desc", "SELECT id, a FROM ledger_t ORDER BY a DESC NULLS LAST LIMIT 15"),
        ("topn_2k_i64", "SELECT id, val FROM ledger_t ORDER BY val DESC NULLS LAST, id ASC LIMIT 20"),
        ("topn_1k_f64", "SELECT id, fval FROM ledger_t ORDER BY fval DESC NULLS LAST LIMIT 15"),
        ("star_join_agg", "SELECT d.region_id, COUNT(*), SUM(f.val) FROM ledger_t f JOIN region_dim_t d ON f.dim_k = d.dim_k GROUP BY d.region_id ORDER BY d.region_id"),
    ]

    oracle_con = duckdb.connect(str(db_path), read_only=True, config={"threads": "2"})
    try:
        expected = {
            label: [
                tuple(v.isoformat() if hasattr(v, "isoformat") else v for v in r)
                for r in oracle_con.execute(sql).fetchall()
            ]
            for label, sql in corpus
        }
    finally:
        oracle_con.close()

    # Fresh isolated subprocess with empty user disk cache + prewarmed seed dir + async non-blocking mode.
    # (Per B5 isolation, TENZZA_JIT_DISK_CACHE=1 + empty TENZZA_JIT_DISK_CACHE_DIR isolates user disk
    # while allowing read-only seed lookup from TENZZA_JIT_SEED_DIR.)
    proc = subprocess.run(
        [sys.executable, "-c", _CORPUS_SUBPROC_SCRIPT, str(db_path), str(_GPU_DEVICE), json.dumps(corpus)],
        env=_base_subproc_env(
            {
                "TENZZA_JIT_DISK_CACHE": "1",
                "TENZZA_JIT_SEED_CACHE": "1",
                "TENZZA_JIT_DISK_CACHE_DIR": str(empty_user_dir),
                "TENZZA_JIT_SEED_DIR": str(seed_dir),
                "TENZZA_JIT_SYNC_COMPILE": "0",
                "TENZZA_E5_FUSED_AGG_MIN_ROWS": "16384",
            }
        ),
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert proc.returncode == 0, f"Corpus subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    line = next((ln for ln in reversed(proc.stdout.splitlines()) if ln.startswith("RESULT_JSON:")), None)
    assert line is not None, f"Missing RESULT_JSON:\n{proc.stdout}\n{proc.stderr}"
    data = json.loads(line[len("RESULT_JSON:") :])

    # 1. Exact DuckDB 1.3.0 parity across all corpus queries.
    for label, _ in corpus:
        _assert_rows_eq(data["rows"][label], expected[label], label)

    # 2. Zero CPU fallbacks, zero evictions, zero leaked query VRAM, zero compile errors.
    fj = data["final_jit"]
    assert data["cpu_fallbacks"] == 0, f"Unexpected CPU fallbacks: {data['cpu_fallbacks']}"
    assert data["storage_evictions"] == 0, f"Unexpected storage evictions: {data['storage_evictions']}"
    assert fj["evictions"] == 0, f"Unexpected JIT cache evictions: {fj}"
    assert fj["failed"] == 0, f"Unexpected JIT compile failures: {fj}"
    assert data["query_live_vram_bytes"] == 0, f"VRAM leak detected: {data['query_live_vram_bytes']}"

    # 3. Cold seed hit rate >= 85% (stage-level, lookup-level, and query-level).
    stage_queries = [q for q in data["per_q"] if (q["dhits"] > 0 or q["denq"] > 0)]
    assert len(stage_queries) >= 20, f"Expected >= 20 StageIR-dispatched queries, got {len(stage_queries)}: {data['per_q']}"
    q_seed_hits = sum(1 for q in stage_queries if q["dhits"] > 0 and q["denq"] == 0)
    query_hit_rate = q_seed_hits / len(stage_queries)

    unique_seed_hits = max(0, fj["resident"] - fj["compiled"])
    unique_cold_misses = fj["enqueued"]
    stage_denom = max(1, max(fj["misses"], unique_seed_hits + unique_cold_misses))
    stage_hit_rate = unique_seed_hits / stage_denom
    lookup_hit_rate = fj["hits"] / max(1, fj["hits"] + fj["enqueued"])

    print(
        f"[cold_seed_hit_rate] stage={stage_hit_rate:.1%} ({unique_seed_hits}/{stage_denom}), "
        f"lookup={lookup_hit_rate:.1%} ({fj['hits']}/{fj['hits'] + fj['enqueued']}), "
        f"query={query_hit_rate:.1%} ({q_seed_hits}/{len(stage_queries)}), "
        f"misses={fj['misses']}, compiled={fj['compiled']}"
    )
    assert stage_hit_rate >= 0.85, (
        f"Stage cold seed hit rate {stage_hit_rate:.1%} < 85% "
        f"(seed_hits={unique_seed_hits}, denom={stage_denom}, cold_misses={unique_cold_misses}); per_q={data['per_q']}"
    )
    assert lookup_hit_rate >= 0.85, (
        f"Lookup cold seed hit rate {lookup_hit_rate:.1%} < 85%; final_jit={fj}"
    )
    assert query_hit_rate >= 0.85, (
        f"Query cold seed hit rate {query_hit_rate:.1%} < 85% "
        f"({q_seed_hits}/{len(stage_queries)}); per_q={data['per_q']}"
    )


_RAPID_EXIT_SCRIPT = r"""
import sys
import tenzza

db_path = sys.argv[1]
device = sys.argv[2]
trial = int(sys.argv[3])

con = tenzza.connect(db_path, mode="gpu", device=device, read_only=True, require_native=True, cpu_threads=2)
for sql in (
    f"SELECT id FROM ledger_t WHERE a >= {trial % 20} AND a < {(trial % 20) + 35} ORDER BY id LIMIT 16",
    "SELECT g1, COUNT(*), SUM(val) FROM ledger_t GROUP BY g1 ORDER BY g1",
    f"SELECT COUNT(*), SUM(val * {2 + (trial % 5)} + k_i64) FROM ledger_t WHERE a > {10 + (trial % 30)}",
):
    rows = con.execute(sql).fetchall()
    assert len(rows) > 0
assert int(tenzza.status(con)["cpu_fallback_executions"]) == 0
con.close()
sys.exit(0)
"""


@_REQUIRES_GPU
def test_30_consecutive_rapid_exit_subprocesses(tmp_path: Path) -> None:
    """Spawn 30 consecutive fresh subprocesses exercising StageIR seed/compile/exec and
    exiting immediately via sys.exit(0) -> 30/30 rc == 0, 0 SIGSEGV, 0 hangs/timeouts.
    """
    if not EXTENSION_BIN.is_file():
        pytest.skip(f"Missing {EXTENSION_BIN}; build extension first")

    seed_dir = tmp_path / "seed"
    db_path = tmp_path / "rapid_exit.duckdb"
    _prewarm_into(seed_dir)
    _build_analytical_db(db_path, n_rows=20_480)

    for trial in range(30):
        # Fresh empty per-trial user cache dir ensures every single trial exercises live
        # cold async compile enqueue + immediate mid-compile teardown on sys.exit(0).
        trial_user_dir = tmp_path / f"rapid_user_{trial}"
        trial_user_dir.mkdir()
        env = _base_subproc_env(
            {
                "TENZZA_JIT_DISK_CACHE": "1",
                "TENZZA_JIT_SEED_CACHE": "1",
                "TENZZA_JIT_DISK_CACHE_DIR": str(trial_user_dir),
                "TENZZA_JIT_SEED_DIR": str(seed_dir),
                "TENZZA_JIT_SYNC_COMPILE": "0",
                "TENZZA_E5_FUSED_AGG_MIN_ROWS": "4096",
            }
        )
        t0 = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, "-c", _RAPID_EXIT_SCRIPT, str(db_path), str(_GPU_DEVICE), str(trial)],
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        elapsed_s = time.perf_counter() - t0
        assert proc.returncode == 0, (
            f"Rapid-exit trial {trial + 1}/30 failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
        assert elapsed_s < 5.0, (
            f"Rapid-exit trial {trial + 1}/30 stalled during exit: {elapsed_s:.3f}s >= 5.0s"
        )
