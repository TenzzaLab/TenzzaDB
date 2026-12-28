# SPDX-License-Identifier: LicenseRef-MITNAR-1.0
"""Regression tests for AQE scan resident passthrough and precomputed window scratch bounds."""

import json
import os
import shutil
import subprocess
import sys

import duckdb
import pytest

import tenzza
from tenzza._probe import detect_gpu_device


def _has_resident_passthrough_trigger(profile):
    return any(
        t.get("from_strategy") == "StreamingRowGroup"
        and t.get("to_strategy") == "WholeResident"
        and "[OWNER:AQE_RUNTIME]" in t.get("reason", "")
        for t in profile.get("aqe_triggers", [])
    )


def _has_compressed_cold_load_trigger(profile):
    return any(
        t.get("from_strategy") == "StreamingRowGroup"
        and t.get("to_strategy") == "WholeCompressedColdLoad"
        and "[OWNER:AQE_RUNTIME]" in t.get("reason", "")
        and "compressed_store_cold_load" in t.get("reason", "")
        for t in profile.get("aqe_triggers", [])
    )


@pytest.mark.skipif(sys.platform != "linux", reason="CUDA/HIP resident scan AQE")
@pytest.mark.parametrize("disabled", [False, True])
def test_resident_scan_aqe_passthrough_and_morsel_override(tmp_path, monkeypatch, disabled):
    device = os.getenv("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("GPU required")
    monkeypatch.delenv("TENZZA_VRAM_BUDGET_MB", raising=False)
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(int(disabled)))

    rows = 1 << 22
    db = str(tmp_path / "scan_aqe.db")
    q_unfiltered_rollup = """
        SELECT count(*), sum(n), min(n), max(n), sum(grp)
        FROM (SELECT grp, count(*) AS n FROM items GROUP BY ROLLUP(grp)) g
    """
    q_post_scan_filter_rollup = """
        SELECT count(*), sum(n), sum(sval), sum(grp)
        FROM (
            SELECT grp, count(*) AS n, sum(val) AS sval
            FROM items
            WHERE (id % 5) != 0
            GROUP BY ROLLUP(grp)
        ) g
    """
    q_table_filtered_rollup = """
        SELECT count(*), sum(n), sum(sval)
        FROM (
            SELECT grp, count(*) AS n, sum(val) AS sval
            FROM items
            WHERE id >= 100000 AND id < 1500000
            GROUP BY ROLLUP(grp)
        ) g
    """
    q_rowid_scan = """
        SELECT count(*), sum(rowid), sum(val)
        FROM items
        WHERE rowid < 100000
    """

    with duckdb.connect(db, config={"threads": 2}) as cpu:
        cpu.execute(
            f"""
            CREATE TABLE items AS SELECT
                i AS id,
                (i % 630117) * 2147483659 AS grp,
                CASE WHEN i % 13 != 0 THEN (i % 100019) * 17 END AS val
            FROM range({rows}) s(i)
            """
        )
        exp_unfiltered = cpu.execute(q_unfiltered_rollup).fetchall()
        exp_post_filter = cpu.execute(q_post_scan_filter_rollup).fetchall()
        exp_table_filter = cpu.execute(q_table_filtered_rollup).fetchall()
        exp_rowid = cpu.execute(q_rowid_scan).fetchall()

    # Run the TENZZA_VRAM_BUDGET_MB-sensitive GPU assertions in a clean subprocess so
    # store_live_bytes reflects only `items` and is never inflated by prior tests in the
    # same pytest process.
    worker = """
import json
import os
import sys
import tenzza

cfg = json.loads(sys.argv[1])
db = cfg["db"]
device = cfg["device"]
disabled = cfg["disabled"]
rows = cfg["rows"]

def _norm_rows(rs):
    return [[[type(v).__name__, str(v)] for v in r] for r in rs]

def _has_resident_passthrough_trigger(profile):
    return any(
        t.get("from_strategy") == "StreamingRowGroup"
        and t.get("to_strategy") == "WholeResident"
        and "[OWNER:AQE_RUNTIME]" in t.get("reason", "")
        for t in profile.get("aqe_triggers", [])
    )

with tenzza.connect(
    db,
    mode="gpu",
    read_only=True,
    require_native=True,
    device=device,
    cpu_threads=2,
) as gpu:
    gpu.execute("SET tenzza_profile = true")
    gpu.execute(f"SET tenzza_disable_specializations = {str(disabled).lower()}")
    gpu.execute("SELECT sum(hash(id)), sum(hash(grp)), sum(hash(val)) FROM items").fetchall()
    live = gpu.execute(
        "SELECT store_live_bytes + scratch_live_bytes FROM tenzza_memory_stats()"
    ).fetchone()[0]
    assert live > 0
    budget_mb = (live + 26 * rows + (1 << 20) - 1) >> 20
    os.environ["TENZZA_VRAM_BUDGET_MB"] = str(budget_mb)

    # 1. Unfiltered resident scans (with and without post-scan filter) select WholeResident
    #    via AQE with [OWNER:AQE_RUNTIME], exact parity, and zero evictions.
    ev_before = tenzza.storage_stats(gpu)["eviction_count"]
    for sql, expected in cfg["passthrough_cases"]:
        assert _norm_rows(gpu.execute(sql).fetchall()) == expected
        st = tenzza.status(gpu)
        prof = json.loads(gpu.execute("SELECT tenzza_last_profile_json()").fetchone()[0])
        assert st["selected_engine"] == "tenzza" and not st["cpu_fallback_executions"]
        assert tenzza.storage_stats(gpu)["eviction_count"] == ev_before
        assert _has_resident_passthrough_trigger(prof), prof

    # 2. Explicit tenzza_morsel_rows override disables resident passthrough while preserving parity.
    gpu.execute("SET tenzza_morsel_rows = 65536")
    try:
        sql, expected = cfg["passthrough_cases"][0]
        assert _norm_rows(gpu.execute(sql).fetchall()) == expected
        st = tenzza.status(gpu)
        prof = json.loads(gpu.execute("SELECT tenzza_last_profile_json()").fetchone()[0])
        assert st["selected_engine"] == "tenzza" and not st["cpu_fallback_executions"]
        assert not _has_resident_passthrough_trigger(prof), prof
    finally:
        gpu.execute("SET tenzza_morsel_rows = 0")

    # 3. Pushed table-filter scan and rowid scan never authorize resident passthrough.
    for sql, expected in cfg["no_passthrough_cases"]:
        assert _norm_rows(gpu.execute(sql).fetchall()) == expected
        st = tenzza.status(gpu)
        prof = json.loads(gpu.execute("SELECT tenzza_last_profile_json()").fetchone()[0])
        assert st["selected_engine"] == "tenzza" and not st["cpu_fallback_executions"]
        assert not _has_resident_passthrough_trigger(prof), prof
"""

    def _norm(rs):
        return [[[type(v).__name__, str(v)] for v in r] for r in rs]

    sub_env = os.environ.copy()
    sub_env.pop("TENZZA_VRAM_BUDGET_MB", None)
    sub_env.pop("TENZZA_GPU_STORE_BUDGET_BYTES", None)
    sub_env["TENZZA_DISABLE_SPECIALIZATIONS"] = str(int(disabled))
    payload = {
        "db": db,
        "device": device,
        "disabled": disabled,
        "rows": rows,
        "passthrough_cases": [
            [q_unfiltered_rollup, _norm(exp_unfiltered)],
            [q_post_scan_filter_rollup, _norm(exp_post_filter)],
        ],
        "no_passthrough_cases": [
            [q_table_filtered_rollup, _norm(exp_table_filter)],
            [q_rowid_scan, _norm(exp_rowid)],
        ],
    }
    proc = subprocess.run(
        [sys.executable, "-c", worker, json.dumps(payload)],
        env=sub_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Resident scan AQE subprocess failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )


@pytest.mark.skipif(sys.platform != "linux", reason="CUDA/HIP partitioned window AQE")
@pytest.mark.parametrize("disabled", [False, True])
def test_window_precomputed_bounds_under_pressure(tmp_path, monkeypatch, disabled):
    device = os.getenv("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("GPU required")
    monkeypatch.delenv("TENZZA_VRAM_BUDGET_MB", raising=False)
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(int(disabled)))

    rows = 1 << 21
    groups = rows // 8
    shell = tmp_path / "win_bounds.db"
    with duckdb.connect(str(shell), config={"threads": 2}) as empty:
        empty.execute("CREATE TABLE wt (k BIGINT, v BIGINT, tag VARCHAR)")
    with tenzza.connect(":memory:", device=device, cpu_threads=2) as writer:
        writer.execute(
            f"""
            CREATE TABLE wt AS SELECT
                ((i * 65537) % {groups}) * 2147483659 AS k,
                i AS v,
                'p_' || CAST((i * 257) % 1024 AS VARCHAR) AS tag
            FROM range({rows}) s(i)
            """
        )
        writer.execute(f"COPY wt TO '{shell.with_suffix('.tzdb')}' (FORMAT tenzza)")

    q_qualify = """
        SELECT count(*), sum(v) FROM (
            SELECT v FROM wt QUALIFY row_number() OVER (PARTITION BY k ORDER BY v DESC) = 1
        ) t
    """
    q_fixed_max = """
        SELECT count(*), sum(hi) FROM (
            SELECT max(v) OVER (PARTITION BY k) AS hi FROM wt
        ) t
    """
    q_varchar_max = """
        SELECT count(*), sum(hi) FROM (
            SELECT max(v) OVER (PARTITION BY tag) AS hi FROM wt
        ) t
    """

    with duckdb.connect(config={"threads": 2}) as cpu:
        cpu.execute(
            f"""
            CREATE TEMP TABLE wt AS SELECT
                ((i * 65537) % {groups}) * 2147483659 AS k,
                i AS v,
                'p_' || CAST((i * 257) % 1024 AS VARCHAR) AS tag
            FROM range({rows}) s(i)
            """
        )
        exp_qualify = cpu.execute(q_qualify).fetchall()
        exp_fixed = cpu.execute(q_fixed_max).fetchall()
        exp_varchar = cpu.execute(q_varchar_max).fetchall()

    with tenzza.connect(
        str(shell),
        mode="gpu",
        require_native=True,
        read_only=True,
        device=device,
        cpu_threads=2,
    ) as con:
        con.execute("SET tenzza_profile = true")
        con.execute(f"SET tenzza_disable_specializations = {str(disabled).lower()}")
        con.execute("SELECT sum(hash(k)), sum(hash(v)), sum(hash(tag)) FROM wt").fetchall()

        for bpr, sql, expected, expected_strategy in (
            (24, q_qualify, exp_qualify, "PartitionedQualify"),
            (56, q_fixed_max, exp_fixed, "ScratchPartitioned"),
            (64, q_varchar_max, exp_varchar, None),
        ):
            store, scratch = con.execute(
                "SELECT store_live_bytes, scratch_live_bytes FROM tenzza_memory_stats()"
            ).fetchone()
            assert store > 0
            budget_mb = (store + scratch + bpr * rows + (1 << 20) - 1) >> 20
            monkeypatch.setenv("TENZZA_VRAM_BUDGET_MB", str(budget_mb))
            ev_before = tenzza.storage_stats(con)["eviction_count"]
            assert con.execute(sql).fetchall() == expected
            st = tenzza.status(con)
            prof = json.loads(con.execute("SELECT tenzza_last_profile_json()").fetchone()[0])
            assert st["selected_engine"] == "tenzza" and not st["cpu_fallback_executions"]
            assert tenzza.storage_stats(con)["eviction_count"] == ev_before
            if expected_strategy is not None:
                assert any(
                    t.get("to_strategy") == expected_strategy
                    and "[OWNER:AQE_RUNTIME]" in t.get("reason", "")
                    for t in prof.get("aqe_triggers", [])
                ), prof


_COLD_LOAD_POSITIVE_PROOF_SCRIPT = """
import ctypes
import json
import os
import sys

import tenzza

stream_db = sys.argv[1]
device = sys.argv[2]
disabled = bool(int(sys.argv[3]))
expected = json.loads(sys.argv[4])


def _norm_rows(rows):
    return [[[type(v).__name__, str(v)] for v in r] for r in rows]

q_pos_cold_cube = '''
    SELECT count(*), sum(c0), sum(c1), sum(c2), sum(s0), min(mn0), max(mx0),
           sum(s1), min(mn1), max(mx1)
    FROM (
        SELECT
            k_pos_cold,
            k_warm,
            count(*) AS c0,
            count(k_pos_cold) AS c1,
            count(k_warm) AS c2,
            sum(k_pos_cold) AS s0,
            min(k_pos_cold) AS mn0,
            max(k_pos_cold) AS mx0,
            sum(k_warm) AS s1,
            min(k_warm) AS mn1,
            max(k_warm) AS mx1
        FROM cold_scan_aqe_stream
        GROUP BY CUBE(k_pos_cold, k_warm)
    ) g
'''


def _find_loaded_engine_lib():
    with open("/proc/self/maps", "r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.strip().split(None, 5)
            if len(parts) >= 6 and parts[-1].endswith("libtenzza_engine.so"):
                return parts[-1]
    raise RuntimeError("libtenzza_engine.so not found in /proc/self/maps")


with tenzza.connect(
    stream_db,
    mode="gpu",
    read_only=True,
    require_native=True,
    device=device,
    cpu_threads=2,
) as gpu:
    gpu.execute("SET tenzza_profile = true")
    gpu.execute(f"SET tenzza_disable_specializations = {str(disabled).lower()}")

    ev0 = tenzza.storage_stats(gpu)["eviction_count"]
    res0 = tenzza.storage_stats(gpu)["resident_bytes"]
    gpu.execute("SELECT sum(hash(k_warm)) FROM cold_scan_aqe_stream").fetchall()
    warm_stats = tenzza.storage_stats(gpu)
    assert warm_stats["storage_backend"] == "tzdb", warm_stats
    assert warm_stats["eviction_count"] == ev0, warm_stats
    res_warm = warm_stats["resident_bytes"]
    assert res_warm > res0, warm_stats

    lib_path = _find_loaded_engine_lib()
    lib = ctypes.CDLL(lib_path, mode=os.RTLD_NOLOAD | ctypes.RTLD_LOCAL)
    lib.tenzza_mem_set_budget.argtypes = [ctypes.c_int32, ctypes.c_uint64]
    lib.tenzza_mem_set_budget.restype = ctypes.c_int32

    store_live, scratch_live, total_vram = gpu.execute(
        "SELECT store_live_bytes, scratch_live_bytes, total_vram_bytes FROM tenzza_memory_stats()"
    ).fetchone()
    # Set a real API VRAM budget where CUBE's working-set estimate triggers MORSEL_SPILL
    # streaming while cold k_pos_cold (~32 MiB) cleanly fits the 75% store cap and live headroom.
    api_budget = max(
        store_live + scratch_live + (160 << 20),
        ((store_live + (64 << 20)) * 4 + 2) // 3,
    )
    assert api_budget < total_vram, (api_budget, total_vram)
    assert lib.tenzza_mem_set_budget(0, api_budget) == 0
    try:
        eff_b = gpu.execute(
            "SELECT effective_budget_bytes FROM tenzza_memory_stats()"
        ).fetchone()[0]
        assert eff_b == api_budget, (eff_b, api_budget)
        assert tenzza.storage_stats(gpu)["eviction_count"] == ev0

        actual = _norm_rows(gpu.execute(q_pos_cold_cube).fetchall())
        assert actual == expected, (actual, expected)
        st = tenzza.status(gpu)
        prof = json.loads(gpu.execute("SELECT tenzza_last_profile_json()").fetchone()[0])
        post_stats = tenzza.storage_stats(gpu)

        assert st["selected_engine"] == "tenzza" and not st["cpu_fallback_executions"], st
        assert post_stats["storage_backend"] == "tzdb", post_stats
        assert post_stats["eviction_count"] == ev0, post_stats
        assert post_stats["resident_bytes"] > res_warm, (post_stats, res_warm)
        triggers = prof.get("aqe_triggers", [])
        assert any(
            t.get("from_strategy") == "StreamingRowGroup"
            and t.get("to_strategy") == "WholeCompressedColdLoad"
            and "[OWNER:AQE_RUNTIME]" in t.get("reason", "")
            and "compressed_store_cold_load" in t.get("reason", "")
            for t in triggers
        ), prof
        assert not any(
            t.get("from_strategy") == "StreamingRowGroup"
            and t.get("to_strategy") == "WholeResident"
            and "[OWNER:AQE_RUNTIME]" in t.get("reason", "")
            for t in triggers
        ), prof
    finally:
        assert lib.tenzza_mem_set_budget(0, 0) == 0
"""


@pytest.mark.skipif(sys.platform != "linux", reason="CUDA/HIP TZDB cold-load scan AQE")
@pytest.mark.parametrize("disabled", [False, True])
def test_tzdb_cold_load_caching_and_tight_budget_gating(tmp_path, monkeypatch, disabled):
    device = os.getenv("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("GPU required")
    monkeypatch.delenv("TENZZA_VRAM_BUDGET_MB", raising=False)
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(int(disabled)))

    rows = 1 << 22
    source_db = tmp_path / "cold_scan_aqe_source.db"
    empty_shell_db = tmp_path / "cold_scan_aqe.db"
    empty_shell_tzdb = empty_shell_db.with_suffix(".tzdb")
    stream_db = tmp_path / "cold_scan_aqe_stream.db"
    stream_tzdb = stream_db.with_suffix(".tzdb")

    def _q_partial_group(tbl):
        return f"""
            SELECT count(*), sum(n), sum(sval)
            FROM (
                SELECT k_warm, k_cold, count(*) AS n, sum(val) AS sval
                FROM {tbl}
                GROUP BY k_warm, k_cold
            ) g
        """

    def _q_cold_str_hash(tbl):
        return f"SELECT sum(hash(s_cold)) FROM {tbl}"

    def _q_tight_rollup(tbl):
        return f"""
            SELECT count(*), sum(n), min(n), max(n), sum(k_tight), min(mn), max(mx), sum(sk)
            FROM (
                SELECT
                    k_tight,
                    count(*) AS n,
                    min(k_tight) AS mn,
                    max(k_tight) AS mx,
                    sum(k_tight) AS sk
                FROM {tbl}
                GROUP BY ROLLUP(k_tight)
            ) g
        """

    q_pos_cold_cube = """
        SELECT count(*), sum(c0), sum(c1), sum(c2), sum(s0), min(mn0), max(mx0),
               sum(s1), min(mn1), max(mx1)
        FROM (
            SELECT
                k_pos_cold,
                k_warm,
                count(*) AS c0,
                count(k_pos_cold) AS c1,
                count(k_warm) AS c2,
                sum(k_pos_cold) AS s0,
                min(k_pos_cold) AS mn0,
                max(k_pos_cold) AS mx0,
                sum(k_warm) AS s1,
                min(k_warm) AS mn1,
                max(k_warm) AS mx1
            FROM cold_scan_aqe_stream
            GROUP BY CUBE(k_pos_cold, k_warm)
        ) g
    """

    # Build populated CPU source DB once at a distinct path and compute CPU oracle expectations.
    with duckdb.connect(str(source_db), config={"threads": 2}) as cpu:
        cpu.execute(
            f"""
            CREATE TABLE cold_scan_aqe_stream AS SELECT
                (i % 509) AS k_warm,
                (i % 521) * 13 AS k_cold,
                (i % 630117) * 2147483659 AS k_tight,
                (i % (509 * 509)) * 2147483647 AS k_pos_cold,
                CASE WHEN i % 13 != 0 THEN (i % 100019) * 17 END AS val,
                's_' || CAST((i * 257) % 8192 AS VARCHAR) || '_' || CAST(i % 17 AS VARCHAR) AS s_cold
            FROM range({rows}) s(i)
            """
        )
        cpu.execute("CHECKPOINT")
        exp_group = cpu.execute(_q_partial_group("cold_scan_aqe_stream")).fetchall()
        exp_str_hash = cpu.execute(_q_cold_str_hash("cold_scan_aqe_stream")).fetchall()
        exp_tight = cpu.execute(_q_tight_rollup("cold_scan_aqe_stream")).fetchall()
        exp_pos_cold = cpu.execute(q_pos_cold_cube).fetchall()

    # Copy the checkpointed DuckDB file to a brand-new consumer path BEFORE any tenzza
    # connection touches it so no negative TZDB registry cache entry is recorded for stream_db.
    shutil.copyfile(source_db, stream_db)

    # Build read-only companion shell with an EMPTY table matching the .tzdb basename
    # (exact pattern of tests/test_dictionary_domain.py).
    with duckdb.connect(str(empty_shell_db), config={"threads": 2}) as shell_init:
        shell_init.execute(
            """
            CREATE TABLE cold_scan_aqe (
                k_warm BIGINT,
                k_cold BIGINT,
                k_tight BIGINT,
                k_pos_cold BIGINT,
                val BIGINT,
                s_cold VARCHAR
            )
            """
        )
        shell_init.execute("CHECKPOINT")

    # COPY via tenzza from source_db ONLY so neither empty_shell_db nor stream_db is opened
    # by tenzza before its companion .tzdb exists.
    with tenzza.connect(
        str(source_db), mode="auto", read_only=True, device=device, cpu_threads=2
    ) as writer:
        writer.execute(f"COPY cold_scan_aqe_stream TO '{empty_shell_tzdb}' (FORMAT tenzza)")

    # Mirror the freshly built .tzdb alongside the untouched populated companion DB with fresh mtime >= db.mtime.
    shutil.copyfile(empty_shell_tzdb, stream_tzdb)
    db_stat = os.stat(stream_db)
    tz_stat = os.stat(stream_tzdb)
    if tz_stat.st_mtime_ns < db_stat.st_mtime_ns:
        os.utime(stream_tzdb, ns=(db_stat.st_atime_ns, db_stat.st_mtime_ns + 1000))

    # Phase A: Read-only EMPTY companion shell (cold_scan_aqe.db + cold_scan_aqe.tzdb) confirms
    # native engine selection, TZDB backend, and cold fixed/string caching with 0 evictions.
    with tenzza.connect(
        str(empty_shell_db),
        mode="gpu",
        read_only=True,
        require_native=True,
        device=device,
        cpu_threads=2,
    ) as gpu:
        gpu.execute("SET tenzza_profile = true")
        gpu.execute(f"SET tenzza_disable_specializations = {str(disabled).lower()}")

        # 1. Warm only k_warm; leave k_cold, val, s_cold, k_tight cold.
        ev0 = tenzza.storage_stats(gpu)["eviction_count"]
        res0 = tenzza.storage_stats(gpu)["resident_bytes"]
        gpu.execute("SELECT sum(hash(k_warm)) FROM cold_scan_aqe").fetchall()
        st = tenzza.status(gpu)
        sstats = tenzza.storage_stats(gpu)
        assert st["selected_engine"] == "tenzza" and not st["cpu_fallback_executions"], st
        assert sstats["storage_backend"] == "tzdb", sstats
        res_warm1 = sstats["resident_bytes"]
        assert res_warm1 > res0 and res_warm1 > 0
        assert sstats["eviction_count"] == ev0

        # 2. Partial-residency multi-column grouping loads and caches cold fixed cols with 0 evictions.
        assert gpu.execute(_q_partial_group("cold_scan_aqe")).fetchall() == exp_group
        st = tenzza.status(gpu)
        prof = json.loads(gpu.execute("SELECT tenzza_last_profile_json()").fetchone()[0])
        sstats = tenzza.storage_stats(gpu)
        assert st["selected_engine"] == "tenzza" and not st["cpu_fallback_executions"], st
        assert sstats["storage_backend"] == "tzdb", sstats
        assert sstats["eviction_count"] == ev0
        res_after_grp = sstats["resident_bytes"]
        assert res_after_grp > res_warm1
        assert not _has_resident_passthrough_trigger(prof), prof

        # 3. Cold string-column SUM(hash(...)) caches compressed column with 0 evictions.
        assert gpu.execute(_q_cold_str_hash("cold_scan_aqe")).fetchall() == exp_str_hash
        st = tenzza.status(gpu)
        prof = json.loads(gpu.execute("SELECT tenzza_last_profile_json()").fetchone()[0])
        sstats = tenzza.storage_stats(gpu)
        assert st["selected_engine"] == "tenzza" and not st["cpu_fallback_executions"], st
        assert sstats["storage_backend"] == "tzdb", sstats
        assert sstats["eviction_count"] == ev0
        res_after_str = sstats["resident_bytes"]
        assert res_after_str > res_after_grp
        assert not _has_resident_passthrough_trigger(prof), prof

    # Phase B: Populated read-only companion DB (cold_scan_aqe_stream.db + .tzdb) exercises real
    # streaming-requested budget gating (Steps 4-6: tight-budget cold denial, warm passthrough, override).
    with tenzza.connect(
        str(stream_db),
        mode="gpu",
        read_only=True,
        require_native=True,
        device=device,
        cpu_threads=2,
    ) as gpu:
        gpu.execute("SET tenzza_profile = true")
        gpu.execute(f"SET tenzza_disable_specializations = {str(disabled).lower()}")

        ev0 = tenzza.storage_stats(gpu)["eviction_count"]
        gpu.execute("SELECT sum(hash(k_warm)) FROM cold_scan_aqe_stream").fetchall()
        st = tenzza.status(gpu)
        assert st["selected_engine"] == "tenzza" and not st["cpu_fallback_executions"], st
        assert tenzza.storage_stats(gpu)["storage_backend"] == "tzdb"
        assert tenzza.storage_stats(gpu)["eviction_count"] == ev0

        # 4. Under tight explicit VRAM budget, cold TZDB column must NOT authorize cold-load or claim warm.
        live = gpu.execute(
            "SELECT store_live_bytes + scratch_live_bytes FROM tenzza_memory_stats()"
        ).fetchone()[0]
        budget_mb = (live + 28 * rows + (1 << 20) - 1) >> 20
        monkeypatch.setenv("TENZZA_VRAM_BUDGET_MB", str(budget_mb))
        assert gpu.execute(_q_tight_rollup("cold_scan_aqe_stream")).fetchall() == exp_tight
        st = tenzza.status(gpu)
        prof = json.loads(gpu.execute("SELECT tenzza_last_profile_json()").fetchone()[0])
        assert st["selected_engine"] == "tenzza" and not st["cpu_fallback_executions"], st
        assert tenzza.storage_stats(gpu)["eviction_count"] == ev0
        assert not _has_resident_passthrough_trigger(prof), prof
        assert not _has_compressed_cold_load_trigger(prof), prof

        # 5. Once warmed, the same tight budget authorizes warm-only resident_store_passthrough.
        monkeypatch.delenv("TENZZA_VRAM_BUDGET_MB", raising=False)
        gpu.execute("SELECT sum(hash(k_tight)) FROM cold_scan_aqe_stream").fetchall()
        assert tenzza.storage_stats(gpu)["storage_backend"] == "tzdb"
        assert tenzza.storage_stats(gpu)["eviction_count"] == ev0
        live = gpu.execute(
            "SELECT store_live_bytes + scratch_live_bytes FROM tenzza_memory_stats()"
        ).fetchone()[0]
        budget_mb = (live + 28 * rows + (1 << 20) - 1) >> 20
        monkeypatch.setenv("TENZZA_VRAM_BUDGET_MB", str(budget_mb))
        assert gpu.execute(_q_tight_rollup("cold_scan_aqe_stream")).fetchall() == exp_tight
        st = tenzza.status(gpu)
        prof = json.loads(gpu.execute("SELECT tenzza_last_profile_json()").fetchone()[0])
        assert st["selected_engine"] == "tenzza" and not st["cpu_fallback_executions"], st
        assert tenzza.storage_stats(gpu)["eviction_count"] == ev0
        assert _has_resident_passthrough_trigger(prof), prof
        assert not _has_compressed_cold_load_trigger(prof), prof

        # 6. Explicit morsel override suppresses both passthrough and cold-load while keeping parity.
        gpu.execute("SET tenzza_morsel_rows = 65536")
        try:
            assert gpu.execute(_q_tight_rollup("cold_scan_aqe_stream")).fetchall() == exp_tight
            st = tenzza.status(gpu)
            prof = json.loads(gpu.execute("SELECT tenzza_last_profile_json()").fetchone()[0])
            assert st["selected_engine"] == "tenzza" and not st["cpu_fallback_executions"], st
            assert not _has_resident_passthrough_trigger(prof), prof
            assert not _has_compressed_cold_load_trigger(prof), prof
        finally:
            gpu.execute("SET tenzza_morsel_rows = 0")
            monkeypatch.delenv("TENZZA_VRAM_BUDGET_MB", raising=False)

    # Phase C: Positive proof in a clean isolated subprocess that WholeCompressedColdLoad actually
    # activates under real API budget conditions when streaming is requested and the cold TZDB
    # column fits both the 75% store cap and live VRAM headroom (with exact parity & 0 evictions).
    sub_env = os.environ.copy()
    sub_env.pop("TENZZA_VRAM_BUDGET_MB", None)
    sub_env.pop("TENZZA_GPU_STORE_BUDGET_BYTES", None)
    sub_env["TENZZA_DISABLE_SPECIALIZATIONS"] = str(int(disabled))
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            _COLD_LOAD_POSITIVE_PROOF_SCRIPT,
            str(stream_db),
            device,
            str(int(disabled)),
            json.dumps([[[type(v).__name__, str(v)] for v in r] for r in exp_pos_cold]),
        ],
        env=sub_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Cold-load positive proof subprocess failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )


_ROWID_FILTERED_AND_ROLLUP_AQE_WORKER = """
import json
import os
import sys
import tenzza

cfg = json.loads(sys.argv[1])
db = cfg["db"]
device = cfg["device"]
disabled = cfg["disabled"]
rows = cfg["rows"]

def _norm_rows(rs):
    return [[[type(v).__name__, str(v)] for v in r] for r in rs]

def _has_trigger(prof, to_strat, substr=""):
    return any(
        t.get("to_strategy") == to_strat
        and "[OWNER:AQE_RUNTIME]" in t.get("reason", "")
        and (not substr or substr in t.get("reason", ""))
        for t in prof.get("aqe_triggers", [])
    )

with tenzza.connect(
    db,
    mode="gpu",
    read_only=True,
    require_native=True,
    device=device,
    cpu_threads=2,
) as gpu:
    gpu.execute("SET tenzza_profile = true")
    gpu.execute(f"SET tenzza_disable_specializations = {str(disabled).lower()}")

    # Warm core columns for steps 1-4 first so total budget (~live + 160 MiB) stays below the
    # filtered CUBE's static working-set estimate and reliably exercises streaming -> WholeFilteredCompressedScan.
    gpu.execute(
        "SELECT sum(hash(c1)), sum(hash(c1_null)), sum(hash(c2)), sum(hash(c3)), "
        "sum(hash(k_flt)), sum(hash(ord_col)), sum(hash(v1)), sum(hash(v2)), "
        "sum(hash(tag)) FROM t_univ"
    ).fetchall()
    ev0 = tenzza.storage_stats(gpu)["eviction_count"]
    live = gpu.execute(
        "SELECT store_live_bytes + scratch_live_bytes FROM tenzza_memory_stats()"
    ).fetchone()[0]
    assert live > 0

    # Set budget giving ~192 MiB raw delta (~150 MiB arbitrator live headroom -> hr/2 ~ 75 MiB):
    # - filtered 2M-row scan/agg working set (~190+ MiB est) > 65% budget => streaming requested,
    #   while warm filtered rowid eval (~42-51 MiB <= 75 MiB) fits with 0 evictions;
    # - raw 2M-row low-NDV ROLLUP (eff_rows * 64 = 128 MiB > 75 MiB headroom/2) WOULD trigger A5/
    #   PartitionedExtAgg without bounded-NDV AQE, whereas verified exact domain NDV stays in-VRAM!
    budget_mb = (live + (192 << 20) + (1 << 20) - 1) >> 20
    os.environ["TENZZA_VRAM_BUDGET_MB"] = str(budget_mb)

    # 1. Filtered scan projecting rowid (+ physical col, rowid-only, 0 surviving rows,
    #    high-selectivity 15/16 emit_lazy, and 100%-selectivity full rowid synthesis)
    #    authorizes WholeFilteredCompressedScan with exact parity and 0 evictions.
    for sql, expected, expect_wfcs in cfg["filtered_rowid_cases"]:
        actual = _norm_rows(gpu.execute(sql).fetchall())
        assert actual == expected, (sql, actual, expected)
        st = tenzza.status(gpu)
        prof = json.loads(gpu.execute("SELECT tenzza_last_profile_json()").fetchone()[0])
        assert st["selected_engine"] == "tenzza" and not st["cpu_fallback_executions"], (sql, st)
        assert tenzza.storage_stats(gpu)["eviction_count"] == ev0, (sql, tenzza.storage_stats(gpu))
        assert not _has_trigger(prof, "WholeResident"), (sql, prof)
        if expect_wfcs:
            assert _has_trigger(prof, "WholeFilteredCompressedScan", "filtered_compressed_store_scan"), (sql, prof)

    # 1b. High-selectivity (15/16 -> emit_lazy rowid) and 100%-selectivity (full rowid synth)
    #     under sufficient headroom (~75 MiB hr/2 > 44.5 MiB eval_bytes) execute cleanly with 0 evictions.
    for sql_hs, exp_hs in cfg["high_sel_rowid_cases"]:
        actual = _norm_rows(gpu.execute(sql_hs).fetchall())
        assert actual == exp_hs, (sql_hs, actual, exp_hs)
        st = tenzza.status(gpu)
        prof = json.loads(gpu.execute("SELECT tenzza_last_profile_json()").fetchone()[0])
        assert st["selected_engine"] == "tenzza" and not st["cpu_fallback_executions"], (sql_hs, st)
        assert tenzza.storage_stats(gpu)["eviction_count"] == ev0, (sql_hs, tenzza.storage_stats(gpu))
        assert not _has_trigger(prof, "WholeResident"), (sql_hs, prof)

    # 2. Filter ON rowid (WHERE rowid < ...) never triggers WholeResident or WholeFilteredCompressedScan.
    sql_rf, exp_rf = cfg["rowid_filter_case"]
    assert _norm_rows(gpu.execute(sql_rf).fetchall()) == exp_rf
    st = tenzza.status(gpu)
    prof = json.loads(gpu.execute("SELECT tenzza_last_profile_json()").fetchone()[0])
    assert st["selected_engine"] == "tenzza" and not st["cpu_fallback_executions"], st
    assert tenzza.storage_stats(gpu)["eviction_count"] == ev0
    assert not _has_trigger(prof, "WholeResident"), prof
    assert not _has_trigger(prof, "WholeFilteredCompressedScan"), prof

    # 3. Late-materialization SELECT * ... ORDER BY ... LIMIT 10 (RowIdPointLookup) stays exact & 0 evictions.
    sql_lm, exp_lm = cfg["late_mat_case"]
    assert _norm_rows(gpu.execute(sql_lm).fetchall()) == exp_lm
    st = tenzza.status(gpu)
    assert st["selected_engine"] == "tenzza" and not st["cpu_fallback_executions"], st
    assert tenzza.storage_stats(gpu)["eviction_count"] == ev0

    # 4. Plain ROLLUP over low-NDV SMALLINT keys (both non-null and nullable) under tight VRAM must
    #    NOT unnecessarily trigger HashGroupedPartitioned (A5) or PartitionedExtAgg.
    for sql_ru, exp_ru in cfg["low_ndv_rollup_cases"]:
        assert _norm_rows(gpu.execute(sql_ru).fetchall()) == exp_ru
        st = tenzza.status(gpu)
        prof = json.loads(gpu.execute("SELECT tenzza_last_profile_json()").fetchone()[0])
        assert st["selected_engine"] == "tenzza" and not st["cpu_fallback_executions"], (sql_ru, st)
        assert tenzza.storage_stats(gpu)["eviction_count"] == ev0
        assert not _has_trigger(prof, "HashGroupedPartitioned"), (sql_ru, prof)
        assert not _has_trigger(prof, "PartitionedExtAgg"), (sql_ru, prof)
        agg_nodes = [n for n in prof.get("nodes", []) if n.get("op_name") == "AGGREGATE"]
        assert agg_nodes and all(n.get("chosen_variant") != "agg.a5_radix_partitioned" for n in agg_nodes), (sql_ru, prof)

    # 5. Warm payload/sparse columns under uncapped budget, then drop to tight headroom (48 MiB -> hr/2 = 24 MiB)
    #    for P1 #2, P1 #3, and P1 #4 safety regressions:
    os.environ.pop("TENZZA_VRAM_BUDGET_MB", None)
    gpu.execute(
        "SELECT sum(hash(p1)), sum(hash(p2)), sum(hash(p3)), sum(hash(p4)), "
        "sum(hash(p_sparse)) FROM t_univ"
    ).fetchall()
    ev0 = tenzza.storage_stats(gpu)["eviction_count"]
    live = gpu.execute(
        "SELECT store_live_bytes + scratch_live_bytes FROM tenzza_memory_stats()"
    ).fetchone()[0]
    tight_budget_mb = (live + (72 << 20) + (1 << 20) - 1) >> 20
    os.environ["TENZZA_VRAM_BUDGET_MB"] = str(tight_budget_mb)

    # 5a (P1 #2): High-selectivity (15/16) and 100%-selectivity rowid filtered scans exceed hr/2
    #             under tight headroom (~36 MiB < 42.75 MiB) and MUST safely decline WholeFilteredCompressedScan.
    for sql_hs, exp_hs in cfg["high_sel_rowid_cases"]:
        actual = _norm_rows(gpu.execute(sql_hs).fetchall())
        assert actual == exp_hs, (sql_hs, actual, exp_hs)
        st = tenzza.status(gpu)
        prof = json.loads(gpu.execute("SELECT tenzza_last_profile_json()").fetchone()[0])
        assert st["selected_engine"] == "tenzza" and not st["cpu_fallback_executions"], (sql_hs, st)
        assert tenzza.storage_stats(gpu)["eviction_count"] == ev0, (sql_hs, tenzza.storage_stats(gpu))
        assert not _has_trigger(prof, "WholeResident"), (sql_hs, prof)
        assert not _has_trigger(prof, "WholeFilteredCompressedScan"), (sql_hs, prof)

    # 5b (P1 #4): Multi-filter / expression-heavy GROUPING SETS over 2M rows under 72 MiB headroom
    #             accounts for per-row expression/filter scratch (~52 MiB > 36 MiB) and triggers PartitionedExtAgg.
    sql_expr_gs, exp_expr_gs = cfg["expr_scratch_gsets_case"]
    assert _norm_rows(gpu.execute(sql_expr_gs).fetchall()) == exp_expr_gs
    st = tenzza.status(gpu)
    prof = json.loads(gpu.execute("SELECT tenzza_last_profile_json()").fetchone()[0])
    assert st["selected_engine"] == "tenzza" and not st["cpu_fallback_executions"], st
    assert tenzza.storage_stats(gpu)["eviction_count"] == ev0, (tenzza.storage_stats(gpu), prof)
    assert _has_trigger(prof, "PartitionedExtAgg"), prof

    # 5c (P1 #3): Sparse wide-span BIGINT key (low heuristic max_zm=50, wide TZDB min..max=49M)
    #             must NOT let heuristic max_zm suppress PartitionedExtAgg/A5 under tight headroom.
    sql_sp, exp_sp = cfg["unverified_sparse_gsets_case"]
    assert _norm_rows(gpu.execute(sql_sp).fetchall()) == exp_sp
    st = tenzza.status(gpu)
    prof = json.loads(gpu.execute("SELECT tenzza_last_profile_json()").fetchone()[0])
    assert st["selected_engine"] == "tenzza" and not st["cpu_fallback_executions"], st
    assert tenzza.storage_stats(gpu)["eviction_count"] == ev0, (tenzza.storage_stats(gpu), prof)
    assert _has_trigger(prof, "PartitionedExtAgg") or _has_trigger(prof, "HashGroupedPartitioned"), prof
"""


@pytest.mark.skipif(sys.platform != "linux", reason="CUDA/HIP warm-store AQE regression")
@pytest.mark.parametrize("disabled", [False, True])
def test_rowid_filtered_scan_late_mat_and_low_ndv_rollup_aqe(tmp_path, monkeypatch, disabled):
    device = os.getenv("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("GPU required")
    monkeypatch.delenv("TENZZA_VRAM_BUDGET_MB", raising=False)
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(int(disabled)))

    rows = 1 << 21
    src_db = tmp_path / "univ_src.db"
    db_path = tmp_path / "univ_warm.db"
    tzdb_path = db_path.with_suffix(".tzdb")

    q_rowid_and_col = """
        SELECT count(*), sum(c0), sum(sr), sum(so), min(mn_r), max(mx_r), min(mn_o), max(mx_o)
        FROM (
            SELECT ord_col,
                   k_flt,
                   count(*) AS c0,
                   sum(rowid) AS sr,
                   sum(ord_col) AS so,
                   min(rowid) AS mn_r,
                   max(rowid) AS mx_r,
                   min(ord_col) AS mn_o,
                   max(ord_col) AS mx_o
            FROM t_univ
            WHERE k_flt = 1
            GROUP BY CUBE(ord_col, k_flt)
        ) g
    """
    q_rowid_only = """
        SELECT count(*), sum(c0), sum(sr), min(mn_r), max(mx_r), sum(cr), sum(s1), sum(s2)
        FROM (
            SELECT rowid AS r,
                   (rowid % 2) AS parity,
                   count(*) AS c0,
                   sum(rowid) AS sr,
                   min(rowid) AS mn_r,
                   max(rowid) AS mx_r,
                   count(rowid) AS cr,
                   sum(rowid + 1) AS s1,
                   sum(rowid + 2) AS s2
            FROM t_univ
            WHERE k_flt = 1
            GROUP BY CUBE(rowid, rowid % 2)
        ) g
    """
    q_rowid_empty = """
        SELECT count(*), sum(c0), sum(s1), min(s2), max(s3), sum(s5), sum(s6)
        FROM (
            SELECT rowid AS r, ord_col,
                   count(*) AS c0,
                   sum(rowid) AS s1,
                   min(rowid) AS s2,
                   max(rowid) AS s3,
                   sum(ord_col) AS s5,
                   sum(rowid + ord_col) AS s6
            FROM t_univ
            WHERE k_flt = 1 AND c2 = 1
            GROUP BY CUBE(rowid, ord_col)
        ) g
    """
    q_rowid_filter = """
        SELECT count(*), sum(rowid), sum(ord_col)
        FROM t_univ
        WHERE rowid < 10000
    """
    q_late_mat = """
        SELECT *
        FROM t_univ
        WHERE k_flt = 1 AND tag LIKE '%7%'
        ORDER BY ord_col DESC, rowid ASC
        LIMIT 10
    """
    q_low_ndv_rollup = """
        SELECT c1, c2, c3, GROUPING(c1, c2, c3) AS gm,
               COUNT(*) AS cnt,
               SUM(CAST(v1 AS BIGINT)) AS s1,
               AVG(CAST(v2 AS DOUBLE)) AS a2
        FROM t_univ
        GROUP BY ROLLUP(c1, c2, c3)
        ORDER BY gm DESC, cnt DESC, c1 ASC NULLS LAST, c2 ASC NULLS LAST, c3 ASC NULLS LAST
    """
    q_nullable_rollup = """
        SELECT c1_null, c2, c3, GROUPING(c1_null, c2, c3) AS gm,
               COUNT(*) AS cnt,
               SUM(CAST(v1 AS BIGINT)) AS s1
        FROM t_univ
        GROUP BY ROLLUP(c1_null, c2, c3)
        ORDER BY gm DESC, cnt DESC, c1_null ASC NULLS LAST, c2 ASC NULLS LAST, c3 ASC NULLS LAST
    """
    q_high_sel_rowid = """
        SELECT count(*), sum(rowid), sum(ord_col), sum(v1), sum(v2)
        FROM t_univ
        WHERE k_flt = 0
    """
    q_full_sel_rowid = """
        SELECT count(*), sum(rowid), sum(ord_col), sum(v1), sum(v2)
        FROM t_univ
        WHERE k_flt >= 0
    """
    q_expr_scratch_gsets = """
        SELECT c1, c2, c3,
               COUNT(*) FILTER (WHERE p1 >= 0) AS f1,
               COUNT(*) FILTER (WHERE p2 >= 0) AS f2,
               COUNT(*) FILTER (WHERE p3 >= 0) AS f3,
               COUNT(*) FILTER (WHERE p4 >= 0) AS f4,
               SUM(p1) FILTER (WHERE k_flt = 0) AS f5,
               SUM(p2) FILTER (WHERE k_flt = 1) AS f6,
               SUM(p3) FILTER (WHERE v1 >= 0) AS f7,
               SUM(p4) FILTER (WHERE v2 >= 0) AS f8,
               SUM(p1) FILTER (WHERE v1 > 1) AS f9,
               SUM(p2) FILTER (WHERE v2 > 5) AS f10,
               SUM(p3) FILTER (WHERE c2 = 0) AS f11,
               SUM(p4) FILTER (WHERE c3 = 1) AS f12,
               SUM(p1) FILTER (WHERE ord_col >= 0) AS f13
        FROM t_univ
        GROUP BY GROUPING SETS ((c1, c2), (c2, c3))
        ORDER BY c1 ASC NULLS LAST, c2 ASC NULLS LAST, c3 ASC NULLS LAST
    """
    q_unverified_sparse_gsets = """
        SELECT p_sparse, c2, c3, COUNT(*) AS cnt, SUM(CAST(v1 AS BIGINT)) AS sv
        FROM t_univ
        GROUP BY GROUPING SETS ((p_sparse, c2), (c2, c3))
        ORDER BY p_sparse ASC NULLS LAST, c2 ASC NULLS LAST, c3 ASC NULLS LAST
    """

    def _norm(rs):
        return [[[type(v).__name__, str(v)] for v in r] for r in rs]

    with duckdb.connect(str(src_db), config={"threads": 1}) as cpu:
        cpu.execute(
            f"""
            CREATE TABLE t_univ AS SELECT
                CAST((i % 10) - 1 AS SMALLINT) AS c1,
                CAST(CASE WHEN i % 11 = 0 THEN NULL ELSE (i % 10) - 1 END AS SMALLINT) AS c1_null,
                CAST(i % 2 AS SMALLINT) AS c2,
                CAST((i // 3) % 2 AS SMALLINT) AS c3,
                CAST(CASE WHEN i % 16 = 0 THEN 1 ELSE 0 END AS INTEGER) AS k_flt,
                CAST(i * 7 % 1000003 AS BIGINT) AS ord_col,
                CAST(i % 5 AS SMALLINT) AS v1,
                CAST((i * 11) % 37 AS SMALLINT) AS v2,
                'row_' || CAST(i % 1024 AS VARCHAR) AS tag,
                CAST(i AS BIGINT) AS p1,
                CAST(i * 3 AS BIGINT) AS p2,
                CAST(i * 5 AS BIGINT) AS p3,
                CAST(i * 7 AS BIGINT) AS p4,
                CAST((i % 50) * 1000000 AS BIGINT) AS p_sparse
            FROM range({rows}) s(i)
            """
        )
        cpu.execute("CHECKPOINT")
        exp_rowid_col = _norm(cpu.execute(q_rowid_and_col).fetchall())
        exp_rowid_only = _norm(cpu.execute(q_rowid_only).fetchall())
        exp_rowid_empty = _norm(cpu.execute(q_rowid_empty).fetchall())
        exp_rowid_filter = _norm(cpu.execute(q_rowid_filter).fetchall())
        exp_late_mat = _norm(cpu.execute(q_late_mat).fetchall())
        exp_rollup = _norm(cpu.execute(q_low_ndv_rollup).fetchall())
        exp_null_rollup = _norm(cpu.execute(q_nullable_rollup).fetchall())
        exp_high_sel_rowid = _norm(cpu.execute(q_high_sel_rowid).fetchall())
        exp_full_sel_rowid = _norm(cpu.execute(q_full_sel_rowid).fetchall())
        exp_expr_scratch_gsets = _norm(cpu.execute(q_expr_scratch_gsets).fetchall())
        exp_unverified_sparse = _norm(cpu.execute(q_unverified_sparse_gsets).fetchall())

    shutil.copyfile(src_db, db_path)
    with tenzza.connect(
        str(src_db), mode="auto", read_only=True, device=device, cpu_threads=1
    ) as writer:
        writer.execute(f"COPY t_univ TO '{tzdb_path}' (FORMAT tenzza)")
    db_stat = os.stat(db_path)
    tz_stat = os.stat(tzdb_path)
    if tz_stat.st_mtime_ns < db_stat.st_mtime_ns:
        os.utime(tzdb_path, ns=(db_stat.st_atime_ns, db_stat.st_mtime_ns + 1000))

    sub_env = os.environ.copy()
    sub_env.pop("TENZZA_VRAM_BUDGET_MB", None)
    sub_env.pop("TENZZA_GPU_STORE_BUDGET_BYTES", None)
    sub_env["TENZZA_DISABLE_SPECIALIZATIONS"] = str(int(disabled))
    payload = {
        "db": str(db_path),
        "device": device,
        "disabled": disabled,
        "rows": rows,
        "filtered_rowid_cases": [
            [q_rowid_and_col, exp_rowid_col, True],
            [q_rowid_only, exp_rowid_only, True],
            [q_rowid_empty, exp_rowid_empty, True],
        ],
        "rowid_filter_case": [q_rowid_filter, exp_rowid_filter],
        "late_mat_case": [q_late_mat, exp_late_mat],
        "low_ndv_rollup_cases": [
            [q_low_ndv_rollup, exp_rollup],
            [q_nullable_rollup, exp_null_rollup],
        ],
        "high_sel_rowid_cases": [
            [q_high_sel_rowid, exp_high_sel_rowid],
            [q_full_sel_rowid, exp_full_sel_rowid],
        ],
        "expr_scratch_gsets_case": [q_expr_scratch_gsets, exp_expr_scratch_gsets],
        "unverified_sparse_gsets_case": [q_unverified_sparse_gsets, exp_unverified_sparse],
    }
    proc = subprocess.run(
        [sys.executable, "-c", _ROWID_FILTERED_AND_ROLLUP_AQE_WORKER, json.dumps(payload)],
        env=sub_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Rowid filtered scan + low-NDV rollup AQE subprocess failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
