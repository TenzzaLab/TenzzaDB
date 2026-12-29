# SPDX-License-Identifier: LicenseRef-MITNAR-1.0
# Copyright 2026 TenzzaLab
"""CUDA regressions for policy-authorized WholeFilteredCompressedScan AQE & mixed-predicate parity."""

import json
import os
import shutil
import subprocess
import sys

import duckdb
import pytest

import tenzza
from tenzza._probe import detect_gpu_device


_FILTERED_SCAN_SUBPROCESS_SCRIPT = """
import ctypes
import json
import os
import re
import sys

import tenzza

stream_db = sys.argv[1]
shell_db = sys.argv[2]
device = sys.argv[3]
disabled = bool(int(sys.argv[4]))
exp_semi = json.loads(sys.argv[5])
exp_semi_neq = json.loads(sys.argv[6])
exp_cold_tight = json.loads(sys.argv[7])


def _norm_rows(rows):
    return [[[type(v).__name__, str(v)] for v in r] for r in rows]


def _assert_no_host_fallback(st):
    assert st["selected_engine"] == "tenzza" and not st["cpu_fallback_executions"], st
    assert int(st.get("host_scalar_rows", 0)) == 0, st
    assert not re.search(r"host_scalar_rows=[1-9]", str(st.get("support_message") or "")), st


def _has_trigger(profile, to_strategy, reason_substr=None):
    for t in profile.get("aqe_triggers", []):
        if (
            t.get("from_strategy") == "StreamingRowGroup"
            and t.get("to_strategy") == to_strategy
            and "[OWNER:AQE_RUNTIME]" in t.get("reason", "")
        ):
            if reason_substr is None or reason_substr in t.get("reason", ""):
                return True
    return False


def _has_decline(profile, from_strategy):
    return any(
        t.get("trigger_kind") == "LiveScanDecline"
        and t.get("from_strategy") == from_strategy
        for t in profile.get("aqe_triggers", [])
    )


def _find_loaded_engine_lib():
    with open("/proc/self/maps", "r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.strip().split(None, 5)
            if len(parts) >= 6 and parts[-1].endswith("libtenzza_engine.so"):
                return parts[-1]
    raise RuntimeError("libtenzza_engine.so not found in /proc/self/maps")


def _semi_cube_query(tbl, rhs_pred):
    return f'''
        SELECT count(*), sum(c0), sum(c1), sum(c2), sum(s0), min(mn0), max(mx0),
               min(mn1), max(mx1)
        FROM (
            SELECT
                a.entity_id,
                a.day_id,
                count(*) AS c0,
                count(a.entity_id) AS c1,
                count(a.day_id) AS c2,
                sum(a.entity_id) AS s0,
                min(a.entity_id) AS mn0,
                max(a.entity_id) AS mx0,
                min(a.day_id) AS mn1,
                max(a.day_id) AS mx1
            FROM (
                SELECT entity_id, day_id
                FROM {tbl}
                WHERE flag_a = 1
            ) a
            WHERE EXISTS (
                SELECT 1
                FROM {tbl} b
                WHERE b.entity_id = a.entity_id
                  AND b.day_id = a.day_id
                  AND {rhs_pred}
            )
            GROUP BY CUBE(a.entity_id, a.day_id)
        ) g
    '''


q_semi = _semi_cube_query("events_stream", "b.flag_b >= 1")
q_semi_neq = _semi_cube_query("events_stream", "b.flag_b <> 1")
q_cold_tight = _semi_cube_query("events_stream", "b.flag_c >= 1")
q_shell = _semi_cube_query("events_shell", "b.flag_b >= 1")

os.environ["TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR"] = "1"
os.environ.pop("TENZZA_VRAM_BUDGET_MB", None)
os.environ.pop("TENZZA_GPU_STORE_BUDGET_BYTES", None)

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

    # Warm ONLY entity_id, day_id, and filter-only flag_a; keep flag_b and flag_c strictly cold.
    ev0 = tenzza.storage_stats(gpu)["eviction_count"]
    gpu.execute(
        "SELECT sum(hash(entity_id)), sum(hash(day_id)), sum(hash(flag_a)) FROM events_stream"
    ).fetchall()
    sstats_warm = tenzza.storage_stats(gpu)
    assert sstats_warm["storage_backend"] == "tzdb", sstats_warm
    assert sstats_warm["eviction_count"] == ev0, sstats_warm
    res_partial = sstats_warm["resident_bytes"]
    assert res_partial > 0, sstats_warm

    lib_path = _find_loaded_engine_lib()
    lib = ctypes.CDLL(lib_path, mode=os.RTLD_NOLOAD | ctypes.RTLD_LOCAL)
    lib.tenzza_mem_set_budget.argtypes = [ctypes.c_int32, ctypes.c_uint64]
    lib.tenzza_mem_set_budget.restype = ctypes.c_int32

    store_live, scratch_live, total_vram = gpu.execute(
        "SELECT store_live_bytes, scratch_live_bytes, total_vram_bytes FROM tenzza_memory_stats()"
    ).fetchone()
    # Explicit API budget (per tests/test_scan_window_aqe_regressions.py) giving ~192 MiB live
    # headroom: below WalkExecTreeCost (~308 MiB semi-join + CUBE working set) so admission still
    # forces MORSEL_SPILL streaming, while fitting the whole semi-join and CUBE working set plus
    # cold flag_b (<=17 MiB), 2*eval (~48 MiB), and the 75% store cap with 0 evictions.
    api_budget = max(
        store_live + scratch_live + (192 << 20),
        ((store_live + (48 << 20)) * 4 + 2) // 3,
    )
    assert api_budget < total_vram, (api_budget, total_vram)
    assert lib.tenzza_mem_set_budget(0, api_budget) == 0
    try:
        eff_b = gpu.execute(
            "SELECT effective_budget_bytes FROM tenzza_memory_stats()"
        ).fetchone()[0]
        assert eff_b == api_budget, (eff_b, api_budget)

        # 1. Partial residency (LHS flag_a warm, RHS filter-only flag_b cold): BOTH all_warm=1
        #    and all_warm=0 WholeFilteredCompressedScan triggers activate on the real query,
        #    caching cold flag_b with 0 evictions, exact parity, 0 CPU/host, and 0 false warm triggers.
        actual = _norm_rows(gpu.execute(q_semi).fetchall())
        assert actual == exp_semi, (actual, exp_semi)
        st = tenzza.status(gpu)
        prof = json.loads(gpu.execute("SELECT tenzza_last_profile_json()").fetchone()[0])
        post_partial = tenzza.storage_stats(gpu)
        _assert_no_host_fallback(st)
        assert post_partial["storage_backend"] == "tzdb", post_partial
        assert post_partial["eviction_count"] == ev0, post_partial
        assert post_partial["resident_bytes"] > res_partial, (post_partial, res_partial)
        assert _has_trigger(prof, "WholeFilteredCompressedScan", "all_warm=1"), prof
        assert _has_trigger(prof, "WholeFilteredCompressedScan", "all_warm=0"), prof
        assert not _has_decline(prof, "WholeFilteredCompressedScan"), prof
        assert not _has_trigger(prof, "WholeResident"), prof
        assert not _has_trigger(prof, "WholeCompressedColdLoad"), prof

        # 2. Full residency (entity_id, day_id, flag_a, flag_b all warm): both equality and
        #    inequality filtered branches activate WholeFilteredCompressedScan (all_warm=1)
        #    with exact parity, 0 CPU/host, 0 evictions, and 0 false warm passthrough triggers.
        for sql, expected in ((q_semi, exp_semi), (q_semi_neq, exp_semi_neq)):
            actual = _norm_rows(gpu.execute(sql).fetchall())
            assert actual == expected, (actual, expected)
            st = tenzza.status(gpu)
            prof = json.loads(gpu.execute("SELECT tenzza_last_profile_json()").fetchone()[0])
            _assert_no_host_fallback(st)
            assert tenzza.storage_stats(gpu)["eviction_count"] == ev0
            assert _has_trigger(prof, "WholeFilteredCompressedScan", "all_warm=1"), prof
            assert not _has_trigger(prof, "WholeFilteredCompressedScan", "all_warm=0"), prof
            assert not _has_decline(prof, "WholeFilteredCompressedScan"), prof
            assert not _has_trigger(prof, "WholeResident"), prof
            assert not _has_trigger(prof, "WholeCompressedColdLoad"), prof

        # 3. Forced morsels override suppresses WholeFilteredCompressedScan while preserving parity.
        gpu.execute("SET tenzza_morsel_rows = 65536")
        try:
            actual = _norm_rows(gpu.execute(q_semi).fetchall())
            assert actual == exp_semi, (actual, exp_semi)
            st = tenzza.status(gpu)
            prof = json.loads(gpu.execute("SELECT tenzza_last_profile_json()").fetchone()[0])
            _assert_no_host_fallback(st)
            assert not _has_trigger(prof, "WholeFilteredCompressedScan"), prof
            assert not _has_trigger(prof, "WholeResident"), prof
            assert not _has_trigger(prof, "WholeCompressedColdLoad"), prof
        finally:
            gpu.execute("SET tenzza_morsel_rows = 0")
    finally:
        assert lib.tenzza_mem_set_budget(0, 0) == 0

    # 4. Tight explicit TENZZA_VRAM_BUDGET_MB denies cold filter-only column upload (flag_c cold)
    #    while still allowing warm-all filtered scans when headroom fits eval memory.
    tight_mb = (api_budget + (1 << 20) - 1) >> 20
    os.environ["TENZZA_VRAM_BUDGET_MB"] = str(tight_mb)
    try:
        # 4a. Warm-all semi-join under explicit budget with ample eval headroom succeeds via
        #     WholeFilteredCompressedScan without false warm passthrough.
        actual = _norm_rows(gpu.execute(q_semi).fetchall())
        assert actual == exp_semi, (actual, exp_semi)
        st = tenzza.status(gpu)
        prof = json.loads(gpu.execute("SELECT tenzza_last_profile_json()").fetchone()[0])
        _assert_no_host_fallback(st)
        assert tenzza.storage_stats(gpu)["eviction_count"] == ev0
        assert _has_trigger(prof, "WholeFilteredCompressedScan", "all_warm=1"), prof
        assert not _has_trigger(prof, "WholeResident"), prof

        # 4b. Cold filter-only flag_c under tight explicit TENZZA_VRAM_BUDGET_MB must NOT
        #     authorize cold WholeFilteredCompressedScan or false warm passthrough.
        actual = _norm_rows(gpu.execute(q_cold_tight).fetchall())
        assert actual == exp_cold_tight, (actual, exp_cold_tight)
        st = tenzza.status(gpu)
        prof = json.loads(gpu.execute("SELECT tenzza_last_profile_json()").fetchone()[0])
        _assert_no_host_fallback(st)
        assert tenzza.storage_stats(gpu)["eviction_count"] == ev0
        assert not _has_trigger(prof, "WholeFilteredCompressedScan", "all_warm=0"), prof
        assert not _has_trigger(prof, "WholeResident"), prof
    finally:
        os.environ.pop("TENZZA_VRAM_BUDGET_MB", None)

# 5. Zero-row TZDB companion shell preserves exact parity, tzdb backend, 0 CPU/host, 0 evictions.
with tenzza.connect(
    shell_db,
    mode="gpu",
    read_only=True,
    require_native=True,
    device=device,
    cpu_threads=2,
) as gpu_shell:
    gpu_shell.execute("SET tenzza_profile = true")
    gpu_shell.execute(f"SET tenzza_disable_specializations = {str(disabled).lower()}")
    ev_sh0 = tenzza.storage_stats(gpu_shell)["eviction_count"]
    actual = _norm_rows(gpu_shell.execute(q_shell).fetchall())
    assert actual == exp_semi, (actual, exp_semi)
    st = tenzza.status(gpu_shell)
    prof = json.loads(gpu_shell.execute("SELECT tenzza_last_profile_json()").fetchone()[0])
    sstats = tenzza.storage_stats(gpu_shell)
    _assert_no_host_fallback(st)
    assert sstats["storage_backend"] == "tzdb", sstats
    assert sstats["eviction_count"] == ev_sh0, sstats
    assert not _has_trigger(prof, "WholeResident"), prof
"""


_MIXED_PRED_SUBPROCESS_SCRIPT = """
import ctypes
import json
import os
import re
import sys

import tenzza

tzdb_stream_db = sys.argv[1]
tzdb_nostream_db = sys.argv[2]
duck_db = sys.argv[3]
device = sys.argv[4]
disabled = bool(int(sys.argv[5]))
exp_cube5 = json.loads(sys.argv[6])
exp_agg = json.loads(sys.argv[7])
exp_case = json.loads(sys.argv[8])


def _norm_rows(rows):
    return [[[type(v).__name__, str(v)] for v in r] for r in rows]


def _assert_no_host_fallback(st):
    assert st["selected_engine"] == "tenzza" and not st["cpu_fallback_executions"], st
    assert int(st.get("host_scalar_rows", 0)) == 0, st
    assert not re.search(r"host_scalar_rows=[1-9]", str(st.get("support_message") or "")), st


def _has_trigger(profile, to_strategy, reason_substr=None):
    for t in profile.get("aqe_triggers", []):
        if (
            t.get("from_strategy") == "StreamingRowGroup"
            and t.get("to_strategy") == to_strategy
            and "[OWNER:AQE_RUNTIME]" in t.get("reason", "")
        ):
            if reason_substr is None or reason_substr in t.get("reason", ""):
                return True
    return False


def _find_loaded_engine_lib():
    with open("/proc/self/maps", "r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.strip().split(None, 5)
            if len(parts) >= 6 and parts[-1].endswith("libtenzza_engine.so"):
                return parts[-1]
    raise RuntimeError("libtenzza_engine.so not found in /proc/self/maps")


q_cube5 = '''
    SELECT count(*), sum(c0), sum(sid), min(mn0), max(mx0),
           sum(sp), min(mn1), max(mx1), sum(sg1), min(mng1), max(mxg1),
           sum(sg2), min(mng2), max(mxg2), min(mng3), max(mxg3)
    FROM (
        SELECT
            id, payload, g1, g2, g3,
            count(*) AS c0,
            sum(id) AS sid,
            min(id) AS mn0,
            max(id) AS mx0,
            sum(payload) AS sp,
            min(payload) AS mn1,
            max(payload) AS mx1,
            sum(g1) AS sg1,
            min(g1) AS mng1,
            max(g1) AS mxg1,
            sum(g2) AS sg2,
            min(g2) AS mng2,
            max(g2) AS mxg2,
            min(g3) AS mng3,
            max(g3) AS mxg3
        FROM mixed_pred
        WHERE a = 1 AND s = 'x'
        GROUP BY CUBE(id, payload, g1, g2, g3)
    ) g
'''

q_agg = "SELECT count(*), sum(id), sum(payload) FROM mixed_pred WHERE a = 1 AND s = 'x'"
q_case = '''
    SELECT count(*), sum(id_p), sum(length(s_opt))
    FROM (
        SELECT
            id + 1 AS id_p,
            CASE WHEN payload >= 500 THEN s ELSE '' END AS s_opt
        FROM mixed_pred
        WHERE a = 1 AND s = 'x'
    ) t
'''

os.environ["TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR"] = "1"
os.environ.pop("TENZZA_VRAM_BUDGET_MB", None)
os.environ.pop("TENZZA_GPU_STORE_BUDGET_BYTES", None)

# 1. Streaming WholeFilteredCompressedScan (all_warm=0 -> all_warm=1) on 120,000 rows:
#    warm a=1 (30,000 rows) + cold filter-only VARCHAR s='x' matching across both a=1 and a=0.
with tenzza.connect(
    tzdb_stream_db,
    mode="gpu",
    read_only=True,
    require_native=True,
    device=device,
    cpu_threads=2,
) as gpu:
    gpu.execute("SET tenzza_profile = true")
    gpu.execute(f"SET tenzza_disable_specializations = {str(disabled).lower()}")

    ev0 = tenzza.storage_stats(gpu)["eviction_count"]
    gpu.execute(
        "SELECT sum(hash(a)), sum(hash(id)), sum(hash(payload)), "
        "sum(hash(g1)), sum(hash(g2)), sum(hash(g3)) FROM mixed_pred"
    ).fetchall()
    s0 = tenzza.storage_stats(gpu)
    assert s0["storage_backend"] == "tzdb", s0
    assert s0["eviction_count"] == ev0, s0
    res_warm = s0["resident_bytes"]
    assert res_warm > 0, s0

    lib_path = _find_loaded_engine_lib()
    lib = ctypes.CDLL(lib_path, mode=os.RTLD_NOLOAD | ctypes.RTLD_LOCAL)
    lib.tenzza_mem_set_budget.argtypes = [ctypes.c_int32, ctypes.c_uint64]
    lib.tenzza_mem_set_budget.restype = ctypes.c_int32

    store_live, scratch_live, total_vram = gpu.execute(
        "SELECT store_live_bytes, scratch_live_bytes, total_vram_bytes FROM tenzza_memory_stats()"
    ).fetchone()
    # q_cube5 WalkExecTreeCost is ~57 MiB; 32 MiB headroom enters MORSEL_SPILL streaming while
    # cold VARCHAR s (<=3 MiB) + 2*eval (<=10 MiB) comfortably fit headroom and 75% store cap.
    api_budget = max(
        store_live + scratch_live + (32 << 20),
        ((store_live + (8 << 20)) * 4 + 2) // 3,
    )
    assert api_budget < total_vram, (api_budget, total_vram)
    assert lib.tenzza_mem_set_budget(0, api_budget) == 0
    try:
        # 1a. Cold VARCHAR filter-only s + warm a: must honor BOTH pushed predicates (no S1 mask drop).
        actual = _norm_rows(gpu.execute(q_cube5).fetchall())
        assert actual == exp_cube5, (actual, exp_cube5)
        st = tenzza.status(gpu)
        prof = json.loads(gpu.execute("SELECT tenzza_last_profile_json()").fetchone()[0])
        s1 = tenzza.storage_stats(gpu)
        _assert_no_host_fallback(st)
        assert s1["storage_backend"] == "tzdb", s1
        assert s1["eviction_count"] == ev0, s1
        assert s1["resident_bytes"] > res_warm, (s1, res_warm)
        assert _has_trigger(prof, "WholeFilteredCompressedScan", "all_warm=0"), prof
        assert not _has_trigger(prof, "WholeResident"), prof
        assert not _has_trigger(prof, "WholeCompressedColdLoad"), prof

        # 1b. Now all columns (including s) are warm: all_warm=1 with exact parity.
        actual = _norm_rows(gpu.execute(q_cube5).fetchall())
        assert actual == exp_cube5, (actual, exp_cube5)
        st = tenzza.status(gpu)
        prof = json.loads(gpu.execute("SELECT tenzza_last_profile_json()").fetchone()[0])
        _assert_no_host_fallback(st)
        assert tenzza.storage_stats(gpu)["eviction_count"] == ev0
        assert _has_trigger(prof, "WholeFilteredCompressedScan", "all_warm=1"), prof
        assert not _has_trigger(prof, "WholeFilteredCompressedScan", "all_warm=0"), prof
    finally:
        assert lib.tenzza_mem_set_budget(0, 0) == 0

# 2. Non-streaming TZDB (fresh cold VARCHAR s, 120,000 rows): exercises standard EvalStoreScanFilters
#    at 100k <= N < 131072 and verifies neither a=1 nor s='x' is dropped (and CASE projection parity).
with tenzza.connect(
    tzdb_nostream_db,
    mode="gpu",
    read_only=True,
    require_native=True,
    device=device,
    cpu_threads=2,
) as gpu:
    gpu.execute("SET tenzza_profile = true")
    gpu.execute(f"SET tenzza_disable_specializations = {str(disabled).lower()}")
    ev0 = tenzza.storage_stats(gpu)["eviction_count"]
    gpu.execute("SELECT sum(hash(a)), sum(hash(id)), sum(hash(payload)) FROM mixed_pred").fetchall()
    assert tenzza.storage_stats(gpu)["storage_backend"] == "tzdb"

    actual_agg = _norm_rows(gpu.execute(q_agg).fetchall())
    assert actual_agg == exp_agg, (actual_agg, exp_agg)
    st = tenzza.status(gpu)
    _assert_no_host_fallback(st)
    assert tenzza.storage_stats(gpu)["eviction_count"] == ev0

    actual_case = _norm_rows(gpu.execute(q_case).fetchall())
    assert actual_case == exp_case, (actual_case, exp_case)
    st = tenzza.status(gpu)
    _assert_no_host_fallback(st)
    assert tenzza.storage_stats(gpu)["eviction_count"] == ev0

# 3. Non-streaming plain DuckDB table (no .tzdb, fresh cold VARCHAR s, 120,000 rows).
with tenzza.connect(
    duck_db,
    mode="gpu",
    read_only=True,
    require_native=True,
    device=device,
    cpu_threads=2,
) as gpu:
    gpu.execute("SET tenzza_profile = true")
    gpu.execute(f"SET tenzza_disable_specializations = {str(disabled).lower()}")
    ev0 = tenzza.storage_stats(gpu)["eviction_count"]
    gpu.execute("SELECT sum(hash(a)), sum(hash(id)), sum(hash(payload)) FROM mixed_pred").fetchall()

    actual_agg = _norm_rows(gpu.execute(q_agg).fetchall())
    assert actual_agg == exp_agg, (actual_agg, exp_agg)
    st = tenzza.status(gpu)
    _assert_no_host_fallback(st)
    assert tenzza.storage_stats(gpu)["eviction_count"] == ev0
"""


def _encode_rows(rows_in):
    return json.dumps([[[type(v).__name__, str(v)] for v in r] for r in rows_in])


def _sync_tzdb_mtime(db_path, tzdb_path):
    db_stat = os.stat(db_path)
    tz_stat = os.stat(tzdb_path)
    if tz_stat.st_mtime_ns < db_stat.st_mtime_ns:
        os.utime(tzdb_path, ns=(db_stat.st_atime_ns, db_stat.st_mtime_ns + 1000))


@pytest.mark.skipif(sys.platform != "linux", reason="CUDA/HIP filtered compressed scan AQE")
@pytest.mark.parametrize("disabled", [False, True])
def test_filtered_compressed_scan_semi_join_aqe(tmp_path, monkeypatch, disabled):
    device = os.getenv("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("GPU required")
    monkeypatch.delenv("TENZZA_VRAM_BUDGET_MB", raising=False)
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(int(disabled)))

    rows = 1 << 22
    source_db = tmp_path / "events_source.db"
    stream_db = tmp_path / "events_stream.db"
    stream_tzdb = stream_db.with_suffix(".tzdb")
    shell_db = tmp_path / "events_shell.db"
    shell_tzdb = shell_db.with_suffix(".tzdb")

    def _semi_cube_sql(tbl, rhs_pred):
        return f"""
            SELECT count(*), sum(c0), sum(c1), sum(c2), sum(s0), min(mn0), max(mx0),
                   min(mn1), max(mx1)
            FROM (
                SELECT
                    a.entity_id,
                    a.day_id,
                    count(*) AS c0,
                    count(a.entity_id) AS c1,
                    count(a.day_id) AS c2,
                    sum(a.entity_id) AS s0,
                    min(a.entity_id) AS mn0,
                    max(a.entity_id) AS mx0,
                    min(a.day_id) AS mn1,
                    max(a.day_id) AS mx1
                FROM (
                    SELECT entity_id, day_id
                    FROM {tbl}
                    WHERE flag_a = 1
                ) a
                WHERE EXISTS (
                    SELECT 1
                    FROM {tbl} b
                    WHERE b.entity_id = a.entity_id
                      AND b.day_id = a.day_id
                      AND {rhs_pred}
                )
                GROUP BY CUBE(a.entity_id, a.day_id)
            ) g
        """

    with duckdb.connect(str(source_db), config={"threads": 2}) as cpu:
        cpu.execute(
            f"""
            CREATE TABLE events_stream AS SELECT
                ((i % 262144) * 2147483659) AS entity_id,
                DATE '2024-01-01' + CAST((i // 2) % 16 AS INTEGER) AS day_id,
                CAST(i % 2 AS INTEGER) AS flag_a,
                CAST(((i % 262144) % 3) AS INTEGER) AS flag_b,
                CAST((((i % 262144) + 1) % 3) AS INTEGER) AS flag_c
            FROM range({rows}) s(i)
            """
        )
        cpu.execute("CHECKPOINT")
        exp_semi = cpu.execute(_semi_cube_sql("events_stream", "b.flag_b >= 1")).fetchall()
        exp_semi_neq = cpu.execute(_semi_cube_sql("events_stream", "b.flag_b <> 1")).fetchall()
        exp_cold_tight = cpu.execute(_semi_cube_sql("events_stream", "b.flag_c >= 1")).fetchall()
        assert exp_semi != exp_semi_neq and exp_semi != exp_cold_tight

    shutil.copyfile(source_db, stream_db)

    with duckdb.connect(str(shell_db), config={"threads": 2}) as shell_init:
        shell_init.execute(
            """
            CREATE TABLE events_shell (
                entity_id BIGINT,
                day_id DATE,
                flag_a INTEGER,
                flag_b INTEGER,
                flag_c INTEGER
            )
            """
        )
        shell_init.execute("CHECKPOINT")

    with tenzza.connect(
        str(source_db), mode="auto", read_only=True, device=device, cpu_threads=2
    ) as writer:
        writer.execute(f"COPY events_stream TO '{shell_tzdb}' (FORMAT tenzza)")

    shutil.copyfile(shell_tzdb, stream_tzdb)
    _sync_tzdb_mtime(stream_db, stream_tzdb)

    sub_env = os.environ.copy()
    sub_env.pop("TENZZA_VRAM_BUDGET_MB", None)
    sub_env.pop("TENZZA_GPU_STORE_BUDGET_BYTES", None)
    sub_env["TENZZA_DISABLE_SPECIALIZATIONS"] = str(int(disabled))
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            _FILTERED_SCAN_SUBPROCESS_SCRIPT,
            str(stream_db),
            str(shell_db),
            device,
            str(int(disabled)),
            _encode_rows(exp_semi),
            _encode_rows(exp_semi_neq),
            _encode_rows(exp_cold_tight),
        ],
        env=sub_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Filtered compressed scan CUDA regression subprocess failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )


@pytest.mark.skipif(sys.platform != "linux", reason="CUDA/HIP mixed hot+cold predicate parity")
@pytest.mark.parametrize("disabled", [False, True])
def test_mixed_hot_cold_pushed_predicate_parity(tmp_path, monkeypatch, disabled):
    device = os.getenv("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("GPU required")
    monkeypatch.delenv("TENZZA_VRAM_BUDGET_MB", raising=False)
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(int(disabled)))

    rows = 120000
    source_db = tmp_path / "mixed_source.db"
    tzdb_stream_db = tmp_path / "mixed_tzdb_stream.db"
    tzdb_stream_tzdb = tzdb_stream_db.with_suffix(".tzdb")
    tzdb_nostream_db = tmp_path / "mixed_tzdb_nostream.db"
    tzdb_nostream_tzdb = tzdb_nostream_db.with_suffix(".tzdb")
    duck_db = tmp_path / "mixed_duck.db"

    q_cube5 = """
        SELECT count(*), sum(c0), sum(sid), min(mn0), max(mx0),
               sum(sp), min(mn1), max(mx1), sum(sg1), min(mng1), max(mxg1),
               sum(sg2), min(mng2), max(mxg2), min(mng3), max(mxg3)
        FROM (
            SELECT
                id, payload, g1, g2, g3,
                count(*) AS c0,
                sum(id) AS sid,
                min(id) AS mn0,
                max(id) AS mx0,
                sum(payload) AS sp,
                min(payload) AS mn1,
                max(payload) AS mx1,
                sum(g1) AS sg1,
                min(g1) AS mng1,
                max(g1) AS mxg1,
                sum(g2) AS sg2,
                min(g2) AS mng2,
                max(g2) AS mxg2,
                min(g3) AS mng3,
                max(g3) AS mxg3
            FROM mixed_pred
            WHERE a = 1 AND s = 'x'
            GROUP BY CUBE(id, payload, g1, g2, g3)
        ) g
    """
    q_agg = "SELECT count(*), sum(id), sum(payload) FROM mixed_pred WHERE a = 1 AND s = 'x'"
    q_case = """
        SELECT count(*), sum(id_p), sum(length(s_opt))
        FROM (
            SELECT
                id + 1 AS id_p,
                CASE WHEN payload >= 500 THEN s ELSE '' END AS s_opt
            FROM mixed_pred
            WHERE a = 1 AND s = 'x'
        ) t
    """

    with duckdb.connect(str(source_db), config={"threads": 2}) as cpu:
        cpu.execute(
            f"""
            CREATE TABLE mixed_pred AS SELECT
                i AS id,
                CAST(CASE WHEN (i % 4) = 0 THEN 1 ELSE 0 END AS INTEGER) AS a,
                CASE WHEN (i % 5) = 0 THEN 'x' ELSE 'y_' || CAST(i % 17 AS VARCHAR) END AS s,
                CAST((i * 13) % 1000 AS BIGINT) AS payload,
                CAST(i % 8 AS INTEGER) AS g1,
                CAST(i % 16 AS INTEGER) AS g2,
                CAST(i % 32 AS INTEGER) AS g3
            FROM range({rows}) s(i)
            """
        )
        cpu.execute("CHECKPOINT")
        exp_cube5 = cpu.execute(q_cube5).fetchall()
        exp_agg = cpu.execute(q_agg).fetchall()
        exp_case = cpu.execute(q_case).fetchall()
        only_s_agg = cpu.execute(
            "SELECT count(*), sum(id), sum(payload) FROM mixed_pred WHERE s = 'x'"
        ).fetchall()
        assert exp_agg != only_s_agg and exp_agg[0][0] == 6000 and only_s_agg[0][0] == 24000

    shutil.copyfile(source_db, tzdb_stream_db)
    shutil.copyfile(source_db, tzdb_nostream_db)
    shutil.copyfile(source_db, duck_db)

    with tenzza.connect(
        str(source_db), mode="auto", read_only=True, device=device, cpu_threads=2
    ) as writer:
        writer.execute(f"COPY mixed_pred TO '{tzdb_stream_tzdb}' (FORMAT tenzza)")

    shutil.copyfile(tzdb_stream_tzdb, tzdb_nostream_tzdb)
    _sync_tzdb_mtime(tzdb_stream_db, tzdb_stream_tzdb)
    _sync_tzdb_mtime(tzdb_nostream_db, tzdb_nostream_tzdb)

    sub_env = os.environ.copy()
    sub_env.pop("TENZZA_VRAM_BUDGET_MB", None)
    sub_env.pop("TENZZA_GPU_STORE_BUDGET_BYTES", None)
    sub_env["TENZZA_DISABLE_SPECIALIZATIONS"] = str(int(disabled))
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            _MIXED_PRED_SUBPROCESS_SCRIPT,
            str(tzdb_stream_db),
            str(tzdb_nostream_db),
            str(duck_db),
            device,
            str(int(disabled)),
            _encode_rows(exp_cube5),
            _encode_rows(exp_agg),
            _encode_rows(exp_case),
        ],
        env=sub_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Mixed hot+cold predicate parity subprocess failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
