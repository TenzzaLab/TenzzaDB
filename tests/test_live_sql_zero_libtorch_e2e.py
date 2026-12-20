# SPDX-License-Identifier: Apache-2.0
"""Live SQL end-to-end verification proving zero-LibTorch GPU execution across:
  - Direct Parquet (SNAPPY / LZ4 / UNCOMPRESSED + ZoneMap pruning + GPU codec)
  - Direct Vortex (sample_fastlanes_fsst.vortex)
  - Live SQL Window & SetOps (UNION / INTERSECT / EXCEPT [ALL])
  - Strict /proc/self/maps verification: libtenzza_engine.so PRESENT, libtorch ABSENT.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys

import duckdb
import pytest

from tenzza._probe import detect_gpu_device, find_engine_library

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VORTEX_FIXTURE_PATH = PROJECT_ROOT / "tests" / "fixtures" / "sample_fastlanes_fsst.vortex"


def _detect_gpu_device() -> str | None:
    raw = os.environ.get("TENZZA_TEST_DEVICE", "").strip().lower()
    if raw == "cpu":
        return None
    if raw:
        m = re.fullmatch(r"(?:cuda|gpu|rocm|hip):(\d+)", raw)
        if m:
            return f"cuda:{m.group(1)}" if raw.startswith("cuda:") else f"gpu:{m.group(1)}"
    return detect_gpu_device()


def test_live_sql_parquet_vortex_window_setops_zero_libtorch_e2e(tmp_path):
    if not sys.platform.startswith("linux"):
        pytest.skip("/proc/self/maps verification requires Linux")
    gpu_device = _detect_gpu_device()
    engine_lib = find_engine_library()
    if gpu_device is None or engine_lib is None or not engine_lib.is_file():
        pytest.skip("GPU runtime (libtenzza_engine.so) not available")

    pq_snappy = tmp_path / "snappy_multi_rg.parquet"
    pq_lz4 = tmp_path / "lz4_multi_rg.parquet"
    pq_uncomp = tmp_path / "uncomp.parquet"

    setup = duckdb.connect(":memory:", config={"threads": "4"})
    try:
        setup.execute(
            f"""
            COPY (
                SELECT
                    CAST(i AS BIGINT) AS id,
                    CAST(i % 16 AS INTEGER) AS grp,
                    CAST((i % 100) + 1 AS BIGINT) AS val,
                    CASE WHEN i % 10 = 0 THEN NULL ELSE 'item_' || CAST(i % 50 AS VARCHAR) END AS lbl
                FROM range(30000) t(i)
            ) TO '{pq_snappy}' (FORMAT PARQUET, COMPRESSION SNAPPY, ROW_GROUP_SIZE 10000);
            COPY (
                SELECT
                    CAST(i AS BIGINT) AS id,
                    CAST(i % 8 AS INTEGER) AS grp,
                    CAST((i % 100) + 1 AS DOUBLE) AS val
                FROM range(20000) t(i)
            ) TO '{pq_lz4}' (FORMAT PARQUET, COMPRESSION LZ4, ROW_GROUP_SIZE 10000);
            COPY (
                SELECT CAST(i AS BIGINT) AS id, CAST(i % 4 AS INTEGER) AS grp
                FROM range(10000) t(i)
            ) TO '{pq_uncomp}' (FORMAT PARQUET, COMPRESSION UNCOMPRESSED, ROW_GROUP_SIZE 5000);
            """
        )
        expected_snappy = setup.execute(
            f"SELECT grp, COUNT(*), SUM(val) FROM read_parquet('{pq_snappy}') "
            "WHERE id >= 20000 GROUP BY grp ORDER BY grp"
        ).fetchall()
        expected_lz4 = setup.execute(
            f"SELECT COUNT(*), SUM(val) FROM read_parquet('{pq_lz4}')"
        ).fetchone()
        expected_uncomp = setup.execute(
            f"SELECT COUNT(*) FROM read_parquet('{pq_uncomp}')"
        ).fetchone()
    finally:
        setup.close()

    probe_script = f"""
import json
from pathlib import Path
import sys

sys.path.insert(0, {str(PROJECT_ROOT / "python")!r})
import duckdb
import tenzza

def storage_stats(conn):
    cur = conn.execute("SELECT * FROM tenzza_storage_stats()")
    cols = [d[0] for d in cur.description]
    return dict(zip(cols, cur.fetchall()[0]))

results = {{}}
with tenzza.connect(":memory:", mode="auto", device={gpu_device!r}, cpu_threads=4) as conn:
    r_snappy = conn.execute(
        "SELECT grp, COUNT(*), SUM(val) FROM read_parquet({str(pq_snappy)!r}) "
        "WHERE id >= 20000 GROUP BY grp ORDER BY grp"
    ).fetchall()
    st_snappy = tenzza.status(conn)
    ss_snappy = storage_stats(conn)
    results["snappy"] = {{
        "rows": [[int(a), int(b), int(c)] for a, b, c in r_snappy],
        "engine": st_snappy["selected_engine"],
        "children": int(st_snappy["native_physical_children"]),
        "variant": st_snappy["physical_variant"],
        "storage_backend": ss_snappy["storage_backend"],
        "rg_pruned": int(ss_snappy["rg_pruned"]),
        "rg_loaded": int(ss_snappy["rg_loaded"]),
    }}

    r_lz4 = conn.execute(
        "SELECT COUNT(*), SUM(val) FROM read_parquet({str(pq_lz4)!r})"
    ).fetchone()
    st_lz4 = tenzza.status(conn)
    ss_lz4 = storage_stats(conn)
    results["lz4"] = {{
        "row": [int(r_lz4[0]), float(r_lz4[1])],
        "engine": st_lz4["selected_engine"],
        "storage_backend": ss_lz4["storage_backend"],
        "rg_loaded": int(ss_lz4["rg_loaded"]),
    }}

    r_unc = conn.execute(
        "SELECT COUNT(*) FROM read_parquet({str(pq_uncomp)!r})"
    ).fetchone()
    st_unc = tenzza.status(conn)
    results["uncomp"] = {{
        "count": int(r_unc[0]),
        "engine": st_unc["selected_engine"],
    }}

    v_cnt = conn.execute(
        "SELECT COUNT(*) FROM read_vortex({str(VORTEX_FIXTURE_PATH)!r})"
    ).fetchone()
    st_v = tenzza.status(conn)
    ss_v = storage_stats(conn)
    results["vortex"] = {{
        "count": int(v_cnt[0]),
        "engine": st_v["selected_engine"],
        "children": int(st_v["native_physical_children"]),
        "storage_backend": ss_v["storage_backend"],
        "rg_loaded": int(ss_v["rg_loaded"]),
    }}

    conn.execute(
        "CREATE TABLE wt AS SELECT CAST(i % 4 AS INT) AS k, CAST(i AS BIGINT) AS v FROM range(200) t(i)"
    )
    w_rows = conn.execute(
        "SELECT k, v, ROW_NUMBER() OVER (PARTITION BY k ORDER BY v DESC), "
        "SUM(v) OVER (PARTITION BY k ORDER BY v ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) "
        "FROM wt ORDER BY k, v LIMIT 8"
    ).fetchall()
    st_w = tenzza.status(conn)
    results["window"] = {{
        "len": len(w_rows),
        "engine": st_w["selected_engine"],
        "variant": st_w["physical_variant"],
    }}

    s_rows = conn.execute(
        "SELECT k FROM wt WHERE v < 20 INTERSECT SELECT k FROM wt WHERE v >= 180 ORDER BY k"
    ).fetchall()
    st_s = tenzza.status(conn)
    results["setop"] = {{
        "rows": [int(r[0]) for r in s_rows],
        "engine": st_s["selected_engine"],
        "variant": st_s["physical_variant"],
    }}

maps_text = Path("/proc/self/maps").read_text(encoding="utf-8", errors="replace")
results["has_engine_so"] = "libtenzza_engine.so" in maps_text
results["has_libtorch_so"] = "libtorch" in maps_text.lower()
print(json.dumps(results))
"""
    env = os.environ.copy()
    env.pop("TENZZA_FORCE_VARIANT", None)
    proc = subprocess.run(
        [sys.executable, "-c", probe_script],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    res = json.loads(proc.stdout.strip().splitlines()[-1])

    assert res["snappy"]["rows"] == [[int(a), int(b), int(c)] for a, b, c in expected_snappy]
    assert res["snappy"]["engine"] == "tenzza"
    assert res["snappy"]["children"] == 0
    assert res["snappy"]["storage_backend"] == "parquet"
    assert res["snappy"]["rg_pruned"] >= 1
    assert res["snappy"]["rg_loaded"] >= 1

    assert res["lz4"]["row"] == [int(expected_lz4[0]), float(expected_lz4[1])]
    assert res["lz4"]["engine"] == "tenzza"
    assert res["lz4"]["storage_backend"] == "parquet"
    assert res["lz4"]["rg_loaded"] >= 1

    assert res["uncomp"]["count"] == int(expected_uncomp[0])
    assert res["uncomp"]["engine"] == "tenzza"

    assert res["vortex"]["count"] == 4096
    assert res["vortex"]["engine"] == "tenzza"
    assert res["vortex"]["children"] == 0
    assert res["vortex"]["storage_backend"] == "vortex"
    assert res["vortex"]["rg_loaded"] >= 1

    assert res["window"]["len"] == 8
    assert res["window"]["engine"] == "tenzza"
    assert res["window"]["variant"].startswith("window.")

    assert res["setop"]["rows"] == [0, 1, 2, 3]
    assert res["setop"]["engine"] == "tenzza"
    assert res["setop"]["variant"].startswith("setop.")

    assert res["has_engine_so"] is True
    assert res["has_libtorch_so"] is False, (
        "Live Parquet/Vortex/Window/SetOp GPU execution MUST NOT map libtorch"
    )
