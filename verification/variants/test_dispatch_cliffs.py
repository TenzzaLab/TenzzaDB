# SPDX-License-Identifier: Apache-2.0
"""Pytest suite for production dispatch cliff sweeps.

Covers E5 default 500,001-row cliff, tile+-1 tails (255/256/257/1023/1024/1025),
B1/B2/B3 NDV cliffs (16/32/33/512/65536/65537/131072), bitmask distinct cliffs
(255/256/257), and 262K VARCHAR dict-lift cliffs (65535/65537) across:
  DuckDB CPU == Default GPU == Fresh-Process TENZZA_DISABLE_SPECIALIZATIONS=1 == Forced Variant.
R5 joins, HLL, ordered DISTINCT ON, masked leaves and dictionaries use the first three modes.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys

import duckdb
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for _entry in (str(PROJECT_ROOT / "python"), str(PROJECT_ROOT)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from verification.core.gpu_probe import (  # noqa: E402
    is_gpu_available,
    is_gpu_device,
    resolve_device,
)
from verification.core.obligations import Verdict  # noqa: E402
from verification.differential.cliffs import (  # noqa: E402
    CLIFF_CASES,
    E5_PRODUCTION_ROWS,
    TILE_TAIL_COUNTS,
    build_cliffs_db,
    run_cliff_sweep,
)


def _target_gpu_device() -> str | None:
    raw = (
        os.environ.get("TENZZA_TEST_DEVICE")
        or os.environ.get("TENZZA_DEVICE")
        or "auto"
    ).strip()
    resolved = resolve_device(raw)
    if not is_gpu_device(resolved):
        return None
    dev_idx = int(resolved.split(":")[1]) if ":" in resolved else 0
    if not is_gpu_available(dev_idx):
        if raw.lower() not in ("", "auto"):
            pytest.fail(f"Requested GPU device {raw!r} ({resolved!r}) is not available")
        return None
    return resolved


def test_cliff_catalog_covers_required_boundaries() -> None:
    """Pure-CPU contract test ensuring all production cliff boundaries are present."""
    assert E5_PRODUCTION_ROWS == 500_001
    assert TILE_TAIL_COUNTS == (255, 256, 257, 1023, 1024, 1025)

    ids = {c.case_id for c in CLIFF_CASES}
    for n in TILE_TAIL_COUNTS:
        assert f"tile_tail_{n}_ungrouped" in ids
        assert f"tile_tail_{n}_grouped" in ids

    required_ids = {
        "e5_500001_ungrouped_threshold",
        "ndv_b1_16_groups",
        "ndv_b1_32_groups",
        "ndv_b1_to_b2_33_groups",
        "ndv_b2_512_groups",
        "ndv_b2_65536_groups",
        "ndv_b3_65537_groups",
        "ndv_b3_131072_groups",
        "dict_lift_bitmask_distinct_255",
        "dict_lift_bitmask_distinct_256",
        "dict_lift_bitmask_distinct_257",
        "dict_lift_varchar_65535",
        "dict_lift_varchar_65537",
        "dedup_4096_dense_key_semi_ndf2",
        "dedup_262144_sparse_key_mark",
        "hll_65",
        "distinct_on_packed",
        "masked_leaf_1",
        "cross_rg_above",
    }
    assert required_ids.issubset(ids)


def test_cliff_fixture_cpu_smoke(tmp_path: Path) -> None:
    """Pure-CPU check that the cliff fixture builds cleanly with exact row counts."""
    db_path = build_cliffs_db(tmp_path / "cliffs_smoke.db")
    con = duckdb.connect(str(db_path), read_only=True, config={"threads": "2"})
    try:
        assert con.execute("SELECT COUNT(*) FROM cliff_500001").fetchone()[0] == 500_001
        for n in TILE_TAIL_COUNTS:
            assert con.execute(f"SELECT COUNT(*) FROM tile_{n}").fetchone()[0] == n
    finally:
        con.close()


def test_production_dispatch_cliffs_four_way_parity(tmp_path: Path) -> None:
    """Verify parity and positive GPU execution across every applicable mode."""
    device = _target_gpu_device()
    if device is None:
        pytest.skip("GPU device required for production dispatch cliff sweep")

    report_file = tmp_path / "dispatch_cliffs_obligations.json"
    report = run_cliff_sweep(
        device=device,
        workdir=tmp_path / "work",
        report_path=report_file,
    )
    assert report_file.is_file()
    assert report["registered_count"] == sum(len(case.modes) for case in CLIFF_CASES)
    assert report["missing_count"] == 0
    assert report["unexpected_count"] == 0
    assert report["overall_verdict"] == Verdict.PASS.value, (
        f"Production dispatch cliff sweep failed: "
        f"failed={report['failed_attempt_ids']} "
        f"miss={report['miss_attempt_ids']} "
        f"records={[r for r in report['records'] if r['verdict'] != 'PASS']}"
    )
    assert report["passed"] is True
