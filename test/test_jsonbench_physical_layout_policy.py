import json
import sys
from pathlib import Path

import pytest


RUNNER_DIR = (
    Path(__file__).resolve().parents[1]
    / "scripts/experiments/jsonbench/experiment_5090_v3"
)
if str(RUNNER_DIR) not in sys.path:
    sys.path.insert(0, str(RUNNER_DIR))

from configuration import (  # noqa: E402
    LOGICAL_WIDTH_STORAGE_POLICY,
    PACKED_STORAGE_POLICY,
    PHYSICAL_LAYOUT_MARKER,
    physical_layout_policy,
    physical_layout_profile,
)
from common import manifest_info  # noqa: E402
from init_tensda_v3 import init_environment, layout_is_current  # noqa: E402
from run_full_init_stream import summary_is_complete  # noqa: E402
from run_tensda_v3 import (  # noqa: E402
    normalized_output_sha256,
    require_layout,
    require_current_layout,
)


def test_official_init_environment_locks_adaptive_storage_policy(
    monkeypatch, tmp_path
):
    for key in PACKED_STORAGE_POLICY:
        monkeypatch.setenv(key, "unexpected")

    environment = init_environment(
        tmp_path,
        tmp_path / "data",
        tmp_path / "storage",
        tmp_path / "metadata",
        tmp_path / "profile.json",
        ["KIND"],
    )

    assert {
        key: environment[key] for key in PACKED_STORAGE_POLICY
    } == PACKED_STORAGE_POLICY


def test_query_requires_exact_physical_layout_marker(tmp_path):
    marker = tmp_path / PHYSICAL_LAYOUT_MARKER

    with pytest.raises(RuntimeError, match="Missing physical layout marker"):
        require_current_layout(tmp_path)

    marker.write_text(
        json.dumps({"id": "stale", "environment": {}}),
        encoding="utf-8",
    )
    assert not layout_is_current(tmp_path)
    with pytest.raises(RuntimeError, match="Physical layout policy mismatch"):
        require_current_layout(tmp_path)

    marker.write_text(
        json.dumps(physical_layout_policy()),
        encoding="utf-8",
    )
    assert layout_is_current(tmp_path)
    assert require_current_layout(tmp_path) == physical_layout_policy()


def test_nonofficial_layout_is_explicitly_opt_in(tmp_path):
    marker = tmp_path / PHYSICAL_LAYOUT_MARKER
    policy = physical_layout_profile("logical-width-arena")
    marker.write_text(json.dumps(policy), encoding="utf-8")

    with pytest.raises(RuntimeError, match="Physical layout policy mismatch"):
        require_current_layout(tmp_path)
    assert require_layout(
        tmp_path, allow_nonofficial=True
    ) == policy


def test_layout_profiles_apply_encoding_policy_uniformly():
    arena = physical_layout_profile("logical-width-arena")

    assert arena["environment"] == LOGICAL_WIDTH_STORAGE_POLICY
    assert all(
        value == "0"
        for key, value in arena["environment"].items()
        if key.startswith("TCR_PACKED_")
        and key
        not in {
            "TCR_PACKED_INT64_BLOCK_ELEMENTS",
            "TCR_PACKED_INT64_FRAME_ELEMENTS",
            "TCR_PACKED_INT64_DELTA_FRAME_ELEMENTS",
            "TCR_PACKED_UNSIGNED_MIN_ELEMENTS",
            "TCR_PACKED_STORAGE_ALIGNMENT",
        }
    )


def test_full_init_summary_requires_current_layout_policy(tmp_path):
    summary_path = tmp_path / "init_summary.json"
    summary = {
        "status": "ok",
        "row_count": 1_000_000,
        "requested_materialized_paths": [],
    }
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    assert not summary_is_complete(summary_path, "1M")

    summary["physical_layout_policy"] = physical_layout_policy()
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    assert summary_is_complete(summary_path, "1M")


def test_correctness_sha_is_order_independent(tmp_path):
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    first.write_text(
        json.dumps([
            {"event": "b", "count": 2},
            {"event": "a", "count": 1},
        ]),
        encoding="utf-8",
    )
    second.write_text(
        json.dumps([
            {"count": 1, "event": "a"},
            {"count": 2, "event": "b"},
        ]),
        encoding="utf-8",
    )
    assert normalized_output_sha256(first, "Q1") == normalized_output_sha256(
        second, "Q1"
    )


def test_unpacked_manifest_is_rejected(tmp_path):
    manifest = (
        tmp_path / "JSON_TEST" / "BLUESKY" / "_manifest.json"
    )
    manifest.parent.mkdir(parents=True)
    manifest.write_text(
        json.dumps({"format_version": "columnar_manifest", "length": 3}),
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="columnar_manifest_arena_v1"):
        manifest_info(tmp_path)
