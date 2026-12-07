"""Contract of the per-query measurement-noise report.

Direction 0 asks whether two runs of one commit agree on every query's sp_d.
These tests pin what the report is allowed to claim about that from a single
run's samples: a band, not a promise, and a refusal to judge a query whose
samples are missing.
"""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

_MODULE_PATH = Path(__file__).with_name("summarize_run_noise.py")
_SPEC = importlib.util.spec_from_file_location("summarize_run_noise", _MODULE_PATH)
noise = importlib.util.module_from_spec(_SPEC)
sys.modules["summarize_run_noise"] = noise
_SPEC.loader.exec_module(noise)

# Q42's real samples from the 2026-09-27 GPU run: the engines jitter about
# 1.3x each and do not co-move, so a five-sample median is not pinned down.
Q42_SAMPLES = {
    "native": [0.001661, 0.001859, 0.001650, 0.001766, 0.002157],
    "duckdb": [0.007508, 0.005921, 0.006537, 0.006298, 0.005713],
}


def _result(qid, native, duckdb):
    return {
        "qid": qid,
        "status": "PASS",
        "native": {"samples": list(native)},
        "duckdb": {"samples": list(duckdb)},
    }


def test_a_quiet_query_needs_no_extra_samples():
    report = noise.summarize_noise(
        [_result(1, [0.001, 0.001, 0.001, 0.001, 0.001],
                 [0.002, 0.002, 0.002, 0.002, 0.002])]
    )
    row = report["rows"][0]
    assert row["single_band"] == 0.0
    assert row["difference_band"] == 0.0
    assert row["within_budget"] is True
    assert row["runs_for_budget"] == 5
    assert report["over_budget"] == []


def test_the_real_q42_samples_are_reported_as_too_wide_for_the_budget():
    report = noise.summarize_noise([_result(42, **Q42_SAMPLES)])
    row = report["rows"][0]
    assert row["speedup_vs_duckdb"] > 3.0
    # A five-sample median here is good to roughly +/-15%, so the two-run gap
    # has to be far outside a 10% budget and the fix is more samples.
    assert row["difference_band"] > 0.20
    assert row["within_budget"] is False
    assert row["runs_for_budget"] > 20
    assert [entry["qid"] for entry in report["over_budget"]] == [42]


def test_a_query_with_no_samples_is_skipped_rather_than_judged():
    report = noise.summarize_noise(
        [
            _result(7, [0.001], [0.002, 0.002]),
            _result(8, [], []),
            _result(9, [0.001, 0.001], [0.002, 0.002]),
        ]
    )
    assert report["skipped"] == [7, 8]
    assert [row["qid"] for row in report["rows"]] == [9]


def test_rows_are_ordered_worst_first():
    report = noise.summarize_noise(
        [
            _result(1, [0.001, 0.001, 0.001, 0.001], [0.002, 0.002, 0.002, 0.002]),
            _result(2, [0.001, 0.004, 0.001, 0.004], [0.002, 0.008, 0.002, 0.008]),
        ]
    )
    assert [row["qid"] for row in report["rows"]] == [2, 1]


def test_the_seed_is_reproducible_and_the_estimate_is_stable_across_seeds():
    first = noise.summarize_noise([_result(42, **Q42_SAMPLES)], seed=11)
    second = noise.summarize_noise([_result(42, **Q42_SAMPLES)], seed=11)
    other = noise.summarize_noise([_result(42, **Q42_SAMPLES)], seed=12)
    assert first["rows"][0]["difference_band"] == second["rows"][0]["difference_band"]
    # Five distinct sample values make the bootstrapped percentile quantized,
    # so a different seed may land on the same value; what must not happen is
    # the estimate wandering, since the report is read as an order of magnitude.
    assert other["rows"][0]["difference_band"] == pytest.approx(
        first["rows"][0]["difference_band"], rel=0.2
    )


def test_cli_exits_nonzero_when_a_query_cannot_be_measured(tmp_path, capsys):
    path = tmp_path / "run.json"
    path.write_text(json.dumps({"results": [_result(42, **Q42_SAMPLES)]}))
    assert noise.main([str(path)]) == 1
    assert "NOISE=too-wide" in capsys.readouterr().out


def test_cli_exits_zero_when_every_query_fits(tmp_path, capsys):
    path = tmp_path / "run.json"
    path.write_text(json.dumps({"results": [
        _result(1, [0.001, 0.001, 0.001], [0.002, 0.002, 0.002]),
    ]}))
    assert noise.main([str(path)]) == 0
    assert "NOISE=ok" in capsys.readouterr().out


def test_cli_with_no_usable_query_is_unknown_not_a_pass(tmp_path, capsys):
    path = tmp_path / "run.json"
    path.write_text(json.dumps({"results": [_result(8, [], [])]}))
    assert noise.main([str(path)]) == 1
    output = capsys.readouterr().out
    assert "queries=0" in output
    assert "NOISE=unknown" in output
