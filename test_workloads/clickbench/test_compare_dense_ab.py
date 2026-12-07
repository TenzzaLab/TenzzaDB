"""Contract of the full-suite dense A/B comparison.

The comparison has to answer "did the swap move anything the machine did not
move anyway", so these tests pin the drift correction rather than the table.
"""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

_MODULE_PATH = Path(__file__).with_name("compare_dense_ab.py")
_SPEC = importlib.util.spec_from_file_location("compare_dense_ab", _MODULE_PATH)
comparison = importlib.util.module_from_spec(_SPEC)
sys.modules["compare_dense_ab"] = comparison
_SPEC.loader.exec_module(comparison)


def _result(qid, native_ms):
    """One benchmark entry with native samples in seconds and a DuckDB baseline."""
    return {
        "qid": qid,
        "status": "PASS" if native_ms < 3.0 else "FAIL",
        "native": {"samples": [native_ms / 1000.0] * 3},
        "duckdb": {"samples": [6.0 / 1000.0] * 3},
    }


def _suite(native_ms):
    return {qid: _result(qid, value) for qid, value in native_ms.items()}


def test_drift_is_taken_from_the_unaffected_queries():
    off = _suite({1: 1.0, 2: 2.0, 3: 2.0, 41: 3.0})
    # Every query is 10% slower in the second run; only Q41 additionally gained.
    on = _suite({1: 1.1, 2: 2.2, 3: 2.2, 41: 3.3 / 1.42})
    report = comparison.compare(off, on)
    assert report["drift_median_ratio"] == pytest.approx(1.1, abs=1e-6)
    assert [row["qid"] for row in report["outliers"]] == [41]
    assert report["outliers"][0]["ratio"] == pytest.approx(1.1 / 1.42, abs=1e-6)


def test_uniform_drift_produces_no_outlier():
    off = _suite({1: 1.0, 2: 2.0, 3: 4.0, 41: 3.0})
    on = _suite({1: 1.25, 2: 2.5, 3: 5.0, 41: 3.75})
    report = comparison.compare(off, on)
    assert report["drift_median_ratio"] == pytest.approx(1.25, abs=1e-6)
    assert report["outliers"] == []


def test_pass_counts_and_flips_are_reported_per_side():
    off = _suite({1: 2.0, 41: 3.0})
    on = _suite({1: 3.5, 41: 2.0})
    report = comparison.compare(off, on)
    assert report["passes_off"] == 1
    assert report["passes_on"] == 1
    assert [(row["qid"], row["off_status"], row["on_status"]) for row in report["flips"]] == [
        (1, "PASS", "FAIL"), (41, "FAIL", "PASS")
    ]


def test_repeatability_flags_the_query_whose_ratio_moved():
    # Same commit twice: the controls hold still, but Q41's ratio moved 20% --
    # the failure mode direction 0 exists to catch, on a 10% budget.
    first = _suite({1: 1.0, 2: 2.0, 3: 2.0, 41: 3.0})
    second = _suite({1: 1.0, 2: 2.0, 3: 2.0, 41: 2.5})
    report = comparison.compare_repeatability(first, second)
    assert report["median_speedup_delta"] == pytest.approx(0.0, abs=1e-9)
    assert [row["qid"] for row in report["over_budget"]] == [41]
    assert report["worst"] == pytest.approx(0.2, abs=1e-9)


def test_repeatability_accepts_two_runs_inside_the_budget():
    first = _suite({1: 1.0, 2: 2.0, 41: 3.0})
    second = _suite({1: 1.02, 2: 2.04, 41: 3.06})
    report = comparison.compare_repeatability(first, second)
    assert report["over_budget"] == []
    assert report["worst"] == pytest.approx(0.0196, abs=1e-3)
    assert all(row["within_budget"] for row in report["rows"])


def test_repeatability_separates_machine_drift_from_ratio_drift():
    # Q41's native time doubled, but so did DuckDB's, so its ratio is identical:
    # drift that moves both engines is not evidence the measurement is unstable.
    first = {
        41: {
            "qid": 41,
            "status": "PASS",
            "native": {"samples": [1.0 / 1000.0] * 3},
            "duckdb": {"samples": [6.0 / 1000.0] * 3},
        }
    }
    second = {
        41: {
            "qid": 41,
            "status": "PASS",
            "native": {"samples": [2.0 / 1000.0] * 3},
            "duckdb": {"samples": [12.0 / 1000.0] * 3},
        }
    }
    report = comparison.compare_repeatability(first, second)
    row = report["rows"][0]
    assert row["native_ratio"] == pytest.approx(2.0, abs=1e-9)
    assert row["speedup_delta"] == pytest.approx(0.0, abs=1e-9)
    assert row["within_budget"] is True


def test_repeatability_reports_an_unmeasurable_median_as_over_budget():
    first = _suite({41: 3.0})
    second = _suite({41: 3.0})
    second[41]["duckdb"]["samples"] = []
    report = comparison.compare_repeatability(first, second)
    assert report["unmeasurable"] == [41]
    assert [row["qid"] for row in report["over_budget"]] == [41]


def _write_json(path, entries):
    path.write_text(json.dumps({"results": list(entries)}))


def test_repeatability_cli_exits_nonzero_when_a_query_is_over_budget(
    tmp_path, monkeypatch
):
    # Same commit twice with Q41's ratio moving 20%: the wrapper has to be able
    # to gate on the exit code, not on someone reading the table.
    first, second = tmp_path / "a.json", tmp_path / "b.json"
    _write_json(first, [_result(41, 3.0)])
    _write_json(second, [_result(41, 2.5)])
    monkeypatch.setattr(
        sys, "argv", ["compare_dense_ab.py", "--repeatability", str(first), str(second)]
    )
    assert comparison.main() == 1


def test_repeatability_cli_exits_zero_inside_the_budget(tmp_path, monkeypatch):
    first, second = tmp_path / "a.json", tmp_path / "b.json"
    _write_json(first, [_result(41, 3.0)])
    _write_json(second, [_result(41, 3.05)])
    monkeypatch.setattr(
        sys, "argv", ["compare_dense_ab.py", "--repeatability", str(first), str(second)]
    )
    assert comparison.main() == 0


def test_repeatability_cli_honours_the_budget_flag(tmp_path, monkeypatch):
    # 5% apart: inside the default 10% budget, outside a 1% one.
    first, second = tmp_path / "a.json", tmp_path / "b.json"
    _write_json(first, [_result(41, 3.0)])
    _write_json(second, [_result(41, 3.15)])
    monkeypatch.setattr(
        sys,
        "argv",
        ["compare_dense_ab.py", "--repeatability", "--budget", "0.01",
         str(first), str(second)],
    )
    assert comparison.main() == 1


def test_repeatability_cli_rejects_a_missing_argument(tmp_path, monkeypatch):
    first = tmp_path / "a.json"
    _write_json(first, [_result(41, 3.0)])
    monkeypatch.setattr(
        sys, "argv", ["compare_dense_ab.py", "--repeatability", str(first)]
    )
    assert comparison.main() == 2


def _run_with_state(qid, native_ms, duckdb_ms, native_state=None):
    entry = _result(qid, native_ms)
    entry["duckdb"] = {"samples": [duckdb_ms / 1000.0] * 3}
    entry["native"].update(native_state or {})
    return entry


def test_state_differences_ignore_timing_and_missing_fields():
    first = {"cuda_graph_captured": False, "cuda_graph_hit": False,
             "native_scan_time_ns": 100, "support_code": "SUPPORTED"}
    second = {"cuda_graph_captured": True, "cuda_graph_hit": False,
              "native_scan_time_ns": 999, "selected_engine": "tqex"}
    differences = comparison._state_differences(first, second)
    assert [item["field"] for item in differences] == ["cuda_graph_captured"]
    assert differences[0]["first"] is False
    assert differences[0]["second"] is True


def test_a_query_whose_native_median_moved_alone_is_flagged_as_a_native_mover():
    first = {1: _run_with_state(1, 4.0, 1.5)}
    second = {1: _run_with_state(1, 1.5, 1.4)}
    report = comparison.compare_repeatability(first, second)
    row = report["rows"][0]
    assert row["native_ratio"] == pytest.approx(0.375, abs=1e-6)
    assert row["duckdb_ratio"] == pytest.approx(0.9333, abs=1e-3)
    assert row["within_budget"] is False
    assert [mover["qid"] for mover in report["over_budget"]] == [1]


def test_common_mode_drift_is_not_a_native_mover():
    # Both engines 25% slower: the ratio is untouched, so this is not the
    # instability the budget is about.
    first = {1: _run_with_state(1, 4.0, 1.5)}
    second = {1: _run_with_state(1, 5.0, 1.875)}
    report = comparison.compare_repeatability(first, second)
    row = report["rows"][0]
    assert row["native_ratio"] == pytest.approx(1.25, abs=1e-6)
    assert row["duckdb_ratio"] == pytest.approx(1.25, abs=1e-6)
    assert row["within_budget"] is True
    assert report["over_budget"] == []


def test_a_flipped_engine_flag_is_reported_against_the_query():
    first = {1: _run_with_state(1, 4.0, 1.5, {"cuda_graph_captured": False,
                                              "cuda_graph_reason": "BUILDING"})}
    second = {1: _run_with_state(1, 1.5, 1.4, {"cuda_graph_captured": True,
                                               "cuda_graph_reason": "READY"})}
    report = comparison.compare_repeatability(first, second)
    fields = {item["field"]: (item["first"], item["second"])
              for item in report["rows"][0]["native_state_differences"]}
    assert fields == {"cuda_graph_captured": (False, True),
                      "cuda_graph_reason": ("BUILDING", "READY")}


def test_native_movers_are_printed_with_their_state_differences(
    tmp_path, monkeypatch, capsys
):
    first, second = tmp_path / "a.json", tmp_path / "b.json"
    _write_json(first, [_run_with_state(4, 4.4, 1.6, {"cuda_graph_captured": False})])
    _write_json(second, [_run_with_state(4, 1.6, 1.5, {"cuda_graph_captured": True})])
    monkeypatch.setattr(
        sys, "argv", ["compare_dense_ab.py", "--repeatability", str(first), str(second)]
    )
    assert comparison.main() == 1
    output = capsys.readouterr().out
    assert "native-only movers" in output
    assert "Q 4 native x0.36 vs duckdb x0.94" in output
    assert "cuda_graph_captured=False->True" in output
