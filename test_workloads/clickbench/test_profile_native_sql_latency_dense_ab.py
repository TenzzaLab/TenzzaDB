"""Contract of the in-process dense-swap A/B diagnostic.

A cross-process off/on A/B inherits the machine drift between the two runs,
which on this workload is as large as the effect under test. These tests pin
the alternation that removes it.
"""
import importlib.util
import os
import sys
import types
from pathlib import Path

import pytest

_MODULE_PATH = Path(__file__).with_name("profile_native_sql_latency.py")
_SPEC = importlib.util.spec_from_file_location("profile_native_sql_latency", _MODULE_PATH)
profile = importlib.util.module_from_spec(_SPEC)
sys.modules["profile_native_sql_latency"] = profile
_SPEC.loader.exec_module(profile)


class _RecordingMeasure:
    """Stands in for the timed execution and records the swap it observed."""

    def __init__(self, off_ms=2.0, on_ms=1.0, tag="native"):
        self.off_ms, self.on_ms, self.tag = off_ms, on_ms, tag
        self.observed = []

    def __call__(self, connection, sql, device):
        swap = os.environ.get("TQEX_FILTERED_RESIDENT_INPUT")
        self.observed.append(swap)
        elapsed = self.on_ms if swap not in ("0", "off", "false") else self.off_ms
        return {"complete_sql_ms": elapsed}, ["c"], ((1,),)


@pytest.fixture()
def dense_env():
    original = os.environ.pop("TQEX_FILTERED_RESIDENT_INPUT", None)
    yield
    if original is None:
        os.environ.pop("TQEX_FILTERED_RESIDENT_INPUT", None)
    else:
        os.environ["TQEX_FILTERED_RESIDENT_INPUT"] = original


def test_dense_ab_alternates_the_swap_within_one_process(monkeypatch, dense_env):
    recorder = _RecordingMeasure()
    monkeypatch.setattr(profile, "measure", recorder)
    executor = types.SimpleNamespace(connection=types.SimpleNamespace(tag="native"))
    outputs = []
    off, on = profile.dense_ab_pairs(executor, "SELECT 1", "cpu", 3, outputs)
    assert recorder.observed == ["0", "1", "1", "0", "0", "1"]
    assert [sample["dense_swap"] for sample in on] == [True, True, True]
    assert [sample["dense_swap"] for sample in off] == [False, False, False]
    # Both sides feed the oracle comparison, so a swap that changed the answer
    # is caught rather than only timed.
    assert len(outputs) == 6
    assert len(off) == len(on) == 3


def test_dense_ab_reports_paired_medians(dense_env):
    off = [{"complete_sql_ms": value} for value in (4.0, 2.0, 3.0)]
    on = [{"complete_sql_ms": value} for value in (1.0, 9.0, 2.0)]
    report = profile.summarize_dense_ab(off, on)
    assert report["pairs"] == 3
    assert report["dense_off_median_ms"] == 3.0
    assert report["dense_on_median_ms"] == 2.0
    assert report["dense_on_over_off"] == pytest.approx(2.0 / 3.0)
    # Per-pair ratios (0.25, 4.5, 2/3) median to 2/3, not the ratio of medians.
    assert report["dense_on_over_off_paired"] == pytest.approx(2.0 / 3.0)
    # The build-charged first sample stays visible beside the warm median.
    assert report["dense_off_first_sample_ms"] == 4.0
    assert report["dense_on_first_sample_ms"] == 1.0


def test_dense_ab_runs_one_sided_when_asked(monkeypatch, dense_env):
    recorder = _RecordingMeasure()
    monkeypatch.setattr(profile, "measure", recorder)
    executor = types.SimpleNamespace(connection=types.SimpleNamespace(tag="native"))
    outputs, samples, duckdb_samples = [], [], []
    profile.interleaved_samples(executor, None, 41, "SELECT 1", "cpu", 2, False,
                                samples, outputs, duckdb_samples)
    assert len(samples) == len(outputs) == 2
    assert duckdb_samples == []
    assert recorder.observed == [None, None]

