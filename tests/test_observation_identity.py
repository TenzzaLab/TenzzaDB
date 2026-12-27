# SPDX-License-Identifier: LicenseRef-MITNAR-1.0
# Copyright 2026 TenzzaLab
"""Measured group counts belong to the same stable input and grouping sets."""

from collections import Counter
import json
import os
from pathlib import Path
import shutil
import subprocess

import duckdb
import pytest

import tenzza
from tenzza._probe import detect_gpu_device


def test_observations_require_a_complete_repeatable_input(tmp_path, monkeypatch):
    device = os.getenv("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("Native device required")
    db = str(tmp_path / "observation.db")
    base = "SELECT k, count(*) FROM sample GROUP BY k"
    # The predicate always holds, but the RNG is still volatile and consumes state.
    volatile = "SELECT k, count(*) FROM sample WHERE random() >= 0 GROUP BY k"
    by_k = "SELECT k, j, count(*) FROM sample GROUP BY GROUPING SETS ((k,j), (k))"
    by_j = "SELECT k, j, count(*) FROM sample GROUP BY GROUPING SETS ((k,j), (j))"
    with duckdb.connect(db, config={"threads": 2}) as cpu:
        cpu.execute("""
            CREATE TABLE sample AS
            SELECT ((i % 16) * 100000)::INTEGER k, ((i % 97) * 100000)::INTEGER j
            FROM range(100000) t(i)
        """)
        expected = {q: Counter(cpu.execute(q).fetchall()) for q in (base, volatile, by_k, by_j)}
        assert len(expected[by_j]) - len(expected[by_k]) == 81

    monkeypatch.delenv("TENZZA_DISABLE_SPECIALIZATIONS", raising=False)
    with tenzza.connect(db, device=device, read_only=True, mode="gpu",
                        require_native=True, cpu_threads=2) as con:
        con.execute("SET tenzza_profile=true")
        con.execute("SET tenzza_disable_rule='SubtreeMultiAggRecognize'")

        def measured(query):
            assert Counter(con.execute(query).fetchall()) == expected[query]
            status = tenzza.status(con)
            assert status["selected_engine"] == "tenzza" and not status["cpu_fallback_executions"]
            profile = json.loads(con.execute("SELECT tenzza_last_profile_json()").fetchone()[0])
            return profile["data_feature_trust"] == "BuildSideMeasured"

        assert not measured(base)
        assert measured(base)
        assert not measured(volatile)
        assert not measured(volatile)
        assert not measured(by_k)
        assert not measured(by_j)


def test_join_feedback_never_borrows_child_identity(tmp_path):
    root = Path(__file__).resolve().parents[1]
    libdir = root / "extension/build/release/src"
    compiler = shutil.which("c++")
    if not compiler or not (libdir / "libduckdb.so").is_file():
        pytest.skip("requires the Linux native DuckDB build")
    source = tmp_path / "join_feedback.cpp"
    source.write_text(r"""
#include "duckdb.hpp"
#include "duckdb/execution/execution_context.hpp"
#include "duckdb/parallel/thread_context.hpp"
#include "executor/operators/join_sink_probe.hpp"
#include <cassert>
using namespace duckdb;
using namespace duckdb::tenzza;

struct Sink : IRuntimeStatsSink {
    unsigned writes = 0;
    void RecordObservedBreakerStats(const BreakerStatsKey &key, const ObservedBreakerStats &stats) override {
        assert(key == BreakerStatsKey(11, 2, 23) && stats.actual_rows == 7);
        ++writes;
    }
};

int main() {
    DuckDB db(nullptr);
    Connection con(db);
    ThreadContext thread(*con.context);
    ExecutionContext ctx(*con.context, thread, nullptr);
    ExecutionStats stats;
    ExecRuntimeState state(ctx, 0, "", stats, nullptr);
    ExecNode join;
    join.kind = ExecNodeKind::COMPARISON_JOIN;
    join.children.push_back(make_shared_ptr<ExecNode>());
    auto &child = join.children.front()->est_stats;
    child.populated = true;
    child.source_table_hash = 31;
    child.source_committed_epoch = 5;
    child.stage_fingerprint = 41;
    auto &own = join.est_stats;
    own.populated = true;
    own.source_table_hash = 11;
    own.source_committed_epoch = 2;
    DeviceTable build;
    build.row_count = 7;
    Sink sink;
    AqeRuntimeDriver driver(&sink), no_sink;
    JoinSinkProbeOperator op(state, join);
    auto recorded = [&](AqeRuntimeDriver *aqe, Sink *direct) {
        return op.SelectNextMode(build, 9, 8, true, aqe, direct).stats_feedback_recorded;
    };
    assert(!recorded(&driver, nullptr) && !recorded(nullptr, &sink));
    own.source_table_hash = 0;
    own.stage_fingerprint = 23;
    assert(!recorded(&driver, nullptr) && !recorded(nullptr, &sink));
    own.source_table_hash = 11;
    own.populated = false;
    assert(!recorded(&driver, nullptr) && !recorded(nullptr, &sink));
    own.populated = true;
    assert(!recorded(&no_sink, nullptr) && sink.writes == 0);
    assert(recorded(&driver, nullptr) && recorded(nullptr, &sink) && sink.writes == 2);
}
""", encoding="utf-8")
    binary = tmp_path / "join_feedback"
    subprocess.run([
        compiler, "-std=c++20", f"-I{root / 'extension/src'}", f"-I{root / 'engine/include'}",
        f"-I{root / 'third_party/duckdb/src/include'}",
        f"-I{root / 'third_party/duckdb/third_party/re2'}", str(source), f"-L{libdir}",
        "-lduckdb", "-ldl", "-pthread", f"-Wl,-rpath,{libdir}", "-o", str(binary)
    ], check=True)
    subprocess.run([str(binary)], check=True)
