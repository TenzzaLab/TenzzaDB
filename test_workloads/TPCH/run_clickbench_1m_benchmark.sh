#!/usr/bin/env bash
# ClickBench 1M native-vs-python acceptance run with the pinned origin/main
# legacy baseline. The historical worktree defaults to a sibling checkout of
# this repository, so nothing machine specific is baked in.
#
#   bash test_workloads/TPCH/run_clickbench_1m_benchmark.sh
#   DENSE=0 JSON=/tmp/clickbench-1m-plain.json bash test_workloads/TPCH/run_clickbench_1m_benchmark.sh
#   QUERIES=41,42 RUNS=5 bash test_workloads/TPCH/run_clickbench_1m_benchmark.sh
set -u
cd "$(dirname "$0")/../.."
WORKTREE=${ORIGIN_MAIN_WORKTREE:-$PWD/../tqex-origin-main}
D=${D:-test_workloads/TPCH/generate_data/clickbench-small-1000000.duckdb}
DEVICE=${DEVICE:-cuda:0}
RUNS=${RUNS:-3}
WARMUPS=${WARMUPS:-2}
QUERIES=${QUERIES:-all}
DENSE=${DENSE:-1}
# Acceptance mode demands queries=all, so a targeted A/B runs with the flag off
# unless the caller insists.
if [ "$QUERIES" != "all" ] && [ -z "${ACCEPTANCE:-}" ]; then
    ACCEPTANCE=0
else
    ACCEPTANCE=${ACCEPTANCE:-1}
fi
# The legacy origin/main worker rebuilds ClickBench from the raw CSV. Prefer
# the canonical generate_data/hits.csv, else the 1M extract this repository
# actually ships under generate_data.
if [ -z "${HITS_CSV:-}" ]; then
    for candidate in test_workloads/TPCH/generate_data/hits.csv \
                     test_workloads/TPCH/generate_data/hits-small-1000000.csv; do
        if [ -f "$candidate" ]; then
            HITS_CSV=$candidate
            break
        fi
    done
fi
if [ ! -e "$WORKTREE/.git" ]; then
    echo "origin/main legacy worktree not found at $WORKTREE" >&2
    echo "set ORIGIN_MAIN_WORKTREE=/path/to/tqex-origin-main" >&2
    exit 2
fi
if [ -z "${HITS_CSV:-}" ]; then
    echo "ClickBench hits CSV not found; set HITS_CSV=/path/to/hits.csv" >&2
    exit 2
fi
JSON=${JSON:-/tmp/clickbench-1m-dense${DENSE}.json}
echo "dense=$DENSE queries=$QUERIES runs=$RUNS acceptance=$ACCEPTANCE worktree=$WORKTREE"
echo "hits_csv=$HITS_CSV json=$JSON"
args=(--workload clickbench --database "$D" --device "$DEVICE"
      --runs "$RUNS" --warmups "$WARMUPS" --queries "$QUERIES"
      --hits-csv "$HITS_CSV" --origin-main-worktree "$WORKTREE"
      --results-json "$JSON")
if [ "$ACCEPTANCE" = 1 ]; then
    args+=(--acceptance)
fi
TQEX_FILTERED_RESIDENT_INPUT=$DENSE .venv/bin/python \
    test_workloads/TPCH/benchmark_native_vs_python.py \
    "${args[@]}"
