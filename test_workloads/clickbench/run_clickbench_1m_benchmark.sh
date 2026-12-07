#!/usr/bin/env bash
# ClickBench 1M native-vs-DuckDB acceptance run. The database is built from the
# raw hits CSV when it is missing; no machine-specific paths are baked in.
#
#   bash test_workloads/clickbench/run_clickbench_1m_benchmark.sh
#   DENSE=0 JSON=/tmp/clickbench-1m-plain.json bash test_workloads/clickbench/run_clickbench_1m_benchmark.sh
#   QUERIES=41,42 RUNS=5 bash test_workloads/clickbench/run_clickbench_1m_benchmark.sh
set -u
cd "$(dirname "$0")/../.."
D=${D:-test_workloads/clickbench/generate_data/clickbench-small-1000000.duckdb}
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
# Building the ClickBench database needs the raw CSV. Reuse an existing
# database without a CSV, or prefer the canonical generate_data/hits.csv and
# then the bounded 1M extract when a build is required.
if [ ! -f "$D" ] && [ -z "${HITS_CSV:-}" ]; then
    for candidate in test_workloads/clickbench/generate_data/hits.csv \
                     test_workloads/clickbench/generate_data/hits-small-1000000.csv; do
        if [ -f "$candidate" ]; then
            HITS_CSV=$candidate
            break
        fi
    done
fi
if [ ! -f "$D" ] && [ -z "${HITS_CSV:-}" ]; then
    echo "ClickBench hits CSV not found; set HITS_CSV=/path/to/hits.csv" >&2
    exit 2
fi
JSON=${JSON:-/tmp/clickbench-1m-dense${DENSE}.json}
echo "dense=$DENSE queries=$QUERIES runs=$RUNS acceptance=$ACCEPTANCE"
echo "hits_csv=${HITS_CSV:-existing-database} json=$JSON"
args=(--database "$D" --device "$DEVICE"
      --runs "$RUNS" --warmups "$WARMUPS" --queries "$QUERIES"
      --results-json "$JSON")
if [ -n "${HITS_CSV:-}" ]; then
    args+=(--hits-csv "$HITS_CSV")
fi
if [ "$ACCEPTANCE" = 1 ]; then
    args+=(--acceptance)
fi
TQEX_FILTERED_RESIDENT_INPUT=$DENSE .venv/bin/python \
    test_workloads/clickbench/benchmark_native_vs_duckdb.py \
    "${args[@]}"
