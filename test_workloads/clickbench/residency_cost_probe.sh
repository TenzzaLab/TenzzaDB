#!/usr/bin/env bash
# Diagnostic only: does holding every other query's resident batch make one
# replay slower? The benchmark JSON rules out eviction (0/43 cache misses), so
# the remaining candidate is the footprint itself: one session registers ~2.9GB
# of resident batches on a 6GB laptop GPU. Both conditions run back to back in
# one session so the comparison is not read across machine states.
set -u
cd "$(dirname "$0")/../.."
D=${D:-test_workloads/clickbench/generate_data/clickbench-small-1000000.duckdb}
DEVICE=${DEVICE:-cuda:0}
MODE=${MODE:-tqex-gpu}
RUNS=${RUNS:-5}
QUERIES=${QUERIES:-41,42}
for qid in ${QUERIES//,/ }; do
    for condition in isolated resident; do
        prefix_args=()
        if [ "$condition" = resident ]; then
            prefix_args=(--prefix before --prefix-runs 1)
        fi
        echo "=== Q$qid $condition ==="
        .venv/bin/python test_workloads/clickbench/profile_native_sql_latency.py \
            --database "$D" --query "$qid" --device "$DEVICE" --mode "$MODE" \
            --warmups 2 --runs "$RUNS" "${prefix_args[@]}" 2>&1 \
            | grep -E '^SUMMARY|allocated_bytes.all.current|reserved_bytes.all.current' \
            | head -3
    done
done
