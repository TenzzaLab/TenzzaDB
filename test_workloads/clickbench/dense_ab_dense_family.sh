#!/usr/bin/env bash
# Diagnostic only: paired in-process dense-swap A/B, not a performance gate.
#
# Two separate processes inherit whatever the machine did between them, and on
# this workload that drift is as large as the effect under test. Alternating
# TQEX_FILTERED_RESIDENT_INPUT inside one process, against one resident cache,
# removes it. The query list carries the swap's reachable queries plus controls
# the swap cannot affect at all, so the controls bracket the residual noise the
# reachable ratios have to beat. Q15's predicate is a string comparison and
# Q17/Q19/Q42 have no literal predicate, so admission rejects all four and only
# Q41 actually carries the swap.
# PREFIX=before reproduces a realistic residency; it is left empty so the
# measured delta stays attributable to the swap alone. Setting
# TQEX_PREPARED_MULTI_TRACE=1 also surfaces the admission line: a query the swap
# never reaches prints no ``phase=filtered-input`` line at all.
set -u
cd "$(dirname "$0")/../.."
D=${D:-test_workloads/clickbench/generate_data/clickbench-small-1000000.duckdb}
DEVICE=${DEVICE:-cuda:0}
MODE=${MODE:-tqex-gpu}
PAIRS=${PAIRS:-5}
PREFIX=${PREFIX:-}
REACHABLE=${REACHABLE:-41}
CONTROLS=${CONTROLS:-15,17,19,42}
prefix_args=()
if [ -n "$PREFIX" ]; then
    prefix_args=(--prefix "$PREFIX")
fi
echo "=== reachable by the swap: $REACHABLE ==="
echo "=== controls (swap impossible): $CONTROLS ==="
for qid in ${REACHABLE//,/ } ${CONTROLS//,/ }; do
    .venv/bin/python test_workloads/clickbench/profile_native_sql_latency.py \
        --database "$D" --query "$qid" --device "$DEVICE" --mode "$MODE" \
        --warmups 2 --runs "$PAIRS" --dense-ab "${prefix_args[@]}" 2>&1 \
        | grep -E "^SUMMARY|Traceback|Error:|phase=filtered-input"
done
