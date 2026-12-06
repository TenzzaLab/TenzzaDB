#!/usr/bin/env bash
# Same-session full-suite A/B for the dense replay input.
#
# Two full runs back to back -- one with TQEX_FILTERED_RESIDENT_INPUT=0, one
# with 1 -- then a drift-corrected comparison. The pair is what makes the answer
# readable: comparing a fresh run against an older JSON inherits every machine
# state change in between, and on this suite that drift is larger than the
# effect being measured. Each run keeps its own log so the comparison can be
# re-run later without paying for the runs again.
set -u
cd "$(dirname "$0")/../.."
RUNS=${RUNS:-3}
QUERIES=${QUERIES:-all}
for dense in 0 1; do
    log=/tmp/clickbench-1m-dense${dense}.log
    echo "=== full suite dense=$dense -> $log ==="
    QUERIES=$QUERIES RUNS=$RUNS DENSE=$dense \
        bash test_workloads/clickbench/run_clickbench_1m_benchmark.sh >"$log" 2>&1
    grep -E "^workload=" "$log" | sed 's/^/  /'
    echo "  PASS: $(grep -cE '^Q[0-9]+ PASS' "$log") / $(grep -cE '^Q[0-9]+ ' "$log")"
done
echo "=== dense off -> on ==="
.venv/bin/python test_workloads/clickbench/compare_dense_ab.py \
    /tmp/clickbench-1m-dense0.json /tmp/clickbench-1m-dense1.json
