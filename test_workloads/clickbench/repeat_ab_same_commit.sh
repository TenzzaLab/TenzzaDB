#!/usr/bin/env bash
# Direction 0's verdict: same commit twice, every query's sp_d inside budget.
#
# Interleaving native and DuckDB inside one loop is what makes this number mean
# anything: a machine-wide drift now moves both engines together and cancels out
# of sp_d, so what is left between two runs of one build is measurement noise
# rather than machine state. Before that, whole-suite ratios swung by as much as
# the effects under test and nothing under 1.5x was provable.
#
# Both runs use the same DENSE, the same extension build and the same out-of-
# process conditions, so the difference is the measurement, not the code. The
# wrapper exits with the comparison's verdict: 0 repeatable, 1 over budget.
#
# Interleaving removes the drift *between* the engines' sampling blocks; it does
# not remove each engine's own per-sample jitter, and that turns out to be the
# binding term. On Q42's own five samples the two-to-one band of a run's sp_d is
# already about +/-14%, and it shrinks like 1/sqrt(RUNS): roughly 37% wide at
# RUNS=3, 28% at 5, 21% at 8, 17% at 12. So the 10% budget needs RUNS around 12
# to be reachable on a query that jitters like Q42; RUNS=5 is the cheap default
# that tells you *which* queries are the quiet ones.
#
#   bash test_workloads/clickbench/repeat_ab_same_commit.sh
#   QUERIES=41,42 RUNS=12 bash test_workloads/clickbench/repeat_ab_same_commit.sh
#   DENSE=0 BUDGET=0.05 bash test_workloads/clickbench/repeat_ab_same_commit.sh
set -u
cd "$(dirname "$0")/../.."
A=${A:-/tmp/clickbench-1m-repeat-a.json}
B=${B:-/tmp/clickbench-1m-repeat-b.json}
BUDGET=${BUDGET:-0.10}
DENSE=${DENSE:-1}
QUERIES=${QUERIES:-all}
RUNS=${RUNS:-5}
for side in a b; do
    if [ "$side" = a ]; then json=$A; else json=$B; fi
    log=/tmp/clickbench-1m-repeat-${side}.log
    echo "=== repeat run ${side} -> ${log} (json=${json}) ==="
    # The benchmark exits 1 whenever a query misses its gate, which is the
    # expected state for the remaining FAIL set; only the JSON is used here,
    # and both runs have to sit through exactly the same failures.
    QUERIES=$QUERIES RUNS=$RUNS DENSE=$DENSE JSON=$json \
        bash test_workloads/clickbench/run_clickbench_1m_benchmark.sh >"$log" 2>&1
    echo "  PASS: $(grep -cE '^Q[0-9]+ PASS' "$log") / $(grep -cE '^Q[0-9]+ ' "$log")"
done
echo "=== how much of run A's sp_d is noise at RUNS=${RUNS} ==="
# Run first: it says whether the comparison below *can* come back green, which
# explains a REPEATABLE=no instead of leaving it looking like block drift.
.venv/bin/python test_workloads/clickbench/summarize_run_noise.py "$A" --budget "$BUDGET" || true
echo "=== same-commit sp_d repeatability (budget=${BUDGET}) ==="
.venv/bin/python test_workloads/clickbench/compare_dense_ab.py \
    --repeatability --budget "$BUDGET" "$A" "$B"
# ``REPEATABLE=`` above is the verdict; this exit code is the same answer for
# a wrapper that would rather not parse it.
exit $?
