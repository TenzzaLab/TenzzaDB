#!/usr/bin/env bash
# Diagnostic only: warm-replay floor for ClickBench Q41/Q42 with the dense
# filtered resident input off and on, plus the per-phase breakdown of one
# prepared multi COUNT window replay. This is not a performance gate.
# DEVICE/MODE/RUNS/D are overridable so a machine without a GPU can smoke it.
set -u
cd "$(dirname "$0")/../.."
D=${D:-test_workloads/clickbench/generate_data/clickbench-small-1000000.duckdb}
DEVICE=${DEVICE:-cuda:0}
MODE=${MODE:-tqex-gpu}
RUNS=${RUNS:-15}
export TQEX_PREPARED_MULTI_TRACE=1
export TQEX_PREPARED_WINDOW_PHASE_TRACE=1
# A 200-row copy of the same schema bounds the per-statement front end: the
# operator phase collapses, so whatever remains is DuckDB's own parse/bind/plan
# plus the TQEX hook and admission. Both engines pay it, so it is the floor no
# replay optimization can go below.
TINY=${TINY:-/tmp/tqex_tiny_clickbench.duckdb}
.venv/bin/python - "$D" "$TINY" <<'PY'
import os
import sys

import duckdb

source, target = sys.argv[1], sys.argv[2]
if os.path.exists(target):
    os.remove(target)
connection = duckdb.connect(target)
connection.execute(f"ATTACH '{source}' AS big (READ_ONLY)")
connection.execute("CREATE TABLE hits AS SELECT * FROM big.hits LIMIT 200")
connection.execute("DETACH big")
connection.close()
PY
for qid in 41 42; do
    for dense in 0 1; do
        # The swap is on by default, so the A/B pins both sides explicitly.
        export TQEX_FILTERED_RESIDENT_INPUT=$dense
        echo "=== Q$qid filtered_resident_input=$dense ==="
        log=/tmp/tqex_floor_q${qid}_dense${dense}.log
        .venv/bin/python test_workloads/clickbench/profile_native_sql_latency.py \
            --database "$D" --query "$qid" --device "$DEVICE" --mode "$MODE" \
            --runs "$RUNS" --interleave-duckdb >"$log" 2>&1 || true
        grep -E "Traceback|Error:" "$log" | head -3 || true
        .venv/bin/python test_workloads/clickbench/summarize_phase_trace.py "$log"
    done
    echo "=== Q$qid front-end floor (200 rows) ==="
    log=/tmp/tqex_floor_q${qid}_tiny.log
    .venv/bin/python test_workloads/clickbench/profile_native_sql_latency.py \
        --database "$TINY" --query "$qid" --device "$DEVICE" --mode "$MODE" \
        --runs 5 --warmups 1 --interleave-duckdb >"$log" 2>&1 || true
    if grep -q "^SUMMARY" "$log"; then
        .venv/bin/python test_workloads/clickbench/summarize_phase_trace.py "$log"
    else
        echo "  native declined the 200-row copy; floor unmeasured (log: $log)"
        grep -m1 -E "NATIVE_PLAN_UNAVAILABLE|Error:" "$log" | sed 's/^/  /' || true
    fi
done
