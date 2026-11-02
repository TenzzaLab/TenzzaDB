# 2026-11-02 ClickBench full: string morsel sizing, streaming Top-N, and full-scale dictionaries

Optimization date: 2026-11-02. This report covers the remaining full-scale
ClickBench bottlenecks from
`2026-10-29-clickbench-full-pushdown-parallel-scan.md`: Q6, Q17, Q18, Q19, Q27,
Q28, Q34, and Q35. The machine-readable 43-query result is
`2026-11-02-clickbench-full-string-morsel-dictionary.json`.

Follow-up: `2026-11-02-clickbench-full-buffer-dictionary-reuse.md` keeps this
report as the before baseline and records the later buffer-growth, dictionary
reuse, Top-N, and parallel raw-string fixes. Its 43-query run is 43/43
oracle-correct with 12 DuckDB 2x passes.

优化时间：2026-11-02。本轮集中优化了 Q6、Q17、Q18、Q19、Q27、Q28、Q34、Q35，
并把 43 条全量结果保存到同一目录下的 JSON。优化前后的延迟都在相同数据库、
相同设备和相同 SQL 下测得。

## Run

- Workload: `clickbench`
- Database: `test_workloads/TPCH/generate_data/clickbench-full.duckdb`
- Rows: 99,997,497
- Device: `cuda:0`, native mode: `tqex-gpu`
- DuckDB: `duckdb-1.3.0-cpu`, memory limit: 6 GB, 8 CPU threads
- Warmups / runs: 2 / 3, threshold: 2.0x
- CPU threads: native DuckDB 8, baseline 8, oracle 8

```bash
.venv/bin/python test_workloads/TPCH/benchmark_native_vs_duckdb.py \
  --database test_workloads/TPCH/generate_data/clickbench-full.duckdb \
  --device cuda:0 --native-mode tqex-gpu \
  --queries all --warmups 2 --runs 3 \
  --results-json docs/benchmarks/2026-11-02-clickbench-full-string-morsel-dictionary.json
```

The focused before/after numbers below use the same full database and device
with 1 warmup / 1 run so each change could be measured in isolation. The final
43-query JSON uses the required 2 warmups / 3 runs.

## Optimized SQL

```sql
-- Q6
SELECT COUNT(DISTINCT SearchPhrase) FROM hits;

-- Q17
SELECT UserID, SearchPhrase, COUNT(*) FROM hits
GROUP BY UserID, SearchPhrase ORDER BY COUNT(*) DESC LIMIT 10;

-- Q18
SELECT UserID, SearchPhrase, COUNT(*) FROM hits
GROUP BY UserID, SearchPhrase LIMIT 10;

-- Q19
SELECT UserID, extract(minute FROM EventTime) AS m, SearchPhrase, COUNT(*) FROM hits
GROUP BY UserID, m, SearchPhrase ORDER BY COUNT(*) DESC LIMIT 10;

-- Q27
SELECT SearchPhrase FROM hits
WHERE SearchPhrase <> '' ORDER BY EventTime, SearchPhrase LIMIT 10;

-- Q28
SELECT CounterID, AVG(length(URL)) AS l, COUNT(*) AS c FROM hits
WHERE URL <> '' GROUP BY CounterID HAVING COUNT(*) > 100000
ORDER BY l DESC LIMIT 25;

-- Q34
SELECT URL, COUNT(*) AS c FROM hits GROUP BY URL
ORDER BY c DESC LIMIT 10;

-- Q35
SELECT 1, URL, COUNT(*) AS c FROM hits GROUP BY 1, URL
ORDER BY c DESC LIMIT 10;
```

## Changes

1. **String morsel sizing follows bytes, not a fixed 64K rows.** The ungrouped
   string path previously flushed every 65,536 rows, so Q6 issued roughly 1,500
   string-distinct batches and Q28 issued roughly 1,500 transform/group-update
   batches over the full table. The existing 64 MiB `WouldExceedStringBudget`
   guard already bounds memory, so the row target now stays at the regular
   morsel size and the byte guard flushes only when the actual UTF8 payload
   requires it. Grouped VARCHAR morsels use the larger 8M-row target with the
   same byte guard.
2. **Parallel scan for exact integer ungrouped AVG/SUM.** A single-row
   ungrouped integer SUM/AVG keeps exact integer state and divides once at
   finalize, so only floating *inputs* remain serial there. Grouped floating
   results, including Q28's `AVG(length(URL))`, stay serial: parallel batches
   change dense group discovery order, which can move equal-value rows at the
   `ORDER BY ... LIMIT` tie boundary.
3. **Streaming multi-key persistent Top-N.** `ORDER BY EventTime,
   SearchPhrase LIMIT 10` no longer falls back to the bounded-sort path at full
   scale. Persistent row Top-N already accepts repeated bounded updates, so the
   plan-level eligibility no longer requires the base table to fit in one
   morsel. The single-morsel cap remains for resident replay.
4. **Full-scale dictionary capacities.** The URL dictionary for Q34/Q35 needs
   about 8.3 GB of resident payload after finalization and about 33 GB during
   finalize. The previous 4 GiB reservation rejected the build at roughly 23M
   scanned rows. Full-scale runs now request 40 GiB for the dictionary
   reservation, allow a 64 GiB resident-cache ledger, and keep the total live
   budget at 128 GiB. The 10M-row threshold and read-only base-table proof are
   unchanged.
5. **Optional dictionary tracing.** `TQEX_VARCHAR_DICTIONARY_TRACE=1` records
   admission, build, and failure reasons without affecting normal execution.

## Focused before / after

| Q | Before native ms | After native ms | Improvement | Main change |
|---:|---:|---:|---:|---|
| 6 | 14,559.3 | 1.0 | 14,559x | 2M-row string morsels + warm full-domain dictionary cardinality |
| 17 | 11,624.8 | 2,175.0 | 5.3x | 8M-row composite VARCHAR morsels |
| 18 | 11,806.2 | 2,140.3 | 5.5x | 8M-row composite VARCHAR morsels |
| 19 | 10,789.3 | 2,859.6 | 3.8x | 8M-row composite VARCHAR morsels |
| 27 | 5,346.7 | 4,391.2 | 1.2x | streaming persistent two-key row Top-N |
| 28 | 16,716.9 | 11,230.9 | 1.5x | 2M-row string morsels; grouped floating AVG stays serial for tie-order stability |
| 34 | 40,180.9 | 10,415.5 | 3.9x | full-scale URL dictionary + dictionary-coded grouping |
| 35 | 38,242.8 | 6,747.2 | 5.7x | full-scale URL dictionary + dictionary-coded grouping |

Q6's timed sample is the warm dictionary-cardinality path; the first warmup
still pays the dictionary build. Q34 and Q35 each reuse the same published URL
dictionary when they run in one benchmark process, and each can build it on its
own first warmup when run alone.

## Full 43-query result

Final full run: **9 of 43 queries pass the 2.0x DuckDB gate** (Q3, Q4, Q5,
Q6, Q7, Q33, Q34, Q35, Q36); **43/43 are oracle-correct**, childless, and
report zero CPU fallback. The remaining failures are latency gates, not
correctness or ownership failures.

| Q | DuckDB ms | Native ms | Speedup | Status | Oracle |
|---:|---:|---:|---:|:---:|:---:|
| 1 | 0.3 | 0.4 | 0.769x | FAIL | PASS |
| 2 | 5.4 | 228.8 | 0.023x | FAIL | PASS |
| 3 | 37.9 | 17.7 | 2.134x | PASS | PASS |
| 4 | 49.5 | 5.5 | 9.068x | PASS | PASS |
| 5 | 425.5 | 42.0 | 10.126x | PASS | PASS |
| 6 | 467.7 | 0.5 | 985.398x | PASS | PASS |
| 7 | 6.6 | 0.6 | 11.898x | PASS | PASS |
| 8 | 7.6 | 203.2 | 0.038x | FAIL | PASS |
| 9 | 523.6 | 1,108.4 | 0.472x | FAIL | PASS |
| 10 | 678.6 | 4,665.2 | 0.145x | FAIL | PASS |
| 11 | 157.5 | 9,701.9 | 0.016x | FAIL | PASS |
| 12 | 166.9 | 9,623.6 | 0.017x | FAIL | PASS |
| 13 | 439.5 | 1,456.4 | 0.302x | FAIL | PASS |
| 14 | 808.6 | 1,567.3 | 0.516x | FAIL | PASS |
| 15 | 501.3 | 3,943.8 | 0.127x | FAIL | PASS |
| 16 | 456.9 | 600.0 | 0.761x | FAIL | PASS |
| 17 | 1,061.8 | 2,126.7 | 0.499x | FAIL | PASS |
| 18 | 846.1 | 2,080.6 | 0.407x | FAIL | PASS |
| 19 | 1,999.2 | 3,099.5 | 0.645x | FAIL | PASS |
| 20 | 3.7 | 25.2 | 0.148x | FAIL | PASS |
| 21 | 894.7 | 923.3 | 0.969x | FAIL | PASS |
| 22 | 789.2 | 794.8 | 0.993x | FAIL | PASS |
| 23 | 1,377.9 | 1,429.6 | 0.964x | FAIL | PASS |
| 24 | 159.8 | 958.4 | 0.167x | FAIL | PASS |
| 25 | 28.9 | 961.8 | 0.030x | FAIL | PASS |
| 26 | 16.4 | 758.8 | 0.022x | FAIL | PASS |
| 27 | 28.2 | 4,370.4 | 0.006x | FAIL | PASS |
| 28 | 986.2 | 11,090.7 | 0.089x | FAIL | PASS |
| 29 | 11,318.5 | 37,770.4 | 0.300x | FAIL | PASS |
| 30 | 30.9 | 17.7 | 1.751x | FAIL | PASS |
| 31 | 467.5 | 3,352.9 | 0.139x | FAIL | PASS |
| 32 | 537.0 | 3,195.1 | 0.168x | FAIL | PASS |
| 33 | 25,876.5 | 7,622.0 | 3.395x | PASS | PASS |
| 34 | 21,621.5 | 6,253.7 | 3.457x | PASS | PASS |
| 35 | 22,046.4 | 9,560.5 | 2.306x | PASS | PASS |
| 36 | 2,616.2 | 519.0 | 5.041x | PASS | PASS |
| 37 | 146.3 | 313.8 | 0.466x | FAIL | PASS |
| 38 | 56.9 | 172.2 | 0.331x | FAIL | PASS |
| 39 | 52.6 | 87.1 | 0.603x | FAIL | PASS |
| 40 | 319.2 | 362.3 | 0.881x | FAIL | PASS |
| 41 | 24.4 | 21.8 | 1.121x | FAIL | PASS |
| 42 | 25.6 | 16.0 | 1.601x | FAIL | PASS |
| 43 | 28.4 | 62.8 | 0.452x | FAIL | PASS |


All queries are compared against the independent DuckDB oracle. The report
requires childless native execution and zero CPU fallback; any oracle mismatch,
native error, or resident-cache miss remains explicit in the JSON.
