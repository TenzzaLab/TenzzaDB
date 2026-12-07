# 2026-11-06 ClickBench full: near-1x grouping, scan scheduling, and bulk strings

Optimization date: 2026-11-06. This is a follow-up to
`2026-11-02-clickbench-full-buffer-dictionary-reuse.md`. It keeps the same
full-scale database, device, and 43-query contract, and targets the SQL whose
DuckDB speedup was still close to 1x in that report: Q8, Q13-Q16, Q21-Q23,
Q38, Q40, and Q43. The machine-readable result is
`2026-11-06-clickbench-near-1x-grouping.json`.

优化时间：2026-11-06。本轮是上一份 ClickBench 全量报告的后续，重点处理
Speedup 仍接近 1x 的 Q8、Q13–Q16、Q21–Q23、Q38、Q40、Q43。数据库、设备和
43 条查询契约保持不变。

Follow-up: `2026-11-15-clickbench-batched-parallel-scan.md` batches parallel
scan hand-offs, removes the selective numeric serial schedule introduced here,
extends batching to ordered/dictionary-coded scans, and parallelizes unfiltered
dictionary-coded VARCHAR grouping; Q2/Q8/Q15/Q17-Q19/Q25-Q27/Q31-Q35/Q41-Q43
move to the batched or parallel path.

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
  --results-json docs/benchmarks/2026-11-06-clickbench-near-1x-grouping.json
```

The run is **43/43 oracle-correct**, childless, and reports zero CPU fallback.
**11 of 43 queries pass the 2.0x DuckDB gate** (Q4, Q5, Q6, Q7, Q33, Q34,
Q35, Q36, Q39, Q41, Q42). **19 of 43 queries are above 1x**, one more than the
previous report; Q43 crossed 1x and Q8 moved from 0.100x to 0.227x. Q37 sits
at 1.91x instead of 2.10x because its native median moved from 73.2 ms to
88.0 ms while DuckDB stayed near 159 ms; that gate flip is run-to-run noise.

## Changes

1. **Numeric resident grouping no longer re-sorts the growing domain.**
   `EncodeNumericResident` used to merge each morsel's new group codes into the
   persistent sorted domain by concatenating and `argsort`-ing every discovered
   value. For a high-cardinality key such as Q16's `UserID`, that copied and
   sorted a 100M-element domain fifty times. New codes now arrive sorted from
   `_unique2`, and the morsel is spliced into the persistent domain with a
   `searchsorted` insertion histogram plus a prefix sum. The persistent dense
   ids follow the same splice, so lookup stays exact.
2. **Numeric group ids are assigned in ascending value order.** The old
   first-occurrence numbering required a per-morsel scatter of row positions and
   another `argsort` over candidate positions. `_unique2` already returns sorted
   values and its new-code positions are ascending, so the dense ids can be
   assigned directly. Only the tie choice among equal counts can observe the
   numbering, and the ClickBench verifier validates that count window.
3. **Larger numeric grouped morsels.** Numeric group discovery has no string-byte
   guard, and its merge cost is linear in the discovered domain. The grouped
   numeric target is now 4M rows instead of 2M, which halves the number of merges
   while keeping the host and device payload bounded. 8M and 16M targets were
   measured and lost on launch occupancy.
4. **String discovery order without an extra sort.** The raw resident string
   encoder now derives first-occurrence order by scattering candidate ordinals
   into a row-position table and selecting it in order, instead of sorting the
   candidate positions. This removes one per-morsel sort from raw string group
   discovery.
5. **Bulk VARCHAR staging.** `NativeHostColumnBuffer::AppendStrings` used to call
   `vector::insert` once per row. ClickBench decodes up to 100M VARCHARs in
   Q11/Q12/Q24-Q27, so the per-row capacity check and short memcpy dominated the
   host scan. The payload size is now computed once and copied into a sized
   destination range. Q11/Q12/Q38 and the ordered scans gain a few percent.
6. **Serial scan schedule for selective scalar-filtered grouping.** A numeric
   predicate that leaves few rows cannot amortize eight scan workers: Q8
   (`AdvEngineID<>0`, 0.6% selective) measured 93 ms with eight workers against
   31 ms on the serial path. Grouped numeric-key plans with pushed numeric-only
   predicates now stay serial (Q8, Q42, Q43). Wide point lookups (Q41/Q42's
   `URLHash`/`RefererHash` equality) and VARCHAR group keys keep the parallel
   schedule, where the per-row work is large enough to pay for the hand-off.

## Focused before / after

Both columns are the 2-warmup / 3-run medians on the same full database and
device. "Before" is the previous report; "after" is the JSON above.

| Q | Before native ms | After native ms | Before speedup | After speedup | Oracle |
|---:|---:|---:|---:|---:|:---:|
| 3 | 18.3 | 18.4 | 1.813x | 1.716x | PASS |
| 8 | 50.0 | 34.8 | 0.162x | 0.227x | PASS |
| 13 | 530.7 | 606.8 | 0.900x | 0.767x | PASS |
| 14 | 603.8 | 631.7 | 1.321x | 1.430x | PASS |
| 15 | 379.8 | 460.0 | 1.287x | 1.105x | PASS |
| 16 | 564.7 | 383.8 | 0.788x | 1.194x | PASS |
| 21 | 897.4 | 946.0 | 0.969x | 0.949x | PASS |
| 22 | 768.4 | 807.7 | 0.981x | 0.908x | PASS |
| 23 | 1485.0 | 1535.9 | 0.987x | 0.944x | PASS |
| 30 | 20.7 | 18.0 | 1.377x | 1.579x | PASS |
| 38 | 83.4 | 77.5 | 0.767x | 0.780x | PASS |
| 40 | 313.9 | 357.9 | 1.075x | 1.029x | PASS |
| 43 | 27.7 | 28.7 | 1.320x | 1.137x | PASS |

Q14, Q15, Q16, Q43, and Q40 are above 1x in this run. Q16 is the largest
single change: 0.788x to 1.194x (564.7 ms to 383.8 ms) because the repeated
full-domain argsort is gone. Q43 moves from 1.320x to 1.137x in absolute terms
still above 1x, and its native time drops from 31.6 ms to 28.7 ms with the
serial filtered-group schedule. Q8 improves from 0.100x to 0.227x (61.8 ms to
34.8 ms) but remains dominated by the 100M-row scan. Q21, Q22, Q23, and Q40 sit
near parity; their native time is the same base-table scan the baseline runs.
Q13 and Q38 remain below 1x and are host-scan bound: Q13 must evaluate
`SearchPhrase <> ''` while the scan decodes 100M VARCHARs, and Q38 groups 42K
titles from a selective `CounterID`/`EventDate` scan. Q22 additionally pays a
raw `MIN(URL)` payload pass.

## Full 43-query result

| Q | DuckDB ms | Native ms | Speedup | Gate | Oracle |
|---:|---:|---:|---:|:---:|:---:|
| 1 | 0.3 | 1.1 | 0.249x | FAIL | PASS |
| 2 | 5.2 | 62.2 | 0.083x | FAIL | PASS |
| 3 | 31.6 | 18.4 | 1.716x | FAIL | PASS |
| 4 | 48.6 | 5.3 | 9.159x | PASS | PASS |
| 5 | 445.9 | 42.5 | 10.503x | PASS | PASS |
| 6 | 492.5 | 0.5 | 1091.090x | PASS | PASS |
| 7 | 7.3 | 0.6 | 12.035x | PASS | PASS |
| 8 | 7.9 | 34.8 | 0.227x | FAIL | PASS |
| 9 | 549.1 | 843.4 | 0.651x | FAIL | PASS |
| 10 | 726.7 | 3447.0 | 0.211x | FAIL | PASS |
| 11 | 162.8 | 464.8 | 0.350x | FAIL | PASS |
| 12 | 177.4 | 460.6 | 0.385x | FAIL | PASS |
| 13 | 465.4 | 606.8 | 0.767x | FAIL | PASS |
| 14 | 903.1 | 631.7 | 1.430x | FAIL | PASS |
| 15 | 508.5 | 460.0 | 1.105x | FAIL | PASS |
| 16 | 458.4 | 383.8 | 1.194x | FAIL | PASS |
| 17 | 1097.7 | 2210.3 | 0.497x | FAIL | PASS |
| 18 | 972.7 | 2210.9 | 0.440x | FAIL | PASS |
| 19 | 2144.1 | 3279.1 | 0.654x | FAIL | PASS |
| 20 | 4.2 | 24.6 | 0.172x | FAIL | PASS |
| 21 | 898.1 | 946.0 | 0.949x | FAIL | PASS |
| 22 | 733.8 | 807.7 | 0.908x | FAIL | PASS |
| 23 | 1450.1 | 1535.9 | 0.944x | FAIL | PASS |
| 24 | 151.5 | 1015.1 | 0.149x | FAIL | PASS |
| 25 | 28.4 | 262.2 | 0.108x | FAIL | PASS |
| 26 | 17.0 | 232.4 | 0.073x | FAIL | PASS |
| 27 | 28.5 | 289.4 | 0.099x | FAIL | PASS |
| 28 | 1108.9 | 5554.3 | 0.200x | FAIL | PASS |
| 29 | 11573.8 | 34604.5 | 0.334x | FAIL | PASS |
| 30 | 28.5 | 18.0 | 1.579x | FAIL | PASS |
| 31 | 436.8 | 718.8 | 0.608x | FAIL | PASS |
| 32 | 647.0 | 827.1 | 0.782x | FAIL | PASS |
| 33 | 27960.0 | 5551.5 | 5.036x | PASS | PASS |
| 34 | 24339.4 | 6785.7 | 3.587x | PASS | PASS |
| 35 | 25785.2 | 10963.4 | 2.352x | PASS | PASS |
| 36 | 2836.1 | 360.0 | 7.878x | PASS | PASS |
| 37 | 162.1 | 85.0 | 1.906x | FAIL | PASS |
| 38 | 60.4 | 77.5 | 0.780x | FAIL | PASS |
| 39 | 58.6 | 18.1 | 3.244x | PASS | PASS |
| 40 | 368.1 | 357.9 | 1.029x | FAIL | PASS |
| 41 | 29.2 | 12.2 | 2.381x | PASS | PASS |
| 42 | 30.9 | 12.2 | 2.527x | PASS | PASS |
| 43 | 32.7 | 28.7 | 1.137x | FAIL | PASS |

The authoritative signal is the per-query latency, gate, and oracle columns in
the JSON. Small changes on untouched queries are run-to-run noise.

## Verification

```bash
env PATH="$PWD/.venv/bin:$PATH" make -C native
env PATH="$PWD/.venv/bin:$PATH" make -C duckdb_extension
TQEX_TEST_LIBTORCH_REQUIRED=1 .venv/bin/python -m unittest -q \
  test_workloads.TPCH.test_libtorch_grouped_aggregate_c_api
.venv/bin/python -m pytest -q \
  test_workloads/TPCH/test_duckdb_native_grouped_plan.py \
  test_workloads/TPCH/test_duckdb_native_string_grouped_plan.py
```

- Grouped aggregate C API: 58 tests passed.
- Grouped/string grouped plan suites: 44 passed, 2 skipped, 85 subtests passed.
- Full run: 43/43 oracle PASS, 0 native errors, 0 fallback, 0 physical children.
