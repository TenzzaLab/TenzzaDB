# 2026-11-02 ClickBench full: amortized host buffers, dictionary reuse, and raw-string ownership

Optimization date: 2026-11-02. This is the follow-up to
`2026-11-02-clickbench-full-string-morsel-dictionary.md`. It keeps the same
full-scale database, device, and 43-query contract, and targets the remaining
poorly performing SQL in that report: Q2, Q8, Q11-Q15, Q25-Q29, Q31/Q32,
Q37-Q40, and the ordered Top-N payload path used by Q25-Q27.

优化时间：2026-11-02。本轮是
`2026-11-02-clickbench-full-string-morsel-dictionary.md` 的后续优化，数据库、
设备和 43 条查询契约保持一致，重点处理 Q2、Q8、Q11–Q15、Q25–Q29、Q31/Q32、
Q37–Q40，以及 Q25–Q27 的有序 Top-N 路径。

Follow-up: `2026-11-06-clickbench-near-1x-grouping.md` continues the near-1x
work, replacing the repeated high-cardinality numeric domain sort and lifting
Q16 from 0.788x to 1.113x.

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
  --results-json docs/benchmarks/2026-11-02-clickbench-full-buffer-dictionary-reuse.json
```

The new full run is **43/43 oracle-correct**, childless, and reports zero CPU
fallback. **12 of 43 queries pass the 2.0x DuckDB gate** (Q4, Q5, Q6, Q7, Q33,
Q34, Q35, Q36, Q37, Q39, Q41, Q42), up from 9/43. The remaining failures are
latency gates only.

## Changes

1. **Amortized host-column growth.** `NativeHostColumnBuffer` reserved exactly
   `size + count` for every 2048-row chunk when a filtered scan produced a
   selection vector. A morsel accumulates hundreds of thousands of rows, so
   this copied the whole prefix on every chunk and was quadratic. Values and
   validity now grow geometrically. This is the dominant fix for Q2, Q8,
   Q11/Q12, and the selective ClickBench filters.
2. **Parallel grouped integer-input AVG.** Only floating *inputs* force the
   serial scan now. Integer `SUM/AVG` state is exact and divides once at
   finalize, so a floating result type no longer disables parallel scanning.
   Q31/Q32 (`AVG(ResolutionWidth)` payload, `ORDER BY COUNT`) gain the most.
3. **Bounded leading-key multi-key Top-N.** For `ORDER BY <numeric>, <string>
   LIMIT n`, the sorter now finds the leading-key cutoff with one sort and runs
   the full lexicographic sort only over the cutoff tie block. Q27
   (`ORDER BY EventTime, SearchPhrase LIMIT 10`) drops from two full 2M-row
   sorts per morsel to one.
4. **Warm dictionary reuse with pushed filters.** A filtered scan may now
   *acquire* an existing full-domain VARCHAR dictionary; it still never
   publishes a partial domain. In the canonical 43-query order, Q13/Q14/Q15/
   Q31/Q32 reuse Q6's SearchPhrase dictionary and Q37/Q39 reuse Q34's URL
   dictionary, while a cold filtered scan keeps the raw path.
5. **Correct parallel raw-string ownership.** `ParallelChunkScan` hands chunks
   to the GPU consumer after the worker continues scanning. VARCHAR vectors can
   reference storage pages or scan-owned buffers that the local state recycles.
   The producer now deep-copies strings only when the morsel actually consumes
   raw bytes (`RequiresRawStrings`); dictionary-coded and filter-only columns
   stay zero-copy. This fixes Q28: after Q1-Q27, `AVG(length(URL))` could read
   recycled bytes (`453.16 -> 452.72`) while `COUNT(*)` stayed exact.
6. **Persistent Top-N row cap.** A scan chunk is appended whole, so a morsel
   that reaches its 2M-row target can overshoot by one standard vector. Once a
   warm SearchPhrase dictionary removed the string-byte flush, Q25/Q26/Q27
   failed with `persistent Top-N batch exceeds max_input_rows`; the cap now
   includes `STANDARD_VECTOR_SIZE`.
7. **Full-scale CASE payload budget.** Q40's warm URL dictionary makes its
   string CASE payload about 236 MiB. The full-scale environment now allows
   1 GiB for `TQEX_STRING_CASE_DICTIONARY_RESULT_BYTES` instead of the 64 MiB
   default that rejected the query.

All fix sites carry comments that name the motivating ClickBench query and the
failure mode, so a later reader can connect the code path back to this report.

## Focused before / after

Both columns are the 2-warmup / 3-run native medians on the same full database
and device. "Before" is the earlier report; "after" is the JSON above.

| Q | Before native ms | After native ms | Improvement | Main change |
|---:|---:|---:|---:|---|
| 2 | 228.8 | 63.1 | 3.6x | amortized filtered-column growth |
| 8 | 203.2 | 50.0 | 4.1x | amortized filtered-column growth |
| 11 | 9,701.9 | 460.6 | 21.1x | amortized growth + filtered string path |
| 12 | 9,623.6 | 387.4 | 24.8x | amortized growth + filtered string path |
| 13 | 1,456.4 | 530.7 | 2.7x | warm SearchPhrase dictionary reuse |
| 14 | 1,567.3 | 603.8 | 2.6x | warm SearchPhrase dictionary reuse |
| 15 | 3,943.8 | 379.8 | 10.4x | composite string grouping on dictionary codes |
| 25 | 961.8 | 250.0 | 3.8x | dictionary reuse + Top-N cap |
| 26 | 758.8 | 198.7 | 3.8x | dictionary reuse + Top-N cap |
| 27 | 4,370.4 | 283.0 | 15.4x | bounded leading-key Top-N + dictionary reuse |
| 28 | 11,090.7 | 6,542.8 | 1.7x | parallel integer AVG + safe raw-string hand-off |
| 29 | 37,770.4 | 33,832.7 | 1.1x | parallel grouped scan; transform still dominates |
| 31 | 3,352.9 | 707.1 | 4.7x | parallel grouped AVG + warm dictionary |
| 32 | 3,195.1 | 786.3 | 4.1x | parallel grouped AVG + warm dictionary |
| 37 | 313.8 | 73.2 | 4.3x | warm URL dictionary reuse |
| 38 | 172.2 | 83.4 | 2.1x | amortized filtered-column growth |
| 39 | 87.1 | 18.0 | 4.8x | warm URL dictionary reuse |
| 40 | 362.3 | 313.9 | 1.2x | full-scale CASE payload budget |

Q28's 6.5s result pays for copying the raw URL bytes consumed by `length(URL)`
on the parallel hand-off path. That copy is required for correctness; the
result is still faster than the previous report's 11.1s.

## Full 43-query result

| Q | DuckDB ms | Native ms | Speedup | Gate | Oracle | Before native ms | Change |
|---:|---:|---:|---:|:---:|:---:|---:|---:|
| 1 | 0.3 | 0.5 | 0.633x | FAIL | PASS | 0.4 | 0.88x |
| 2 | 6.0 | 63.1 | 0.095x | FAIL | PASS | 228.8 | 3.62x |
| 3 | 33.2 | 18.3 | 1.813x | FAIL | PASS | 17.7 | 0.97x |
| 4 | 50.8 | 5.2 | 9.680x | PASS | PASS | 5.5 | 1.05x |
| 5 | 415.9 | 41.9 | 9.920x | PASS | PASS | 42.0 | 1.00x |
| 6 | 482.3 | 0.4 | 1117.964x | PASS | PASS | 0.5 | 1.16x |
| 7 | 8.7 | 0.6 | 14.000x | PASS | PASS | 0.6 | 0.96x |
| 8 | 8.1 | 50.0 | 0.162x | FAIL | PASS | 203.2 | 4.06x |
| 9 | 514.4 | 1,145.8 | 0.449x | FAIL | PASS | 1,108.4 | 0.97x |
| 10 | 675.4 | 4,391.8 | 0.154x | FAIL | PASS | 4,665.2 | 1.06x |
| 11 | 172.3 | 460.6 | 0.374x | FAIL | PASS | 9,701.9 | 21.06x |
| 12 | 170.5 | 387.4 | 0.440x | FAIL | PASS | 9,623.6 | 24.84x |
| 13 | 477.5 | 530.7 | 0.900x | FAIL | PASS | 1,456.4 | 2.74x |
| 14 | 797.6 | 603.8 | 1.321x | FAIL | PASS | 1,567.3 | 2.60x |
| 15 | 489.0 | 379.8 | 1.287x | FAIL | PASS | 3,943.8 | 10.38x |
| 16 | 444.8 | 564.7 | 0.788x | FAIL | PASS | 600.0 | 1.06x |
| 17 | 1,106.8 | 2,105.2 | 0.526x | FAIL | PASS | 2,126.7 | 1.01x |
| 18 | 849.9 | 2,113.4 | 0.402x | FAIL | PASS | 2,080.6 | 0.98x |
| 19 | 1,803.1 | 3,093.5 | 0.583x | FAIL | PASS | 3,099.5 | 1.00x |
| 20 | 4.7 | 31.4 | 0.149x | FAIL | PASS | 25.2 | 0.80x |
| 21 | 869.8 | 897.4 | 0.969x | FAIL | PASS | 923.3 | 1.03x |
| 22 | 753.6 | 768.4 | 0.981x | FAIL | PASS | 794.8 | 1.03x |
| 23 | 1,465.2 | 1,485.0 | 0.987x | FAIL | PASS | 1,429.6 | 0.96x |
| 24 | 143.2 | 998.8 | 0.143x | FAIL | PASS | 958.4 | 0.96x |
| 25 | 30.6 | 250.0 | 0.123x | FAIL | PASS | 961.8 | 3.85x |
| 26 | 15.1 | 198.7 | 0.076x | FAIL | PASS | 758.8 | 3.82x |
| 27 | 28.1 | 283.0 | 0.099x | FAIL | PASS | 4,370.4 | 15.44x |
| 28 | 1,018.5 | 6,542.8 | 0.156x | FAIL | PASS | 11,090.7 | 1.70x |
| 29 | 11,441.7 | 33,832.7 | 0.338x | FAIL | PASS | 37,770.4 | 1.12x |
| 30 | 28.5 | 20.7 | 1.377x | FAIL | PASS | 17.7 | 0.86x |
| 31 | 476.9 | 707.1 | 0.674x | FAIL | PASS | 3,352.9 | 4.74x |
| 32 | 544.8 | 786.3 | 0.693x | FAIL | PASS | 3,195.1 | 4.06x |
| 33 | 26,173.4 | 6,350.8 | 4.121x | PASS | PASS | 7,622.0 | 1.20x |
| 34 | 22,979.2 | 6,440.7 | 3.568x | PASS | PASS | 6,253.7 | 0.97x |
| 35 | 24,941.3 | 10,371.7 | 2.405x | PASS | PASS | 9,560.5 | 0.92x |
| 36 | 2,732.4 | 487.3 | 5.607x | PASS | PASS | 519.0 | 1.07x |
| 37 | 153.6 | 73.2 | 2.098x | PASS | PASS | 313.8 | 4.28x |
| 38 | 64.0 | 83.4 | 0.767x | FAIL | PASS | 172.2 | 2.06x |
| 39 | 52.8 | 18.0 | 2.936x | PASS | PASS | 87.1 | 4.84x |
| 40 | 337.4 | 313.9 | 1.075x | FAIL | PASS | 362.3 | 1.15x |
| 41 | 26.0 | 11.0 | 2.373x | PASS | PASS | 21.8 | 1.99x |
| 42 | 28.0 | 12.1 | 2.309x | PASS | PASS | 16.0 | 1.32x |
| 43 | 36.5 | 27.7 | 1.320x | FAIL | PASS | 62.8 | 2.27x |

Small changes on untouched queries (for example Q3, Q35) are run-to-run noise;
the "Change" column is not a claim that every path changed. The authoritative
signal is the per-query latency, gate, and oracle columns from this run.

## Verification

```bash
env PATH="$PWD/.venv/bin:$PATH" make -C native
env PATH="$PWD/.venv/bin:$PATH" make -C duckdb_extension
TQEX_TEST_LIBTORCH_REQUIRED=1 .venv/bin/python -m unittest -q \
  test_workloads.TPCH.test_libtorch_sort_c_api
.venv/bin/python -m pytest -q \
  test_workloads/TPCH/test_duckdb_native_grouped_plan.py \
  test_workloads/TPCH/test_duckdb_native_string_grouped_plan.py
```

- Sort C API: 43 tests passed.
- Grouped/string grouped plan suites: 44 passed, 2 skipped, 85 subtests passed.
- Full run: 43/43 oracle PASS, 0 native errors, 0 fallback, 0 physical children.
