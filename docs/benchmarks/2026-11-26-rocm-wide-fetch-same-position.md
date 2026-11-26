# Wide sparse rowid fetch and same-position ClickBench comparison

Full ClickBench (99,997,497 rows), EPYC 9334, gfx1100, DuckDB 1.3.0,
8 CPU threads, 6 GB. Baseline: `5c6073e`. The two engines share a process
within a sample; the second engine may benefit from storage pages already
read. No OS cache flush was performed. **First position is not synonymous
with disk-cold.** One fresh process per sample, zero warmups, one timed
execution through result retrieval, reference SQL after both engines.

## What changed

Remeasuring the *baseline* at matching positions (without borrowing
DuckDB results from a candidate build) put Q11 and Q12 ahead at both
positions. Q22 first was close: 1079.98 ms TQEX vs 1098.56 ms DuckDB,
3/6 paired wins. Q24 first was the remaining median loss: 263.89 vs
235.77 ms, 0/6 wins. These medians average both middle observations.

For Q24, six separate instrumented runs (three per position, excluded
from scores) measured the first native GPU Top-N call at 7.22 / 6.10 ms
median (first / second position), the entire parallel scan and merge at
181.57 / 74.53 ms (includes Top-N), and the subsequent 105-column fetch
at 46.18 / 3.55 ms. This does not isolate every HIP runtime call or OS
page fault; it motivates parallel fetch, not speculative device warmup.

For sparse, wide projections of persistent rows, the retained executor
fetches nonoverlapping column ranges concurrently in the original query
transaction. Each worker owns its pin state and result vectors, verifies
row visibility and preserves row order. Narrow projections, larger row
sets and transaction-local rows retain the original path. Nothing survives
the query; no SQL matching, dictionary build, result reuse or device prewarm.

## Q24 paired A/B

Eight rounds, each containing both binaries and both execution orders.
The order of builds and the leading engine alternates between rounds.
Each speedup compares medians at the **same position**; wins use the
explicit matching round, not a fastest-of-N result.

| Position | Prior TQEX ms | Candidate TQEX ms | Candidate-paired DuckDB ms | Candidate vs prior wins | Candidate vs DuckDB wins |
|---|---:|---:|---:|---:|---:|
| First | 250.53 | 213.56 | 232.44 | 8/8 | 7/8 |
| Second | 90.11 | 88.11 | 104.09 | 7/8 | 8/8 |

All 32 samples passed the oracle, with zero CPU fallback, DuckDB physical
children, or execution-cache reuse. Extension hashes (baseline/candidate)
are `4d023f214ff3155754830018d81c251aacd77657bc386b3696cde7cd049d3ce1`
and `53dbcc6615ca3e16eaa62bde63462f00c258bef7823920ad1144438e43037323`;
common HIP library `c5a67610b4231a4a81d68cabcafb6473e9cfd0856d2614f50d370939ba57b354`.

## Final audit of the eleven assigned queries

Four rounds per query, both orders per round, rotating query order. All
88 fresh processes passed the result oracle with the same extension and
HIP hashes, execution caches disabled, no published cache or reuse, zero
CPU fallback and zero DuckDB physical children. Times are medians in ms.

| Q | First TQEX / DuckDB | Speedup | Wins | Second TQEX / DuckDB | Speedup | Wins |
|---|---:|---:|---:|---:|---:|---:|
| 09 | 193.62 / 510.29 | 2.636x | 4/4 | 111.10 / 437.16 | 3.935x | 4/4 |
| 10 | 284.79 / 687.22 | 2.413x | 4/4 | 156.38 / 583.01 | 3.728x | 4/4 |
| 11 | 179.89 / 198.11 | 1.101x | 4/4 | 104.90 / 118.58 | 1.130x | 4/4 |
| 12 | 195.30 / 212.93 | 1.090x | 4/4 | 110.61 / 124.35 | 1.124x | 4/4 |
| 13 | 287.83 / 455.09 | 1.581x | 4/4 | 213.42 / 374.26 | 1.754x | 4/4 |
| 14 | 353.19 / 795.50 | 2.252x | 4/4 | 248.22 / 660.43 | 2.661x | 4/4 |
| 17 | 480.47 / 950.96 | 1.979x | 4/4 | 385.38 / 848.50 | 2.202x | 4/4 |
| 18 | 115.20 / 785.14 | 6.815x | 4/4 | 55.78 / 745.62 | 13.368x | 4/4 |
| 19 | 605.35 / 1609.57 | 2.659x | 4/4 | 491.75 / 1443.10 | 2.935x | 4/4 |
| 22 | 1024.58 / 1080.44 | 1.055x | 4/4 | 454.52 / 468.51 | 1.031x | 4/4 |
| 24 | 214.62 / 227.47 | 1.060x | 3/4 | 89.15 / 108.89 | 1.221x | 4/4 |

All eleven led by median at both positions; 87 of 88 paired comparisons
favored TQEX. Q24 first position lost round three (215.01 vs 211.08 ms).

## Reproducing the comparison

Run `test_workloads.TPCH.benchmark_native_vs_duckdb` twice in separate
processes per pair, with `--strict-first-execution --warmups 0 --runs 1`
and `--first-execution-leader native` or `duckdb`. Use the same database,
binary hashes and runtime configuration throughout; schedule pairs before
timing. A single strict process yields `VALID_SAMPLE`, not a speed gate.
Pass each round's two JSON files to the position-aware report:

```sh
python -m test_workloads.TPCH.summarize_first_execution \
  --pair round1-native-first.json round1-duckdb-first.json \
  --pair round2-native-first.json round2-duckdb-first.json
```
