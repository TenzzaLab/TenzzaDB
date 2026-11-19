# Exact batch-local string representatives on ROCm

Against `86756bd`, the combined change lowers first-query latency on Q29 and
Q35. Q34 trends lower but sample ranges overlap. None beats DuckDB. These are
10M-row development results, not full-scale leaderboard scores.

| Query | Baseline median (s) | New median (s) | Change in time | DuckDB median (s) |
|---|---:|---:|---:|---:|
| Q29 | 1.563 | 1.431 | -8.5% | 1.218 |
| Q34 | 1.710 | 1.636 | -4.3% | 0.145 |
| Q35 | 1.717 | 1.624 | -5.4% | 0.160 |

Same gfx1100 host, ROCm 7.2.1, read-only database and extension. One new
process per sample, one SQL, `--strict-first-execution --warmups 0 --runs 1`.
ABBA in Q34/Q29/Q35 order, then BAAB in reverse query order. No profiler in
timing runs. All 24 results matched the independent oracle; no physical
children or CPU fallback. The strict dictionary, page, scan, join, aggregate and
graph evidence was zero/off. Peak Torch allocations did not increase in the
formal comparison. [Individual samples](2026-11-19-clickbench-rocm-local-representatives.json);
[first-execution protocol](2026-11-19-clickbench-rocm-strict-first-execution.md).

## What changed

Within a batch, an open-addressed scratch table maps each valid string to its
first row. The fingerprint locates candidates only: a duplicate must match
length and every byte before its row can update the minimum. A separate kernel
reads the final minima. Prefix sums assign local IDs in first-discovery order.
A primary fingerprint collision between unequal strings, a long probe chain,
or an oversized batch uses the existing exact encoder. NULL and selection
still use the existing outer encoder. The table does not survive the call.

Unlike the previous primary-sorted encoder, these representatives are in row
order. The ROCm index now sorts new unsorted runs with a signed rocPRIM radix
sort of `(primary, row)` and permutes all payload columns with it. Existing
sorted inputs still skip the sort. The cross-batch index is query-local.

Replacing only local grouping was not sufficient: in a separate four-sample
comparison Q29 regressed from 1.620 to 1.718 s. Holding hash grouping fixed,
switching the run sort lowered Q29 from 1.632/1.689 to 1.387/1.395 s (BCCB).
Q34 and Q35 did not show that same sort-only effect. This comparison measures
the implementation as a whole, not GPU execution time for one sort kernel.

## Validation and remaining gap

Added a contended repeated-key test across HIP blocks and morsels, with an
independent expected dense order, counts, and NULL ID. It covers selection,
empty strings, NUL and high bytes, both full and forced-colliding fingerprints.
Running the entire group-key test file on both libraries gave identical
outcomes: 61 passed, one skipped, 27 subtests passed and six pre-existing
failures in numeric group ordering (int32 export, int64 NULL IDs, cross-batch
NULL, numeric input error recovery, numeric TopN, timestamp carrier).

Q29 still costs 0.213 s more than DuckDB; Q34/Q35 are still over ten times
slower. Measure scan, packing, arena append and cross-batch lookup separately
on this combined version before attributing the remaining gap to the GPU hash
table or rewriting the aggregate.
