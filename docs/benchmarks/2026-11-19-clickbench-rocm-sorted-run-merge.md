# Exact merge of sorted string lookup runs on ROCm

Under the [strict first-execution protocol](2026-11-19-clickbench-rocm-strict-first-execution.md),
Q29 benefits from removing redundant sorts in the query-local string key
index. Q34 and Q35 do not show a stable latency change.

When a morsel contains no local fingerprint collision, its categories are
already in ascending signed primary-fingerprint order (`_unique2` followed by
an order-preserving row selection). New categories form a subsequence of this
order. After lexical collision fallback the order is not guaranteed, so the
existing sort is retained. On the HIP backend, two sorted runs now merge
directly: each item finds its rank in the opposite run by binary search. Left
items use lower bound and right items upper bound, giving a unique destination
even when many primary fingerprints are equal. All payload columns move with
the key. Full-byte equality, NULLs, and discovery-order dense IDs still use
the existing encoder. No table or result persists across queries.

## 10M rows, fresh processes

A = `6194f1c` source (native library unchanged from `71286d4`); B = new run
construction and merge. Same DuckDB extension, database and launcher; ABBA
then BAAB, four samples per arm per query. Both arms used
`--strict-first-execution --warmups 0 --runs 1`, eight CPU threads, 6 GB
DuckDB limit, `gfx1100` and ROCm 7.2.1. No profiler in the timing runs.

| Query | A median (s) | B median (s) | DuckDB median (s) | Interpretation |
|---|---:|---:|---:|---|
| Q29 | 1.720 | 1.562 | 1.215 | 9.2% lower latency; disjoint ranges |
| Q34 | 1.658 | 1.672 | 0.145 | 0.9% higher median; overlapping ranges |
| Q35 | 1.683 | 1.682 | 0.158 | No measurable improvement |

All 24 samples matched the independent oracle, had zero physical children
and CPU fallbacks, and passed all strict no-build/no-reuse assertions. None
beat DuckDB. [Per-sample data](2026-11-19-clickbench-rocm-sorted-run-merge.json).
These are not full-scale or leaderboard results. In a separate B/C/C/B check,
C skipped the initial sort but kept the ATen merge. On Q29 C took 1.751 and
1.754 s; B took 1.594 and 1.548 s. Merely skipping the initial sort did not
reproduce the Q29 gain. The 37 targeted tests and 19 subtests passed, including
forced collisions across multiple runs and ragged inputs spanning HIP blocks.

## Next bottleneck

A separate synchronized baseline run split the previously combined key and
reservation stage. Q34 took 998 ms in key encoding and 0.4 ms in capacity
reservation; Q29 took 996 ms and 1.0 ms respectively. These observations are
not uninstrumented medians. A separate strict Q34 `rocprofv3 --hip-trace
--kernel-trace` process associated the longest `hipLaunchKernel` call with
`fill_reverse_indices_kernel`: 1,147 ms on the host versus 0.016 ms on device
for that dispatch. The profiler inflates costs and traces the whole process;
this is not 1,147 ms of proven recoverable SQL time. The batch-local
`_unique2`/inverse-map and other sorting calls are candidates to isolate
without prelaunching kernels or warming query data outside the timer.
