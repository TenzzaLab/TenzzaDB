# Stream exact string COUNT windows from DuckDB storage to ROCm

The optional ROCm backend now handles a bounded, unfiltered, direct binary
VARCHAR group key with COUNT(*), ordered by descending count. It accepts a
typed literal projection. No scan, dictionary, GPU state or result survives
the query. A storage dictionary vector can identify repeated bytes **within a
worker packet**; the GPU never assumes that two storage codes from different
packets identify the same value. Flat vectors retain their exact byte slices.
Parallel scans carry the physical row ID. The GPU compares full bytes on hash
collisions, counts in 64 bits, and uses the minimum row ID to resolve ties.

## First SQL execution, 10M rows

Same read-only 10M input and gfx1100 host, DuckDB 1.3.0, eight CPU threads,
one query per new process. `--strict-first-execution --warmups 0 --runs 1
--threshold 1 --require-native`, with output materialized as Python tuples.
These are not cold filesystem-cache measurements. Order: 34/35/29, 35/34/29,
34/35/29. Times below are individual paired **TQEX / DuckDB** milliseconds.

| Query | Pair 1 | Pair 2 | Pair 3 | Median TQEX / DuckDB |
| --- | ---: | ---: | ---: | ---: |
| Q34 | 118.74 / 140.93 | 118.31 / 141.45 | 121.64 / 146.35 | 118.74 / 141.45 |
| Q35 | 119.51 / 155.49 | 119.79 / 159.74 | 118.70 / 158.27 | 119.51 / 158.27 |
| Q29, unchanged path | 1164.90 / 1197.52 | 1110.04 / 1255.50 | 1181.13 / 1204.94 | 1164.90 / 1204.94 |

All nine matched the oracle with zero native physical children, CPU fallbacks,
cache hits/builds/bytes and graph reuse. The previous accepted build was
about 1.08/1.09 seconds on Q34/Q35 on the same dataset; see the
[prior report](2026-11-19-clickbench-rocm-measured-host-pack.md). The Q29
numbers check for regression and are not attributed to the new operator.

## Boundaries and recovery

The optional ABI is only built with `TQEX_ROCM_STRING_KERNELS=ON`. Missing
symbols, nonmatching plans, larger tables and ineligible devices use the
existing native executor. Current admission is device 0, at most 2^24 table
rows, at most 1024 each for limit and offset, verified physical key/rowid
provenance, and no warm dictionary requirement. The fast scan owns a second
cursor in the same transaction. On resource-limit rejection it releases its
query-local state and the untouched generic cursor reads the full snapshot.
Invalid data and non-allocation HIP errors are not reported as budget retries.
Device allocations have an explicit per-query limit; Torch allocator metrics
alone do not measure them. The equivalent streaming prototype on Q34 observed
1.69 GB peak whole-card VRAM; the integrated binary was not separately sampled.

With the execution budget reduced to 64 MiB, independent SQL tests observed
rescan after 262144, 278528 and 262144 rows respectively. All matched the
reference (716 groups, an offset window, and a past-end window) with no CPU
fallback. The prior native library without the new symbol also passed all
three cases with the new extension. The C ABI test submits concurrent packets
with two different keys with the same hash, NULL, empty and embedded-NUL keys
and first positions above 2^32. No 100M or full-suite leaderboard claim.
