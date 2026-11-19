# ROCm: fuse exact lookup across string-grouping morsels

After [packing representatives by row](2026-11-19-clickbench-rocm-row-pack.md),
cross-morsel lookups still used two bound searches, expanded fingerprint
ranges into candidate arrays and expanded byte comparisons to per-byte
indices. The new HIP kernel probes one immutable sorted run per launch. Each
thread lower-bounds the primary fingerprint for one local category, checks
secondary and length, then compares the full raw string against the dense
arena. It detects duplicate exact matches within the run, just as the ATen
implementation does. The next run skips already resolved queries. One
duplicate-status reduction remains after all probes. A profile-only counter
records candidate pairs; ordinary timings do not allocate these counters.

The fused lookup itself retains nothing between queries. Local encoding, dense ID assignment,
NULL handling, run creation, and the authoritative-dictionary path have not
changed. CPU and builds without ROCm string kernels retain the ATen probe.

**Correction:** fresh processes prevented reuse, but the default AUTO policy
did not prevent a separate dictionary build/publication. Q34 actually built
one during its timed execution. For results that disallow even building
this sidecar, see the [strict measurements](2026-11-19-clickbench-rocm-strict-first-execution.md).

## Independent first executions

Same machine, input file, DuckDB extension and launcher as the linked row-pack
experiment; A is the row-pack library at `0ad07f4`, B adds only fused lookup.
Eight CPU threads, 6 GB DuckDB limit, `gfx1100`, ROCm 7.2.1, DuckDB 1.3.0.
One SQL and one timed native execution per process, `--warmups 0 --runs 1`.
ABBA on Q34/Q29/Q35, then BAAB on Q35/Q29/Q34: four independent samples per
query per arm. OS pages were not flushed. Validation and setup are excluded,
but scan, copying, exact grouping and result materialization are timed.

| 10M query | A median (s) | B median (s) | Latency reduction | DuckDB median (s) |
|---|---:|---:|---:|---:|
| Q34 | 2.830 | 2.733 | 3.4% | 0.149 |
| Q29 | 1.832 | 1.739 | 5.1% | 1.213 |
| Q35 | 2.833 | 2.770 | 2.2% | 0.161 |

Q34 and Q29 sample ranges are disjoint. The Q35 ranges overlap, so its
median shift does not establish a stable improvement. All 24 timed samples
matched the independent oracle, with zero DuckDB physical children, zero CPU
fallbacks, and no scan, join-result, aggregate-batch or graph cache hits or
replays. [Individual timings and PyTorch allocator peaks](2026-11-19-clickbench-rocm-fused-lookup.json).
This is a first-execution diagnostic on 10M rows, not a full-scale run or a
leaderboard submission. None of the three queries beat DuckDB.

Separate instrumented Q34 runs (`TQEX_PROFILE_STRINGS=1`, `rocprofv3
--kernel-trace --stats`) had 13 morsels each; both arms saw precisely 554,704
primary-range candidates and the same number passing secondary/length checks.
Whole-process GPU dispatches went from 70,134 to 67,543. The fused lookup
kernel accounted for 22 calls and 2.99 ms of summed device time. These trace
durations are not uninstrumented SQL latency. Most dispatches remain outside
the replaced lookup operations; further gains require identifying those
callers, not shaving instructions from the new comparer.

Targeted validation on hardware: 36 tests and 17 subtests passed, including
CPU/GPU parity for multiple sorted runs under forced zero-bit and two-bit
fingerprints, embedded NUL/high bytes, selection holes, NULL versus empty,
bounded state and first-discovery IDs.
