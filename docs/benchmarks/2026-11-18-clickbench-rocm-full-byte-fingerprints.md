# ClickBench 10M on ROCm: full-byte string group fingerprints

This is a first-execution diagnostic, not a leaderboard or full-scale
acceptance result. The baseline is HIP-enabled
`edd3813dbb3622dd614d40e5ce1ec3f6912cde7b` and the candidate changes only the
HIP fingerprint kernel. Both arms use the same DuckDB extension.

## Change and correctness

The previous fingerprints read nine seven-byte windows. Distinct long
strings can agree in every window, making the whole bucket fall back to the
exact lexical encoder. The candidate mixes all eight-byte words and the
remaining bytes into two fingerprints. Loads support unaligned input and
never read past the slice. The fingerprint nominates candidates; full byte
equality and the exact collision fallback still decide which strings share
a group. Dense IDs are still assigned by first discovery, including NULL.
CPU, non-HIP builds and authoritative dictionary grouping are unchanged.

All work is done inside the original timed query. No dictionary or result
from a previous query is used, and no precomputation was added. The HIP
build option remains off by default.

## Timings

AMD `gfx1100`, ROCm 7.2.1, DuckDB 1.3.0, eight CPU threads and a 6 GB DuckDB
memory limit. The input is the same read-only 10M-row DuckDB database as
the [prior diagnostic](2026-11-18-clickbench-rocm-first-execution.md).
Each sample uses a fresh process, `--warmups 0 --runs 1`, no instrumentation,
and no intentional OS page cache flush. The independent oracle and DuckDB
baseline may warm OS pages. The comparison alternates sampled/full/full/
sampled; Q22 and Q38 were run as pairs in both orders as spot controls.

| Query | Sampled (s), two runs | Full-byte (s), two runs | Median latency change | DuckDB range (s) |
|---|---:|---:|---:|---:|
| Q29 | 2.195, 2.245 | 1.769, 1.796 | -19.7% | 1.242-1.279 |
| Q34 | 3.726, 3.762 | 2.903, 2.961 | -21.7% | 0.147-0.150 |
| Q22 | 1.053, 1.050 | 1.048, 1.096 | +2.0% | 0.044-0.049 |
| Q38 | 1.139, 1.155 | 1.195, 1.138 | +1.7% | 0.005-0.007 |

Q22 and Q38 do not establish an improvement or a regression: their
measured intervals overlap. All 16 samples matched the independent oracle,
ran with zero DuckDB physical children and zero CPU fallbacks, and reported
no scan, join-result, aggregate-batch or GPU graph cache hits or graph
replays. None beat DuckDB on this input. A Q38 pilot with the 0.01 gate
also matched the oracle but did not clear that speed threshold; both Q38
arms in the table use 0.001. Neither gate represents acceptance.

## Mechanism and next experiments

Separate Q29 runs with `TQEX_PROFILE_STRINGS=1` and `rocprofv3` tracing
processed the same 8,682,923 selected rows in 13 morsels per arm. Parallel
scan boundaries may vary; these are totals, not per-morsel pairs.

| Instrumented counter | Sampled | Full-byte |
|---|---:|---:|
| Rows in local collision buckets | 8,673 | 0 |
| Exact lexical refinement rounds | 297 | 0 |
| GPU kernel dispatches, whole process | 87,108 | 11,458 |
| Summed GPU kernel duration, whole process | 451 ms | 136 ms |
| Summed fingerprint kernel duration | 1.24 ms | 0.85 ms |

The reduction in lexical fallback explains why the query improves without
speeding up `MIN` or changing scan I/O. The trace is diagnostic: profiling
inflates host-side launch time and the kernel sums are not query wall time.
In the candidate trace several of the longest host HIP API calls were
launches of LibTorch/rocPRIM sort and scan kernels; the trace alone does
not establish their uninstrumented cost. First-execution diagnosis should
therefore keep runtime setup separate from query work without warming any
query-specific data or moving work outside the timer.

The follow-up group-key pass below reuses the local representative indices as
the first discovery positions and reuses the already packed local categories
when publishing new groups. A prototype that reordered all local category
codes into discovery order before adopting the first arena was measured and
rejected: on Q29/Q34 it added roughly 250 ms to local encoding while saving
the append copy. Packing representative bytes by row rather than using the
general `GatherStrings` owner mapping remains a future experiment.

## Follow-up: query-local group-key fixed overhead

The candidate then made three narrow changes in
`native/src/tqex_group_key_c_api.cpp`:

1. Lookup runs are sorted only by the primary fingerprint. `searchsorted`
   uses that column to find candidate ranges; secondary fingerprint, length,
   and complete byte equality are still checked explicitly.
2. New dense string groups reuse `local_categories`, which is already the
   exact representative payload used by lookup, instead of gathering the
   same strings again from the input column.
3. The exact local encoder returns representative rows, so the append path
   no longer performs a second full `scatter_reduce_(amin)` over all valid
   rows.

These changes are query-local only. They do not retain data between processes,
build a cross-query dictionary, precompute answers, or weaken the complete
byte comparison. Dense IDs, NULL handling, embedded NUL/high-byte data, and
first-discovery ordering remain unchanged.

For an isolated comparison, the baseline was rebuilt from the candidate
source with only these three group-key hunks reversed. This keeps the
full-byte fingerprint kernel and all earlier changes identical in both arms.
AMD `gfx1100`, ROCm 7.2.1, the same 10M-row database, fresh process per arm,
`--warmups 0 --runs 1`, no instrumentation, and two baseline/candidate
alternations produced:

| Query | Strict baseline native (s) | Group-key candidate native (s) | Median change |
|---|---:|---:|---:|
| Q29 | 1.882066, 1.865889 | 1.850082, 1.785304 | -3.0% |
| Q34 | 1.847721, 1.844714 | 1.843469, 1.835769 | -0.4% |

All four arms for both queries were oracle-correct, childless, and reported
zero CPU fallback executions. Q34 is effectively unchanged; Q29 was about
3.0% faster in this latest two-alternation sample, but the small sample and
run-to-run variability do not establish a stable speedup. This pass should
therefore be treated as a low-risk semantic and fixed-overhead cleanup, not as
a standalone leaderboard result. The larger
Q29/Q34 reduction seen when comparing against the older pre-full-byte library
includes the earlier fingerprint optimization and must not be attributed to
this follow-up.

## Reproduce and verify

Build two separate HIP-enabled backends following the prior diagnostic's
build instructions. Use the same extension and input for both. For each
sample, select the backend with `TQEX_LIBTORCH_LIBRARY` and run:

```bash
env -u TQEX_GROUP_PROBE -u TQEX_PROFILE_STRINGS -u TQEX_DEFERRED_MIN_PROBE \
  TQEX_LIBTORCH_LIBRARY="$LIB" \
  .venv/bin/python -m test_workloads.TPCH.benchmark_native_vs_duckdb \
  --database "$CLICKBENCH_DB" --device cuda:0 --native-mode tqex-gpu \
  --queries "$QID" --warmups 0 --runs 1 --threshold "$GATE" \
  --results-json "$SAMPLE_JSON"
```

Use `GATE=0.01` for Q22, Q29 and Q34, `GATE=0.001` for Q38, and a unique
`SAMPLE_JSON` per sample. Raw JSON and trace summaries for this experiment
are archived locally in `benchmark-results/rocm-full-byte-fingerprints`.

The final candidate passed 22 string-focused group-key items, six subtests,
and eight GPU string/dictionary items with two subtests. Coverage includes
forced collisions, long shared prefixes, selection holes, NULL-only morsels,
NULL versus empty, embedded NUL/high bytes, unaligned offsets, boundaries at
7/8/9 and 15/16/17 bytes, and cross-morsel output parity. The full ClickBench
dataset and full query matrix were not run.
