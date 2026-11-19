# ClickBench 10M on ROCm: pack group representatives by row

Q34 first execution on this build groups raw URL bytes, not prebuilt dictionary
codes. The candidate replaces only the byte-copy step of `PackStrings` with a
HIP kernel. The previous code materialized `int64` owner and position arrays
per output byte and located rows with `bucketize`. The new kernel assigns 16
lanes to each row and copies its bytes to the same prefix-sum offsets. The
prefix sum and its scalar size read are still required. Zero-byte buffers,
CPU, non-HIP builds and noncontiguous inputs retain their previous behavior.
First-discovery dense IDs, selection, NULL handling, full-byte equality and
collision resolution are unchanged. No SQL text or query ID selects this path.
**Correction:** these fresh processes ran with the extension's default AUTO
dictionary policy. Raw grouping did not consume a prior query's dictionary,
but a separate cache builder can publish one during the measured execution.
Do not use these samples as evidence of a no-build first execution. See the
[strict first-execution measurements](2026-11-19-clickbench-rocm-strict-first-execution.md).

## First-execution results

Baseline A is `3f8b87cabc915c1c4c43e5680decb761eddbed70`; B is the same
source with only the row-copy implementation changed. Both use the same
DuckDB extension, freshly built from A. Each sample ran one original SQL in a
new process with `--require-native --warmups 0 --runs 1`. The first block ran
A1 B1 B2 A2 for Q34, Q29, Q35; the second ran B3 A3 A4 B4 in reverse query
order. No profiling during timing. The DuckDB oracle can warm OS pages. This
is first *native execution*, not cold storage, and not leaderboard acceptance.

| Query | A median (s) | B median (s) | Latency reduction | DuckDB median (s) |
|---|---:|---:|---:|---:|
| Q34 | 2.916 | 2.803 | 3.9% | 0.149 |
| Q35 | 2.905 | 2.831 | 2.6% | 0.161 |
| Q29 | 1.818 | 1.791 | 1.5% | 1.218 |

The Q34 and Q35 candidate ranges were below their respective baseline ranges
in both blocks (four samples per arm). Q29 ranges overlap, so no reliable
Q29 latency improvement is claimed. Its whole-process PyTorch peak allocated
memory, read **after** timing, was 586-588 MiB for A and 429-431 MiB for B
(rounded). Q34 and Q35 still peaked at about 3045 MiB. These are allocator
peaks, not a logical group-key payload bound or total board memory. None of
the three queries beat DuckDB. [Individual timings and allocator peaks](2026-11-19-clickbench-rocm-row-pack.json).

All 24 samples matched the independent DuckDB oracle, used zero DuckDB
physical children and zero CPU fallbacks, and reported no scan, joined-result,
aggregate-batch or GPU graph cache hit or graph replay. The diagnostic gate
was 0.001; its PASS flag alone is not evidence of a speedup. The full matrix
and full-scale dataset were not tested.

## What remains expensive

Separate `TQEX_PROFILE_STRINGS=1` and `rocprofv3 --kernel-trace --stats` runs
of Q34 exercised raw exact grouping. Across the whole traced process A had
70,316 GPU dispatches (summed kernel duration 1.011 s), B had 70,134 (0.883 s).
B invoked the new copy kernel 26 times for 4.3 ms in total. Summed kernel
durations are not query wall time. They confirm execution of the intended
code, but also show that packing alone cannot close the gap. One next target
is `LookupExistingDenseIds` and its cross-morsel `ExactCandidateMatches`:
they still expand candidate ranges and byte positions into temporary arrays.
Any replacement must still compare complete bytes for every potential match.

## Reproduction

- AMD `gfx1100`, ROCm 7.2.1, PyTorch `2.9.1+gitff65f5b`, DuckDB 1.3.0,
  eight CPU threads and a 6 GB DuckDB limit. Use the [HIP build instructions](2026-11-18-clickbench-rocm-first-execution.md#build-and-enable)
  for both backend libraries; pin `TQEX_LIBTORCH_LIBRARY` for each process and
  `TQEX_DUCKDB_EXTENSION` to the same extension in both arms. On this host the
  extension was built with `EXTENSION_STATIC_BUILD=OFF`; before TQEX connects,
  load the pinned Python DuckDB shared object with `ctypes.RTLD_GLOBAL` in
  both arms so the extension resolves its symbols.
- Input: ClickBench `hits_compatible/athena_partitioned/hits_0.parquet` through
  `hits_9.parquet`, inserted one shard at a time in ascending order into the
  official DuckDB `hits` schema. Read Parquet with `binary_as_string=true`,
  convert epoch seconds to timestamps and epoch days to dates. Verify 10M rows,
  checkpoint, then use the same read-only database in all processes. The
  database was rebuilt on this host; do not compare absolute times across
  earlier reports as if the environment or database file were unchanged.
- Command per sample: `python -m test_workloads.TPCH.benchmark_native_vs_duckdb
  --database "$DB" --native-mode tqex-gpu --device cuda:0 --require-native
  --queries "$Q" --warmups 0 --runs 1 --threshold 0.001 --results-json "$OUT"`
  with the dynamic-loader setup above if needed.
- Validation: 34 targeted group-key items and 14 subtests passed, plus the
  separate 200k-unique-key test. Coverage includes long and unaligned slices,
  copied row and block boundaries, selection holes, forced collisions, NULL
  versus empty, embedded NUL/high bytes, cross-morsel IDs, and bounded state.
