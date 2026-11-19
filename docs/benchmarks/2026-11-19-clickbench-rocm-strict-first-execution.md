# Strict first execution on ROCm: no dictionary build or reuse

The old fresh-process measurements excluded cache *hits*, not cache *builds*.
On Q34 at `71286d4` with the extension defaults, a separate dictionary trace
reported raw grouping plus a cache miss and a successful sidecar publication:
10,000,000 scanned rows, 2,620,109 distinct keys and 777,583,210 resident
bytes. The new process did not consume that dictionary. Nonetheless the old
runs do **not** meet a no-build requirement. The production default remains
AUTO; choosing a different diagnostic policy is not an engine optimization.

## Reproduce

Use the [same database, loader and HIP build configuration](2026-11-19-clickbench-rocm-row-pack.md#reproduction).
For each arm start a fresh process with one `--queries` ID and add
`--strict-first-execution --warmups 0 --runs 1`. The flag is diagnostic only;
warm acceptance and the application defaults are unchanged. Before executing
the SQL, the native connection disables `tqex_string_dictionary_cache`,
`tqex_resident_column_cache`, and `tqex_cuda_graph`. After fetching results
the runner checks mandatory hook counters outside the timer. A missing field,
cache build/hit, published bytes, graph capture or replay fails the sample.
Each JSON report has `first_execution_cache_evidence`. OS pages are not
flushed: the independent DuckDB oracle can warm the same file.

## Results

A is the row-pack backend at `0ad07f4`; B is the fused cross-morsel lookup at
`71286d4`. Same DuckDB extension, same 10M database, eight threads, 6 GB DuckDB
memory limit, AMD `gfx1100`. Order: ABBA on Q34/Q29/Q35, BAAB on Q35/Q29/Q34.
Four independent processes per arm per query. Medians in seconds:

| Query | A | B | Reduction from A | DuckDB |
|---|---:|---:|---:|---:|
| Q34 | 1.784 | 1.656 | 7.2% | 0.144 |
| Q35 | 1.785 | 1.664 | 6.8% | 0.157 |
| Q29 | 1.780 | 1.724 | 3.1% | 1.206 |

All 24 samples passed the independent oracle, were childless and had no CPU
fallbacks. All reported zero dictionary/column-page builds, hits and resident
bytes, zero scan/join/aggregate cache payload and hits, and no graph capture
or replay. For each query all B samples were below the fastest A sample.
This validates the fused lookup when neither arm builds a reusable dictionary.
It does not establish a win over DuckDB or a full-scale score. Do not count
the difference from the earlier AUTO times as a kernel speedup.
[Per-sample observations](2026-11-19-clickbench-rocm-strict-first-execution.json).

## Where time remains

Separate diagnostic runs on B used a private extension build with host timers
and GPU synchronization at phase boundaries. No phase timers were enabled in
the table above. On strict Q34, group-key encoding plus capacity reservation
took 984 ms, host chunk packing/budget checks 268 ms, serial scan 197 ms,
upload 73 ms and finalization/export 59 ms. On strict Q29 the combined
group-key/reservation phase took 898 ms, host packing/budget checks 239 ms and
transform 145 ms. Q29 uses a parallel scan; time waiting for its queue is not
the total CPU scan effort. These are single diagnostic observations, not
additive explanations for uninstrumented elapsed times. Separate local key
encoding, lookup-run construction and state reservation before replacing any
one of those mechanisms.
