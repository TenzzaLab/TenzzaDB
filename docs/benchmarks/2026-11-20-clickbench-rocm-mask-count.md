# ROCm: exact reduction of the selection mask in deferred COUNT(*)

On gfx1100, with the full 99,997,497-row hits database, Q2 took **41.98 to
20.87 ms** (medians of three fresh processes, 50.3% lower). Paired DuckDB
median in the candidate arm was **5.84 ms**: **0/3 wins**. This is a local
first-execution comparison, not an official score or a cold-disk measurement.

| Q2 build, ms | Native samples | Paired DuckDB samples |
|---|---|---|
| Control from `0d7831c` | 42.47, 39.85, 41.98 | 6.31, 3.89, 4.29 |
| Clean release build | 20.21, 20.87, 26.51 | 5.84, 3.80, 5.93 |

ROCm 7.2.1, DuckDB 1.3.0, 8 CPU threads, DuckDB 6 GB. Both arms used
the same extension (`a964646fc2ed7103a84516fb9f58ac5f5ed60b6de15000520621ff38d4ca49b2`).
The backend SHA-256 changed from
`f49a1c7373ac6c2e52fd71f11cc7f4faad68e7a2de8f886caaa236c418cd9ad2` to
`a2f81cedc22b8d0859c2d64ba94f6670c81911f7ed6d50162a4d3ec407e9be2e`.
Separate earlier matched-object A/B: 42.27 to 21.17 ms. Both series ran
A/B/B/A/A/B, strictly one timed SQL per process, zero warmups, require native,
read-only DB; the oracle can warm filesystem pages. Times cover SQL through
Python tuples. Every sample passed the oracle, without native physical
children, CPU fallback, resident cache use or graph replay.

**Diagnosis.** In two separately instrumented controls the storage scan
had already applied the predicate. It returned 630,500 rows in 23 batches,
with no residual filter. Time waiting for/obtaining chunks was 5.19-6.01 ms
(not total worker CPU time); batch flush took 9.38-9.79 ms, aggregate finalize
20.68-21.96 ms. With the new backend one trace measured 5.91 ms, 9.03 ms
and 0.59 ms respectively. Diagnostics are not benchmark samples.

**Change.** Deferred COUNT(*) previously widened a boolean selection tensor
to 64 bits per row before summing. For a nonempty contiguous ROCm boolean
mask of at most INT_MAX elements, two kernels now reduce the actual mask:
first to at most 1,024 block counts, then to one count. Counts fit signed
32 bits inside that bounded reduction and are added to the existing checked
64-bit SQL accumulator. Both kernels use the tensor device's current stream.
Other layouts, sizes and backends retain the original path. Selection snapshots
and the timing boundary are unchanged. No row count from a table statistic,
cross-query state, SQL text match or prebuilt dictionary is involved.

**Checks.** A direct C API test spans an automatic flush, a grid-stride tail,
multiple masks, all-false and mixed selections. Existing CPU and GPU tests
verify the deferred count still sees the update-time mask after source reset
or truncation. All three passed on the clean build. Strict full-scale smoke
(one pair each): Q8 34.45 vs 6.41 ms; Q16 87.54 vs 320.51 ms; Q20 273.72 vs
3.27 ms. Q20 returned four rows; an empty-result shortcut cannot solve it.
