# Grouped result window validation

The native selected-finalize API receives an array of host int64 group IDs.
For windows of up to 64 IDs it now checks the active range and detects
duplicates on a bounded stack copy before upload. The gather uses the original
order. Large windows retain the existing device validator. No aggregation,
ranking or key processing is moved to the host, and no state survives the SQL.

A separate synchronized diagnostic on `b2b764c` split finalization. Q34 spent
334 ms in count Top-N, 225 ms in selected numeric finalize, and 0.53 ms in
selected key export. Q35 took 340, 228 and 0.56 ms respectively. These are
instrumented samples, not recoverable latency estimates.

## Strict first execution, 10M rows

`b2b764c` vs short-window validation only, same gfx1100 host, database and
unmodified extension. One fresh process and one SQL per sample, no warmup,
strict no-cache policies. ABBA on Q34/Q29/Q35 then BAAB in reverse query
order. Four samples per arm per query.

| Query | Baseline median (s) | New median (s) | DuckDB median (s) | Interpretation |
|---|---:|---:|---:|---|
| Q29 | 1.416 | 1.405 | 1.211 | Overlapping ranges; no clear gain |
| Q34 | 1.622 | 1.483 | 0.147 | 8.6% lower, disjoint ranges |
| Q35 | 1.638 | 1.453 | 0.158 | 11.3% lower, disjoint ranges |

All 24 samples matched the oracle, had no physical children or CPU fallback,
and passed strict no-build/no-hit checks. Seven targeted tests passed,
including out-of-order IDs, empty windows, duplicates and out-of-range inputs
on both sides of the stack limit. None of the three beats DuckDB.
[Per-sample timings and Torch allocation peaks](2026-11-19-clickbench-rocm-selected-id-check.json).
