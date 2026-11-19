# Composite string slices: ClickBench Q40 (10M)

Compared with `b397ea9`, the ROCm generic composite encoder copies referenced
string slices by row and produces candidate fingerprints without building a
64-bit owner array for each byte. Local and cross-batch candidate equality
still checks lengths and all bytes. NULL validity remains a separate key
component. No changes to scan, dictionary/cache policy, SQL admission or the
speed gate. The CPU implementation is unchanged.

Strict comparison: same AMD host, `clickbench-10m-shards.duckdb`, DuckDB 1.3.0,
eight CPU threads, 6GB DuckDB limit. One fresh process per comparison,
`--strict-first-execution --warmups 0 --runs 1 --require-native --threshold 1`.
No build, profiling or competing benchmark during the following A/B runs:

| Order | TQEX (ms) | DuckDB (ms) | Peak Torch allocation (GB, decimal) |
|---|---:|---:|---:|
| Old | 1557.15 | 62.72 | 3.32 |
| New | 1328.66 | 64.66 | 0.47 |
| New | 1315.78 | 61.38 | 0.47 |
| Old | 1508.82 | 57.39 | 3.34 |
| Old | 1483.33 | 49.37 | 3.33 |
| New | 1343.11 | 49.79 | 0.47 |

All six passed result and residency checks with zero DuckDB physical children
and CPU fallback. All six failed the speed gate. Candidate median TQEX time
was 1328.66 ms vs 1508.82 ms previously. Torch allocator peak is not total
device memory. No 100M claim.

Separate synchronized instrumented run, not a benchmark score: grouped key
encoding/reserve accounted for 730 ms, scalar/string transforms 212 ms,
finalization/export 76 ms, upload 19 ms and count update 16 ms. Times are not
an exhaustive partition of the SQL. These measurements point to fusing key
production with exact grouping of the selected rows; tuning the count update
alone cannot close the gap.
