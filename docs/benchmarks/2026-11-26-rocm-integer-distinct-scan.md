# Direct integer grouped DISTINCT on ROCm

Baseline `6635f57`. Scan workers pack INTEGER group keys and BIGINT DISTINCT
arguments into fixed-width packets. A query-local GPU table claims slots for
the group and the full 64-bit value, comparing both (not just the hash). NULL
groups are distinct from all integer keys; NULL arguments do not count. Zero
is counted separately for each group. Optional COUNT(*), SMALLINT SUM and AVG
share the update. The GPU ranks groups by COUNT or COUNT(DISTINCT) descending;
only winners cross back. The path requires a direct unfiltered scan and a
bounded window (LIMIT + OFFSET at most 64). Unsupported shapes, insufficient
headroom or exceeded probe/capacity limits use the original execution path.
No precomputed dictionary, query identity checks or cross-query state.

## Strict first execution

99,997,497 rows restored from checksum-verified Parquet, gfx1100, DuckDB 1.3.0,
8 threads, 6 GB. One new process per sample, zero warmups, complete SQL through
Python result tuples. No diagnostic flags in either timed arm. Full CMake builds
on the candidate arm; initial prototypes and restore-time diagnostics excluded.

| Query | TQEX baseline ms | TQEX candidate ms | Candidate-paired DuckDB ms | DuckDB / candidate | Wins vs CPU |
|---|---:|---:|---:|---:|---:|
| Q09 | 1345.41 | 111.21 | 396.39 | 3.56x | 3/3 |
| Q10 | 1914.81 | 155.62 | 547.23 | 3.52x | 3/3 |

Values above are medians. Q09 (AB/BA/AB) candidate samples: 111.10, 118.88,
111.21 ms; Q10 (BA/AB/BA): 157.94, 155.36, 155.62 ms. All 12 results matched
the exact SQL oracle and passed native-only, zero fallback and zero cache checks.
The integer DISTINCT SQL regression and six grouped storage predicate tests
passed. Tests include nullable keys, all-NULL aggregates, signed extrema, zero,
reordered outputs, mixed aggregates, ties, offset past the end, and a fresh
process constrained to 16 MiB that returned exact results on the ordinary
native path. This comparison does not revalidate the other nine ClickBench queries.

Candidate SHA-256 (planner and HIP library respectively):

```
d263d7be2bf456820b45a1bcdb55df953f16383c5af8e97f055f006c4591233c
529f8e0ffe069aeba8d2f033a887a0adb9808d14105333299847324ae83959b1
```
