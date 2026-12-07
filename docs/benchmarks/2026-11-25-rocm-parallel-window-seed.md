# Parallel first bound for small late-fetch windows

Baseline `6672f33`. Start parallel scan workers immediately and feed their
first qualifying rows into the same query-local GPU window. Publish its first
bound after LIMIT + OFFSET rows, then use the existing feedback interval.
Eligibility, inclusive pruning, sort order and final rowid fetch are unchanged.

Full ClickBench, 99,997,497 rows, gfx1100, DuckDB 1.3.0, 8 threads, 6 GB.
Q24 SQL to Python tuples in fresh processes, no warmup or diagnostic flags:

| Run | Planner | TQEX ms | DuckDB ms |
|---:|---|---:|---:|
| 1 | baseline | 117.37 | 94.41 |
| 2 | candidate | 105.45 | 94.31 |
| 3 | candidate | 105.31 | 95.08 |
| 4 | baseline | 120.61 | 95.36 |
| 5 | baseline | 123.96 | 93.86 |
| 6 | candidate | 104.45 | 94.83 |

Median 120.61 to 105.31 ms (-12.7%); all three pairs improved. Candidate
still trails the paired DuckDB median by 10.48 ms. All six matched the exact
schema and ten oracle rows, with no cache evidence or CPU fallback. The GPU
late-fetch regression passed for ASC, DESC, offset, tied keys and empty
results and verified that the serial seed phase was absent.

SHA-256 (baseline planner, candidate planner, common HIP library):

```
bd93aabde8a4a9989c16a3cbce4d78b0522f5c62f49254a74079390f0e98f2bf
9240fcc7379fa94e7bfe9fddf6fc1edfa8747b68fc2cf285f57ab16a00465c54
eebf780556fb0c374cf3fa0d9d45fd4ac78b262c5d7499a2276d7312b137a02c
```
