# Exact compact grouped DISTINCT on ROCm

Each query-local scan worker streams an injective encoding of the nullable
BIGINT distinct argument and the group key (binary VARCHAR, optionally with
one signed integer). Admission requires an exact storage-owned equality or
inequality on that VARCHAR; NULL text cannot qualify. The GPU hash table
compares full key bytes. A second table reduces occupied pair slots by their
group suffix, adding one for each non-NULL distinct argument. A one-count
bias preserves groups whose arguments are all NULL; it is removed on export.
Both tables and the byte pool live only for this query. A capacity or probe
limit retries the ordinary native scan on the same snapshot. No SQL-specific
conditions, precomputed dictionaries or cross-query state.

## First execution

Baseline `88023bd`. Full 99,997,497-row database, gfx1100, DuckDB 1.3.0,
8 threads, 6 GB, one fresh process per sample, zero warmups. AB/BA/AB for
each query, timing from SQL execution through Python result tuples. Medians
below use the candidate's paired DuckDB samples. The diagnostic runs which
confirmed fast-path admission were excluded.

| Query | Baseline TQEX ms | Candidate TQEX ms | DuckDB ms | CPU / candidate | Wins vs CPU |
|---|---:|---:|---:|---:|---:|
| Q11 | 1116.01 | 118.40 | 106.35 | 0.90x | 0/3 |
| Q12 | 1106.65 | 125.08 | 116.82 | 0.93x | 0/3 |
| Q14 | 1698.79 | 248.59 | 583.14 | 2.35x | 3/3 |

All 18 measurements passed the SQL oracle, required native execution and
zero-cache checks. Five grouped storage predicate tests passed on the same
binaries, including verification of all-NULL argument groups, integer extrema,
NULL group components, embedded NUL, and nonzero and out-of-range offsets.
On the same candidate binaries, Q13, Q17, Q18 and Q19 each beat DuckDB in
three additional strict first-execution samples. These are retained wins,
not speedups attributed to the new DISTINCT path.

SHA-256 (candidate planner, candidate HIP library):

```
bd93aabde8a4a9989c16a3cbce4d78b0522f5c62f49254a74079390f0e98f2bf
eebf780556fb0c374cf3fa0d9d45fd4ac78b262c5d7499a2276d7312b137a02c
```
