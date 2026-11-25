# Defer ordinary grouped state for compact DISTINCT scans

Baseline `b20054a`. A compact DISTINCT scan does not consume the ordinary
grouped aggregate or key encoder. Instantiate those objects only if compact
execution does not return a result. The existing admission test, scan,
exact DISTINCT aggregation, and retry on the original snapshot are unchanged.
In a separate diagnostic build, creating the unused objects took 6.94-7.12 ms.

Full 99,997,497 rows, gfx1100, DuckDB 1.3.0, 8 threads, 6 GB. Timed from
first SQL execution through Python result tuples; one fresh process and zero
warmups per sample. Three interleaved baseline/candidate pairs per query.
Each candidate beat its paired TQEX baseline. All 18 samples passed the SQL
oracle, native execution, zero-cache and zero CPU fallback checks.

| SQL | Baseline median ms | Candidate median ms | Candidate-paired CPU median ms | Wins vs CPU |
|---|---:|---:|---:|---:|
| Q11 | 120.40 | 109.30 | 108.20 | 0/3 |
| Q12 | 124.46 | 116.21 | 120.09 | 2/3 |
| Q14 | 251.39 | 240.26 | 575.28 | 3/3 |

Q12 did **not** reach repeatable CPU parity. Three additional fresh-process
checks (not pooled into the A/B medians) gave TQEX/DuckDB times of
116.51/114.44, 120.13/113.84, 121.09/117.57 ms, for 2/6 wins overall.

All five grouped storage predicate tests passed, including nullable keys,
all-NULL distinct arguments, offsets and embedded NUL bytes. With execution
headroom reduced to 64 MiB, the compact table cannot be admitted. Q11 and
Q12 both completed on the ordinary native path and matched the oracle, with
no CPU fallback. These budget tests are excluded from performance results.

SHA-256 (baseline planner, candidate planner, common HIP library):

```
9240fcc7379fa94e7bfe9fddf6fc1edfa8747b68fc2cf285f57ab16a00465c54
84506df44c55ce92d18f71b6a2b8032a383bc6711732bbec6c05589faa4a76d2
16149c43384d06c52ef3d203422d892cb79d1ffa617141181d9934fd17b5f1ac
```
