# Exact small string MIN/count window

Baseline `aa97b0b`. Q22 has 1,038 rows after storage filtering. An isolated
diagnostic measured 424-426 ms in ordinary key encoding and 62-68 ms in the
string MIN update. The new path consumes the complete, unflushed batch after
scan exhaustion. A GPU hash table groups exact binary keys, counts every row
and compares non-NULL MIN values lexicographically. A GPU sort ranks counts,
breaking ties by first input position. The host materializes only winning rows.
No query identity, persistent dictionary, or prior query execution is used.

Admission requires one direct binary string key, COUNT(*) and MIN(VARCHAR),
descending count order, and a bounded window. All described string predicates
must match those actually executed by storage. Previous flushes, residual
expressions, unsupported modes or resource limits use the original path.

Full 99,997,497 rows, gfx1100, DuckDB 1.3.0, 8 threads, 6 GB. Each sample is
one fresh process, zero warmups, SQL through Python result tuples. Timed samples
had no trace flags and all passed the exact SQL oracle and native/cache checks.

| Pair (order) | Baseline TQEX ms | Candidate TQEX ms | Candidate-paired DuckDB ms |
|---|---:|---:|---:|
| 1 (AB) | 1048.11 | 488.58 | 443.65 |
| 2 (BA) | 1048.91 | 479.42 | 447.21 |
| 3 (AB) | 1026.95 | 482.17 | 453.52 |
| Median | 1048.11 | 482.17 | 447.21 |

54.0% lower TQEX latency, 3/3 paired wins vs baseline, 0/3 vs DuckDB. The
remaining gap is 34.96 ms. Six grouped storage predicate tests passed on the
candidate, including NULL groups and all-NULL MIN, empty and embedded-NUL
strings, reordered outputs, ties, offsets and a batch above the admission
limit. With headroom limited to 16 MiB, full Q22 ran on the ordinary native
path in 1027.37 ms and also passed the oracle (excluded from timing above).

SHA-256 (candidate planner, candidate HIP library):

```
87d6a9ac77a9942ab194192b73b2b9f50615724b7436289f2520b0d5d572dd2c
e815f9a15020d717482dd0cdf15161d1470e908523848fbdd5683eaac1460ad7
```
