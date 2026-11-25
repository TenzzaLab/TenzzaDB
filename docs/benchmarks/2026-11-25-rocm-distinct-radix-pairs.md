# ROCm exact grouped DISTINCT: batch pair sort

Baseline `9da5296`, same planner and data on both arms. For a contiguous
batch of at least 4096 valid pairs on ROCm, sort the full signed INT64 value
with the group ID as its payload. Stably sort the resulting pairs by the bits
needed for the validated, nonnegative group IDs. Remove adjacent duplicates
by comparing both fields. This avoids two argsort index arrays and four
gathers. Smaller batches, non-ROCm builds and stream capture retain their
previous path. No change to the cross-batch merge, SQL or dictionary policy.

## End-to-end comparison

99,997,497 rows, gfx1100, DuckDB 1.3.0, 8 CPU threads, 6 GB. Each query had
six fresh-process, zero-warmup samples (baseline/candidate, candidate/baseline,
baseline/candidate). Times are medians from first SQL execution through
materialized Python tuples. The CPU column uses the candidate's paired DuckDB
samples. Wins count candidate vs baseline TQEX, not candidate vs DuckDB.

| Query | Baseline ms | Candidate ms | DuckDB ms | Reduction | Paired wins |
|---|---:|---:|---:|---:|---:|
| Q09 | 1544.58 | 1344.91 | 389.30 | 12.9% | 3/3 |
| Q10 | 1831.93 | 1664.52 | 530.27 | 9.1% | 3/3 |
| Q11 | 1666.32 | 1312.90 | 106.53 | 21.2% | 3/3 |
| Q12 | 1568.44 | 1444.55 | 120.00 | 7.9% | 2/3 |
| Q14 | 1787.56 | 1696.01 | 596.90 | 5.1% | 3/3 |

None reached CPU parity. All 30 samples passed the SQL oracle, selected TQEX
on the native arm, and showed no fallback or first-execution cache evidence.
The grouped aggregate `count_distinct` test selection passed 11 tests on the
same candidate library. The new case checks all 257 groups across 3 batches
against Python sets with NULLs, repeated values and signed INT64 extrema.

SHA-256: common planner, baseline HIP library, candidate HIP library:

```
d268a99abe4cc0d3e8110da539cb1cb28b93547113a9feb8bd2a62e74908e5e8
9bedf2427eddef0a8c15264eaaca5238ed0b59a9651531960c44c87182fe62ec
dcb5474cd4d34c153bef39b803e8e39ef3c9c7d641ac499f95b11da9679e301c
```
