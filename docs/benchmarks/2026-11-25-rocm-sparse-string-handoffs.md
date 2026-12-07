# Coalescing filtered raw-string scan chunks

Baseline `51cbc53`. In a separate instrumented baseline, Q11 and Q12 each
delivered 5,563,212 qualifying rows in 47,933 handoffs. The retained change
lets a parallel scan worker append several filtered chunks to one owned
output vector before handing it off for grouped COUNT(DISTINCT). The existing
pool bounds the number of queued vectors. Each handoff stops at one standard
vector or 2 MiB of string payload, except that a single oversized source chunk
is delivered intact. Pending strings are copied before the worker advances its
scan. No change to encoding, exact distinct aggregation, or dictionary policy.

## Strict first execution

Same 99,997,497-row database, gfx1100, DuckDB 1.3.0, 8 threads, 6 GB. Each
query used fresh processes, zero warmups and three baseline/candidate pairs
(AB, BA, AB). Medians in ms include scan through Python result tuples; the
DuckDB column is from the candidate's paired samples. Diagnostic builds and
the earlier batch-size experiment are not included.

| Query | Baseline | Candidate | DuckDB | Reduction | Candidate wins vs baseline |
|---|---:|---:|---:|---:|---:|
| Q11 | 1452.83 | 1201.63 | 106.07 | 17.3% | 3/3 |
| Q12 | 1457.56 | 1147.15 | 119.05 | 21.3% | 3/3 |
| Q14 | 1708.54 | 1579.68 | 596.34 | 7.5% | 3/3 |

None reached DuckDB parity. All 18 samples passed the SQL oracle, native-only
execution and zero-cache checks. Four storage predicate regression tests passed
on the candidate. The new test compares all groups for both one and two group
keys, including NULL, embedded NUL, long strings, and repeated integer values.

SHA-256: baseline planner, candidate planner, common HIP library:

```
d268a99abe4cc0d3e8110da539cb1cb28b93547113a9feb8bd2a62e74908e5e8
87f3c0135be7cf9d7652ac352e341f3d245de696d28687b11e8c416349af71a5
dcb5474cd4d34c153bef39b803e8e39ef3c9c7d641ac499f95b11da9679e301c
```
