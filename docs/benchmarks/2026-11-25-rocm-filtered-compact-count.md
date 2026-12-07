# Filtered compact COUNT on ROCm

For a single binary VARCHAR group with COUNT(*) and a bounded ordered window,
admit the compact counter when the scan enforces the exact same direct string
equality or inequality as the plan. Check the slot, operator, type and full
literal; a hint, residual predicate or other unsupported shape does not
qualify. All rows delivered by that scan are counted. No change to the HIP
counter, SQL, dataset, dictionary policy or tie handling.

## Q13 interleaved comparison

Full ClickBench (99,997,497 rows), gfx1100, PyTorch 2.10.0 ROCm 7.2.4,
DuckDB 1.3.0, 8 threads, 6 GB. Each sample is one fresh process, zero warmups,
from SQL execution through Python result rows. Baseline source `1f31331`;
`4b8bd16` adds documentation only. Both arms use the same rebuilt GPU library.

| Sample | Planner | TQEX ms | DuckDB ms |
|---:|:---|---:|---:|
| 1 | baseline | 1760.49 | 338.74 |
| 2 | candidate | 225.17 | 346.40 |
| 3 | candidate | 237.97 | 335.20 |
| 4 | baseline | 1602.49 | 337.83 |
| 5 | baseline | 1630.94 | 343.91 |
| 6 | candidate | 226.22 | 329.03 |

Median TQEX: 1630.94 -> 226.22 ms (-86.1%). Candidate DuckDB median:
335.20 ms. Candidate won 3/3. All six passed the SQL oracle and native
execution checks with zero cache evidence and zero fallback. Three grouped
predicate regression tests passed; the new test compares complete counts for
`=` and `<>` over a 10M-row table with NULL, empty and embedded-NUL keys, and
checks the compact counter's reported input cardinality.

SHA-256 (baseline planner, candidate planner, common library):

```
1d9ff7a8aa70f5d00225e958bdf35378061c708d8e855157a9ed88ddc8913fc5
d58d6be88a0739d615309191525702356ea83258f7509b534dc0cf2d9944c48e
9bedf2427eddef0a8c15264eaaca5238ed0b59a9651531960c44c87182fe62ec
```

## Other assigned queries

One baseline sample per SQL, same setup. These are triage measurements,
not repeated wins or speedups attributable to the Q13 change.

| Query | TQEX ms | DuckDB ms |
|---|---:|---:|
| Q09 | 2139.41 | 418.64 |
| Q10 | 2130.68 | 570.41 |
| Q11 | 1702.09 | 110.69 |
| Q12 | 1760.17 | 135.38 |
| Q14 | 2070.56 | 631.68 |
| Q17 | 411.60 | 776.87 |
| Q18 | 396.73 | 577.33 |
| Q19 | 549.00 | 1347.58 |
| Q22 | 1058.09 | 474.38 |
| Q24 | 1159.46 | 100.19 |
