# Cold late-fetch Top-N on ROCm

For a small ordered window on a numeric or timestamp key (NULLS LAST),
retain the physical rowid as the GPU window payload. When all predicates
come from the copied storage filters, seed the bound with at least LIMIT +
OFFSET matching rows. Feed small fixed-width batches back to the GPU so the
inclusive storage bound can tighten before the rest of the scan finishes.
Fetch full rows by the winning rowids as before. All state is query-local.

## Q24 interleaved comparison

Baseline `e91e891`. Same 99,997,497 rows, gfx1100, DuckDB 1.3.0,
8 threads, 6 GB; one fresh process per sample, zero warmups. Time covers
SQL to Python tuples, including scan and wide-row materialization. No trace
flags in the timed comparison. Baseline and candidate share the HIP library.

| Run | Planner | TQEX ms | DuckDB ms |
|---:|---|---:|---:|
| 1 | baseline | 1130.90 | 108.84 |
| 2 | candidate | 124.28 | 104.83 |
| 3 | candidate | 123.69 | 100.87 |
| 4 | baseline | 1129.66 | 98.30 |
| 5 | baseline | 1151.82 | 101.68 |
| 6 | candidate | 126.04 | 100.22 |

Median: 1130.90 to 124.28 ms (-89.0%). The paired DuckDB median was
100.87 ms: Q24 remains slower by 23.41 ms. All six samples matched the
exact 10 rows and schema and reported zero fallback and no cache use.
The dedicated full-size synthetic test checks tie keys, offsets, ASC/DESC,
empty results, and the payload fetched for each distinct winning rowid.

SHA-256 (baseline planner, candidate planner, common library):

```
d58d6be88a0739d615309191525702356ea83258f7509b534dc0cf2d9944c48e
d268a99abe4cc0d3e8110da539cb1cb28b93547113a9feb8bd2a62e74908e5e8
9bedf2427eddef0a8c15264eaaca5238ed0b59a9651531960c44c87182fe62ec
```
