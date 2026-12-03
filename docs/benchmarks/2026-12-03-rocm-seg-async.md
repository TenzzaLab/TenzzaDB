# ClickBench: qualified ROCm segmented async scan

The `seg-async` implementation uses a query-local lightweight HIP backend,
folds duplicate DISTINCT inputs within the scan, tightens ordered scan bounds,
and overlaps segmented text decoding with GPU substring filtering using two
bounded pinned slots per worker. Selection from base string segments is gated
on a read-only checkpoint with no WAL replay. No per-query dictionary or prior
result is retained for the next query. The later pageable large-packet
experiment failed its four-query gate and is not part of this implementation.

## Method

Three consecutive rounds, same binaries, gfx1100, 99,997,497 rows, eight CPU
threads, 6 GB benchmark memory limit. Each engine ran each query in three
fresh processes per round. The first sample followed advisory eviction of the
database file (approximate cold, not a system-wide reset). Hot is the faster
of the second and third samples. The independent oracle ran after timing.

```sh
python -m test_workloads.TPCH.benchmark_native_vs_duckdb \
  --hot-run --hot-cache-reset database --database "$DATABASE" \
  --queries 9,10,11,12,13,14,17,18,19,22,24 --device cuda:0 \
  --native-mode tqex-gpu --results-json "$RESULTS_JSON"
```

## Results

Three-round medians, in milliseconds (TQEX / DuckDB). Every row won all three
hot and all three approximate-cold comparisons. All 198 samples passed the
oracle; no CPU fallback, DuckDB physical children, or reported cache/graph
reuse. This qualification covers the eleven listed queries, not all 43.

| Query | Hot | Approx. cold |
|---|---:|---:|
| Q09 | 195.0 / 530.8 | 284.3 / 618.0 |
| Q10 | 292.7 / 708.5 | 416.7 / 853.3 |
| Q11 | 182.1 / 202.9 | 274.8 / 284.7 |
| Q12 | 187.9 / 220.0 | 295.1 / 306.3 |
| Q13 | 308.1 / 459.2 | 391.7 / 579.8 |
| Q14 | 365.6 / 780.2 | 491.5 / 913.4 |
| Q17 | 483.3 / 973.1 | 665.3 / 1110.4 |
| Q18 | 124.3 / 803.0 | 188.1 / 921.7 |
| Q19 | 593.5 / 1662.5 | 819.3 / 1883.1 |
| Q22 | 843.5 / 1004.3 | 1619.6 / 1764.1 |
| Q24 | 148.1 / 227.0 | 199.5 / 318.7 |

Q11 had the smallest observed margins: 1.06 ms hot and 2.69 ms approximate
cold. These are observed wins on one host, not a guarantee across machines.
The qualified binaries passed 33 focused regression tests and two subtests;
the thread contract and a separate C++23 canary build also passed.

Scored binaries (SHA-256), rounds `dec03-seg-async-full-{1,2,3}`:

| Artifact | SHA-256 |
|---|---|
| DuckDB extension | `ebe8000617b26cfd20738731f8bc05f5a3a30b78da06a164de7c6be6d6e234b3` |
| Full backend (existing build) | `e40bd60b41da5f3e36654d98542812a7c06fa6f11c5f610c81f3c1a6c0ddadc1` |
| Lightweight HIP module | `8a071b0a958f14f8b29462e7035e2a6af2c2c14d09961d6a3f09bbb6e42668c1` |
