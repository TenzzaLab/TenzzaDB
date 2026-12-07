# AVX-512BW substring filtering for late-fetch Top-N

The existing binary `contains` storage predicate can check 64 candidate
positions at a time on x86-64 CPUs with AVX-512BW. The last load is masked
to the remaining candidate positions, and each candidate still requires
full byte equality. Other CPUs retain the existing AVX2 or DuckDB path.
The change is query-local and leaves the native GPU Top-N and late rowid
fetch unchanged. CPU storage filtering is not a CPU query fallback.

## Strict first execution

Baseline `e36459b`. Full ClickBench (99,997,497 rows), AMD gfx1100 and
EPYC 9334, DuckDB 1.3.0, 8 threads and 6 GB. One fresh process per
sample, zero warmups, SQL through complete Python result rows. The nine
baseline/candidate pairs alternate order; timing excludes diagnostics.

| Query | Prior TQEX median (ms) | Candidate TQEX median (ms) | Candidate-paired DuckDB median (ms) | Wins vs prior TQEX | Wins vs DuckDB |
|---|---:|---:|---:|---:|---:|
| Q24 | 99.25 | 86.80 | 95.53 | 9/9 | 9/9 |

All 18 samples passed the exact oracle, with zero CPU fallback, DuckDB
physical children, or execution-cache reuse. The late-fetch regression
passed, and a separate diagnostic confirmed AVX-512BW dispatch.

## Final audit of the 11 assigned queries

The candidate binary below was then tested over five rounds. Each round
rotated query order, and each query used a fresh process and zero warmups
under the same settings as the isolated comparison. Speedup is the CPU
median divided by the TQEX median; wins compare samples within each round.

| Query | DuckDB CPU median (ms) | TQEX median (ms) | Speedup | Wins |
|---|---:|---:|---:|---:|
| Q09 | 392.08 | 107.96 | 3.632x | 5/5 |
| Q10 | 532.75 | 153.54 | 3.470x | 5/5 |
| Q11 | 105.99 | 103.68 | 1.022x | 4/5 |
| Q12 | 116.41 | 110.43 | 1.054x | 5/5 |
| Q13 | 316.73 | 213.64 | 1.483x | 5/5 |
| Q14 | 568.81 | 243.89 | 2.332x | 5/5 |
| Q17 | 737.59 | 387.11 | 1.905x | 5/5 |
| Q18 | 564.32 | 57.61 | 9.796x | 5/5 |
| Q19 | 1271.14 | 471.03 | 2.699x | 5/5 |
| Q22 | 466.74 | 436.76 | 1.069x | 5/5 |
| Q24 | 97.86 | 88.35 | 1.108x | 5/5 |

All 55 samples used the same binary hashes and passed the exact oracle
with no CPU fallback, DuckDB physical children, or execution-cache reuse.
Q11 had the only loss (105.20 ms TQEX versus 104.30 ms DuckDB). The audit
is specific to this machine and protocol, not an all-hardware claim.

SHA-256 (baseline extension, candidate extension, common HIP library):

```text
f67221fc2275e2eedda381b3272bc9f00adf9a84d4cd3df9b97e13c4d37f6cd7
4d023f214ff3155754830018d81c251aacd77657bc386b3696cde7cd049d3ce1
c5a67610b4231a4a81d68cabcafb6473e9cfd0856d2614f50d370939ba57b354
```
