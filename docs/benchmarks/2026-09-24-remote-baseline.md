# Remote baseline refresh — 2026-09-24

Source: `2ff0a799cd99dfc184a1565ab882c76e9e2d0aad`. RTX 4090 (24 GiB), PyTorch 2.11.0+cu130, DuckDB 1.3.0. Every connection uses at most 8 CPU threads and a 6 GB DuckDB memory limit. Read-only datasets: ClickBench 1,000,000 rows; TPC-H SF1 (lineitem 6,001,215 rows).

Two warmups and seven measured runs per query, median latency. Complete SQL execution and Python tuple materialization are timed; setup and independent oracle validation are excluded. Four workload/mode runs ran sequentially after builds and tests finished. The Python baseline is pinned to `2fffdf55aca706b506e179a08e465dca895da50d`.

These are new measurements of the fetched remote commit, before local optimization. Cross-date changes are not controlled A/B speedups.

## Correctness and acceptance

- ClickBench: 43/43 oracle-correct in both modes; GPU 27/43 and hybrid 26/43 pass both >=2x baselines. Shared passes: **24/43** (Q6, Q9, Q10, Q13, Q14, Q15, Q16, Q17, Q18, Q19, Q21, Q22, Q23, Q24, Q25, Q28, Q29, Q31, Q32, Q33, Q34, Q35, Q37, Q38).
- TPC-H: 22/22 native results match DuckDB in both modes. The pinned Python source has no canonical TPC-H SQL runner; all Python comparisons are `BASELINE_UNSUPPORTED`, so no dual-baseline acceptance is claimed.
- TPC-H >=2x DuckDB passes: GPU [14]; hybrid [6, 14].
- All 130 native query/mode results use childless plans and report zero DuckDB fallback. The complete per-query dual-baseline goal remains **NOT_MET**.

## Verification of the fetched commit

- Native build and extension build succeeded. `make -C native test`: 477 unittest cases (6 skipped), followed by 328 pytest passes.
- Focused incoming-change tests plus SQL boundary suites: 137 passed, 8 failed, 25 subtests passed. All eight failures are the existing affine SUM test across four input variants and two modes: `SUM(i64_alt + 1), SUM(2 + i64_alt), SUM(i64_alt - 3), SUM(i64_alt)` is rejected with `NATIVE_PLAN_UNAVAILABLE`. No canonical benchmark query failed native correctness.

## Per-query medians

Speedup is baseline/native; values above 1 mean TQEX is faster. Python/DuckDB baselines are independently timed in each mode. A shared gate requires both baselines >=2x in both modes.

### clickbench

| Query | GPU ms | Hybrid ms | GPU vs Python / DuckDB | Hybrid vs Python / DuckDB | Shared gate |
| --- | ---: | ---: | ---: | ---: | --- |
| Q1 | 0.338 | 0.334 | 2.678x / 0.692x | 2.905x / 0.785x | NOT_MET |
| Q2 | 0.654 | 0.612 | 1.896x / 0.705x | 2.033x / 0.687x | NOT_MET |
| Q3 | 0.579 | 0.607 | 2.279x / 1.406x | 2.159x / 1.409x | NOT_MET |
| Q4 | 0.513 | 0.563 | 2.204x / 1.210x | 2.176x / 1.128x | NOT_MET |
| Q5 | 0.795 | 0.848 | 1.713x / 4.095x | 1.568x / 3.851x | NOT_MET |
| Q6 | 0.381 | 0.375 | 2.992x / 9.719x | 3.360x / 9.750x | PASS |
| Q7 | 0.423 | 0.452 | 2.402x / 0.942x | 4.151x / 0.961x | NOT_MET |
| Q8 | 0.761 | 0.809 | 2.476x / 0.859x | 2.029x / 0.851x | NOT_MET |
| Q9 | 0.722 | 0.661 | 3.822x / 5.980x | 3.517x / 8.535x | PASS |
| Q10 | 0.919 | 0.888 | 2.862x / 7.888x | 3.575x / 8.173x | PASS |
| Q11 | 0.796 | 0.778 | 2.892x / 1.956x | 3.093x / 2.520x | NOT_MET |
| Q12 | 0.900 | 0.890 | 3.724x / 1.944x | 3.298x / 1.959x | NOT_MET |
| Q13 | 0.818 | 0.824 | 3.126x / 2.672x | 2.455x / 2.766x | PASS |
| Q14 | 0.943 | 0.884 | 3.401x / 3.526x | 3.632x / 3.483x | PASS |
| Q15 | 0.911 | 0.911 | 3.015x / 2.614x | 2.902x / 2.743x | PASS |
| Q16 | 0.702 | 0.816 | 2.178x / 5.242x | 2.226x / 5.194x | PASS |
| Q17 | 0.707 | 0.715 | 4.378x / 7.872x | 3.842x / 7.560x | PASS |
| Q18 | 0.986 | 1.044 | 3.090x / 5.533x | 2.569x / 4.756x | PASS |
| Q19 | 0.880 | 0.977 | 4.497x / 11.242x | 3.815x / 9.277x | PASS |
| Q20 | 0.603 | 0.702 | 1.696x / 0.515x | 1.435x / 0.421x | NOT_MET |
| Q21 | 0.674 | 0.832 | 58.952x / 10.156x | 47.308x / 8.448x | PASS |
| Q22 | 1.088 | 1.065 | 39.527x / 4.481x | 39.011x / 5.058x | PASS |
| Q23 | 1.437 | 1.333 | 40.775x / 4.113x | 43.555x / 4.580x | PASS |
| Q24 | 6.467 | 6.284 | 9.583x / 2.012x | 9.833x / 2.130x | PASS |
| Q25 | 0.681 | 0.788 | 2.785x / 3.231x | 2.024x / 3.145x | PASS |
| Q26 | 0.723 | 0.755 | 2.759x / 1.576x | 1.877x / 1.527x | NOT_MET |
| Q27 | 0.707 | 0.847 | 4.110x / 2.056x | 2.292x / 1.503x | NOT_MET |
| Q28 | 0.994 | 0.794 | 11.913x / 7.958x | 12.340x / 10.244x | PASS |
| Q29 | 17.183 | 16.764 | 18.809x / 5.450x | 19.037x / 5.385x | PASS |
| Q30 | 3.770 | 3.655 | 2.874x / 0.944x | 2.979x / 1.011x | NOT_MET |
| Q31 | 0.721 | 0.858 | 3.826x / 3.923x | 2.941x / 3.127x | PASS |
| Q32 | 0.744 | 0.793 | 5.045x / 4.578x | 4.106x / 4.086x | PASS |
| Q33 | 0.805 | 0.839 | 4.311x / 21.691x | 3.009x / 20.768x | PASS |
| Q34 | 0.883 | 0.750 | 2.462x / 17.522x | 2.152x / 19.279x | PASS |
| Q35 | 0.711 | 0.752 | 3.198x / 20.173x | 2.502x / 19.277x | PASS |
| Q36 | 1.692 | 1.647 | 1.819x / 2.784x | 2.019x / 2.766x | NOT_MET |
| Q37 | 0.976 | 1.077 | 2.312x / 12.626x | 3.686x / 12.196x | PASS |
| Q38 | 1.004 | 0.937 | 2.407x / 2.772x | 2.331x / 2.942x | PASS |
| Q39 | 0.926 | 1.000 | 2.218x / 3.851x | 1.899x / 3.747x | NOT_MET |
| Q40 | 4.064 | 2.480 | 1.030x / 6.931x | 1.392x / 10.683x | NOT_MET |
| Q41 | 1.386 | 1.352 | 1.937x / 1.468x | 2.475x / 1.578x | NOT_MET |
| Q42 | 1.509 | 1.293 | 1.279x / 1.632x | 1.401x / 2.205x | NOT_MET |
| Q43 | 1.184 | 1.107 | 2.030x / 3.699x | 1.960x / 4.023x | NOT_MET |

### tpch

| Query | GPU ms | Hybrid ms | GPU vs Python / DuckDB | Hybrid vs Python / DuckDB | Shared gate |
| --- | ---: | ---: | ---: | ---: | --- |
| Q1 | 301.928 | 298.899 | NA / 0.046x | NA / 0.046x | BASELINE_UNSUPPORTED |
| Q2 | 36.112 | 35.657 | NA / 0.187x | NA / 0.189x | BASELINE_UNSUPPORTED |
| Q3 | 68.573 | 70.728 | NA / 0.165x | NA / 0.166x | BASELINE_UNSUPPORTED |
| Q4 | 130.020 | 129.935 | NA / 0.100x | NA / 0.097x | BASELINE_UNSUPPORTED |
| Q5 | 55.788 | 53.465 | NA / 0.235x | NA / 0.239x | BASELINE_UNSUPPORTED |
| Q6 | 1.630 | 1.520 | NA / 1.952x | NA / 2.212x | BASELINE_UNSUPPORTED |
| Q7 | 75.119 | 73.881 | NA / 0.180x | NA / 0.192x | BASELINE_UNSUPPORTED |
| Q8 | 29.851 | 31.403 | NA / 0.429x | NA / 0.414x | BASELINE_UNSUPPORTED |
| Q9 | 88.769 | 86.750 | NA / 0.476x | NA / 0.477x | BASELINE_UNSUPPORTED |
| Q10 | 32.293 | 32.588 | NA / 0.875x | NA / 0.909x | BASELINE_UNSUPPORTED |
| Q11 | 36.528 | 36.668 | NA / 0.147x | NA / 0.152x | BASELINE_UNSUPPORTED |
| Q12 | 200.285 | 197.777 | NA / 0.050x | NA / 0.049x | BASELINE_UNSUPPORTED |
| Q13 | 219.132 | 219.233 | NA / 0.155x | NA / 0.156x | BASELINE_UNSUPPORTED |
| Q14 | 4.826 | 4.452 | NA / 2.105x | NA / 2.239x | BASELINE_UNSUPPORTED |
| Q15 | 68.246 | 67.890 | NA / 0.090x | NA / 0.090x | BASELINE_UNSUPPORTED |
| Q16 | 437.655 | 433.368 | NA / 0.043x | NA / 0.040x | BASELINE_UNSUPPORTED |
| Q17 | 31.089 | 31.399 | NA / 0.308x | NA / 0.291x | BASELINE_UNSUPPORTED |
| Q18 | 187.632 | 189.100 | NA / 0.179x | NA / 0.180x | BASELINE_UNSUPPORTED |
| Q19 | 438.345 | 431.977 | NA / 0.042x | NA / 0.042x | BASELINE_UNSUPPORTED |
| Q20 | 416.120 | 417.630 | NA / 0.029x | NA / 0.027x | BASELINE_UNSUPPORTED |
| Q21 | 1148.810 | 1161.030 | NA / 0.035x | NA / 0.035x | BASELINE_UNSUPPORTED |
| Q22 | 33.168 | 31.698 | NA / 0.425x | NA / 0.439x | BASELINE_UNSUPPORTED |

Machine-readable samples, ownership counters, oracle details, and binary hashes: [baseline JSON](2026-09-24-remote-baseline.json).

Reproduce with `test_workloads/TPCH/benchmark_native_vs_python.py --workload WORKLOAD --device cuda:0 --native-mode MODE --queries all --warmups 2 --runs 7 --acceptance --require-native --baseline-mode origin-main --origin-main-worktree PINNED_WORKTREE --results-json OUTPUT`. For ClickBench, add `--rows 1000000 --hits-csv SOURCE_1M_CSV`; for TPC-H add `--scale-factor 1`. Logs and the original command manifest are local ignored artifacts under `.duckdb-tmp/2026-09-24-refresh/`.
