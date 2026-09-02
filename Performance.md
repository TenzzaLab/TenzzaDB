# Performance ledger

Updated 2026-09-02. This is an engineering ledger, not a release claim. A
speedup is reported only when the compared samples have the same SQL, data,
timing scope, and a passing correctness check.

## Acceptance definition and limits

The active gate is TPC-H SF1 (Q1-Q22) and ClickBench 1M (Q1-Q43). For every
query and each required mode (`tqex-gpu` and `tqex-hybrid`), acceptance needs:

- exact results (or the verifier's documented bounded tie-window match), a
  childless native plan, and zero DuckDB fallback;
- warm, whole-query medians for native TQEX, the pinned master-era Python
  adapter (`origin/main` `2fffdf55aca706b506e179a08e465dca895da50d`), and an
  independently timed DuckDB CPU connection; and
- baseline time / native time >= 2.0x against both baselines for every query.

The runs use an RTX 4090 (24,564 MiB), PyTorch 2.11.0+cu130, DuckDB 1.3.0,
read-only data, at most 8 CPU threads, and a 6 GB DuckDB memory limit. Timed
regions include SQL preparation, resident lookup/reuse, execution, and Python
tuple materialization; one-time storage/connection construction and warm-up
admission are excluded. `—` means that no valid sample exists. `†` means the
native number is retained for diagnosis but the report rejected it as a
speedup (for example, a pure-GPU residency miss). `‡` means the baseline had a
schema/tie/value mismatch and must not be used for a speedup.

The committed correctness artifacts are [TPC-H SF1 dual-mode support](docs/benchmarks/2026-09-01-tpch-sf1-dual-mode-native-support.json), [ClickBench 1M GPU support](docs/benchmarks/2026-08-31-clickbench-1m-tqex-gpu-support-matrix.json), [ClickBench 1M hybrid support](docs/benchmarks/2026-08-31-clickbench-1m-tqex-hybrid-support-matrix.json), and [ClickBench query verification](docs/benchmarks/clickbench-1m-verification.json). The complete ClickBench GPU timing snapshot below is from the local ignored file `.duckdb-tmp/clickbench-1m-origin-main-formal-gpu.json`; it should be copied to a tracked dated artifact before publication. No equivalent full hybrid timing file or full SF1 timing file is present yet.

## TPC-H SF1: Q1-Q22

The native correctness checkpoint is 22/22 in both modes, with zero mismatches,
zero fallback, and zero native physical children. Performance acceptance is
`NOT_MEASURED`; therefore the table intentionally does not turn correctness
into a performance claim. Q1 now has one current synchronized GPU profile and
an independent DuckDB diagnostic sample, but its hybrid/master pair and full
acceptance repetition are still missing.

| Query | TQEX GPU | TQEX hybrid | DuckDB CPU | Master Python | GPU speedups (master / DuckDB) | Hybrid speedups (master / DuckDB) | Native correctness | Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| Q1 | 366.821 ms | — | 13.860 ms | — | — / 0.038x | — | PASS; childless; 0 fallback | Diagnostic profile only; master/hybrid missing (priority) |
| Q2 | — | — | — | — | — | — | PASS; childless; 0 fallback | TIMING NOT MEASURED |
| Q3 | — | — | — | — | — | — | PASS; childless; 0 fallback | TIMING NOT MEASURED |
| Q4 | — | — | — | — | — | — | PASS; childless; 0 fallback | TIMING NOT MEASURED |
| Q5 | — | — | — | — | — | — | PASS; childless; 0 fallback | TIMING NOT MEASURED |
| Q6 | — | — | — | — | — | — | PASS; childless; 0 fallback | TIMING NOT MEASURED; focused result below |
| Q7 | — | — | — | — | — | — | PASS; childless; 0 fallback | TIMING NOT MEASURED |
| Q8 | — | — | — | — | — | — | PASS; childless; 0 fallback | TIMING NOT MEASURED |
| Q9 | — | — | — | — | — | — | PASS; childless; 0 fallback | TIMING NOT MEASURED |
| Q10 | — | — | — | — | — | — | PASS; childless; 0 fallback | TIMING NOT MEASURED; focused result below |
| Q11 | — | — | — | — | — | — | PASS; childless; 0 fallback | TIMING NOT MEASURED |
| Q12 | — | — | — | — | — | — | PASS; childless; 0 fallback | TIMING NOT MEASURED |
| Q13 | — | — | — | — | — | — | PASS; childless; 0 fallback | TIMING NOT MEASURED |
| Q14 | — | — | — | — | — | — | PASS; childless; 0 fallback | TIMING NOT MEASURED; focused result below |
| Q15 | — | — | — | — | — | — | PASS; childless; 0 fallback | TIMING NOT MEASURED |
| Q16 | — | — | — | — | — | — | PASS; childless; 0 fallback | TIMING NOT MEASURED; focused result below |
| Q17 | — | — | — | — | — | — | PASS; childless; 0 fallback | TIMING NOT MEASURED |
| Q18 | — | — | — | — | — | — | PASS; childless; 0 fallback | TIMING NOT MEASURED |
| Q19 | — | — | — | — | — | — | PASS; childless; 0 fallback | TIMING NOT MEASURED |
| Q20 | — | — | — | — | — | — | PASS; childless; 0 fallback | TIMING NOT MEASURED |
| Q21 | — | — | — | — | — | — | PASS; childless; 0 fallback | TIMING NOT MEASURED |
| Q22 | — | — | — | — | — | — | PASS; childless; 0 fallback | TIMING NOT MEASURED |

## ClickBench 1M: Q1-Q43

The table uses the completed local pure-GPU comparison against the pinned
master-era Python adapter and DuckDB CPU. Native correctness is PASS for all
43 queries in the committed support matrix. Hybrid timings are not available,
so hybrid speedups remain `—`. The report's per-query performance gate is not
met: Q1 and Q30 clear the master ratio only, no query clears both ratios, and
resident misses/mismatched legacy results are called out explicitly.

| Query | TQEX GPU | TQEX hybrid | DuckDB CPU | Master Python | GPU speedups (master / DuckDB) | Hybrid speedups (master / DuckDB) | Native correctness | Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| Q1 | 0.333 ms | — | 0.260 ms | 1.008 ms | 3.030x / 0.782x | — | PASS | FAIL: below 2x against DuckDB; optimizer-folded count |
| Q2 | 2.068 ms† | — | 0.456 ms | 1.101 ms | — | — | PASS | FAIL: native timing invalid; resident miss |
| Q3 | 5.438 ms† | — | 0.812 ms | 1.218 ms | — | — | PASS | FAIL: native timing invalid; resident miss |
| Q4 | 2.576 ms† | — | 0.669 ms | 1.024 ms | — | — | PASS | FAIL: native timing invalid; resident miss |
| Q5 | 3.116 ms† | — | 3.934 ms | 1.232 ms | — | — | PASS | FAIL: native timing invalid; resident miss |
| Q6 | 123.725 ms† | — | 3.794 ms | 1.090 ms | — | — | PASS | FAIL: native timing invalid; resident miss |
| Q7 | 8.969 ms† | — | 0.473 ms | 1.253 ms‡ | — | — | PASS | FAIL: native timing invalid; legacy value mismatch |
| Q8 | 2.822 ms | — | 0.672 ms | 1.505 ms | 0.533x / 0.238x | — | PASS | FAIL: below 2x |
| Q9 | 7.761 ms | — | 4.654 ms | 2.105 ms | 0.271x / 0.600x | — | PASS | FAIL: below 2x |
| Q10 | 18.746 ms | — | 9.568 ms | 2.594 ms | 0.138x / 0.510x | — | PASS | FAIL: below 2x |
| Q11 | 24.282 ms | — | 2.302 ms | 2.379 ms | 0.098x / 0.095x | — | PASS | FAIL: below 2x |
| Q12 | 31.332 ms | — | 2.494 ms | 2.503 ms | 0.080x / 0.080x | — | PASS | FAIL: below 2x |
| Q13 | 25.442 ms | — | 2.437 ms | 1.925 ms | 0.076x / 0.096x | — | PASS | FAIL: below 2x |
| Q14 | 27.343 ms | — | 3.415 ms | 2.456 ms | 0.090x / 0.125x | — | PASS | FAIL: below 2x |
| Q15 | 21.697 ms | — | 2.690 ms | 2.429 ms | 0.112x / 0.124x | — | PASS | FAIL: below 2x |
| Q16 | 8.143 ms | — | 4.462 ms | 1.546 ms | 0.190x / 0.548x | — | PASS | FAIL: below 2x |
| Q17 | 21.692 ms | — | 6.250 ms | 3.569 ms | 0.165x / 0.288x | — | PASS | FAIL: below 2x |
| Q18 | 23.477 ms | — | 6.257 ms | 2.190 ms | 0.093x / 0.267x | — | PASS | FAIL: below 2x |
| Q19 | 30.191 ms | — | 9.925 ms | 3.114 ms | 0.103x / 0.329x | — | PASS | FAIL: below 2x |
| Q20 | 3.788 ms | — | 0.334 ms | 0.920 ms | 0.243x / 0.088x | — | PASS | FAIL: below 2x |
| Q21 | 89.220 ms† | — | 8.507 ms | 39.091 ms | — | — | PASS | FAIL: native timing invalid; resident miss |
| Q22 | 122.309 ms | — | 5.834 ms | 40.919 ms | 0.335x / 0.048x | — | PASS | FAIL: below 2x |
| Q23 | 290.442 ms | — | 7.206 ms | 55.939 ms | 0.193x / 0.025x | — | PASS | FAIL: below 2x |
| Q24 | 118.097 ms | — | 13.547 ms | 61.820 ms‡ | — / 0.115x | — | PASS | FAIL: legacy tie-validation mismatch |
| Q25 | 15.636 ms | — | 2.310 ms | 2.574 ms | 0.165x / 0.148x | — | PASS | FAIL: below 2x |
| Q26 | 21.421 ms | — | 1.193 ms | 1.865 ms | 0.087x / 0.056x | — | PASS | FAIL: below 2x |
| Q27 | 88.114 ms | — | 1.402 ms | 1.957 ms | 0.022x / 0.016x | — | PASS | FAIL: below 2x |
| Q28 | 111.011 ms | — | 7.586 ms | 10.704 ms | 0.096x / 0.068x | — | PASS | FAIL: below 2x |
| Q29 | 391.723 ms | — | 78.509 ms | 322.792 ms | 0.824x / 0.200x | — | PASS | FAIL: below 2x |
| Q30 | 5.478 ms | — | 3.617 ms | 11.997 ms | 2.190x / 0.660x | — | PASS | FAIL: below 2x against DuckDB |
| Q31 | 215.943 ms | — | 2.575 ms | 3.368 ms | 0.016x / 0.012x | — | PASS | FAIL: below 2x |
| Q32 | 201.791 ms | — | 3.731 ms | 4.640 ms | 0.023x / 0.018x | — | PASS | FAIL: below 2x |
| Q33 | 16.427 ms | — | 18.764 ms | 3.348 ms | 0.204x / 1.142x | — | PASS | FAIL: below 2x |
| Q34 | 369.928 ms | — | 16.346 ms | 1.760 ms | 0.005x / 0.044x | — | PASS | FAIL: below 2x |
| Q35 | 235.484 ms | — | 15.159 ms | 2.288 ms | 0.010x / 0.064x | — | PASS | FAIL: below 2x |
| Q36 | 7.520 ms | — | 5.658 ms | 3.784 ms | 0.503x / 0.752x | — | PASS | FAIL: below 2x |
| Q37 | 332.472 ms | — | 13.572 ms | 2.466 ms | 0.007x / 0.041x | — | PASS | FAIL: below 2x |
| Q38 | 140.563 ms | — | 2.905 ms | 3.609 ms | 0.026x / 0.021x | — | PASS | FAIL: below 2x |
| Q39 | 294.353 ms | — | 4.075 ms | 2.289 ms | 0.008x / 0.014x | — | PASS | FAIL: below 2x |
| Q40 | 323.673 ms | — | 27.140 ms | 4.511 ms | 0.014x / 0.084x | — | PASS | FAIL: below 2x |
| Q41 | 21.021 ms | — | 2.169 ms | 3.423 ms‡ | — / 0.103x | — | PASS | FAIL: legacy tie-validation mismatch |
| Q42 | 21.960 ms | — | 2.898 ms | 2.181 ms | 0.099x / 0.132x | — | PASS | FAIL: below 2x |
| Q43 | 17.525 ms | — | 4.332 ms | 2.779 ms‡ | — / 0.247x | — | PASS | FAIL: legacy value mismatch |

The `†` samples (Q2-Q7 and Q21) report non-zero native scan/append time under
the pure-GPU warm-residency contract. Q7, Q24, Q41, and Q43 retain a numeric
master sample only for diagnosis; their legacy oracle/tie validation failed,
so the master ratio is deliberately `—`. The source report is local and
ignored; the committed [native-vs-Python focus report](docs/benchmarks/clickbench-1m-native-vs-python.json) covers only historical Q2/Q3/Q5/Q21 samples and is not this gate.

## Focused optimization evidence

These rows are prepared-query or single-query A/B experiments. `off -> warm`
and `off -> required` compare two native policies; they are not comparisons to
DuckDB or master Python. A `MET` feature gate is not a workload acceptance
pass.

| Workload / scale | Query | Measurement | TQEX GPU | TQEX hybrid | DuckDB / master | Speedup or gate | Correctness / status |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| TPC-H SF1 | Q1 | One synchronized current GPU profile; 8,507 launches | 366.821 ms | — | 13.860 ms / — | 0.038x vs DuckDB; no master gate | Exact; childless; 0 fallback; diagnostic only (priority) |
| TPC-H SF1 | Q6 | Safe resident large-morsel path; mode not identified in JSON | — | — | 4.496 ms CPU | 2.377 / 4.496 = 1.891x | Exact dual-mode correctness; `NOT_MET` |
| TPC-H SF1 | Q4 | Persistent existence-probe tile | 141.700 ms | 155.500 ms | — | 4.90x vs prior 693.800 ms; no DuckDB gate | Exact dual-mode correctness; `NOT_MET` |
| TPC-H SF1 | Q10 | Representative grouping, warm stage-scan cache | 28.951 ms | 28.227 ms | 29.550 ms / 4.713 ms† | 1.021x / 1.047x vs DuckDB; 0.163x / 0.167x vs manual master† | Exact; `NOT_MET` |
| TPC-H SF1 | Q14 | Resident join/aggregate, GPU-only timing | 4.970 ms | — | 10.592 ms / NA (master `prefix` unsupported) | 2.131x vs DuckDB | Exact dual-mode support; focused only, overall `NOT_MET` |
| TPC-H SF1 | Q16 | Selected dense-id export | 381.271 ms | 366.345 ms | 16.501 ms / NA (master `CROSS_PRODUCT` unsupported) | 0.043x / 0.045x vs DuckDB | Exact; `NOT_MET` |
| ClickBench 1M | Q6 | VARCHAR distinct cache off -> warm | 105.547 -> 27.127 ms | 109.623 -> 25.906 ms | — | 3.891x / 4.232x cache A/B | Exact; feature gate `MET`, not workload gate |
| ClickBench 1M | Q10 | Grouped aggregate off -> required | 28.080 -> 20.775 ms | 21.513 -> 15.899 ms | — | 1.352x / 1.353x cache A/B | `exact_equal=true`; diagnostic A/B only |
| ClickBench 1M | Q11 | VARCHAR grouping cache off -> warm | 25.952 -> 15.561 ms | 28.683 -> 25.192 ms | — | 1.668x / 1.139x cache A/B | Exact native support; A/B only |
| ClickBench 1M | Q21 | VARCHAR predicate cache off -> warm | 89.321 -> 28.746 ms | 89.133 -> 27.864 ms | — | 3.107x / 3.199x cache A/B | Exact native support; A/B only |
| ClickBench 1M | Q23 | Grouped VARCHAR MIN cache off -> warm | 280.247 -> 215.589 ms | 277.215 -> 204.627 ms | — | 1.300x / 1.355x cache A/B | Exact; feature gate `NOT_MET` |
| ClickBench 1M | Q26 | Lexicographic Top-N cache off -> warm | 38.137 -> 15.489 ms | 22.291 -> 13.399 ms | — | 2.462x / 1.664x cache A/B | Exact; feature gate `MET`, not workload gate |
| ClickBench 1M | Q34 | VARCHAR grouping cache off -> warm | 352.215 -> 75.844 ms | 338.256 -> 76.714 ms | — | 4.644x / 4.409x cache A/B | Exact; feature gate `MET`, not workload gate |
| ClickBench 1M | Q35 | Composite VARCHAR grouping cache off -> warm | 220.837 -> 118.265 ms | 244.335 -> 122.901 ms | — | 1.867x / 1.988x cache A/B | Exact; feature gate `NOT_MET` |

The cache A/B source is [resident VARCHAR dictionary cache](docs/benchmarks/2026-09-02-resident-varchar-dictionary-cache.json). The TPC-H focused sources are [Q10 representative grouping](docs/benchmarks/2026-09-02-tpch-q10-representative-grouping.json), [Q14 resident performance](docs/benchmarks/2026-09-02-tpch-q14-resident-performance.json), and [Q16 selected export](docs/benchmarks/2026-09-02-tpch-q16-selected-composite-export.json). The shared Q4/Q23/Q26 launch reduction is [launch-sync optimization wave](docs/benchmarks/2026-09-02-launch-sync-optimization-wave.json).

The Q1 profile's additional counters were 168.514 ms CUDA synchronization API,
115.381 ms H2D API, and 1,008.205 MB H2D. The native profile is the local
`/tmp/tqex-q1-sf1-current.nsys-rep` capture (with
`/tmp/tqex-q1-sf1-current.sqlite`); the DuckDB sample is the local
`.duckdb-tmp/tpch-sf1-q1-cpu-diagnostic.json`. Both are diagnostic artifacts,
not the missing all-query gate report.

The local grouped-Q10 A/B records are `.duckdb-tmp/grouped-q10-{gpu,hybrid}-{auto,required}.json`; the local Q11/Q21 cache records are `.duckdb-tmp/string-lut-q{11,21}-tqex-{gpu,hybrid}.json`. They are ignored working-tree artifacts, so their values are included here with an explicit diagnostic scope rather than treated as durable release baselines.

Historical ClickBench native-vs-master development samples, retained for
context but not mixed with the current full report, were Q2 2.008 ms vs
45.189 ms (22.504x), Q3 3.360 ms vs 38.870 ms (11.568x), Q5 3.543 ms vs
23.942 ms (6.758x), and Q21 67.057 ms vs 253.513 ms (3.781x), all pure-GPU
development runs. The [source artifact](docs/benchmarks/clickbench-1m-native-vs-python.json)
labels these `development_regression_only` and has no symmetric DuckDB gate.

## Deferred large-scale diagnostics (non-acceptance)

These runs were already available, but SF10 and 10M are deferred until the
1M/SF1 performance wave is complete. They are bounded diagnostics, not gates;
none supplies a full-workload 2x claim.

### ClickBench 10M

The local diagnostic used 10,000,000 rows, one run, no master baseline, and
`tqex-gpu` only. `†` again denotes a residency miss.

| Query | TQEX GPU | TQEX hybrid | DuckDB CPU | GPU / DuckDB | Status |
| --- | ---: | ---: | ---: | ---: | --- |
| Q1 | 0.376 ms | — | 0.248 ms | 0.660x | Diagnostic only; sample completed |
| Q2 | 19.030 ms† | — | 0.929 ms | 0.049x | Resident miss; diagnostic only |
| Q3 | 53.258 ms† | — | 2.856 ms | 0.054x | Resident miss; diagnostic only |
| Q5 | 28.957 ms† | — | 31.940 ms | 1.103x | Resident miss; diagnostic only |
| Q6 | 1,398.114 ms† | — | 41.798 ms | 0.030x | Resident miss; diagnostic only |
| Q21 | 819.613 ms† | — | 48.688 ms | 0.059x | Resident miss; diagnostic only |
| Q30 | 30.383 ms | — | 5.250 ms | 0.173x | Diagnostic only; sample completed |

The committed [10M native support checkpoint](docs/benchmarks/clickbench-10m-native-support.json)
is a separate correctness slice: 11/11 tested queries pass in both modes with
zero fallback. It is not a 43-query performance result.

### TPC-H SF10

The local bounded diagnostic tested Q1, Q6, Q10, and Q14. The master worker
reported `ORIGIN_MAIN_HAS_NO_CANONICAL_TPCH_SQL_RUNNER` for all four, so no
master speedup is shown. Q10 and Q14 also failed native lowering in this
diagnostic and therefore have no native timing.

| Query | TQEX GPU | TQEX hybrid | DuckDB CPU (GPU / hybrid run) | Native / DuckDB | Status |
| --- | ---: | ---: | ---: | ---: | --- |
| Q1 | 2,209.881 ms | 2,240.274 ms | 112.213 / 114.154 ms | 0.051x / 0.051x | Master baseline unsupported; diagnostic only |
| Q6 | 7.985 ms | 8.066 ms | 25.859 / 25.370 ms | 3.239x / 3.145x | Master baseline unsupported; diagnostic only |
| Q10 | — | — | 199.525 / 176.444 ms | — | Native unsupported extra semantic filter; diagnostic only |
| Q14 | — | — | 60.724 / 54.530 ms | — | Native unsupported aggregate input; diagnostic only |

The older committed [SF10 Q6 native-vs-Python artifact](docs/benchmarks/tpch-sf10-q6-native-vs-python.json)
is a different focused snapshot: 12.985x GPU and 15.094x hybrid versus its
legacy Python samples. It is exact and childless but explicitly not full
TPC-H acceptance and should not be merged with the current bounded diagnostic.

### One-run smoke records

For completeness, `/tmp/tqex-clickbench-large-diagnostic-smoke.json` recorded
ClickBench 1M Q1 hybrid at 0.402 ms vs DuckDB 0.306 ms (0.762x), while
`/tmp/tqex-tpch-large-diagnostic-smoke.json` recorded TPC-H SF1 Q6 hybrid at
136.057 ms vs DuckDB 7.262 ms (0.053x). Both are one-run smoke records with no
master baseline; the latter includes non-zero scan/append work and is not
comparable to the focused warm-resident Q6 result. An earlier failed attempt is
logged in `/tmp/clickbench-1m-origin-main-formal-gpu.log`; it stopped before
timing because the origin/main worktree was missing.
