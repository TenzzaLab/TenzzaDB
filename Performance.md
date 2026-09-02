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

The committed correctness artifacts are [TPC-H SF1 dual-mode support](docs/benchmarks/2026-09-01-tpch-sf1-dual-mode-native-support.json), [ClickBench 1M GPU support](docs/benchmarks/2026-08-31-clickbench-1m-tqex-gpu-support-matrix.json), [ClickBench 1M hybrid support](docs/benchmarks/2026-08-31-clickbench-1m-tqex-hybrid-support-matrix.json), and [ClickBench query verification](docs/benchmarks/clickbench-1m-verification.json). The refreshed timing sources are the local ignored files `.duckdb-tmp/2026-09-02-{tpch-sf1,clickbench-1m}-refresh-{gpu,hybrid}.json`; they must be copied to tracked dated artifacts before publication.

## TPC-H SF1: Q1-Q22

The native correctness checkpoint and refreshed timing run are 22/22 in both
modes, with zero native mismatches, zero fallback, and zero native physical
children. The pinned master tree has no canonical TPC-H SQL runner, so its
column remains unavailable. Q6 and Q14 exceed DuckDB by 2x in both native
modes; the other 20 queries remain below that partial gate.

| Query | TQEX GPU | TQEX hybrid | DuckDB CPU | Master Python | GPU speedups (master / DuckDB) | Hybrid speedups (master / DuckDB) | Native correctness | Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| Q1 | 322.134 ms | 323.182 ms | 13.570 ms | — | — / 0.042x | — / 0.043x | PASS; childless; 0 fallback | Below 2x DuckDB; master unavailable |
| Q2 | 36.393 ms | 35.749 ms | 6.371 ms | — | — / 0.175x | — / 0.191x | PASS; childless; 0 fallback | Below 2x DuckDB; master unavailable |
| Q3 | 57.293 ms | 61.858 ms | 12.002 ms | — | — / 0.209x | — / 0.186x | PASS; childless; 0 fallback | Below 2x DuckDB; master unavailable |
| Q4 | 109.212 ms | 122.828 ms | 13.460 ms | — | — / 0.123x | — / 0.105x | PASS; childless; 0 fallback | Below 2x DuckDB; master unavailable |
| Q5 | 48.587 ms | 48.200 ms | 12.821 ms | — | — / 0.264x | — / 0.272x | PASS; childless; 0 fallback | Below 2x DuckDB; master unavailable |
| Q6 | 1.692 ms | 1.677 ms | 3.495 ms | — | — / 2.065x | — / 2.034x | PASS; childless; 0 fallback | 2x DuckDB MET; master unavailable |
| Q7 | 65.122 ms | 63.501 ms | 14.899 ms | — | — / 0.229x | — / 0.197x | PASS; childless; 0 fallback | Below 2x DuckDB; master unavailable |
| Q8 | 27.336 ms | 26.634 ms | 12.123 ms | — | — / 0.443x | — / 0.485x | PASS; childless; 0 fallback | Below 2x DuckDB; master unavailable |
| Q9 | 75.928 ms | 73.754 ms | 42.275 ms | — | — / 0.557x | — / 0.594x | PASS; childless; 0 fallback | Below 2x DuckDB; master unavailable |
| Q10 | 27.002 ms | 28.090 ms | 30.877 ms | — | — / 1.144x | — / 1.085x | PASS; childless; 0 fallback | Below 2x DuckDB; master unavailable |
| Q11 | 38.510 ms | 35.193 ms | 5.527 ms | — | — / 0.144x | — / 0.158x | PASS; childless; 0 fallback | Below 2x DuckDB; master unavailable |
| Q12 | 200.626 ms | 189.122 ms | 10.850 ms | — | — / 0.054x | — / 0.053x | PASS; childless; 0 fallback | Below 2x DuckDB; master unavailable |
| Q13 | 221.084 ms | 216.402 ms | 34.726 ms | — | — / 0.157x | — / 0.162x | PASS; childless; 0 fallback | Below 2x DuckDB; master unavailable |
| Q14 | 4.472 ms | 4.716 ms | 10.877 ms | — | — / 2.432x | — / 2.111x | PASS; childless; 0 fallback | 2x DuckDB MET; master unavailable |
| Q15 | 69.310 ms | 67.179 ms | 6.213 ms | — | — / 0.090x | — / 0.098x | PASS; childless; 0 fallback | Below 2x DuckDB; master unavailable |
| Q16 | 386.441 ms | 379.191 ms | 18.661 ms | — | — / 0.048x | — / 0.047x | PASS; childless; 0 fallback | Below 2x DuckDB; master unavailable |
| Q17 | 27.972 ms | 27.041 ms | 10.278 ms | — | — / 0.367x | — / 0.332x | PASS; childless; 0 fallback | Below 2x DuckDB; master unavailable |
| Q18 | 161.668 ms | 158.423 ms | 34.174 ms | — | — / 0.211x | — / 0.213x | PASS; childless; 0 fallback | Below 2x DuckDB; master unavailable |
| Q19 | 407.681 ms | 427.033 ms | 19.401 ms | — | — / 0.048x | — / 0.049x | PASS; childless; 0 fallback | Below 2x DuckDB; master unavailable |
| Q20 | 359.986 ms | 367.620 ms | 11.593 ms | — | — / 0.032x | — / 0.033x | PASS; childless; 0 fallback | Below 2x DuckDB; master unavailable |
| Q21 | 969.661 ms | 958.996 ms | 42.110 ms | — | — / 0.043x | — / 0.043x | PASS; childless; 0 fallback | Below 2x DuckDB; master unavailable |
| Q22 | 27.640 ms | 28.157 ms | 13.409 ms | — | — / 0.485x | — / 0.511x | PASS; childless; 0 fallback | Below 2x DuckDB; master unavailable |

## ClickBench 1M: Q1-Q43

The table uses refreshed pure-GPU and hybrid runs against the pinned master-era
Python adapter and DuckDB CPU. Native correctness is PASS for all 43 queries
in both modes. Q6, Q31, and Q32 clear both 2x baselines in both modes; Q1 and
Q30 clear the master ratio only, while Q16, Q34, Q35, Q36, and Q37 clear the
DuckDB ratio only. The other queries remain below the strict gate, with
resident misses or mismatched legacy results kept explicit.

| Query | TQEX GPU | TQEX hybrid | DuckDB CPU | Master Python | GPU speedups (master / DuckDB) | Hybrid speedups (master / DuckDB) | Native correctness | Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| Q1 | 0.337 ms | 0.411 ms | 0.256 ms | 0.995 ms | 2.950x / 0.759x | 2.451x / 0.800x | PASS; childless; 0 fallback | Below 2x gate |
| Q2 | 0.683 ms | 0.620 ms | 0.492 ms | 1.071 ms | 1.568x / 0.720x | 1.755x / 0.718x | PASS; childless; 0 fallback | Resident replay; below gate |
| Q3 | 0.931 ms | 0.936 ms | 0.656 ms | 1.183 ms | 1.270x / 0.704x | 1.285x / 1.179x | PASS; childless; 0 fallback | Resident replay; below gate |
| Q4 | 0.663 ms | 0.669 ms | 0.664 ms | 0.918 ms | 1.384x / 1.002x | 1.414x / 1.212x | PASS; childless; 0 fallback | Resident replay; below gate |
| Q5 | 0.990 ms | 0.887 ms | 4.303 ms | 1.219 ms | 1.232x / 4.348x | 1.523x / 5.735x | PASS; childless; 0 fallback | DuckDB gate met; master gate below 2x |
| Q6 | 0.343 ms | 0.341 ms | 3.486 ms | 1.044 ms | 3.042x / 10.154x | 3.731x / 11.957x | PASS; childless; 0 fallback | PASS: 2x both baselines in both modes |
| Q7 | 0.679 ms | 0.731 ms | 0.421 ms | 1.339 ms‡ | — / 0.619x | — / 0.568x | PASS; childless; 0 fallback | Resident replay; master mismatch |
| Q8 | 1.547 ms | 1.456 ms | 0.618 ms | 1.557 ms | 1.007x / 0.400x | 1.031x / 0.431x | PASS; childless; 0 fallback | Faster than master; below 2x gate |
| Q9 | 2.225 ms | 2.659 ms | 4.854 ms | 2.045 ms | 0.919x / 2.182x | 0.703x / 1.731x | PASS; childless; 0 fallback | One-shot distinct; GPU DuckDB gate met; master gate below 2x |
| Q10 | 7.185 ms | 6.920 ms | 7.195 ms | 2.818 ms | 0.392x / 1.001x | 0.483x / 1.066x | PASS; childless; 0 fallback | Grouped resident replay; faster than DuckDB, master gate below 2x |
| Q11 | 17.166 ms | 17.889 ms | 2.126 ms | 2.626 ms | 0.153x / 0.124x | 0.216x / 0.118x | PASS; childless; 0 fallback | Dictionary-code grouping; below 2x gate |
| Q12 | 18.637 ms | 19.057 ms | 2.287 ms | 2.747 ms | 0.147x / 0.123x | 0.131x / 0.096x | PASS; childless; 0 fallback | Below 2x gate |
| Q13 | 3.152 ms | 2.794 ms | 2.421 ms | 2.192 ms | 0.696x / 0.768x | 0.838x / 1.040x | PASS; childless; 0 fallback | One-shot dictionary COUNT + resident ROWID replay; below gate |
| Q14 | 3.251 ms | 3.142 ms | 2.971 ms | 2.517 ms | 0.774x / 0.914x | 0.824x / 0.947x | PASS; childless; 0 fallback | Dense dictionary COUNT DISTINCT + resident replay; below gate |
| Q15 | 21.497 ms | 26.768 ms | 2.480 ms | 2.172 ms | 0.101x / 0.115x | 0.084x / 0.101x | PASS; childless; 0 fallback | Below 2x gate |
| Q16 | 1.579 ms | 1.617 ms | 3.902 ms | 1.621 ms | 1.027x / 2.471x | 0.983x / 2.356x | PASS; childless; 0 fallback | DuckDB 2x gate met in both modes; master gate below 2x |
| Q17 | 21.569 ms | 23.081 ms | 5.368 ms | 2.316 ms | 0.107x / 0.249x | 0.099x / 0.210x | PASS; childless; 0 fallback | Below 2x gate |
| Q18 | 22.887 ms | 24.857 ms | 5.204 ms | 2.314 ms | 0.101x / 0.227x | 0.080x / 0.256x | PASS; childless; 0 fallback | Below 2x gate |
| Q19 | 25.128 ms | 28.320 ms | 9.083 ms | 3.239 ms | 0.129x / 0.361x | 0.113x / 0.355x | PASS; childless; 0 fallback | Below 2x gate |
| Q20 | 3.105 ms | 3.596 ms | 0.328 ms | 0.938 ms | 0.302x / 0.106x | 0.269x / 0.090x | PASS; childless; 0 fallback | Below 2x gate |
| Q21 | 88.671 ms† | 89.903 ms | 7.490 ms | 30.635 ms | — / — | 0.345x / 0.078x | PASS; childless; 0 fallback | GPU resident miss; below gate |
| Q22 | 125.024 ms | 134.554 ms | 5.278 ms | 33.572 ms | 0.269x / 0.042x | 0.251x / 0.038x | PASS; childless; 0 fallback | Below 2x gate |
| Q23 | 299.178 ms | 279.216 ms | 6.022 ms | 44.942 ms | 0.150x / 0.020x | 0.161x / 0.024x | PASS; childless; 0 fallback | Below 2x gate |
| Q24 | 98.476 ms | 111.322 ms | 13.684 ms | 51.416 ms‡ | — / 0.139x | — / 0.129x | PASS; childless; 0 fallback | Bounded numeric Top-N; master mismatch; below gate |
| Q25 | 12.039 ms | 11.769 ms | 2.289 ms | 1.632 ms | 0.136x / 0.190x | 0.139x / 0.181x | PASS; childless; 0 fallback | Dictionary payload Top-N; below gate |
| Q26 | 7.189 ms | 6.441 ms | 1.173 ms | 1.505 ms | 0.209x / 0.163x | 0.244x / 0.176x | PASS; childless; 0 fallback | Dictionary key/payload Top-N; below gate |
| Q27 | 13.465 ms | 12.836 ms | 1.286 ms | 2.078 ms | 0.154x / 0.096x | 0.146x / 0.098x | PASS; childless; 0 fallback | Numeric + dictionary-key Top-N; below gate |
| Q28 | 8.958 ms | 9.155 ms | 8.869 ms | 9.516 ms | 1.062x / 0.990x | 1.053x / 0.861x | PASS; childless; 0 fallback | Category length LUT + resident replay; below gate |
| Q29 | 350.323 ms | 351.062 ms | 87.065 ms | 270.003 ms | 0.771x / 0.249x | 0.762x / 0.283x | PASS; childless; 0 fallback | Below 2x gate |
| Q30 | 5.680 ms | 5.360 ms | 3.734 ms | 12.313 ms | 2.168x / 0.657x | 2.368x / 0.733x | PASS; childless; 0 fallback | Below 2x gate |
| Q31 | 0.433 ms | 0.400 ms | 2.621 ms | 3.364 ms | 7.78x / 6.06x | 7.47x / 6.65x | PASS; childless; 0 fallback | PASS: CUDA Graph 2x both baselines in both modes |
| Q32 | 0.387 ms | 0.395 ms | 2.933 ms | 3.274 ms | 8.45x / 7.57x | 8.13x / 8.69x | PASS; childless; 0 fallback | PASS: CUDA Graph 2x both baselines in both modes |
| Q33 | 14.604 ms | 13.514 ms | 18.286 ms | 3.049 ms | 0.209x / 1.252x | 0.192x / 1.455x | PASS; childless; 0 fallback | Below 2x gate |
| Q34 | 2.903 ms | 2.741 ms | 14.242 ms | 1.633 ms | 0.563x / 4.906x | 0.641x / 5.877x | PASS; childless; 0 fallback | DuckDB 2x gate met in both modes; master gate below 2x |
| Q35 | 2.542 ms | 2.282 ms | 16.132 ms | 2.494 ms | 0.981x / 6.346x | 0.949x / 6.404x | PASS; childless; 0 fallback | Typed literal + dictionary COUNT one-shot; DuckDB gate met, master below 2x |
| Q36 | 2.210 ms | 2.171 ms | 4.582 ms | 3.022 ms | 1.368x / 2.074x | 1.615x / 2.214x | PASS; childless; 0 fallback | Determinant affine grouping; DuckDB gate met, master below 2x |
| Q37 | 3.373 ms | 3.286 ms | 12.389 ms | 2.752 ms | 0.816x / 3.673x | 0.784x / 3.877x | PASS; childless; 0 fallback | DuckDB 2x gate met in both modes; master gate below 2x |
| Q38 | 2.890 ms | 2.814 ms | 2.829 ms | 2.557 ms | 0.885x / 0.979x | 0.969x / 0.912x | PASS; childless; 0 fallback | One-shot dictionary COUNT; below gate |
| Q39 | 2.941 ms | 2.730 ms | 4.099 ms | 2.133 ms | 0.725x / 1.394x | 0.769x / 1.347x | PASS; childless; 0 fallback | One-shot dictionary COUNT with OFFSET; below gate |
| Q40 | 294.534 ms | 292.988 ms | 26.498 ms | 3.588 ms | 0.012x / 0.090x | 0.013x / 0.088x | PASS; childless; 0 fallback | Below 2x gate |
| Q41 | 20.699 ms | 21.868 ms | 2.199 ms | 3.461 ms‡ | — / 0.106x | — / 0.098x | PASS; childless; 0 fallback | Master mismatch; below gate |
| Q42 | 21.848 ms | 21.157 ms | 2.772 ms | 2.058 ms | 0.094x / 0.127x | 0.097x / 0.117x | PASS; childless; 0 fallback | Below 2x gate |
| Q43 | 18.230 ms | 17.302 ms | 4.444 ms | 2.788 ms‡ | — / 0.244x | — / 0.260x | PASS; childless; 0 fallback | Master mismatch; below gate |

The `†` GPU sample (Q21) reports non-zero native scan/append time under the
pure-GPU warm-residency contract. Q7, Q24, Q41, and Q43 retain a
numeric master sample only for diagnosis; their legacy oracle/tie validation
failed, so the master ratio is deliberately `—`. The refreshed reports are
local and ignored; the committed [native-vs-Python focus report](docs/benchmarks/clickbench-1m-native-vs-python.json) covers only historical Q2/Q3/Q5/Q21 samples and is not this gate.

## Focused optimization evidence

These rows are prepared-query or single-query A/B experiments. `off -> warm`
and `off -> required` compare two native policies; they are not comparisons to
DuckDB or master Python. A `MET` feature gate is not a workload acceptance
pass.

| Workload / scale | Query | Measurement | TQEX GPU | TQEX hybrid | DuckDB / master | Speedup or gate | Correctness / status |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| TPC-H SF1 | Q1 | Full refresh, 2 warmups + 3 timed runs | 322.134 ms | 323.182 ms | 13.570 ms / NA | 0.042x / 0.043x vs DuckDB; no master gate | Exact; childless; 0 fallback; priority |
| TPC-H SF1 | Q6 | Safe resident large-morsel path; mode not identified in JSON | — | — | 4.496 ms CPU | 2.377 / 4.496 = 1.891x | Exact dual-mode correctness; `NOT_MET` |
| TPC-H SF1 | Q4 | Persistent existence-probe tile | 141.700 ms | 155.500 ms | — | 4.90x vs prior 693.800 ms; no DuckDB gate | Exact dual-mode correctness; `NOT_MET` |
| TPC-H SF1 | Q10 | Representative grouping, warm stage-scan cache | 28.951 ms | 28.227 ms | 29.550 ms / 4.713 ms† | 1.021x / 1.047x vs DuckDB; 0.163x / 0.167x vs manual master† | Exact; `NOT_MET` |
| TPC-H SF1 | Q14 | Resident join/aggregate, GPU-only timing | 4.970 ms | — | 10.592 ms / NA (master `prefix` unsupported) | 2.131x vs DuckDB | Exact dual-mode support; focused only, overall `NOT_MET` |
| TPC-H SF1 | Q16 | Selected dense-id export | 381.271 ms | 366.345 ms | 16.501 ms / NA (master `CROSS_PRODUCT` unsupported) | 0.043x / 0.045x vs DuckDB | Exact; `NOT_MET` |
| ClickBench 1M | Q1 | Direct / prepared frontend floor | 0.300 / 0.169 ms | — | 0.270 / 0.143 ms DuckDB | Native has zero scan/append/compute; >3x master | Exact; master gate met; DuckDB 2x is not a backend-kernel target |
| ClickBench 1M | Q2-Q7 | Generalized ungrouped resident replay; warm scan/append = 0 | 0.683 / 0.931 / 0.663 / 0.990 / 0.343 / 0.679 ms | 0.620 / 0.936 / 0.669 / 0.887 / 0.341 / 0.731 ms | — | 3.04x / 3.77x / 4.31x / 2.97x / 309.2x / 10.90x GPU vs prior | Exact; Q6 uses full-domain cardinality |
| ClickBench 1M | Q6 | Stable module dictionary identity + authoritative full-domain cardinality | 0.343 ms | 0.341 ms | 3.486 / 1.044 ms GPU DuckDB/master | 10.154x / 3.042x GPU; 11.957x / 3.731x hybrid | Exact; full dual-mode gate `MET` |
| ClickBench 1M | Q8 | Bounded virtual groups, off -> auto | 3.675 -> 3.033 ms | 3.010 -> 2.548 ms | — | 1.212x / 1.181x cache A/B | Exact; childless; 0 fallback; gate still `NOT_MET` |
| ClickBench 1M | Q8 | Resident replay + proven 0..255 histogram + ordered export | 1.547 ms | 1.456 ms | 0.618 / 1.557 ms GPU DuckDB/master | 1.007x / 0.400x GPU; 1.031x / 0.431x hybrid | Exact; faster than master; 2x gate `NOT_MET` |
| ClickBench 1M | Q9 | Resident one-shot grouped distinct + count-order Top-N | 2.225 ms | 2.659 ms | 4.854 / 2.045 ms GPU DuckDB/master | 3.54x / 3.30x vs prior native | Exact; GPU DuckDB 2x met; master gate `NOT_MET` |
| ClickBench 1M | Q10 | General grouped resident replay | 7.185 ms | 6.920 ms | 7.195 / 2.818 ms GPU DuckDB/master | 2.24x / 2.35x vs prior native | Exact; faster than DuckDB; master gate `NOT_MET` |
| ClickBench 1M | Q11 | Authoritative dictionary bitmap + code-to-dense LUT | 17.166 ms | 17.889 ms | 2.126 / 2.626 ms GPU DuckDB/master | 1.20x / 1.26x vs prior native GPU/hybrid | Exact; childless; 0 fallback; gate `NOT_MET` |
| ClickBench 1M | Q13 | Dictionary COUNT one-shot + resident ROWID replay | 3.152 ms | 2.794 ms | 2.421 / 2.192 ms GPU DuckDB/master | 7.13x / 7.18x vs prior native GPU/hybrid | Exact; childless; 0 fallback; gate `NOT_MET` |
| ClickBench 1M | Q14 | Dense dictionary COUNT DISTINCT + resident replay | 3.251 ms | 3.142 ms | 2.971 / 2.517 ms GPU DuckDB/master | 7.32x / 7.67x vs prior native GPU/hybrid | Exact; childless; 0 fallback; gate `NOT_MET` |
| ClickBench 1M | Q16 | Device-side bounded unique-count export | 1.579 ms | 1.617 ms | 3.902 / 1.621 ms GPU DuckDB/master | 4.239x / 4.040x vs prior native; 2.471x / 2.356x vs DuckDB | Exact; childless; 0 fallback; DuckDB gate `MET`, master gate `NOT_MET` |
| Native micro | Q12-like mixed key, 131,072 rows | Injective mixed numeric/dictionary packing | 2.650 ms CUDA | — | 3.820 ms generic CUDA | 1.441x CUDA; 1.286x CPU | Exact; physical auto-enable deferred |
| Native micro | Q13-like dictionary COUNT, 1M rows | Dense bincount + bounded packed-score Top-K | 1.018 ms CUDA | — | 2.528 ms persistent CUDA | 2.48x CUDA; 10.34x CPU | Exact; physical auto-enable deferred |
| Native micro | Q14-like dictionary COUNT DISTINCT, 1M rows | Dense-domain pair unique + bounded window | 1.598 ms CUDA | — | 1.706 ms generic CUDA | 1.067x CUDA; 1.289x CPU | Exact; physical auto-enable deferred |
| Native micro | Q26/Q27-like persistent dictionary Top-N, 200K rows | Per-slot numeric/dictionary resident window | 2.899 / 3.604 ms CUDA | — | 6.607 / 4.980 ms raw CUDA | 2.279x / 1.382x | Exact; backend wired, physical admission deferred |
| Native micro | Q28/Q29-like dictionary transforms, 1M rows | Category length / referer-domain LUT | 0.178 / 0.111 ms CUDA | — | 10.808 / 19.293 ms raw CUDA | 60.7x / 173.0x | Exact; backend/physical admission deferred |
| Native micro | Q31-like fused grouped Top-N, 1M rows | Fixed-shape eager / CUDA Graph replay | 0.234 / 0.201 ms CUDA | — | — | 1.160x graph vs fused eager | Exact; backend wired, physical admission deferred |
| Native micro | Q29-like dense dictionary grouped window, 1M rows | COUNT/AVG/MIN/HAVING selected window | 1.816 ms CUDA | — | 1.802 ms generic CUDA | 0.992x CUDA; 2.555x CPU | Exact foundation; CUDA auto disabled |
| Native micro | Q40-like dictionary CASE, 32K rows | Code-preserving CASE + selected decode | 0.103 ms CUDA | — | 0.248 ms raw CUDA | 2.413x CUDA; 11.63x CPU | Exact; backend/physical admission deferred |
| ClickBench 1M | Q24/Q25 | Bounded numeric Top-N physical path | 98.476 / 14.802 ms | — | prior 111.750 / 15.775 ms | 1.135x / 1.066x GPU | Exact; childless; 0 fallback; gates `NOT_MET` |
| ClickBench 1M | Q25-Q27 | Persistent per-slot dictionary Top-N | 12.039 / 7.189 / 13.465 ms | 11.769 / 6.441 / 12.836 ms | prior 14.802 / 24.537 / 79.941 ms GPU | 1.23x / 3.41x / 5.94x GPU; 1.22x / 3.37x / 6.41x hybrid | Exact; childless; 0 fallback; gates `NOT_MET` |
| ClickBench 1M | Q28 | Category length LUT + 2M resident replay | 8.958 ms | 9.155 ms | 8.869 / 9.516 ms GPU DuckDB/master | 10.49x / 11.17x vs prior native GPU/hybrid | Exact; childless; 0 fallback; gate `NOT_MET` |
| ClickBench 1M | Q31/Q32 | Warm dictionary code-only 2M morsel | 21.997 / 21.736 ms | 19.383 / 21.621 ms | prior warm path 219.329 / 196.722 ms GPU | 9.971x / 9.050x GPU; 10.684x / 9.498x hybrid | Exact; childless; 0 fallback; gates `NOT_MET` |
| ClickBench 1M | Q31/Q32 | Snapshot-safe grouped resident replay | 6.257 / 9.749 ms | 6.571 / 6.850 ms | prior code-only path 21.997 / 21.736 ms GPU | 3.516x / 2.229x GPU; 2.950x / 3.157x hybrid | Exact; childless; 0 fallback; gates `NOT_MET` |
| ClickBench 1M | Q31/Q32 | Qualified fused CUDA Graph replay | 0.433 / 0.387 ms | 0.400 / 0.395 ms | 3.364 / 3.274 ms GPU master; 2.621 / 2.933 ms DuckDB | 14.63x-16.41x vs eager; 6.06x-8.69x vs both baselines | Exact or validated tie window; childless; 0 fallback; full dual-mode gates `MET` |
| ClickBench 1M | Q34 | Dictionary COUNT one-shot + resident ROWID replay | 2.903 ms | 2.741 ms | 14.242 / 1.633 ms GPU DuckDB/master | 115.6x / 122.6x vs prior native GPU/hybrid; 4.906x / 5.877x vs DuckDB | Exact; childless; 0 fallback; DuckDB gate `MET`, master gate `NOT_MET` |
| ClickBench 1M | Q37-Q39 | Reused dictionary COUNT one-shot template | 3.373 / 2.890 / 2.941 ms | 3.286 / 2.814 / 2.730 ms | prior native 319.083 / 135.983 / 265.162 ms GPU | 94.6x / 47.1x / 90.2x vs prior native GPU | Exact or validated tie window; childless; 0 fallback; Q37 DuckDB gate `MET` |
| ClickBench 1M | Q35 | Eliminate redundant constant composite key | 77.768 ms | 77.440 ms | prior 235.484 / 216.262 ms | 3.028x / 2.793x GPU/hybrid | Exact; childless; 0 fallback; gate `NOT_MET` |
| ClickBench 1M | Q35 | Typed literal + dictionary COUNT one-shot | 2.542 ms | 2.282 ms | 16.132 / 2.494 ms GPU DuckDB/master | 30.6x / 33.9x vs prior native; 6.346x / 6.404x vs DuckDB | Exact; childless; 0 fallback; DuckDB gate `MET`, master gate `NOT_MET` |
| ClickBench 1M | Q36 | Determinant key reduction + affine selected outputs | 2.210 ms | 2.171 ms | 4.582 / 3.022 ms GPU DuckDB/master | 3.52x / 3.78x vs prior native; 2.074x / 2.214x vs DuckDB | Exact; childless; 0 fallback; DuckDB gate `MET`, master gate `NOT_MET` |
| ClickBench 1M | Q6 | VARCHAR distinct cache off -> warm | 105.547 -> 27.127 ms | 109.623 -> 25.906 ms | — | 3.891x / 4.232x cache A/B | Exact; feature gate `MET`, not workload gate |
| ClickBench 1M | Q10 | Grouped aggregate off -> required | 28.080 -> 20.775 ms | 21.513 -> 15.899 ms | — | 1.352x / 1.353x cache A/B | `exact_equal=true`; diagnostic A/B only |
| ClickBench 1M | Q11 | VARCHAR grouping cache off -> warm | 25.952 -> 15.561 ms | 28.683 -> 25.192 ms | — | 1.668x / 1.139x cache A/B | Exact native support; A/B only |
| ClickBench 1M | Q21 | VARCHAR predicate cache off -> warm | 89.321 -> 28.746 ms | 89.133 -> 27.864 ms | — | 3.107x / 3.199x cache A/B | Exact native support; A/B only |
| ClickBench 1M | Q23 | Grouped VARCHAR MIN cache off -> warm | 280.247 -> 215.589 ms | 277.215 -> 204.627 ms | — | 1.300x / 1.355x cache A/B | Exact; feature gate `NOT_MET` |
| ClickBench 1M | Q26 | Lexicographic Top-N cache off -> warm | 38.137 -> 15.489 ms | 22.291 -> 13.399 ms | — | 2.462x / 1.664x cache A/B | Exact; feature gate `MET`, not workload gate |
| ClickBench 1M | Q34 | VARCHAR grouping cache off -> warm | 352.215 -> 75.844 ms | 338.256 -> 76.714 ms | — | 4.644x / 4.409x cache A/B | Exact; feature gate `MET`, not workload gate |
| ClickBench 1M | Q35 | Composite VARCHAR grouping cache off -> warm | 220.837 -> 118.265 ms | 244.335 -> 122.901 ms | — | 1.867x / 1.988x cache A/B | Exact; feature gate `NOT_MET` |

The cache A/B source is [resident VARCHAR dictionary cache](docs/benchmarks/2026-09-02-resident-varchar-dictionary-cache.json). The TPC-H focused sources are [Q10 representative grouping](docs/benchmarks/2026-09-02-tpch-q10-representative-grouping.json), [Q14 resident performance](docs/benchmarks/2026-09-02-tpch-q14-resident-performance.json), and [Q16 selected export](docs/benchmarks/2026-09-02-tpch-q16-selected-composite-export.json). The shared Q4/Q23/Q26 launch reduction is [launch-sync optimization wave](docs/benchmarks/2026-09-02-launch-sync-optimization-wave.json).

The 2026-09-03 warm Q31 Nsight baseline records 410 kernel launches, 56 stream
synchronizations, and nine H2D copies totaling 25 MB. Grouped resident replay
reduces H2D to 240 bytes in three copies, while 406 launches and 50 stream
synchronizations remain. Data movement is no longer the main Q31 bottleneck;
fusion or CUDA Graph capture is next. The ignored local reports are
`.duckdb-tmp/2026-09-03-clickbench-q31-{warm-profile,resident-replay}.nsys-rep`.

An earlier Q1 Nsight profile's additional counters were 168.514 ms CUDA synchronization API,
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
