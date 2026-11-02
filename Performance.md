# Performance ledger

ClickBench and TPC-H baseline refreshed 2026-09-24.
This is an engineering ledger, not a release claim. A
speedup is reported only when the compared samples have the same SQL, data,
timing scope, and a passing correctness check.

## 2026-11-02 ClickBench full: amortized buffers, dictionary reuse, and raw-string ownership

The follow-up full `clickbench --queries all` run on the same ROCm host
(2 warmups / 3 samples, `tqex-gpu`, `cuda:0`) keeps **43/43 oracle-correct**,
childless execution, and zero fallback, and raises the DuckDB 2x passes from
9 to **12** (adds Q37/Q39 to Q3-Q7 and Q33-Q36). Focused full-run medians:

| Query | Before | After | Improvement | Change |
| --- | ---: | ---: | ---: | --- |
| Q2 / Q8 | 229 / 203 ms | 63 / 50 ms | 3.6x / 4.1x | Filtered host columns now grow geometrically instead of re-copying the whole prefix per 2048-row chunk. |
| Q11 / Q12 | 9.70 / 9.62 s | 0.46 / 0.39 s | 21x / 25x | The same amortized growth removes the quadratic validity copy on filtered string scans. |
| Q13 / Q14 / Q15 | 1.46 / 1.57 / 3.94 s | 0.53 / 0.60 / 0.38 s | 2.7x / 2.6x / 10.4x | Filtered scans may now acquire the warm full-domain SearchPhrase dictionary without publishing a partial domain. |
| Q25 / Q26 / Q27 | 0.96 / 0.76 / 4.37 s | 0.25 / 0.20 / 0.28 s | 3.8x / 3.8x / 15.4x | Warm dictionary reuse plus a Top-N row cap that allows one chunk of overshoot, and a leading-key bounded sort for two-key Top-N. |
| Q28 | 11.09 s | 6.54 s | 1.7x | Parallel scan remains, but raw URL bytes are deep-copied before hand-off; this fixes the prior `AVG(length(URL))` drift without serializing the query. |
| Q31 / Q32 | 3.35 / 3.20 s | 0.71 / 0.79 s | 4.7x / 4.1x | Integer-input AVG can use the parallel scan path; only floating inputs remain serial. |
| Q37 / Q39 | 0.31 / 0.087 s | 0.073 / 0.018 s | 4.3x / 4.8x | Filtered scans reuse the warm URL dictionary built by Q34. |

The full JSON and samples are
`docs/benchmarks/2026-11-02-clickbench-full-buffer-dictionary-reuse.json`.
[Report](docs/benchmarks/2026-11-02-clickbench-full-buffer-dictionary-reuse.md).

## 2026-11-02 ClickBench full string morsels, streaming Top-N, and URL dictionary

A full `clickbench --queries all` run on the ROCm host (2 warmups / 3 samples,
`tqex-gpu`, `cuda:0`) cuts the remaining string-heavy full-table bottlenecks
while keeping the independent DuckDB oracle, childless execution, and zero
fallback explicit. Focused 1-warmup / 1-run before/after results are:

| Query | Before | After | Improvement | Change |
| --- | ---: | ---: | ---: | --- |
| Q6 | 14.56 s | 1 ms | warm dictionary cardinality | String morsels now flush on UTF8 bytes instead of every 64K rows, and the warm full-domain `SearchPhrase` dictionary answers the distinct count directly. |
| Q17/Q18/Q19 | 11.62 / 11.81 / 10.79 s | 2.18 / 2.14 / 2.86 s | 3.8x-5.5x | Composite VARCHAR morsels use the 8M-row target while the 64 MiB string-byte guard remains the real bound. |
| Q27 | 5.35 s | 4.39 s | 1.2x | Persistent two-key row Top-N streams bounded updates instead of falling back to the bounded sort at full scale. |
| Q28 | 16.72 s | 11.09 s | 1.5x | 2M-row string morsels; grouped floating AVG stays serial for tie-order stability. |
| Q34/Q35 | 40.18 / 38.24 s | 10.42 / 6.75 s | 3.9x / 5.7x | Full-scale URL dictionary (40 GiB reservation, 8.3 GB final payload) and dictionary-coded grouping. |

The full-scale runner now raises the optional VARCHAR dictionary reservation
and resident-cache ledger at 10M rows and above; smaller 1M/SF1 runs keep their
bounded defaults. The full 43-query run reaches **9 DuckDB 2x passes** (Q3, Q4,
Q5, Q6, Q7, Q33, Q34, Q35, Q36) with **43/43 oracle-correct**, childless
execution and zero fallback. The full JSON and per-query samples are
`docs/benchmarks/2026-11-02-clickbench-full-string-morsel-dictionary.json`.
[Report](docs/benchmarks/2026-11-02-clickbench-full-string-morsel-dictionary.md).

## 2026-10-29 TPC-H resident replay

A full `tpch --queries all` run on the ROCm host (2 warmups / 3 samples,
`tqex-gpu`, `cuda:0`) keeps all 22 queries exact, childless, and zero-fallback
while cutting total native time from 3.42 s to 2.43 s. Three queries that
previously rescanned or rebuilt their inputs on every warm sample now replay
resident state:

| Query | Before | After | Native improvement | Change |
| --- | ---: | ---: | ---: | --- |
| Q1 | 440.3 ms | 115.6 ms | 3.8x | Raw multi-morsel VARCHAR composite grouping and derived expressions are admitted to the grouped resident cache. |
| Q12 | 234.7 ms | 34.6 ms | 6.8x | An inner-join stage graph with a rescan-only single-hash shape now uses the chained executor when its stage scan cache is resident. |
| Q19 | 558.3 ms | 45.0 ms | 12.4x | The persistent joined-result cache is generalized from the Q14-only shape to any bounded persistent decimal aggregate. |

The TPC-H DuckDB 2x gate remains unmet outside Q6, Q10, and Q14; unaffected
queries moved only within run-to-run drift. A matching ClickBench 1M run keeps
43/43 oracle-correct with 24 DuckDB 2x passes and no fallback.

## 2026-10-29 ClickBench full filter pushdown and parallel scan

A targeted full-scale run of 26 slow ClickBench queries keeps all of them
oracle-correct, childless, and zero-fallback while cutting native time by
2x-136x on 20 of them. Pushed predicates now stay on the DuckDB table scan
(pruning row groups before TQEX materializes columns), filter-only VARCHAR
payloads are skipped, and commutative aggregates fan the scan out over up to
eight DuckDB local states. Pushdown starts at 10M rows so 1M and SF1 keep the
resident replay path. Floating-point aggregates and unfiltered VARCHAR group
keys remain serial because their accumulation/discovery order is not
commutative. Q6, Q17-Q19, Q28, Q34/Q35, and the multi-key Q27 top-N remain the
largest gaps.
[Report and samples](docs/benchmarks/2026-10-29-clickbench-full-pushdown-parallel-scan.md).

## 2026-09-24 refresh and ClickBench optimization

The [remote baseline](docs/benchmarks/2026-09-24-remote-baseline.md) measures
commit `2ff0a79` on RTX 4090: ClickBench 1M 43/43 and TPC-H SF1 22/22 are
native-correct in both modes, childless, and zero-fallback. ClickBench has
24 shared double-2x passes in that snapshot. TPC-H's pinned Python baseline
is unsupported; most native TPC-H timings remain slower than DuckDB.

The subsequent [prepared CASE COUNT change](docs/benchmarks/2026-09-24-clickbench-case-count.md)
wires existing dictionary owners into the generic prepared group-index path.
The final all-43 alternating A/B measures Q40 improvements of 1.448x GPU and
1.480x hybrid. All queries pass both variants' oracle and ownership checks.

The separate post-change dual-baseline matrix records 23 GPU and 17 hybrid
passes, with 17 shared passes. Q40 is 1.402/1.888 ms (GPU/hybrid), reaching
2.817x/1.858x versus Python and 19.852x/14.008x versus DuckDB. Its hybrid
Python gate and the full-workload goal remain unmet. Baseline and unaffected
query timings also shifted; do not interpret the independent 24-to-17 pass
count change as a controlled implementation comparison or combine their best
query rows. The report retains paired controls and all raw samples.

## Historical 2026-09-09 checkpoint

Latest full-workload refresh: [prepared AVG/default-prefix matrix with cache/Graph evidence](docs/benchmarks/2026-09-09-avg-prefix-full-matrix.json),
2 warmups / 7 samples, 43/43 correct, childless and zero-fallback in each mode.
Fifteen queries pass both baselines in both modes: Q6, Q9, Q10, Q21, Q22,
Q23, Q24, Q25, Q28, Q29, Q31, Q32, Q33, Q35, Q37.
Compared with the preceding fourteen-query checkpoint, Q9/Q24/Q25/Q28 qualify,
while Q17/Q34/Q38 do not reproduce their shared gates. Q25 and Q28 now confirm
their focused gains in the full workload. Q28 reaches Python/DuckDB ratios
12.844x/8.753x (GPU) and 10.028x/7.406x (hybrid).
Earlier focused and full samples are preserved, not substituted for this matrix;
28 queries still miss at least one required gate.
No timed sample reports a known allocated input-cache miss. The full 2x
objective remains unmet. Optimization priority
is now the queries slower than the fixed Python baseline, first reaching Python
2x before continuing toward the unchanged DuckDB gate. Current leading gaps
include Q7, Q3, Q40, Q20, Q19 and Q42 in that full matrix; master-era Python source is the algorithm and
input-reuse reference, not a license to change timing scope or cache results.

Newer [isolated AVG/prefix focused evidence](docs/benchmarks/2026-09-09-avg-prefix-isolated-sql.json)
qualifies Q25 and Q28 in both modes, with two warmups and seven complete-SQL samples.
Q28 reaches Python/DuckDB ratios 9.636x/8.167x (GPU), 7.127x/6.824x (hybrid);
Q25 reaches 2.515x/2.478x and 2.350x/2.774x. All eight cases are correct,
childless and zero-fallback, but Q26/Q27 still lack a shared gate.
These focused runs explicitly enable the row-prefix strategy; the subsequent
default-configuration full matrix above confirms Q25/Q28 without that override.
The earlier admission A/B/formal reports are marked for remeasurement because
an unscheduled CPU probe could have overlapped. Only the subsequent isolated
reports support these focused figures.

[Producer-backed minute-key evidence](docs/benchmarks/2026-09-09-minute-key-sql.json)
subsequently qualifies Q19 in both modes: GPU Python3.667x/DuckDB9.517x and
hybrid3.105x/7.683x. The warm path reuses a proven full-input minute feature
and group index, while recomputing predicates and counts. Both modes are
oracle-correct, childless and zero-fallback. This focused pass awaits the next
full refresh and does not change the fifteen-query count above.

Newest [row Top-N / numeric-pair focused evidence](docs/benchmarks/2026-09-09-row-pair-sql.json)
uses the same 2 warmups / 7 complete-SQL samples. Q27 reaches Python 2x in
both modes (2.329x GPU, 2.416x hybrid), but DuckDB ratios are only 1.226x/1.359x.
Q26, Q41 and Q42 reach Python 2x in this GPU run but not in hybrid; retain
their samples as provisional, not shared passes. All eight query/mode results
are oracle-correct, childless and zero-fallback. None adds a shared double-2x
pass, and this focused run does not replace the full-workload matrix above.

The subsequent [prepared-count focused run](docs/benchmarks/2026-09-09-prepared-count-sql.json)
independently qualifies Q37 in both modes: GPU 1.255 ms (2.533x Python,
12.326x DuckDB), hybrid 1.380 ms (2.526x Python, 12.363x DuckDB).
All fourteen cases are oracle-correct, childless and zero-fallback. Q14/Q16
pass both baselines only in hybrid, so they are not shared passes. Q13, Q35,
Q38 and Q39 still miss at least one gate. These focused samples are historical;
the full-workload checkpoint above now supersedes their pass counts.

The [filter/literal focused run](docs/benchmarks/2026-09-09-filter-literal-sql.json)
also qualifies Q35 in both modes after general typed-literal projection support:
GPU 1.034 ms (2.808x Python, 18.084x DuckDB), hybrid 1.003 ms (2.556x Python,
16.457x DuckDB). All fourteen cases pass the oracle with zero fallback and
children. Q39/Q43 pass both gates only in GPU, not hybrid. These are focused
qualifications, not an all-query completion claim. The new full matrix confirms
Q35/Q37 and adds Q9/Q34 to the shared passes compared with the previous ten-query
checkpoint; 29 queries still fail at least one required gate.

The later [small-domain/range/CASE focused check](docs/benchmarks/2026-09-09-small-domain-range-case-sql.json)
adds no shared double-2x pass. Q8 improves to 0.805/1.324 ms (GPU/hybrid),
but Python ratios are 2.174x/1.651x and DuckDB ratios 0.886x/0.616x.
Q19/Q40 remain below Python 2x in both modes. All six cases pass correctness,
childless and zero-fallback checks. Separate [variant A/B evidence](docs/benchmarks/2026-09-09-range-and-case-ab.json)
and [Q19 latency attribution](docs/benchmarks/2026-09-09-q19-latency-attribution.json)
are diagnostics, not replacements for the full-matrix gate.

Newest [raw multi-key prepared COUNT focused evidence](docs/benchmarks/2026-09-09-prepared-multi-count-sql.json)
qualifies Q15, Q17 and Q42 in both modes. Q15 Python/DuckDB ratios are
2.649x/2.532x (GPU) and 3.079x/2.449x (hybrid); Q17 is 3.858x/7.164x and
4.128x/7.078x; Q42 is 2.643x/2.244x and 2.300x/2.059x. Q41 still misses the
GPU DuckDB gate (1.999x); it is not rounded into a pass. All eight cases pass
the oracle, childless and zero-fallback checks. Q15's first timed preparation
outlier remains included. These focused samples precede the new full refresh;
the full matrix above, not their union with earlier passes, defines current status.

[Cold-priming verification](docs/benchmarks/2026-09-09-multi-prewarm-sql.json)
retains Q15/Q17/Q42 shared focused passes without increasing the two warmups.
Q15's first timed sample falls to 3.37/1.70 ms (GPU/hybrid); all samples remain
included. Q41 now records DuckDB ratios 1.551x/1.860x and remains below the gate.

Second parallel batch, [focused evidence](docs/benchmarks/2026-09-09-parallel-batch2-focus.json):
Q33 now passes both baselines in both modes after admitting unfiltered numeric
groups to the existing general grouped Top-N Graph. GPU is 1.169 ms (3.034x
Python, 18.751x DuckDB); hybrid is 1.193 ms (2.919x, 16.997x). Q20's numeric
input replay cuts native time to 0.850/0.878 ms, but Python speedups remain
1.433x/1.300x. Q26/Q27 dictionary input replay also improves latency, but both
still miss Python 2x. These focused results do not replace a new full matrix.

Newer [v2/mirror focused qualification](docs/benchmarks/2026-09-09-v2-mirror-focus.json)
adds Q10 to the independently verified dual-mode passes: GPU 0.879 ms (3.495x
Python, 8.582x DuckDB), hybrid 1.122 ms (3.676x, 6.648x). Every timed Q10 sample
reports input-cache and Graph hits. Q18 remains below Python 2x (1.972x GPU,
1.704x hybrid); Q26/Q27 also remain below that gate despite reduced latency.

The formal runner now preserves aggregate-cache and CUDA Graph evidence in JSON.
A known aggregate cache allocation with any timed cache miss is rejected for
pure-GPU residency even when scan/append counters are zero. Zero bytes remain
unknown, not proof of a cache hit. Timing boundaries and baseline code are
unchanged; old records lacking these fields are not retroactively upgraded.

Latest checkpoint (2026-09-09): the bounded small-group ATen/CUDA Graph program
is SQL-wired for eligible resident grouped windows under `tqex_cuda_graph=auto`.
Its cache owns a measured-memory lease and a shape-bound program, not results;
over-capacity inputs use the existing general native window. Version 2 rejects
libraries without post-capture memory accounting. CPU/CUDA/Graph semantic tests,
dual-mode SQL replay/overflow/off-auto tests and the SQL boundary suite pass.

Focused 1M Q22 now passes both baselines in both modes: GPU 2.707 ms (2.249x
DuckDB, 13.327x Python), hybrid 2.260 ms (2.163x, 16.123x). Q23 remains below the
DuckDB gate: GPU 4.073 ms (1.662x), hybrid 3.170 ms (1.855x). These are warm
whole-SQL medians, 2 warmups / 7 samples, correct/childless/zero fallback.
This does not certify the full 43-query matrix. See
[focused evidence](docs/benchmarks/2026-09-09-small-grouped-window-sql.json) and
[design](docs/superpowers/specs/2026-09-09-grouped-window.md).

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

Updated 2026-09-09. **Overall gate: NOT_MET.** Both modes pass 43/43 native
correctness checks, with zero fallback and zero physical children. All 43
Python baselines per mode now validate: the pinned engine's DATE and minute
TIMESTAMP carriers are decoded by oracle column type before comparison.
The execution and measured materialization remain unchanged; invalid calendar
values fail, and native results never receive legacy wire normalization.

Five queries pass both 2x baselines in both modes: Q6, Q21, Q29, Q31, Q32.
Q36 passes only in the GPU run. The [dated matrix and all samples](docs/benchmarks/2026-09-09-clickbench-1m-lifecycle-matrix.json)
contains full sequential GPU/hybrid runs, with Q7/Q43 replaced by the latest
focused temporal-wire validation runs (identified per row). These are the
latest samples, not selections of the fastest runs. Each query uses two
warmups and five timed runs; ratios use each mode's own measured baselines.

| Query | GPU ms | Hybrid ms | GPU speedups (Python / DuckDB) | Hybrid speedups (Python / DuckDB) | Both-mode gate |
| --- | ---: | ---: | ---: | ---: | --- |
| Q1 | 0.476 | 0.393 | 2.341x / 0.557x | 2.864x / 0.648x | Below 2x |
| Q2 | 0.651 | 0.869 | 1.729x / 0.683x | 2.187x / 0.515x | Below 2x |
| Q3 | 1.031 | 0.996 | 1.237x / 0.661x | 1.879x / 0.982x | Below 2x |
| Q4 | 0.814 | 0.761 | 1.353x / 1.021x | 1.476x / 0.814x | Below 2x |
| Q5 | 1.059 | 1.329 | 1.329x / 3.084x | 1.260x / 2.460x | Below 2x |
| Q6 | 0.423 | 0.397 | 3.400x / 11.794x | 3.709x / 9.682x | PASS |
| Q7 | 0.685 | 0.816 | 1.526x / 0.727x | 1.469x / 0.560x | Below 2x |
| Q8 | 2.365 | 2.389 | 1.155x / 0.283x | 0.876x / 0.261x | Below 2x |
| Q9 | 3.640 | 3.408 | 0.686x / 1.283x | 0.724x / 1.304x | Below 2x |
| Q10 | 9.507 | 10.260 | 0.377x / 0.796x | 0.300x / 0.730x | Below 2x |
| Q11 | 3.828 | 6.003 | 0.822x / 0.438x | 0.501x / 0.264x | Below 2x |
| Q12 | 14.940 | 16.365 | 0.183x / 0.124x | 0.222x / 0.125x | Below 2x |
| Q13 | 3.545 | 3.374 | 0.569x / 0.718x | 0.673x / 0.651x | Below 2x |
| Q14 | 4.227 | 6.473 | 0.597x / 0.783x | 0.423x / 0.513x | Below 2x |
| Q15 | 14.783 | 15.995 | 0.168x / 0.171x | 0.155x / 0.164x | Below 2x |
| Q16 | 2.594 | 2.478 | 0.626x / 1.413x | 0.631x / 1.479x | Below 2x |
| Q17 | 7.612 | 8.934 | 0.300x / 0.721x | 0.298x / 0.637x | Below 2x |
| Q18 | 26.406 | 27.035 | 0.080x / 0.196x | 0.087x / 0.200x | Below 2x |
| Q19 | 23.662 | 23.985 | 0.168x / 0.397x | 0.184x / 0.405x | Below 2x |
| Q20 | 4.660 | 3.572 | 0.203x / 0.066x | 0.290x / 0.087x | Below 2x |
| Q21 | 1.017 | 1.123 | 30.666x / 7.072x | 28.999x / 6.346x | PASS |
| Q22 | 5.951 | 5.841 | 5.774x / 0.831x | 6.046x / 0.819x | Below 2x |
| Q23 | 10.557 | 9.748 | 4.298x / 0.635x | 4.896x / 0.610x | Below 2x |
| Q24 | 8.011 | 7.907 | 6.961x / 1.739x | 7.334x / 1.786x | Below 2x |
| Q25 | 1.800 | 1.841 | 1.363x / 1.309x | 1.086x / 1.168x | Below 2x |
| Q26 | 7.714 | 8.205 | 0.327x / 0.155x | 0.245x / 0.148x | Below 2x |
| Q27 | 9.567 | 10.427 | 0.297x / 0.137x | 0.281x / 0.134x | Below 2x |
| Q28 | 10.891 | 10.585 | 0.958x / 0.851x | 1.000x / 0.739x | Below 2x |
| Q29 | 16.817 | 17.579 | 18.259x / 5.214x | 17.426x / 5.126x | PASS |
| Q30 | 5.960 | 7.096 | 2.513x / 0.696x | 1.845x / 0.512x | Below 2x |
| Q31 | 0.766 | 0.893 | 5.253x / 3.378x | 4.854x / 3.590x | PASS |
| Q32 | 0.904 | 0.943 | 5.069x / 3.765x | 4.648x / 3.407x | PASS |
| Q33 | 8.213 | 9.272 | 0.694x / 2.275x | 0.318x / 1.969x | Below 2x |
| Q34 | 2.806 | 3.012 | 0.890x / 5.206x | 0.573x / 5.384x | Below 2x |
| Q35 | 3.217 | 3.183 | 0.941x / 4.751x | 0.638x / 4.799x | Below 2x |
| Q36 | 1.916 | 2.505 | 2.324x / 2.881x | 1.256x / 1.884x | Below 2x |
| Q37 | 2.874 | 3.663 | 1.639x / 4.208x | 0.637x / 3.807x | Below 2x |
| Q38 | 3.769 | 3.477 | 1.078x / 1.024x | 0.673x / 0.698x | Below 2x |
| Q39 | 4.067 | 3.149 | 0.812x / 1.065x | 0.631x / 1.206x | Below 2x |
| Q40 | 8.014 | 8.911 | 0.679x / 3.395x | 0.683x / 3.396x | Below 2x |
| Q41 | 4.271 | 3.242 | 1.056x / 0.490x | 1.532x / 1.029x | Below 2x |
| Q42 | 3.139 | 2.529 | 0.803x / 0.852x | 0.890x / 1.064x | Below 2x |
| Q43 | 2.192 | 2.170 | 1.149x / 2.308x | 1.461x / 2.323x | Below 2x |

Current slowest unmet priorities are Q18, Q19, Q12 and Q15. Q29 remains
substantial but clears both baselines. The execution lifecycle now shares one
scan-initialization policy; a single ordered run avoids redundant final sorting.
Complete unfiltered authoritative dictionary counts no longer require rebuilding
an input batch cache after dictionary publication. These mechanisms use operator
properties and snapshot proofs, not query identifiers.

Validation for this slice: 59 scan/order/aggregate regressions; 73 SQL boundary
tests (1 skipped); 44 baseline/temporal tests (1 skipped). Earlier focused
native-before/after experiments remain below with their original scopes.

## Focused optimization evidence

### Bounded selected-string export, 2026-09-09

The [paired A/B and complete SQL samples](docs/benchmarks/2026-09-09-selected-string-export.json)
validate selected host indices before GPU gather, retain host validity rather
than transferring it back, and skip redundant device range reductions through
a producer-validated internal gather entry point. The gather checks its byte
limit before allocation; empty dictionaries support all-NULL selected output.
This processes bounded result indices, not input table rows on the CPU.

| Query | GPU ms | Hybrid ms | Current gate |
| --- | ---: | ---: | --- |
| Q13 | 3.348 | 2.478 | Below 2x |
| Q22 | 3.408 | 2.718 | Hybrid passes both; GPU still below DuckDB 2x |
| Q23 | 5.070 | 5.119 | Below DuckDB 2x |

All outputs validate, with zero fallback and no physical children. The 21-run
native A/B improves Q22/Q23 in both modes; its ratios are separate from the
seven-sample complete SQL gate above. Dictionary/transform CPU/CUDA tests pass,
the C++23 canary passes, and those test modules now run in `make -C native test`.

### Shared grouped window SQL integration, 2026-09-09

The [report with paired native A/B](docs/benchmarks/2026-09-09-shared-grouped-window.json)
uses one grouped window for mixed COUNT, MIN/MAX and DISTINCT, reusing grouping
and selection. Eligibility and execution are in `execution/grouped_window.cpp`;
the physical root coordinates the module. Old libraries and other shapes retain
their existing native execution. Output dictionary lineage and COUNT validity
are checked before materialization.

| Query | Full SQL GPU | Full SQL hybrid | Native A/B GPU / hybrid |
| --- | ---: | ---: | ---: |
| Q22 | 4.686 ms | 3.823 ms | 1.487x / 1.390x |
| Q23 | 7.095 ms | 5.106 ms | 1.682x / 1.656x |

The A/B used 21 alternating samples in isolated warm workers; full SQL timings
use two warmups and seven runs with both baselines. All results validate,
remain childless and report zero fallback. Neither query yet meets the strict
2x DuckDB gate. These focused rows supersede prior Q22/Q23 samples, not the
last full-workload acceptance status.

### Retained dictionary inputs, 2026-09-09

The [latest focused report](docs/benchmarks/2026-09-09-retained-dictionary-inputs.json)
retains immutable dictionary sidecars with grouped MIN input batches instead
of dropping and reattaching them on every warm execution. Dictionary lineage
is part of the input-cache key, owners stay pinned, and sidecar payload remains
covered by the existing conservative reservation. Selections, transforms and
aggregates are recomputed; results are not cached.

| Query | GPU ms | Hybrid ms |
| --- | ---: | ---: |
| Q22 | 4.975 | 5.901 |
| Q23 | 8.822 | 9.381 |
| Q29 | 15.487 | 17.144 |

All rows validate against both baselines, with zero fallback and no physical
children. Q22/Q23 still miss the DuckDB 2x gate; Q29 retains both-baseline passes.
These seven-sample runs supersede earlier focused timing rows for these queries;
they do not constitute a new full-workload acceptance pass.

### Multi-key COUNT(DISTINCT), 2026-09-09

The [Q12 report and width A/B evidence](docs/benchmarks/2026-09-09-multi-key-distinct-q12.json)
covers an additive native grouped DISTINCT capability. It shares typed key
sorting and selected-window export with COUNT, preserves zero-count groups
whose values are all NULL, and ignores NULL values during distinct counting.
SQL admission currently covers direct integer DISTINCT values with supported
multi-key inputs. Older native libraries retain their generic native path.

| Mode | Q12 native | DuckDB | Python | Speedup vs DuckDB / Python |
| --- | ---: | ---: | ---: | ---: |
| GPU | 4.650 ms | 2.072 ms | 3.370 ms | 0.446x / 0.725x |
| Hybrid | 3.771 ms | 1.733 ms | 2.647 ms | 0.460x / 0.702x |

Both modes validate, remain childless and report zero fallback. Q12 remains
below the strict 2x gate. Native timings improve substantially from the prior
full-matrix roughly 15/16 ms samples, but that historical comparison is not a
controlled A/B. The controlled width experiment improved Q12 in both modes;
narrow sorting is enabled only for DISTINCT because ordinary COUNT did not
improve consistently. Native suite: 356 run, 72 skipped; focused CPU/CUDA and
SQL tests: 6 passed; SQL boundaries: 73 passed, 1 skipped; C++23 canary passed.

### General multi-key COUNT, 2026-09-09

The [dated dual-mode report](docs/benchmarks/2026-09-09-general-multi-key-count.json)
records the existing native tensor COUNT primitive generalized beyond CASE
plans. Eligibility now lives in `planner/multi_key_count_shape.cpp` and uses
types, supported integer expression outputs, bounded windows and immutable
input admission. Unordered grouped LIMIT supports two to eight direct keys
and returns complete groups; it does not promise discovery order. Explicit
required grouped-update policy retains its requested implementation.

| Query | GPU ms | Hybrid ms |
| --- | ---: | ---: |
| Q15 | 3.883 | 4.318 |
| Q17 | 3.764 | 3.924 |
| Q18 | 3.276 | 3.981 |
| Q19 | 4.267 | 5.064 |
| Q40 | 7.328 | 7.496 |

All five queries validate against both oracles, remain childless, and report
zero fallback. Two warmups and seven samples were used. Prior full-matrix GPU
times for Q18/Q19 were approximately 26.4/23.7 ms; these historical comparisons are not
controlled A/B. None of these queries yet clears both 2x baselines in both
modes. Related grouped/expression regressions: 47 passed; SQL boundaries:
73 passed, 1 skipped. The full table above retains its earlier dated sample;
this focused report supersedes its five native timing rows.

### Ordered input residency and general late fetch, 2026-09-09

Q24 now reuses immutable native sort/filter input, reruns predicates and sorting,
and batch-fetches selected persistent rows through the storage adapter. Admission
uses supported numeric sort types and bounded windows; ascending/descending and
numeric-only filters are covered by renamed synthetic-schema tests. Raw buffers
were extracted into the independent host-column staging module.

The [dated Q24 report](docs/benchmarks/2026-09-09-ordered-resident-q24.json)
has seven samples after two warmups. Both modes are oracle-correct, childless,
and zero-fallback. The pinned Python comparison is now valid after normalizing
its YYYYMMDD DATE representation at typed oracle membership; no query execution
or non-DATE values were changed. The latest full table above incorporates the
schema-driven temporal validation correction.

| Mode | Native | DuckDB | Python | Speedup vs DuckDB / Python |
| --- | ---: | ---: | ---: | ---: |
| GPU | 7.823 ms | 12.783 ms | 55.264 ms | 1.634x / 7.065x |
| Hybrid | 7.268 ms | 14.208 ms | 55.927 ms | 1.955x / 7.695x |

Q24 remains below the strict 2x DuckDB gate. The pre-residency GPU diagnostic
was 29.705 ms. Ordered/transaction regressions: 32 passed; SQL/baseline boundary
suite: 110 passed, 2 skipped. Project-wide modularization remains in progress.

### Native dictionary MIN selected decoding, 2026-09-08

The [controlled native-library A/B](docs/benchmarks/2026-09-08-grouped-min-selected-decode.json)
alternates two independently warm processes, 21 samples per variant/query,
with the same library hashes in GPU and hybrid runs. All samples pass the
DuckDB oracle, hit resident input cache, and remain childless with zero
fallback. This measures native before/after, not the full two-baseline gate.

| Query | GPU before → after | GPU improvement | Hybrid before → after | Hybrid improvement |
| --- | ---: | ---: | ---: | ---: |
| Q22 | 10.678 → 7.071 ms | 1.510x | 8.708 → 6.411 ms | 1.358x |
| Q23 | 31.369 → 11.258 ms | 2.786x | 28.262 → 9.959 ms | 2.838x |
| Q29 | 19.828 → 18.336 ms | 1.081x | 18.357 → 16.267 ms | 1.128x |

MIN now reduces authoritative dictionary codes using native ATen and retains
immutable category tensors until selected output decoding. Code-only MIN
inputs omit raw VARCHAR batches when the native library exposes the additive
capability; older libraries retain the raw path. No Triton is used. The full
43-query table above is now refreshed with this optimization; Q23 has not yet
reached 2x against DuckDB.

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
| Native micro | Q40-like multi-key COUNT, 1M rows | Exact 5-key lex one-shot + selected window | 3.758 ms CUDA | — | 6.743 ms generic composite CUDA | 1.794x CUDA | Exact; backend wired, physical admission deferred |
| Native micro | Q41/Q42-like numeric-pair COUNT, 1M rows | Mixed-radix / exact-lex one-shot | 0.881 / 1.231 ms CUDA | — | 3.909 / 3.411 ms generic CUDA | 4.439x / 2.770x | Exact; backend and physical wired |
| Native micro | Q43-like temporal minute COUNT, 1M rows | Finite-safe bucket + selected window | 0.611 ms CUDA | — | 1.473 ms staged CUDA | 2.409x | Exact; backend and physical wired |
| ClickBench 1M | Q24/Q25 | Bounded numeric Top-N physical path | 98.476 / 14.802 ms | — | prior 111.750 / 15.775 ms | 1.135x / 1.066x GPU | Exact; childless; 0 fallback; gates `NOT_MET` |
| ClickBench 1M | Q25-Q27 | Persistent per-slot dictionary Top-N | 12.039 / 7.189 / 13.465 ms | 11.769 / 6.441 / 12.836 ms | prior 14.802 / 24.537 / 79.941 ms GPU | 1.23x / 3.41x / 5.94x GPU; 1.22x / 3.37x / 6.41x hybrid | Exact; childless; 0 fallback; gates `NOT_MET` |
| ClickBench 1M | Q28 | Category length LUT + 2M resident replay | 8.958 ms | 9.155 ms | 8.869 / 9.516 ms GPU DuckDB/master | 10.49x / 11.17x vs prior native GPU/hybrid | Exact; childless; 0 fallback; gate `NOT_MET` |
| ClickBench 1M | Q31/Q32 | Warm dictionary code-only 2M morsel | 21.997 / 21.736 ms | 19.383 / 21.621 ms | prior warm path 219.329 / 196.722 ms GPU | 9.971x / 9.050x GPU; 10.684x / 9.498x hybrid | Exact; childless; 0 fallback; gates `NOT_MET` |
| ClickBench 1M | Q31/Q32 | Snapshot-safe grouped resident replay | 6.257 / 9.749 ms | 6.571 / 6.850 ms | prior code-only path 21.997 / 21.736 ms GPU | 3.516x / 2.229x GPU; 2.950x / 3.157x hybrid | Exact; childless; 0 fallback; gates `NOT_MET` |
| ClickBench 1M | Q31/Q32 | Qualified fused CUDA Graph replay | 0.433 / 0.387 ms | 0.400 / 0.395 ms | 3.364 / 3.274 ms GPU master; 2.621 / 2.933 ms DuckDB | 14.63x-16.41x vs eager; 6.06x-8.69x vs both baselines | Exact or validated tie window; childless; 0 fallback; full dual-mode gates `MET` |
| ClickBench 1M | Q34 | Dictionary COUNT one-shot + resident ROWID replay | 2.903 ms | 2.741 ms | 14.242 / 1.633 ms GPU DuckDB/master | 115.6x / 122.6x vs prior native GPU/hybrid; 4.906x / 5.877x vs DuckDB | Exact; childless; 0 fallback; DuckDB gate `MET`, master gate `NOT_MET` |
| ClickBench 1M | Q37-Q39 | Reused dictionary COUNT one-shot template | 3.373 / 2.890 / 2.941 ms | 3.286 / 2.814 / 2.730 ms | prior native 319.083 / 135.983 / 265.162 ms GPU | 94.6x / 47.1x / 90.2x vs prior native GPU | Exact or validated tie window; childless; 0 fallback; Q37 DuckDB gate `MET` |
| ClickBench 1M | Q40 | Code-preserving CASE + direct URL dictionary grouping | 56.826 ms | 56.120 ms | 27.160 / 3.499 ms GPU DuckDB/master | 5.18x / 5.22x vs prior native GPU/hybrid | Exact; childless; 0 fallback; mixed-domain packing next |
| ClickBench 1M | Q41/Q42 | Numeric-pair COUNT one-shot + resident replay | 2.538 / 1.858 ms | 2.357 / 1.633 ms | prior 20.699 / 21.848 ms GPU | 8.16x / 11.76x GPU; 9.28x / 12.96x hybrid | Validated tie window / exact empty; childless; 0 fallback; gates `NOT_MET` |
| ClickBench 1M | Q43 | Temporal minute COUNT one-shot + resident replay | 1.519 ms | 1.515 ms | 4.388 ms DuckDB; master oracle mismatch | 2.889x / 3.013x vs DuckDB | Exact; childless; 0 fallback; DuckDB gate `MET` |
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
`tqex-q1-sf1-current.nsys-rep` local capture (with
`tqex-q1-sf1-current.sqlite`); the DuckDB sample is the local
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

For completeness, local `tqex-clickbench-large-diagnostic-smoke.json` recorded
ClickBench 1M Q1 hybrid at 0.402 ms vs DuckDB 0.306 ms (0.762x), while
local `tqex-tpch-large-diagnostic-smoke.json` recorded TPC-H SF1 Q6 hybrid at
136.057 ms vs DuckDB 7.262 ms (0.053x). Both are one-run smoke records with no
master baseline; the latter includes non-zero scan/append work and is not
comparable to the focused warm-resident Q6 result. An earlier failed attempt is
logged in local `clickbench-1m-origin-main-formal-gpu.log`; it stopped before
timing because the origin/main worktree was missing.
