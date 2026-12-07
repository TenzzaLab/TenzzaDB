# ClickBench prepared CASE COUNT — 2026-09-24

The generic prepared multi-key COUNT path now receives the pinned source dictionary owners and CASE category cache during cold prewarming and warm admission. Previously, eligible CASE keys were rejected with `PREPARED_MULTI_COUNT_CASE_OWNER_UNAVAILABLE`, forcing the ordinary multi-key execution path on each SQL call.

Warm execution reuses an input-derived grouping index, recalculates current WHERE predicates and counts, and decodes only the requested output window through the matching dictionary owner. It skips the ordinary CASE-key expression only after successful producer admission. The CASE category reservation is included in the cache status byte count. No query ID or benchmark column name selects this path; writable/unsupported/memory-rejected cases retain their existing behavior.

## Controlled comparison

RTX 4090, ClickBench 1,000,000 rows, 8 CPU threads, read-only database, 6GB DuckDB limit. Each variant owns a warm process/connection; execution order alternates AB/BA. Two warmups and 21 timed complete-SQL samples include tuple materialization and CUDA completion. Validation is untimed. Both modes pass the DuckDB oracle with childless plans and zero fallback.

| Q40 mode | Before ms | After ms | Before / after |
| --- | ---: | ---: | ---: |
| tqex-gpu | 8.174 | 5.644 | 1.448x |
| tqex-hybrid | 8.374 | 5.657 | 1.480x |

The final A/B covers all 43 queries in both modes. Per-query distributions and the earlier five-query control run are retained in the [A/B artifact](2026-09-24-clickbench-case-count-ab.json).

The median before/after ratio over the other 42 queries was 1.031x (GPU) and 1.016x (hybrid). The GPU Q20 control initially measured 0.837x; three fresh 31-sample trials, including reversed worker startup roles, measured 1.052x, 0.975x and 1.029x, so the apparent 16% slowdown did not reproduce. In those same trials Q40 improved by 1.798x, 1.811x and 1.777x. Keep all trials; these are checks for repeatability, not replacements for the full dual-baseline matrix.

One instrumented GPU Q40 run reduced host `cudaLaunchKernel` calls from 164 to 2, with two `cudaGraphLaunch` calls after the change (one previously). These are host launch calls, not the number of device kernels inside each graph. Profiling overhead is excluded from performance claims.

## Full dual-baseline refresh

The [complete matrix](2026-09-24-clickbench-case-count-full-matrix.json) independently times the pinned Python baseline and DuckDB. Both modes remain **43/43 correct**, with zero fallback and zero physical children.
- tqex-gpu: 23/43 pass both 2x baselines. Q40 is 1.402 ms, 2.817x versus Python and 19.852x versus DuckDB.
- tqex-hybrid: 17/43 pass both 2x baselines. Q40 is 1.888 ms, 1.858x versus Python and 14.008x versus DuckDB.
- Shared passes: **17/43** (Q6, Q14, Q17, Q19, Q21, Q22, Q23, Q24, Q25, Q28, Q29, Q31, Q32, Q33, Q34, Q35, Q38). The all-query gate remains **NOT_MET**.

The [pre-change remote baseline](2026-09-24-remote-baseline.md) had 24 shared passes. This refresh has 17: several unchanged queries and Python baselines moved across the threshold. The paired A/B, rather than these separate snapshots, measures the code effect. In particular, Q40 passes both baselines in the GPU refresh but remains below Python 2x in hybrid. Do not combine the best per-query samples across these runs.

## Validation and remaining work

- New SQL regression covers renamed schemas, nullable CASE inputs and strings, empty strings, changed filters, ascending/descending count order, LIMIT/OFFSET, two source dictionaries, Graph off/auto transitions, and dictionary cache replacement.
- CASE/multi-key native and SQL tests: 73 passed. Final boundary/cache/benchmark suite: **206 passed, 1 skipped**, plus 19 subtests. One stale duplicate source assertion for the old dictionary default was removed; the adjacent runtime test continues to check the existing `auto` default.
- The fetched commit also has eight pre-existing mixed affine SUM support failures documented in the remote baseline. This CASE COUNT change does not modify aggregate lowering; those failures remain.
- Work is focused on ClickBench. The complete TPC-H SF1 baseline is retained; no TPC-H optimization is claimed.

Further ClickBench work should address the remaining Python gate for Q40 and the frontend/replay overhead of short aggregations, using paired measurements and full-matrix refreshes.

## Latest complete-SQL medians

Speedup is baseline/native. The shared gate requires both baselines >=2x in both modes.

| Query | GPU ms | Hybrid ms | GPU vs Python / DuckDB | Hybrid vs Python / DuckDB | Shared gate |
| --- | ---: | ---: | ---: | ---: | --- |
| Q1 | 0.317 | 0.314 | 3.349x / 0.775x | 2.894x / 0.702x | NOT_MET |
| Q2 | 0.591 | 0.677 | 1.977x / 0.769x | 1.505x / 0.666x | NOT_MET |
| Q3 | 0.633 | 0.586 | 2.028x / 1.184x | 1.992x / 1.085x | NOT_MET |
| Q4 | 0.536 | 0.537 | 1.837x / 1.372x | 1.703x / 1.309x | NOT_MET |
| Q5 | 0.904 | 1.106 | 1.411x / 4.299x | 1.108x / 2.993x | NOT_MET |
| Q6 | 0.363 | 0.418 | 3.655x / 9.997x | 2.575x / 9.922x | PASS |
| Q7 | 0.407 | 0.416 | 3.161x / 1.008x | 2.332x / 1.031x | NOT_MET |
| Q8 | 1.080 | 0.984 | 1.516x / 0.564x | 1.520x / 0.636x | NOT_MET |
| Q9 | 0.999 | 0.964 | 2.170x / 4.146x | 1.994x / 4.383x | NOT_MET |
| Q10 | 1.280 | 1.246 | 2.261x / 5.651x | 1.982x / 5.744x | NOT_MET |
| Q11 | 1.130 | 1.104 | 2.244x / 1.329x | 2.056x / 1.384x | NOT_MET |
| Q12 | 1.114 | 1.123 | 2.521x / 1.471x | 2.213x / 1.877x | NOT_MET |
| Q13 | 1.212 | 1.204 | 1.768x / 1.835x | 1.753x / 1.875x | NOT_MET |
| Q14 | 1.340 | 1.304 | 2.307x / 2.539x | 2.354x / 2.211x | PASS |
| Q15 | 1.375 | 1.331 | 1.623x / 1.725x | 1.925x / 1.723x | NOT_MET |
| Q16 | 1.100 | 1.014 | 1.415x / 3.470x | 1.800x / 3.421x | NOT_MET |
| Q17 | 1.069 | 1.102 | 2.296x / 5.000x | 2.097x / 4.942x | PASS |
| Q18 | 1.303 | 1.659 | 1.634x / 4.093x | 1.590x / 3.172x | NOT_MET |
| Q19 | 1.271 | 1.326 | 2.773x / 7.197x | 2.375x / 7.231x | PASS |
| Q20 | 0.845 | 0.838 | 1.157x / 0.302x | 1.426x / 0.364x | NOT_MET |
| Q21 | 0.866 | 0.729 | 35.715x / 8.000x | 42.630x / 9.655x | PASS |
| Q22 | 1.456 | 1.370 | 22.900x / 3.401x | 24.681x / 3.681x | PASS |
| Q23 | 1.431 | 1.443 | 31.090x / 4.131x | 30.860x / 4.099x | PASS |
| Q24 | 5.939 | 5.987 | 8.288x / 2.229x | 8.384x / 2.319x | PASS |
| Q25 | 0.743 | 0.786 | 2.949x / 2.897x | 2.233x / 3.230x | PASS |
| Q26 | 0.738 | 0.743 | 2.445x / 1.559x | 1.885x / 1.635x | NOT_MET |
| Q27 | 0.704 | 0.705 | 2.624x / 1.791x | 3.507x / 1.823x | NOT_MET |
| Q28 | 0.848 | 0.953 | 11.010x / 9.087x | 10.059x / 8.022x | PASS |
| Q29 | 12.860 | 14.145 | 21.425x / 5.975x | 22.601x / 6.683x | PASS |
| Q30 | 3.611 | 3.521 | 2.946x / 1.011x | 3.488x / 1.071x | NOT_MET |
| Q31 | 0.720 | 0.792 | 3.784x / 3.641x | 3.841x / 3.525x | PASS |
| Q32 | 0.693 | 0.766 | 4.305x / 4.328x | 5.272x / 4.357x | PASS |
| Q33 | 0.778 | 0.846 | 3.368x / 22.407x | 3.572x / 21.593x | PASS |
| Q34 | 0.730 | 0.850 | 3.129x / 19.333x | 2.226x / 18.098x | PASS |
| Q35 | 0.743 | 0.854 | 3.712x / 19.205x | 2.336x / 21.055x | PASS |
| Q36 | 1.596 | 1.970 | 2.165x / 2.720x | 1.609x / 2.703x | NOT_MET |
| Q37 | 0.931 | 1.445 | 2.585x / 13.189x | 1.561x / 9.147x | NOT_MET |
| Q38 | 1.009 | 1.068 | 2.337x / 2.654x | 2.366x / 2.593x | PASS |
| Q39 | 1.054 | 1.236 | 1.976x / 3.293x | 1.525x / 3.100x | NOT_MET |
| Q40 | 1.402 | 1.888 | 2.817x / 19.852x | 1.858x / 14.008x | NOT_MET |
| Q41 | 2.470 | 1.524 | 1.056x / 0.869x | 1.802x / 1.434x | NOT_MET |
| Q42 | 1.976 | 1.924 | 1.393x / 1.281x | 1.066x / 1.240x | NOT_MET |
| Q43 | 1.357 | 1.551 | 2.237x / 3.273x | 1.652x / 2.843x | NOT_MET |
