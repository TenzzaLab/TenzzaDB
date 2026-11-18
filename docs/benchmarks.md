# Benchmark Methodology

This repository keeps benchmark numbers in dated reports rather than in the README. A performance claim is valid only when the complete query runs in one declared engine.

## Where to look

- [2026-11-18 ROCm native grouping and string MIN](benchmarks/2026-11-18-clickbench-rocm-first-execution.md) records an opt-in ROCm build and a 10M-row, zero-warmup diagnostic comparison. It is separate from the full-scale acceptance and warm-residency results below.
- `docs/benchmarks/2026-11-15-clickbench-batched-parallel-scan.md` is the latest full-scale follow-up: numeric parallel-scan hand-offs are batched into 32K-row chunks, batches skip dictionary-coded/filter-only VARCHAR vectors, the selective numeric-predicate serial override is removed, unfiltered VARCHAR grouping runs parallel on authoritative dictionary codes, and grouped-key binding is resolved through the compression projection. ClickBench Q2 moves from 62.2 ms to 9.2 ms and Q8 from 34.8 ms to 8.2 ms, Q17-Q19 drop by about 2x, Q34/Q35 become 6.8-7.0x faster than DuckDB, and Q37 reaches the 2x gate while Q15 lands at 1.995x, with 43/43 oracle-correct, childless, zero-fallback results and 13 DuckDB 2x passes.
- `docs/benchmarks/2026-11-06-clickbench-near-1x-grouping.md` is the previous full-scale near-1x grouping report: numeric resident grouping no longer re-sorts the growing domain, numeric group ids follow ascending value order, and selective scalar-filtered grouping used a serial scan schedule.
- `docs/benchmarks/2026-11-02-clickbench-full-string-morsel-dictionary.md` records the earlier full-scale string-morsel, streaming multi-key Top-N, integer ungrouped-AVG parallel-scan, and URL-dictionary changes for Q6, Q17-Q19, Q27, Q28, Q34, and Q35. The matching 43-query JSON has 43/43 oracle-correct, childless, zero-fallback results and 9 DuckDB 2x passes.
- `docs/benchmarks/2026-11-02-clickbench-full-buffer-dictionary-reuse.md` is the follow-up to that run: amortized host-column growth, parallel grouped integer AVG, bounded leading-key Top-N, warm dictionary reuse behind pushed filters, and a parallel raw-string ownership fix. The matching JSON has 43/43 oracle-correct, childless, zero-fallback results and 12 DuckDB 2x passes.
- `docs/benchmarks/2026-09-24-remote-baseline.md` records a fresh remote-commit baseline: all 43 ClickBench 1M and 22 TPC-H SF1 queries in both modes. Native results match DuckDB with zero fallback; the pinned Python source has no canonical TPC-H SQL runner.
- `docs/benchmarks/2026-09-24-clickbench-case-count.md` records the prepared CASE COUNT optimization, controlled before/after measurements, and the subsequent full 43-query refresh. The full per-query dual-baseline gate remains unmet.
- `docs/benchmarks/2026-08-30-rtx4090-clickbench-1m.md` records the historical ClickBench 1M comparison set.
- `docs/benchmarks/clickbench-1m-verification.json` stores the machine-readable query-by-query verification result.
- `docs/benchmarks/clickbench-1m-native-support.json` tracks required-native pure-GPU/hybrid support without accepting fallback.
- `docs/benchmarks/2026-08-31-clickbench-1m-tqex-gpu-support-matrix.json` and `docs/benchmarks/2026-08-31-clickbench-1m-tqex-hybrid-support-matrix.json` are the current full 43-query, one-subprocess-per-query support matrices: 43 PASS, zero fail, zero mismatch, and zero fallback in each mode.
- `docs/benchmarks/clickbench-10m-native-support.json` is a historical eleven-query required-native correctness slice at 10M. It is retained as scaling evidence, not a current acceptance artifact.
- `docs/benchmarks/clickbench-1m-native-vs-python.json` records historical migration signals against legacy Python TQEX. It predates the separately timed DuckDB baseline and cannot satisfy the current gate.
- `docs/benchmarks/tpch-sf001-foundation.json` records the 22-query DuckDB baseline and initial required-native support burn-down.
- `docs/benchmarks/tpch-q6-sf10-native-support.json` records a historical exact DECIMAL Q6 correctness slice in both TQEX modes at SF10.
- `docs/benchmarks/tpch-q14-sf1-native-support.json` records the first canonical native join-aggregate slice: exact Q14 correctness in CPU, pure-GPU, and hybrid development runs at SF1.
- `docs/benchmarks/2026-09-02-tpch-q14-resident-performance.json` records the current focused Q14 SF1 resident pure-GPU result and Nsight launch-count reduction. It clears 2x versus DuckDB but remains non-accepting because the master-era Python adapter cannot execute Q14.
- `docs/benchmarks/2026-09-02-tpch-q10-tensor-composite-optimization.json` records the generic tensorized composite-group optimization driven by Q10: full-byte fingerprint construction, ragged exact comparison, cross-query correctness, and the remaining gap to DuckDB. It is optimization evidence, not an acceptance pass.
- `docs/benchmarks/2026-09-02-tpch-q16-selected-composite-export.json` records the ABI-v5 arbitrary selected dense-id export used by Q16, including exact dual-mode SF1 results and the Nsight reduction in fragmented D2H copies and synchronizations. It remains non-accepting because Q16 is slower than DuckDB and unsupported by the legacy adapter.
- `docs/benchmarks/2026-09-02-launch-sync-optimization-wave.json` records the shared launch/synchronization reductions for TPC-H Q4 and ClickBench Q23/Q26. The focused paths improve by 2.51x to 21.91x while retaining full dual-mode correctness, but none yet clears the per-query 2x DuckDB gate.
- `docs/benchmarks/2026-09-02-resident-varchar-dictionary-cache.json` records the ClickBench 1M resident exact-lex dictionary cache A/B for Q6, Q23, Q26, Q34, and Q35 in pure-GPU and hybrid modes. Q6, Q26, and Q34 meet their feature gates; Q23 and Q35 do not, so automatic selection remains off.
- `docs/benchmarks/2026-09-02-tpch-q10-representative-grouping.json` records schema-proven early identity grouping, dense-id-only join propagation, batched representative export, and large-morsel Q10 execution. It cuts the prior checkpoint by more than 11x and reaches DuckDB parity, but not the required 2x speedup; a slower CUDA Graph experiment was reverted.
- `docs/benchmarks/2026-09-01-tpch-sf1-dual-mode-native-support.json` is the current SF1 dual-mode correctness matrix: Q1–Q22 pass childless required-native pure-GPU and hybrid CUDA execution with zero fallback on an RTX 4090. The checkpoint includes one full single-connection all-22 run per mode; no correctness queries remain.
- `docs/benchmarks/tpch-q12-sf1-native-support.json` records the first validated typed stage-graph slice: exact childless CPU, pure-GPU, and hybrid correctness at SF1.
- `docs/benchmarks/tpch-q4-sf1-native-support.json` records the first build-output SEMI/EXISTS stage-graph slice: exact childless CPU, pure-GPU, and hybrid correctness at SF1 with bounded matched-build state/windows.
- `docs/benchmarks/tpch-sf001-native-vs-python-smoke.json` records a historical development smoke of the canonical legacy-Python adapter and native comparison. It is below SF1 and has no timed DuckDB baseline.
- `docs/benchmarks/tpch-sf10-q6-native-vs-python.json` consolidates the historical focused SF10 Q6 result: 12.99x in pure-GPU mode and 15.09x in hybrid mode versus legacy Python. The per-mode raw reports are `tpch-sf10-q6-native-vs-python-gpu.json` and `tpch-sf10-q6-native-vs-python-hybrid.json`; none is current 22-query acceptance evidence.
- `test_workloads/TPCH/benchmark_native_vs_duckdb.py` is the ClickBench-only schema-v5 gate. It defaults to the full hits table and all 43 queries; pass `--database .../clickbench-small-1000000.duckdb` for the bounded 1M slice. Acceptance mode requires all 43 queries with at most 8 CPU cores and accepts either the full hits table or 1M. It times native TQEX and DuckDB CPU independently, interleaving the two engines within each query so machine drift cannot be charged to one side. Schema v5 retains the all-sample ownership aggregation, CUDA synchronization, connection resource observations, and resident-cache provenance; it drops the historical master-era Python baseline and reports the DuckDB speedup only.

## What is measured

The current acceptance datasets are ClickBench (the full hits table by default,
with the 1M database as a bounded slice) and TPC-H SF1. Pure GPU and
hybrid are gated separately with an 8-core CPU cap. For each query, the harness
uses the same SQL and source rows, warm-up count, timed-run count, warm-residency
policy, and conversion to Python tuple rows for native TQEX and DuckDB CPU. A
third, untimed DuckDB connection supplies the correctness oracle; its work is
never reused as the timed DuckDB sample. Native support/status snapshots are also
collected outside the timed SQL region, so validation instrumentation is not
charged to only one runner.
Pure-GPU measurements use an already-resident-data contract: untimed warm-ups
may populate the GPU cache, but every timed sample must report zero native scan
and append time or the query fails as a residency miss. When a stage-scan or
joined-result cache reports nonzero resident bytes, every timed sample must
also report a hit for that cache. CUDA is synchronized
immediately before and after each native timed region. DuckDB is measured with
its CPU buffer state warmed under the same warm-up count.

### Resident VARCHAR dictionary cache

The focused ClickBench 1M prepared-query A/B below compares a warm `required`
dictionary hit with the same native path under cache `off`; it is not a
comparison with DuckDB or legacy Python. All rows match the DuckDB oracle
(including permitted TOP-N ties), remain childless, and report zero fallback.

| Query | Consumer | Pure GPU off -> warm | Hybrid off -> warm | Gate |
| --- | --- | ---: | ---: | --- |
| Q6 | VARCHAR `COUNT DISTINCT` | 105.547 -> 27.127 ms (3.89x) | 109.623 -> 25.906 ms (4.23x) | `MET` |
| Q23 | grouped VARCHAR `MIN` | 280.247 -> 215.589 ms (1.30x) | 277.215 -> 204.627 ms (1.35x) | `NOT_MET` |
| Q26 | lexicographic Top-N | 38.137 -> 15.489 ms (2.46x) | 22.291 -> 13.399 ms (1.66x) | `MET` |
| Q34 | VARCHAR group key | 352.215 -> 75.844 ms (4.64x) | 338.256 -> 76.714 ms (4.41x) | `MET` |
| Q35 | composite VARCHAR group key | 220.837 -> 118.265 ms (1.87x) | 244.335 -> 122.901 ms (1.99x) | `NOT_MET` |

Nsight shows kernel-launch reductions of 89.6% for Q6, 58.4% for Q23, 80.2%
for Q26, 98.7% for Q34, and 82.3% for Q35. Q23 misses its mandatory 2.0x
promotion threshold, and Q35 also misses the strict 2.0x target. Consequently
`tqex_string_dictionary_cache` stays `off` by default; `required` remains the
explicit experimental path. The workload-wide strict 2x gate is still
`NOT_MET`.

Each JSON query record includes `native_ms`, `legacy_ms`, `duckdb_ms`,
`speedup_vs_legacy`, `speedup_vs_duckdb`, `passes_legacy_gate`, and
`passes_duckdb_gate`. Both speedups must be at least 2.0 for every query. There
is no suite-average escape hatch: an unsupported plan, DuckDB fallback,
mismatch, OOM, timeout, missing/non-finite timing, or sub-threshold query makes
the report fail. The existing historical speedup files do not have this schema
and must not be presented as current acceptance.

## Resource safety

- Run the required all-query gates at ClickBench 1M and TPC-H SF1 before scaling.
- Cap every DuckDB target/baseline/oracle connection at 6 GB and 8 CPU threads, with an explicit spill directory.
- Run deferred larger-scale studies in bounded batches; never launch the known-unsafe 43-query 100M verifier. The harness does not prohibit 10M/SF10 experiments, but they are not current acceptance.
- Compare bounded result chunks. Tie validation uses bounded prefixes and refuses an unsafe full-oracle rewrite.
- Before CUDA work, require both `nvidia-smi` and a small PyTorch allocation/kernel/synchronization probe to pass.

ClickBench timing in `test_workloads/TPCH/main.py` is split into three phases:

- plan time
- execution time
- materialize time

Load time is reported separately when the database is rebuilt. Residency setup is also measured separately in debug runs.

## Reproduction commands

Prepare a smaller local sample:

```bash
.venv/bin/python test_workloads/TPCH/prepare_clickbench.py \
  --sample-rows 100000 \
  --output test_workloads/TPCH/generate_data/hits-small-100000.csv \
  --force
```

Run the benchmark:

```bash
.venv/bin/python test_workloads/TPCH/main.py \
  --format clickbench \
  --database test_workloads/TPCH/generate_data/clickbench-small-1000000.duckdb \
  --hits-csv test_workloads/TPCH/generate_data/hits-small-1000000.csv \
  --device cuda:0 \
  --runs 3
```

Verify query correctness:

```bash
TQEX_REQUIRE_LIBTORCH=1 .venv/bin/python test_workloads/TPCH/verify_clickbench.py \
  --device cuda:0 \
  --queries all \
  --database test_workloads/TPCH/generate_data/clickbench-small-1000000.duckdb \
  --hits-csv test_workloads/TPCH/generate_data/hits-small-1000000.csv \
  --oracle-db test_workloads/TPCH/generate_data/clickbench-small-1000000.duckdb
```

## Reporting rules

- Always tie numbers to a hardware and dataset description.
- Always state whether the result is cold, hot, pinned, or isolated.
- Keep benchmark reports separate from implementation docs.
- Record `tqex_execution_mode`, `tqex_required`, selected engine, support code, native child count, and DuckDB fallback count.
- Do not publish temporary child-driven scaffold timings as whole-query TQEX results.

## TPC-H gates

Generate the canonical SF1 acceptance data with the pinned DuckDB 1.3 TPC-H extension:

```bash
.venv/bin/python -m test_workloads.tpch.prepare_tpch \
  --scale-factor 1 \
  --database /tmp/tpch-sf1.duckdb
```

Verify the canonical 22 SQL baseline:

```bash
.venv/bin/python -m test_workloads.tpch.verify_tpch \
  --database /tmp/tpch-sf1.duckdb \
  --mode duckdb \
  --queries all
```

SF0.01 and SF0.1 remain useful debugging scales. Completion requires all 22 queries at SF1 to match the oracle with zero fallback and to clear >=2x versus both legacy Python TQEX and DuckDB in both required TQEX modes. Reports must include the 8-core cap, peak CPU/GPU memory, H2D/D2H bytes, spill/rehydration, and fragment placement.

The current SF1 dual-mode correctness matrix is 22/22: Q1–Q22 each pass required-native pure-GPU and hybrid CUDA execution, match the DuckDB oracle, have no DuckDB physical child, and report zero fallback. Each mode passed a full all-22 sequence in one connection; no SF1 correctness queries remain. The runs used an NVIDIA GeForce RTX 4090 with 24,564 MiB VRAM, NVIDIA driver 610.43.02 / KMD 610.47, CUDA 13.3, and PyTorch 2.11.0+cu130. This matrix is correctness evidence only: it contains no symmetric timings against the master-era Python adapter and the independent DuckDB CPU baseline and therefore proves neither a per-query >=2x result nor the all-22 performance gate.

One focused Q6 SF1 optimization slice used the safe resident large-morsel configuration. Its median was 2.377 ms versus 4.496 ms for DuckDB CPU, a 1.891x speedup, so the Q6 performance gate is `NOT_MET`. The filter CUDA Graph path is disabled because Q5-to-Q6 state pollution made it unsafe and therefore is not performance evidence. A separate attempt to capture the DECIMAL path in a CUDA Graph regressed performance and was reverted. These measurements are Q6 development evidence only; they do not substitute for the symmetric 22-query native/Python/DuckDB acceptance reports.

## Current all-query acceptance

The full ClickBench hits table is the default 43-query correctness and
performance scale; the 1M database remains available as a bounded slice. TPC-H
has separate canonical verify/run entry points. Always state whether data is
cold, warm, pinned, cached, or streamed, and cap CPU use at 8 cores.

The machine-readable gate uses one declared timing scope for both timed
runners. After symmetric warm-ups establish each engine's documented
residency, every timed call includes SQL/query preparation, residency
lookup/reuse, execution, and conversion to Python tuple rows. One-time storage
construction, connection construction, and warm-up admission are excluded.
Reports label the database access and residency policy, take per-query medians,
and refuse partial query selections in acceptance mode.

```bash
# Default: full hits table, all 43 ClickBench queries.
.venv/bin/python test_workloads/TPCH/benchmark_native_vs_duckdb.py \
  --queries all \
  --native-mode tqex-gpu \
  --device cuda:0 \
  --acceptance \
  --results-json clickbench-full-native-vs-duckdb-gpu.json
```

On tables with at least 10M rows the runner opts into the documented wider
native capacities unless the caller already set those environment variables.

For the bounded 1M slice, pass the small database explicitly:

```bash
.venv/bin/python test_workloads/TPCH/benchmark_native_vs_duckdb.py \
  --database test_workloads/TPCH/generate_data/clickbench-small-1000000.duckdb \
  --hits-csv test_workloads/TPCH/generate_data/hits-small-1000000.csv \
  --rows 1000000 \
  --queries all \
  --native-mode tqex-gpu \
  --device cuda:0 \
  --acceptance \
  --results-json clickbench-1m-native-vs-duckdb-gpu.json
```

Run the same commands again with `--native-mode tqex-hybrid` and a distinct JSON
path. Acceptance refuses `--threshold` values below 2.0 and accepts only the
full hits row count or 1M.

The separately timed DuckDB runner must finish and match the independent oracle,
and native must match the same oracle while reporting childless execution with
zero fallback. The per-query gate requires the native median to beat DuckDB by
at least the configured threshold.

## Deferred larger scales

ClickBench 10M and TPC-H SF10 may be used later for bounded scaling and memory-
pressure studies. Historical files at those scales remain useful slices, but
they neither strengthen nor replace the current 1M/SF1 all-query acceptance.
Do not infer missing query results from a subset or extrapolate a speedup from a
smaller/larger scale.
