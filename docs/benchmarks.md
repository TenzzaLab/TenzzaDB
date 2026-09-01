# Benchmark Methodology

This repository keeps benchmark numbers in dated reports rather than in the README. A performance claim is valid only when the complete query runs in one declared engine.

## Where to look

- `docs/benchmarks/2026-08-30-rtx4090-clickbench-1m.md` records the current ClickBench 1M comparison set.
- `docs/benchmarks/clickbench-1m-verification.json` stores the machine-readable query-by-query verification result.
- `docs/benchmarks/clickbench-1m-native-support.json` tracks required-native pure-GPU/hybrid support without accepting fallback.
- `docs/benchmarks/2026-08-31-clickbench-1m-tqex-gpu-support-matrix.json` and `docs/benchmarks/2026-08-31-clickbench-1m-tqex-hybrid-support-matrix.json` are the current full 43-query, one-subprocess-per-query support matrices: 37 PASS, 6 fail-closed, zero mismatch, and zero fallback in each mode.
- `docs/benchmarks/clickbench-10m-native-support.json` records the current eleven-query required-native correctness checkpoint at the maximum 10M scale.
- `docs/benchmarks/clickbench-1m-native-vs-python.json` records provisional small-scale migration signals against legacy Python TQEX; it is not a final acceptance artifact.
- `docs/benchmarks/tpch-sf001-foundation.json` records the 22-query DuckDB baseline and initial required-native support burn-down.
- `docs/benchmarks/tpch-q6-sf10-native-support.json` records exact DECIMAL Q6 correctness in both TQEX modes at the maximum SF10 scale.
- `docs/benchmarks/tpch-q14-sf1-native-support.json` records the first canonical native join-aggregate slice: exact Q14 correctness in CPU, pure-GPU, and hybrid development runs at SF1.
- `docs/benchmarks/tpch-sf001-native-vs-python-smoke.json` records a development-only real smoke of the canonical legacy-Python adapter and symmetric native comparison.
- `docs/benchmarks/tpch-sf10-q6-native-vs-python.json` consolidates the focused SF10 Q6 result: 12.99x in pure-GPU mode and 15.09x in hybrid mode versus legacy Python. The per-mode raw reports are `tpch-sf10-q6-native-vs-python-gpu.json` and `tpch-sf10-q6-native-vs-python-hybrid.json`; this is not full 22-query acceptance.
- `test_workloads/TPCH/benchmark_native_vs_python.py` enforces the final
  same-phase native-versus-legacy-Python gate. Acceptance mode requires all 43
  or all 22 canonical SQL statements and rejects every scale except ClickBench
  10M or TPC-H SF10, with at most 8 CPU cores.

## What is measured

The current ClickBench 1M development signals are Q2 at 22.50x, Q3 at 11.57x,
Q5 at 6.76x, and Q21 at 3.78x on the RTX 4090. They guide migration work but do
not satisfy final performance acceptance. The >=2x gate is measured separately
for pure GPU and hybrid at ClickBench 10M and TPC-H SF10, with an 8-core CPU cap.
Both engines use the same SQL, data, device, warm-up/run count, result
materialization, and DuckDB-oracle validation as the legacy Python comparison.
Both sides must finish and match the oracle; an OOM, timeout, failed query, or
small-scale extrapolation is not a numeric speedup and cannot satisfy the gate.

## Resource safety

- Complete operator coverage at ClickBench 1M and TPC-H SF1 before scaling.
- Cap every DuckDB target/oracle connection at 6 GB and 8 CPU threads, using the same spill directory configuration when DuckDB shares one database instance.
- Run high-risk queries in bounded batches; never launch a 43-query 100M verifier. ClickBench is hard-capped at 10M and TPC-H at SF10.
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

Generate canonical data with the pinned DuckDB 1.3 TPC-H extension:

```bash
.venv/bin/python -m test_workloads.tpch.prepare_tpch \
  --scale-factor 0.01 \
  --database /tmp/tpch-sf001.duckdb
```

Verify the canonical 22 SQL baseline:

```bash
.venv/bin/python -m test_workloads.tpch.verify_tpch \
  --database /tmp/tpch-sf001.duckdb \
  --mode duckdb \
  --queries all
```

Development scales are SF0.01, SF0.1, and SF1. Completion requires correctness and >=2x versus legacy Python TQEX at SF10 in both required TQEX modes. Reports must include the 8-core cap, peak CPU/GPU memory, H2D/D2H bytes, spill/rehydration, and fragment placement.

## Large ClickBench gates

Use 1M for fast iteration. ClickBench 10M is the maximum correctness and
>=2x-vs-Python acceptance scale. Always state whether data is cold, warm,
pinned, cached, or streamed, and cap CPU use at 8 cores.

The machine-readable gate uses one declared timing scope on both sides: after
symmetric warm-ups establish each engine's documented residency, every timed
call includes SQL/query preparation, residency lookup/reuse, execution, and
conversion to Python tuple rows. One-time storage construction, connection
construction, and warm-up admission are excluded. Reports label the database
access and residency policy, take medians, and refuse partial query selections
in acceptance mode.

```bash
.venv/bin/python test_workloads/TPCH/benchmark_native_vs_python.py \
  --workload clickbench \
  --database test_workloads/TPCH/generate_data/clickbench-official-10000000.duckdb \
  --hits-csv test_workloads/TPCH/generate_data/hits-official-10000000.csv \
  --rows 10000000 \
  --queries all \
  --native-mode tqex-gpu \
  --device cuda:0 \
  --acceptance \
  --results-json clickbench-10m-native-vs-python.json
```

The ClickBench and canonical TPC-H legacy-Python adapters are runnable and
retain the historical whole-table residency model. The TPC-H preparer exports
the eight canonical DuckDB tables into the old metadata/storage layout before
timing. An OOM or unsupported legacy query is recorded as a failed gate, never
as a speedup, and DuckDB is not substituted under the Python label.
