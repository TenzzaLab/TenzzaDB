# TQEX ClickBench Suite

Drop-in [`ClickHouse/ClickBench`](https://github.com/ClickHouse/ClickBench)-compatible benchmark suite for **TQEX**, plus the 3-stage tie-aware SQL oracle verifier (`verify_oracle.py`) and the `ClickBench/random/` vs ClickHouse widening harness (`run_random_vs_clickhouse.py`).

## Design & Protocol Compliance

- **Drop-in `benchmark-common.sh` contract**: Implements `benchmark.sh`, `install`, `create.sql`, `load.sql`, `load`, `start`, `stop`, `check`, `query`, `data-size`, `server.py`, `queries.sql`, and `template.json`.
- **Zero tuning (`"tuned": "no"`)**: `server.py` uses Python stdlib `http.server.ThreadingHTTPServer` with zero third-party web frameworks and sets **zero** custom `TQEX_*` capacity tuning environment variables. DuckDB memory limit defaults automatically to ~75% of host physical RAM (integer `GB`, minimum `6GB`) with a local spill directory.
- **`BENCH_DURABLE=no` lifecycle**:
  - `./start` and `./check` (`GET /health`) succeed immediately **before** `hits.db` or `hits.parquet` exists, matching `benchmark-common.sh`.
  - `./load` is idempotent and row-count-agnostic: on the first call (when `hits.db` does not exist), it ingests `hits.parquet` into `hits.db` via `create.sql` + `load.sql` (explicitly casting `EventTime`, `ClientEventTime`, and `LocalEventTime` to `BIGINT` before multiplying by `1000` to avoid INT32 overflow), restarts the server, and invokes `POST /load`. On subsequent per-query restarts (when `hits.db` already exists), `./load` skips rebuilding `hits.db` and only initializes the fresh server session via `POST /load`.
- **Arbitrary SQL & Concurrent Workers (`ClickBench/random/`)**:
  - `POST /query` executes any arbitrary SQL sent on stdin with zero query-ID lookup, times full execution **including fetching and serializing all returned rows** (untruncated TSV on stdout, `%.6f` seconds on stderr), and uses a thread-safe reusable DuckDB cursor pool so `RANDOM_PARALLEL_QUERIES=4` concurrent `./query` workers execute safely in parallel.
  - Defaults to `mode="auto"`, `device="cuda:0"` (falling back cleanly to `cpu` when no CUDA GPU is available), `read_only=True`. Supported analytical queries run natively on GPU, while arbitrary SQL shapes (e.g. CTEs, window functions, correlated subqueries) fall back cleanly to DuckDB 1.3.0.
  - Set `TQEX_CLICKBENCH_REQUIRE_NATIVE=1` to fail closed on any fallback, or `TQEX_CLICKBENCH_TRACE_STATUS=1` to include `tqex_hook_status()` and `runtime_mode` (`FAST_ONLY` / `LIBTORCH`) diagnostics in `/query` JSON responses (recorded outside query timing).

## Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `BENCH_TQEX_HOST` | `127.0.0.1` | Server bind / client target host |
| `BENCH_TQEX_PORT` | `8000` | Server bind / client target port |
| `BENCH_TQEX_DB` | `hits.db` | Path to DuckDB database file |
| `BENCH_TQEX_PARQUET` | `hits.parquet` | Source Parquet file for initial `./load` |
| `BENCH_TQEX_DEVICE` | auto (`cuda:0` or `cpu`) | Execution device override |
| `BENCH_TQEX_MODE` | `auto` | TQEX execution mode (`auto`, `tqex-gpu`, `tqex-hybrid`, `duckdb`) |
| `BENCH_TQEX_PIDFILE` | `server.pid` | PID file managed by `./start` and `./stop` |
| `BENCH_TQEX_LOGFILE` | `server.log` | Server log path |
| `TQEX_PYTHON` | `.venv/bin/python` or `python3` | Python interpreter used by `./start` and `./load` |
| `TQEX_CLICKBENCH_REQUIRE_NATIVE` | `0` | Set `1` to disallow DuckDB fallback |
| `TQEX_CLICKBENCH_TRACE_STATUS` | `0` | Set `1` to attach hook telemetry to `/query` JSON |

## Running Drop-In ClickBench

Inside a `ClickHouse/ClickBench` checkout (after copying `benchmarks/clickbench/` to `ClickBench/tqex/`):

```bash
cd tqex
./benchmark.sh
```

Or run the lifecycle directly against a local `hits.parquet` or prebuilt `hits.db`:

```bash
cd benchmarks/clickbench
BENCH_TQEX_DB=/path/to/hits.db ./start
./check
BENCH_TQEX_DB=/path/to/hits.db ./load
printf 'SELECT COUNT(*) FROM hits;\n' | ./query
./data-size
./stop
```

## Tie-Aware SQL Oracle & 43Q JSON Validator

`verify_oracle.py` provides a reusable 3-stage tie-aware SQL oracle (`compare_query_results`) and a ClickBench 43Q schema validator:

```bash
python3 benchmarks/clickbench/verify_oracle.py \
  --validate-43q benchmarks/clickbench/results/<YYYYMMDD>/local-rtx4090-24gb.json \
  --template benchmarks/clickbench/template.json \
  --clickbench-base /path/to/ClickBench
```

## `ClickBench/random/` vs ClickHouse Widening Harness

`run_random_vs_clickhouse.py` implements the exact upstream `ClickBench/random/lib/{metrics,production,validate,driver}.py` scoring and widening rules (`CONSTANT_TIME_ADD = 0.01`, `FAILURE_PENALTY = 5`, `MAX_WIDENING = 2.0`, `CHALLENGER_MAX_WIDENING = 10.0`):

```bash
# Early 5-query widening probe
python3 benchmarks/clickbench/run_random_vs_clickhouse.py \
  --group-json /path/to/ClickBench/random/results/20261112/2ce46201-be57-4fc3-9daf-684c4c53b85d.json \
  --tqex-db /path/to/hits.db \
  --clickhouse-bin /path/to/clickhouse \
  --clickhouse-data /path/to/clickhouse_data \
  --standard-tqex-json benchmarks/clickbench/results/<YYYYMMDD>/local-rtx4090-24gb.json \
  --probe-queries 5 \
  --output /tmp/probe-random-vs-clickhouse.json

# Full 30-query x 3-repeat (parallel=4) head-to-head run (+ optional --clickhouse-threads 8 diagnostic)
python3 benchmarks/clickbench/run_random_vs_clickhouse.py \
  --group-json /path/to/ClickBench/random/results/20261112/2ce46201-be57-4fc3-9daf-684c4c53b85d.json \
  --tqex-db /path/to/hits.db \
  --clickhouse-bin /path/to/clickhouse \
  --clickhouse-data /path/to/clickhouse_data \
  --standard-tqex-json benchmarks/clickbench/results/<YYYYMMDD>/local-rtx4090-24gb.json \
  --clickhouse-threads 8 \
  --output benchmarks/clickbench/results/<YYYYMMDD>/random-vs-clickhouse-local-rtx4090.json

# Validate a committed report (checks schema + recomputes all metrics and verdicts)
python3 benchmarks/clickbench/run_random_vs_clickhouse.py \
  --validate-report benchmarks/clickbench/results/<YYYYMMDD>/random-vs-clickhouse-local-rtx4090.json
```

## Measured Results

Measured official-protocol RTX 4090 100M, Colab A100 100M, and `ClickBench/random/` vs ClickHouse widening results will be recorded under `benchmarks/clickbench/results/<YYYYMMDD>/` and summarized here once the full benchmark runs complete.
