# Graduated General Verification Bank (`verification/workloads/general_bank/`)

## Graduation Contract

1. **Blind Audit Isolation**: Every active external blind audit stays strictly sealed **outside** this repository during certification (`*_sealed/` directories are never read, listed, or referenced by repository code or tests).
2. **Graduation After PASS**: Only **after** a blind audit round is independently certified `PASS` does Codex export clean, self-contained SQL/JSON artifacts and deterministic synthetic recipes into:
   - `verification/workloads/general_bank/rounds/<round_id>/*.sql`
   - `verification/workloads/general_bank/manifest.jsonl` (append-only)
3. **Zero Binary Bloat & Zero External I/O**:
   - No `.duckdb`, `.db`, `.tzdb`, `.parquet`, `.vortex`, `.gz`, or other binary data files may ever be committed under `verification/workloads/general_bank/`.
   - All synthetic distributions are materialized deterministically at runtime in a temporary directory from seed-pinned SQL/Python recipes in `recipes.py` (using DuckDB `config={"threads": "2"}`).
   - All `sql_path` entries are repo-local UTF-8 LF `.sql` files validated against `schema.json`.

## Layout

- `schema.json` — Strict JSON Schema (Draft 2020-12) governing every entry in `manifest.jsonl`.
- `manifest.jsonl` — Append-only registry of all graduated test cases across rounds (`r000_seed`, `r003_...`, etc.).
- `recipes.py` — Deterministic, seed-pinned dataset builders for the 8 adversarial synthetic distributions (`zipf_join_skew`, `high_null_utf8_strings`, `ieee_numeric_extremes`, `temporal_pre1970_leap`, `dict_cardinality_spectrum`, `boundary_rowcounts_wide64`, `parquet_multifile_hive_nan`, `tzdb_multirg_skip_index`), plus optional `tpch_sf1` and `clickbench_100m` dataset resolvers.
- `run.py` — Standalone CLI & importable runner verifying every graduated query on TenzzaDB GPU vs DuckDB CPU (`config={"threads": "2"}`) with strict `must_execute_on_gpu` telemetry enforcement (0 CPU fallbacks, `native_query_executions > 0`).
- `rounds/r000_seed/` — Initial 12-query seed round covering all 8 synthetic adversarial distributions so the graduation framework and `test_manifest.py` are continuously self-verifying.
- `test_manifest.py` — Pytest gate checking schema validity, zero duplicate IDs, zero missing SQL files, zero binary files, CPU recipe determinism, and GPU execution of `r000_seed`.

## CLI Usage

```bash
# Run all synthetic graduated rounds on GPU 0
python3 -m verification.workloads.general_bank.run --device gpu:0 --tier synthetic

# Run a specific round with Tier-1 general engine (specializations disabled)
python3 -m verification.workloads.general_bank.run --device gpu:0 --round r000_seed --disable-specializations

# Run TPC-H SF1 or ClickBench 100M graduated rounds (when datasets exist locally)
python3 -m verification.workloads.general_bank.run --device gpu:0 --tier tpch_sf1
python3 -m verification.workloads.general_bank.run --device gpu:0 --tier clickbench_100m
```

## Promoting a New Round

1. Export clean SQL files into `rounds/rNNN_<name>/` (pure LF, single `SELECT`/`WITH` statement per file).
2. Add any new deterministic dataset recipe to `recipes.py` (zero checked-in binary blobs).
3. Append one JSON object per query to `manifest.jsonl` matching `schema.json`.
4. Run `pytest verification/workloads/general_bank/test_manifest.py` and `python3 -m verification.workloads.general_bank.run --device gpu:0 --round rNNN_<name>` to verify 100% parity and GPU execution.
