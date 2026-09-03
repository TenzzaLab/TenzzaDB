# TenSDA JSON Engine (TCR `feature/json` snapshot)

This branch is a code snapshot of the TenSDA tensor-based JSON analytics
engine, imported from the private research repository
[`zytsyj/TCR`](https://github.com/zytsyj/TCR) branch `feature/json`.

## What is here

- `src/` — the TenSDA engine: bounded streaming init, path-column storage
  (arena + manifest), SQL-to-IR compilation and physical planning, and the
  tensor-runtime executor.
- `test/` — correctness and storage-contract tests (pytest).
- `test_workloads/JSON/` — JSONBench entry points (init, Q1–Q12 drivers,
  benchmark utilities); dataset and scale settings live in
  `test_workloads/JSON/json_config.py`.
- `native/json_init_ext/` — optional native C++ JSON parse front end.
- `config.py` — system-level runtime configuration (storage root, transport,
  operator switches).

## Running

```bash
python test_workloads/JSON/init_db.py        # build the arena+manifest store
python test_workloads/JSON/test_jsonbench_all.py
python -m pytest -q                          # correctness suite
```

A CUDA-capable PyTorch installation is required (see `requirements.txt`).

## Not included in this snapshot

Experiment data (`results/`), experiment runners and figure pipelines
(`scripts/`), and project documentation (`docs/`) remain in the source
repository `zytsyj/TCR` on branch `feature/json`.
