# Security

TQEX is a research project with a small native surface area, but the DuckDB extension and the native shared library still deserve careful reporting.

## What to report

- crashes in the DuckDB extension
- memory corruption or undefined behavior in the native backend
- plan-shape bugs that could silently return wrong results
- whole-query mode violations that execute an undeclared DuckDB/TQEX mix
- issues that expose credentials, local files, or generated benchmark data

## How to report

If your GitHub instance supports private security reporting, use that route.
Otherwise, open a minimal issue and avoid including secrets, tokens, or proprietary data.

Include:

- the exact command you ran
- the relevant dataset or query id
- the DuckDB and PyTorch versions you used
- whether the problem reproduces with `TQEX_REQUIRE_LIBTORCH=1`
- `tqex_execution_mode`, `tqex_required`, and the observer-safe status snapshot

## Safe defaults

- Do not paste secrets into issues or logs.
- Do not share private benchmark datasets.
- Prefer reproducible command lines over screenshots.
