# Security

TenzzaDB is a research project with a small native surface area, but the DuckDB extension and the native shared library still deserve careful reporting.

## What to report

- crashes in the DuckDB extension
- memory corruption or undefined behavior in the native backend
- plan-shape bugs that could silently return wrong results
- whole-query mode violations that execute an undeclared DuckDB/TenzzaDB mix
- issues that expose credentials, local files, or generated benchmark data

## How to report

Use TenzzaDB's [private vulnerability reporting form](https://github.com/TenzzaLab/TenzzaDB/security/advisories/new). Do not open a public issue for a suspected vulnerability. If the private form is unavailable, contact a TenzzaLab organization owner through a privately published contact method before sharing technical details.

Include:

- the exact command you ran
- the relevant dataset or query id
- the DuckDB and CUDA/ROCm versions you used
- whether the problem reproduces with `tenzza_required=true`
- `tenzza_execution_mode`, `tenzza_required`, and the observer-safe status snapshot

## Safe defaults

- Do not paste secrets into issues or logs.
- Do not share private benchmark datasets.
- Prefer reproducible command lines over screenshots.

## Response expectations

Maintainers aim to acknowledge a private report within seven days. Validation, remediation, disclosure timing, and any supported-version decision are coordinated in the advisory thread. No version is currently designated as a stable security-supported release.
