# Exact BIGINT count windows on ROCm

Full ClickBench Q16 fell from **1036.63 to 86.10 ms** in fresh processes
(12.04x). DuckDB paired with the new arm had a median of 322.57 ms. The new
arm won all six pairs, by 3.72x to 3.95x. This is not a 43-query submission.

| Sample | Old native / DuckDB (ms) | New native / DuckDB (ms) |
| --- | --- | --- |
| 1 | 1034.89 / 330.97 | 85.62 / 319.87 |
| 2 | 1036.63 / 335.54 | 86.87 / 343.05 |
| 3 | 1117.40 / 326.73 | 86.10 / 323.83 |
| 4 | | 88.16 / 328.41 |
| 5 | | 84.70 / 319.28 |
| 6 | | 86.11 / 321.30 |

Eight scan workers send bounded packets of physical BIGINTs to a query-local
GPU hash table. Slots store complete keys. Zero and NULL have separate
counters. At finalization, a histogram of counts locates the cutoff without
sorting every group. The GPU ranks all qualifying candidates including ties,
then returns the requested window. The planner checks the lowered shape, not
SQL text, query ID, or a data-specific range. No prebuilt dictionary,
cross-query cache, or prepared answer. Ties use key order (NULL last).

Bounds: at most 2^27 input rows, 2^25 hash slots, 512 probes per row, and
2048 final candidates including ties. A count cannot exceed the enforced
input row bound. Hash overflow or an oversized tied window discards all
partial counts and restarts on the original native cursor. Device errors
are not treated as successful partial results. A SQL fixture with 2049
equal-count keys exercised the rescan. Other cases covered zero, NULL,
minimum and maximum BIGINT, empty input and OFFSET.

## Measurement

Same gfx1100 host, 99,997,497-row read-only `hits` DB, ROCm 7.2.1,
DuckDB 1.3.0, eight CPU threads, 6 GB DuckDB limit as the
[fused length measurement](2026-11-20-clickbench-rocm-fused-length-avg.md).
Q16 ran with `--device cuda:0 --native-mode tqex-gpu --require-native
--queries 16 --warmups 0 --runs 1 --strict-first-execution --threshold 1`.
One fresh process per SQL, including scan and Python result materialization.
The oracle can warm the filesystem. No profiler or concurrent build during
timed runs. Order A/B/B/A/A/B, then three extra B confirmations. Old arm:
`6fd580f`. Incremental new extension SHA-256:
`e431f4b4546f87d89b1040db04196d7f100a52381962cc77950387d5fc84070a`;
backend `f49a1c7373ac6c2e52fd71f11cc7f4faad68e7a2de8f886caaa236c418cd9ad2`.

All nine Q16 timing samples matched the exact ten reference rows, with zero
DuckDB physical children, CPU fallbacks, cache builds/hits and graph replays.
A diagnostic run confirmed native completion. The new extension paired with
the old backend returned the correct result in 1099.86 ms via the generic
path. A separate unsuccessful experiment increased the old numeric batch
target from 4 to 16 Mi rows: 1027.38 to 1150.53 ms median (three samples
per arm). That change is not included.

Single-pair full-table regression checks (native / DuckDB, ms): Q28 598.13 /
672.88, Q29 3656.57 / 9740.61, Q34 1335.07 / 2170.50, Q35 1337.12 /
2270.04. All passed; no new speedup is attributed to them. See the
[per-process evidence](2026-11-20-clickbench-rocm-numeric-count.json).
