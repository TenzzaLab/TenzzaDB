# Q29: validate short string MIN export windows before GPU upload

On the 10M-row database Q29 now finishes ahead of DuckDB in fresh processes.
This is a development result, not a full-scale ClickBench score. The smallest
observed margin in the six confirmation runs was 8 ms.

The selected string MIN C API is called twice: once to size its output and
once to export it after the byte budget is approved. It previously uploaded
the host-supplied group IDs and ran two device reductions and `_unique2` just
to validate them. Up to 64 IDs now share the bounded host-input validator
already used by numeric finalization. Larger windows retain the original
device validator. Neither call reuses the other's results. The GPU still
computes the minima, gathers the rows in caller order and packs their bytes.
No query-specific branching, approximate equality or cross-query dictionary.

## 10M, strict first execution

`a9dba6b` versus candidate. Identical gfx1100 host, read-only database,
DuckDB extension and launcher. Each sample: one fresh process, one SQL,
`--strict-first-execution --warmups 0 --runs 1`, including scan and result
materialization. No profiler in timing runs.

| Comparison | Native median (s) | Paired DuckDB median (s) | Native faster |
|---|---:|---:|---:|
| A: baseline, ABBA/BAAB | 1.367 | 1.198 | 0/4 |
| B: short validation, same interleave | 1.139 | 1.212 | 4/4 |
| B: six additional processes, `--threshold 1` | 1.149 | 1.210 | 6/6 |

The ABBA/BAAB medians differ by 16.7% of baseline latency; ranges are
disjoint. The interleaved comparison used a diagnostic 0.001 threshold, so
its PASS flag alone does not indicate a win. All six confirmation queries
passed the actual 1x speed gate. Each of the 14 samples returned 15 oracle-
matched rows using TQEX, with zero physical children, CPU fallback, cache
builds/hits/resident bytes and graph captures/replays.
[Per-sample data](2026-11-19-clickbench-rocm-string-min-window.json).

The full grouped string MIN test file passed (26 tests and 6 subtests),
including CPU/GPU validation for 64 and 65 unsorted group IDs, range and
duplicate errors, valid empty strings, NULL, embedded NUL and high bytes.
The full grouped numeric aggregate file also passed (60 tests and 20 subtests).
The earlier Q34/Q35 timings were not remeasured here; those queries do not
compute string MIN. This result does not close their gap.
