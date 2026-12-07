# ROCm first-execution row Top-N (10M and 18M)

This is a same-host engine improvement, not a leaderboard result. Every query
below still loses to DuckDB 1.3.0 CPU. There is no 100M measurement.

| Rows | Query | TQEX before (ms) | TQEX now (ms) | DuckDB now (ms) |
| ---: | --- | ---: | ---: | ---: |
| 10M | Q25 | 910.74 | 62.94 | 9.47 |
| 10M | Q26 | 1109.56 | 53.09 | 13.53 |
| 10M | Q27 | 1018.38 | 58.64 | 8.76 |
| 18M | Q25 | not measured | 79.86 | 14.64 |
| 18M | Q26 | not measured | 56.93 | 24.04 |
| 18M | Q27 | not measured | 74.13 | 14.20 |

Each number is the median of three separate processes, with one query per
process. The 10M engine baseline is `6538ff9` on the same AMD gfx1100 host
and data, measured in an earlier series; DuckDB now is measured in the same
runner invocations as the new TQEX timings. Use the strict ClickBench runner
with `--native-mode tqex-gpu --device cuda:0 --require-native
--strict-first-execution --warmups 0 --runs 1 --threshold 1`. CPU cap: eight
threads. Time includes first SQL to Python tuples. The unchanged speed gate
reports FAIL on these queries. All 18 candidate oracle checks passed; in 18M
Q25 different strings can be valid for the tied timestamp at the limit. The
other 15 checks matched schema and rows exactly. No physical children, CPU
fallback executions, dictionary or page cache builds/hits, or graph replay.

The executor only admits supported raw binary-string/int32/int64/timestamp
keys, small windows (LIMIT + OFFSET <= 32), pushed filters without residual
compute, and no resident cache participation. It passes only keys to the GPU,
keeps the winning row IDs per block and recursively merges those small runs.
Host output values are copied by those exact IDs. Strings compare by complete
unsigned bytes and then length. Equal keys have an input-ordinal tiebreaker.
No result, dictionary or threshold survives the query.

In the parallel NULLS LAST path the first qualifying morsel participates in
the result and yields a cutoff. Scan workers discard strictly worse leading
keys before copying payloads. GPU merges periodically publish tighter bounds;
equality is always retained even when there is a second sort key. The cursor
is drained regardless of physical order. Feedback diagnostics on 10M Q25
showed roughly 9-10K rows forwarded after seeding versus 818K with a fixed
initial bound. These diagnostics are not the timing samples above. HIP memory
allocated directly by the operator is **not** included in Torch allocator
peak counters.

`test_workloads/TPCH/test_rocm_host_window.py` checks exact row IDs against an
independent CPU ordering across sizes, multiple passes, both key orders, nulls,
ties, long common prefixes and embedded zero/high bytes (10 cases). The
optional ABI is resolved against the loaded backend: a new extension paired
with the unmodified old library also passed the Q26 oracle using the old
native operator. Q29/Q34/Q35 each still beat DuckDB in a single regression
run; this is a smoke check, not a speedup claim for those queries. Generic
tensor sorting is unchanged. A separate authoritative-dictionary test had
already demonstrated a HIP launch failure on `6538ff9`; this change does not
claim to fix it or turn the complete suite green.

## Query-local storage pruning

The GPU window cutoff now also feeds an optional storage statistics filter
for a non-null leading INTEGER, BIGINT or TIMESTAMP cutoff under NULLS LAST.
The filter belongs to the execution, not the prepared plan. No value is
installed until K qualifying rows have been seen. Both comparisons are
inclusive; the existing exact row filter and GPU merge remain authoritative.
The change does not target Q26's string-first order.

Same-host comparison against `0118728`, without diagnostic probes. Each row
is three new processes per arm, alternating arm order. All twelve candidate
times were below all corresponding baseline times within each query/size.

| Rows | Query | Before (ms) | Storage pruning (ms) | DuckDB (ms) |
| ---: | --- | ---: | ---: | ---: |
| 10M | Q25 | 57.26 | 42.80 | 10.66 |
| 10M | Q27 | 59.96 | 47.20 | 9.54 |
| 18M | Q25 | 75.33 | 50.94 | 13.73 |
| 18M | Q27 | 78.80 | 51.81 | 13.86 |

All oracle checks passed, including the permitted Q25 timestamp ties; no
children, fallbacks, cache hits/builds or graph replay. All four DuckDB speed
gates are still missed. A separate 10M synthetic whole-SQL test reuses one
connection for six executions covering direction changes, ties, OFFSET, zero
rows and fewer than K matches. Each result matches DuckDB exactly.

Diagnostic runs of `0118728` put the first GPU window at 10.9-12.5 ms, seed
scan/pack below 0.5 ms and worker startup below 1 ms. Starting workers before
that first GPU call did not consistently help in an independent three-pair
10M comparison: Q25 57.10 -> 58.84 ms, Q26 47.65 -> 48.06 ms, Q27 57.34 ->
55.58 ms. The scheduling change is not included.

## Synchronous window calls on the per-thread HIP stream

An independent `rocprofv3` trace of 10M Q27 on `4df25ea` showed 11 row
window GPU dispatches totaling 0.82 ms. Creating the first private stream
took 6.49 ms; the six subsequent creations took 0.67-0.91 ms each. The
first call's `hipMalloc` took only 0.04 ms. The synchronous host-input
window now uses `hipStreamPerThread` on the requested device. It still
copies each input, waits for the returned row IDs, releases its allocation
and restores the previous device. There is no query-data reuse, workspace
pool, extra warmup or benchmark harness change.

Uninstrumented SQL-to-tuples timings: same extension, fresh process per
query, zero warmups, three alternated pairs per cell. The old library uses
a private stream per call; the new library uses the calling thread's stream.

| Rows | Query | Old (ms) | New (ms) | DuckDB (ms) |
| ---: | --- | ---: | ---: | ---: |
| 10M | Q25 | 43.34 | 34.13 | 10.97 |
| 10M | Q26 | 49.19 | 44.73 | 14.11 |
| 10M | Q27 | 45.49 | 35.71 | 8.46 |
| 18M | Q25 | 46.44 | 41.32 | 15.32 |
| 18M | Q26 | 56.81 | 52.92 | 22.58 |
| 18M | Q27 | 49.80 | 42.19 | 15.58 |

All 18 candidate samples beat their paired TQEX baseline, not DuckDB.
All 36 runs passed the oracle with zero physical children, CPU fallbacks,
cache builds/hits or graph replay. The ROCm exact-window suite passed all
11 tests, including simultaneous calls from two host threads with different
inputs, directions and limits.

## Device health check on first SQL

The sort and string-dictionary availability checks execute inside the timed
SQL. A diagnostic 18M Q26 run attributed 8.95 ms to the first dictionary
check. Removing just the single-element sum did not fix that cost: filling
the first LibTorch tensor took 8.84 ms, and reading it took 0.16 ms. With
the optional ROCm kernel build, the checks now allocate a LibTorch tensor on
the requested device, write to it with a precompiled kernel on the current
stream and verify the host readback. The diagnostic first check fell to
1.10 ms. No health check is skipped or moved outside timing. Other backends
retain their original implementation.

Uninstrumented, same-host medians against `c485d22`; one SQL per fresh
process, zero warmups. Wins count paired runs, not wins against DuckDB.

| Rows | Query | Old (ms) | New (ms) | DuckDB (ms) | Paired wins |
| ---: | --- | ---: | ---: | ---: | ---: |
| 10M | Q25 | 37.15 | 26.53 | 10.59 | 3/3 |
| 10M | Q26 | 47.67 | 36.56 | 14.88 | 3/3 |
| 10M | Q27 | 35.61 | 34.77 | 9.92 | 2/3 |
| 18M | Q25 | 42.20 | 36.32 | 14.81 | 5/7 |
| 18M | Q26 | 55.68 | 48.12 | 22.67 | 6/7 |
| 18M | Q27 | 43.89 | 32.50 | 15.02 | 6/7 |

The first three 18M pairs had high variance (including a 104.7 ms candidate
Q25 run); four additional pairs per query were collected, with no samples
excluded. All 60 timed executions passed the oracle without cache evidence,
physical children or CPU fallback. None of the six candidate medians beat
DuckDB. Thirteen focused tests passed, including both health checks on valid
and invalid devices and host-window parity.

A separate diagnostic batching experiment reduced Q26 scan handoffs from
1,313 to 46 at 18M but did not improve end-to-end time (55.7 vs 56.4 ms,
one diagnostic sample per arm). It is not included.
