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
