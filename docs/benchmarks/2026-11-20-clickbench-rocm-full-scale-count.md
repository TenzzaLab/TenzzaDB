# Full-table first SQL: exact streaming group counts on ROCm

The 10M and 18M wins did not carry over with the old backend. On the full
99,997,497 rows, a traced Q34 abandoned the compact path at 27,968,380 rows
and restarted the native scan. This is a native retry, not a DuckDB physical
child or a CPU fallback. Enlarging the table and pool but keeping a 32-bit
byte offset merely postponed the retry to 87,579,983 rows. Neither traced
run is included in the timing medians.

The v2 counter now grows its slot and byte capacities from the table row
bound and the *existing* caller budget. For an 8 GiB budget and this input,
it uses 2^26 slots (1.5 GiB), up to 5.5 GiB for immutable keys, and leaves
1 GiB for packets, ranking and scratch. A token in a pool above 4 GiB records
the offset in two-byte units; odd lengths are rounded up for allocation only.
Equality and output still use the complete original bytes and exact byte
length. The hash alone never decides equality. If a bound or allocation is
exhausted, the executor still discards the partial counts and rescans. No
SQL text, query ID, prebuilt dictionary or previous query state selects the
algorithm. All allocations and transfers take place inside the execution.
The separate conditional and minute key APIs keep their old sizing.

## Protocol

One gfx1100 GPU, ROCm 7.2.1, DuckDB 1.3.0. Restore `hits` from the original
100 `hits_compatible/athena_partitioned` Parquet shards in numerical order
with the official DuckDB schema and timestamp/date conversions. Rows per
shard: 1,000,000 for 0 through 98, 997,497 for 99. Only `hits` is present
in the checkpointed read-only database. Eight CPU threads and a 6 GB DuckDB
limit for both arms. Same planner extension, same DB, no concurrent build or
profiling. Run one original SQL per new process, returning Python tuples:

```text
--device cuda:0 --native-mode tqex-gpu --require-native --queries <q>
--warmups 0 --runs 1 --strict-first-execution --threshold 1
```

The reference oracle runs before the timed pair; Q34 and Q40 time native first,
Q35 and Q29 time DuckDB first. This is not a cold filesystem measurement or
an official 43-query leaderboard submission. Old backend: `4580356` tree,
SHA-256 `af8a82670dd88a492d9bf989ec5d71504a37c516c97f70cff0c31187edfa6c83`;
same extension SHA-256 `c389da23c0b1429e1d7bd789a324ef02337a709bf2cafceade0ae43b07973341`.

## Final interleaved comparison

Each query ran in old/new/new/old/old/new order. Medians in milliseconds;
DuckDB column is the baseline paired with the new build. New backend SHA-256:
`a54be65628ee3e92fba0baf634c2ce8ccc8e88356a36bf9d180f1f554fd46059`.

| Query | Old TQEX | New TQEX | DuckDB | Old / new | New wins vs DuckDB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q34 | 8640.30 | 1331.18 | 2059.55 | 6.49x | 3/3 |
| Q35 | 8634.27 | 1294.10 | 2308.76 | 6.67x | 3/3 |
| Q40 | 74.17 | 73.78 | 40.12 | 1.01x | 0/3 |

One additional final Q29 check: 3531.11 / 9563.41 ms. All 28 initial and
final samples passed the SQL oracle, with zero DuckDB physical children, CPU
fallbacks, cache builds/hits/resident bytes and graph replays. See the
[per-process evidence](2026-11-20-clickbench-rocm-full-scale-count.json).
Four targeted ROCm C API tests passed, including concurrent exact counts for
different keys with the same hash, odd-length embedded-NUL bytes, SQL NULL,
empty strings, and a wide-pool session. Compile-time checks cover encoding
and decoding offsets immediately below and at 4 GiB. No gain is claimed for Q40.

## Other observations

Q29 uses a different operator. In the initial full-table baseline the native
median was 3,879.31 ms versus 9,318.33 ms for DuckDB, three wins out of three;
this is **not** a gain from changing the compact count pool. In that baseline
Q34 and Q35 lost all six pairs (native medians 9,350.09 and 8,683.91 ms).

Growing the pool for all operators also made the filtered conditional Q40
more expensive (76.25 to 80.08 ms at the median, three old and three new
processes). That part of the prototype was not adopted. Small key sets do
not need storage proportional to all pre-filter table rows.
