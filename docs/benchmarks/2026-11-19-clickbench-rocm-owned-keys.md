# Beyond the 16M-row compact COUNT window

The large-input path reuses each worker's packet buffers. Only newly claimed
binary key bytes stay in a bounded, query-local GPU pool. Threads compare
complete keys, publish immutable bytes with device-scope release/acquire
ordering, count in 64 bits and break ties on the first physical row ID. Losing
concurrent insertions can consume extra pool space. NULL is not an empty key.

The extension requires a v2 capability for table bounds above 2^24. With an
older backend it goes directly to the existing generic native scan. For small
tables it still requests v1. The large-input path admits up to 2^27 rows but
does **not** promise to fit: its limits include 2^24 hash slots, 512 probes,
and the lesser of half the query GPU budget or 1 GiB for key bytes. Each
producer checks its own device overflow flag when completing a packet. If a
limit is hit the executor discards all partial counts and rescans natively.

## Strict 18M first executions

The full-width DuckDB table has 18,000,000 rows, restored by appending the
original ClickBench parquet shards 0 through 17 in order, with the same schema
and casts as the 10M database. No query-specific indexes, pre-run dictionaries
or results. Same gfx1100 host and read-only database; eight CPU threads, one
SQL per new process, zero warmups, strict first execution, threshold 1. The
DuckDB reference precedes native in each process. No cold OS-cache claim.

| Query | b149d23 median (ms) | Final TQEX / paired DuckDB (ms), three independent pairs | Final medians (ms) |
| --- | ---: | --- | ---: |
| Q34 | 1386.11 | 172.37 / 202.48; 166.83 / 205.89; 165.58 / 202.23 | 166.83 / 202.48 |
| Q35 | 1360.18 | 171.22 / 237.89; 164.61 / 235.75; 168.40 / 238.15 | 168.40 / 237.89 |

The b149d23 medians are from three earlier samples per query on the same
database. The final six first executions passed the exact oracle and their
paired time gates, zero native physical children and CPU fallbacks, caches and
graphs off with zero reuse. The experimental finish-only overflow check was
faster (about 154 ms), but could silently keep scanning after capacity ran out
until finalization; it never published partial answers. At 1.25 GiB headroom
the shipping path stopped after 15,433,451 rows in a separate Q34 test,
restarted from its untouched native cursor, and returned all ten correct rows
in 1507 ms. A mixed extension/old v1 library returned the same ten rows in
1366 ms. These two checks failed the speed gate as expected.

Small-input smoke checks, TQEX / DuckDB milliseconds, one pair each: Q29
1111.98 / 1210.77, Q34 122.86 / 153.81, Q35 126.06 / 161.30. Concurrent
collision/NULL/budget ABI tests passed for both versions. No 100M or full
leaderboard result is claimed.
