# ROCm sparse SMALLINT count: parallel scan, single-thread tail submission

Full ClickBench hits (99,997,497 rows), gfx1100, ROCm 7.2.1, DuckDB 1.3.0.
Control `7f1fe58`. One SQL per new process, read-only DB, no warmups, 8 CPU
threads, DuckDB 6 GB, SQL through Python tuple materialization. The oracle
can warm filesystem pages; these are not cold-disk or official leaderboard results.

| Q8, uninstrumented, A/B/B/A/A/B (ms) | TQEX samples | TQEX median | Paired DuckDB samples | Wins vs DuckDB |
|---|---|---:|---|---:|
| Control | 47.96, 47.56, 49.06 | 47.96 | 6.96, 6.40, 6.80 | 0/3 |
| Sparse tail handoff | 32.75, 35.66, 33.65 | 33.65 | 7.80, 6.94, 9.29 | 0/3 |

29.8% lower median; all three candidate samples faster than every control.
The candidate still takes 4.3x the paired CPU median. Q16 BIGINT smoke:
85.59 ms vs 319.90 ms (one pair, not a new performance claim). Each of
these seven reports passed the oracle; no native physical children, CPU
fallback, reported resident cache build/hit or graph replay.

**Why this change.** Two separate Q8 traces on the control showed 31.38-31.58
ms from starting scan workers until they joined. In two further traces each
of eight workers submitted exactly one packet, spending 3.25-4.94 ms inside
the storage scan and around 25 ms inside the HIP push call. These per-worker
times overlap. Host clocks inside push showed that most time elapsed before
copy and kernel submission returned; the subsequent synchronization took
0.23-0.46 ms. These are host intervals, not a direct measure of kernel time.
Simply allocating explicit HIP streams per worker regressed Q8 from 47.14 to
56.82 ms median (three samples each); that alternative is not included.
For comparison Q2 spent 36.64-37.50 ms in GetData and only about 0.15 ms
checking the zero-row batch. Q2 uses a different operator and is unchanged.

**Mechanism.** Only for a parallel SMALLINT scan, a producer that finishes
without having flushed a packet transfers ownership of its existing key
and validity arrays to the query. After join, the caller submits these
packets on one thread. No extra row buffer or SQL-specific dispatch. Workers
that already flushed, single-worker scans and BIGINT keep their submission
path. The same GPU kernel receives every row, uses full keys, and returns
the counts. Initialization, uploads, synchronization, retry on capacity
and export stay inside the statement. Nothing persists across queries.

**Validation.** Ran `test_duckdb_stream_numeric_count` on the candidate,
including 4,194,307-row dense and selective SMALLINT cases, NULL, zero,
negative and extreme bounded keys, BIGINT offset, empty input and tie-overflow
rescan. Unbounded negative-base plans rejected by the existing planner are
not claimed as covered. Same backend for both arms, SHA-256
`f49a1c7373ac6c2e52fd71f11cc7f4faad68e7a2de8f886caaa236c418cd9ad2`.
Control extension `17356ecc820e5fc896b07d1352ae8eb95e6f2e53e61d084585a885af0589198c`;
candidate `a964646fc2ed7103a84516fb9f58ac5f5ed60b6de15000520621ff38d4ca49b2`.
