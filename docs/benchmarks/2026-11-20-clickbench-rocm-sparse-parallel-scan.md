# Ordered parallel scan for sparse integer projections

Full 99,997,497-row Q20, gfx1100: first SQL **28.98 to 11.44 ms**,
60.5% lower median across six fresh processes per arm. The candidate's
paired DuckDB median was **3.75 ms**, so it won **0/6** against DuckDB.
All six candidate samples were faster than every serial control.

| Series and arm | TQEX (ms) | Paired DuckDB (ms) |
|---|---|---|
| A/B/B/A/A/B control | 25.89, 33.21, 32.28 | 3.29, 4.38, 3.47 |
| A/B/B/A/A/B candidate | 17.04, 9.66, 14.05 | 4.80, 3.77, 6.24 |
| B/A/A/B/B/A control | 27.64, 25.76, 30.32 | 3.02, 3.12, 3.30 |
| B/A/A/B/B/A candidate | 13.19, 9.67, 9.69 | 3.09, 3.73, 3.29 |

Control `5742e42`. Same host, backend, table, SQL, 8 CPU threads and 6 GB
DuckDB limit. ROCm 7.2.1 and DuckDB 1.3.0. Zero warmups, one query/run per
process, read-only database, require native, first SQL through Python
tuples. The oracle can warm filesystem pages. This is neither cold-disk nor
an official leaderboard score. All samples passed the exact oracle; no CPU
fallback, native physical children, reported resident cache builds/hits or
graph replay. Q25/Q26 smokes on unchanged paths: 39.13 vs 26.56 ms and
153.84 vs 115.52 ms (one pair each).

**Change.** Previously the filtered projection drove a single scan cursor.
The candidate can use up to eight producers on a read-only base table with
one storage-owned integer equality and at most four INT/BIGINT scan columns.
DuckDB's distinct estimate is a scheduling hint only. Each worker scans real
visible rows into private chunks. The consumer restores order by DuckDB's
partition batch index and stable intra-partition sequence, then sends the rows
through the existing GPU batch path. This is a host storage scan optimization,
not GPU acceleration of the storage predicate. No pre-run, index creation,
answer reconstruction, dictionary or cross-query state.

**Bounds and checks.** The speculative cursor is separate from the original.
Before publishing any rows, retry serially on more than one standard vector
of matches, more than 32 nonempty packets, or ambiguous partition ordering.
A skewed predicate can pay for an extra partial scan. Worker exceptions are
joined and propagated. A separate diagnostic confirmed Q20 used eight workers
and produced one four-row packet. A 10,000,009-row synthetic DB tested 20
scattered matches with unique positions and nullable payload, a 4,099-row
hot key, one match and no matches. Full sequences agreed with serial DuckDB;
diagnostics confirmed 20 distinct packets and a real retry on the hot key.

Common backend `cf3efd48829a42591dc7ca74958d9f862591eaf0775b80c486857395fdc36fc2`;
control extension `a964646fc2ed7103a84516fb9f58ac5f5ed60b6de15000520621ff38d4ca49b2`;
candidate `d227bafe7434fd3953ca4ed504a9286646a8a8c4d1489125bddc54a313fff66b` (SHA-256).
