# ROCm: strict first-execution counts over mixed keys (10M)

On the 10M shards database, bypassing generic dense group-id encoding for
`GROUP BY BIGINT, VARCHAR` made two previously 1.78-second queries take about
0.09-0.10 seconds end to end. This is not a consistent win over DuckDB.

| Query | Old TQEX / DuckDB (ms, one strict process) | New TQEX (ms) | Same-run DuckDB (ms) | Paired wins |
| --- | --- | --- | --- | --- |
| Q17 ordered by count | 1777.96 / 84.14 | 91.03, 102.11, 89.87 | 91.90, 86.48, 87.34 | 1/3 |
| Q18 unordered limit | 1781.61 / 92.66 | 90.72, 96.82, 98.53 | 77.32, 75.75, 75.44 | 0/3 |

The old path was built from `fe5cae3` plus the execution-cache opt-out, **not**
from an earlier run that published resident batches. Tests used the same AMD
host, DuckDB 1.3.0, read-only `clickbench-10m-shards.duckdb`, eight CPU threads,
6GB DuckDB memory limit and one process per native/baseline comparison, with
`--strict-first-execution --warmups 0 --runs 1 --threshold 1 --require-native`.
All six candidate comparisons passed the SQL result oracle, with no physical
DuckDB children, CPU fallback, cache publication/hit, or graph capture/replay.
The measured interval includes the scan and returning Python tuples. This is
not a cold-filesystem claim or a 100M leaderboard result.

## What changed

The generic executor encodes tuples into dense group IDs, looks them up across
batches, then updates a separate aggregation state. Its counted aggregate state
starts with at most 1,024 slots when encoding is required: the old time is not
evidence that it preallocates one aggregate slot per input row.

The compact scan now admits a direct BIGINT and binary VARCHAR in either key
order for an unfiltered bounded `COUNT(*)` window. Scan workers pack both
validity bits, all eight integer bytes, and the entire string into one key. The
existing HIP table hashes this packet but compares full keys for equality;
counting happens on the GPU as packets arrive. Only winners are decoded. A
plain LIMIT selects from fully counted groups, not a prefix of the scan. This
requires neither a preparatory dictionary nor any data carried across SQL
statements. If the existing compact-scan budget is exhausted, the ordinary
native scan can restart on the same snapshot. Ordinary caching remains on by
default; strict benchmarking now explicitly disables the execution caches in
addition to the dictionary, column-page and graph policies.

Regression: `test_workloads/TPCH/test_duckdb_compact_pair.py` compares 250,000
generated rows to a full DuckDB grouping, including NULL/empty, embedded NUL,
UTF-8, minimum BIGINT, swapped keys, OFFSET and unordered LIMIT. The same test
also checks ordinary batch admission/replay followed by disabling the cache.

## Follow-up: timestamp minute as a third key

Q19 previously took 2022.52 ms vs DuckDB's 144.56 ms in a strict 10M process.
The compact scan now recognizes a raw BIGINT, a binary VARCHAR and an exact
`EXTRACT(MINUTE FROM TIMESTAMP)` producer in any key order. It reuses the
existing planner shape proof, not any prepared data. Each scan packet carries
the original nullable microsecond timestamp. A HIP kernel normalizes it to the
SQL minute before hashing full keys. Negative epochs use floor semantics;
both infinities and SQL NULL group as NULL. The minute API is optional: a
library without it continues through the ordinary native grouped executor.

| Rows | TQEX ms (three new processes) | DuckDB ms (paired) | Paired speedups |
| --- | --- | --- | --- |
| 10M | 101.35, 101.31, 95.21 | 141.81, 149.33, 157.25 | 1.40x, 1.47x, 1.65x |
| 18M | 132.97, 137.95, 136.31 | 246.31, 244.41, 237.49 | 1.85x, 1.77x, 1.74x |

Same strict flags and timing boundary as above; all six passed the result
oracle, native-only, cache and speed gates. 18M crosses the compact backend's
2^24-row threshold and uses owned key storage instead of retained packets.
The independent SQL regression checks negative fractional minutes, exact hour
and minute boundaries, NULL, infinities, NUL bytes, reordered keys and full
counts. It also passed with the previous backend, without the new entry point.
These results are not a 100M submission. Q40's predicates and conditional
second string key are still outside this path.
