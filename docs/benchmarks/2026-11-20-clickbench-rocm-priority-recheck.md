# Strict first execution: priority-query recheck

Rebuilt data and current `b147c2c` binaries on gfx1100, ROCm 7.2.1,
DuckDB 1.3.0. Original ClickBench shards 0-9 or 0-17, eight CPU threads,
6 GB DuckDB memory limit. One original SQL per new process, `--warmups 0
--runs 1 --strict-first-execution --require-native --threshold 1`. Process
order at each size: 34/35/29, 29/34/35, 35/29/34. No profiling or concurrent
build during timing. This is a recheck, not a before/after or 100M submission.

| Rows | Query | TQEX median (ms) | Paired DuckDB median (ms) | Wins |
| --- | --- | ---: | ---: | ---: |
| 10M | Q29 | 1146.55 | 1225.50 | 3/3 |
| 10M | Q34 | 127.53 | 146.95 | 3/3 |
| 10M | Q35 | 125.96 | 160.54 | 3/3 |
| 18M | Q29 | 1315.19 | 1897.55 | 3/3 |
| 18M | Q34 | 164.87 | 206.28 | 3/3 |
| 18M | Q35 | 168.87 | 239.07 | 3/3 |

All 18 results passed the independent oracle and the per-process speed gate.
Zero DuckDB physical children, CPU fallbacks, scan/join/aggregate cache hits
and graph replays. The oracle can warm the filesystem; this is not a claim
about cold storage or about other queries.
