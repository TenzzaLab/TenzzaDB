# Bounded exact Top-N for resident grouped counts on ROCm

For small count-ordered windows, sorting every group was unnecessary. Each
256-lane block now retains up to `offset + selected_count` IDs, ordered by
count and then ascending dense ID (the previous stable tie rule). Discarded
IDs cannot make the global window: at least that many better IDs exist in
their own block. Further passes apply the same reduction until one window
remains. Invalid padding ranks below every valid ID in either direction.
The final slice applies the offset. Larger windows (>32), non-ROCm devices,
or unsupported shapes retain the stable argsort. The choice uses tensor and
operator properties, never a table name, SQL text or query ID. There is no
preparation or persistent state outside the timed SQL.

## Strict first execution

Baseline = `cb5368c` (already includes the [short host-ID validation change](2026-11-19-clickbench-rocm-selected-id-check.md)).
Same gfx1100 host, read-only 10M-row database, uninstrumented extension and
launcher. Four independent processes per arm per query, one SQL and no warmup;
ABBA on Q34/Q29/Q35 then BAAB in reverse query order.

| Query | Baseline median (s) | New median (s) | DuckDB median (s) | Interpretation |
|---|---:|---:|---:|---|
| Q34 | 1.458 | 1.111 | 0.143 | 23.8% lower; disjoint ranges |
| Q35 | 1.453 | 1.138 | 0.157 | 21.6% lower; disjoint ranges |
| Q29 | 1.399 | 1.396 | 1.222 | AVG ordering does not take this path; no gain |

All 24 samples passed the independent oracle and strict no-cache evidence,
with zero physical children and no CPU fallback. Q34/Q35 peak Torch allocation
was unchanged (1,132,345,344 bytes). These are not leaderboard-scale scores.
[Per-sample data](2026-11-19-clickbench-rocm-count-topn.json).

All 60 tests and 20 subtests in the grouped aggregate test file passed. The
new GPU test includes heavily tied counts, ascending and descending order,
different active prefixes, ragged blocks, offsets and windows on both sides
of the 32-ID cutoff; it checks exact IDs against an independent Python sort.

Separate synchronized diagnostics (not leaderboard timings): Q34 count Top-N
took 334 ms on `b2b764c` and 2.1 ms with both changes. On the latter, selected
numeric finalize took 68 ms, selected URL export 0.50 ms, key encoding 468 ms,
host append 281 ms and scan-next 197 ms. On Q29, selected numeric finalize
took 0.29 ms but the following selected-aggregate stage took 257 ms. The
movement between stages is a reason to measure end-to-end before attributing a
first-use delay to one particular API.
