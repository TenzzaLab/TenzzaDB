# ROCm: ordered export of small selection masks

On gfx1100, Q20 first SQL execution over 99,997,497 rows dropped from
**250.88 to 54.03 ms** (medians; 78.5% lower). The candidate's paired
DuckDB median was **3.17 ms**; Q20 remains **0/3** against DuckDB.

| Q20 arm | TQEX samples (ms) | DuckDB samples (ms) |
|---|---|---|
| `6a05e3d` control | 250.88, 247.67, 256.26 | 3.09, 3.09, 3.05 |
| Small GPU selection export | 62.32, 54.03, 53.56 | 3.09, 3.20, 3.17 |

**Experiment.** Same host, SQL, extension, 8 CPU threads and 6 GB DuckDB
limit. ROCm 7.2.1, DuckDB 1.3.0, A/B/B/A/A/B, each in a fresh process,
zero warmups, one execution, require-native, read-only DB. The clock covers
the first SQL through Python tuples. The oracle can warm filesystem pages;
not a cold-disk or official leaderboard result. Every sample passed exact
schema and rows, with zero CPU fallback, native children, reported resident
cache builds/hits or graph replay. Q2 smoke: 20.62 vs 6.04 ms (one pair).

**Diagnosis.** Both engines already push the equality into storage. The
native operator received one 4-row chunk, then end-of-scan; it did not upload
the whole column. Two instrumented controls spent 19.61 and 25.74 ms in
the two scan calls combined, and 231.37 and 232.35 ms in batch flush.
This includes materializing selected row indices via LibTorch `nonzero()`.
After substituting only the small-mask export, a separate trace measured
19.14 ms scanning and 30.24 ms flushing. Flush totals include work other
than selection export; trace samples are not the reported scores.

**Change.** For a contiguous, one-dimensional ROCm boolean mask of 1-256
rows, one GPU block computes inclusive prefix sums and packs the count and
ascending row indices. A bounded copy sends them to the host, which checks
capacity before writing the caller's buffer. It examines the actual mask,
including all-false and partially selected cases, even when the storage scan
has already filtered its output. Larger masks, empty masks and other backends
keep their prior behavior. No query identifier, constant, cached answer,
prebuilt dictionary or moved initialization is involved.

**Checks.** Clean ROCm build. Exercised 0, 1, 31, 32, 33, 255, 256 and 257
rows with all, none and every third row selected. Verified row order, null
output for empty selections, and no partial write on inadequate capacity.
The mixed-mask aggregate and deferred selection snapshot GPU regressions
also passed. Shared extension SHA-256 `a964646fc2ed7103a84516fb9f58ac5f5ed60b6de15000520621ff38d4ca49b2`;
control backend `a2f81cedc22b8d0859c2d64ba94f6670c81911f7ed6d50162a4d3ec407e9be2e`;
candidate backend `c4ca72885ebf58d45581e2e62dc44b98549ddbd0640a05d23662ef14ad782823`.
