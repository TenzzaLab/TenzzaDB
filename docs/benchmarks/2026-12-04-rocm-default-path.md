# ROCm default-build verification and narrow-margin queries

December 4, 2026. AMD gfx1100, DuckDB 1.3.0, 99,997,497 ClickBench rows,
eight CPU threads, 6 GB DuckDB memory limit. Both libraries and the extension
were built using the repository make targets. No library-path override,
`LD_PRELOAD`, or setup script was passed to the benchmark process.

## Reproducing the default path

Use the setup in the README and build with `make -C native` and
`make -C duckdb_extension` (project virtualenv tools on PATH). When using a
versioned DuckDB source tarball without Git metadata, export
`OVERRIDE_GIT_DESCRIBE=v1.3.0` **at build time**. This is unnecessary for the
version-tagged checkout. Keep both native libraries next to one another.

On Linux with ROCm Torch, plain make migrates a cached OFF configuration to
ON, recovers a missing lightweight module, and does no compilation on a second
unchanged build. Explicit make/environment OFF is respected; an existing
lightweight module is moved out of loader search scope. The public driver
exports the already loaded DuckDB wheel symbols before loading the extension.
The Linux make target resolves symbols against the host rather than including
a private static copy. With the private copy, even the unmodified baseline
produced correct rows but failed the checkpoint regression's provider-path
assertion. The host-linked build passed that assertion, including the WAL
replay case, without weakening the builtin callback identity check.

## Paired experiments

A/B/B/A, two corresponding baseline/candidate comparisons. Milliseconds below
are native wall time. `cold` means the first attempt after database file cache
reset, **not** a system-wide cold machine. Hot is the faster of attempts two
and three; results and engine ownership were checked after timing.

| Change | Observed effect | Decision |
|---|---|---|
| Positional metadata removal for dense DISTINCT packets, no OFFSET or secondary sort | Q12 cold mean 285.4 to 275.1 ms; Q11 hot mean 174.0 to 174.1 ms; Q14 cold mean 480.6 to 486.2 ms | Rejected; old row-position ABI and retry unchanged |
| Query-local pinned double buffering stacked on the above | Q11 hot 173.8 to 199.3 and 178.2 to 206.5 ms; Q12 hot 187.8 to 223.1 and 190.5 to 212.5 ms | Rejected; Q14 improved but both target queries regressed |
| Split FSST segments: retain row IDs, fetch group keys only for GPU hits, skip all-valid transfer | Q22 hot 875.3 to 859.8 and 842.5 to 853.0 ms; cold 1621.2 to 1561.8 and 1515.7 to 1617.1 ms | Rejected; gains reversed with order |
| Small, storage-filtered, single-timestamp late-fetch Top-N uses the lightweight module | Q24 hot 153.4 to 136.9 and 153.3 to 140.8 ms; cold 204.0 to 189.6 and 200.1 to 190.6 ms | Retained |

The first two experiments used the original static default extension on both
sides. The latter two compared binaries built with identical host-link settings.
Q24 still validates the accelerator during query execution, retains the
original SQL/storage filters, uses the GPU to select winners, and can retry the
ordinary native path on an insufficient range. Probe and scan share the worker
budget. No query ID, prebuilt dictionary, result cache, or data prepass is used.

## Final qualification

Three consecutive rounds, without replacing a round or changing the binaries:
**33/33 hot, 31/33 database-reset cold, 198/198 oracle checks**. Zero CPU
fallbacks, zero DuckDB physical children and no recorded data/cache/graph reuse.
The strict scorer **failed** (exit 2): round 3 cold Q12 288.77 vs 285.80 ms,
Q22 1629.38 vs 1622.27 ms (TQEX vs DuckDB). Rounds 1 and 2 won 22/22 each.
61 regression tests and 10 subtests passed; the native C++23 canary built.

Speedup is DuckDB/TQEX. Before is the previous single default-path round
(already-built extension); after is the median of **paired round ratios**
using the source-built release. Only the isolated A/B above attributes a gain
to a change; the other before/after differences include run variance.

| Query | Hot before | Hot after | Cold before | Cold after | Hot/cold wins out of 3 |
|---|---:|---:|---:|---:|---:|
| Q09 | 2.44 | 2.46 | 2.08 | 2.06 | 3/3 |
| Q10 | 2.32 | 2.34 | 1.92 | 1.90 | 3/3 |
| Q11 | 1.04 | 1.02 | 1.02 | 1.05 | 3/3 |
| Q12 | 1.09 | 1.08 | 1.08 | 1.003 | 3/2 |
| Q13 | 1.50 | 1.47 | 1.42 | 1.37 | 3/3 |
| Q14 | 2.08 | 2.12 | 1.81 | 1.85 | 3/3 |
| Q17 | 2.04 | 2.00 | 1.82 | 1.62 | 3/3 |
| Q18 | 6.52 | 6.11 | 4.94 | 4.86 | 3/3 |
| Q19 | 2.71 | 2.66 | 2.28 | 2.17 | 3/3 |
| Q22 | 1.16 | 1.10 | 1.06 | 1.06 | 3/2 |
| Q24 | 1.32 | 1.51 | 1.50 | 1.61 | 3/3 |

## Checkpoint nonempty filter experiment (withdrawn)

The same checkpoint contains 59,985,294 FSST and 40,012,203 Dictionary
`MobilePhoneModel` rows; for `SearchPhrase` the split is 92,709,944 and
7,287,553. `URL` also has 1,686,310 uncompressed rows. In DuckDB 1.3.0 the
bit width is per segment; the unpacking unit is 32 entries. FSST stores
compressed byte lengths. Dictionary code 0 denotes NULL; the empty string
is identified by equal adjacent dictionary offsets, not a fixed code.

The candidate selected nonempty rows from checkpoint metadata during the
query and preserved real row IDs. Q22 fetched keys for selected GPU matches;
compact DISTINCT projected selected values before its existing GPU counter.
An initial DISTINCT implementation borrowed a mutable selection buffer:
row counts were correct, but some keys were wrong. Its oracle failures
(`P-B1`) invalidate its performance results. Materializing the vector before
reusing its selection fixed the mismatch. Three focused GPU cases passed,
including checkpoint deletes, WAL replay, embedded NULs and both encodings.

Default paths, A/B/B/A; each cell lists *both* native times in milliseconds,
in paired order (A1/B1 and A2/B2). Q24 had no operator change.

| Query | Hot baseline | Hot candidate | Database-reset baseline | Database-reset candidate |
|---|---:|---:|---:|---:|
| Q11 | 179.5 / 184.4 | 195.4 / 197.1 | 267.5 / 267.4 | 277.3 / 280.7 |
| Q12 | 197.4 / 201.4 | 210.8 / 211.8 | 286.5 / 294.9 | 293.7 / 300.0 |
| Q22 | 900.6 / 893.8 | 891.8 / 894.0 | 1633.8 / 1594.1 | 1590.3 / 1620.2 |
| Q24 | 143.0 / 143.9 | 145.6 / 146.7 | 188.9 / 196.1 | 196.9 / 193.2 |

All 96 measured attempts passed the oracle with zero CPU fallback and zero
DuckDB physical children. Q11/Q12 hot lost to DuckDB in both B rounds. Q22
beat DuckDB in both, but its cold benefit over A reversed with order.
Avoiding predicate decompression alone did not produce a repeatable wall-time
gain with this projection implementation. No per-phase profiler was run on
the corrected build, so the cost of flattening versus other projection work
is not isolated. The candidate was withdrawn; no three-round qualification
or new canary was run for it. The preceding qualification remains unchanged.

## Aligned projection and slot-local key fetch (candidate)

DISTINCT now reads the entire physical vector when it fits in one segment.
It shares an immutable selection across output columns; the segment-boundary
path owns separate mutable selections per column. Neither path needs the
unconditional `Flatten` from the withdrawn candidate. Real row IDs and
snapshot/retry rules are unchanged. For text contains, each scan worker
fetches group keys for GPU matches when collecting a completed slot, in
bounded chunks; fetch pins are released before recycling that slot.

Default-path A/B/B/A (`L-A1`, `L-B1`, `L-B2`, `L-A2`), same checkpoint and
protocol as above. Positive savings mean A minus B; pairs are not pooled
across engines. Candidate and DuckDB columns are two-round means (ms).

| Query | Hot candidate / DuckDB | Hot savings, pairs 1 / 2 | Database-reset candidate / DuckDB | Database-reset savings, pairs 1 / 2 |
|---|---:|---:|---:|---:|
| Q11 | 164.7 / 187.4 | 20.6 / 18.9 | 258.2 / 268.1 | 11.5 / 13.9 |
| Q12 | 179.1 / 202.9 | 12.6 / 22.0 | 271.6 / 292.0 | 26.7 / 18.5 |
| Q22 | 840.1 / 1000.5 | 47.9 / 39.7 | 1589.2 / 1675.5 | 48.0 / 93.6 |
| Q24 (unchanged control) | 146.5 / 207.1 | 0.1 / -1.5 | 194.7 / 306.6 | -0.6 / -2.4 |

The candidate won all 16 paired engine comparisons; all 96 A/B oracle checks
passed, with zero CPU fallbacks and zero DuckDB physical children. Three GPU
boundary tests passed. These measurements cover the combined changes and
do not establish a buffer-cache hit rate or isolate each change's cost.
Q11's narrowest candidate win was database-reset B2 (258.3 vs 261.7 ms).
The 11-query run started, but SSH disconnected before any full-round JSON
could be retrieved. No new strict three-round score is claimed. FSST-only
comparison, broad regression and C++23 canary remain unverified for this build.
