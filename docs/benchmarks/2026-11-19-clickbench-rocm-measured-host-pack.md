# Reuse per-column byte counts when staging a grouped scan

The grouped scanner already measures the selected, valid VARCHAR payload of
each incoming chunk before enforcing its 64 MiB batch limit. The host packer
now uses those byte counts instead of walking the same rows again to size
its destination. It still copies every selected byte and builds the same
offsets and validity mask. The copy checks against the measured end. A flush
consumes only the preceding batch, never the incoming chunk. No scan threads,
row ordering, key equality, dictionaries, or query cache settings changed.

## Strict 10M comparison

A and B are separate uninstrumented extension builds against the same DuckDB
checkout and toolchain. A used `da9fb96`; both loaded the same native library.
Same gfx1100, read-only 10M database and launcher, one process and one SQL per
sample with `--strict-first-execution --warmups 0 --runs 1`. ABBA in query order
34/35/29, then BAAB in reverse order; an extra BAAB on Q35 and Q34. Times are
end-to-end medians, including scan and result materialization.

| Query | Samples per arm | A (s) | B (s) | DuckDB (s) | Latency reduction |
|---|---:|---:|---:|---:|---:|
| Q34 | 6 | 1.120 | 1.081 | 0.142 | 3.5% |
| Q35 | 6 | 1.129 | 1.092 | 0.159 | 3.3% |
| Q29 | 4 | 1.176 | 1.146 | 1.224 | 2.6% |

The extra BAAB also favored the change on both URL queries. Overall sample
ranges overlap on Q34/Q35. This is a modest improvement, not a DuckDB win for
either one. All 32 samples matched the oracle with zero native physical
children and CPU fallbacks, and no cache builds, hits, resident bytes, or graph
reuse. [Individual timings](2026-11-19-clickbench-rocm-measured-host-pack.json).

Six targeted SQL tests passed using the candidate extension, including raw
keys on GPU/hybrid/CPU, multiple string minima, and a new native GPU check
with over 64 MiB of payload spanning NULL, empty strings and embedded NUL.
