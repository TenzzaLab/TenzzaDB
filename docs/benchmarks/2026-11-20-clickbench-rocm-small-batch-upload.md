# Small ROCm numeric batch upload

Full-table Q20, 99,997,497 rows: **56.69 to 27.40 ms** median, 51.7% lower.
Paired DuckDB candidate median **2.98 ms**, **0/3 wins**. This follows the
small-selection export change in `f549d60`; the control was rerun, not taken
from that earlier report.

| Q20 arm | TQEX (ms) | Paired DuckDB (ms) |
|---|---|---|
| Control | 56.05, 57.04, 56.69 | 3.06, 3.13, 4.46 |
| Direct small-batch upload | 27.40, 25.41, 32.89 | 2.98, 2.95, 3.08 |

Same gfx1100, ROCm 7.2.1, DuckDB 1.3.0, 8 CPU threads and 6 GB DuckDB
limit. A/B/B/A/A/B, uninstrumented, one fresh process per SQL, first SQL
through Python tuples, zero warmups, read-only DB. The oracle can warm
filesystem pages; not an official or cold-disk comparison. Exact oracle,
zero children, fallback and reported cache builds/hits or graph replays in
all six reports. Q2 and Q8 smoke pairs passed the oracle at 26.94 vs 4.36
and 34.29 vs 6.85 ms respectively, not new speed claims.

**Attribution.** Q20's storage filter delivers four rows. In two independent
control traces, creating a batch took 8.64-8.86 ms, uploading its numeric
column (including validity) 19.63-20.53 ms, applying programs 0.02-0.03 ms,
and exporting positions 0.68-0.74 ms. One final-candidate trace took 0.18,
0.89, 0.01 and 1.20 ms respectively. In that trace the two serial scan calls
took 32.15 ms; the diagnostic query time is not an A/B score. Host intervals
can include synchronization and should not be interpreted as kernel times.

**Change.** For 1-256 rows on ROCm, allocate the normal device tensors and
fill all-true masks with a byte fill. Upload dense fixed-width values directly;
if validity bytes are present, normalize each nonzero byte to true before
upload. Use the requested device and its current stream; finish host reads
before returning. Rows, selection, projected values and NULLs are still
materialized for this statement. No cache, pre-run, lookup by SQL text or
predicate constant. CPU, empty and larger batches and active stream capture
retain their existing paths.

**Validation.** Five GPU tests passed, including nondefault stream uploads for
all five supported scalar types at 1/256/257 rows, immediate overwrite of input
buffers, noncanonical true validity bytes, ordered selection export, deferred
COUNT across flush and cross-stream reset/truncate. The benchmark rebuilt the
affected C++ object and relinked the previous clean release without changing
other objects. Common extension SHA-256 `a964646fc2ed7103a84516fb9f58ac5f5ed60b6de15000520621ff38d4ca49b2`;
control backend `c4ca72885ebf58d45581e2e62dc44b98549ddbd0640a05d23662ef14ad782823`;
candidate `cf3efd48829a42591dc7ca74958d9f862591eaf0775b80c486857395fdc36fc2`.
