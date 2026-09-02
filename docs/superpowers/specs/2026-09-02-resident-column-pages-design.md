# Resident Column Pages Design

## Goal

Replace the Q6-specific resident batch singleton with a connection-owned cache
of immutable 2,097,152-row native column pages. Eligible prepared pure-GPU
queries must reuse raw pages across simple single-table ungrouped, grouped,
linear, filtered, and ordered plans with zero DuckDB scan and host append work
on a full warm hit. Hybrid execution may opt in explicitly.

## Current Constraints

`physical_tqex_execution.cpp` currently caches complete mutable
`tqex_batch_state` objects in a process-global `ResidentQ6CacheEntry`. Admission
is limited to the Q6 decimal-product shape, the key describes an entire active
column layout, and replay is implemented only in the ungrouped Q6 branch. GPU
Q6 cold morsels may grow adaptively to 16M rows, while the ordinary fixed-width
native morsel is 2M rows.

The connection already owns a `ResidentCacheLedger` with a 4 GiB resident cap,
2 GiB execution headroom, and 6 GiB total-live limit. The resident VARCHAR
dictionary cache already identifies immutable read-only table snapshots by
catalog oid/version, table oid/timestamp, and root storage identity. The column
page cache will reuse those safety properties and the same ledger.

## Chosen Architecture

The DuckDB extension owns a `ResidentColumnPageRegistry` through
`TqexClientContextState`. The registry stores opaque native column page handles,
not query batches. Each page contains only one raw column's resident values and
validity plus offsets and bytes for VARCHAR. It never owns selection state,
derived expression columns, dictionary codes, literals, or query-local caches.

On replay, execution creates a fresh `tqex_batch_state`, attaches the required
page handles by shallow tensor alias, and runs the existing prepared programs.
Selection and derived columns therefore remain query-owned. Strong registry
handles pin pages during a query without holding the registry lock.

Caching complete batches was rejected because it remains query-shaped and
mutable and cannot share physical columns across plans. A process-global native
tensor cache was rejected because connection snapshots, backend lifetime, and
CUDA shutdown would be unsafe.

## Identity and Eligibility

A table snapshot contains catalog oid/version, table oid/timestamp, and root
storage identity. A column domain key adds the direct physical column path,
logical type, native scalar carrier, CUDA device, backend instance/library, and
batch/page representation ABI. A page key adds its page ordinal. A manifest
records the snapshot, device, representation, total rows, and the row count of
each fixed 2M-row page. A canonical snapshot-scoped ROWID pseudo-path is allowed
only for late-materialized ordered plans.

Eligible plans are childless native plans of kind `UNGROUPED_AGGREGATE_SCAN`,
`GROUPED_AGGREGATE_SCAN`, `LINEAR_AGGREGATE_SCAN`, `FILTERED_SCAN`, or
`ORDERED_FILTERED_SCAN` over one unsampled, unfiltered DuckDB `seq_scan` of an
autocommit read-only root table. The backend must be CUDA and every active raw
input must have a supported native carrier. SQL filters and expressions run
after attachment and do not enter the page key. A VARCHAR page above the
existing 64 MiB morsel safety limit is not cache-admissible.

`NativeScanInputSpec` becomes the authoritative prepared mapping from runtime
source to physical path, logical type, and scalar carrier. Both cold morsels and
cache acquisition consume this mapping, eliminating the currently duplicated
active-column discovery.

## Native ABI

Batch ABI v7 introduces opaque `tqex_column_page` ownership:

- `tqex_batch_capture_column_page` shallow-captures one resident raw slot.
- `tqex_column_page_row_count`, `tqex_column_page_device_index`,
  `tqex_column_page_scalar_type`, and `tqex_column_page_resident_bytes` expose
  validated metadata.
- `tqex_batch_attach_column_page` shallow-attaches the page to a fresh batch
  after checking device and row count.
- `tqex_column_page_destroy` releases the native handle.

Capture strips dictionary provenance and copies no device payload. Attachment
copies local tensor descriptors, so later dictionary attachment or clearing
does not mutate the page. Native code treats page tensor storage as immutable.

The ABI also exports selected fixed-width and VARCHAR data. A metadata preflight
returns scalar type, selected row count, and VARCHAR byte count. A gather call
then writes dense host values/validity or offsets/bytes for the current batch
selection or explicit resident row indices. Gather is vectorized with ATen;
there are no per-row device synchronizations or C++ row loops. This is final
result transfer, not scan or append work.

All opaque handles use backend-bound RAII in the extension. Cache clear destroys
page handles while their backend and CUDA runtime are alive.

## Cold and Warm Data Flow

At source-state creation, execution derives the live snapshot and prepared scan
layout, then attempts to acquire the manifest and every required page. Any
missing page makes the whole execution cold; a query never mixes cached and
scanned raw columns.

Cold execution initializes the DuckDB scan, accumulates exact 2M-row logical
pages, uploads each raw column once, captures raw page handles before dictionary
or expression processing, and runs the normal plan consumer. Page handles and
ledger reservations remain staged in a build lease. At successful EOF and
finalization, manifest and pages publish atomically. Cancellation, errors,
budget rejection, or destruction aborts the build and releases all staged
state; ordinary admission rejection does not change query correctness.

Warm execution skips scan global/local initialization and never calls the scan
function. For each page it creates a fresh batch, attaches pages in runtime
source order, invokes the same plan-kind consumer as cold execution, and
destroys only the batch view. `native_scan_time_ns` and
`native_append_time_ns` are consequently exactly zero on a full hit; attachment
and native work count as compute.

## Admission, Eviction, and Metrics

`ResidentCacheClass::Q6_SCAN` becomes `COLUMN_PAGE`. Exact tensor payload is
reserved from the shared connection ledger before publication. Replay reserves
one maximum-page selection/workspace allowance against execution headroom.

The page registry maintains page LRU state and a manifest per domain. Only
unpinned pages may be evicted. It first evicts its own pages; resident bytes held
by dictionaries, stage scans, or joined results can cause a clean page-cache
admission miss but can never violate the 4 GiB/6 GiB ledger.

Status exposes full-query hit and reason, columns/pages requested and hit,
pages built, builds, admission rejections, evictions, resident/query/peak/
requested/available bytes, and the existing native scan/append/compute timing.

The proposed setting is `tqex_resident_column_cache=off|gpu|all`, defaulting to
`gpu`. `gpu` enables eligible pure `tqex-gpu` plans; `all` explicitly opts
`tqex-hybrid` into the same best-effort behavior. Cache availability is not a
native support requirement. Structural corruption and ABI contract violations
fail closed.

## Invalidation and Lifetime

Snapshot identity is recomputed at execution rather than prepare time. Catalog,
table, storage, device, backend, carrier, or ABI changes produce a miss; stale
unpinned pages are removed lazily. Read-write and non-autocommit scans remain
ineligible until a future design handles MVCC ownership explicitly. Thread-count
changes do not invalidate immutable page data.

`TqexClientContextState` clears the page registry before releasing its dictionary
registry, ledger, and backend references. The Q6 singleton and its clear branch
are removed after integration; unrelated stage and joined caches retain their
existing ownership while sharing the ledger.

## Delivery Phases

1. Extract shared snapshot/layout contracts and common plan-kind consumers.
2. Implement batch ABI v7 page capture/attach/metadata/destruction and selected
   fixed-width/VARCHAR gather, with CPU and CUDA lifecycle tests.
3. Add the connection registry, manifests, atomic build leases, LRU admission,
   metrics, settings, and shared-ledger tests.
4. Integrate fixed-width ungrouped and linear plans and retire the Q6 singleton.
5. Integrate grouped plans.
6. Integrate filtered and ordered plans, ROWID, and VARCHAR page admission.
7. Qualify pure-GPU warm performance, then separately qualify hybrid opt-in.

Every integration phase compares results with DuckDB, asserts childless native
ownership and zero fallback, covers tables larger than one 2M-row page, and
requires warm prepared executions to report zero scan and append time.
