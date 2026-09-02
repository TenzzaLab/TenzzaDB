# Resident Exact-Lex VARCHAR Dictionary Cache Design

## Status and objective

This design adds a connection-owned, snapshot-keyed resident dictionary for
base-table `VARCHAR` columns. It translates the old main branch's admission-
time string encoding into C++20 LibTorch/ATen so repeated SQL executions reuse
authoritative `INT32` exact-binary-lex codes instead of rebuilding raw-string
group and sort state on every query.

The first promotion targets are ClickBench 1M Q34, Q26, and Q23. The public
input remains SQL, DuckDB remains the frontend, and the complete query remains
owned by one childless TQEX plan. Cache rejection must continue through the
existing exact native raw-byte path, never through DuckDB fallback.

## Considered approaches

1. **Connection-owned column dictionary with explicit ROWID (selected).**
   Build one immutable dictionary domain per read-only table snapshot, physical
   column, binary collation, backend, and device. Fresh scans attach codes by
   explicit physical ROWID. This is the only approach that safely shares codes
   across different SQL plans and consumers.
2. **Query-local cached batches.** This avoids ROWID mapping and is useful for
   a single repeated plan, but cannot safely align filtered or multi-column
   scans and does not solve the broader ClickBench string family.
3. **Offline materialized dictionary columns.** This can be fast, but mutates
   benchmark storage, weakens transparent SQL execution, and makes cache
   invalidation an external preprocessing responsibility.

## Authoritative dictionary domain

Each finalized dictionary has an immutable `dictionary_id` and semantics
`GLOBAL_EXACT_BINARY_LEX_V1`:

- valid strings map to `INT32` codes in `[0, category_count)`;
- equality of codes is equivalent to exact equality of raw bytes;
- code order is unsigned-byte binary lexicographic order, including the
  shorter-prefix-first rule;
- SQL NULL is represented only by validity, with canonical code payload zero;
- valid empty strings, embedded NUL, `0xff`, and arbitrary UTF-8 bytes remain
  ordinary exact categories.

`dictionary_id` binds the table snapshot, physical column path, binary
collation, backend instance/library, device, dictionary ABI, and code-semantics
version. Authoritative codes may be propagated through projection and gather,
but transforms, casts, CASE results, concatenation of different domains, and
joins that cannot preserve provenance clear the domain. Every code-aware
consumer binds one domain and rejects a mismatch before interpreting codes.
The existing batch-local `dictionary_codes` hint is not authoritative.

## Snapshot and cache identity

The MVP admits only base `seq_scan` columns from autocommit connections to an
immutable/read-only attached DuckDB database. This matches the current SF1 and
ClickBench acceptance databases and avoids claiming a DML generation that
DuckDB 1.3 does not expose.

`ResidentVarcharDictionaryKey` is typed and contains catalog/table/storage
identity, physical column path, logical type, bound binary collation, device,
backend instance/library, dictionary ABI, and code-semantics version. Table
names, SQL text, query IDs, prepared-plan pointers, row counts, and statistics
are not key material. Prepared executions recompute the key. Mutable databases
miss the MVP cache; exact same-snapshot mutable reuse can be added later using
DuckDB transaction `start_time + transaction_id`.

Every build and lookup uses an explicit physical ROWID. Scan ordinal, morsel
boundaries, parallel scan order, and filtered-row position are never treated as
row identity. A finalized state stores sorted ROWIDs plus row codes/validity;
lookup uses resident `searchsorted`, exact hit validation, and `index_select`.

## Native C ABI and state machine

Add `tqex_string_dictionary_c_api.h/.cpp` with ABI v1 and opaque builder/state
and selected-export handles. The core operations are:

- `state_create_bounded(expected_rows, max_categories, max_category_bytes,
  max_live_payload_bytes, device, ...)`;
- `state_build_update_batch(batch, string_slot, rowid_slot,
  max_call_live_payload_bytes, ...)`;
- `state_finalize(max_call_live_payload_bytes, ...)`;
- `state_attach_batch(batch, string_slot, rowid_slot,
  max_call_live_payload_bytes, &code_slot, ...)`;
- `state_export_selected(codes, count, max_selected_bytes,
  max_call_live_payload_bytes, ...)` plus view/destroy;
- phase and row/category/byte/current/peak metric getters.

The state transitions `BUILDING -> FINALIZED` or `POISONED`. Build updates
accept full/pristine selections, exact resident VARCHAR TCR, and non-NULL
physical ROWIDs in any order. Finalize requires the expected visible-row count,
sorts and rejects duplicate/invalid ROWIDs, exact-deduplicates raw strings,
assigns lex ranks, and stages every final tensor before one atomic publish.
Cancellation, OOM, budget rejection, or partial scan publishes nothing.
Finalized states are immutable and may be shared by pinned readers.

The ATen algorithm uses base-257 seven-byte weighted words for stable prefix
refinement and bounded 64-byte raw equality tiles for long duplicates and
fingerprint collisions. Raw bytes are authoritative. Only component, radix-
round, byte-tile, row-chunk, and morsel loops are permitted; the hot path has no
per-row or per-byte C++ loop and no CPU string decode.

## Connection-owned registry and scan flow

Add a PIMPL registry to `TqexClientContextState`. It owns an LRU map of
immutable entries and their `shared_ptr<NativeAggregateBackend>`, so CUDA
tensors are destroyed before backend teardown. The registry mutex protects
lookup/reservation/publication only and is never held during DuckDB scan or GPU
work. Active handles pin entries; same-key builds use single-flight ownership.

The lowering records direct base-column dictionary requests and adds hidden
physical ROWID scan sources. On an eligible miss, the first query follows the
existing raw exact path while a private builder consumes the full scan. EOF
finalizes and atomically publishes. On a hit, each resident batch attaches
authoritative codes by ROWID. Cache admission is `off | auto | required`:

- `off`: existing raw path;
- `auto`: hit uses codes; eligible miss may build; ineligible or budget-
  rejected admission stays in exact native raw execution;
- `required`: intended for tests and qualification; unavailable admission
  fails with stable reason `LEX_CACHE_ADMISSION_UNAVAILABLE`.

The cache never changes engine ownership, physical child count, or fallback
counters.

## Consumer rollout

Consumers select `DICTIONARY(domain)` or `RAW` on their first morsel and never
switch mid-query.

1. **Single VARCHAR group key (Q34):** numeric-unique the global codes into
   query-dense IDs and retain `dense_to_dictionary_code` for final decode.
2. **Binary sort/Top-N (Q26):** stable sort/Top-K by lex code and decode only
   the selected window.
3. **Grouped VARCHAR MIN (Q23):** grouped `amin` on lex codes, retaining the
   winning code; SearchPhrase grouping uses the same dictionary contract.
4. **String DISTINCT:** a domain-bound code bitset/set; mixed domains fail
   closed before code pre-deduplication.
5. **Composite grouping and MAX:** treat each domain-bound VARCHAR component as
   exact INT32 code and retain its domain for output decode.

LIKE/NOT LIKE continues to inspect raw bytes. Literal equality may use a code
only after the literal is looked up in the exact same dictionary domain.

## Memory accounting and lifecycle

All resident caches share one ledger. The sum of stage-scan cache, dictionary
cache, joined/result caches, query states, active batches, prepared literals,
dictionary build/finalize workspace, growth overlap, and final selected windows
must remain at or below 6 GiB. Resident caches are capped at 4 GiB in total,
leaving at least 2 GiB execution headroom; the three ClickBench MVP columns are
additionally capped at 512 MiB.

Build update, finalize, attach, and selected export each preflight conservative
old/new overlap and workspace before allocation. Aliased code tensors are
owned and counted only by the dictionary entry. Auto budget rejection leaves
the existing entry unchanged and runs raw native; unexpected CUDA OOM aborts
the private builder and surfaces a stable error rather than silently retrying
in a questionable allocator state.

Status exposes last-query hit/reason plus cumulative hits, misses, builds,
admission rejections, evictions, resident/current/peak/requested bytes, and
requested/hit column counts. Stable reasons are `HIT`, `BUILT`, `DISABLED`,
`INELIGIBLE_SNAPSHOT`, `UNSUPPORTED_COLLATION`, `STALE_SNAPSHOT`,
`BUDGET_REJECTED`, and `BUILD_FAILED`.

## Verification and promotion

Native tests cover arbitrary morsel and ROWID order, duplicate/missing/negative
ROWIDs, incomplete builds, exact budget and budget-minus-one, retry and atomic
publication, NULL/empty/NUL/`0xff`/UTF-8/long prefixes, forced collisions,
decode round-trip, domain mismatch, CPU/CUDA parity, and C++20/C++23 builds.
Cache tests cover miss/build/hit, snapshot/device/collation invalidation,
single-flight publication, pin-safe eviction, teardown ordering, unchanged
bytes across ten hits, and raw-path success after auto rejection.

ClickBench 1M Q34/Q26/Q23 run cache-off, cold-build, and warm-hit in isolated
processes, with eight CPU cores, 6 GB DuckDB memory, two warmups, at least seven
timed executions, exact DuckDB oracle comparison, childless execution, and zero
fallback in pure-GPU and hybrid modes. Auto promotion requires Q34 and Q23 at
least 2.0x over cache-off, Q26 at least 1.25x, geometric mean at least 1.75x,
no p95 regression above 5%, and reduced launch/sync counters. This feature gate
does not weaken the project-wide requirement that every ClickBench 1M and
TPC-H SF1 query reach 2x versus both DuckDB and the old master/Python baseline.
