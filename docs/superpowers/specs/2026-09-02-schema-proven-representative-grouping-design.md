# Schema-Proven Representative Grouping Design

## Goal

Reduce grouped-query work by encoding only the columns that determine group
identity and storing the remaining functionally dependent `GROUP BY` columns
as representative payload. DuckDB remains the SQL frontend; TQEX applies this
as a physical template optimization after binding and logical optimization.

The first consumer is canonical TPC-H Q10. The same mechanism must be reusable
for Q3 and Q18 and for later ClickBench templates whose dependent expressions
or columns are proven by schema and plan provenance.

## Motivation and evidence

The current Q10 StageGraph encodes all seven SQL group columns, including five
VARCHAR values. After the generic full-byte tensor fingerprint optimization,
Q10 SF1 resident pure-GPU still takes 1.889 seconds and launches approximately
207,404 kernels per query. DuckDB CPU takes 29.326 ms.

The isolated old-main implementation at `2fffdf55` groups only by
`c_custkey`, uses a representative row for the other six outputs, and completes
canonical-date, GPU-LIMIT-inclusive execution in 4.713 ms median on the same
RTX 4090. Its top-20 identities, text columns, account balance, and revenue at
DECIMAL(4) precision match DuckDB. This proves that the dominant gap is the
physical grouping template, not another small composite-fingerprint tuning.

Old-main has the same pattern in three hand-written TPC-H pipelines:

| Query | Identity key | Representative payload |
|---|---|---|
| Q3 | order key | order date, ship priority |
| Q10 | customer key | customer attributes and nation name |
| Q18 outer group | order key | customer name/key, order date/price |

## Scope

This design includes:

- preserving declared primary/unique constraints in canonical benchmark
  databases;
- reading constraints through DuckDB catalog objects during native lowering;
- deriving functional dependencies from unique keys, equality joins, and
  direct expression provenance;
- a resident representative-payload C ABI implemented with LibTorch/ATen;
- StageGraph integration for identity grouping, payload validation, final
  ordering, and selected output;
- Q10 first, then Q3 and Q18;
- Nsight and end-to-end qualification before default enablement.

This design does not:

- match query IDs, SQL text, table names, or fixed literals;
- trust column naming conventions as evidence of uniqueness;
- change whole-query ownership or allow DuckDB operator fallback;
- use Python in the query execution path;
- cache final query results;
- make 10M or SF10 part of the current acceptance gate.

## Constraint source of truth

The optimizer must consume constraints already attached to the table schema.
It must not maintain a query-specific list of primary or foreign keys.

`LogicalGet::GetTable()` resolves to a `TableCatalogEntry`; its
`GetConstraints()` collection is the authoritative lowering-time source for
`UniqueConstraint` and primary-key membership. Direct table-column provenance
comes from the bound scan and projection bindings already used by the native
lowerers.

The canonical TPC-H preparation flow currently calls DuckDB `dbgen`, whose
generated tables retain NOT NULL constraints but omit primary keys. After
`dbgen`, `prepare_tpch.py` must install the standard schema primary keys with
`ALTER TABLE ... ADD PRIMARY KEY`, which DuckDB 1.3 supports. The canonical
keys are:

- `region(r_regionkey)`;
- `nation(n_nationkey)`;
- `part(p_partkey)`;
- `supplier(s_suppkey)`;
- `customer(c_custkey)`;
- `orders(o_orderkey)`;
- `partsupp(ps_partkey, ps_suppkey)`;
- `lineitem(l_orderkey, l_linenumber)`.

DuckDB 1.3 does not support adding a foreign key with `ALTER TABLE` after
generation. Foreign-key declarations are not required for the initial
optimization: equality-join provenance plus uniqueness of the referenced side
is enough to propagate a determinant. Any repository DDL or metadata import
that already contains foreign keys should preserve and expose them, but the
optimizer never assumes an undeclared FK solely from names.

Existing databases without the keys remain valid. They use runtime exact
validation or the full-key path until rebuilt or explicitly migrated.

The canonical ClickBench loader must preserve declared keys in the same way.
For the current 1M data, `WatchID` has been measured as unique. The loader may
install `PRIMARY KEY (WatchID)` only after validating
`count(*) = count(DISTINCT WatchID)` for the imported artifact. Once present in
the DuckDB catalog, the optimizer treats it exactly like any other enforced
key. Other ClickBench optimizations come from declared constraints or
deterministic expression provenance, such as
`ClientIP -> ClientIP - constant`, not from unverified data properties.

## Functional-dependency decision

Native lowering produces a `NativeRepresentativeGroupingDecision`:

```cpp
enum class NativeRepresentativePayloadMode : uint8_t {
    NONE,
    PROVEN_DETERMINANT,
    RUNTIME_EXACT,
};

struct NativeRepresentativeGroupingDecision {
    vector<idx_t> identity_group_positions;
    vector<idx_t> payload_group_positions;
    NativeRepresentativePayloadMode mode;
};
```

The decision is based on `StageColumnOrigin` records containing leaf, physical
scan column, and bound-column identity. The rule computes a closure from:

1. direct columns in a declared UNIQUE or PRIMARY KEY;
2. every direct column from the same unique table row;
3. INNER equality joins whose target side is unique on the complete join key;
4. deterministic, identity-preserving casts or explicitly supported pure
   expressions;
5. fanout joins, which may duplicate a determinant and its payload but do not
   change the dependency.

`PROVEN_DETERMINANT` is selected only when this closure covers every payload
group expression. `RUNTIME_EXACT` is allowed for a structurally recognized
template with one unambiguous numeric identity anchor when catalog proof is
missing. Otherwise the decision is `NONE`, and the current complete composite
key remains unchanged.

For Q10, `customer.c_custkey` determines the customer row. The customer row
determines `c_nationkey`, and the unique nation join determines `n_name`.
Orders and lineitem fanout repeat those values. Therefore the seven SQL group
columns have one identity key and six representative payloads.

## StageGraph contract

`NativeGroupEncodeStageSpec` gains explicit identity and payload roles:

```cpp
NativeGroupEncodeStageSpec(
    NativeStateId state_id,
    vector<NativeSlotId> identity_key_slots,
    vector<NativeSlotId> representative_payload_slots,
    NativeRepresentativePayloadMode representative_mode,
    NativeSlotId group_id_slot,
    uint64_t max_groups);
```

The existing constructor remains as a delegating compatibility surface: every
old key slot is an identity key, payload is empty, and mode is `NONE`.

Validation requires:

- at least one identity slot;
- identity and payload slots are unique and disjoint;
- the GROUP_ENCODE node inputs equal their ordered union;
- non-empty payload requires `PROVEN_DETERMINANT` or `RUNTIME_EXACT`;
- initial identity carriers are INT32 or INT64;
- payload supports INT32, INT64, DATE, TIMESTAMP, INT64-backed DECIMAL, BOOL,
  and VARCHAR;
- public projection and ordering may reference identity, representative
  payload, or aggregate outputs;
- unsupported types, collations, derived payloads, or ambiguous provenance use
  the complete-key path.

No query-specific node kind is added.

## Representative payload C ABI

Add:

- `native/include/tqex_representative_payload_c_api.h`;
- `native/src/tqex_representative_payload_c_api.cpp`;
- `NativeRepresentativePayloadProgram` in the DuckDB extension loader.

The state owns one dense row per discovered identity group and exposes:

```c
state_create_bounded(...);
state_capture_batch(...);
state_finalize_validation(...);
state_export_dense_component(...);
state_export_dense_string_component(...);
active_group_count(...);
current_string_bytes(...);
current_live_payload_bytes(...);
peak_live_payload_bytes(...);
state_destroy(...);
```

`capture_batch` receives the resident batch, selected group-id slot, payload
slots, active group count, and a per-call live-memory allowance. It never
copies complete columns or row IDs to the host.

## Tensor data path

Hot-path operators follow these rules:

- no row-count-dependent C++ loop;
- no per-row C++ branch;
- at most eight fixed metadata components may use a short host loop;
- positions are computed in batches and data is moved in batches;
- intermediate positions are reused instead of recomputed;
- a data-dependent host decision is deferred to finalization when possible.

Per morsel:

1. gather selected `group_ids`;
2. use `scatter_reduce(amin)` to find the first selected row for each newly
   discovered dense ID;
3. gather numeric payload once with `index_select` and append to geometric
   dense arenas;
4. for VARCHAR, compute lengths, prefix sums, row owners, source positions,
   and destination positions, then perform one batched byte gather/copy;
5. gather the representative payload for every selected row;
6. compare validity and numeric payload in tensors;
7. compare VARCHAR with ragged byte positions and scatter mismatch counts;
8. OR mismatches into a resident violation tensor.

`RUNTIME_EXACT` performs no `.item()` per morsel. One
`state_finalize_validation()` synchronization occurs after all input is
consumed and before ordering or public output. A violation produces a stable
native execution error; no partially merged result is published. A future
retry may choose the complete-key plan at prepare time, but execution never
splices or silently falls back to DuckDB.

NULL payloads compare equal only to NULL. A valid zero or empty string remains
distinct. VARCHAR identity is raw bytes, including embedded NUL and `0xff`.

## Runtime and output

`InitializeGroups` creates the normal identity-key encoder and, when payload is
present, the representative program. `UpdateGroups` executes:

```text
identity encode
  -> representative capture/validation
  -> grouped aggregate update
```

`FinalizeOutput` finalizes representative validation before aggregate ordering.
Identity components use the existing group-key export; payload components use
representative dense export with the selected dense IDs. Only the bounded final
window moves to DuckDB result values.

Memory accounting includes:

- representative fixed-width and VARCHAR arenas;
- arena-growth old/new overlap;
- first-position and gather workspace;
- ragged VARCHAR validation positions and mismatch tensors;
- the resident violation flag;
- all already-live hash, group-key, grouped-aggregate, batch, and literal
  payload.

Budget rejection occurs before state mutation. A failure after arena
publication poisons the representative state exactly like existing bounded
native states.

## Template integration

The first template is the existing structural seven-key revenue StageGraph.
It already identifies the entity key group position without QID, table, or
column-name matching. With schema proof, that slot becomes the identity and
the other six group slots become payload. With no catalog proof, the same
template may use `RUNTIME_EXACT`. Structural near misses keep the full
composite path.

After Q10 qualification:

- Q3 uses order key identity plus order-date/priority payload;
- Q18 changes only its outer group to order-key identity plus four payloads;
- other StageGraphs use the same FD decision helper only when their provenance
  closes exactly;
- ClickBench deterministic-expression templates may store derived payload but
  single-table high-cardinality keys remain exact.

## Fusion policy

The initial representative operator is pure ATen. Nsight determines whether
its fixed-width first-position/gather/compare/violation sequence remains
launch-bound. If so, a PyTorch AOTInductor provider may fuse that fixed-shape
subgraph.

The production fusion mechanism is an offline-generated AOTInductor `.pt2`
package loaded by the C++ `AOTIModelPackageLoader`. Python is build-time only;
query execution remains C++/LibTorch-owned. VARCHAR ragged comparison stays on
the exact ATen path until a dynamic-byte provider proves correctness and
performance.

Fusion uses `off|auto|required`:

- `off`: representative ATen baseline;
- `auto`: only a template/artifact/device/shape combination with recorded
  alternating benchmark improvement;
- `required`: missing or incompatible artifact fails with a stable reason.

CUDA Graph is not combined with the first fusion experiment. It is considered
only after the provider is correct and faster, with connection-owned fixed
storage and shape buckets.

## Verification

The new C ABI test matrix covers CPU and real CUDA:

- same-morsel and cross-morsel first discovery;
- selection subsets and repeated groups;
- INT32/INT64/DATE/TIMESTAMP/DECIMAL/BOOL payload;
- NULL versus valid zero or empty string;
- embedded NUL, `0xff`, UTF-8, and long shared prefixes;
- same identity with different payload and deferred exact violation;
- exact and minus-one live/string/group budgets;
- arena growth, pre-mutation retry, and post-mutation poison;
- selected dense component export;
- source guards prohibiting row/group loops in tensor hot paths.

StageGraph tests cover validator rejection, plan lifetime, arbitrary schema and
bound literals, no QID/table/column/literal matching, and full-key fallback.

End-to-end gates for each enabled template are:

1. exact DuckDB oracle;
2. childless required-native execution;
3. zero fallback;
4. CPU, pure-GPU, and hybrid correctness;
5. read-only resident benchmark with at most eight CPU cores and 6 GB per
   DuckDB connection;
6. Nsight launch, synchronization, memcpy, kernel-time, and wall-time report;
7. comparison with both isolated old-main and DuckDB when those baselines are
   executable;
8. no regression in all affected TPC-H and ClickBench queries.

The current acceptance remains all 22 TPC-H SF1 and all 43 ClickBench 1M
queries, separately in pure-GPU and hybrid modes, with every query at least 2x
faster than both required baselines. Q10 success alone cannot complete the
goal.

## Rollout order

1. Preserve TPC-H primary keys during canonical database preparation and add a
   catalog-constraint test.
2. Validate and preserve the canonical ClickBench `WatchID` key during import.
3. Implement and independently test the representative payload C ABI.
4. Extend StageGraph specification, validation, dynamic loading, and memory
   accounting.
5. Enable the structural Q10 template with proven or runtime-exact mode.
6. Verify Q10 correctness, old-main/DuckDB baselines, and Nsight improvement.
7. Extend the same rule to Q3 and Q18.
8. Run affected-query and full-workload profiling matrices, including
   ClickBench WatchID-based opportunities.
9. Profile the representative operator and add AOTInductor only if the ATen
   sequence remains a measured bottleneck.
