# Skip row-index copies for full numeric group-key batches

Baseline `57ac3ae`. When a large device batch has every row selected and
every key valid, values are already in output order. Check both masks on
device, encode the original values, and return the mapped dense IDs directly.
The exact key comparison, discovery order, group limits, and output validity
are unchanged. No persistent dictionary or cross-query state is required.

Same gfx1100 host, 99,997,497 rows, DuckDB 1.3.0, 8 threads, 6 GB. One
fresh process per sample and no warmup; timing includes SQL through Python
tuples. Engine, oracle, zero-cache and zero-fallback checks passed for all
12 samples. Each TQEX candidate beat its paired baseline, not DuckDB.

| SQL | TQEX baseline median ms | TQEX candidate median ms | Candidate-paired DuckDB median ms |
|---|---:|---:|---:|
| Q09 | 1351.24 | 1302.72 | 388.84 |
| Q10 | 1672.33 | 1629.10 | 531.22 |

Q09 baseline samples: 1351.24, 1332.70, 1358.58; candidate: 1295.70,
1308.94, 1302.72 (AB/BA/AB). Q10 baseline: 1672.33, 1667.38, 1679.79;
candidate: 1637.14, 1612.67, 1629.10 (BA/AB/BA).

Separate, untimed-for-score diagnostic builds attributed 600-614 ms (Q09)
and 542-591 ms (Q10) of baseline host wall time to key encoding and state
reservation. These are not isolated GPU kernel timings.

GPU/CPU differential tests passed for all-valid batches interleaved with
single-NULL and masked batches, compact and wide ranges, and signed extrema.
The broader numeric test selection already has three failures on the unchanged
baseline: assertions in `numeric_input_type_error_does_not_poison_unchanged_state`,
`numeric_topn_dense_ids_preserve_value_and_null_ordering`, and
`timestamp_expression_carrier_can_feed_numeric_group_key` expect a different
internal ID order. The candidate did not change those test outcomes.

SHA-256 (common planner, baseline HIP library, candidate HIP library):

```
9240fcc7379fa94e7bfe9fddf6fc1edfa8747b68fc2cf285f57ab16a00465c54
eebf780556fb0c374cf3fa0d9d45fd4ac78b262c5d7499a2276d7312b137a02c
16149c43384d06c52ef3d203422d892cb79d1ffa617141181d9934fd17b5f1ac
```
