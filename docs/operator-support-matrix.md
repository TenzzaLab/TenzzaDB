# Operator Support Matrix

This matrix is the 1-to-1 reference for every execution tier, DuckDB `v1.3.0` / `v2.0.1` / `.tzdb` / Parquet / Vortex storage encoding, all **12 pure-C11 ABI headers** (`engine/include/tenzza_*.h`) and **199 exported `tenzza_*` C ABI symbols**, the **27-slot** pure storage vtable (`TenzzaColumnStoreAPI`), the **5 active TileLang AOT kernels** (`engine/tilelang/`), diagnostic/utility SQL table functions (**26-column** `tenzza_status()`, **9-column** `tenzza_storage_stats()`, **16-column** `tenzza_scheduler_stats()`, **8-column** `tenzza_admission_stats()`, **10-column** `tenzza_engine_info()`, and **5-column** `tenzza_install_engine(...)`), `SET tenzza_morsel_rows`, `SET tenzza_disable_specializations` / `TENZZA_DISABLE_SPECIALIZATIONS=1`, and `--require-native` fail-closed support codes in **TenzzaDB**.

For architectural context, see [Architecture](architecture.md). For CLI/Python API usage, see [SQL Interface](sql-interface.md).

---

## 1. Execution Tiers & Observability (`tenzza_status()` + `tenzza_storage_stats()`)

TenzzaDB executes SQL across a **4-Tier Performance Architecture** compiled cleanly into pure-native `libtenzza_engine.so` (zero third-party tensor runtime dependencies; planned `libtenzza_engine.dylib` for Apple Silicon Metal):

| Tier | `kernel_tier` | Scope & Engines |
|---|---|---|
| **Tier 1** | `tier1` | High-performance general GPU operators: branch-free primitives (`engine/runtime/primitives_*.hip`), micro-tiled bytecode EXPR VM (`E3`/`E4`, 87/87 opcodes incl. `DECIMAL128`), flat String `S2`, 2-pass variable-length Unicode Case (`str.unicode_case_2pass`), unified GPU PikeVM/Thompson NFA Regex (`str.regex_nfa`), general GroupBy (`A4`–`A6`), `STRING_AGG`/`LIST_AGG`/`ARRAY_AGG` (`agg.string_list_t1`), multi-point `QUANTILE`/`MODE` (`agg.multi_quantile_mode_t1`), Hash Join (`J2`/`J3`/`J5`/`J6` + skew-resilient 1:N expansion), `O(N log N + K)` Sort-Merge Range Join (`join.j7_sort_merge_range`), `ASOF JOIN` (`join.j8_asof`), unbounded multi-key GPU Sort, 100% Standard SQL Window (`window.general_t1`: bounded `RANGE`/`GROUPS`/`EXCLUDE`/`IGNORE NULLS`/`FILTER`), and SetOps (`UNION`/`INTERSECT`/`EXCEPT`). |
| **Tier 2** | `tier2` | Compressed-domain & encoding-aware specializations: `COL_FIXED_COMP` / `COL_VARCHAR_NATIVE_COMP`, `TinyAlu` (`E0`), domain lift (`E1` + M2 `TransientDict`), GroupBy (`A0`–`A3`/`A7`/`A8` + 3 relocated resident fixed-agg fast paths), String `S1`/`S4`/`S5`, Join `J1`/`J4` (SIP Bloom), and M5 4-axis orthogonal AOT fusion. |
| **Tier 3** | `tilelang` | Offline build-time AOT TileLang kernels (`engine/tilelang/fused_ops.py` -> `generated_kernels.{hpp,cu,hip}`), zero runtime Python/TVM dependency, byte-exact verified via `check_tilelang_codegen.py --verify-codegen`. |
| **Tier 4** | `jit` *(M7)* | Runtime pure-C++ async Whole-Stage JIT (`dlopen` `libnvrtc`/`libhiprtc`, 0 ms cold fallback, literal-free structural signature). |
| **Fallback** | `duckdb_fallback` | Unmodified DuckDB 1.3.0 CPU execution (`selected_engine = "duckdb"`, `physical_variant = "duckdb"`). |

### Diagnostic & Utility SQL Table Functions (`tenzza_status()`, `tenzza_storage_stats()`, `tenzza_scheduler_stats()`, `tenzza_admission_stats()`, `tenzza_engine_info()`, `tenzza_install_engine(...)`)

All inspection table functions are strictly **read-only / non-mutating** and hook-exempt (`0` `dlopen` before engine initialization):
- **`tenzza_status()` (26 columns)**: `extension_version`, `execution_mode`, `required`, `device`, `engine_loaded`, `gpu_available`, `gpu_device_count`, `active_cpu_threads`, `max_cpu_cores` (dynamic `std::thread::hardware_concurrency()`, respecting `TENZZA_MAX_CPU_THREADS`), `native_query_executions`, `cpu_fallback_executions`, `native_physical_children`, `selected_engine` (`"tenzza"` or `"duckdb"`), `physical_variant`, `kernel_tier`, `operator_family`, `support_code`, `support_message`, `expression_fusion_policy`, `expression_fusion_selected`, `captured_plans`, `last_plan_json`, `native_scan_time_ns`, `native_append_time_ns`, `native_compute_time_ns`, `last_error`.
- **`tenzza_storage_stats()` (9 columns)**: `rg_pruned`, `rg_loaded`, `col_layout`, `compressed_segs_loaded`, `rg_scan_fallback_count`, `eviction_count`, `resident_bytes`, `storage_backend` (`duckdb`/`tzdb`/`parquet`/`vortex`), `io_transport` (`gds`/`io_uring`/`pread`).
- **`tenzza_scheduler_stats()` (16 columns)**: `scheduler_policy`, `active_scheduler`, `gpu_scheduler_available`, `io_transport`, `gpu_queries_executed`, `cpu_queries_executed`, `gpu_fallback_to_cpu_count`, `last_fallback_reason`, `waves_executed`, `subpages_read`, `subpages_skipped`, `coalesced_ios`, `ring_wait_us`, `spill_bytes`, `unspill_bytes`, `vram_pool_bytes`.
- **`tenzza_admission_stats()` (8 columns)**: `fast_lane_admitted`, `heavy_lane_admitted`, `morsel_spill_admitted`, `queued_waiters`, `total_wait_events`, `cancelled_while_waiting`, `active_grants`, `reserved_vram_bytes` (live per-device VRAM-aware `GpuAdmissionGate` telemetry).
- **`tenzza_engine_info()` (10 columns)**: `engine_mode`, `backend`, `readiness_code`, `engine_loaded`, `engine_path`, `expected_abi`, `loaded_abi`, `device_name`, `total_vram_bytes`, `install_hint` (strictly observer-safe packaging, ABI, and readiness view).
- **`CALL tenzza_install_engine([backend := 'auto', local_path := NULL, force := false, verify_checksum := true])` (5 columns)**: `status`, `backend`, `abi_version`, `installed_path`, `active_in_session` (hook-exempt explicit online SHA-256 + RSA-2048 verified or offline `local_path` GPU engine installer).
- **`SET tenzza_morsel_rows = <N>`**: Controls adaptive vs explicit MorselPipeline streaming (`0` = automatic adaptive VRAM-resident whole-table fast path when the working set fits in VRAM, `> 0` = explicit morsel row size override for multi-stream MorselPipeline execution).
- **`SET tenzza_disable_specializations = true` / `TENZZA_DISABLE_SPECIALIZATIONS=1` (`AC-M4.5` Red-Line Switch)**: Forces every relational operator to bypass all Tier-2 specialized fast paths (`res_fixed_*`, `A0`–`A3`/`A7`/`A8`, `LocalDict`/ZeroMat/Bloom/SIP, `J1`/`J4`, `E0`/`E1`/`E2`, `S1`/`S4`/`S5`, storage metadata shortcuts, fused string chains, and QUALIFY Top-K shortcut) and execute purely on Tier-1 general GPU engines (`A4`/`A5`, `J2`/`J3`/`J7`/`J8`, `E3`/`E4`, `S2`/`str.regex_nfa`/`str.unicode_case_2pass`, `window.general_t1`). Executed Tier-1 variants are recorded transparently in `tenzza_status()` and `tenzza_last_profile_json()`.

---

## 2. Compressed Storage Layouts & Encodings

| Format / Layout | Supported Encodings & Acceleration | Fail-Closed Guards |
|---|---|---|
| **`COL_FIXED_COMP` (`DuckDB` / `.tzdb`)** | Persistent `Constant`, `RLE` (`!seg_has_null`-gated run shortcuts), 4-mode `BitPacking` (`CONSTANT`, `CONSTANT_DELTA`, `FOR`, `DELTA_FOR`), `Uncompressed`, per-segment validity bitmaps, `< 1 ms` ZoneMap RowGroup pruning | Per-RowGroup fail-closed fallback on `ALP`, `ALPRD`, `ROARING` validity, `CHIMP`, `PATAS`, or transient segments |
| **`COL_VARCHAR_NATIVE_COMP` (`DuckDB` / `.tzdb`)** | Raw bitpacked `LocalDict` (GPU-precomputed `local_entry_weights`), register-only early-exit `FSST` (`sym_len` byte `STRLEN` vs `sym_utf8_len` UTF-8 `LENGTH`), backwards in-block `Uncompressed`, `.tzdb` `VARCHAR_SORTED_FC_DICT` & `VARCHAR_DICT_SUBSTREAM` | Per-segment fail-closed flat fallback on `> 4 KB` overflow strings; fail-closed on non-binary collations (`COLLATE NOCASE`) |
| **`.tzdb` v2 (`TZDB0001` / `TZMB` / `TZFT`)** | Byte-exact columnar archive (`flags=0x0`, `emit_agg_stats=false`), column-indexed lazy footer, double-buffered pinned-ring streaming (`upload_tzdb_{fixed,varchar}_stream`), GPU outer codecs (`LZ4_RAW`, `SNAPPY`, `RANS_32`, `LZ4_RANS`, GPU `ZSTD`, optional `libnvcomp`) | Strict checksum/bounds verification (`TENZZA_DIRECT_VERIFY_ALL_BLOCKS=1` for per-block DuckDB checksum mode) |
| **`ParquetDirectAdapter`** | Direct zero-ingest local Parquet `DATA_PAGE_V1/V2`, `< 1 ms` Footer/ColumnIndex pruning, `PLAIN`/`RLE_DICTIONARY`/`DELTA_BINARY_PACKED`, batched GPU `SNAPPY`/`LZ4_RAW` decode (`tenzza_codec_decompress_batch`) | Fail-closed on remote FS, encrypted Parquet, `hive_partitioning`, `union_by_name`, `INT96` |
| **`VortexDirectAdapter`** | `read_vortex('<path>.vortex')` zero-dep C++11 FlatBuffers reader mapping FastLanes (`BitPacking`/`FOR`/`Delta`/`RLE`/`Constant`) + `FSST` directly into GPU compressed layouts | Fails closed cleanly on unsupported layouts |

---

## 3. Exactly 12 Pure-C11 ABI Headers (`engine/include/tenzza_*.h`) — 199 Exports

All 12 headers compile cleanly under `gcc -std=c11 -Wall -Wextra -Werror -Wstrict-prototypes -Wpedantic`, `g++ -std=c++11`, `g++ -std=c++20`, and `g++ -std=c++23`, with zero vendor CUDA/HIP/CUB/rocPRIM/DuckDB C++ types (`typedef void *TenzzaStream;`).

### 3.1 `tenzza_version.h` (4 exports)
- Types: `TENZZA_ABI_VERSION` (`1u`), `TENZZA_ABI_MINOR` (`6u`), `TenzzaStatus` (incl. `TENZZA_ERR_CANCELLED = -11`), `TenzzaBackendKind` (`TENZZA_BACKEND_UNKNOWN=0`, `TENZZA_BACKEND_CUDA=1`, `TENZZA_BACKEND_ROCM=2`, `TENZZA_BACKEND_METAL=3`), `TenzzaDeviceInfo` (incl. `uint8_t unified_memory`).
- Exports: `tenzza_device_count`, `tenzza_device_available`, `tenzza_device_info`, `tenzza_warmup_runtime`.

### 3.2 `tenzza_types.h` (core pure-C data model)
- Types: `TenzzaStream` (`void*`), `TenzzaDType` (`TENZZA_DTYPE_*`), `TenzzaColumnStorageKind` (`TENZZA_STORAGE_*`), `TenzzaOrderFlags` (`TENZZA_ORDER_*`), 160-byte `TenzzaColumnView` (M2 unified IR + Phase 4 additive storage kinds: `VARCHAR_DICT_TRANSIENT`, `NESTED_{LIST,STRUCT,MAP}`, `FIXED_VECTOR`, `TENZZA_STORAGE_FIXED_DICT_TRANSIENT=9`, `TENZZA_STORAGE_TRANSIENT_RLE=10`) (`d_data`, `d_offs`, `d_lens`, `d_valid_bits`, `store_table_hash`, `store_table_rows`, `store_col_idx`, `d_indexed_row_ids`), `TenzzaTableDesc`, `TenzzaI128`, `TenzzaColKey`, unified `TenzzaPredOp` (`TENZZA_PRED_EQ=0`..`TENZZA_PRED_IN=6`), `TenzzaIntTransform`, `TenzzaFixedPred`.

### 3.3 `tenzza_tzdb_format.h` (byte-exact `.tzdb` wire layout)
- Guard `TENZZA_TZDB_FORMAT_H`; byte-exact `TZDB0001`/`TZMB`/`TZFT` header, stripe, footer, and substream structures with compile-time C11/C++11 size assertions.

### 3.4 `tenzza_primitives_api.h` (79 exports)
- Tensor primitives (17): `tenzza_prim_abi_version`, `tenzza_prim_gather`, `tenzza_prim_select_nonzero`, `tenzza_prim_prefix_sum`, `tenzza_prim_radix_sort`, `tenzza_prim_merge_sort`, `tenzza_prim_rle_unique`, `tenzza_prim_binary_search`, `tenzza_prim_repeat_interleave`, `tenzza_prim_reduce_by_key`, `tenzza_prim_histogram_scatter`, `tenzza_prim_elementwise_where`, `tenzza_prim_compress_string`, `tenzza_prim_scatter_bool`, `tenzza_prim_fill_spans_u32`, `tenzza_prim_pack_bool_to_bitmask`, `tenzza_prim_compose_row_ids`.
- Device & memory pool helpers (11): `tenzza_device_alloc`, `tenzza_device_free`, `tenzza_memcpy_h2d`, `tenzza_memcpy_d2h`, `tenzza_memcpy_d2h_batch`, `tenzza_device_memset`, `tenzza_device_sync`, `tenzza_device_vram_stats`, `tenzza_pool_trim`, `tenzza_pool_idle_bytes`, `tenzza_device_wrap_host_uma`.
- Base128 leases (2): `tenzza_base128_acquire`, `tenzza_base128_retire`.
- M2 MemoryArbitrator & HostSpillManager (10): `tenzza_mem_begin_query`, `tenzza_mem_end_query`, `tenzza_mem_alloc_for_query`, `tenzza_mem_free_for_query`, `tenzza_mem_arbitrator_stats`, `tenzza_mem_set_budget`, `tenzza_mem_reclaim`, `tenzza_host_spill_out`, `tenzza_host_spill_in`, `tenzza_host_spill_release`.
- M2 GpuProfiler (9): `tenzza_profiler_set_enabled`, `tenzza_profiler_is_enabled`, `tenzza_profiler_begin_query`, `tenzza_profiler_end_query`, `tenzza_profiler_record_node`, `tenzza_profiler_begin_gpu_span`, `tenzza_profiler_end_gpu_span`, `tenzza_profiler_get_nodes`, `tenzza_profiler_destroy`.
- M2 Native Nested & Fixed-Vector primitives (4): `tenzza_prim_gather_nested_column`, `tenzza_prim_free_nested_column`, `tenzza_prim_nested_encode_sort_key`, `tenzza_prim_hash_nested_column`.
- M3 Cooperative CancellationToken (6; `TENZZA_PRIM_ERR_CANCELLED = -7`): `tenzza_cancel_token_create`, `tenzza_cancel_token_trigger`, `tenzza_cancel_token_is_cancelled`, `tenzza_cancel_token_device_flag`, `tenzza_cancel_token_bind_thread`, `tenzza_cancel_token_destroy`.
- Runtime native specialization policy (2): `tenzza_runtime_set_disable_specializations_thread`, `tenzza_runtime_get_disable_specializations_thread`.
- M3 VRAM-Aware GpuAdmissionGate (3; `TenzzaAdmissionRequest`, `TenzzaAdmissionGrant`, `TenzzaAdmissionStats`): `tenzza_admission_acquire`, `tenzza_admission_release`, `tenzza_admission_stats`.
- M3 MorselPipeline & Multi-Stream StreamRing (6; `TenzzaMorselPlan`, `TenzzaMorselRange`): `tenzza_morsel_plan_compute`, `tenzza_stream_ring_create`, `tenzza_stream_ring_get_stream`, `tenzza_stream_ring_record_and_wait`, `tenzza_stream_ring_sync_all`, `tenzza_stream_ring_destroy`.
- M3 Fast Pinned D2H Batch Transfer (1): `tenzza_memcpy_d2h_pinned_batch`.
- GPU-Based Scheduler (8; `TENZZA_PRIM_ERR_IO = -8`, `TENZZA_PRIM_ERR_UNSUPPORTED = -9`, `TenzzaGpuSchedulerCaps`, `TenzzaGpuSchedulerConfig`, `TenzzaGpuSchedulerStats`, `TenzzaGpuSchedScanAggDesc`, `TenzzaGpuSchedSipProbeDesc`, `TenzzaGpuSchedSpillAggDesc`, `TenzzaGpuSchedulerStageReq`, `TenzzaGpuSchedulerStageResult`): `tenzza_gpu_scheduler_probe`, `tenzza_gpu_scheduler_create`, `tenzza_gpu_scheduler_destroy`, `tenzza_gpu_scheduler_exec_scan_agg`, `tenzza_gpu_scheduler_exec_sip_probe`, `tenzza_gpu_scheduler_exec_spill_agg`, `tenzza_gpu_scheduler_exec_stage`, `tenzza_gpu_scheduler_stats`.

### 3.5 `tenzza_storage_api.h` (26 standalone exports + exact 27-slot `TenzzaColumnStoreAPI`)
- **Pure storage/cache/codec vtable ONLY — 0 operator/scan slots!**
- Exact 27 `TenzzaColumnStoreAPI` slots (`[0..26]`): `has_col`, `upload_fixed`, `upload_varchar_flat`, `upload_varchar_comp`, `clear_all`, `resident_bytes`, `dict_builder_create`, `dict_builder_push_dict_seg`, `dict_builder_push_fsst_seg`, `dict_builder_push_flat_rows`, `dict_builder_mark_nulls`, `dict_builder_finish`, `dict_builder_destroy`, `upload_fixed_comp`, `upload_varchar_native_comp`, `get_storage_stats`, `gpu_decompress_batch`, `arena_pool_stats`, `invalidate_table`, `evict_to_free`, `set_table_pinned`, `pinned_bytes`, `warmup_runtime`, `upload_tzdb_fixed_col`, `upload_tzdb_varchar_col`, `upload_tzdb_fixed_stream`, `upload_tzdb_varchar_stream`.
- Exports (26 standalone): `tenzza_codec_probe`, `tenzza_codec_decompress_batch`, `tenzza_codec_compress_batch`, `tenzza_tzdb_encode_fixed_batch`, `tenzza_tzdb_encode_varchar_rg`, `tenzza_tzdb_decode_fixed_batch`, `tenzza_tzdb_decode_varchar_batch`, `tenzza_tzdb_compress_outer_blob`, `tenzza_cpu_block_decompress`, `tenzza_cpu_tzdb_decompress_outer`, `tenzza_cpu_tzdb_decode_fixed_chunk`, `tenzza_cpu_tzdb_decode_varchar_chunk`, `tenzza_storage_column_store_api`, `tenzza_storage_arena_pool_stats`, `tenzza_storage_local_dict_weights_prepare`, `tenzza_storage_local_dict_weights_materialize`, `tenzza_storage_local_dict_weights_destroy`, M6 `.tzdb` Delta & 3-tier Lakehouse I/O (`tenzza_tzdb_delta_mask_filter_bits`, `tenzza_tzdb_delta_build_alive_row_ids`, `tenzza_lakehouse_io_probe_transport`, `tenzza_lakehouse_io_read_batch`, `tenzza_lakehouse_io_release_fd`, `tenzza_parquet_decode_page_batch`), plus Phase 4 Stream-While-Populate RG ingestion (`tenzza_storage_begin_rg_ingest`, `tenzza_storage_publish_rg_chunk`, `tenzza_storage_commit_rg_ingest`).

### 3.6 `tenzza_expr_api.h` (22 exports — EXPR Engine `E0`–`E5`, M5 TinyAlu, M6 JSON/TZDB, M7 Async JIT, Phase 4 StageIR SQL Fusion)
- Complete 87/87 opcodes (`TENZZA_EOP_*`, `TENZZA_EXPR_OPCODE_COUNT = 87u`, incl. `DECIMAL128_{ADD,SUB,MUL,DIV}`), `< 2 KB` `TenzzaExprProgramDesc`, `TENZZA_EXPR_FLAG_USES_INT128` / `TENZZA_EXPR_FLAG_PRODUCES_VARCHAR` / `TENZZA_EXPR_FLAG_DISABLE_SPECIALIZATIONS`.
- Exports: `tenzza_expr_abi_version`, `tenzza_expr_eval_lift`, `tenzza_expr_eval_aot`, `tenzza_expr_eval_vm`, `tenzza_expr_eval_microtile`, `tenzza_expr_eval_in_list`, `tenzza_expr_eval_strftime`, `tenzza_expr_eval_try_cast_varchar`, `tenzza_expr_eval_transient_dict_string`, `tenzza_dict_canonicalize`, `tenzza_dict_materialize_flat`, M5 zero-CALL TinyAlu (`tenzza_expr_eval_tiny_alu`), SIP Bloom bitmask fusion (`tenzza_expr_eval_bitmask_sip`), M6/M7 GPU JSON/TZDB & async whole-stage JIT (`tenzza_expr_eval_json`, `tenzza_expr_eval_tzdb_zone`, `tenzza_expr_jit_compute_signature`, `tenzza_expr_jit_eval`, `tenzza_expr_jit_stats`, `tenzza_expr_jit_clear_cache`), plus Phase 4 additive StageIR SQL fusion (`tenzza_stage_exec_post_agg_topk`, `tenzza_stage_exec_hash_build`, `tenzza_stage_exec_multi_sink`).

### 3.7 `tenzza_string_api.h` (25 exports — String Engine `S1`–`S5`, M4 Unicode Case & NFA Regex, M5 ShortStrKey128)
- Exports: `tenzza_string_abi_version`, `tenzza_string_eval_compressed`, `tenzza_string_eval_compressed_capture`, `tenzza_string_eval_flat`, `tenzza_string_eval_flat_capture`, `tenzza_string_radix257_keys`, `tenzza_string_radix257_compare`, `tenzza_string_lex_dict_eval`, `tenzza_string_lex_dict_eval_capture`, `tenzza_string_bloom_topk`, `tenzza_string_local_dict_count_pred`, `tenzza_string_local_dict_slice_group_agg`, `tenzza_string_concat`, `tenzza_string_replace_split`, `tenzza_string_regexp`, `tenzza_string_case_when`, `tenzza_string_cast_int_to_varchar`, `tenzza_string_cast_typed_to_varchar`, `tenzza_string_regexp_replace`, `tenzza_string_fused_chain`, `tenzza_string_eval_pred_bitmask`, M4 Tier-1 general exports (`tenzza_string_unicode_case_2pass`, `tenzza_string_regex_nfa_validate`, `tenzza_string_regex_nfa_eval`), plus M5 15-byte inline key packing (`tenzza_string_pack_short_key128`).

### 3.8 `tenzza_agg_api.h` (12 exports — GroupBy `A0`–`A8`, M4 String/List/Multi-Quantile/Mode, M5 L2-Radix Bitmask Distinct)
- Exports: `tenzza_agg_abi_version`, `tenzza_agg_eval`, `tenzza_agg_eval_fused`, `tenzza_agg_eval_fused_sip`, `tenzza_agg_eval_ext`, the 3 relocated resident fixed-agg fast paths (`tenzza_agg_res_fixed_multi`, `tenzza_agg_res_fixed_count_topn`, `tenzza_agg_res_distinct_i64`), M4 Tier-1 general exports (`tenzza_agg_string_list_eval`, `tenzza_agg_multi_quantile_mode_eval`, `tenzza_agg_free_nested_output`), plus M5 single-pass L2-radix bitmask distinct (`tenzza_agg_l2_radix_bitmask_eval`).

### 3.9 `tenzza_join_api.h` (11 exports — Hash Join `J1`–`J8`, SIP Bloom & M5 Partitioned Zero-Mat Join-Agg)
- Exports: `tenzza_join_abi_version`, `tenzza_join_core_eval`, `tenzza_join_chained_probe`, `tenzza_join_spec_eval`, `tenzza_join_bloom_build`, `tenzza_join_bloom_destroy`, `tenzza_join_bloom_probe_bitmask`, M4 Tier-1 general exports (`tenzza_join_range_sort_merge`, `tenzza_join_asof_eval`, `tenzza_join_skew_expand_eval`), plus M5 partitioned zero-mat join-agg (`tenzza_join_partitioned_zeromat_eval`).

### 3.10 `tenzza_sort_api.h` (5 exports — Multi-Key GPU Sort, Top-N & M5 TinyAlu Top-N)
- Exports: `tenzza_sort_abi_version`, `tenzza_sort_multi_key`, `tenzza_sort_multi_key_filtered`, `tenzza_sort_multi_key_expr_filtered`, plus M5 zero-mat TinyAlu sort-key Top-N (`tenzza_sort_tiny_alu_topn`).

### 3.11 `tenzza_window_api.h` (7 exports — Window, QUALIFY Top-K & M4 100% Standard SQL Window)
- Exports: `tenzza_window_abi_version`, `tenzza_window_eval`, `tenzza_window_eval_batch`, `tenzza_window_eval_frames`, `tenzza_window_eval_bounded`, `tenzza_window_qualify_topk`, plus M4 Tier-1 general export (`TenzzaWindowExtFrameSpec`, `TenzzaWindowExcludeKind`): `tenzza_window_eval_general`.

### 3.12 `tenzza_setop_api.h` (3 active + 5 M6 contract-locked exports — SetOps, Filter/Project & M6 Vector Distance/Top-K/IVF-PQ)
- Exports: `tenzza_setop_abi_version`, `tenzza_setop_eval`, `tenzza_ra_filter_project`, plus M6 contract-locked GPU vector distance/Top-K/IVF-PQ (`tenzza_vector_distance_eval`, `tenzza_vector_topk_eval`, `tenzza_vector_ivfpq_build`, `tenzza_vector_ivfpq_search`, `tenzza_vector_ivfpq_destroy`).

---

## 4. Frozen 5 Active Offline TileLang AOT Kernels (`engine/tilelang/`)

Authored in `engine/tilelang/fused_ops.py` and lowered offline via `engine/tilelang/generate_kernels.py` into `engine/tilelang/generated_kernels.{hpp,cu,hip}` (`#ifdef TENZZA_GPU_BACKEND_ROCM`, `engine/tilelang/tl_runtime.hpp`, namespace `tenzza::tl`):

| PrimFunc Name | C Kernel Symbol | SMEM Constant (`generated_kernels.hpp`) | Call Site |
|---|---|---|---|
| `tl_expr_cond_affine_f64` | `tl_expr_cond_affine_f64_kernel` | `kSmem_tl_expr_cond_affine_f64 = 4096` | `engine/expr/expr_lift_aot.hip` |
| `tl_expr_date_trunc_min_i64` | `tl_expr_date_trunc_min_i64_kernel` | `kSmem_tl_expr_date_trunc_min_i64 = 0` | `engine/expr/expr_lift_aot.hip` |
| `tl_expr_decimal_revenue_i64` | `tl_expr_decimal_revenue_i64_kernel` | `kSmem_tl_expr_decimal_revenue_i64 = 6144` | `engine/expr/expr_lift_aot.hip` |
| `tl_res_dense_count_i8` | `tl_res_dense_count_i8_kernel` | `kSmem_tl_res_dense_count_i8 = 1024` | `engine/ops/agg/agg_res_count_topn_distinct.hip` |
| `tl_string_hash_batch` | `tl_string_hash_batch_kernel` | `kSmem_tl_string_hash_batch = 0` | `engine/storage/column_store_dict_builder.hip` |

---

## 5. `--require-native` Fail-Closed `support_code` Contract

Defined in `extension/src/tenzza_support.hpp`:

| `support_code` | Trigger Condition | Under `mode="auto"` | Under `tenzza_required=true` |
|---|---|---|---|
| `SUPPORTED` | Complete plan lowered to GPU | Executes on GPU | Executes on GPU |
| `MODE_DUCKDB` | `mode="duckdb"` requested | DuckDB CPU (`duckdb_fallback`) | N/A |
| `NATIVE_PLAN_UNAVAILABLE` | Top-level plan topology outside native lowering | DuckDB CPU fallback (exit `0`) | Fails closed (exit `1`) |
| `UNSUPPORTED_LOGICAL_OPERATOR` | Logical node has no native lowering | DuckDB CPU fallback | Fails closed (exit `1`) |
| `UNSUPPORTED_EXPRESSION` | Scalar/filter/aggregate expression not lowered natively | DuckDB CPU fallback | Fails closed (exit `1`) |
| `UNSUPPORTED_TYPE` | Column or expression type unsupported natively | DuckDB CPU fallback | Fails closed (exit `1`) |
| `NATIVE_OPERATOR_UNAVAILABLE` | Required native C ABI symbol missing | DuckDB CPU fallback | Fails closed (exit `1`) |
| `GPU_IMPLEMENTATION_UNAVAILABLE` | `mode="gpu"` requested with no available GPU | DuckDB CPU fallback under `auto` | Fails closed (exit `1`) |
| `BACKEND_UNAVAILABLE` | Requested CPU device or backend unavailable | DuckDB CPU fallback under `auto` | Fails closed (exit `1`) |
| `NO_GPU_DEVICE` | No compatible GPU hardware detected (or device index out of range) | DuckDB CPU fallback under `auto` | Fails closed (exit `1`) |
| `ENGINE_NOT_INSTALLED` | Supported GPU detected, but `libtenzza_engine.{so,dylib}` is missing and auto-download is disabled/skipped | DuckDB CPU fallback under `auto` | Fails closed (exit `1`) |
| `ENGINE_DOWNLOAD_FAILED` | Verified remote engine auto-download failed (network, HTTP, checksum, or RSA-2048 signature) | DuckDB CPU fallback under `auto` (latched per session) | Fails closed (exit `1`) |
| `ENGINE_ABI_MISMATCH` | Loaded sidecar/embedded engine ABI version or required symbols do not match extension | DuckDB CPU fallback under `auto` | Fails closed (exit `1`) |
| `DRIVER_UNSUPPORTED` | GPU driver too old (CUDA < 12.0), unsupported ROCm arch, or runtime device probe failure | DuckDB CPU fallback under `auto` | Fails closed (exit `1`) |
| `EXECUTION_NOT_WIRED` | Lowered shape not wired to physical executor | DuckDB CPU fallback | Fails closed (exit `1`) |
| `MEMORY_ADMISSION_REJECTED` | VRAM budget/admission exceeded even after eviction | In-transaction DuckDB CPU fallback | Fails closed (`OutOfMemoryException`) |
| `UNSUPPORTED_OPERATION` | `TENZZA_FORCE_VARIANT` requested unknown/ineligible variant | Fails closed | Fails closed (exit `1`) |
| `NOT_EVALUATED` | Initial status before any SQL statement runs | `kernel_tier="none"` | `kernel_tier="none"` |
