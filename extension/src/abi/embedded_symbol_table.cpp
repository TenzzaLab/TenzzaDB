// SPDX-License-Identifier: Apache-2.0
// Compile-time static symbol table mapping all 199 frozen C ABI exports from
// engine/include/tenzza_*.h for TENZZA_EMBEDDED_ENGINE builds (strict -std=c++11).
// Stores erased function pointers as ErasedEngineFn (void (*)()) for ISO C++11
// and Apple Clang -Wpedantic cleanliness.

#include "abi/engine_loader.hpp"

#ifdef TENZZA_EMBEDDED_ENGINE

#include "tenzza_agg_api.h"
#include "tenzza_expr_api.h"
#include "tenzza_join_api.h"
#include "tenzza_primitives_api.h"
#include "tenzza_setop_api.h"
#include "tenzza_sort_api.h"
#include "tenzza_storage_api.h"
#include "tenzza_string_api.h"
#include "tenzza_types.h"
#include "tenzza_tzdb_format.h"
#include "tenzza_version.h"
#include "tenzza_window_api.h"

#include <cstddef>
#include <cstring>

namespace duckdb {
namespace tenzza {

namespace {

struct EmbeddedSymbolEntry {
    const char *name;
    ErasedEngineFn fn;
    bool cold_safe;
};

#define TENZZA_EMBED_SYM(sym) { #sym, reinterpret_cast<ErasedEngineFn>(&sym), false }
#define TENZZA_EMBED_COLD_SYM(sym) { #sym, reinterpret_cast<ErasedEngineFn>(&sym), true }

// Strictly sorted in ASCII lexicographical order (matching std::strcmp) for O(log N) lookup.
static const EmbeddedSymbolEntry kEmbeddedSymbols[] = {
    TENZZA_EMBED_SYM(tenzza_admission_acquire),
    TENZZA_EMBED_SYM(tenzza_admission_release),
    TENZZA_EMBED_SYM(tenzza_admission_stats),
    TENZZA_EMBED_COLD_SYM(tenzza_agg_abi_version),
    TENZZA_EMBED_SYM(tenzza_agg_eval),
    TENZZA_EMBED_SYM(tenzza_agg_eval_ext),
    TENZZA_EMBED_SYM(tenzza_agg_eval_fused),
    TENZZA_EMBED_SYM(tenzza_agg_eval_fused_sip),
    TENZZA_EMBED_SYM(tenzza_agg_free_nested_output),
    TENZZA_EMBED_SYM(tenzza_agg_l2_radix_bitmask_eval),
    TENZZA_EMBED_SYM(tenzza_agg_multi_quantile_mode_eval),
    TENZZA_EMBED_SYM(tenzza_agg_res_distinct_i64),
    TENZZA_EMBED_SYM(tenzza_agg_res_fixed_count_topn),
    TENZZA_EMBED_SYM(tenzza_agg_res_fixed_multi),
    TENZZA_EMBED_SYM(tenzza_agg_string_list_eval),
    TENZZA_EMBED_SYM(tenzza_base128_acquire),
    TENZZA_EMBED_SYM(tenzza_base128_retire),
    TENZZA_EMBED_SYM(tenzza_cancel_token_bind_thread),
    TENZZA_EMBED_SYM(tenzza_cancel_token_create),
    TENZZA_EMBED_SYM(tenzza_cancel_token_destroy),
    TENZZA_EMBED_SYM(tenzza_cancel_token_device_flag),
    TENZZA_EMBED_SYM(tenzza_cancel_token_is_cancelled),
    TENZZA_EMBED_SYM(tenzza_cancel_token_trigger),
    TENZZA_EMBED_SYM(tenzza_codec_compress_batch),
    TENZZA_EMBED_SYM(tenzza_codec_decompress_batch),
    TENZZA_EMBED_SYM(tenzza_codec_probe),
    TENZZA_EMBED_SYM(tenzza_cpu_block_decompress),
    TENZZA_EMBED_SYM(tenzza_cpu_tzdb_decode_fixed_chunk),
    TENZZA_EMBED_SYM(tenzza_cpu_tzdb_decode_varchar_chunk),
    TENZZA_EMBED_SYM(tenzza_cpu_tzdb_decompress_outer),
    TENZZA_EMBED_SYM(tenzza_device_alloc),
    TENZZA_EMBED_SYM(tenzza_device_available),
    TENZZA_EMBED_SYM(tenzza_device_count),
    TENZZA_EMBED_SYM(tenzza_device_free),
    TENZZA_EMBED_SYM(tenzza_device_info),
    TENZZA_EMBED_SYM(tenzza_device_memset),
    TENZZA_EMBED_SYM(tenzza_device_sync),
    TENZZA_EMBED_SYM(tenzza_device_vram_stats),
    TENZZA_EMBED_SYM(tenzza_device_wrap_host_uma),
    TENZZA_EMBED_SYM(tenzza_dict_canonicalize),
    TENZZA_EMBED_SYM(tenzza_dict_materialize_flat),
    TENZZA_EMBED_COLD_SYM(tenzza_expr_abi_version),
    TENZZA_EMBED_SYM(tenzza_expr_eval_aot),
    TENZZA_EMBED_SYM(tenzza_expr_eval_bitmask_sip),
    TENZZA_EMBED_SYM(tenzza_expr_eval_in_list),
    TENZZA_EMBED_SYM(tenzza_expr_eval_json),
    TENZZA_EMBED_SYM(tenzza_expr_eval_lift),
    TENZZA_EMBED_SYM(tenzza_expr_eval_microtile),
    TENZZA_EMBED_SYM(tenzza_expr_eval_strftime),
    TENZZA_EMBED_SYM(tenzza_expr_eval_tiny_alu),
    TENZZA_EMBED_SYM(tenzza_expr_eval_transient_dict_string),
    TENZZA_EMBED_SYM(tenzza_expr_eval_try_cast_varchar),
    TENZZA_EMBED_SYM(tenzza_expr_eval_tzdb_zone),
    TENZZA_EMBED_SYM(tenzza_expr_eval_vm),
    TENZZA_EMBED_SYM(tenzza_expr_jit_clear_cache),
    TENZZA_EMBED_SYM(tenzza_expr_jit_compute_signature),
    TENZZA_EMBED_SYM(tenzza_expr_jit_eval),
    TENZZA_EMBED_SYM(tenzza_expr_jit_stats),
    TENZZA_EMBED_SYM(tenzza_gpu_scheduler_create),
    TENZZA_EMBED_SYM(tenzza_gpu_scheduler_destroy),
    TENZZA_EMBED_SYM(tenzza_gpu_scheduler_exec_scan_agg),
    TENZZA_EMBED_SYM(tenzza_gpu_scheduler_exec_sip_probe),
    TENZZA_EMBED_SYM(tenzza_gpu_scheduler_exec_spill_agg),
    TENZZA_EMBED_SYM(tenzza_gpu_scheduler_exec_stage),
    TENZZA_EMBED_SYM(tenzza_gpu_scheduler_probe),
    TENZZA_EMBED_SYM(tenzza_gpu_scheduler_stats),
    TENZZA_EMBED_SYM(tenzza_host_spill_in),
    TENZZA_EMBED_SYM(tenzza_host_spill_out),
    TENZZA_EMBED_SYM(tenzza_host_spill_release),
    TENZZA_EMBED_COLD_SYM(tenzza_join_abi_version),
    TENZZA_EMBED_SYM(tenzza_join_asof_eval),
    TENZZA_EMBED_SYM(tenzza_join_bloom_build),
    TENZZA_EMBED_SYM(tenzza_join_bloom_destroy),
    TENZZA_EMBED_SYM(tenzza_join_bloom_probe_bitmask),
    TENZZA_EMBED_SYM(tenzza_join_chained_probe),
    TENZZA_EMBED_SYM(tenzza_join_core_eval),
    TENZZA_EMBED_SYM(tenzza_join_partitioned_zeromat_eval),
    TENZZA_EMBED_SYM(tenzza_join_range_sort_merge),
    TENZZA_EMBED_SYM(tenzza_join_skew_expand_eval),
    TENZZA_EMBED_SYM(tenzza_join_spec_eval),
    TENZZA_EMBED_SYM(tenzza_lakehouse_io_probe_transport),
    TENZZA_EMBED_SYM(tenzza_lakehouse_io_read_batch),
    TENZZA_EMBED_SYM(tenzza_lakehouse_io_release_fd),
    TENZZA_EMBED_SYM(tenzza_mem_alloc_for_query),
    TENZZA_EMBED_SYM(tenzza_mem_arbitrator_stats),
    TENZZA_EMBED_SYM(tenzza_mem_begin_query),
    TENZZA_EMBED_SYM(tenzza_mem_end_query),
    TENZZA_EMBED_SYM(tenzza_mem_free_for_query),
    TENZZA_EMBED_SYM(tenzza_mem_reclaim),
    TENZZA_EMBED_SYM(tenzza_mem_set_budget),
    TENZZA_EMBED_SYM(tenzza_memcpy_d2h),
    TENZZA_EMBED_SYM(tenzza_memcpy_d2h_batch),
    TENZZA_EMBED_SYM(tenzza_memcpy_d2h_pinned_batch),
    TENZZA_EMBED_SYM(tenzza_memcpy_h2d),
    TENZZA_EMBED_SYM(tenzza_morsel_plan_compute),
    TENZZA_EMBED_SYM(tenzza_parquet_decode_page_batch),
    TENZZA_EMBED_SYM(tenzza_pool_idle_bytes),
    TENZZA_EMBED_SYM(tenzza_pool_trim),
    TENZZA_EMBED_COLD_SYM(tenzza_prim_abi_version),
    TENZZA_EMBED_SYM(tenzza_prim_binary_search),
    TENZZA_EMBED_SYM(tenzza_prim_compose_row_ids),
    TENZZA_EMBED_SYM(tenzza_prim_compress_string),
    TENZZA_EMBED_SYM(tenzza_prim_elementwise_where),
    TENZZA_EMBED_SYM(tenzza_prim_fill_spans_u32),
    TENZZA_EMBED_SYM(tenzza_prim_free_nested_column),
    TENZZA_EMBED_SYM(tenzza_prim_gather),
    TENZZA_EMBED_SYM(tenzza_prim_gather_nested_column),
    TENZZA_EMBED_SYM(tenzza_prim_hash_nested_column),
    TENZZA_EMBED_SYM(tenzza_prim_histogram_scatter),
    TENZZA_EMBED_SYM(tenzza_prim_merge_sort),
    TENZZA_EMBED_SYM(tenzza_prim_nested_encode_sort_key),
    TENZZA_EMBED_SYM(tenzza_prim_pack_bool_to_bitmask),
    TENZZA_EMBED_SYM(tenzza_prim_prefix_sum),
    TENZZA_EMBED_SYM(tenzza_prim_radix_sort),
    TENZZA_EMBED_SYM(tenzza_prim_reduce_by_key),
    TENZZA_EMBED_SYM(tenzza_prim_repeat_interleave),
    TENZZA_EMBED_SYM(tenzza_prim_rle_unique),
    TENZZA_EMBED_SYM(tenzza_prim_scatter_bool),
    TENZZA_EMBED_SYM(tenzza_prim_select_nonzero),
    TENZZA_EMBED_SYM(tenzza_profiler_begin_gpu_span),
    TENZZA_EMBED_SYM(tenzza_profiler_begin_query),
    TENZZA_EMBED_SYM(tenzza_profiler_destroy),
    TENZZA_EMBED_SYM(tenzza_profiler_end_gpu_span),
    TENZZA_EMBED_SYM(tenzza_profiler_end_query),
    TENZZA_EMBED_SYM(tenzza_profiler_get_nodes),
    TENZZA_EMBED_SYM(tenzza_profiler_is_enabled),
    TENZZA_EMBED_SYM(tenzza_profiler_record_node),
    TENZZA_EMBED_SYM(tenzza_profiler_set_enabled),
    TENZZA_EMBED_SYM(tenzza_ra_filter_project),
    TENZZA_EMBED_COLD_SYM(tenzza_runtime_get_disable_specializations_thread),
    TENZZA_EMBED_COLD_SYM(tenzza_runtime_set_disable_specializations_thread),
    TENZZA_EMBED_COLD_SYM(tenzza_setop_abi_version),
    TENZZA_EMBED_SYM(tenzza_setop_eval),
    TENZZA_EMBED_COLD_SYM(tenzza_sort_abi_version),
    TENZZA_EMBED_SYM(tenzza_sort_multi_key),
    TENZZA_EMBED_SYM(tenzza_sort_multi_key_expr_filtered),
    TENZZA_EMBED_SYM(tenzza_sort_multi_key_filtered),
    TENZZA_EMBED_SYM(tenzza_sort_tiny_alu_topn),
    TENZZA_EMBED_SYM(tenzza_stage_exec_hash_build),
    TENZZA_EMBED_SYM(tenzza_stage_exec_multi_sink),
    TENZZA_EMBED_SYM(tenzza_stage_exec_post_agg_topk),
    TENZZA_EMBED_SYM(tenzza_storage_arena_pool_stats),
    TENZZA_EMBED_SYM(tenzza_storage_begin_rg_ingest),
    TENZZA_EMBED_SYM(tenzza_storage_column_store_api),
    TENZZA_EMBED_SYM(tenzza_storage_commit_rg_ingest),
    TENZZA_EMBED_SYM(tenzza_storage_local_dict_weights_destroy),
    TENZZA_EMBED_SYM(tenzza_storage_local_dict_weights_materialize),
    TENZZA_EMBED_SYM(tenzza_storage_local_dict_weights_prepare),
    TENZZA_EMBED_SYM(tenzza_storage_publish_rg_chunk),
    TENZZA_EMBED_SYM(tenzza_stream_ring_create),
    TENZZA_EMBED_SYM(tenzza_stream_ring_destroy),
    TENZZA_EMBED_SYM(tenzza_stream_ring_get_stream),
    TENZZA_EMBED_SYM(tenzza_stream_ring_record_and_wait),
    TENZZA_EMBED_SYM(tenzza_stream_ring_sync_all),
    TENZZA_EMBED_COLD_SYM(tenzza_string_abi_version),
    TENZZA_EMBED_SYM(tenzza_string_bloom_topk),
    TENZZA_EMBED_SYM(tenzza_string_case_when),
    TENZZA_EMBED_SYM(tenzza_string_cast_int_to_varchar),
    TENZZA_EMBED_SYM(tenzza_string_cast_typed_to_varchar),
    TENZZA_EMBED_SYM(tenzza_string_concat),
    TENZZA_EMBED_SYM(tenzza_string_eval_compressed),
    TENZZA_EMBED_SYM(tenzza_string_eval_compressed_capture),
    TENZZA_EMBED_SYM(tenzza_string_eval_flat),
    TENZZA_EMBED_SYM(tenzza_string_eval_flat_capture),
    TENZZA_EMBED_SYM(tenzza_string_eval_pred_bitmask),
    TENZZA_EMBED_SYM(tenzza_string_fused_chain),
    TENZZA_EMBED_SYM(tenzza_string_lex_dict_eval),
    TENZZA_EMBED_SYM(tenzza_string_lex_dict_eval_capture),
    TENZZA_EMBED_SYM(tenzza_string_local_dict_count_pred),
    TENZZA_EMBED_SYM(tenzza_string_local_dict_slice_group_agg),
    TENZZA_EMBED_SYM(tenzza_string_pack_short_key128),
    TENZZA_EMBED_SYM(tenzza_string_radix257_compare),
    TENZZA_EMBED_SYM(tenzza_string_radix257_keys),
    TENZZA_EMBED_SYM(tenzza_string_regex_nfa_eval),
    TENZZA_EMBED_SYM(tenzza_string_regex_nfa_validate),
    TENZZA_EMBED_SYM(tenzza_string_regexp),
    TENZZA_EMBED_SYM(tenzza_string_regexp_replace),
    TENZZA_EMBED_SYM(tenzza_string_replace_split),
    TENZZA_EMBED_SYM(tenzza_string_unicode_case_2pass),
    TENZZA_EMBED_SYM(tenzza_tzdb_compress_outer_blob),
    TENZZA_EMBED_SYM(tenzza_tzdb_decode_fixed_batch),
    TENZZA_EMBED_SYM(tenzza_tzdb_decode_varchar_batch),
    TENZZA_EMBED_SYM(tenzza_tzdb_delta_build_alive_row_ids),
    TENZZA_EMBED_SYM(tenzza_tzdb_delta_mask_filter_bits),
    TENZZA_EMBED_SYM(tenzza_tzdb_encode_fixed_batch),
    TENZZA_EMBED_SYM(tenzza_tzdb_encode_varchar_rg),
    TENZZA_EMBED_SYM(tenzza_vector_distance_eval),
    TENZZA_EMBED_SYM(tenzza_vector_ivfpq_build),
    TENZZA_EMBED_SYM(tenzza_vector_ivfpq_destroy),
    TENZZA_EMBED_SYM(tenzza_vector_ivfpq_search),
    TENZZA_EMBED_SYM(tenzza_vector_topk_eval),
    TENZZA_EMBED_SYM(tenzza_warmup_runtime),
    TENZZA_EMBED_COLD_SYM(tenzza_window_abi_version),
    TENZZA_EMBED_SYM(tenzza_window_eval),
    TENZZA_EMBED_SYM(tenzza_window_eval_batch),
    TENZZA_EMBED_SYM(tenzza_window_eval_bounded),
    TENZZA_EMBED_SYM(tenzza_window_eval_frames),
    TENZZA_EMBED_SYM(tenzza_window_eval_general),
    TENZZA_EMBED_SYM(tenzza_window_qualify_topk),
};

#undef TENZZA_EMBED_COLD_SYM
#undef TENZZA_EMBED_SYM

static_assert(sizeof(kEmbeddedSymbols) / sizeof(kEmbeddedSymbols[0]) == 199u,
              "Embedded symbol table must contain all 199 frozen C ABI exports");

const EmbeddedSymbolEntry *FindEmbeddedEntry(const char *name) {
    if (name == nullptr || name[0] == '\0') {
        return nullptr;
    }
    size_t lo = 0u;
    size_t hi = sizeof(kEmbeddedSymbols) / sizeof(kEmbeddedSymbols[0]);
    while (lo < hi) {
        const size_t mid = lo + ((hi - lo) / 2u);
        const int cmp = std::strcmp(kEmbeddedSymbols[mid].name, name);
        if (cmp < 0) {
            lo = mid + 1u;
        } else if (cmp > 0) {
            hi = mid;
        } else {
            return &kEmbeddedSymbols[mid];
        }
    }
    return nullptr;
}

} // namespace

bool IsEmbeddedEngineBuild() {
    return true;
}

ErasedEngineFn LookupEmbeddedEngineSymbol(const char *name) {
    const EmbeddedSymbolEntry *entry = FindEmbeddedEntry(name);
    return (entry != nullptr) ? entry->fn : nullptr;
}

ErasedEngineFn LookupEmbeddedEngineSymbolColdSafe(const char *name) {
    const EmbeddedSymbolEntry *entry = FindEmbeddedEntry(name);
    return (entry != nullptr && entry->cold_safe) ? entry->fn : nullptr;
}

} // namespace tenzza
} // namespace duckdb

#else // !TENZZA_EMBEDDED_ENGINE

namespace duckdb {
namespace tenzza {

bool IsEmbeddedEngineBuild() {
    return false;
}

ErasedEngineFn LookupEmbeddedEngineSymbol(const char *name) {
    (void)name;
    return nullptr;
}

ErasedEngineFn LookupEmbeddedEngineSymbolColdSafe(const char *name) {
    (void)name;
    return nullptr;
}

} // namespace tenzza
} // namespace duckdb

#endif // TENZZA_EMBEDDED_ENGINE
