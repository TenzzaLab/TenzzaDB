// SPDX-License-Identifier: Apache-2.0
// General-purpose GPU Resident Column Store + Reusable Scratch Workspace +
// Resident TileLang TCR Operator C ABI (CUDA & AMD ROCm HIP portable, zero LibTorch).
#pragma once

#include "tqex_tcr_fused_c_api.h"
#include <cstddef>
#include <cstdint>

namespace tqex_gpu_store {

constexpr uint32_t kNoCol = 0xFFFFFFFFu;

struct ColKey {
    uint64_t table_hash;
    uint64_t row_count;
    uint32_t col_idx;
    uint32_t _pad;
};

enum ColLayout : int32_t {
    COL_ABSENT = 0,
    COL_FIXED = 1,
    COL_VARCHAR_FLAT = 2,
    COL_VARCHAR_COMP = 3,
    COL_VARCHAR_DICT = 4,
};

enum ResFixedReduceOp : int32_t {
    RES_OP_FILTER_COUNT = 0,
    RES_OP_REDUCE_1COL = 1,
    RES_OP_REDUCE_2COL = 2,
    RES_OP_MINMAX = 3,
};

enum ResIntTransform : int32_t {
    RES_TR_IDENTITY = 0,
    RES_TR_EXTRACT_MINUTE_US = 1,   // extract(minute FROM timestamp_us) -> [0..59]
    RES_TR_DATE_TRUNC_MINUTE_US = 2 // floor_div(timestamp_us, 60_000_000) * 60_000_000
};

enum ResPredOp : int32_t {
    RP_EQ = 0,
    RP_NE = 1,
    RP_LT = 2,
    RP_LE = 3,
    RP_GT = 4,
    RP_GE = 5,
    RP_IN = 6,
};

struct VarcharCompUpload {
    const uint8_t *dict_bytes;
    uint64_t dict_nbytes;
    const uint32_t *dict_ends;
    const uint32_t *dict_weights;
    uint32_t num_dict_entries;

    const uint8_t *fsst_cbytes;
    uint64_t fsst_cbytes_len;
    const uint32_t *fsst_coffs;
    const uint32_t *fsst_clens;
    const uint32_t *fsst_row_ids;
    const uint32_t *fsst_row_seg;
    const uint64_t *fsst_sym_table;
    const uint8_t *fsst_sym_len;
    const uint32_t *fsst_blk_seg;
    const uint32_t *fsst_blk_rstart;
    const uint32_t *fsst_blk_rend;
    uint32_t num_fsst_rows;
    uint32_t num_fsst_segs;
    uint32_t num_fsst_blocks;

    const uint16_t *row_len;
    const uint32_t *row_ref;
    int32_t has_len_overflow;

    uint64_t total_rows;
    uint64_t empty_rows;
    uint64_t null_rows;
};

struct FixedCountRow {
    int64_t key;
    uint64_t count;
    int32_t is_null;
    int32_t _pad;
};

struct FixedLenAvgRow {
    int64_t key;
    uint64_t count;
    uint64_t len_sum;
    int32_t is_null;
    int32_t _pad;
};

// --- Grouped distinct & pair heavy-hitter structs ---
struct ResIntDistinctRow {
    int64_t key;
    uint64_t rows;
    uint64_t distinct;
    int64_t sum_hi;
    int64_t sum_lo;
    uint64_t sum_n;
    int64_t avg_sum_hi;
    int64_t avg_sum_lo;
    uint64_t avg_n;
    int32_t key_is_null;
    int32_t _pad;
};

struct ResPairAggRow {
    int64_t key0;
    int64_t key1;
    uint64_t count;
    int64_t sum_hi;
    int64_t sum_lo;
    uint64_t sum_n;
    int64_t avg_sum_hi;
    int64_t avg_sum_lo;
    uint64_t avg_n;
    uint8_t key_valid_mask; // bit 0 = key0 valid, bit 1 = key1 valid
    uint8_t _pad[7];
};

// --- String & composite grouped aggregation structs & callbacks ---
using ResCompStrEmitFn = int (*)(void *user_ctx, int64_t k0, int64_t k1, uint8_t int_valid_mask,
                                 const uint8_t *str_bytes, uint32_t str_len, int32_t str_is_null,
                                 uint64_t count);

using ResStrDistEmitFn = int (*)(void *user_ctx, int64_t ikey, int32_t ikey_is_null,
                                 const uint8_t *str_bytes, uint32_t str_len, int32_t str_is_null,
                                 uint64_t distinct_cnt);

struct ResContainsGroupSpec {
    uint64_t table_hash;
    uint64_t row_count;
    uint32_t key_str_col_idx;
    int32_t filter_key_nonempty;

    uint32_t like1_col_idx;
    const uint8_t *like1_lit;
    uint32_t like1_len;
    int32_t like1_negate;

    uint32_t like2_col_idx; // kNoCol if unused
    const uint8_t *like2_lit;
    uint32_t like2_len;
    int32_t like2_negate;

    uint32_t min0_str_col_idx; // kNoCol if unused
    uint32_t min1_str_col_idx; // kNoCol if unused
    uint32_t distinct_col_idx; // kNoCol if unused
    uint32_t window;
};

using ResContainsGroupEmitFn = int (*)(void *user_ctx,
                                       const uint8_t *key_bytes, uint32_t key_len, int32_t key_is_null,
                                       const uint8_t *min0_bytes, uint32_t min0_len, int32_t min0_is_null,
                                       const uint8_t *min1_bytes, uint32_t min1_len, int32_t min1_is_null,
                                       uint64_t count, uint64_t distinct_cnt);

// --- Filtered Top-N, point lookup & selective grouped structs & callbacks ---
struct ResFixedPred {
    uint32_t col_idx;
    int32_t op;       // ResPredOp
    int32_t in_count; // 1..8 for RP_IN, else 1
    int32_t _pad;
    int64_t vals[8];
};

struct ResFilteredTopNSpec {
    uint64_t table_hash;
    uint64_t row_count;

    uint32_t like_col_idx; // kNoCol if none
    const uint8_t *like_lit;
    uint32_t like_len;
    int32_t like_negate;

    uint32_t nonempty_str_col_idx; // kNoCol if none
    uint32_t num_preds;
    ResFixedPred preds[4];

    // 1 or 2 ORDER BY keys (each either fixed col or VARCHAR dict col)
    uint32_t num_order_keys;
    uint32_t order_col_idx[2];
    int32_t order_is_str[2];
    int32_t order_desc[2];

    uint32_t window; // limit + offset (<= 1024)
};

using ResTopNStrEmitFn = int (*)(void *user_ctx, uint32_t row_id,
                                 const uint8_t *str_bytes, uint32_t str_len, int32_t is_null);

struct ResSelectiveGroupSpec {
    uint64_t table_hash;
    uint64_t row_count;

    uint32_t num_preds;
    ResFixedPred preds[8];
    uint32_t nonempty_str_col_idx; // kNoCol if none

    uint32_t num_int_keys; // 0..3
    uint32_t int_key_col_idx[3];
    int32_t int_key_transform[3]; // ResIntTransform

    uint32_t num_str_keys; // 0..2
    uint32_t str_key_col_idx[2];

    // Optional CASE WHEN (case_col0 == case_val0 AND case_col1 == case_val1) THEN str_key_col_idx[0] ELSE '' END
    int32_t has_case_str0;
    uint32_t case_col0;
    int64_t case_val0;
    uint32_t case_col1;
    int64_t case_val1;

    int32_t order_by_key0_asc; // 1 = ORDER BY int_key[0] ASC; 0 = ORDER BY COUNT(*) DESC
    uint32_t limit;
    uint32_t offset;
};

using ResSelectiveGroupEmitFn = int (*)(void *user_ctx,
                                        const int64_t int_keys[3], uint8_t int_valid_mask,
                                        const uint8_t *str0_bytes, uint32_t str0_len, int32_t str0_null,
                                        const uint8_t *str1_bytes, uint32_t str1_len, int32_t str1_null,
                                        uint64_t count);

struct GpuColumnStoreAPI {
    // Store management
    int32_t (*has_col)(ColKey key);
    int (*upload_fixed)(ColKey key, const void *data, int32_t src_width_bytes,
                        const uint8_t *valid, uint64_t rows, int32_t has_null);
    int (*upload_varchar_flat)(ColKey key, const uint8_t *bytes, uint64_t nbytes,
                               const uint32_t *ends, const uint32_t *ne_row_ids, uint32_t ne_rows,
                               const uint16_t *row_len, uint64_t total_rows,
                               uint64_t empty_rows, uint64_t null_rows);
    int (*upload_varchar_comp)(ColKey key, const VarcharCompUpload *in);
    void (*clear_all)();
    uint64_t (*resident_bytes)();

    // Streaming GPU Global Dictionary Builder (COL_VARCHAR_DICT)
    void *(*dict_builder_create)(ColKey key, uint64_t total_rows);
    int (*dict_builder_push_dict_seg)(void *builder,
                                      const uint8_t *dict_bytes, uint32_t dict_nbytes,
                                      const uint32_t *dict_ends, uint32_t num_entries,
                                      const uint32_t *row_seg_codes, uint32_t seg_start_row,
                                      uint32_t seg_rows, uint32_t empty_code);
    int (*dict_builder_push_fsst_seg)(void *builder,
                                      const uint8_t *cbytes, uint32_t cbytes_len,
                                      const uint32_t *coffs, const uint32_t *clens,
                                      const uint32_t *abs_row_ids, uint32_t num_ne_rows,
                                      const uint64_t sym_table[256], const uint8_t sym_len[256]);
    int (*dict_builder_push_flat_rows)(void *builder,
                                       const uint8_t *bytes, uint32_t nbytes,
                                       const uint32_t *ends, const uint32_t *abs_row_ids,
                                       uint32_t num_ne_rows);
    int (*dict_builder_mark_nulls)(void *builder,
                                   const uint32_t *null_row_ids, uint32_t num_nulls,
                                   uint64_t empty_rows_delta);
    int (*dict_builder_finish)(void *builder);
    void (*dict_builder_destroy)(void *builder);

    // Core Resident GPU TCR Operators (reductions, distinct, Top-N, string key agg)
    int (*res_fixed_reduce)(uint64_t table_hash, uint64_t row_count,
                            uint32_t col0_idx, uint32_t col1_idx,
                            int32_t op_kind, int32_t pred_op, int64_t cmp_val,
                            tqex_tcr_fused::FixedReduceResult *out);
    int (*res_distinct_i64)(uint64_t table_hash, uint64_t row_count,
                            uint32_t col_idx, uint64_t *distinct_out);
    int (*res_string_distinct)(uint64_t table_hash, uint64_t row_count,
                               uint32_t col_idx, uint64_t *distinct_out);
    int (*res_string_contains_count)(uint64_t table_hash, uint64_t row_count,
                                     uint32_t col_idx, const uint8_t *literal, uint32_t lit_len,
                                     int32_t negate, uint64_t *count_out);
    int (*res_fixed_count_topn)(uint64_t table_hash, uint64_t row_count,
                                uint32_t col_idx, int32_t has_filter_ne, int64_t filter_ne_val,
                                unsigned window, FixedCountRow *out, unsigned *written);
    int (*res_fixed_len_avg_topn)(uint64_t table_hash, uint64_t row_count,
                                  uint32_t key_col_idx, uint32_t str_col_idx,
                                  int32_t filter_nonempty, uint64_t min_count_excl,
                                  int32_t descending, unsigned window,
                                  FixedLenAvgRow *out, unsigned *written);
    int (*res_string_key_agg)(uint64_t table_hash, uint64_t row_count,
                              uint32_t col_idx, int32_t do_host_extract, int32_t byte_length,
                              int32_t compute_min, int32_t filter_nonempty,
                              uint64_t min_count_excl, int32_t descending, unsigned window,
                              tqex_tcr_fused::StringKeyAggEmitFn emit, void *user_ctx);
    int (*res_string_count_topn)(uint64_t table_hash, uint64_t row_count,
                                 uint32_t col_idx, int32_t filter_nonempty, unsigned window,
                                 tqex_tcr_fused::StringCountEmitFn emit, void *user_ctx);

    // Grouped Distinct & Pair Heavy-Hitter Resident GPU TCR Operators
    int (*res_fixed_grouped_distinct_i64)(uint64_t table_hash, uint64_t row_count,
                                          uint32_t key_col_idx, uint32_t distinct_col_idx,
                                          uint32_t sum_col_idx, uint32_t avg_col_idx,
                                          int32_t order_by_count_star, unsigned window,
                                          ResIntDistinctRow *out, unsigned *written);
    int (*res_pair_heavy_agg)(uint64_t table_hash, uint64_t row_count,
                              uint32_t key0_col_idx, uint32_t key1_col_idx,
                              uint32_t sum_col_idx, uint32_t avg_col_idx,
                              uint32_t filter_str_col_idx, unsigned window,
                              ResPairAggRow *out, unsigned *written);

    // Composite String & Substring Grouped Resident GPU TCR Operators
    int (*res_composite_str_count_topn)(uint64_t table_hash, uint64_t row_count,
                                        uint32_t str_col_idx, int32_t filter_str_nonempty,
                                        uint32_t num_int_keys, const uint32_t int_col_idx[2],
                                        const int32_t int_transform[2], int32_t unordered_limit,
                                        unsigned window, ResCompStrEmitFn emit, void *user_ctx);
    int (*res_str_distinct_group_agg)(uint64_t table_hash, uint64_t row_count,
                                      uint32_t str_col_idx, int32_t filter_str_nonempty,
                                      uint32_t int_key_col_idx, uint32_t distinct_col_idx,
                                      unsigned window, ResStrDistEmitFn emit, void *user_ctx);
    int (*res_contains_grouped_agg)(const ResContainsGroupSpec *spec,
                                    ResContainsGroupEmitFn emit, void *user_ctx);

    // Selective Point Lookup, Filtered Top-N & Selective Grouped Resident GPU TCR Operators
    int (*res_point_select_i64)(uint64_t table_hash, uint64_t row_count,
                                uint32_t col_idx, int64_t eq_val,
                                uint32_t max_rows, uint32_t *out_row_ids, uint32_t *out_count);
    int (*res_filtered_topn)(const ResFilteredTopNSpec *spec,
                             uint32_t *out_row_ids, uint32_t *out_count,
                             uint32_t emit_str_col_idx, ResTopNStrEmitFn str_emit, void *str_ctx);
    int (*res_selective_grouped_topn)(const ResSelectiveGroupSpec *spec,
                                      ResSelectiveGroupEmitFn emit, void *user_ctx);
};

} // namespace tqex_gpu_store

extern "C" const tqex_gpu_store::GpuColumnStoreAPI *tqex_gpu_column_store_v1();
