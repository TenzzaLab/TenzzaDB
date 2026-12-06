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

// --- General Resident GPU Grouped Fixed Multi-Agg Operator ---
constexpr int32_t TQEX_GPU_MULTI_AGG_MAX_FILTERS = 8;
constexpr int32_t TQEX_GPU_MULTI_AGG_MAX_KEYS = 2;
constexpr int32_t TQEX_GPU_MULTI_AGG_MAX_AGGS = 8;

enum TqexGpuMultiAggPredOp : int32_t {
    MA_PRED_EQ = 0,
    MA_PRED_NE = 1,
    MA_PRED_LT = 2,
    MA_PRED_LE = 3,
    MA_PRED_GT = 4,
    MA_PRED_GE = 5,
    MA_PRED_IS_NULL = 6,
    MA_PRED_IS_NOT_NULL = 7,
};

enum TqexGpuMultiAggKeyTransform : int32_t {
    MA_KEY_IDENTITY = 0,   // raw signed fixed column value as int64_t
    MA_KEY_TS_HOUR = 1,    // UTC hour [0..23] from signed microseconds since 1970-01-01
    MA_KEY_TS_MINUTE = 2,  // UTC minute [0..59] from signed microseconds since 1970-01-01
    MA_KEY_DATE_DAY = 3,   // civil day [1..31] from signed days since 1970-01-01
    MA_KEY_DATE_MONTH = 4, // civil month [1..12] from signed days since 1970-01-01
    MA_KEY_DATE_YEAR = 5,  // civil year from signed days since 1970-01-01
    MA_KEY_COND_NE = 6,    // val != cmp_val ? 1 : 0 (SQL NULL input -> NULL key)
    MA_KEY_COND_EQ = 7,    // val == cmp_val ? 1 : 0 (SQL NULL input -> NULL key)
    MA_KEY_COND_GT = 8,    // val > cmp_val ? 1 : 0  (SQL NULL input -> NULL key)
    MA_KEY_COND_GE = 9,    // val >= cmp_val ? 1 : 0 (SQL NULL input -> NULL key)
    MA_KEY_COND_LT = 10,   // val < cmp_val ? 1 : 0  (SQL NULL input -> NULL key)
    MA_KEY_COND_LE = 11,   // val <= cmp_val ? 1 : 0 (SQL NULL input -> NULL key)
};

enum TqexGpuMultiAggKind : int32_t {
    MA_AGG_COUNT_STAR = 0,         // COUNT(*) -> out_agg_lo, out_agg_cnt = count
    MA_AGG_COUNT_NONNULL = 1,      // COUNT(col) -> out_agg_lo, out_agg_cnt = count
    MA_AGG_SUM_I64 = 2,            // exact signed 128-bit SUM(col) -> (out_agg_hi, out_agg_lo), out_agg_cnt = non-null count
    MA_AGG_AVG_I64 = 3,            // exact signed 128-bit SUM(col) + count -> (out_agg_hi, out_agg_lo), out_agg_cnt = non-null count
    MA_AGG_MIN_I64 = 4,            // MIN(transform(col)) -> int64_t bit-cast in out_agg_lo, out_agg_cnt = non-null count
    MA_AGG_MAX_I64 = 5,            // MAX(transform(col)) -> int64_t bit-cast in out_agg_lo, out_agg_cnt = non-null count
    MA_AGG_SUM_COND_COUNT = 6,     // SUM(CASE WHEN col <aux_op> <aux_val> THEN 1 ELSE 0 END) -> out_agg_lo, out_agg_cnt = group row count
    MA_AGG_COUNT_DISTINCT_I64 = 7, // COUNT(DISTINCT col) excluding SQL NULLs -> out_agg_lo, out_agg_cnt = distinct count
};

struct TqexGpuMultiAggFilter {
    uint32_t col_id;
    int32_t pred_op; // TqexGpuMultiAggPredOp (0..7)
    int64_t val;
};

struct TqexGpuMultiAggKey {
    uint32_t col_id;
    int32_t transform; // TqexGpuMultiAggKeyTransform (0..11)
    int64_t cmp_val;   // used when transform >= MA_KEY_COND_NE
};

struct TqexGpuMultiAggSpec {
    int32_t kind;    // TqexGpuMultiAggKind (0..7)
    uint32_t col_id; // unused (or kNoCol) for MA_AGG_COUNT_STAR
    int32_t aux_op;  // MA_PRED_EQ..MA_PRED_GE (0..5) for SUM_COND_COUNT; key transform (0..11) for MIN/MAX
    int32_t _pad;
    int64_t aux_val; // cond_val for SUM_COND_COUNT (or cmp_val if MIN/MAX uses conditional transform)
};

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

    // General Resident GPU Grouped Fixed Multi-Agg Operator.
    // Outputs are column-major with stride `max_out`:
    //   out_keys[k * max_out + g], out_key_nulls[k * max_out + g]  (k in [0, num_keys), g in [0, *out_num_groups))
    //   out_agg_lo[a * max_out + g], out_agg_hi[a * max_out + g], out_agg_cnt[a * max_out + g]
    //     (a in [0, num_aggs), g in [0, *out_num_groups))
    // Returns 0 on success (*out_num_groups == 1 when num_keys == 0 even on 0 matching rows),
    // -2 on fail-closed (missing/non-fixed column, num_groups > max_out, capacity/VRAM limit),
    // -1 on invalid arguments or device error.
    int (*res_grouped_fixed_multi_agg)(
        uint64_t table_hash, uint64_t row_count,
        const TqexGpuMultiAggFilter *filters, int num_filters,
        const TqexGpuMultiAggKey *keys, int num_keys,
        const TqexGpuMultiAggSpec *aggs, int num_aggs,
        int64_t *out_keys, uint8_t *out_key_nulls,
        uint64_t *out_agg_lo, int64_t *out_agg_hi, int64_t *out_agg_cnt,
        int max_out, int *out_num_groups);
};

} // namespace tqex_gpu_store

extern "C" const tqex_gpu_store::GpuColumnStoreAPI *tqex_gpu_column_store_v1();
