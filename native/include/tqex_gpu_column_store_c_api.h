// SPDX-License-Identifier: Apache-2.0
// General-purpose GPU Resident Column Store + Reusable Scratch Workspace +
// Resident TileLang TCR Operator C ABI (CUDA & AMD ROCm HIP portable, zero LibTorch).
#pragma once

#include "tqex_gpu_codec_c_api.h"
#include "tqex_gpu_tzdb_c_api.h"
#include "tqex_string_engine_c_api.h"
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
    COL_VARCHAR_NATIVE_COMP = 5,
    COL_FIXED_COMP = 6,
};

enum TqexValidityKind : int32_t {
    TQEX_VALID_ALL_VALID = 0,
    TQEX_VALID_ALL_NULL = 1,
    TQEX_VALID_BITMASK = 2, // LSB-first uint64_t bitmask words (1 bit/row, 1=valid)
};

enum TqexFixedCompEncoding : int32_t {
    TQEX_FIXED_SEG_CONST_VAL = 0,      // 0 payload bytes; scalar value in const_val
    TQEX_FIXED_SEG_CONST_ALL_NULL = 1, // 0 payload bytes; all rows NULL
    TQEX_FIXED_SEG_RLE = 2,            // raw persistent RLE segment (values at +8, uint16_t run_lengths at +aux_off)
    TQEX_FIXED_SEG_BITPACKING = 3,     // raw persistent BitPacking segment (downwards metadata ending at +aux_off)
    TQEX_FIXED_SEG_UNCOMPRESSED = 4,   // raw src_width values[row_count]
};

enum TqexBitpackingMode : uint8_t {
    TQEX_BP_CONSTANT = 2,
    TQEX_BP_CONSTANT_DELTA = 3,
    TQEX_BP_DELTA_FOR = 4,
    TQEX_BP_FOR = 5,
};

enum TqexVarcharNativeEncoding : int32_t {
    TQEX_VNATIVE_SEG_LOCAL_DICT = 0,           // raw bitpacked codes + idx_buf + backwards dict bytes + empty_code
    TQEX_VNATIVE_SEG_FSST = 1,                 // raw bitpacked clens + backwards cbytes + 256-entry symbol tables + validity
    TQEX_VNATIVE_SEG_UNCOMPRESSED_INBLOCK = 2, // int32_t offsets[row_count] + backwards bytes (bytes_ptr + bytes_len - offsets[i]) + validity
    TQEX_VNATIVE_SEG_FALLBACK_FLAT = 3,        // forward uint32_t ends[row_count+1] + forward bytes + validity
    TQEX_VNATIVE_SEG_DICT_FSST = 4,            // DuckDB 1.3.0 COMPRESSION_DICT_FSST: has_symtable = DictFSSTMode (0=DICTIONARY, 1=DICT_FSST, 2=FSST_ONLY); GPU-promoted to LOCAL_DICT (0/1) or FSST (2)
};

struct TqexFixedCompSegInput {
    uint64_t row_start;             // row offset relative to column (or RowGroup for sparse slice)
    uint32_t row_count;             // number of rows in this segment
    int32_t encoding;               // TqexFixedCompEncoding
    uint8_t src_width;              // 1, 2, 4, or 8 bytes
    uint8_t is_signed;              // 1 = signed integer, 0 = unsigned integer
    uint8_t seg_has_null;           // 1 iff segment can contain NULLs (gates RLE run-weight shortcut)
    uint8_t valid_kind;             // TqexValidityKind
    int64_t const_val;              // value for TQEX_FIXED_SEG_CONST_VAL
    int64_t min_val;                // exact segment min from storage statistics (when has_minmax != 0)
    int64_t max_val;                // exact segment max from storage statistics (when has_minmax != 0)
    int32_t has_minmax;             // 1 if min_val/max_val are valid storage bounds
    uint32_t entry_count;           // RLE entry count, or BitPacking group count
    uint32_t aux_off;               // RLE run_lengths byte offset, or BitPacking meta_end_off
    uint32_t payload_bytes;         // byte length of payload_ptr
    const uint8_t *payload_ptr;     // pinned block / host buffer pointer (nullptr for CONST_*)
    uint32_t valid_bytes;           // byte length of valid_bits_ptr (for TQEX_VALID_BITMASK)
    uint32_t _pad;
    const uint64_t *valid_bits_ptr; // LSB-first packed validity words (nullptr unless TQEX_VALID_BITMASK)
};

struct TqexVarcharNativeSegInput {
    uint64_t row_start;             // row offset relative to column (or RowGroup for sparse slice)
    uint32_t row_count;             // number of rows in this segment
    int32_t encoding;               // TqexVarcharNativeEncoding
    uint8_t bit_width;              // bitpacking width (0..32) for LOCAL_DICT codes or FSST compressed lengths
    uint8_t has_symtable;           // FSST: 1 if symbol table present, 0 if all empty/NULL
    uint8_t seg_has_null;           // 1 iff segment can contain NULLs
    uint8_t valid_kind;             // TqexValidityKind
    uint32_t num_entries;           // LOCAL_DICT: total dictionary entries (code 0 = NULL)
    uint32_t empty_code;            // LOCAL_DICT: unique empty-string code, or 0xFFFFFFFFu if none
    uint32_t packed_bytes;          // byte length of packed_ptr
    const uint8_t *packed_ptr;      // raw bitpacked codes (LOCAL_DICT) or compressed lengths (FSST)
    uint32_t idx_count;             // LOCAL_DICT: num_entries; UNCOMPRESSED_INBLOCK: row_count; FALLBACK_FLAT: row_count+1
    uint32_t bytes_len;             // byte length of bytes_ptr
    const uint32_t *idx_ptr;        // LOCAL_DICT idx_buf; UNCOMPRESSED_INBLOCK int32 offsets; FALLBACK_FLAT forward ends
    const uint8_t *bytes_ptr;       // backwards pool for LOCAL_DICT/FSST/UNCOMPRESSED_INBLOCK; forward for FALLBACK_FLAT
    const uint64_t *fsst_sym_table; // [256] FSST symbols (when encoding == FSST && has_symtable != 0)
    const uint8_t *fsst_sym_len;    // [256] byte length per FSST symbol
    const uint8_t *fsst_sym_utf8_len; // [256] UTF-8 codepoint count (non-continuation bytes) per FSST symbol
    const uint64_t *fsst_sym_has_nl;  // [4] 256-bit mask: bit c set iff FSST symbol c contains '\n'
    uint32_t valid_bytes;           // byte length of valid_bits_ptr (for TQEX_VALID_BITMASK)
    uint32_t _pad;
    const uint64_t *valid_bits_ptr; // LSB-first packed validity words (nullptr unless TQEX_VALID_BITMASK)
};

struct TqexGpuStorageStats {
    uint64_t eviction_count;
    uint64_t resident_bytes;
    int32_t last_col_layout;        // ColLayout of most recently uploaded column or sparse slice
    uint32_t _pad;
    uint64_t compressed_segs_loaded;
};

struct TqexArenaPoolStats {
    uint32_t total_slots;
    uint32_t fast_slots;
    uint32_t heavy_slots;
    uint32_t active_fast_slots;
    uint32_t active_heavy_slots;
    uint32_t max_concurrent_active;
    uint64_t fast_acquires;
    uint64_t heavy_acquires;
    uint64_t fast_wait_ns;
    uint64_t heavy_wait_ns;
    uint64_t dynamic_borrow_bytes;
    uint64_t dynamic_borrow_peak_bytes;
    uint64_t single_flight_coalesced;
};

enum ResFixedReduceOp : int32_t {
    RES_OP_FILTER_COUNT = 0,
    RES_OP_REDUCE_1COL = 1,
    RES_OP_REDUCE_2COL = 2,
    RES_OP_MINMAX = 3,
};

enum ResIntTransform : int32_t {
    RES_TR_IDENTITY = 0,
    RES_TR_EXTRACT_MINUTE_US = 1,    // extract(minute FROM timestamp_us) -> [0..59]
    RES_TR_DATE_TRUNC_MINUTE_US = 2, // floor_div(timestamp_us, 60_000_000) * 60_000_000 (preserves +/-inf)
    RES_TR_DATE_TRUNC_SECOND_US = 3, // floor_div(timestamp_us, 1_000_000) * 1_000_000 (preserves +/-inf)
    RES_TR_DATE_TRUNC_HOUR_US = 4,   // floor_div(timestamp_us, 3_600_000_000) * 3_600_000_000 (preserves +/-inf)
    RES_TR_DATE_TRUNC_DAY_DAYS = 5,  // floor_div(timestamp_us, 86_400_000_000) -> DATE days (+/-inf -> INT32_MIN/MAX)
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

// Generalized selective grouped v2 spec: embeds ResSelectiveGroupSpec untouched and adds
// 1..4 AND-conjunction CASE predicates + non-null ELSE literal (0..256 bytes) over str0.
struct ResSelectiveGroupSpecV2 {
    ResSelectiveGroupSpec base;
    uint32_t num_case_preds;      // 0..4; when > 0, evaluates CASE WHEN <case_preds AND> THEN str0 ELSE case_else_bytes END
    ResFixedPred case_preds[4];   // RP_EQ, RP_NE, RP_LT, RP_LE, RP_GT, RP_GE (NULL col -> ELSE)
    uint32_t case_else_len;       // 0..256 byte length of non-null ELSE literal
    uint8_t case_else_bytes[256]; // non-null ELSE VARCHAR literal bytes [0..case_else_len)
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

    // Compressed Native Storage Uploads, Sparse RowGroup Operators, Length-Avg v2 & Diagnostics
    // (strictly appended after res_grouped_fixed_multi_agg to preserve existing ABI offsets).
    int (*upload_fixed_comp)(ColKey key, const TqexFixedCompSegInput *segs, uint32_t num_segs,
                             uint64_t total_rows, int32_t src_width_bytes, int32_t is_signed,
                             int32_t has_null);
    int (*upload_varchar_native_comp)(ColKey key, const TqexVarcharNativeSegInput *segs,
                                      uint32_t num_segs, uint64_t total_rows, int32_t has_null);
    int32_t (*has_sparse_rg)(uint64_t table_hash, uint64_t row_count, uint32_t col_idx,
                             uint32_t rg_idx);
    int (*upload_sparse_rg_fixed)(uint64_t table_hash, uint64_t row_count, uint32_t col_idx,
                                  uint32_t rg_idx, uint64_t rg_start, uint32_t rg_count,
                                  const TqexFixedCompSegInput *segs, uint32_t num_segs,
                                  int32_t src_width_bytes, int32_t is_signed, int32_t has_null);
    int (*upload_sparse_rg_varchar)(uint64_t table_hash, uint64_t row_count, uint32_t col_idx,
                                    uint32_t rg_idx, uint64_t rg_start, uint32_t rg_count,
                                    const TqexVarcharNativeSegInput *segs, uint32_t num_segs,
                                    int32_t has_null);
    int (*res_sparse_selective_grouped)(const ResSelectiveGroupSpec *spec,
                                        const uint32_t *rg_ids, uint32_t num_rgs,
                                        ResSelectiveGroupEmitFn emit, void *user_ctx);
    int (*res_sparse_contains_grouped)(const ResContainsGroupSpec *spec,
                                       const uint32_t *rg_ids, uint32_t num_rgs,
                                       ResContainsGroupEmitFn emit, void *user_ctx);
    int (*res_sparse_filtered_topn)(const ResFilteredTopNSpec *spec,
                                    const uint32_t *rg_ids, uint32_t num_rgs,
                                    uint32_t *out_row_ids, uint32_t *out_count,
                                    uint32_t emit_str_col_idx, ResTopNStrEmitFn str_emit,
                                    void *str_ctx);
    int (*res_fixed_len_avg_topn_v2)(uint64_t table_hash, uint64_t row_count,
                                     uint32_t key_col_idx, uint32_t str_col_idx,
                                     int32_t byte_length, int32_t filter_nonempty,
                                     uint64_t min_count_excl, int32_t descending, unsigned window,
                                     FixedLenAvgRow *out, unsigned *written);
    int (*get_storage_stats)(TqexGpuStorageStats *out);

    // Batched outer block codec decompression & multi-stream ScratchArenaPool telemetry
    // (strictly appended after get_storage_stats to preserve existing ABI offsets).
    int32_t (*gpu_decompress_batch)(const TqexGpuCodecPageDesc *pages, uint32_t num_pages,
                                    const uint8_t *src_buf, size_t src_total_bytes,
                                    uint8_t *dst_buf, size_t dst_total_bytes,
                                    uint32_t io_flags, void *stream_opaque,
                                    uint32_t *out_actual_bytes, int32_t *out_page_status);
    int (*arena_pool_stats)(TqexArenaPoolStats *out);

    // Incremental per-table cache invalidation and on-demand LRU eviction for OOM recovery
    // (strictly appended after arena_pool_stats to preserve existing ABI offsets).
    int (*invalidate_table)(uint64_t table_hash, uint64_t *freed_bytes_out);
    int (*evict_to_free)(uint64_t target_free_bytes, uint64_t *freed_bytes_out);

    // Explicit VRAM column pinning (protected from LRU eviction, capped at <= 80% VRAM budget;
    // strictly appended after evict_to_free to preserve existing ABI offsets).
    // When col_ids == nullptr || num_cols == 0, applies to all resident columns of table_hash.
    // Returns 0 on success, -2 if pinning would exceed the 80% VRAM pin cap, -1 on error.
    int (*set_table_pinned)(uint64_t table_hash, const uint32_t *col_ids, uint32_t num_cols,
                            int32_t pinned, uint64_t *pinned_bytes_out);
    uint64_t (*pinned_bytes)();

    // Parameterized delimited capture string key agg & generalized string_case selective grouped v2
    // (strictly appended after pinned_bytes to preserve existing ABI offsets).
    int (*res_string_key_agg_v2)(uint64_t table_hash, uint64_t row_count, uint32_t col_idx,
                                 const ::TqexDelimitedCaptureSpec *capture_spec,
                                 int32_t byte_length, int32_t compute_min, int32_t filter_nonempty,
                                 uint64_t min_count_excl, int32_t descending, unsigned window,
                                 tqex_tcr_fused::StringKeyAggEmitFn emit, void *user_ctx);
    int (*res_selective_grouped_topn_v2)(const ResSelectiveGroupSpecV2 *spec,
                                         ResSelectiveGroupEmitFn emit, void *user_ctx);
    int (*res_sparse_selective_grouped_v2)(const ResSelectiveGroupSpecV2 *spec,
                                           const uint32_t *rg_ids, uint32_t num_rgs,
                                           ResSelectiveGroupEmitFn emit, void *user_ctx);

    // Server startup / zero-data GPU runtime, kernel module, PinnedRingPool & ScratchArena pre-warm
    // (strictly appended after res_sparse_selective_grouped_v2 to preserve existing ABI offsets).
    // Returns 0 on success, -1 if no GPU device is available or runtime warmup failed.
    int (*warmup_runtime)();

    // Direct .tzdb GPU-compressed columnar uploaders (strictly appended after warmup_runtime).
    int (*upload_tzdb_fixed_col)(ColKey key, const ::TzdbFixedDecodeChunkDesc *chunks,
                                 uint32_t num_chunks, const uint8_t *src_buf,
                                 size_t src_total_bytes, uint64_t total_rows,
                                 int32_t has_null, int32_t col_type);
    int (*upload_tzdb_varchar_col)(ColKey key, const ::TzdbVarcharDecodeChunkDesc *chunks,
                                   uint32_t num_chunks, const uint8_t *src_buf,
                                   size_t src_total_bytes, uint64_t total_rows,
                                   int32_t has_null);
    int (*upload_tzdb_fixed_sparse_rg)(ColKey key, uint32_t rg_idx, uint64_t rg_start,
                                       uint32_t rg_count, const ::TzdbFixedDecodeChunkDesc *chunk,
                                       const uint8_t *src_buf, size_t src_total_bytes,
                                       int32_t has_null, int32_t col_type);
    int (*upload_tzdb_varchar_sparse_rg)(ColKey key, uint32_t rg_idx, uint64_t rg_start,
                                         uint32_t rg_count,
                                         const ::TzdbVarcharDecodeChunkDesc *chunk,
                                         const uint8_t *src_buf, size_t src_total_bytes,
                                         int32_t has_null);

    // Double-buffered pinned-ring streaming `.tzdb` uploaders (Disk Read || H2D + GPU Decode).
    // The wave callback fills a 4 KiB-aligned `hipHostMalloc` pinned buffer for RG range
    // `[rg_begin, rg_end)` and updates each chunk's relative `src_offset`, `compressed_bytes`,
    // and `outer_codec`, returning 0 on success.
    int (*upload_tzdb_fixed_stream)(
        ColKey key, const ::TzdbFixedDecodeChunkDesc *chunks, uint32_t num_chunks,
        uint64_t total_rows, int32_t has_null, int32_t col_type,
        int (*wave_read_fn)(void *ctx, uint32_t rg_begin, uint32_t rg_end, uint8_t *dst_pinned_4k,
                            size_t dst_cap, ::TzdbFixedDecodeChunkDesc *wave_descs,
                            size_t *out_bytes_written),
        void *wave_ctx);
    int (*upload_tzdb_varchar_stream)(
        ColKey key, const ::TzdbVarcharDecodeChunkDesc *chunks, uint32_t num_chunks,
        uint64_t total_rows, int32_t has_null,
        int (*wave_read_fn)(void *ctx, uint32_t rg_begin, uint32_t rg_end, uint8_t *dst_pinned_4k,
                            size_t dst_cap, ::TzdbVarcharDecodeChunkDesc *wave_descs,
                            size_t *out_bytes_written),
        void *wave_ctx);

    // General GPU Resident Column Store <-> TCR Device Column Bridge & Temporal Ops
    // (strictly appended after upload_tzdb_varchar_stream to preserve existing ABI offsets).
    // Filter ops: 0=EQ, 1=NE, 2=LT, 3=LE, 4=GT, 5=GE, 6=IN, 7=IS_NULL, 8=IS_NOT_NULL.
    int (*eval_varchar_filter_mask)(ColKey key, int32_t op, const uint8_t *lit_bytes,
                                    const uint32_t *lit_offs, uint32_t num_lits,
                                    uint8_t *d_mask_inout, int32_t device_id);
    int (*eval_fixed_filter_mask)(ColKey key, int32_t op, const int64_t *vals,
                                  const double *dvals, uint32_t num_vals, uint8_t is_float,
                                  uint8_t *d_mask_inout, int32_t device_id);
    int (*materialize_fixed_to_tcr)(ColKey key, const uint32_t *d_row_ids, uint64_t out_rows,
                                    uint8_t dst_width_bytes, uint8_t dst_is_signed,
                                    uint8_t dst_is_float, void *d_out_vals,
                                    uint64_t *d_out_valid_bits, uint8_t *out_has_nulls,
                                    int32_t device_id);
    int (*measure_varchar_for_tcr)(ColKey key, const uint32_t *d_row_ids, uint64_t out_rows,
                                   uint32_t *d_out_lengths, uint32_t *d_out_offsets,
                                   uint64_t *d_out_valid_bits, uint64_t *out_total_bytes,
                                   uint8_t *out_has_nulls, int32_t device_id);
    int (*gather_varchar_for_tcr)(ColKey key, const uint32_t *d_row_ids, uint64_t out_rows,
                                  const uint32_t *d_out_offsets, const uint32_t *d_out_lengths,
                                  uint8_t *d_out_bytes, int32_t device_id);
    int (*res_local_dict_grouped_count)(ColKey key,
                                        tqex_tcr_fused::StringCountEmitFn emit,
                                        void *user_ctx);
    // Exact GPU temporal scalar evaluators (returns 0 on success, 1 on overflow/special fail-closed).
    int (*eval_to_timestamp_sec)(const double *d_sec, const uint64_t *d_valid_bits,
                                 uint64_t row_count, int64_t *d_out_us,
                                 int32_t device_id);
    int (*eval_extract_hour_offset)(const int64_t *d_ts_us, const uint64_t *d_valid_bits,
                                    uint64_t row_count, int64_t offset_us,
                                    int64_t *d_out_hour, int32_t device_id);
    int (*eval_i64_minmax)(const int64_t *d_vals, const uint64_t *d_valid_bits,
                           uint64_t row_count, int64_t *out_min, int64_t *out_max,
                           uint8_t *out_has_valid, int32_t device_id);
    int (*eval_date_diff_units)(const int64_t *d_start_us, const uint64_t *d_start_valid,
                                const int64_t *d_end_us, const uint64_t *d_end_valid,
                                uint64_t row_count, int64_t unit_us, int64_t offset_us,
                                int64_t *d_out_diff, uint64_t *d_out_valid_bits,
                                uint8_t *out_has_nulls, int32_t device_id);

    // Zero-materialization fused filtered resident LOCAL_DICT grouped aggregations
    // (strictly appended after eval_date_diff_units to preserve existing ABI offsets).
    int (*res_filtered_dict_grouped_count_distinct)(
        ColKey key_col, ColKey distinct_col, int32_t has_distinct_col,
        const void *dict_filters, uint32_t num_dict_filters,
        int (*emit)(void *user_ctx, const uint8_t *key_bytes, uint32_t key_len,
                    int32_t key_is_null, uint64_t count, uint64_t distinct_count),
        void *user_ctx, int32_t device_id);
    int (*res_filtered_dict_hour_grouped_count)(
        ColKey key_col, ColKey ts_i64_col, double div_scale, int64_t offset_us,
        const void *dict_filters, uint32_t num_dict_filters,
        int (*emit)(void *user_ctx, const uint8_t *key_bytes, uint32_t key_len,
                    int32_t key_is_null, int64_t hour_val, int32_t hour_is_null,
                    uint64_t count),
        void *user_ctx, int32_t device_id);
    int (*res_filtered_highcard_dict_minmax)(
        ColKey key_col, ColKey val_i64_col, int32_t has_val_col,
        uint32_t agg_mask, // bit 0=MIN, bit 1=MAX, bit 2=COUNT_STAR, bit 3=COUNT_VAL
        const void *dict_filters, uint32_t num_dict_filters,
        void *out_struct, int32_t device_id);
};

// Descriptor passed via `dict_filters` array to res_filtered_dict_* APIs.
struct ResDictFilterCond {
    ColKey col_key;
    int32_t op; // 0=EQ, 1=NE, 2=LT, 3=LE, 4=GT, 5=GE, 6=IN, 7=IS_NULL, 8=IS_NOT_NULL
    uint32_t num_lits;
    const uint8_t *lit_bytes;
    const uint32_t *lit_offs; // [num_lits + 1]
};

// Device-resident output populated via tqex_tcr_device_alloc_v1 by res_filtered_highcard_dict_minmax.
struct ResHighCardDictAggOut {
    uint64_t num_groups;
    uint64_t key_total_bytes;
    uint8_t key_has_nulls;
    uint8_t agg_has_nulls;
    uint8_t _pad[6];
    void *d_key_bytes;
    void *d_key_offsets;
    void *d_key_lengths;
    void *d_key_valid_bits;
    void *d_min_vals;
    void *d_max_vals;
    void *d_agg_valid_bits;
    void *d_count_star;
    void *d_count_val;
};

} // namespace tqex_gpu_store

extern "C" const tqex_gpu_store::GpuColumnStoreAPI *tqex_gpu_column_store_v1();
extern "C" int tqex_gpu_store_warmup_runtime_v1();
