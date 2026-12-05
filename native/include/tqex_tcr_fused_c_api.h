// SPDX-License-Identifier: Apache-2.0
// Coarse-grained reusable TileLang-backed fused TCR GPU operator C ABI.
// Compiled into both libtqex_rocm_fast.so (zero LibTorch) and libtqex_libtorch.so,
// targeting both NVIDIA CUDA and AMD ROCm HIP.
#pragma once

#include <cstddef>
#include <cstdint>

namespace tqex_tcr_fused {

constexpr unsigned kMaxWorkers = 8;
constexpr unsigned kSlotsPerWorker = 2;
constexpr unsigned kPacketRows = 1u << 16; // 65,536 rows per pinned async slot

enum FixedReduceMode : int32_t {
    FIXED_FILTER_COUNT_I16 = 0,     // COUNT(*) WHERE col <pred> cmp_val
    FIXED_REDUCE_1COL_I16 = 1,      // SUM(c0), COUNT(c0)
    FIXED_REDUCE_2COL_I16 = 2,      // SUM(c0), COUNT(c0), SUM(c1), COUNT(c1)
    FIXED_REDUCE_1COL_I64_128 = 3,  // exact 128-bit (sum_hi, sum_lo, count)
    FIXED_MINMAX_I32 = 4,           // MIN(c0), MAX(c0), COUNT(c0)
    FIXED_REDUCE_2COL_I64_128 = 5,  // exact 128-bit 2-col (sum0_hi, sum0_lo, cnt0, sum1_hi, sum1_lo, cnt1)
};

enum PredOp : int32_t {
    PRED_NE = 0,
    PRED_EQ = 1,
    PRED_GT = 2,
    PRED_LT = 3,
};

struct FixedReduceSlot {
    void *col0;      // int16_t*, int32_t*, or int64_t* (pinned host memory)
    void *col1;      // int16_t* for 2COL_I16, else nullptr (pinned host memory)
    uint8_t *valid;  // uint8_t* optional validity mask (pinned host memory)
};

struct FixedReduceResult {
    int64_t sum0_lo;   // sum0 (or low 32-bit accumulated sum for I64_128, or filter count)
    int64_t sum0_hi;   // high 32-bit accumulated sum for I64_128
    int64_t count0;
    int64_t sum1;      // sum1 (or low 32-bit accumulated sum for 2COL_I64_128)
    int64_t sum1_hi;   // high 32-bit accumulated sum for 2COL_I64_128
    int64_t count1;
    int32_t min_i32;
    int32_t max_i32;
};

struct FixedReduceAPI {
    void *(*create)(int32_t mode, unsigned workers, int32_t pred_op, int32_t cmp_val);
    int (*acquire_slot)(void *ctx, unsigned worker, unsigned slot, FixedReduceSlot *out);
    int (*submit_slot)(void *ctx, unsigned worker, unsigned slot, unsigned rows, int32_t has_valid);
    int (*finish)(void *ctx, FixedReduceResult *out);
    void (*destroy)(void *ctx);
};

struct DistinctI64Slot {
    int64_t *values; // pinned host buffer of kPacketRows int64_t
    uint8_t *valid;  // pinned host buffer of kPacketRows uint8_t
};

struct DistinctI64API {
    void *(*create)(unsigned workers, uint64_t row_bound, uint64_t budget_bytes);
    int (*acquire_slot)(void *ctx, unsigned worker, unsigned slot, DistinctI64Slot *out);
    int (*submit_slot)(void *ctx, unsigned worker, unsigned slot, unsigned rows, int32_t has_valid);
    int (*finish)(void *ctx, uint64_t *distinct_count);
    void (*destroy)(void *ctx);
};

// 2-Stage Exact Heavy-Hitter Grouped Pair Aggregate (k0: i64/i16, k1: i32 -> COUNT, SUM(i16), AVG(i16))
constexpr unsigned kPairHeavyMaxWindow = 64;
constexpr unsigned kPairHeavyPacketRows = 1u << 16; // 65,536 rows per pinned async slot

struct PairHeavySlot {
    int64_t *k0;
    int64_t *k1;
    int64_t *v_sum;
    int64_t *v_avg;
    uint8_t *valid; // bits 0..3: k0, k1, sum, avg
};

struct PairHeavyRow {
    int64_t k0;
    int64_t k1;
    uint8_t key_valid; // bits 0..1: k0 valid, k1 valid
    uint8_t _pad[7];
    uint64_t count;
    int64_t sum;
    uint64_t sum_count;
    int64_t avg_sum;
    uint64_t avg_count;
};

struct PairHeavyAPI {
    void *(*create)(unsigned workers, uint64_t max_rows, uint64_t budget_bytes, int32_t track_nulls);
    int (*acquire_slot)(void *ctx, unsigned worker, unsigned slot, PairHeavySlot *out);
    int (*submit_slot)(void *ctx, unsigned worker, unsigned slot, unsigned rows, int32_t has_valid);
    int (*finish)(void *ctx, unsigned window, PairHeavyRow *out, unsigned *written);
    void (*destroy)(void *ctx);
};

// Shared GPU FSST batch slot (zero CPU FSST decode; 1 MiB compressed => guaranteed <= 8 MiB decoded).
constexpr unsigned kFsstMaxSegs = 64u;
constexpr unsigned kFsstMaxRows = 32768u;
constexpr unsigned kFsstMaxCBytes = 1u << 20;
constexpr unsigned kFsstMaxDecodedBytes = 8u << 20;
constexpr unsigned kFsstMaxBlocks = 256u;

struct FsstBatchSlot {
    uint8_t *cbytes;      // raw compressed FSST bytes (up to kFsstMaxCBytes)
    uint32_t *coffs;      // start offset in cbytes per row (up to kFsstMaxRows)
    uint32_t *clens;      // compressed byte len per row (up to kFsstMaxRows)
    uint32_t *weights;    // optional weight per row (up to kFsstMaxRows)
    uint64_t *sym_table;  // kFsstMaxSegs * 256 little-endian 1..8B symbols
    uint8_t *sym_len;     // kFsstMaxSegs * 256 symbol lengths
    uint32_t *blk_seg;    // segment index per block (up to kFsstMaxBlocks)
    uint32_t *blk_rstart; // first row index per block (up to kFsstMaxBlocks)
    uint32_t *blk_rend;   // exclusive end row index per block (up to kFsstMaxBlocks)
};

// Exact Streaming GPU String Distinct (Q06 & general COUNT(DISTINCT varchar))
constexpr unsigned kStrDistinctMaxRows = 65536;
constexpr unsigned kStrDistinctMaxBytes = 2u << 20; // 2 MiB per pinned async slot

struct StringDistinctSlot {
    uint8_t *bytes;
    uint32_t *ends; // length kStrDistinctMaxRows + 1, ends[0] = 0
};

struct StringDistinctAPI {
    void *(*create)(unsigned workers, uint64_t row_bound, uint64_t budget_bytes);
    int (*acquire_slot)(void *ctx, unsigned worker, unsigned slot, StringDistinctSlot *out);
    int (*submit_slot)(void *ctx, unsigned worker, unsigned slot, unsigned rows, unsigned byte_len);
    int (*acquire_fsst_slot)(void *ctx, unsigned worker, unsigned slot, FsstBatchSlot *out);
    int (*submit_fsst_slot)(void *ctx, unsigned worker, unsigned slot, unsigned rows,
                            unsigned cbyte_len, unsigned num_segs, unsigned num_blocks);
    int (*finish)(void *ctx, uint64_t *distinct_count);
    void (*destroy)(void *ctx);
};

// Fused String Transform + Length + Grouped Hash-Agg + Prefix-Guarded String MIN + HAVING (Q29)
constexpr unsigned kStrAggMaxRows = 65536;
constexpr unsigned kStrAggMaxBytes = 3u << 20; // 3 MiB per pinned async slot

struct StringKeyAggSlot {
    uint8_t *bytes;
    uint32_t *ends;    // length kStrAggMaxRows + 1, ends[0] = 0
    uint32_t *weights; // length kStrAggMaxRows (>= 1 per packed entry)
};

typedef int (*StringKeyAggEmitFn)(void *user_ctx,
                                  const uint8_t *key_bytes, uint32_t key_len,
                                  uint64_t count, uint64_t len_sum,
                                  const uint8_t *min_bytes, uint32_t min_len,
                                  int32_t min_is_null);

struct StringKeyAggAPI {
    void *(*create)(unsigned workers, uint64_t row_bound, uint64_t budget_bytes,
                    int32_t do_host_extract, int32_t byte_length, int32_t compute_min);
    int (*acquire_slot)(void *ctx, unsigned worker, unsigned slot, StringKeyAggSlot *out);
    int (*submit_slot)(void *ctx, unsigned worker, unsigned slot, unsigned rows, unsigned byte_len);
    int (*acquire_fsst_slot)(void *ctx, unsigned worker, unsigned slot, FsstBatchSlot *out);
    int (*submit_fsst_slot)(void *ctx, unsigned worker, unsigned slot, unsigned rows,
                            unsigned cbyte_len, unsigned num_segs, unsigned num_blocks);
    int (*finish)(void *ctx, uint64_t min_count_exclusive, int32_t descending, unsigned window,
                  StringKeyAggEmitFn emit, void *user_ctx);
    void (*destroy)(void *ctx);
};

// TileLang Shared-Memory Horspool Substring Filter (Count-Only OR Mask+MatchCount, TqexFastPool-backed)
constexpr unsigned kStrContainsMaxRows = 32768;
constexpr unsigned kStrContainsMaxBytes = 4u << 20; // 4 MiB per pinned async slot
constexpr unsigned kStrContainsMaxLiteral = 64;

struct StringContainsSlot {
    uint8_t *bytes;
    uint32_t *ends;    // length kStrContainsMaxRows + 1, ends[0] = 0
    uint32_t *weights; // count_only=1: length kStrContainsMaxRows; count_only=0: nullptr
    uint8_t *valid;    // count_only=0: optional validity length kStrContainsMaxRows; count_only=1: nullptr
    uint8_t *flags;    // count_only=0: output match flags length kStrContainsMaxRows
};

struct StringContainsAPI {
    void *(*create)(unsigned workers, const uint8_t *literal, unsigned lit_len,
                    int32_t negate, int32_t count_only);
    int (*acquire_slot)(void *ctx, unsigned worker, unsigned slot, StringContainsSlot *out);
    int (*submit_slot)(void *ctx, unsigned worker, unsigned slot, unsigned rows,
                       unsigned byte_len, int32_t has_valid);
    int (*acquire_fsst_slot)(void *ctx, unsigned worker, unsigned slot, FsstBatchSlot *out);
    int (*submit_fsst_slot)(void *ctx, unsigned worker, unsigned slot, unsigned rows,
                            unsigned cbyte_len, unsigned num_segs, unsigned num_blocks);
    // For count_only=0: waits for slot completion and returns match count in that slot.
    int (*wait_slot)(void *ctx, unsigned worker, unsigned slot, uint32_t *match_count_out);
    // For count_only=1: synchronizes all workers and returns total weighted match count.
    int (*finish_count)(void *ctx, uint64_t *total_count_out);
    void (*destroy)(void *ctx);
};

// Exact Weighted String Group-By Count Top-N (Q34, Q35, Q13 & general GROUP BY varchar ORDER BY COUNT(*) DESC LIMIT K)
// Lock-free zero-spin owned-key hash table supporting both weighted uncompressed & GPU-decoded FSST slots.
constexpr unsigned kStrCountMaxRows = 65536;
constexpr unsigned kStrCountMaxBytes = 3u << 20;

struct StringCountSlot {
    uint8_t *bytes;
    uint32_t *ends;    // length kStrCountMaxRows + 1, ends[0] = 0
    uint32_t *weights; // length kStrCountMaxRows (>= 1)
};

typedef int (*StringCountEmitFn)(void *user_ctx,
                                 const uint8_t *key_bytes, uint32_t key_len,
                                 int32_t is_null, uint64_t count);

struct StringCountTopNAPI {
    void *(*create)(unsigned workers, uint64_t row_bound, uint64_t budget_bytes);
    int (*acquire_slot)(void *ctx, unsigned worker, unsigned slot, StringCountSlot *out);
    int (*submit_slot)(void *ctx, unsigned worker, unsigned slot, unsigned rows, unsigned byte_len);
    int (*acquire_fsst_slot)(void *ctx, unsigned worker, unsigned slot, FsstBatchSlot *out);
    int (*submit_fsst_slot)(void *ctx, unsigned worker, unsigned slot, unsigned rows,
                            unsigned cbyte_len, unsigned num_segs, unsigned num_blocks);
    int (*add_null_count)(void *ctx, uint64_t null_rows);
    int (*finish)(void *ctx, unsigned window, StringCountEmitFn emit, void *user_ctx);
    void (*destroy)(void *ctx);
};

// General GPU Small-Group Filtered Aggregator (<= 65,536 surviving rows):
// Optional 2nd [NOT] LIKE predicate + 1 VARCHAR key + COUNT(*) + 0..2 MIN(VARCHAR) + 0..1 COUNT(DISTINCT int64).
constexpr unsigned kSmallGroupedMaxRows = 65536;

struct SmallTextCol {
    const uint8_t *bytes;
    const uint32_t *ends;  // length rows + 1, ends[0] = 0
    const uint8_t *valid;  // optional (nullptr => all valid)
    uint32_t nbytes;
};

struct SmallGroupedAggInput {
    unsigned rows;
    SmallTextCol key;
    int32_t has_filter;
    SmallTextCol filter_col;
    const uint8_t *filter_literal;
    uint32_t filter_lit_len;
    int32_t filter_negate;
    int32_t num_min_cols;       // 0, 1, or 2
    int32_t min0_aliases_filter;// 1 => min0 reuses filter_col (avoids duplicate upload)
    SmallTextCol min0;
    SmallTextCol min1;
    int32_t has_distinct_i64;
    const int64_t *distinct_vals;
    const uint8_t *distinct_valid; // optional (nullptr => all valid)
};

struct SmallGroupedAggRow {
    uint32_t key_row;        // representative input row index for group key
    uint32_t min0_row;       // input row index for MIN(col0), or UINT32_MAX if NULL
    uint32_t min1_row;       // input row index for MIN(col1), or UINT32_MAX if NULL
    uint32_t first_row;      // first matching input row index (tie-breaker)
    uint64_t count;          // COUNT(*)
    uint64_t distinct_count; // COUNT(DISTINCT int64)
};

struct SmallGroupedAggAPI {
    int (*run)(const SmallGroupedAggInput *in, unsigned window, SmallGroupedAggRow *out,
               unsigned *written);
};

} // namespace tqex_tcr_fused

extern "C" const tqex_tcr_fused::FixedReduceAPI *tqex_tl_fixed_reduce_v1();
extern "C" const tqex_tcr_fused::DistinctI64API *tqex_tl_distinct_i64_v1();
extern "C" const tqex_tcr_fused::PairHeavyAPI *tqex_tl_pair_heavy_v1();
extern "C" const tqex_tcr_fused::StringDistinctAPI *tqex_tl_string_distinct_v1();
extern "C" const tqex_tcr_fused::StringKeyAggAPI *tqex_tl_string_key_agg_v1();
extern "C" const tqex_tcr_fused::StringContainsAPI *tqex_tl_string_contains_v1();
extern "C" const tqex_tcr_fused::SmallGroupedAggAPI *tqex_tl_small_grouped_agg_v1();
extern "C" const tqex_tcr_fused::StringCountTopNAPI *tqex_tl_string_count_topn_v1();
