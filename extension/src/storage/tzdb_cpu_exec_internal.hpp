// SPDX-License-Identifier: Apache-2.0
// Internal shared declarations and helpers for the split `.tzdb` CPU fast-path TUs.
// Strict -std=c++11; zero GPU library loads; zero NativePlan dependencies.
#pragma once

#include "storage/tzdb_cpu_exec.hpp"

#include "storage/gpu_column_store_loader.hpp"
#include "planner/kernel_registry.hpp"
#include "executor/table_cache_invalidation.hpp"
#include "storage/tzdb_duck_bridge.hpp"
#include "storage/tzdb_store.hpp"
#include "storage/duckdb_storage_stats.hpp"
#include "storage/row_group_pruner.hpp"
#include "abi/native_backend.hpp"
#include "tenzza_optimizer_hook.hpp"

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/function/table/table_scan.hpp"
#include "duckdb/common/types/date.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/common/types/timestamp.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/planner/filter/conjunction_filter.hpp"
#include "duckdb/planner/filter/constant_filter.hpp"
#include "duckdb/planner/filter/optional_filter.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#endif

namespace duckdb {
namespace tenzza {

#ifdef TENZZA_PACKED_VARCHAR_130

namespace tzdb_cpu_detail {

// ============================================================================
// Configuration & Hardware Cost Thresholds
// ============================================================================

bool CpuFastPathEnabled();
bool CpuFastPathForceColdBudgets();
bool CpuFastPathTraceEnabled();

static constexpr uint64_t kMiB = 1024ULL * 1024ULL;
// Cold-GPU avoidance budgets (applied when GPU runtime is not yet initialized).
static constexpr uint64_t kSmallUngroupedCompCap = 48ULL * kMiB;
static constexpr uint64_t kRleUngroupedCompCap = 200ULL * kMiB;
static constexpr uint64_t kSmallGroupedCompCap = 16ULL * kMiB;
static constexpr uint64_t kPrunedGroupedCompCap = 64ULL * kMiB;
static constexpr uint64_t kPrunedMaxRows = 4000000ULL;
// Warm-GPU steady-state budgets (applied when GPU runtime is already initialized and
// gpu_init_cost == 0): only ultra-tiny sub-millisecond plans stay on CPU while multi-MB
// scans execute concurrently across warm GPU streams.
static constexpr uint64_t kWarmCompCap = 2ULL * kMiB;
static constexpr uint64_t kWarmInnerCap = 8ULL * kMiB;
static constexpr uint64_t kWarmGroupedMaxRows = 500000ULL;
static constexpr int32_t kCpuPredIsNull = 100;
static constexpr int32_t kCpuPredIsNotNull = 101;

// ============================================================================
// Persistent Bounded Multi-Caller CPU Thread Pool (Lazy Spawn, Zero Busy-Spin)
// ============================================================================

class TzdbCpuPool {
public:
    static TzdbCpuPool &Instance();
    size_t NumWorkers() const { return max_workers_; }
    void ParallelFor(size_t n, const std::function<void(size_t)> &fn);

private:
    struct Job;
    struct WorkerFlagGuard;
    static size_t ComputeMaxWorkers();
    static bool &WorkerFlagSlot();
    static bool IsWorkerThread();
    TzdbCpuPool();
    ~TzdbCpuPool();
    void EnsureWorkersLocked(size_t need_workers);
    void UnlinkJobAtLocked(size_t idx);
    void UnlinkJobPtrLocked(Job *job);
    void WorkerLoop();

    std::mutex mu_;
    std::condition_variable cv_work_;
    bool stop_;
    size_t max_workers_;
    size_t rr_cursor_;
    std::atomic<size_t> active_job_count_;
    std::vector<Job *> active_jobs_;
    std::vector<std::thread> workers_;
};

// ============================================================================
// Inline Type, Predicate & Temporal Helpers
// ============================================================================

inline int64_t ReadFixedElemAsI64(const uint8_t *p, uint8_t logical_type) {
    switch (logical_type) {
    case TZDB_TYPE_BOOL:
    case TZDB_TYPE_UINT8:
        return static_cast<int64_t>(*p);
    case TZDB_TYPE_INT8:
        return static_cast<int64_t>(*reinterpret_cast<const int8_t *>(p));
    case TZDB_TYPE_INT16: {
        int16_t v = 0;
        std::memcpy(&v, p, sizeof(v));
        return static_cast<int64_t>(v);
    }
    case TZDB_TYPE_UINT16: {
        uint16_t v = 0;
        std::memcpy(&v, p, sizeof(v));
        return static_cast<int64_t>(v);
    }
    case TZDB_TYPE_INT32:
    case TZDB_TYPE_DATE: {
        int32_t v = 0;
        std::memcpy(&v, p, sizeof(v));
        return static_cast<int64_t>(v);
    }
    case TZDB_TYPE_UINT32: {
        uint32_t v = 0;
        std::memcpy(&v, p, sizeof(v));
        return static_cast<int64_t>(v);
    }
    case TZDB_TYPE_INT64:
    case TZDB_TYPE_TIMESTAMP:
    case TZDB_TYPE_TIMESTAMP_S:
    case TZDB_TYPE_TIMESTAMP_MS:
    case TZDB_TYPE_TIMESTAMP_NS: {
        int64_t v = 0;
        std::memcpy(&v, p, sizeof(v));
        return v;
    }
    default:
        return 0LL;
    }
}

inline bool BitValid(const uint64_t *vbits, uint32_t row) {
    return ((vbits[row >> 6u] >> (row & 63u)) & 1ULL) != 0ULL;
}

inline bool EvalFixedPred(int32_t op, int32_t in_count, const int64_t vals[8], bool is_valid,
                                 int64_t v) {
    if (op == kCpuPredIsNull) return !is_valid;
    if (op == kCpuPredIsNotNull) return is_valid;
    if (!is_valid) return false;
    switch (op) {
    case TENZZA_PRED_EQ: return v == vals[0];
    case TENZZA_PRED_NE: return v != vals[0];
    case TENZZA_PRED_LT: return v < vals[0];
    case TENZZA_PRED_LE: return v <= vals[0];
    case TENZZA_PRED_GT: return v > vals[0];
    case TENZZA_PRED_GE: return v >= vals[0];
    case TENZZA_PRED_IN:
        for (int32_t k = 0; k < in_count; ++k) {
            if (v == vals[k]) return true;
        }
        return false;
    default:
        return false;
    }
}

inline bool IsFixedPredAlwaysTrueForRg(const TzdbChunkDesc &cd,
                                              const TzdbCpuPredItem &pi) {
    if (pi.op == kCpuPredIsNotNull) {
        return cd.validity_mode == TZDB_VAL_ALL_VALID;
    }
    if (pi.op == kCpuPredIsNull) {
        return cd.validity_mode == TZDB_VAL_ALL_NULL;
    }
    if (cd.validity_mode != TZDB_VAL_ALL_VALID || cd.zone_map.has_min_max == 0u ||
        cd.zone_map.is_floating || cd.zone_map.is_unsigned) {
        return false;
    }
    const int64_t mn = cd.zone_map.min_i64;
    const int64_t mx = cd.zone_map.max_i64;
    if (mn > mx) return false;
    switch (pi.op) {
    case TENZZA_PRED_EQ:
        return mn == mx && mn == pi.vals[0];
    case TENZZA_PRED_NE:
        return mx < pi.vals[0] || mn > pi.vals[0];
    case TENZZA_PRED_LT:
        return mx < pi.vals[0];
    case TENZZA_PRED_LE:
        return mx <= pi.vals[0];
    case TENZZA_PRED_GT:
        return mn > pi.vals[0];
    case TENZZA_PRED_GE:
        return mn >= pi.vals[0];
    case TENZZA_PRED_IN: {
        if (mn != mx) return false;
        const int32_t cnt = (pi.in_count < 8) ? pi.in_count : 8;
        for (int32_t k = 0; k < cnt; ++k) {
            if (mn == pi.vals[k]) return true;
        }
        return false;
    }
    default:
        return false;
    }
}

inline bool EvalCasePredOp(int32_t op, bool is_valid, int64_t v, int64_t cmp_val) {
    if (!is_valid) return false;
    switch (op) {
    case TENZZA_PRED_EQ: return v == cmp_val;
    case TENZZA_PRED_NE: return v != cmp_val;
    case TENZZA_PRED_LT: return v < cmp_val;
    case TENZZA_PRED_LE: return v <= cmp_val;
    case TENZZA_PRED_GT: return v > cmp_val;
    case TENZZA_PRED_GE: return v >= cmp_val;
    default: return false;
    }
}

inline bool ByteSubstrContains(const uint8_t *hay, uint32_t hlen, const uint8_t *needle,
                                      uint32_t nlen) {
    if (nlen == 0u) return true;
    if (nlen > hlen) return false;
    const uint8_t first = needle[0];
    const uint32_t limit = hlen - nlen;
    uint32_t pos = 0u;
    while (pos <= limit) {
        const void *found = std::memchr(hay + pos, first, static_cast<size_t>(limit - pos + 1u));
        if (!found) return false;
        const uint32_t idx = static_cast<uint32_t>(static_cast<const uint8_t *>(found) - hay);
        if (nlen == 1u || std::memcmp(hay + idx + 1u, needle + 1u, nlen - 1u) == 0) {
            return true;
        }
        pos = idx + 1u;
    }
    return false;
}

inline int CompareBytesLex(const uint8_t *a, uint32_t alen, const uint8_t *b,
                                  uint32_t blen) {
    const uint32_t m = std::min<uint32_t>(alen, blen);
    if (m > 0u) {
        const int cmp = std::memcmp(a, b, m);
        if (cmp != 0) return cmp;
    }
    return (alen < blen) ? -1 : ((alen > blen) ? 1 : 0);
}

inline int64_t FloorDivI64(int64_t a, int64_t b) {
    int64_t q = a / b;
    int64_t r = a % b;
    if (r < 0LL) q -= 1LL;
    return q;
}

inline int64_t EvalTemporalExpr(int32_t opcode, int64_t ts_us) {
    switch (static_cast<TzdbCpuTemporalOp>(opcode)) {
    case TzdbCpuTemporalOp::DATE_TRUNC_SECOND:
        return FloorDivI64(ts_us, 1000000LL) * 1000000LL;
    case TzdbCpuTemporalOp::DATE_TRUNC_MINUTE:
        return FloorDivI64(ts_us, 60000000LL) * 60000000LL;
    case TzdbCpuTemporalOp::DATE_TRUNC_HOUR:
        return FloorDivI64(ts_us, 3600000000LL) * 3600000000LL;
    case TzdbCpuTemporalOp::DATE_TRUNC_DAY:
        return FloorDivI64(ts_us, 86400000000LL);
    case TzdbCpuTemporalOp::EXTRACT_MINUTE: {
        const int64_t total_sec = FloorDivI64(ts_us, 1000000LL);
        int64_t rem = total_sec % 3600LL;
        if (rem < 0LL) rem += 3600LL;
        return rem / 60LL;
    }
    default:
        return ts_us;
    }
}

// ============================================================================
// Shared Decoded Views, Plan Info & Plan-to-Execute Handoff Structs
// ============================================================================

// ============================================================================
// Parsed View over TZDB_INNER_VARCHAR_DICT_SUBSTREAM (Zero String Copies!)
// ============================================================================

struct DictSubstreamView {
    bool ok = false;
    uint32_t num_rows = 0u;
    uint32_t dict_entries = 0u;
    uint32_t total_dict_bytes = 0u;
    uint32_t empty_code = TZDB_NO_EMPTY_CODE;
    uint32_t code_bytes = 1u;
    uint8_t bytes_backwards = 0u;
    uint8_t ends_mode = 0u;
    const uint8_t *dict_ptr = nullptr;
    const uint8_t *codes_ptr = nullptr;
    // dict_starts[c], dict_lens[c] give exact slice inside dict_ptr for code c in [0..dict_entries)
    // (or inside fc_decoded_buf when ends_mode == 2).
    std::vector<uint32_t> dict_starts;
    std::vector<uint32_t> dict_lens;
    std::vector<uint8_t> fc_decoded_buf;

    inline uint32_t RowCode(uint32_t r) const {
        if (code_bytes == 1u) return codes_ptr[r];
        if (code_bytes == 2u) {
            return static_cast<uint32_t>(codes_ptr[r]) |
                   (static_cast<uint32_t>(codes_ptr[static_cast<size_t>(num_rows) + r]) << 8u);
        }
        return static_cast<uint32_t>(codes_ptr[r]) |
               (static_cast<uint32_t>(codes_ptr[static_cast<size_t>(num_rows) + r]) << 8u) |
               (static_cast<uint32_t>(codes_ptr[static_cast<size_t>(num_rows) * 2u + r]) << 16u);
    }

    inline const uint8_t *DictData(uint32_t code, uint32_t &len_out) const {
        len_out = dict_lens[code];
        const uint8_t *base = (ends_mode == 2u) ? fc_decoded_buf.data() : dict_ptr;
        return base + dict_starts[code];
    }
};

struct DecodedVarcharRg {
    bool use_dict_sub = false;
    bool all_null = false;
    DictSubstreamView dsv;
    std::vector<uint32_t> offsets;
    std::vector<uint8_t> bytes;
    std::vector<uint64_t> vbits;

    inline bool RowStr(uint32_t r, const uint8_t *&ptr, uint32_t &len) const {
        if (all_null) return false;
        if (use_dict_sub) {
            const uint32_t c = dsv.RowCode(r);
            if (c == 0u) return false;
            ptr = dsv.DictData(c, len);
            return true;
        }
        if (!vbits.empty() && !BitValid(vbits.data(), r)) return false;
        const uint32_t o0 = offsets[r];
        const uint32_t o1 = offsets[r + 1u];
        ptr = bytes.data() + o0;
        len = o1 - o0;
        return true;
    }
};

struct CpuGroupedKeyDesc {
    enum Kind { FIXED = 0, VARCHAR = 1, TEMPORAL = 2, STRING_CASE = 3 };
    Kind kind = FIXED;
    uint32_t col_idx = 0u;
    LogicalType type;
    int32_t temporal_opcode = 0;
};

struct CpuGroupedPlanInfo {
    std::vector<CpuGroupedKeyDesc> keys;
    std::vector<int32_t> agg_kinds; // static_cast<int32_t>(TzdbCpuAggKind::*)
    std::vector<int32_t> agg_cids;  // -1 for COUNT_STAR
    std::vector<LogicalType> agg_result_types;
    std::vector<uint32_t> case_pred_cids;
    std::vector<int32_t> case_pred_ops;
    std::vector<int64_t> case_pred_vals;
    std::string case_else_lit;
    uint32_t case_src_cidx = 0u;
    bool has_case = false;
    TzdbCpuPredSet pset;
    std::vector<uint32_t> all_cols;
};

uint64_t ComputePlanFingerprint(const TzdbCpuPlan &plan);

// One-shot thread-local handoff from IsSmallTzdbCpuPlanEligible() to TryExecuteSmallTzdbOnCpu()
// so predicate extraction and RowGroup ZoneMap pruning are never performed twice on the same
// query. Validated via plan/context/storage pointers, weak handle identity, table hash, and
// structural fingerprint, and consumed immediately on first execution.
struct CpuPlanPruneHandoff {
    const TzdbCpuPlan *plan_ptr;
    const ClientContext *ctx_ptr;
    const void *storage_ptr;
    TzdbCpuPlanKind kind;
    uint64_t table_hash;
    uint64_t plan_fingerprint;
    std::weak_ptr<TzdbTableHandle> tz_weak;
    bool has_prune;
    bool has_pred_set;
    bool has_linear_preds;
    bool has_grouped_info;
    RowGroupPruneResult prune_result;
    TzdbCpuPredSet pred_set;
    std::vector<TzdbCpuPredItem> linear_preds;
    std::vector<uint32_t> linear_pred_cids;
    CpuGroupedPlanInfo grouped_info;

    CpuPlanPruneHandoff()
        : plan_ptr(nullptr),
          ctx_ptr(nullptr),
          storage_ptr(nullptr),
          kind(TzdbCpuPlanKind::CONSTANT_ROW),
          table_hash(0ULL),
          plan_fingerprint(0ULL),
          has_prune(false),
          has_pred_set(false),
          has_linear_preds(false),
          has_grouped_info(false) {}

    void Reset() {
        plan_ptr = nullptr;
        ctx_ptr = nullptr;
        storage_ptr = nullptr;
        kind = TzdbCpuPlanKind::CONSTANT_ROW;
        table_hash = 0ULL;
        plan_fingerprint = 0ULL;
        tz_weak.reset();
        has_prune = false;
        has_pred_set = false;
        has_linear_preds = false;
        has_grouped_info = false;
        prune_result.Clear();
        pred_set = TzdbCpuPredSet();
        linear_preds.clear();
        linear_pred_cids.clear();
        grouped_info = CpuGroupedPlanInfo();
    }

    bool Matches(const ClientContext &ctx, const TzdbCpuPlan &plan, DuckTableEntry &dt,
                 const std::shared_ptr<TzdbTableHandle> &tz) const {
        if (plan_ptr != &plan || ctx_ptr != &ctx || storage_ptr != &dt.GetStorage() ||
            kind != plan.kind || !tz || table_hash != tz->table_hash() ||
            plan_fingerprint != ComputePlanFingerprint(plan)) {
            return false;
        }
        std::shared_ptr<TzdbTableHandle> locked = tz_weak.lock();
        return locked && locked.get() == tz.get();
    }
};

struct UngroupedAggAccum {
    uint64_t count = 0ULL;
    __int128 sum = 0;
    int64_t min_v = std::numeric_limits<int64_t>::max();
    int64_t max_v = std::numeric_limits<int64_t>::min();
};

// ============================================================================
// Core Shared Loader, Decode, Pruning & Cost Estimation Helpers
// ============================================================================

bool LoadInnerChunksBatch(const TzdbTableHandle &tz, uint32_t col_idx,
                          const std::vector<uint32_t> &rg_ids,
                          std::vector<std::shared_ptr<const std::vector<uint8_t>>> &out,
                          std::string &err);
bool IsCpuSupportedFixedType(const LogicalType &t);
Value MakeTypedFixedValue(const LogicalType &t, int64_t v);
bool DecodeFixedRgInnerToI64(const TzdbTableHandle &tz, uint32_t col_idx, uint32_t rg_idx,
                             const std::shared_ptr<const std::vector<uint8_t>> &inner_ptr,
                             std::vector<int64_t> &vals, std::vector<uint64_t> &vbits,
                             bool &all_valid, bool &all_null, std::string &err);
bool ParseVarcharDictSubstream(const uint8_t *in, uint32_t in_len, uint32_t expected_rows,
                               bool need_dict_offsets, DictSubstreamView &out);
bool DecodeSelectedFcDictGroups(const uint8_t *in, uint32_t in_len,
                                const std::vector<uint32_t> &code_counts,
                                DictSubstreamView &dsv);
bool DecodeSingleFcDictEntry(const uint8_t *in, uint32_t in_len, uint32_t code,
                             std::string &out_str);
bool OpenVarcharRgInner(const TzdbTableHandle &tz, uint32_t col_idx, uint32_t rg_idx,
                        const std::shared_ptr<const std::vector<uint8_t>> &inner_ptr,
                        bool need_dict_offsets, DecodedVarcharRg &out, std::string &err);

CpuPlanPruneHandoff &GetPlanHandoffSlot();
bool QuickStructuralPrecheck(const TzdbCpuPlan &plan);
bool ResolveTzdbTable(ClientContext &ctx, const TzdbCpuPlan &plan, DuckTableEntry *&dt_out,
                      std::shared_ptr<TzdbTableHandle> &tz_out);
bool ExtractLinearPreds(const TzdbCpuPlan &plan, DuckTableEntry &dt,
                        std::vector<TzdbCpuPredItem> &out_preds,
                        std::vector<uint32_t> &out_col_ids);
void BuildAllNonEmptyRgs(const TzdbTableHandle &tz, RowGroupPruneResult &pr);
bool PruneLinearTzdbRgsDirect(const TzdbTableHandle &tz, DuckTableEntry &dt,
                              const TzdbCpuScanSpec &scan,
                              const std::vector<TzdbCpuPredItem> &lin_preds,
                              const std::vector<uint32_t> &pred_cids,
                              RowGroupPruneResult &pr);
bool PruneTzdbRgsDirect(const TzdbTableHandle &tz, DuckTableEntry &dt,
                        const TzdbCpuScanSpec &scan, const TzdbCpuPredSet &pset,
                        RowGroupPruneResult &pr);
uint64_t SumUniqueColCompressedBytes(const TzdbTableHandle &tz,
                                     const std::vector<uint32_t> &cols);
void ComputeAllRgsWork(const TzdbTableHandle &tz, const std::vector<uint32_t> &cols,
                       uint64_t stop_inner_cap, uint64_t &total_inner_bytes_out,
                       uint64_t &rle_const_chunks_out, uint64_t &total_chunks_out,
                       bool &exceeded_inner_out);
void ComputeSurvivingColWork(const TzdbTableHandle &tz, const std::vector<uint32_t> &cols,
                             const std::vector<RowGroupInfo> &surviving,
                             uint64_t stop_comp_cap, uint64_t stop_inner_cap,
                             uint64_t &total_comp_bytes_out,
                             uint64_t &total_inner_bytes_out,
                             uint64_t &rle_const_chunks_out, uint64_t &total_chunks_out,
                             bool &exceeded_cap_out);
bool ExtractTemporalKeyExpr(const TzdbCpuPlan &plan, idx_t &out_expr_slot,
                            idx_t &out_ts_scan_slot, int32_t &out_opcode,
                            LogicalTypeId &out_key_type_id);
bool AreAllFixedColsResidentInGpuStore(const TzdbTableHandle &tz,
                                       const std::vector<uint32_t> &cols);

// ============================================================================
// Cross-TU Shape Executors & Compressed Reduction / Filter Kernels
// ============================================================================

bool TryReduceSingleColCompressed(const TzdbChunkDesc &cd, const TzdbColSchema &sc,
                                  const uint8_t *inner, uint32_t inner_len,
                                  const TzdbCpuPredItem *opt_pred, bool need_minmax,
                                  UngroupedAggAccum &acc, bool need_sum = true);

bool IsShape1UngroupedEligible(DuckTableEntry &dt, const TzdbTableHandle &tz,
                               const TzdbCpuPlan &plan, bool gpu_ready,
                               uint64_t &out_work_bytes, CpuPlanPruneHandoff &handoff);
bool ExecuteShape1Ungrouped(ExecutionContext &context, DuckTableEntry &dt,
                            const TzdbTableHandle &tz, const TzdbCpuPlan &plan,
                            DataChunk &chunk, TzdbCpuSourceState &state,
                            CpuPlanPruneHandoff *handoff);

bool ExtractShape2GroupedInfo(DuckTableEntry &dt, const TzdbCpuPlan &plan,
                              CpuGroupedPlanInfo &info);
bool IsShape2GroupedEligible(DuckTableEntry &dt, const TzdbTableHandle &tz,
                             const TzdbCpuPlan &plan, bool gpu_ready,
                             CpuPlanPruneHandoff &handoff);
bool ExecuteShape2Grouped(ExecutionContext &context, DuckTableEntry &dt,
                          const TzdbTableHandle &tz, const TzdbCpuPlan &plan,
                          DataChunk &chunk, TzdbCpuSourceState &state,
                          SourceResultType &out_res, CpuPlanPruneHandoff *handoff);

bool TryFilterSingleColCompressedLocal(const TzdbChunkDesc &cd, const TzdbColSchema &sc,
                                       const uint8_t *inner, uint32_t inner_len,
                                       const TzdbCpuPredItem &pred,
                                       std::vector<uint32_t> &rids_out);
bool IsShape3FilteredEligible(DuckTableEntry &dt, const TzdbTableHandle &tz,
                              const TzdbCpuPlan &plan, bool gpu_ready,
                              CpuPlanPruneHandoff &handoff);
bool ExecuteShape3Filtered(ExecutionContext &context, DuckTableEntry &dt,
                           const TzdbTableHandle &tz, const TzdbCpuPlan &plan,
                           DataChunk &chunk, TzdbCpuSourceState &state,
                           SourceResultType &out_res, CpuPlanPruneHandoff *handoff);
bool IsShape4FixedTopKEligible(DuckTableEntry &dt, const TzdbTableHandle &tz,
                               const TzdbCpuPlan &plan, bool gpu_ready,
                               CpuPlanPruneHandoff &handoff);
bool ExecuteShape4FixedTopK(ExecutionContext &context, DuckTableEntry &dt,
                            const TzdbTableHandle &tz, const TzdbCpuPlan &plan,
                            DataChunk &chunk, TzdbCpuSourceState &state,
                            CpuPlanPruneHandoff *handoff);

} // namespace tzdb_cpu_detail

#endif // TENZZA_PACKED_VARCHAR_130

} // namespace tenzza
} // namespace duckdb
