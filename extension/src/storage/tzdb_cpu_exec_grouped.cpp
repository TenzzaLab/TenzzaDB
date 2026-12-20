// SPDX-License-Identifier: Apache-2.0
// Shape 2 grouped aggregate executor (1..5 keys, flat/dense/general) for `.tzdb` CPU fast path.
// Strict -std=c++11; zero GPU library loads; zero NativePlan dependencies.
#include "storage/tzdb_cpu_exec_internal.hpp"

namespace duckdb {
namespace tenzza {

#ifdef TENZZA_PACKED_VARCHAR_130

namespace tzdb_cpu_detail {

namespace {

// or 0xFFFFFFFFu for CASE else_literal -> ZERO per-row string hashing/copying!).
struct RgGroupKey {
    int64_t vals[5];
    uint8_t valid_mask;
    uint8_t nkeys;

    RgGroupKey() : valid_mask(0u), nkeys(0u) {
        for (int i = 0; i < 5; ++i) vals[i] = 0LL;
    }

    bool operator==(const RgGroupKey &o) const {
        if (valid_mask != o.valid_mask) return false;
        for (uint8_t i = 0u; i < nkeys; ++i) {
            if (vals[i] != o.vals[i]) return false;
        }
        return true;
    }
};

struct RgGroupKeyHash {
    size_t operator()(const RgGroupKey &k) const {
        uint64_t h = 0x9E3779B97F4A7C15ULL ^ static_cast<uint64_t>(k.valid_mask);
        for (uint8_t i = 0u; i < k.nkeys; ++i) {
            h ^= tzdb_mix64(static_cast<uint64_t>(k.vals[i]) + 0x9E3779B97F4A7C15ULL * (i + 1u));
            h *= 0xBF58476D1CE4E5B9ULL;
        }
        return static_cast<size_t>(h);
    }
};

struct GlobalGroupKey {
    int64_t ivals[5];
    std::string svals[5];
    uint8_t valid_mask;
    uint8_t str_mask;
    uint8_t nkeys;

    GlobalGroupKey() : valid_mask(0u), str_mask(0u), nkeys(0u) {
        for (int i = 0; i < 5; ++i) ivals[i] = 0LL;
    }

    bool operator==(const GlobalGroupKey &o) const {
        if (valid_mask != o.valid_mask) return false;
        for (uint8_t i = 0u; i < nkeys; ++i) {
            if (((valid_mask >> i) & 1u) == 0u) continue;
            if (((str_mask >> i) & 1u) != 0u) {
                if (svals[i] != o.svals[i]) return false;
            } else {
                if (ivals[i] != o.ivals[i]) return false;
            }
        }
        return true;
    }
};

struct GlobalGroupKeyHash {
    size_t operator()(const GlobalGroupKey &k) const {
        uint64_t h = 0x9E3779B97F4A7C15ULL ^ static_cast<uint64_t>(k.valid_mask);
        for (uint8_t i = 0u; i < k.nkeys; ++i) {
            if (((k.valid_mask >> i) & 1u) == 0u) continue;
            if (((k.str_mask >> i) & 1u) != 0u) {
                h ^= tzdb_hash_bytes64(reinterpret_cast<const uint8_t *>(k.svals[i].data()),
                                       static_cast<uint32_t>(k.svals[i].size()));
            } else {
                h ^= tzdb_mix64(static_cast<uint64_t>(k.ivals[i]));
            }
            h *= 0xBF58476D1CE4E5B9ULL;
        }
        return static_cast<size_t>(h);
    }
};

struct GroupAggPayload {
    UngroupedAggAccum aggs[4];
};

static inline void MergeGroupPayload(GroupAggPayload &dst, const GroupAggPayload &src,
                                     size_t num_aggs) {
    for (size_t a = 0u; a < num_aggs; ++a) {
        if (src.aggs[a].count == 0ULL) continue;
        dst.aggs[a].count += src.aggs[a].count;
        dst.aggs[a].sum += src.aggs[a].sum;
        if (src.aggs[a].min_v < dst.aggs[a].min_v) dst.aggs[a].min_v = src.aggs[a].min_v;
        if (src.aggs[a].max_v > dst.aggs[a].max_v) dst.aggs[a].max_v = src.aggs[a].max_v;
    }
}

static inline size_t NextPow2AtLeast(size_t n, size_t min_cap) {
    size_t cap = min_cap;
    while (cap < n) cap <<= 1u;
    return cap;
}

static inline uint64_t HashIntTuple4(const int64_t kv[4], uint8_t nkeys, uint8_t vmask) {
    if (nkeys == 1u) {
        const uint64_t h =
            tzdb_mix64(static_cast<uint64_t>(kv[0]) ^
                       (static_cast<uint64_t>(vmask) * 0xBF58476D1CE4E5B9ULL));
        return h ? h : 1ULL;
    }
    uint64_t h = 0x9E3779B97F4A7C15ULL ^ static_cast<uint64_t>(vmask);
    for (uint8_t i = 0u; i < nkeys; ++i) {
        h ^= tzdb_mix64(static_cast<uint64_t>(kv[i]) + 0x9E3779B97F4A7C15ULL * (i + 1u));
        h *= 0xBF58476D1CE4E5B9ULL;
    }
    h ^= h >> 33u;
    return h ? h : 1ULL;
}

// Cache-line-friendly flat open-addressing hash map for 1..4 integer/temporal keys + COUNT(*).
struct FlatIntCountSlot {
    int64_t k[4];
    uint64_t cnt;
    uint64_t hash;
    uint8_t vmask;
    uint8_t used;

    FlatIntCountSlot() : cnt(0ULL), hash(0ULL), vmask(0u), used(0u) {
        k[0] = 0LL;
        k[1] = 0LL;
        k[2] = 0LL;
        k[3] = 0LL;
    }
};

struct FlatIntCountMap {
    std::vector<FlatIntCountSlot> slots;
    size_t count = 0u;
    uint8_t nkeys = 1u;

    void Init(uint8_t nk, size_t initial_cap) {
        nkeys = nk;
        count = 0u;
        slots.assign(NextPow2AtLeast(initial_cap, 16u), FlatIntCountSlot());
    }

    void Grow() {
        const size_t old_cap = slots.size();
        const size_t new_cap = (old_cap == 0u) ? 64u : (old_cap << 1u);
        std::vector<FlatIntCountSlot> ns(new_cap, FlatIntCountSlot());
        const size_t mask = new_cap - 1u;
        for (size_t i = 0u; i < old_cap; ++i) {
            if (!slots[i].used) continue;
            size_t pos = static_cast<size_t>(slots[i].hash) & mask;
            while (ns[pos].used) pos = (pos + 1u) & mask;
            ns[pos] = slots[i];
        }
        slots.swap(ns);
    }

    inline void AddWithHash(const int64_t kv[4], uint8_t vmask, uint64_t h, uint64_t delta) {
        if (slots.empty()) Init(nkeys, 64u);
        if ((count + 1u) * 10u >= slots.size() * 7u) Grow();
        const size_t mask = slots.size() - 1u;
        size_t pos = static_cast<size_t>(h) & mask;
        for (;;) {
            FlatIntCountSlot &s = slots[pos];
            if (!s.used) {
                s.k[0] = kv[0];
                s.k[1] = kv[1];
                s.k[2] = kv[2];
                s.k[3] = kv[3];
                s.cnt = delta;
                s.hash = h;
                s.vmask = vmask;
                s.used = 1u;
                ++count;
                return;
            }
            if (s.hash == h && s.vmask == vmask && s.k[0] == kv[0] && s.k[1] == kv[1] &&
                s.k[2] == kv[2] && s.k[3] == kv[3]) {
                s.cnt += delta;
                return;
            }
            pos = (pos + 1u) & mask;
        }
    }

    inline void Add(const int64_t kv[4], uint8_t vmask, uint64_t delta) {
        AddWithHash(kv, vmask, HashIntTuple4(kv, nkeys, vmask), delta);
    }
};

// Zero-copy 24-byte flat slot for single-VARCHAR dictionary COUNT(*) partitioned merge.
struct FlatStr1Slot {
    uint64_t hash;
    uint64_t cnt;
    uint32_t ri;
    uint32_t code; // 0 == empty slot (valid dictionary codes are >= 1)

    FlatStr1Slot() : hash(0ULL), cnt(0ULL), ri(0u), code(0u) {}
    FlatStr1Slot(uint64_t h, uint64_t c, uint32_t r, uint32_t d)
        : hash(h), cnt(c), ri(r), code(d) {}
};

// Zero-copy flat slot for 1-VARCHAR/CASE + 0..3 fixed/temporal keys COUNT(*) partitioned merge.
struct FlatStrMultiSlot {
    uint64_t hash;
    int64_t k[4];
    uint64_t cnt;
    uint32_t ri;
    uint8_t vmask;
    uint8_t used;

    FlatStrMultiSlot() : hash(0ULL), cnt(0ULL), ri(0u), vmask(0u), used(0u) {
        k[0] = 0LL;
        k[1] = 0LL;
        k[2] = 0LL;
        k[3] = 0LL;
    }
};

struct Shape2ResultRow {
    GlobalGroupKey key;
    GroupAggPayload pay;
};


} // namespace

bool ExecuteShape2Grouped(ExecutionContext &context, DuckTableEntry &dt,
                                 const TzdbTableHandle &tz, const TzdbCpuPlan &plan,
                                 DataChunk &chunk, TzdbCpuSourceState &state,
                                 SourceResultType &out_res, CpuPlanPruneHandoff *handoff) {
    (void)context;
    // Handle multi-chunk pagination if already materialized.
    if (state.stage_materialized) {
        const size_t total =
            state.stage_output_columns.empty() ? 0u : state.stage_output_columns[0].size();
        if (state.stage_output_offset >= total) {
            chunk.SetCardinality(0);
            out_res = SourceResultType::FINISHED;
            return true;
        }
        const idx_t cnt =
            std::min<idx_t>(STANDARD_VECTOR_SIZE, total - state.stage_output_offset);
        chunk.SetCardinality(cnt);
        for (idx_t c = 0u; c < chunk.ColumnCount(); ++c) {
            for (idx_t r = 0u; r < cnt; ++r) {
                chunk.SetValue(c, r,
                               state.stage_output_columns[c][state.stage_output_offset + r]);
            }
        }
        state.stage_output_offset += cnt;
        out_res = (state.stage_output_offset >= total) ? SourceResultType::FINISHED
                                                       : SourceResultType::HAVE_MORE_OUTPUT;
        return true;
    }

    CpuGroupedPlanInfo info;
    if (handoff && handoff->has_grouped_info) {
        info = std::move(handoff->grouped_info);
    } else if (!ExtractShape2GroupedInfo(dt, plan, info)) {
        return false;
    }
    RowGroupPruneResult pr;
    if (handoff && handoff->has_prune) {
        pr = std::move(handoff->prune_result);
    } else if (!PruneTzdbRgsDirect(tz, dt, *plan.scan, info.pset, pr)) {
        return false;
    }
    if (pr.pruned_rgs > 0u) AddStorageRgPruned(static_cast<int64_t>(pr.pruned_rgs));

    if (pr.surviving.empty()) {
        chunk.SetCardinality(0);
        SetStorageBackend("tzdb");
        SetStorageIoTransport(IoTransportKindToName(tz.transport_kind()));
        if (state.hook_state_ref) {
            state.hook_state_ref->RecordExecutionPath("fused", "tzdb_cpu_grouped_agg");
        }
        out_res = SourceResultType::FINISHED;
        return true;
    }

    std::vector<uint32_t> rg_ids;
    rg_ids.reserve(pr.surviving.size());
    for (size_t i = 0u; i < pr.surviving.size(); ++i) rg_ids.push_back(pr.surviving[i].rg_idx);

    const TzdbCpuScanSpec &scan = *plan.scan;
    std::vector<uint32_t> pred_cids(info.pset.fixed_preds.size(), 0u);
    for (size_t i = 0u; i < info.pset.fixed_preds.size(); ++i) {
        pred_cids[i] = static_cast<uint32_t>(
            TzdbCpuResolveStorageIndex(dt, scan.column_ids[info.pset.fixed_preds[i].scan_slot])
                .GetPrimaryIndex());
    }
    const uint32_t ne_cidx = info.pset.has_nonempty_str
                                 ? static_cast<uint32_t>(
                                       TzdbCpuResolveStorageIndex(
                                           dt, scan.column_ids[info.pset.nonempty_str_slot])
                                           .GetPrimaryIndex())
                                 : TENZZA_NO_COL;
    const uint32_t like_cidx = info.pset.has_like
                                   ? static_cast<uint32_t>(
                                         TzdbCpuResolveStorageIndex(
                                             dt, scan.column_ids[info.pset.like_slot])
                                             .GetPrimaryIndex())
                                   : TENZZA_NO_COL;

    // Columns referenced by keys, aggs, CASE predicates, or string filters must be loaded for
    // every surviving RG; columns ONLY referenced by fixed predicates skip tautology RGs!
    std::unordered_set<uint32_t> full_load_cols;
    for (size_t k = 0u; k < info.keys.size(); ++k) full_load_cols.insert(info.keys[k].col_idx);
    for (size_t a = 0u; a < info.agg_cids.size(); ++a) {
        if (info.agg_cids[a] >= 0) full_load_cols.insert(static_cast<uint32_t>(info.agg_cids[a]));
    }
    if (info.has_case) {
        full_load_cols.insert(info.case_src_cidx);
        for (size_t cp = 0u; cp < info.case_pred_cids.size(); ++cp) {
            full_load_cols.insert(info.case_pred_cids[cp]);
        }
    }
    if (ne_cidx != TENZZA_NO_COL) full_load_cols.insert(ne_cidx);
    if (like_cidx != TENZZA_NO_COL) full_load_cols.insert(like_cidx);

    std::vector<uint32_t> uniq_cols = info.all_cols;
    std::sort(uniq_cols.begin(), uniq_cols.end());
    uniq_cols.erase(std::unique(uniq_cols.begin(), uniq_cols.end()), uniq_cols.end());

    std::unordered_map<uint32_t, std::vector<std::shared_ptr<const std::vector<uint8_t>>>> col_inners;
    std::string err;
    for (size_t i = 0u; i < uniq_cols.size(); ++i) {
        const uint32_t cidx = uniq_cols[i];
        if (full_load_cols.find(cidx) != full_load_cols.end()) {
            if (!LoadInnerChunksBatch(tz, cidx, rg_ids, col_inners[cidx], err)) {
                return false;
            }
        } else {
            auto &vec = col_inners[cidx];
            vec.assign(rg_ids.size(), std::shared_ptr<const std::vector<uint8_t>>());
            std::vector<uint32_t> need_rgs;
            std::vector<size_t> need_pos;
            need_rgs.reserve(rg_ids.size());
            need_pos.reserve(rg_ids.size());
            for (size_t ri = 0u; ri < rg_ids.size(); ++ri) {
                const uint32_t rg = rg_ids[ri];
                const TzdbChunkDesc &cd = tz.chunk(cidx, rg);
                bool need = false;
                for (size_t p = 0u; p < info.pset.fixed_preds.size(); ++p) {
                    if (pred_cids[p] != cidx) continue;
                    if (!IsFixedPredAlwaysTrueForRg(cd, info.pset.fixed_preds[p])) {
                        need = true;
                        break;
                    }
                }
                if (need) {
                    need_rgs.push_back(rg);
                    need_pos.push_back(ri);
                }
            }
            if (!need_rgs.empty()) {
                std::vector<std::shared_ptr<const std::vector<uint8_t>>> sub_inners;
                if (!LoadInnerChunksBatch(tz, cidx, need_rgs, sub_inners, err)) {
                    return false;
                }
                for (size_t j = 0u; j < need_pos.size(); ++j) {
                    vec[need_pos[j]] = std::move(sub_inners[j]);
                }
            }
        }
    }

    const size_t nrg = rg_ids.size();
    const size_t nkeys = info.keys.size();
    const size_t naggs = info.agg_kinds.size();
    uint8_t str_mask = 0u;
    size_t num_str_keys = 0u;
    size_t single_str_key_idx = 0u;
    for (size_t k = 0u; k < nkeys; ++k) {
        if (info.keys[k].kind == CpuGroupedKeyDesc::VARCHAR ||
            info.keys[k].kind == CpuGroupedKeyDesc::STRING_CASE) {
            str_mask |= static_cast<uint8_t>(1u << k);
            single_str_key_idx = k;
            ++num_str_keys;
        }
    }

    const bool fast_single_fixed_count_star =
        (nkeys == 1u && info.keys[0].kind == CpuGroupedKeyDesc::FIXED && naggs == 1u &&
         info.agg_kinds[0] == static_cast<int32_t>(TzdbCpuAggKind::COUNT_STAR) && !info.pset.has_like &&
         !info.pset.has_nonempty_str &&
         (info.pset.fixed_preds.empty() ||
          (info.pset.fixed_preds.size() == 1u && pred_cids[0] == info.keys[0].col_idx)));

    const idx_t agg_off = plan.GroupedAggregateSourceOffset();
    const size_t offset = (plan.grouped_offset > 0) ? static_cast<size_t>(plan.grouped_offset) : 0u;
    const bool has_limit = (plan.grouped_limit >= 0);
    const size_t keep_k = has_limit ? (offset + static_cast<size_t>(plan.grouped_limit)) : 0u;
    const bool can_prune = (has_limit && !plan.grouped_order_sources.empty());
    static constexpr int64_t kCaseElseSentinel = -1LL;
    static constexpr size_t kParts = 32u;

    struct DecFixed {
        std::vector<int64_t> vals;
        std::vector<uint64_t> vbits;
        bool all_valid = false;
        bool all_null = false;
    };

    auto eval_rg_filters = [&](size_t ri, uint32_t rg, uint32_t nrows,
                               std::unordered_map<uint32_t, DecFixed> &fixed_cols,
                               std::unordered_map<uint32_t, DecodedVarcharRg> &str_cols,
                               bool defer_ne_col, uint32_t defer_str_cidx,
                               std::vector<uint32_t> &active_rows, bool &use_all_rows,
                               std::atomic<bool> &failed_flag) -> bool {
        auto get_fixed = [&](uint32_t cidx) -> const DecFixed * {
            auto it = fixed_cols.find(cidx);
            if (it != fixed_cols.end()) return &it->second;
            DecFixed df;
            std::string lerr;
            if (!DecodeFixedRgInnerToI64(tz, cidx, rg, col_inners[cidx][ri], df.vals, df.vbits,
                                         df.all_valid, df.all_null, lerr)) {
                failed_flag.store(true, std::memory_order_release);
                return nullptr;
            }
            auto ins = fixed_cols.emplace(cidx, std::move(df));
            return &ins.first->second;
        };
        auto get_str = [&](uint32_t cidx, bool need_offsets) -> const DecodedVarcharRg * {
            auto it = str_cols.find(cidx);
            if (it != str_cols.end()) {
                if (!need_offsets || !it->second.use_dict_sub ||
                    !it->second.dsv.dict_starts.empty()) {
                    return &it->second;
                }
            }
            DecodedVarcharRg dv;
            std::string lerr;
            if (!OpenVarcharRgInner(tz, cidx, rg, col_inners[cidx][ri], need_offsets, dv, lerr)) {
                failed_flag.store(true, std::memory_order_release);
                return nullptr;
            }
            str_cols[cidx] = std::move(dv);
            return &str_cols[cidx];
        };

        const bool eval_ne = info.pset.has_nonempty_str && !(defer_ne_col && ne_cidx == defer_str_cidx);
        const bool eval_like = info.pset.has_like && !(defer_ne_col && like_cidx == defer_str_cidx);

        struct ActivePred {
            size_t idx;
            int priority;
            uint64_t zm_span;
        };
        ActivePred stack_preds[16];
        std::vector<ActivePred> heap_preds;
        ActivePred *act_preds = stack_preds;
        if (info.pset.fixed_preds.size() > 16u) {
            heap_preds.resize(info.pset.fixed_preds.size());
            act_preds = heap_preds.data();
        }
        size_t n_act = 0u;
        for (size_t p = 0u; p < info.pset.fixed_preds.size(); ++p) {
            const TzdbChunkDesc &cd = tz.chunk(pred_cids[p], rg);
            const TzdbCpuPredItem &pi = info.pset.fixed_preds[p];
            if (IsFixedPredAlwaysTrueForRg(cd, pi)) continue;
            int prio = 4;
            if (pi.op == TENZZA_PRED_EQ) {
                prio = 0;
            } else if (pi.op == TENZZA_PRED_IN) {
                prio = 1;
            } else if (pi.op == TENZZA_PRED_NE) {
                prio = 2;
            } else if (pi.op == TENZZA_PRED_LT || pi.op == TENZZA_PRED_LE ||
                       pi.op == TENZZA_PRED_GT || pi.op == TENZZA_PRED_GE) {
                prio = 3;
            }
            uint64_t span = 0ULL;
            if (cd.zone_map.has_min_max != 0u && !cd.zone_map.is_floating &&
                !cd.zone_map.is_unsigned && cd.zone_map.max_i64 >= cd.zone_map.min_i64) {
                span = static_cast<uint64_t>(cd.zone_map.max_i64) -
                       static_cast<uint64_t>(cd.zone_map.min_i64);
            }
            act_preds[n_act++] = ActivePred{p, prio, span};
        }

        if (n_act == 0u && !eval_ne && !eval_like) {
            use_all_rows = true;
            return true;
        }
        use_all_rows = false;
        active_rows.clear();

        if (n_act == 0u) {
            active_rows.resize(nrows);
            for (uint32_t r = 0u; r < nrows; ++r) active_rows[r] = r;
        } else {
            if (n_act > 1u) {
                std::sort(act_preds, act_preds + n_act,
                          [](const ActivePred &a, const ActivePred &b) {
                              if (a.priority != b.priority) return a.priority < b.priority;
                              if (a.zm_span != b.zm_span) return a.zm_span > b.zm_span;
                              return a.idx < b.idx;
                          });
            }
            for (size_t ap = 0u; ap < n_act; ++ap) {
                const size_t p = act_preds[ap].idx;
                const uint32_t pc = pred_cids[p];
                const TzdbCpuPredItem &pi = info.pset.fixed_preds[p];
                if (ap == 0u) {
                    bool handled_compressed = false;
                    if (pi.op == TENZZA_PRED_EQ &&
                        fixed_cols.find(pc) == fixed_cols.end()) {
                        const TzdbChunkDesc &cd = tz.chunk(pc, rg);
                        const TzdbColSchema &sc = tz.col_schema(pc);
                        const auto &inptr = col_inners[pc][ri];
                        handled_compressed = TryFilterSingleColCompressedLocal(
                            cd, sc, inptr ? inptr->data() : nullptr,
                            inptr ? static_cast<uint32_t>(inptr->size()) : 0u, pi, active_rows);
                    }
                    if (!handled_compressed) {
                        active_rows.clear();
                        const DecFixed *df = get_fixed(pc);
                        if (!df) return false;
                        active_rows.reserve(nrows);
                        if (df->all_null) {
                            if (pi.op == kCpuPredIsNull) {
                                active_rows.resize(nrows);
                                for (uint32_t r = 0u; r < nrows; ++r) active_rows[r] = r;
                            }
                        } else if (df->all_valid) {
                            const int64_t *vp = df->vals.data();
                            for (uint32_t r = 0u; r < nrows; ++r) {
                                if (EvalFixedPred(pi.op, pi.in_count, pi.vals, true, vp[r])) {
                                    active_rows.push_back(r);
                                }
                            }
                        } else {
                            const int64_t *vp = df->vals.data();
                            const uint64_t *vb = df->vbits.data();
                            for (uint32_t r = 0u; r < nrows; ++r) {
                                const bool ok = BitValid(vb, r);
                                if (EvalFixedPred(pi.op, pi.in_count, pi.vals, ok,
                                                  ok ? vp[r] : 0LL)) {
                                    active_rows.push_back(r);
                                }
                            }
                        }
                    }
                } else {
                    const DecFixed *df = get_fixed(pc);
                    if (!df) return false;
                    size_t w = 0u;
                    const int64_t *vp = df->vals.data();
                    const uint64_t *vb = df->vbits.empty() ? nullptr : df->vbits.data();
                    for (size_t j = 0u; j < active_rows.size(); ++j) {
                        const uint32_t r = active_rows[j];
                        const bool ok = !df->all_null && (df->all_valid || BitValid(vb, r));
                        if (EvalFixedPred(pi.op, pi.in_count, pi.vals, ok, ok ? vp[r] : 0LL)) {
                            active_rows[w++] = r;
                        }
                    }
                    active_rows.resize(w);
                }
                if (active_rows.empty()) return false;
            }
        }

        if (eval_ne) {
            const DecodedVarcharRg *dv = get_str(ne_cidx, false);
            if (!dv || dv->all_null) return false;
            size_t w = 0u;
            if (dv->use_dict_sub) {
                const uint32_t ec = dv->dsv.empty_code;
                for (size_t j = 0u; j < active_rows.size(); ++j) {
                    const uint32_t r = active_rows[j];
                    const uint32_t c = dv->dsv.RowCode(r);
                    if (c != 0u && c != ec) active_rows[w++] = r;
                }
            } else {
                for (size_t j = 0u; j < active_rows.size(); ++j) {
                    const uint32_t r = active_rows[j];
                    const uint8_t *p = nullptr;
                    uint32_t len = 0u;
                    if (dv->RowStr(r, p, len) && len > 0u) active_rows[w++] = r;
                }
            }
            active_rows.resize(w);
            if (active_rows.empty()) return false;
        }
        if (eval_like) {
            const DecodedVarcharRg *dv = get_str(like_cidx, true);
            if (!dv || dv->all_null) return false;
            const uint8_t *lit = info.pset.like_lit.empty() ? nullptr : info.pset.like_lit.data();
            const uint32_t llen = static_cast<uint32_t>(info.pset.like_lit.size());
            const bool neg = (info.pset.like_negate != 0);
            size_t w = 0u;
            if (dv->use_dict_sub) {
                const uint32_t de = dv->dsv.dict_entries;
                std::vector<uint8_t> dmatch(de, 0u);
                for (uint32_t c = 1u; c < de; ++c) {
                    uint32_t sl = 0u;
                    const uint8_t *sp = dv->dsv.DictData(c, sl);
                    dmatch[c] = (ByteSubstrContains(sp, sl, lit, llen) != neg) ? 1u : 0u;
                }
                for (size_t j = 0u; j < active_rows.size(); ++j) {
                    const uint32_t r = active_rows[j];
                    if (dmatch[dv->dsv.RowCode(r)]) active_rows[w++] = r;
                }
            } else {
                for (size_t j = 0u; j < active_rows.size(); ++j) {
                    const uint32_t r = active_rows[j];
                    const uint8_t *sp = nullptr;
                    uint32_t sl = 0u;
                    if (dv->RowStr(r, sp, sl)) {
                        if (ByteSubstrContains(sp, sl, lit, llen) != neg) active_rows[w++] = r;
                    }
                }
            }
            active_rows.resize(w);
            if (active_rows.empty()) return false;
        }
        return true;
    };

    const bool use_fast_2a =
        (str_mask == 0u && nkeys <= 4u && naggs == 1u &&
         info.agg_kinds[0] == static_cast<int32_t>(TzdbCpuAggKind::COUNT_STAR));

    bool all_single_str_dict_sub = false;
    if (!use_fast_2a && num_str_keys == 1u && nkeys <= 4u && naggs == 1u &&
        info.agg_kinds[0] == static_cast<int32_t>(TzdbCpuAggKind::COUNT_STAR)) {
        all_single_str_dict_sub = true;
        const uint32_t sc_col = info.keys[single_str_key_idx].col_idx;
        for (size_t ri = 0u; ri < nrg; ++ri) {
            const TzdbChunkDesc &cd = tz.chunk(sc_col, rg_ids[ri]);
            if (cd.validity_mode != TZDB_VAL_ALL_NULL && cd.row_count > 0u &&
                cd.inner_codec != TZDB_INNER_VARCHAR_DICT_SUBSTREAM) {
                all_single_str_dict_sub = false;
                break;
            }
        }
    }
    const bool use_fast_2b1 =
        (all_single_str_dict_sub && nkeys == 1u && info.keys[0].kind == CpuGroupedKeyDesc::VARCHAR);
    const bool use_fast_2b2 = (all_single_str_dict_sub && !use_fast_2b1);

    std::vector<Shape2ResultRow> rows;
    std::atomic<bool> failed(false);

    if (use_fast_2a) {
        // ====================================================================
        // Fast Path 2A: Zero-Alloc Flat Open-Addressing Fixed/Temporal COUNT(*)
        // ====================================================================
        std::vector<FlatIntCountMap> rg_flat(nrg);
        TzdbCpuPool::Instance().ParallelFor(nrg, [&](size_t ri) {
            if (failed.load(std::memory_order_acquire)) return;
            const uint32_t rg = rg_ids[ri];
            const uint32_t nrows = tz.row_count(rg);
            if (nrows == 0u) return;

            FlatIntCountMap &fm = rg_flat[ri];
            fm.nkeys = static_cast<uint8_t>(nkeys);

            // Compressed-domain RLE/CONSTANT single-key grouped COUNT(*) directly into flat table.
            if (fast_single_fixed_count_star) {
                const uint32_t kc = info.keys[0].col_idx;
                const TzdbChunkDesc &cd = tz.chunk(kc, rg);
                const TzdbColSchema &sc = tz.col_schema(kc);
                const auto &inptr = col_inners[kc][ri];
                const TzdbCpuPredItem *pptr =
                    info.pset.fixed_preds.empty() ? nullptr : &info.pset.fixed_preds[0];
                if (pptr && IsFixedPredAlwaysTrueForRg(cd, *pptr)) {
                    pptr = nullptr;
                }
                if (cd.validity_mode == TZDB_VAL_ALL_VALID && inptr &&
                    (cd.inner_codec == TZDB_INNER_CONSTANT || cd.inner_codec == TZDB_INNER_RLE)) {
                    if (cd.inner_codec == TZDB_INNER_CONSTANT) {
                        const int64_t v = ReadFixedElemAsI64(inptr->data(), sc.logical_type);
                        if (!pptr || EvalFixedPred(pptr->op, pptr->in_count, pptr->vals, true, v)) {
                            fm.Init(1u, 16u);
                            int64_t kv[4] = {v, 0LL, 0LL, 0LL};
                            fm.Add(kv, 1u, nrows);
                        }
                        return;
                    }
                    TzdbInnerRleHeader hdr;
                    std::memcpy(&hdr, inptr->data(), sizeof(hdr));
                    const uint32_t vp = tzdb_align_up_u32(hdr.num_runs * hdr.elem_bytes, 4u);
                    const uint8_t *rv = inptr->data() + sizeof(hdr);
                    const uint8_t *rl = rv + vp;
                    fm.Init(1u, std::min<size_t>(256u, std::max<size_t>(16u, hdr.num_runs * 2u)));
                    for (uint32_t r = 0u; r < hdr.num_runs; ++r) {
                        const int64_t v = ReadFixedElemAsI64(
                            rv + static_cast<size_t>(r) * hdr.elem_bytes, sc.logical_type);
                        if (pptr && !EvalFixedPred(pptr->op, pptr->in_count, pptr->vals, true, v)) {
                            continue;
                        }
                        const uint32_t rlen = tzdb_read_u32_le(rl + static_cast<size_t>(r) * 4u);
                        if (rlen == 0u) continue;
                        int64_t kv[4] = {v, 0LL, 0LL, 0LL};
                        fm.Add(kv, 1u, rlen);
                    }
                    return;
                }
            }

            std::unordered_map<uint32_t, DecFixed> fixed_cols;
            std::unordered_map<uint32_t, DecodedVarcharRg> str_cols;
            std::vector<uint32_t> active_rows;
            bool use_all_rows = false;
            if (!eval_rg_filters(ri, rg, nrows, fixed_cols, str_cols, false, TENZZA_NO_COL,
                                 active_rows, use_all_rows, failed)) {
                return;
            }
            const size_t na = use_all_rows ? static_cast<size_t>(nrows) : active_rows.size();
            if (na == 0u) return;

            const DecFixed *kf[4] = {nullptr, nullptr, nullptr, nullptr};
            bool all_keys_valid = true;
            bool any_temporal = false;
            for (size_t k = 0u; k < nkeys; ++k) {
                const uint32_t kc = info.keys[k].col_idx;
                auto it = fixed_cols.find(kc);
                if (it == fixed_cols.end()) {
                    DecFixed df;
                    std::string lerr;
                    if (!DecodeFixedRgInnerToI64(tz, kc, rg, col_inners[kc][ri], df.vals, df.vbits,
                                                 df.all_valid, df.all_null, lerr)) {
                        failed.store(true, std::memory_order_release);
                        return;
                    }
                    it = fixed_cols.emplace(kc, std::move(df)).first;
                }
                kf[k] = &it->second;
                if (!kf[k]->all_valid) all_keys_valid = false;
                if (info.keys[k].kind == CpuGroupedKeyDesc::TEMPORAL) any_temporal = true;
            }

            fm.Init(static_cast<uint8_t>(nkeys),
                    std::min<size_t>(4096u, std::max<size_t>(64u, na / 4u)));
            const uint8_t full_vmask = static_cast<uint8_t>((1u << nkeys) - 1u);

            if (all_keys_valid && !any_temporal) {
                if (nkeys == 1u) {
                    const int64_t *p0 = kf[0]->vals.data();
                    if (use_all_rows) {
                        for (uint32_t r = 0u; r < nrows; ++r) {
                            int64_t kv[4] = {p0[r], 0LL, 0LL, 0LL};
                            fm.Add(kv, 1u, 1ULL);
                        }
                    } else {
                        for (size_t j = 0u; j < na; ++j) {
                            int64_t kv[4] = {p0[active_rows[j]], 0LL, 0LL, 0LL};
                            fm.Add(kv, 1u, 1ULL);
                        }
                    }
                } else if (nkeys == 2u) {
                    const int64_t *p0 = kf[0]->vals.data();
                    const int64_t *p1 = kf[1]->vals.data();
                    if (use_all_rows) {
                        for (uint32_t r = 0u; r < nrows; ++r) {
                            int64_t kv[4] = {p0[r], p1[r], 0LL, 0LL};
                            fm.Add(kv, full_vmask, 1ULL);
                        }
                    } else {
                        for (size_t j = 0u; j < na; ++j) {
                            const uint32_t r = active_rows[j];
                            int64_t kv[4] = {p0[r], p1[r], 0LL, 0LL};
                            fm.Add(kv, full_vmask, 1ULL);
                        }
                    }
                } else {
                    const int64_t *p0 = kf[0]->vals.data();
                    const int64_t *p1 = kf[1]->vals.data();
                    const int64_t *p2 = kf[2]->vals.data();
                    const int64_t *p3 = (nkeys == 4u) ? kf[3]->vals.data() : nullptr;
                    for (size_t j = 0u; j < na; ++j) {
                        const uint32_t r = use_all_rows ? static_cast<uint32_t>(j) : active_rows[j];
                        int64_t kv[4] = {p0[r], p1[r], p2[r], p3 ? p3[r] : 0LL};
                        fm.Add(kv, full_vmask, 1ULL);
                    }
                }
            } else {
                for (size_t j = 0u; j < na; ++j) {
                    const uint32_t r = use_all_rows ? static_cast<uint32_t>(j) : active_rows[j];
                    int64_t kv[4] = {0LL, 0LL, 0LL, 0LL};
                    uint8_t vm = 0u;
                    for (size_t k = 0u; k < nkeys; ++k) {
                        const bool ok =
                            !kf[k]->all_null && (kf[k]->all_valid || BitValid(kf[k]->vbits.data(), r));
                        if (ok) {
                            vm |= static_cast<uint8_t>(1u << k);
                            kv[k] = (info.keys[k].kind == CpuGroupedKeyDesc::TEMPORAL)
                                        ? EvalTemporalExpr(info.keys[k].temporal_opcode,
                                                           kf[k]->vals[r])
                                        : kf[k]->vals[r];
                        }
                    }
                    fm.Add(kv, vm, 1ULL);
                }
            }
        });
        if (failed.load(std::memory_order_acquire)) return false;

        size_t total_entries = 0u;
        size_t best_idx = 0u;
        for (size_t ri = 0u; ri < nrg; ++ri) {
            total_entries += rg_flat[ri].count;
            if (rg_flat[ri].count > rg_flat[best_idx].count) best_idx = ri;
        }

        auto slot_to_row = [&](const FlatIntCountSlot &s) -> Shape2ResultRow {
            Shape2ResultRow rr;
            rr.key.nkeys = static_cast<uint8_t>(nkeys);
            rr.key.valid_mask = s.vmask;
            rr.key.str_mask = 0u;
            for (size_t k = 0u; k < nkeys; ++k) rr.key.ivals[k] = s.k[k];
            rr.pay.aggs[0].count = s.cnt;
            return rr;
        };

        if (total_entries == 0u) {
            // Empty result
        } else if (total_entries <= 16384u) {
            FlatIntCountMap merged;
            merged.slots.swap(rg_flat[best_idx].slots);
            merged.count = rg_flat[best_idx].count;
            merged.nkeys = static_cast<uint8_t>(nkeys);
            for (size_t ri = 0u; ri < nrg; ++ri) {
                if (ri == best_idx || rg_flat[ri].count == 0u) continue;
                const auto &sl = rg_flat[ri].slots;
                for (size_t i = 0u; i < sl.size(); ++i) {
                    if (sl[i].used) merged.AddWithHash(sl[i].k, sl[i].vmask, sl[i].hash, sl[i].cnt);
                }
                rg_flat[ri].slots.clear();
            }
            rows.reserve(merged.count);
            for (size_t i = 0u; i < merged.slots.size(); ++i) {
                if (merged.slots[i].used) rows.push_back(slot_to_row(merged.slots[i]));
            }
        } else {
            // 32-partition parallel merge with per-partition Top-K pruning!
            std::vector<std::vector<FlatIntCountSlot>> rg_parts(nrg * kParts);
            TzdbCpuPool::Instance().ParallelFor(nrg, [&](size_t ri) {
                const auto &sl = rg_flat[ri].slots;
                for (size_t i = 0u; i < sl.size(); ++i) {
                    if (!sl[i].used) continue;
                    const size_t part = static_cast<size_t>((sl[i].hash >> 58u) & (kParts - 1u));
                    rg_parts[ri * kParts + part].push_back(sl[i]);
                }
                rg_flat[ri].slots.clear();
            });

            auto cmp_flat_slot = [&](const FlatIntCountSlot &a, const FlatIntCountSlot &b) -> bool {
                for (size_t o = 0u; o < plan.grouped_order_sources.size(); ++o) {
                    const idx_t src = plan.grouped_order_sources[o];
                    const bool desc = (plan.grouped_order_descending[o] != 0);
                    const bool nulls_first = (o < plan.grouped_order_nulls_first.size() &&
                                              plan.grouped_order_nulls_first[o] != 0);
                    int cmp = 0;
                    if (src < nkeys) {
                        const bool an = (((a.vmask >> src) & 1u) == 0u);
                        const bool bn = (((b.vmask >> src) & 1u) == 0u);
                        if (an != bn) return nulls_first ? an : !an;
                        if (!an) {
                            cmp = (a.k[src] < b.k[src]) ? -1 : ((a.k[src] > b.k[src]) ? 1 : 0);
                        }
                    } else {
                        cmp = (a.cnt < b.cnt) ? -1 : ((a.cnt > b.cnt) ? 1 : 0);
                    }
                    if (cmp != 0) return desc ? (cmp > 0) : (cmp < 0);
                }
                for (size_t k = 0u; k < nkeys; ++k) {
                    const bool an = (((a.vmask >> k) & 1u) == 0u);
                    const bool bn = (((b.vmask >> k) & 1u) == 0u);
                    if (an != bn) return !an;
                    if (!an && a.k[k] != b.k[k]) return a.k[k] < b.k[k];
                }
                return false;
            };

            std::vector<std::vector<FlatIntCountSlot>> part_out(kParts);
            TzdbCpuPool::Instance().ParallelFor(kParts, [&](size_t part) {
                size_t sum_items = 0u;
                size_t max_single = 0u;
                for (size_t ri = 0u; ri < nrg; ++ri) {
                    const size_t sz = rg_parts[ri * kParts + part].size();
                    sum_items += sz;
                    if (sz > max_single) max_single = sz;
                }
                if (sum_items == 0u) return;
                FlatIntCountMap pm;
                pm.Init(static_cast<uint8_t>(nkeys), std::max<size_t>(64u, max_single * 2u));
                for (size_t ri = 0u; ri < nrg; ++ri) {
                    const auto &vec = rg_parts[ri * kParts + part];
                    for (size_t j = 0u; j < vec.size(); ++j) {
                        pm.AddWithHash(vec[j].k, vec[j].vmask, vec[j].hash, vec[j].cnt);
                    }
                }
                std::vector<FlatIntCountSlot> items;
                items.reserve(pm.count);
                for (size_t i = 0u; i < pm.slots.size(); ++i) {
                    if (pm.slots[i].used) items.push_back(pm.slots[i]);
                }
                if (can_prune) {
                    if (keep_k == 0u) {
                        items.clear();
                    } else if (keep_k < items.size()) {
                        std::partial_sort(items.begin(), items.begin() + keep_k, items.end(),
                                          cmp_flat_slot);
                        items.resize(keep_k);
                    }
                }
                part_out[part].swap(items);
            });

            size_t final_n = 0u;
            for (size_t p = 0u; p < kParts; ++p) final_n += part_out[p].size();
            rows.reserve(final_n);
            for (size_t p = 0u; p < kParts; ++p) {
                for (size_t j = 0u; j < part_out[p].size(); ++j) {
                    rows.push_back(slot_to_row(part_out[p][j]));
                }
            }
        }
    } else if (use_fast_2b1) {
        // ====================================================================
        // Fast Path 2B-1: Single-VARCHAR Dense Per-RG Code Counts + 32-Part
        // Zero-Copy Flat Open-Addressing Merge (Zero std::string Allocations!)
        // ====================================================================
        const uint32_t str_col = info.keys[0].col_idx;
        std::vector<DecodedVarcharRg> rg_dvs(nrg);
        std::vector<std::vector<FlatStr1Slot>> rg_parts(nrg * kParts);
        std::vector<uint64_t> rg_null_cnt(nrg, 0ULL);

        TzdbCpuPool::Instance().ParallelFor(nrg, [&](size_t ri) {
            if (failed.load(std::memory_order_acquire)) return;
            const uint32_t rg = rg_ids[ri];
            const uint32_t nrows = tz.row_count(rg);
            if (nrows == 0u) return;

            std::unordered_map<uint32_t, DecFixed> fixed_cols;
            std::unordered_map<uint32_t, DecodedVarcharRg> str_cols;
            std::vector<uint32_t> active_rows;
            bool use_all_rows = false;
            if (!eval_rg_filters(ri, rg, nrows, fixed_cols, str_cols, true, str_col, active_rows,
                                 use_all_rows, failed)) {
                return;
            }
            const size_t na = use_all_rows ? static_cast<size_t>(nrows) : active_rows.size();
            if (na == 0u) return;

            std::string lerr;
            const auto &str_inptr = col_inners[str_col][ri];
            if (!OpenVarcharRgInner(tz, str_col, rg, str_inptr, false, rg_dvs[ri], lerr)) {
                failed.store(true, std::memory_order_release);
                return;
            }
            const bool defer_ne = (info.pset.has_nonempty_str && ne_cidx == str_col);
            const bool defer_like = (info.pset.has_like && like_cidx == str_col);
            if (rg_dvs[ri].all_null) {
                if (!defer_ne && !defer_like) rg_null_cnt[ri] = static_cast<uint64_t>(na);
                return;
            }
            if (!rg_dvs[ri].use_dict_sub) {
                failed.store(true, std::memory_order_release);
                return;
            }

            DictSubstreamView &dsv = rg_dvs[ri].dsv;
            const uint32_t de = dsv.dict_entries;
            std::vector<uint32_t> code_counts(de, 0u);
            uint64_t null_cnt = 0ULL;

            if (dsv.code_bytes == 1u) {
                const uint8_t *p0 = dsv.codes_ptr;
                if (use_all_rows) {
                    for (uint32_t r = 0u; r < nrows; ++r) {
                        const uint32_t c = p0[r];
                        if (c == 0u) ++null_cnt;
                        else ++code_counts[c];
                    }
                } else {
                    for (size_t j = 0u; j < na; ++j) {
                        const uint32_t c = p0[active_rows[j]];
                        if (c == 0u) ++null_cnt;
                        else ++code_counts[c];
                    }
                }
            } else if (dsv.code_bytes == 2u) {
                const uint8_t *p0 = dsv.codes_ptr;
                const uint8_t *p1 = p0 + dsv.num_rows;
                if (use_all_rows) {
                    for (uint32_t r = 0u; r < nrows; ++r) {
                        const uint32_t c =
                            static_cast<uint32_t>(p0[r]) | (static_cast<uint32_t>(p1[r]) << 8u);
                        if (c == 0u) ++null_cnt;
                        else ++code_counts[c];
                    }
                } else {
                    for (size_t j = 0u; j < na; ++j) {
                        const uint32_t r = active_rows[j];
                        const uint32_t c =
                            static_cast<uint32_t>(p0[r]) | (static_cast<uint32_t>(p1[r]) << 8u);
                        if (c == 0u) ++null_cnt;
                        else ++code_counts[c];
                    }
                }
            } else {
                const uint8_t *p0 = dsv.codes_ptr;
                const uint8_t *p1 = p0 + dsv.num_rows;
                const uint8_t *p2 = p1 + dsv.num_rows;
                if (use_all_rows) {
                    for (uint32_t r = 0u; r < nrows; ++r) {
                        const uint32_t c = static_cast<uint32_t>(p0[r]) |
                                           (static_cast<uint32_t>(p1[r]) << 8u) |
                                           (static_cast<uint32_t>(p2[r]) << 16u);
                        if (c == 0u) ++null_cnt;
                        else ++code_counts[c];
                    }
                } else {
                    for (size_t j = 0u; j < na; ++j) {
                        const uint32_t r = active_rows[j];
                        const uint32_t c = static_cast<uint32_t>(p0[r]) |
                                           (static_cast<uint32_t>(p1[r]) << 8u) |
                                           (static_cast<uint32_t>(p2[r]) << 16u);
                        if (c == 0u) ++null_cnt;
                        else ++code_counts[c];
                    }
                }
            }

            if (defer_ne) {
                null_cnt = 0ULL;
                if (dsv.empty_code > 0u && dsv.empty_code < de) {
                    code_counts[dsv.empty_code] = 0u;
                }
            }

            bool any_nonzero = false;
            for (uint32_t c = 1u; c < de; ++c) {
                if (code_counts[c] > 0u) {
                    any_nonzero = true;
                    break;
                }
            }
            if (!any_nonzero) {
                if (defer_like) null_cnt = 0ULL;
                rg_null_cnt[ri] = null_cnt;
                return;
            }

            if (!str_inptr) {
                failed.store(true, std::memory_order_release);
                return;
            }
            if (dsv.ends_mode == 2u) {
                if (!DecodeSelectedFcDictGroups(str_inptr->data(),
                                                static_cast<uint32_t>(str_inptr->size()),
                                                code_counts, dsv)) {
                    failed.store(true, std::memory_order_release);
                    return;
                }
            } else {
                if (!ParseVarcharDictSubstream(str_inptr->data(),
                                               static_cast<uint32_t>(str_inptr->size()), nrows,
                                               true, dsv)) {
                    failed.store(true, std::memory_order_release);
                    return;
                }
            }

            if (defer_like) {
                null_cnt = 0ULL;
                const uint8_t *lit =
                    info.pset.like_lit.empty() ? nullptr : info.pset.like_lit.data();
                const uint32_t llen = static_cast<uint32_t>(info.pset.like_lit.size());
                const bool neg = (info.pset.like_negate != 0);
                for (uint32_t c = 1u; c < de; ++c) {
                    if (code_counts[c] == 0u) continue;
                    uint32_t sl = 0u;
                    const uint8_t *sp = dsv.DictData(c, sl);
                    if (ByteSubstrContains(sp, sl, lit, llen) == neg) {
                        code_counts[c] = 0u;
                    }
                }
            }
            rg_null_cnt[ri] = null_cnt;

            const size_t base_p = ri * kParts;
            for (uint32_t c = 1u; c < de; ++c) {
                const uint32_t cnt = code_counts[c];
                if (cnt == 0u) continue;
                uint32_t sl = 0u;
                const uint8_t *sp = dsv.DictData(c, sl);
                const uint64_t h = tzdb_hash_bytes64(sp, sl);
                const size_t part = static_cast<size_t>((h >> 58u) & (kParts - 1u));
                rg_parts[base_p + part].push_back(
                    FlatStr1Slot(h, static_cast<uint64_t>(cnt), static_cast<uint32_t>(ri), c));
            }
        });
        if (failed.load(std::memory_order_acquire)) return false;

        auto cmp_str1 = [&](const FlatStr1Slot &a, const FlatStr1Slot &b) -> bool {
            for (size_t o = 0u; o < plan.grouped_order_sources.size(); ++o) {
                const idx_t src = plan.grouped_order_sources[o];
                const bool desc = (plan.grouped_order_descending[o] != 0);
                int cmp = 0;
                if (src == 0u) {
                    uint32_t la = 0u, lb = 0u;
                    const uint8_t *pa = rg_dvs[a.ri].dsv.DictData(a.code, la);
                    const uint8_t *pb = rg_dvs[b.ri].dsv.DictData(b.code, lb);
                    cmp = CompareBytesLex(pa, la, pb, lb);
                } else {
                    cmp = (a.cnt < b.cnt) ? -1 : ((a.cnt > b.cnt) ? 1 : 0);
                }
                if (cmp != 0) return desc ? (cmp > 0) : (cmp < 0);
            }
            uint32_t la = 0u, lb = 0u;
            const uint8_t *pa = rg_dvs[a.ri].dsv.DictData(a.code, la);
            const uint8_t *pb = rg_dvs[b.ri].dsv.DictData(b.code, lb);
            return CompareBytesLex(pa, la, pb, lb) < 0;
        };

        std::vector<std::vector<Shape2ResultRow>> part_rows(kParts);
        TzdbCpuPool::Instance().ParallelFor(kParts, [&](size_t part) {
            size_t sum_items = 0u;
            size_t max_single = 0u;
            for (size_t ri = 0u; ri < nrg; ++ri) {
                const size_t sz = rg_parts[ri * kParts + part].size();
                sum_items += sz;
                if (sz > max_single) max_single = sz;
            }
            if (sum_items == 0u) return;

            size_t cap = NextPow2AtLeast(std::max<size_t>(64u, max_single * 2u), 64u);
            std::vector<FlatStr1Slot> ht(cap);
            size_t used = 0u;

            auto grow_ht = [&]() {
                const size_t ncap = cap << 1u;
                std::vector<FlatStr1Slot> nht(ncap);
                const size_t nmask = ncap - 1u;
                for (size_t i = 0u; i < cap; ++i) {
                    if (ht[i].code == 0u) continue;
                    size_t pos = static_cast<size_t>(ht[i].hash) & nmask;
                    while (nht[pos].code != 0u) pos = (pos + 1u) & nmask;
                    nht[pos] = ht[i];
                }
                ht.swap(nht);
                cap = ncap;
            };

            for (size_t ri = 0u; ri < nrg; ++ri) {
                const auto &vec = rg_parts[ri * kParts + part];
                if (vec.empty()) continue;
                const DictSubstreamView &dsv_it = rg_dvs[ri].dsv;
                for (size_t j = 0u; j < vec.size(); ++j) {
                    const FlatStr1Slot &it = vec[j];
                    if ((used + 1u) * 10u >= cap * 7u) grow_ht();
                    const size_t mask = cap - 1u;
                    size_t pos = static_cast<size_t>(it.hash) & mask;
                    const uint32_t ilen = dsv_it.dict_lens[it.code];
                    const uint8_t *iptr = nullptr;
                    for (;;) {
                        FlatStr1Slot &s = ht[pos];
                        if (s.code == 0u) {
                            s = it;
                            ++used;
                            break;
                        }
                        if (s.hash == it.hash) {
                            const DictSubstreamView &dsv_s = rg_dvs[s.ri].dsv;
                            if (dsv_s.dict_lens[s.code] == ilen) {
                                if (!iptr) {
                                    uint32_t dummy = 0u;
                                    iptr = dsv_it.DictData(it.code, dummy);
                                }
                                uint32_t dummy_s = 0u;
                                const uint8_t *sptr = dsv_s.DictData(s.code, dummy_s);
                                if (ilen == 0u || std::memcmp(sptr, iptr, ilen) == 0) {
                                    s.cnt += it.cnt;
                                    break;
                                }
                            }
                        }
                        pos = (pos + 1u) & mask;
                    }
                }
            }

            std::vector<FlatStr1Slot> winners;
            winners.reserve(used);
            for (size_t i = 0u; i < cap; ++i) {
                if (ht[i].code != 0u) winners.push_back(ht[i]);
            }
            if (can_prune) {
                if (keep_k == 0u) {
                    winners.clear();
                } else if (keep_k < winners.size()) {
                    std::partial_sort(winners.begin(), winners.begin() + keep_k, winners.end(),
                                      cmp_str1);
                    winners.resize(keep_k);
                }
            }
            auto &out = part_rows[part];
            out.reserve(winners.size());
            for (size_t j = 0u; j < winners.size(); ++j) {
                uint32_t sl = 0u;
                const uint8_t *sp = rg_dvs[winners[j].ri].dsv.DictData(winners[j].code, sl);
                Shape2ResultRow rr;
                rr.key.nkeys = 1u;
                rr.key.valid_mask = 1u;
                rr.key.str_mask = 1u;
                rr.key.svals[0].assign(reinterpret_cast<const char *>(sp), sl);
                rr.pay.aggs[0].count = winners[j].cnt;
                out.push_back(std::move(rr));
            }
        });

        size_t total_rows = 0u;
        for (size_t p = 0u; p < kParts; ++p) total_rows += part_rows[p].size();
        uint64_t total_null_cnt = 0ULL;
        for (size_t ri = 0u; ri < nrg; ++ri) total_null_cnt += rg_null_cnt[ri];
        rows.reserve(total_rows + (total_null_cnt > 0ULL ? 1u : 0u));
        for (size_t p = 0u; p < kParts; ++p) {
            for (size_t j = 0u; j < part_rows[p].size(); ++j) {
                rows.push_back(std::move(part_rows[p][j]));
            }
        }
        if (total_null_cnt > 0ULL) {
            Shape2ResultRow nr;
            nr.key.nkeys = 1u;
            nr.key.valid_mask = 0u;
            nr.key.str_mask = 1u;
            nr.pay.aggs[0].count = total_null_cnt;
            rows.push_back(std::move(nr));
        }
    } else if (use_fast_2b2) {
        // ====================================================================
        // Fast Path 2B-2: 1 VARCHAR/STRING_CASE + 0..3 Fixed/Temporal COUNT(*)
        // Per-RG FlatIntCountMap -> 32-Part Zero-Copy Flat Merge!
        // ====================================================================
        const size_t sk = single_str_key_idx;
        const uint32_t str_col = info.keys[sk].col_idx;
        const bool is_case_key = (info.keys[sk].kind == CpuGroupedKeyDesc::STRING_CASE);
        std::vector<DecodedVarcharRg> rg_dvs(nrg);
        std::vector<std::vector<FlatStrMultiSlot>> rg_parts(nrg * kParts);

        auto get_str_slice = [&](uint32_t ri, int64_t code_val, uint32_t &len_out) -> const uint8_t * {
            if (code_val == kCaseElseSentinel) {
                len_out = static_cast<uint32_t>(info.case_else_lit.size());
                return reinterpret_cast<const uint8_t *>(info.case_else_lit.data());
            }
            return rg_dvs[ri].dsv.DictData(static_cast<uint32_t>(code_val), len_out);
        };

        TzdbCpuPool::Instance().ParallelFor(nrg, [&](size_t ri) {
            if (failed.load(std::memory_order_acquire)) return;
            const uint32_t rg = rg_ids[ri];
            const uint32_t nrows = tz.row_count(rg);
            if (nrows == 0u) return;

            std::unordered_map<uint32_t, DecFixed> fixed_cols;
            std::unordered_map<uint32_t, DecodedVarcharRg> str_cols;
            std::vector<uint32_t> active_rows;
            bool use_all_rows = false;
            if (!eval_rg_filters(ri, rg, nrows, fixed_cols, str_cols, false, TENZZA_NO_COL,
                                 active_rows, use_all_rows, failed)) {
                return;
            }
            const size_t na = use_all_rows ? static_cast<size_t>(nrows) : active_rows.size();
            if (na == 0u) return;

            auto get_fixed = [&](uint32_t cidx) -> const DecFixed * {
                auto it = fixed_cols.find(cidx);
                if (it != fixed_cols.end()) return &it->second;
                DecFixed df;
                std::string lerr;
                if (!DecodeFixedRgInnerToI64(tz, cidx, rg, col_inners[cidx][ri], df.vals, df.vbits,
                                             df.all_valid, df.all_null, lerr)) {
                    failed.store(true, std::memory_order_release);
                    return nullptr;
                }
                auto ins = fixed_cols.emplace(cidx, std::move(df));
                return &ins.first->second;
            };

            auto sit = str_cols.find(str_col);
            if (sit != str_cols.end() &&
                (sit->second.all_null ||
                 (sit->second.use_dict_sub && !sit->second.dsv.dict_starts.empty()))) {
                rg_dvs[ri] = std::move(sit->second);
            } else {
                std::string lerr;
                if (!OpenVarcharRgInner(tz, str_col, rg, col_inners[str_col][ri], true, rg_dvs[ri],
                                        lerr)) {
                    failed.store(true, std::memory_order_release);
                    return;
                }
            }
            if (!rg_dvs[ri].all_null && !rg_dvs[ri].use_dict_sub) {
                failed.store(true, std::memory_order_release);
                return;
            }

            const DecFixed *kf[4] = {nullptr, nullptr, nullptr, nullptr};
            for (size_t k = 0u; k < nkeys; ++k) {
                if (k == sk) continue;
                kf[k] = get_fixed(info.keys[k].col_idx);
                if (!kf[k]) return;
            }
            const DecFixed *case_preds[4] = {nullptr, nullptr, nullptr, nullptr};
            if (is_case_key) {
                for (size_t cp = 0u; cp < info.case_pred_cids.size(); ++cp) {
                    case_preds[cp] = get_fixed(info.case_pred_cids[cp]);
                    if (!case_preds[cp]) return;
                }
            }

            auto eval_case_cond = [&](uint32_t r) -> bool {
                for (size_t cp = 0u; cp < info.case_pred_cids.size(); ++cp) {
                    const DecFixed *cf = case_preds[cp];
                    const bool ok =
                        !cf->all_null && (cf->all_valid || BitValid(cf->vbits.data(), r));
                    if (!EvalCasePredOp(info.case_pred_ops[cp], ok, ok ? cf->vals[r] : 0LL,
                                        info.case_pred_vals[cp])) {
                        return false;
                    }
                }
                return true;
            };

            FlatIntCountMap local_fm;
            local_fm.Init(static_cast<uint8_t>(nkeys),
                          std::min<size_t>(4096u, std::max<size_t>(64u, na / 4u)));
            const DecodedVarcharRg &dv = rg_dvs[ri];
            for (size_t j = 0u; j < na; ++j) {
                const uint32_t r = use_all_rows ? static_cast<uint32_t>(j) : active_rows[j];
                int64_t kv[4] = {0LL, 0LL, 0LL, 0LL};
                uint8_t vm = 0u;
                for (size_t k = 0u; k < nkeys; ++k) {
                    if (k == sk) {
                        if (is_case_key) {
                            if (eval_case_cond(r)) {
                                if (!dv.all_null) {
                                    const uint32_t code = dv.dsv.RowCode(r);
                                    if (code != 0u) {
                                        vm |= static_cast<uint8_t>(1u << k);
                                        kv[k] = static_cast<int64_t>(code);
                                    }
                                }
                            } else {
                                vm |= static_cast<uint8_t>(1u << k);
                                kv[k] = kCaseElseSentinel;
                            }
                        } else if (!dv.all_null) {
                            const uint32_t code = dv.dsv.RowCode(r);
                            if (code != 0u) {
                                vm |= static_cast<uint8_t>(1u << k);
                                kv[k] = static_cast<int64_t>(code);
                            }
                        }
                    } else {
                        const DecFixed *df = kf[k];
                        const bool ok =
                            !df->all_null && (df->all_valid || BitValid(df->vbits.data(), r));
                        if (ok) {
                            vm |= static_cast<uint8_t>(1u << k);
                            kv[k] = (info.keys[k].kind == CpuGroupedKeyDesc::TEMPORAL)
                                        ? EvalTemporalExpr(info.keys[k].temporal_opcode, df->vals[r])
                                        : df->vals[r];
                        }
                    }
                }
                local_fm.Add(kv, vm, 1ULL);
            }

            const size_t base_p = ri * kParts;
            for (size_t i = 0u; i < local_fm.slots.size(); ++i) {
                const FlatIntCountSlot &ls = local_fm.slots[i];
                if (!ls.used) continue;
                uint64_t gh = 0x9E3779B97F4A7C15ULL ^ static_cast<uint64_t>(ls.vmask);
                for (size_t k = 0u; k < nkeys; ++k) {
                    if (((ls.vmask >> k) & 1u) == 0u) continue;
                    if (k == sk) {
                        uint32_t sl = 0u;
                        const uint8_t *sp = get_str_slice(static_cast<uint32_t>(ri), ls.k[k], sl);
                        gh ^= tzdb_hash_bytes64(sp, sl);
                    } else {
                        gh ^= tzdb_mix64(static_cast<uint64_t>(ls.k[k]));
                    }
                    gh *= 0xBF58476D1CE4E5B9ULL;
                }
                gh ^= gh >> 33u;
                if (gh == 0ULL) gh = 1ULL;
                FlatStrMultiSlot item;
                item.hash = gh;
                item.k[0] = ls.k[0];
                item.k[1] = ls.k[1];
                item.k[2] = ls.k[2];
                item.k[3] = ls.k[3];
                item.cnt = ls.cnt;
                item.ri = static_cast<uint32_t>(ri);
                item.vmask = ls.vmask;
                item.used = 1u;
                const size_t part = static_cast<size_t>((gh >> 58u) & (kParts - 1u));
                rg_parts[base_p + part].push_back(item);
            }
        });
        if (failed.load(std::memory_order_acquire)) return false;

        auto cmp_str_multi = [&](const FlatStrMultiSlot &a, const FlatStrMultiSlot &b) -> bool {
            for (size_t o = 0u; o < plan.grouped_order_sources.size(); ++o) {
                const idx_t src = plan.grouped_order_sources[o];
                const bool desc = (plan.grouped_order_descending[o] != 0);
                const bool nulls_first = (o < plan.grouped_order_nulls_first.size() &&
                                          plan.grouped_order_nulls_first[o] != 0);
                int cmp = 0;
                if (src < nkeys) {
                    const bool an = (((a.vmask >> src) & 1u) == 0u);
                    const bool bn = (((b.vmask >> src) & 1u) == 0u);
                    if (an != bn) return nulls_first ? an : !an;
                    if (!an) {
                        if (src == sk) {
                            uint32_t la = 0u, lb = 0u;
                            const uint8_t *pa = get_str_slice(a.ri, a.k[sk], la);
                            const uint8_t *pb = get_str_slice(b.ri, b.k[sk], lb);
                            cmp = CompareBytesLex(pa, la, pb, lb);
                        } else {
                            cmp = (a.k[src] < b.k[src]) ? -1 : ((a.k[src] > b.k[src]) ? 1 : 0);
                        }
                    }
                } else {
                    cmp = (a.cnt < b.cnt) ? -1 : ((a.cnt > b.cnt) ? 1 : 0);
                }
                if (cmp != 0) return desc ? (cmp > 0) : (cmp < 0);
            }
            for (size_t k = 0u; k < nkeys; ++k) {
                const bool an = (((a.vmask >> k) & 1u) == 0u);
                const bool bn = (((b.vmask >> k) & 1u) == 0u);
                if (an != bn) return !an;
                if (!an) {
                    if (k == sk) {
                        uint32_t la = 0u, lb = 0u;
                        const uint8_t *pa = get_str_slice(a.ri, a.k[sk], la);
                        const uint8_t *pb = get_str_slice(b.ri, b.k[sk], lb);
                        const int c = CompareBytesLex(pa, la, pb, lb);
                        if (c != 0) return c < 0;
                    } else if (a.k[k] != b.k[k]) {
                        return a.k[k] < b.k[k];
                    }
                }
            }
            return false;
        };

        std::vector<std::vector<Shape2ResultRow>> part_rows(kParts);
        TzdbCpuPool::Instance().ParallelFor(kParts, [&](size_t part) {
            size_t sum_items = 0u;
            size_t max_single = 0u;
            for (size_t ri = 0u; ri < nrg; ++ri) {
                const size_t sz = rg_parts[ri * kParts + part].size();
                sum_items += sz;
                if (sz > max_single) max_single = sz;
            }
            if (sum_items == 0u) return;

            size_t cap = NextPow2AtLeast(std::max<size_t>(64u, max_single * 2u), 64u);
            std::vector<FlatStrMultiSlot> ht(cap);
            size_t used = 0u;

            auto grow_ht = [&]() {
                const size_t ncap = cap << 1u;
                std::vector<FlatStrMultiSlot> nht(ncap);
                const size_t nmask = ncap - 1u;
                for (size_t i = 0u; i < cap; ++i) {
                    if (!ht[i].used) continue;
                    size_t pos = static_cast<size_t>(ht[i].hash) & nmask;
                    while (nht[pos].used) pos = (pos + 1u) & nmask;
                    nht[pos] = ht[i];
                }
                ht.swap(nht);
                cap = ncap;
            };

            for (size_t ri = 0u; ri < nrg; ++ri) {
                const auto &vec = rg_parts[ri * kParts + part];
                for (size_t j = 0u; j < vec.size(); ++j) {
                    const FlatStrMultiSlot &it = vec[j];
                    if ((used + 1u) * 10u >= cap * 7u) grow_ht();
                    const size_t mask = cap - 1u;
                    size_t pos = static_cast<size_t>(it.hash) & mask;
                    const bool it_has_str = (((it.vmask >> sk) & 1u) != 0u);
                    const uint8_t *iptr = nullptr;
                    uint32_t ilen = 0u;
                    for (;;) {
                        FlatStrMultiSlot &s = ht[pos];
                        if (!s.used) {
                            s = it;
                            ++used;
                            break;
                        }
                        if (s.hash == it.hash && s.vmask == it.vmask) {
                            bool eq = true;
                            for (size_t k = 0u; k < nkeys; ++k) {
                                if (k == sk) continue;
                                if (s.k[k] != it.k[k]) {
                                    eq = false;
                                    break;
                                }
                            }
                            if (eq && it_has_str) {
                                if (!iptr) iptr = get_str_slice(it.ri, it.k[sk], ilen);
                                uint32_t slen = 0u;
                                const uint8_t *sptr = get_str_slice(s.ri, s.k[sk], slen);
                                eq = (slen == ilen) &&
                                     (ilen == 0u || std::memcmp(sptr, iptr, ilen) == 0);
                            }
                            if (eq) {
                                s.cnt += it.cnt;
                                break;
                            }
                        }
                        pos = (pos + 1u) & mask;
                    }
                }
            }

            std::vector<FlatStrMultiSlot> winners;
            winners.reserve(used);
            for (size_t i = 0u; i < cap; ++i) {
                if (ht[i].used) winners.push_back(ht[i]);
            }
            if (can_prune) {
                if (keep_k == 0u) {
                    winners.clear();
                } else if (keep_k < winners.size()) {
                    std::partial_sort(winners.begin(), winners.begin() + keep_k, winners.end(),
                                      cmp_str_multi);
                    winners.resize(keep_k);
                }
            }
            auto &out = part_rows[part];
            out.reserve(winners.size());
            for (size_t j = 0u; j < winners.size(); ++j) {
                const FlatStrMultiSlot &w = winners[j];
                Shape2ResultRow rr;
                rr.key.nkeys = static_cast<uint8_t>(nkeys);
                rr.key.valid_mask = w.vmask;
                rr.key.str_mask = str_mask;
                for (size_t k = 0u; k < nkeys; ++k) {
                    if (((w.vmask >> k) & 1u) == 0u) continue;
                    if (k == sk) {
                        uint32_t sl = 0u;
                        const uint8_t *sp = get_str_slice(w.ri, w.k[sk], sl);
                        rr.key.svals[k].assign(reinterpret_cast<const char *>(sp), sl);
                    } else {
                        rr.key.ivals[k] = w.k[k];
                    }
                }
                rr.pay.aggs[0].count = w.cnt;
                out.push_back(std::move(rr));
            }
        });

        size_t total_rows = 0u;
        for (size_t p = 0u; p < kParts; ++p) total_rows += part_rows[p].size();
        rows.reserve(total_rows);
        for (size_t p = 0u; p < kParts; ++p) {
            for (size_t j = 0u; j < part_rows[p].size(); ++j) {
                rows.push_back(std::move(part_rows[p][j]));
            }
        }
    } else {
        // ====================================================================
        // General Grouped Path (multi-agg, SUM/AVG/MIN/MAX, non-dict VARCHAR)
        // ====================================================================
        typedef std::unordered_map<GlobalGroupKey, GroupAggPayload, GlobalGroupKeyHash> GlobalMap;
        std::vector<GlobalMap> rg_maps(nrg);

        TzdbCpuPool::Instance().ParallelFor(nrg, [&](size_t ri) {
            if (failed.load(std::memory_order_acquire)) return;
            const uint32_t rg = rg_ids[ri];
            const uint32_t nrows = tz.row_count(rg);
            if (nrows == 0u) return;

            std::unordered_map<uint32_t, DecFixed> fixed_cols;
            std::unordered_map<uint32_t, DecodedVarcharRg> str_cols;
            std::vector<uint32_t> active_rows;
            bool use_all_rows = false;
            if (!eval_rg_filters(ri, rg, nrows, fixed_cols, str_cols, false, TENZZA_NO_COL,
                                 active_rows, use_all_rows, failed)) {
                return;
            }
            const size_t na = use_all_rows ? static_cast<size_t>(nrows) : active_rows.size();
            if (na == 0u) return;

            auto get_fixed = [&](uint32_t cidx) -> const DecFixed * {
                auto it = fixed_cols.find(cidx);
                if (it != fixed_cols.end()) return &it->second;
                DecFixed df;
                std::string lerr;
                if (!DecodeFixedRgInnerToI64(tz, cidx, rg, col_inners[cidx][ri], df.vals, df.vbits,
                                             df.all_valid, df.all_null, lerr)) {
                    failed.store(true, std::memory_order_release);
                    return nullptr;
                }
                auto ins = fixed_cols.emplace(cidx, std::move(df));
                return &ins.first->second;
            };
            auto get_str = [&](uint32_t cidx, bool need_offsets) -> const DecodedVarcharRg * {
                auto it = str_cols.find(cidx);
                if (it != str_cols.end()) {
                    if (!need_offsets || !it->second.use_dict_sub ||
                        !it->second.dsv.dict_starts.empty()) {
                        return &it->second;
                    }
                }
                DecodedVarcharRg dv;
                std::string lerr;
                if (!OpenVarcharRgInner(tz, cidx, rg, col_inners[cidx][ri], need_offsets, dv,
                                        lerr)) {
                    failed.store(true, std::memory_order_release);
                    return nullptr;
                }
                str_cols[cidx] = std::move(dv);
                return &str_cols[cidx];
            };

            const DecFixed *key_fixed[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
            const DecodedVarcharRg *key_str[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
            bool all_str_keys_dict = true;
            for (size_t k = 0u; k < nkeys; ++k) {
                if (info.keys[k].kind == CpuGroupedKeyDesc::FIXED ||
                    info.keys[k].kind == CpuGroupedKeyDesc::TEMPORAL) {
                    key_fixed[k] = get_fixed(info.keys[k].col_idx);
                    if (!key_fixed[k]) return;
                } else {
                    key_str[k] = get_str(info.keys[k].col_idx, true);
                    if (!key_str[k]) return;
                    if (!key_str[k]->use_dict_sub && !key_str[k]->all_null) {
                        all_str_keys_dict = false;
                    }
                }
            }
            const DecFixed *case_preds[4] = {nullptr, nullptr, nullptr, nullptr};
            if (info.has_case) {
                for (size_t cp = 0u; cp < info.case_pred_cids.size(); ++cp) {
                    case_preds[cp] = get_fixed(info.case_pred_cids[cp]);
                    if (!case_preds[cp]) return;
                }
            }
            const DecFixed *agg_fixed[4] = {nullptr, nullptr, nullptr, nullptr};
            for (size_t a = 0u; a < naggs; ++a) {
                if (info.agg_cids[a] >= 0) {
                    agg_fixed[a] = get_fixed(static_cast<uint32_t>(info.agg_cids[a]));
                    if (!agg_fixed[a]) return;
                }
            }

            auto update_aggs = [&](GroupAggPayload &pay, uint32_t r) {
                for (size_t a = 0u; a < naggs; ++a) {
                    if (info.agg_kinds[a] == static_cast<int32_t>(TzdbCpuAggKind::COUNT_STAR)) {
                        pay.aggs[a].count += 1ULL;
                        continue;
                    }
                    const DecFixed *af = agg_fixed[a];
                    if (af->all_null) continue;
                    if (!af->all_valid && !BitValid(af->vbits.data(), r)) continue;
                    const int64_t v = af->vals[r];
                    pay.aggs[a].count += 1ULL;
                    pay.aggs[a].sum += v;
                    if (v < pay.aggs[a].min_v) pay.aggs[a].min_v = v;
                    if (v > pay.aggs[a].max_v) pay.aggs[a].max_v = v;
                }
            };

            auto eval_case_cond = [&](uint32_t r) -> bool {
                for (size_t cp = 0u; cp < info.case_pred_cids.size(); ++cp) {
                    const DecFixed *cf = case_preds[cp];
                    const bool ok =
                        !cf->all_null && (cf->all_valid || BitValid(cf->vbits.data(), r));
                    if (!EvalCasePredOp(info.case_pred_ops[cp], ok, ok ? cf->vals[r] : 0LL,
                                        info.case_pred_vals[cp])) {
                        return false;
                    }
                }
                return true;
            };

            if (all_str_keys_dict) {
                std::unordered_map<RgGroupKey, GroupAggPayload, RgGroupKeyHash> local_ht;
                local_ht.reserve(std::min<size_t>(na, 65536u));
                for (size_t j = 0u; j < na; ++j) {
                    const uint32_t r = use_all_rows ? static_cast<uint32_t>(j) : active_rows[j];
                    RgGroupKey lk;
                    lk.nkeys = static_cast<uint8_t>(nkeys);
                    lk.valid_mask = 0u;
                    for (size_t k = 0u; k < nkeys; ++k) {
                        const CpuGroupedKeyDesc &kd = info.keys[k];
                        if (kd.kind == CpuGroupedKeyDesc::FIXED ||
                            kd.kind == CpuGroupedKeyDesc::TEMPORAL) {
                            const DecFixed *kf = key_fixed[k];
                            const bool ok =
                                !kf->all_null && (kf->all_valid || BitValid(kf->vbits.data(), r));
                            if (ok) {
                                lk.valid_mask |= static_cast<uint8_t>(1u << k);
                                lk.vals[k] = (kd.kind == CpuGroupedKeyDesc::TEMPORAL)
                                                 ? EvalTemporalExpr(kd.temporal_opcode, kf->vals[r])
                                                 : kf->vals[r];
                            }
                        } else if (kd.kind == CpuGroupedKeyDesc::VARCHAR) {
                            const DecodedVarcharRg *ks = key_str[k];
                            if (!ks->all_null) {
                                const uint32_t code = ks->dsv.RowCode(r);
                                if (code != 0u) {
                                    lk.valid_mask |= static_cast<uint8_t>(1u << k);
                                    lk.vals[k] = static_cast<int64_t>(code);
                                }
                            }
                        } else {
                            if (eval_case_cond(r)) {
                                const DecodedVarcharRg *ks = key_str[k];
                                if (!ks->all_null) {
                                    const uint32_t code = ks->dsv.RowCode(r);
                                    if (code != 0u) {
                                        lk.valid_mask |= static_cast<uint8_t>(1u << k);
                                        lk.vals[k] = static_cast<int64_t>(code);
                                    }
                                }
                            } else {
                                lk.valid_mask |= static_cast<uint8_t>(1u << k);
                                lk.vals[k] = kCaseElseSentinel;
                            }
                        }
                    }
                    update_aggs(local_ht[lk], r);
                }
                GlobalMap &gm = rg_maps[ri];
                gm.reserve(local_ht.size());
                for (auto it = local_ht.begin(); it != local_ht.end(); ++it) {
                    GlobalGroupKey gk;
                    gk.nkeys = static_cast<uint8_t>(nkeys);
                    gk.valid_mask = it->first.valid_mask;
                    gk.str_mask = str_mask;
                    for (size_t k = 0u; k < nkeys; ++k) {
                        if (((gk.valid_mask >> k) & 1u) == 0u) continue;
                        if (((str_mask >> k) & 1u) != 0u) {
                            if (it->first.vals[k] == kCaseElseSentinel) {
                                gk.svals[k] = info.case_else_lit;
                            } else {
                                uint32_t sl = 0u;
                                const uint8_t *sp = key_str[k]->dsv.DictData(
                                    static_cast<uint32_t>(it->first.vals[k]), sl);
                                gk.svals[k].assign(reinterpret_cast<const char *>(sp), sl);
                            }
                        } else {
                            gk.ivals[k] = it->first.vals[k];
                        }
                    }
                    MergeGroupPayload(gm[gk], it->second, naggs);
                }
            } else {
                GlobalMap &gm = rg_maps[ri];
                gm.reserve(std::min<size_t>(na, 65536u));
                for (size_t j = 0u; j < na; ++j) {
                    const uint32_t r = use_all_rows ? static_cast<uint32_t>(j) : active_rows[j];
                    GlobalGroupKey gk;
                    gk.nkeys = static_cast<uint8_t>(nkeys);
                    gk.valid_mask = 0u;
                    gk.str_mask = str_mask;
                    for (size_t k = 0u; k < nkeys; ++k) {
                        const CpuGroupedKeyDesc &kd = info.keys[k];
                        if (kd.kind == CpuGroupedKeyDesc::FIXED ||
                            kd.kind == CpuGroupedKeyDesc::TEMPORAL) {
                            const DecFixed *kf = key_fixed[k];
                            const bool ok =
                                !kf->all_null && (kf->all_valid || BitValid(kf->vbits.data(), r));
                            if (ok) {
                                gk.valid_mask |= static_cast<uint8_t>(1u << k);
                                gk.ivals[k] = (kd.kind == CpuGroupedKeyDesc::TEMPORAL)
                                                  ? EvalTemporalExpr(kd.temporal_opcode, kf->vals[r])
                                                  : kf->vals[r];
                            }
                        } else if (kd.kind == CpuGroupedKeyDesc::VARCHAR) {
                            const uint8_t *sp = nullptr;
                            uint32_t sl = 0u;
                            if (key_str[k]->RowStr(r, sp, sl)) {
                                gk.valid_mask |= static_cast<uint8_t>(1u << k);
                                gk.svals[k].assign(reinterpret_cast<const char *>(sp), sl);
                            }
                        } else {
                            if (eval_case_cond(r)) {
                                const uint8_t *sp = nullptr;
                                uint32_t sl = 0u;
                                if (key_str[k]->RowStr(r, sp, sl)) {
                                    gk.valid_mask |= static_cast<uint8_t>(1u << k);
                                    gk.svals[k].assign(reinterpret_cast<const char *>(sp), sl);
                                }
                            } else {
                                gk.valid_mask |= static_cast<uint8_t>(1u << k);
                                gk.svals[k] = info.case_else_lit;
                            }
                        }
                    }
                    update_aggs(gm[gk], r);
                }
            }
        });
        if (failed.load(std::memory_order_acquire)) return false;

        GlobalMap merged;
        size_t best_idx = 0u;
        for (size_t ri = 0u; ri < nrg; ++ri) {
            if (rg_maps[ri].size() > rg_maps[best_idx].size()) best_idx = ri;
        }
        if (nrg > 0u) merged.swap(rg_maps[best_idx]);
        for (size_t ri = 0u; ri < nrg; ++ri) {
            if (ri == best_idx || rg_maps[ri].empty()) continue;
            for (auto it = rg_maps[ri].begin(); it != rg_maps[ri].end(); ++it) {
                MergeGroupPayload(merged[it->first], it->second, naggs);
            }
            rg_maps[ri].clear();
        }
        rows.reserve(merged.size());
        for (auto it = merged.begin(); it != merged.end(); ++it) {
            Shape2ResultRow rr;
            rr.key = it->first;
            rr.pay = it->second;
            rows.push_back(std::move(rr));
        }
    }

    auto cmp_rows = [&](const Shape2ResultRow &a, const Shape2ResultRow &b) -> bool {
        for (size_t o = 0u; o < plan.grouped_order_sources.size(); ++o) {
            const idx_t src = plan.grouped_order_sources[o];
            const bool desc = (plan.grouped_order_descending[o] != 0);
            const bool nulls_first =
                (o < plan.grouped_order_nulls_first.size() && plan.grouped_order_nulls_first[o] != 0);
            int cmp = 0;
            if (src < nkeys) {
                const bool a_null = (((a.key.valid_mask >> src) & 1u) == 0u);
                const bool b_null = (((b.key.valid_mask >> src) & 1u) == 0u);
                if (a_null != b_null) {
                    return nulls_first ? a_null : !a_null;
                }
                if (!a_null) {
                    if (((str_mask >> src) & 1u) != 0u) {
                        cmp = CompareBytesLex(
                            reinterpret_cast<const uint8_t *>(a.key.svals[src].data()),
                            static_cast<uint32_t>(a.key.svals[src].size()),
                            reinterpret_cast<const uint8_t *>(b.key.svals[src].data()),
                            static_cast<uint32_t>(b.key.svals[src].size()));
                    } else {
                        cmp = (a.key.ivals[src] < b.key.ivals[src])
                                  ? -1
                                  : ((a.key.ivals[src] > b.key.ivals[src]) ? 1 : 0);
                    }
                }
            } else {
                const idx_t ai = src - agg_off;
                const int32_t k = info.agg_kinds[ai];
                const UngroupedAggAccum &aa = a.pay.aggs[ai];
                const UngroupedAggAccum &ba = b.pay.aggs[ai];
                const bool is_cnt = (k == static_cast<int32_t>(TzdbCpuAggKind::COUNT_STAR) ||
                                     k == static_cast<int32_t>(TzdbCpuAggKind::COUNT_VALUE));
                const bool a_null = !is_cnt && (aa.count == 0ULL);
                const bool b_null = !is_cnt && (ba.count == 0ULL);
                if (a_null != b_null) {
                    return nulls_first ? a_null : !a_null;
                }
                if (!a_null) {
                    if (is_cnt) {
                        cmp = (aa.count < ba.count) ? -1 : ((aa.count > ba.count) ? 1 : 0);
                    } else if (k == static_cast<int32_t>(TzdbCpuAggKind::SUM)) {
                        cmp = (aa.sum < ba.sum) ? -1 : ((aa.sum > ba.sum) ? 1 : 0);
                    } else if (k == static_cast<int32_t>(TzdbCpuAggKind::AVG)) {
                        const double da = static_cast<double>(aa.sum) / static_cast<double>(aa.count);
                        const double db = static_cast<double>(ba.sum) / static_cast<double>(ba.count);
                        cmp = (da < db) ? -1 : ((da > db) ? 1 : 0);
                    } else if (k == static_cast<int32_t>(TzdbCpuAggKind::MIN)) {
                        cmp = (aa.min_v < ba.min_v) ? -1 : ((aa.min_v > ba.min_v) ? 1 : 0);
                    } else if (k == static_cast<int32_t>(TzdbCpuAggKind::MAX)) {
                        cmp = (aa.max_v < ba.max_v) ? -1 : ((aa.max_v > ba.max_v) ? 1 : 0);
                    }
                }
            }
            if (cmp != 0) return desc ? (cmp > 0) : (cmp < 0);
        }
        // Deterministic tie-breaker across all keys
        for (size_t k = 0u; k < nkeys; ++k) {
            const bool an = (((a.key.valid_mask >> k) & 1u) == 0u);
            const bool bn = (((b.key.valid_mask >> k) & 1u) == 0u);
            if (an != bn) return !an;
            if (!an) {
                if (((str_mask >> k) & 1u) != 0u) {
                    const int c = CompareBytesLex(
                        reinterpret_cast<const uint8_t *>(a.key.svals[k].data()),
                        static_cast<uint32_t>(a.key.svals[k].size()),
                        reinterpret_cast<const uint8_t *>(b.key.svals[k].data()),
                        static_cast<uint32_t>(b.key.svals[k].size()));
                    if (c != 0) return c < 0;
                } else if (a.key.ivals[k] != b.key.ivals[k]) {
                    return a.key.ivals[k] < b.key.ivals[k];
                }
            }
        }
        return false;
    };

    const size_t limit = has_limit ? static_cast<size_t>(plan.grouped_limit) : rows.size();
    const size_t window_end = std::min<size_t>(rows.size(), offset + limit);
    if (!plan.grouped_order_sources.empty() && !rows.empty()) {
        if (window_end > 0u && window_end < rows.size()) {
            std::partial_sort(rows.begin(), rows.begin() + window_end, rows.end(), cmp_rows);
        } else if (window_end == rows.size()) {
            std::sort(rows.begin(), rows.end(), cmp_rows);
        }
    }

    const size_t emit_begin = std::min<size_t>(offset, rows.size());
    const size_t emit_count = (window_end > emit_begin) ? (window_end - emit_begin) : 0u;

    auto make_cell = [&](const Shape2ResultRow &rr, idx_t out_col) -> Value {
        const idx_t src = plan.grouped_output_sources[out_col];
        if (src < nkeys) {
            if (((rr.key.valid_mask >> src) & 1u) == 0u) {
                return Value(plan.types[out_col]);
            }
            if (((str_mask >> src) & 1u) != 0u) {
                return Value(rr.key.svals[src]);
            }
            return MakeTypedFixedValue(plan.types[out_col], rr.key.ivals[src]);
        }
        const idx_t ai = src - agg_off;
        const int32_t k = info.agg_kinds[ai];
        const UngroupedAggAccum &acc = rr.pay.aggs[ai];
        if (k == static_cast<int32_t>(TzdbCpuAggKind::COUNT_STAR) ||
            k == static_cast<int32_t>(TzdbCpuAggKind::COUNT_VALUE)) {
            return Value::BIGINT(static_cast<int64_t>(acc.count));
        }
        if (acc.count == 0ULL) return Value(info.agg_result_types[ai]);
        if (k == static_cast<int32_t>(TzdbCpuAggKind::SUM)) {
            if (info.agg_result_types[ai].id() == LogicalTypeId::BIGINT) {
                return Value::BIGINT(static_cast<int64_t>(acc.sum));
            }
            hugeint_t h;
            h.lower = static_cast<uint64_t>(acc.sum);
            h.upper = static_cast<int64_t>(acc.sum >> 64);
            return Value::HUGEINT(h);
        }
        if (k == static_cast<int32_t>(TzdbCpuAggKind::AVG)) {
            return Value::DOUBLE(static_cast<double>(acc.sum) / static_cast<double>(acc.count));
        }
        if (k == static_cast<int32_t>(TzdbCpuAggKind::MIN)) {
            return MakeTypedFixedValue(info.agg_result_types[ai], acc.min_v);
        }
        return MakeTypedFixedValue(info.agg_result_types[ai], acc.max_v);
    };

    SetStorageBackend("tzdb");
    SetStorageIoTransport(IoTransportKindToName(tz.transport_kind()));
    if (state.hook_state_ref) {
        state.hook_state_ref->RecordExecutionPath("fused", "tzdb_cpu_grouped_agg");
    }

    if (emit_count <= static_cast<size_t>(STANDARD_VECTOR_SIZE)) {
        chunk.SetCardinality(emit_count);
        for (size_t r = 0u; r < emit_count; ++r) {
            const Shape2ResultRow &rr = rows[emit_begin + r];
            for (idx_t c = 0u; c < chunk.ColumnCount(); ++c) {
                chunk.SetValue(c, r, make_cell(rr, c));
            }
        }
        out_res = SourceResultType::FINISHED;
        return true;
    }

    state.stage_output_columns.assign(chunk.ColumnCount(), vector<Value>());
    for (idx_t c = 0u; c < chunk.ColumnCount(); ++c) {
        state.stage_output_columns[c].reserve(emit_count);
        for (size_t r = 0u; r < emit_count; ++r) {
            state.stage_output_columns[c].push_back(make_cell(rows[emit_begin + r], c));
        }
    }
    state.stage_materialized = true;
    state.stage_output_offset = 0u;
    const idx_t cnt = std::min<idx_t>(STANDARD_VECTOR_SIZE, emit_count);
    chunk.SetCardinality(cnt);
    for (idx_t c = 0u; c < chunk.ColumnCount(); ++c) {
        for (idx_t r = 0u; r < cnt; ++r) {
            chunk.SetValue(c, r, state.stage_output_columns[c][r]);
        }
    }
    state.stage_output_offset = cnt;
    out_res = (state.stage_output_offset >= emit_count) ? SourceResultType::FINISHED
                                                        : SourceResultType::HAVE_MORE_OUTPUT;
    return true;
}


} // namespace tzdb_cpu_detail

#endif // TENZZA_PACKED_VARCHAR_130

} // namespace tenzza
} // namespace duckdb
