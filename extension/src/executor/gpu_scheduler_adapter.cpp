// SPDX-License-Identifier: Apache-2.0
// Unified GpuScheduler x StageIR C ABI bridge, 3-Regime `auto` policy, Stream-While-Populate
// (`tenzza_storage_{begin,publish,commit}_rg_ingest`), and Warm `WARM_STORE_REF` morsels
// ([OWNER:EXECUTOR_EXEC]).
// Strict -std=c++11; ZERO optimizer/ includes; ZERO Try*; ZERO SC-19b; ZERO SC-18c.

#include "executor/gpu_scheduler_adapter.hpp"

#include "abi/column_bridge.hpp"
#include "abi/engine_loader.hpp"
#include "abi/lakehouse_gpu_loader.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "common/config_flags.hpp"
#include "executor/ops_internal.hpp"
#include "executor/ops_window_partitioned.hpp"
#include "planner/gpu_scheduler_lowerer.hpp"
#include "storage/duckdb_storage_stats.hpp"
#include "storage/tzdb_gpu_rg_loader.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/main/client_context.hpp"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace duckdb {
namespace tenzza {

bool DrainHostBackedTableToCollection(const ExecRuntimeState &state, const DeviceTable &tbl, ColumnDataCollection &dst);

namespace {

enum class ExecRegimeKind : uint8_t { None = 0, ExplicitGpu, AutoOoc, AutoFitWarm, AutoFitColdPopulate, AutoFitColdFilteredGate };

struct PoolKey {
    int32_t dev; uint64_t vb, hsc; uint32_t sq, wm, mio; uint8_t coal, dir;
    bool operator==(const PoolKey &o) const { return dev == o.dev && vb == o.vb && hsc == o.hsc && sq == o.sq && wm == o.wm && mio == o.mio && coal == o.coal && dir == o.dir; }
};
struct GpuSchedHandlePool { std::mutex mu; std::vector<std::pair<PoolKey, uint64_t>> idle; std::unordered_map<int32_t, bool> avail_cache; };
GpuSchedHandlePool &GetHandlePool() { static auto *kPool = new GpuSchedHandlePool(); return *kPool; }

bool ProbeGpuSchedAvail(const PrimitivesApiTable &papi, int32_t dev) {
    if (!papi.HasGpuSchedulerApi()) return false;
    auto &pool = GetHandlePool();
    { std::lock_guard<std::mutex> lk(pool.mu); auto it = pool.avail_cache.find(dev); if (it != pool.avail_cache.end()) return it->second; }
    TenzzaGpuSchedulerCaps caps{};
    const bool ok = (papi.gpu_scheduler_probe(dev, &caps) == TENZZA_PRIM_OK && caps.available != 0u);
    std::lock_guard<std::mutex> lk(pool.mu); pool.avail_cache[dev] = ok; return ok;
}

class ExclusiveGpuSchedHandle {
public:
    ExclusiveGpuSchedHandle(const PrimitivesApiTable &papi, const PoolKey &key, const TenzzaGpuSchedulerConfig &cfg)
        : papi_(papi), key_(key), handle_(0ULL), tainted_(false) {
        auto &pool = GetHandlePool();
        {
            std::lock_guard<std::mutex> lk(pool.mu);
            for (size_t i = pool.idle.size(); i > 0u; --i) {
                if (pool.idle[i - 1u].first == key_) { handle_ = pool.idle[i - 1u].second; pool.idle.erase(pool.idle.begin() + static_cast<ptrdiff_t>(i - 1u)); return; }
            }
        }
        uint64_t h = 0ULL;
        if (papi_.gpu_scheduler_create(key_.dev, &cfg, &h) == TENZZA_PRIM_OK) handle_ = h;
    }
    ~ExclusiveGpuSchedHandle() {
        if (!handle_) return;
        if (tainted_) { (void)papi_.gpu_scheduler_destroy(handle_); return; }
        auto &pool = GetHandlePool(); bool drop = false;
        { std::lock_guard<std::mutex> lk(pool.mu); if (pool.idle.size() < 16u) pool.idle.push_back(std::make_pair(key_, handle_)); else drop = true; }
        if (drop) (void)papi_.gpu_scheduler_destroy(handle_);
    }
    uint64_t Handle() const { return handle_; }
    void MarkTainted() { tainted_ = true; }
    ExclusiveGpuSchedHandle(const ExclusiveGpuSchedHandle &) = delete;
    ExclusiveGpuSchedHandle &operator=(const ExclusiveGpuSchedHandle &) = delete;
private:
    const PrimitivesApiTable &papi_; PoolKey key_; uint64_t handle_; bool tainted_;
};

void HandlePrimStatus(int32_t rc, ExclusiveGpuSchedHandle &h) {
    if (rc == TENZZA_PRIM_ERR_CANCELLED) { h.MarkTainted(); throw InterruptException(); }
    if (rc == TENZZA_PRIM_ERR_IO) { h.MarkTainted(); throw IOException("GpuScheduler I/O error (%d)", rc); }
    if (rc != TENZZA_PRIM_OK) h.MarkTainted();
}
bool MarkFallback(TenzzaSchedulerPolicy pol, const std::string &rsn, GpuSchedulerExecOutcome &out) {
    out.executed_on_gpu_scheduler = false; out.is_gpu_policy_fallback = (pol == TenzzaSchedulerPolicy::GPU); out.fallback_reason = rsn; return false;
}
std::string FormatGpuSchedRcReason(const char *op, int32_t rc) {
    static const char *const kWhy[] = {"invalid_arg", "unsupported_dtype", "device_oom", "kernel_launch_failed",
        "group_or_expr_overflow", "vram_headroom_or_chunk_bounds", "cancelled", "io_error", "unsupported_kernel_shape"};
    const int32_t idx = -rc - 1;
    return std::string("[OWNER:AQE_RUNTIME] ") + op + ((idx >= 0 && idx < 9) ? (std::string("_") + kWhy[idx]) : ("_status_" + std::to_string(rc)));
}

bool ReclaimUnpinnedStoreForGpuSched(const PrimitivesApiTable &papi, int32_t dev_i32, uint64_t target_bytes, uint64_t *budget_out = nullptr) {
    TenzzaMemoryArbitratorStats before{}, after{};
    if (!papi.mem_arbitrator_stats || papi.mem_arbitrator_stats(dev_i32, &before) != TENZZA_PRIM_OK || before.store_live_bytes == 0ULL) return false;
    const uint64_t unpinned = (before.store_live_bytes > before.store_pinned_bytes) ? (before.store_live_bytes - before.store_pinned_bytes) : 0ULL;
    if (unpinned == 0ULL) return false;
    const uint64_t want = (target_bytes > 0ULL && target_bytes < unpinned) ? target_bytes : unpinned;
    uint64_t reclaimed = 0ULL, r2 = 0ULL;
    if (dev_i32 == 0) { if (const auto *s = NativeEngineBackend::FastGpuColumnStoreAPI()) { if (s->evict_to_free) (void)s->evict_to_free(want, &reclaimed); } }
    if (reclaimed < want && papi.mem_reclaim) { (void)papi.mem_reclaim(dev_i32, (want - reclaimed) + before.query_pool_cached_bytes + before.scratch_live_bytes, &r2); reclaimed += r2; }
    const bool have_after = (papi.mem_arbitrator_stats(dev_i32, &after) == TENZZA_PRIM_OK);
    if (have_after && budget_out && after.effective_budget_bytes > 0ULL) {
        const uint64_t live = after.store_live_bytes + after.query_live_bytes + after.scratch_live_bytes;
        *budget_out = (after.effective_budget_bytes > live) ? (after.effective_budget_bytes - live) : after.effective_budget_bytes;
    }
    return reclaimed > 0ULL || (have_after && after.store_live_bytes < before.store_live_bytes);
}

template <typename Fn>
bool RunGpuSchedAttempt(const PrimitivesApiTable &papi, const PoolKey &pkey, const TenzzaGpuSchedulerConfig &cfg,
                        int32_t dev_i32, uint64_t &live_budget, Fn exec_fn, int32_t &rc_out) {
    for (int attempt = 0; attempt < 2; ++attempt) {
        { ExclusiveGpuSchedHandle sh(papi, pkey, cfg); if (!sh.Handle()) return false; rc_out = exec_fn(sh.Handle()); HandlePrimStatus(rc_out, sh); }
        const bool tight = (rc_out == TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS || rc_out == TENZZA_PRIM_ERR_DEVICE_ALLOC);
        const uint64_t tgt = (live_budget > 0ULL) ? std::min<uint64_t>(live_budget, 512ULL << 20) : (512ULL << 20);
        if (!(attempt == 0 && tight && ReclaimUnpinnedStoreForGpuSched(papi, dev_i32, tgt, &live_budget))) break;
    }
    return true;
}

void FillStageReqCommon(const GpuSchedulerLoweredPlan &plan, bool is_tier1, uint32_t morsel_kind,
                        uint32_t base_stage_op, const void *plan_desc, uint64_t plan_bytes,
                        const std::vector<uint8_t> &blob, uint64_t ingest_h, uint32_t extra_flags,
                        int32_t dev_i32, void *aux_desc, uint32_t max_groups_hint, TenzzaGpuSchedulerStageReq &req) {
    std::memset(&req, 0, sizeof(req));
    req.struct_size = static_cast<uint32_t>(sizeof(req));
    req.flags = extra_flags | (is_tier1 ? TENZZA_SCHED_STAGE_FLAG_DISABLE_SPECIALIZATIONS : 0u);
    req.morsel_kind = morsel_kind;
    req.stage_op_kind = base_stage_op | (plan.has_having_expr ? TENZZA_SCHED_STAGE_OP_POST_AGG_HAVING : 0u) |
                        ((plan.has_topn_order || plan.limit_k > 0u) ? TENZZA_SCHED_STAGE_OP_TOP_N : 0u);
    req.stage_plan_desc = plan_desc; req.stage_plan_bytes = plan_bytes;
    if (!blob.empty()) { req.stage_ir_blob = blob.data(); req.stage_ir_blob_bytes = static_cast<uint64_t>(blob.size()); }
    req.ingest_handle = ingest_h;
    if (!is_tier1 && !plan.fd_stripped_group_indices.empty()) {
        req.fd_stripped_group_indices = plan.fd_stripped_group_indices.data();
        req.num_fd_stripped_groups = static_cast<uint32_t>(plan.fd_stripped_group_indices.size());
    }
    req.max_groups_hint = max_groups_hint; req.limit_k = static_cast<uint64_t>(plan.limit_k);
    req.offset_m = plan.offset_m; req.device_id = dev_i32; req.aux_desc = aux_desc;
}

bool DecodeColdFixedColIntoPrealloc(const TzdbTableHandle &tz, uint32_t cidx, int32_t dev_i32,
                                    DeviceColumn &col_io, DeviceBuffer &d_raw_scratch, size_t gpu_wave_cap) {
    const uint32_t num_rgs = tz.rg_count();
    if (num_rgs == 0u || tz.total_rows() == 0ULL) return true;
    const auto *codec = NativeEngineBackend::TzdbCodecAPI();
    const int direct_fd = tz.fd(true);
    if (codec && codec->decode_fixed_batch && direct_fd >= 0 && !tz.ColumnHasRefChunks(cidx) && GetLakehouseGpuApi().HasIoApi()) {
        uint64_t *d_vb = col_io.has_nulls ? col_io.valid_bits.As<uint64_t>() : nullptr;
        const size_t val_b = static_cast<size_t>(col_io.data.SizeBytes()), vb_b = col_io.has_nulls ? static_cast<size_t>(col_io.valid_bits.SizeBytes()) : 0u;
        const size_t wcap = (gpu_wave_cap >= (16u << 20)) ? gpu_wave_cap : (64u << 20);
        std::vector<TenzzaLakehouseIoReadReq> reqs; std::vector<TzdbFixedDecodeChunkDesc> wdescs;
        struct SpanTmp { uint64_t foff, flen, doff; };
        bool ok = true;
        for (uint32_t rg_b = 0u; rg_b < num_rgs && ok; ) {
            uint32_t rg_e = rg_b; uint64_t wb = 0ULL;
            while (rg_e < num_rgs) {
                const TzdbChunkDesc &ch = tz.chunk(cidx, rg_e);
                const uint64_t cb = (ch.validity_mode == TZDB_VAL_ALL_NULL) ? 0ULL : static_cast<uint64_t>(ch.compressed_bytes);
                if (rg_e > rg_b && wb + cb > wcap) break;
                wb += cb; ++rg_e;
            }
            const uint32_t wcnt = rg_e - rg_b;
            reqs.clear(); wdescs.resize(wcnt); std::vector<SpanTmp> spans; uint64_t cur = 0ULL;
            for (uint32_t i = 0u; i < wcnt; ++i) {
                const uint32_t rg = rg_b + i; const TzdbChunkDesc &ch = tz.chunk(cidx, rg);
                tz.FillGpuFixedChunkDesc(cidx, rg, wdescs[i], false);
                wdescs[i].dst_row_offset = tz.row_start(rg); wdescs[i].outer_codec = ch.outer_codec;
                wdescs[i].compressed_bytes = ch.compressed_bytes; wdescs[i].src_offset = 0ULL;
                if (ch.validity_mode == TZDB_VAL_ALL_NULL || ch.compressed_bytes == 0u) continue;
                const uint64_t off = ch.file_offset, len = static_cast<uint64_t>(ch.compressed_bytes);
                if (!spans.empty() && off >= spans.back().foff + spans.back().flen && (off - (spans.back().foff + spans.back().flen)) <= 65536ULL) {
                    const uint64_t gap = off - (spans.back().foff + spans.back().flen);
                    wdescs[i].src_offset = spans.back().doff + spans.back().flen + gap;
                    spans.back().flen += gap + len; cur = spans.back().doff + spans.back().flen;
                } else { cur = (cur + 7ULL) & ~7ULL; spans.push_back(SpanTmp{off, len, cur}); wdescs[i].src_offset = cur; cur += len; }
            }
            if (cur > 0ULL) {
                if (d_raw_scratch.SizeBytes() < cur) d_raw_scratch.Allocate(cur, dev_i32);
                uint8_t *db = d_raw_scratch.As<uint8_t>();
                for (size_t s = 0u; s < spans.size(); ++s) { TenzzaLakehouseIoReadReq r{}; r.fd = direct_fd; r.file_offset = spans[s].foff; r.byte_length = spans[s].flen; r.d_dst_buf = db + spans[s].doff; reqs.push_back(r); }
                if (!LakehouseGpuReadBatch(reqs.data(), static_cast<uint32_t>(reqs.size()), nullptr, dev_i32)) { ok = false; break; }
            }
            if (codec->decode_fixed_batch(wdescs.data(), wcnt, cur ? d_raw_scratch.As<uint8_t>() : nullptr, static_cast<size_t>(cur),
                    col_io.data.Data(), val_b, d_vb, vb_b, TENZZA_CODEC_FLAG_SRC_DEVICE | TENZZA_CODEC_FLAG_DST_DEVICE, nullptr) != TENZZA_CODEC_OK) { ok = false; break; }
            rg_b = rg_e;
        }
        if (ok) return true;
    }
    std::vector<uint32_t> all_rgs(num_rgs); for (uint32_t rg = 0u; rg < num_rgs; ++rg) all_rgs[rg] = rg;
    TzdbGpuColSpec spec(StorageIndex(cidx), cidx, col_io.logical_type, col_io.dtype, false, false);
    return LoadTzdbColumnRgsToGpu(tz, spec, all_rgs, tz.total_rows(), dev_i32, col_io);
}

bool DecodeColdVarcharDictColToGpu(const TzdbTableHandle &tz, uint32_t cidx, int32_t dev_i32,
                                   DeviceColumn &col_out, std::vector<std::string> &dict_out) {
    dict_out.clear(); const uint64_t total_rows = tz.total_rows();
    if (total_rows == 0ULL) return false;
    std::vector<uint8_t> raw_buf, scratch; std::vector<uint64_t> rg_offs; std::string rerr;
    if (!tz.ReadColumnChunks(cidx, nullptr, 0u, raw_buf, rg_offs, rerr, true)) return false;
    dict_out.push_back(std::string());
    std::unordered_map<std::string, uint32_t> s2c; s2c.emplace(std::string(), 0u);
    std::vector<uint32_t> h_codes(static_cast<size_t>(total_rows), 0xFFFFFFFFu);
    bool dict_cap_exceeded = false; uint64_t dict_bytes = 0ULL;
    auto intern = [&](const char *p, size_t len) -> uint32_t {
        if (len == 0u) return 0u;
        std::string s(p, len); auto it = s2c.find(s); if (it != s2c.end()) return it->second;
        if (dict_out.size() >= 65536u || dict_bytes + len > (16ULL << 20)) { dict_cap_exceeded = true; return 0xFFFFFFFFu; }
        const uint32_t nc = static_cast<uint32_t>(dict_out.size());
        dict_bytes += len; s2c.emplace(s, nc); dict_out.push_back(std::move(s)); return nc;
    };
    for (uint32_t rg = 0u; rg < tz.rg_count(); ++rg) {
        const TzdbChunkDesc &ch = tz.chunk(cidx, rg); const uint64_t r0 = tz.row_start(rg); const uint32_t rcnt = tz.row_count(rg);
        if (ch.validity_mode == TZDB_VAL_ALL_NULL) continue;
        const uint8_t *src = (ch.compressed_bytes > 0u) ? (raw_buf.data() + rg_offs[rg]) : nullptr;
        TzdbVarcharDictRgDecoded dec; bool used_d = false;
        if (!DecodeTzdbVarcharDictChunkCpu(ch, src, dec, used_d, rerr, true, &scratch)) return false;
        if (used_d && dec.dict_vec) {
            const auto *dstr = FlatVector::GetData<string_t>(*dec.dict_vec); const auto &dval = FlatVector::Validity(*dec.dict_vec);
            std::vector<uint32_t> remap(dec.dict_entries, 0xFFFFFFFFu);
            for (uint32_t e = 1u; e < dec.dict_entries && !dict_cap_exceeded; ++e) if (dval.RowIsValid(e)) remap[e] = intern(dstr[e].GetData(), dstr[e].GetSize());
            if (dict_cap_exceeded) return false;
            for (uint32_t r = 0u; r < rcnt && r < dec.codes.size(); ++r) h_codes[static_cast<size_t>(r0 + r)] = (dec.codes[r] < remap.size()) ? remap[dec.codes[r]] : 0xFFFFFFFFu;
        } else {
            std::vector<uint32_t> offs; std::vector<uint8_t> bytes; std::vector<uint64_t> vbits;
            if (!DecodeTzdbVarcharChunkCpu(ch, src, offs, bytes, vbits, rerr, true, nullptr, &scratch)) return false;
            for (uint32_t r = 0u; r < rcnt; ++r) {
                if (!vbits.empty() && !((vbits[r >> 6u] >> (r & 63u)) & 1ULL)) continue;
                h_codes[static_cast<size_t>(r0 + r)] = intern(reinterpret_cast<const char *>(bytes.data() + offs[r]), offs[r + 1u] - offs[r]);
                if (dict_cap_exceeded) return false;
            }
        }
    }
    const uint32_t m = static_cast<uint32_t>(dict_out.size());
    std::vector<uint32_t> h_offs(static_cast<size_t>(m) + 1u, 0u), h_lens(m, 0u); uint64_t nch = 0ULL;
    for (uint32_t e = 0u; e < m; ++e) { h_offs[e] = static_cast<uint32_t>(nch); h_lens[e] = static_cast<uint32_t>(dict_out[e].size()); nch += h_lens[e]; }
    h_offs[m] = static_cast<uint32_t>(nch); std::vector<uint8_t> h_chars(static_cast<size_t>(nch));
    for (uint32_t e = 0u; e < m; ++e) if (!dict_out[e].empty()) std::memcpy(h_chars.data() + h_offs[e], dict_out[e].data(), dict_out[e].size());
    col_out = DeviceColumn(); col_out.logical_type = LogicalType::VARCHAR; col_out.dtype = TENZZA_DTYPE_VARCHAR;
    col_out.row_count = total_rows; col_out.byte_count = nch; col_out.has_nulls = true; col_out.device_id = dev_i32;
    col_out.storage_kind = TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT; col_out.dict_cardinality = m; col_out.dict_is_canonical = true;
    col_out.dict_codes.Allocate(total_rows * 4ULL, dev_i32); col_out.dict_codes.CopyFromHost(h_codes.data(), total_rows * 4ULL);
    col_out.offsets.Allocate(h_offs.size() * 4ULL, dev_i32); col_out.offsets.CopyFromHost(h_offs.data(), h_offs.size() * 4ULL);
    col_out.lengths.Allocate(h_lens.size() * 4ULL, dev_i32); col_out.lengths.CopyFromHost(h_lens.data(), h_lens.size() * 4ULL);
    if (nch > 0ULL) { col_out.data.Allocate(nch, dev_i32); col_out.data.CopyFromHost(h_chars.data(), nch); }
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (papi.device_sync) (void)papi.device_sync(dev_i32);
    return true;
}

bool MaterializeWarmVarcharDictCol(const TzdbTableHandle &tz, uint32_t cidx, int32_t dev_i32,
                                   DeviceColumn &col_out, std::vector<std::string> &dict_out) {
    dict_out.clear(); const StringExprEngineApiTable &sapi = GetStringExprEngineApi();
    if (!sapi.HasTransientDictApi()) return false;
    DeviceColumn ref = MakeStoreRefColumn(LogicalType::VARCHAR, TENZZA_DTYPE_VARCHAR, TENZZA_STORAGE_VARCHAR_DICT_REF, tz.table_hash(), tz.total_rows(), cidx, true, dev_i32);
    TenzzaColumnView sv = ref.MakeBaseStoreView(), dv{}; TenzzaTransientDictOpDesc op{}; op.op_kind = TENZZA_TDICT_OP_IDENTITY; uint8_t owns = 0u;
    if (sapi.expr_eval_transient_dict_string(&sv, &op, 1u, 0u, &dv, &owns, dev_i32) != TENZZA_EXPR_OK ||
        !AdoptIdentityTransientDictView(ref, sv, dv, owns, tz.total_rows(), dev_i32, col_out)) return false;
    const uint32_t m = col_out.dict_cardinality;
    if (m == 0u || m > 65536u || col_out.byte_count > (16ULL << 20) ||
        col_out.offsets.Empty() || col_out.lengths.Empty()) return false;
    std::vector<uint32_t> h_offs(static_cast<size_t>(m) + 1u, 0u), h_lens(m, 0u);
    col_out.offsets.CopyToHost(h_offs.data(), h_offs.size() * 4ULL); col_out.lengths.CopyToHost(h_lens.data(), h_lens.size() * 4ULL);
    std::vector<char> h_chars(static_cast<size_t>(col_out.byte_count));
    if (col_out.byte_count > 0ULL && !col_out.data.Empty()) col_out.data.CopyToHost(h_chars.data(), col_out.byte_count);
    dict_out.resize(m);
    for (uint32_t e = 0u; e < m; ++e) if (h_lens[e] > 0u && static_cast<uint64_t>(h_offs[e]) + h_lens[e] <= h_chars.size()) dict_out[e].assign(h_chars.data() + h_offs[e], h_lens[e]);
    return true;
}

TenzzaColumnView BuildWarmColumnView(const DeviceColumn &col) {
    TenzzaColumnView v{}; v.row_count = col.row_count; v.dtype = static_cast<int32_t>(col.dtype);
    if (col.IsTransientDict()) {
        v.storage_kind = TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT; v.d_dict_codes = col.DictCodesPtr();
        v.d_offs = col.offsets.Empty() ? nullptr : col.offsets.As<uint32_t>(); v.d_lens = col.lengths.Empty() ? nullptr : col.lengths.As<uint32_t>();
        v.d_data = col.data.Empty() ? nullptr : col.data.Data(); v.byte_count = col.byte_count; v.dict_cardinality = col.dict_cardinality; v.has_nulls = 1u;
        return v;
    }
    if (col.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF) {
        v.storage_kind = TENZZA_STORAGE_FIXED_COMP_REF;
        v.store_table_hash = col.ref_table_hash; v.store_table_rows = col.ref_table_rows;
        v.store_col_idx = col.ref_col_idx; v.has_nulls = col.has_nulls ? 1u : 0u;
        return v;
    }
    v.storage_kind = TENZZA_STORAGE_FLAT; v.d_data = col.data.Empty() ? nullptr : col.data.Data();
    v.d_valid_bits = (col.has_nulls && !col.valid_bits.Empty()) ? col.valid_bits.As<uint64_t>() : nullptr;
    v.has_nulls = (v.d_valid_bits != nullptr) ? 1u : 0u; return v;
}

bool ResolveTzdbIngestDTypes(const LogicalType &lt, const TzdbTableHandle &tz, uint32_t cidx, TenzzaDType &phys_dt, TenzzaDType &bridge_dt) {
    if (lt.id() == LogicalTypeId::VARCHAR) { phys_dt = bridge_dt = TENZZA_DTYPE_VARCHAR; return true; }
    if (!TryMapLogicalTypeToBridgeDType(lt, bridge_dt) || bridge_dt == TENZZA_DTYPE_I128) return false;
    const uint8_t tw = tz.col_schema(cidx).type_width;
    if (lt.id() == LogicalTypeId::DECIMAL) { phys_dt = (tw == 2u) ? TENZZA_DTYPE_I16 : ((tw == 4u) ? TENZZA_DTYPE_I32 : TENZZA_DTYPE_I64); return tw == 2u || tw == 4u || tw == 8u; }
    phys_dt = bridge_dt; return static_cast<uint64_t>(tw) == DTypeElementBytes(bridge_dt);
}

bool TzdbColHasNulls(const TzdbTableHandle &tz, uint32_t cidx) {
    for (uint32_t rg = 0u; rg < tz.rg_count(); ++rg)
        if (tz.chunk(cidx, rg).zone_map.null_count > 0u || tz.chunk(cidx, rg).validity_mode != TZDB_VAL_ALL_VALID) return true;
    return false;
}

bool IngestColdColsToStore(const PrimitivesApiTable &papi, int32_t dev_i32, const TzdbTableHandle &tz,
                           const std::vector<uint32_t> &tzdb_cols, uint64_t live_budget, bool allow_varchar,
                           std::vector<DeviceColumn> *cols_keep_out, std::vector<std::vector<std::string>> *vdict_keep_out,
                           std::vector<size_t> *warm_slots_out, uint64_t &ingest_h_out, uint64_t &committed_bytes_out, bool &populated_any_out) {
    ingest_h_out = 0ULL; committed_bytes_out = 0ULL; populated_any_out = false;
    const uint64_t total_rows = tz.total_rows(); const auto *store = NativeEngineBackend::FastGpuColumnStoreAPI();
    if (dev_i32 != 0 || !store || !store->has_col || total_rows == 0ULL || total_rows > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) return false;
    const size_t C = tzdb_cols.size();
    std::vector<DeviceColumn> local_cols; std::vector<DeviceColumn> &cols = cols_keep_out ? *cols_keep_out : local_cols;
    cols.resize(C); if (vdict_keep_out) vdict_keep_out->resize(C);
    std::vector<size_t> cold_slots; std::vector<uint32_t> cold_cids, cold_dts; std::vector<TenzzaDType> cold_bridge_dts; std::vector<uint8_t> cold_any_null, is_v(C, 0u);
    for (size_t i = 0u; i < C; ++i) {
        const uint32_t cidx = tzdb_cols[i]; const LogicalType &lt = tz.duckdb_types()[cidx];
        is_v[i] = (lt.id() == LogicalTypeId::VARCHAR) ? 1u : 0u;
        const int32_t lay = store->has_col(TenzzaColKey{tz.table_hash(), total_rows, cidx, 0u});
        if (is_v[i] ? (lay == TENZZA_COL_VARCHAR_DICT) : (lay == TENZZA_COL_FIXED_COMP)) { if (warm_slots_out) warm_slots_out->push_back(i); continue; }
        if ((is_v[i] && !allow_varchar) || !papi.HasStorageRgIngestApi()) return false;
        TenzzaDType pdt = TENZZA_DTYPE_I64, bdt = TENZZA_DTYPE_I64;
        if (!ResolveTzdbIngestDTypes(lt, tz, cidx, pdt, bdt)) return false;
        const uint8_t an = (!is_v[i] && TzdbColHasNulls(tz, cidx)) ? 1u : 0u;
        cold_slots.push_back(i); cold_cids.push_back(cidx); cold_dts.push_back(static_cast<uint32_t>(pdt)); cold_bridge_dts.push_back(bdt); cold_any_null.push_back(an);
    }
    if (cold_slots.empty()) { SetTzdbStorageStatsMeta(tz); return true; }

    TenzzaStorageRgIngestBeginDesc bdesc{};
    bdesc.struct_size = static_cast<uint32_t>(sizeof(bdesc)); bdesc.flags = TENZZA_RG_INGEST_FLAG_ALLOW_EVICT;
    bdesc.table_id = tz.table_hash(); bdesc.num_columns = static_cast<uint32_t>(cold_slots.size());
    bdesc.num_row_groups = 1u; bdesc.column_ids = cold_cids.data(); bdesc.column_dtypes = cold_dts.data();
    bdesc.total_rows = total_rows; bdesc.device_id = dev_i32;
    if (papi.storage_begin_rg_ingest(&bdesc, &ingest_h_out) != TENZZA_OK || ingest_h_out == 0ULL) return false;

    const size_t wcap = (live_budget > 0ULL) ? static_cast<size_t>(std::min<uint64_t>(128ULL << 20, std::max<uint64_t>(16ULL << 20, live_budget / 16ULL))) : (128u << 20);
    std::atomic<bool> failed(false); std::atomic<size_t> next_k(0u);
    auto wfn = [&]() {
        DeviceBuffer d_raw;
        while (!failed.load(std::memory_order_acquire)) {
            const size_t k = next_k.fetch_add(1u, std::memory_order_relaxed); if (k >= cold_slots.size()) break;
            const size_t slot = cold_slots[k]; const uint32_t cidx = cold_cids[k];
            if (!is_v[slot]) {
                const bool an = (cold_any_null[k] != 0u);
                cols[slot] = AllocateDeviceColumn(tz.duckdb_types()[cidx], static_cast<TenzzaDType>(cold_dts[k]), total_rows, 0ULL, an, dev_i32);
                cols[slot].has_nulls = an;
                if (an && !cols[slot].valid_bits.Empty()) { cols[slot].valid_bits.Memset(0, cols[slot].valid_bits.SizeBytes()); if (papi.device_sync) (void)papi.device_sync(dev_i32); }
            }
            const bool ok = is_v[slot] ? DecodeColdVarcharDictColToGpu(tz, cidx, dev_i32, cols[slot], (*vdict_keep_out)[slot])
                                       : DecodeColdFixedColIntoPrealloc(tz, cidx, dev_i32, cols[slot], d_raw, wcap);
            if (!ok) { failed.store(true, std::memory_order_release); break; }
            TenzzaColumnView view = BuildWarmColumnView(cols[slot]);
            TenzzaStorageRgChunkPublishDesc pub{}; pub.struct_size = static_cast<uint32_t>(sizeof(pub)); pub.rg_index = 0u; pub.col_index = cidx;
            pub.storage_kind = static_cast<uint32_t>(view.storage_kind); pub.dtype = cold_dts[k]; pub.row_offset = 0ULL; pub.row_count = total_rows; pub.chunk_view = &view;
            if (papi.storage_publish_rg_chunk(ingest_h_out, &pub) != TENZZA_OK) { failed.store(true, std::memory_order_release); break; }
        }
    };
    const size_t nt = std::min<size_t>(cold_slots.size(), 4u);
    if (nt <= 1u) wfn();
    else { std::vector<std::thread> ts; ts.reserve(nt); for (size_t t = 0u; t < nt; ++t) ts.emplace_back(wfn); for (size_t t = 0u; t < ts.size(); ++t) ts[t].join(); }

    TenzzaStorageRgIngestCommitResult cres{};
    if (failed.load(std::memory_order_acquire) || papi.storage_commit_rg_ingest(ingest_h_out, 1u, &cres) != TENZZA_OK) {
        if (failed.load(std::memory_order_acquire)) (void)papi.storage_commit_rg_ingest(ingest_h_out, 0u, &cres);
        cols.clear(); return false;
    }
    SetTzdbStorageStatsMeta(tz); AddStorageRgLoaded(static_cast<int64_t>(tz.rg_count()));
    if (cols_keep_out) {
        for (size_t k = 0u; k < cold_slots.size(); ++k) if (cold_dts[k] != static_cast<uint32_t>(cold_bridge_dts[k])) {
            const uint32_t cidx = cold_cids[k];
            cols[cold_slots[k]] = MaterializeStoreRefToFlatOnGpu(MakeStoreRefColumn(tz.duckdb_types()[cidx], cold_bridge_dts[k], TENZZA_STORAGE_FIXED_COMP_REF, tz.table_hash(), total_rows, cidx, cold_any_null[k] != 0u, dev_i32), dev_i32);
        }
    }
    committed_bytes_out = cres.committed_bytes; populated_any_out = true; return true;
}

uint32_t EstimateInitialMaxGroups(const GpuSchedulerLoweredPlan &plan, uint64_t total_rows, uint32_t ng,
                                  uint32_t na, uint64_t live_budget, uint32_t &full_mg_out,
                                  bool *proven_low_card_out = nullptr) {
    if (proven_low_card_out) *proven_low_card_out = false;
    full_mg_out = ComputeSafeScanAggMaxGroups(total_rows, ng, na, live_budget);
    if (ng == 0u) { if (proven_low_card_out) *proven_low_card_out = true; return 1u; }
    if (ng == 1u && plan.tz_handle && !plan.group_key_outs[0].is_from_build && !plan.group_key_outs[0].is_varchar_dict) {
        const TzdbTableHandle &tz = *plan.tz_handle; const uint32_t cidx = plan.group_key_outs[0].tzdb_col_idx;
        bool ok = (tz.rg_count() > 0u), is_u = false;
        int64_t mn = std::numeric_limits<int64_t>::max(), mx = std::numeric_limits<int64_t>::min();
        uint64_t umn = std::numeric_limits<uint64_t>::max(), umx = 0ULL;
        for (uint32_t rg = 0u; rg < tz.rg_count() && ok; ++rg) {
            const TzdbRgZoneMap &zm = tz.chunk(cidx, rg).zone_map;
            if (!zm.has_min_max || zm.is_floating) { ok = false; break; }
            is_u = (zm.is_unsigned != 0u);
            if (is_u) { umn = std::min(umn, static_cast<uint64_t>(zm.min_i64)); umx = std::max(umx, static_cast<uint64_t>(zm.max_i64)); }
            else { mn = std::min(mn, zm.min_i64); mx = std::max(mx, zm.max_i64); }
        }
        if (ok) {
            const uint64_t span = is_u ? (umx >= umn ? umx - umn : 65536ULL) : (mx >= mn ? static_cast<uint64_t>(mx) - static_cast<uint64_t>(mn) : 65536ULL);
            if (span < 65536ULL) {
                if (proven_low_card_out) *proven_low_card_out = true;
                return std::min<uint32_t>(full_mg_out, std::max<uint32_t>(64u, static_cast<uint32_t>(span + 2ULL)));
            }
        }
    }
    return std::min<uint32_t>(full_mg_out, 16384u);
}

bool PopulateColdColsAndRunWarmStage(const PrimitivesApiTable &papi, const PoolKey &pkey, const TenzzaGpuSchedulerConfig &cfg,
                                     int32_t dev_i32, bool is_tier1, uint64_t query_id, uint64_t cancel_tok,
                                     uint64_t &live_budget, GpuSchedulerLoweredPlan &plan, bool do_populate_cold,
                                     GpuSchedAggHostBufs &bufs_out, TenzzaGpuSchedulerStageResult &sres_out, int32_t &rc_out) {
    rc_out = TENZZA_PRIM_ERR_UNSUPPORTED;
    if (!plan.warm_plan_valid || !plan.tz_handle || dev_i32 != 0 || !papi.HasGpuSchedulerStageApi()) return false;
    const TzdbTableHandle &tz = *plan.tz_handle; const uint64_t total_rows = tz.total_rows(); const size_t C = plan.warm_tzdb_cols.size();
    std::vector<DeviceColumn> cols; std::vector<std::vector<std::string>> vdicts; std::vector<size_t> warm_slots;
    uint64_t ingest_h = 0ULL, comm_b = 0ULL; bool pop_any = false;
    if (!do_populate_cold) {
        const auto *store = NativeEngineBackend::FastGpuColumnStoreAPI(); if (!store || !store->has_col) return false;
        cols.resize(C); vdicts.resize(C);
        for (size_t i = 0u; i < C; ++i) {
            const uint32_t cidx = plan.warm_tzdb_cols[i]; const bool is_v = (tz.duckdb_types()[cidx].id() == LogicalTypeId::VARCHAR);
            const int32_t lay = store->has_col(TenzzaColKey{tz.table_hash(), total_rows, cidx, 0u});
            if (!(is_v ? (lay == TENZZA_COL_VARCHAR_DICT) : (lay == TENZZA_COL_FIXED_COMP))) return false;
            warm_slots.push_back(i);
        }
        SetTzdbStorageStatsMeta(tz);
    } else if (!IngestColdColsToStore(papi, dev_i32, tz, plan.warm_tzdb_cols, live_budget, true, &cols, &vdicts, &warm_slots, ingest_h, comm_b, pop_any)) return false;

    DeviceTable wtbl; wtbl.row_count = total_rows; wtbl.device_id = dev_i32; std::vector<size_t> wf_slots;
    for (size_t wi = 0u; wi < warm_slots.size(); ++wi) {
        const size_t slot = warm_slots[wi]; const uint32_t cidx = plan.warm_tzdb_cols[slot];
        const LogicalType &lt = tz.duckdb_types()[cidx];
        if (lt.id() == LogicalTypeId::VARCHAR) {
            if (!MaterializeWarmVarcharDictCol(tz, cidx, dev_i32, cols[slot], vdicts[slot])) { cols.clear(); return false; }
        } else {
            TenzzaDType pdt = TENZZA_DTYPE_I64, bdt = TENZZA_DTYPE_I64;
            if (!ResolveTzdbIngestDTypes(lt, tz, cidx, pdt, bdt)) { cols.clear(); return false; }
            DeviceColumn sref = MakeStoreRefColumn(lt, bdt, TENZZA_STORAGE_FIXED_COMP_REF, tz.table_hash(), total_rows, cidx, TzdbColHasNulls(tz, cidx), dev_i32);
            if (pdt == bdt) { cols[slot] = std::move(sref); }
            else { wtbl.columns.push_back(std::move(sref)); wf_slots.push_back(slot); }
        }
    }
    if (!wf_slots.empty()) { EnsureTableFlatOnGpu(wtbl, dev_i32); for (size_t k = 0u; k < wf_slots.size(); ++k) cols[wf_slots[k]] = std::move(wtbl.columns[k]); }
    for (size_t k = 0u; k < plan.group_key_outs.size(); ++k) if (plan.group_key_outs[k].is_varchar_dict) {
        const uint32_t ws = plan.warm_group_key_slots[k]; if (ws >= vdicts.size() || vdicts[ws].empty()) { cols.clear(); return false; }
        plan.group_key_outs[k].varchar_dict_strings = vdicts[ws];
    }

    DeviceTable pin_tbl; pin_tbl.row_count = total_rows; pin_tbl.device_id = dev_i32; pin_tbl.columns = std::move(cols);
    std::vector<TenzzaColumnView> views(C); for (size_t i = 0u; i < C; ++i) views[i] = BuildWarmColumnView(pin_tbl.columns[i]);
    TenzzaTableDesc tdesc{static_cast<uint32_t>(C), 0u, total_rows, views.data()};
    const uint32_t ng = static_cast<uint32_t>(plan.group_key_outs.size()), na = static_cast<uint32_t>(plan.warm_agg_specs.size());
    const uint32_t eflags = pop_any ? TENZZA_SCHED_STAGE_FLAG_STREAM_POPULATE : TENZZA_SCHED_STAGE_FLAG_NONE;
    uint32_t full_mg = 1u; bool proven_low_card = false;
    uint32_t cur_mg = EstimateInitialMaxGroups(plan, total_rows, ng, na, live_budget, full_mg, &proven_low_card);
    // High-NDV warm LIMIT queries over large resident tables (>16M rows) without a ZoneMap-proven
    // low-cardinality key domain benefit directly from CpuScheduler A7 BloomTopK / A5 radix paths
    // rather than overflowing WarmMorselAggWaveKernel twice.
    if (!do_populate_cold && ng > 0u && total_rows > 16000000ULL && plan.limit_k > 0u && !proven_low_card) {
        pin_tbl.columns.clear();
        return false;
    }
    bool ran = false;
    {
        ops_detail::ScopedStoreRefPinGuard warm_pin_guard(pin_tbl, nullptr);
        for (int pass = 0; pass < 2; ++pass) {
            ran = RunGpuSchedAttempt(papi, pkey, cfg, dev_i32, live_budget, [&](uint64_t h) {
                bufs_out.Allocate(ng, na, cur_mg);
                TenzzaGpuSchedScanAggDesc sd; FillGpuSchedWarmScanAggDesc(plan, query_id, cancel_tok, cur_mg, bufs_out, sd);
                TenzzaGpuSchedulerStageReq req;
                FillStageReqCommon(plan, is_tier1, TENZZA_MORSEL_WARM_STORE_REF, TENZZA_SCHED_STAGE_OP_WARM_STORE_STAGE, &sd, sizeof(sd), plan.warm_stage_ir_blob, ingest_h, eflags, dev_i32, &tdesc, cur_mg, req);
                sres_out = {}; return papi.gpu_scheduler_exec_stage(h, &req, &sres_out);
            }, rc_out);
            if (!ran || rc_out != TENZZA_PRIM_ERR_OVERFLOW || cur_mg >= full_mg) break;
            cur_mg = full_mg;
        }
    }
    pin_tbl.columns.clear();
    if (!ran) return false;
    if (rc_out == TENZZA_PRIM_OK && pop_any) { sres_out.populated_rgs = tz.rg_count(); sres_out.populated_bytes = comm_b; }
    return true;
}

} // namespace

bool ExecuteViaGpuSchedulerIfSelected(ExecutionContext &exec_ctx, const GpuPipelineGraph &graph,
                                      const ExecNode &root, DeviceId device_id, const PipelineExecOptions &opts,
                                      ColumnDataCollection &out_collection, ExecutionStats &stats_out,
                                      TenzzaClientContextState *hook_state, AqeRuntimeDriver *aqe_driver_opt,
                                      GpuProfileCollector *profile_opt, GpuSchedulerExecOutcome &out) {
    out = GpuSchedulerExecOutcome();
    const TenzzaSchedulerPolicy policy = ResolveTenzzaSchedulerPolicy(exec_ctx.client);
    if (policy == TenzzaSchedulerPolicy::CPU) return false;
    GpuSchedulerQuickProbe probe;
    const bool has_probe = ProbeGpuSchedulerTzdbFootprint(exec_ctx.client, root, probe) && probe.tz_handle;
    if (policy == TenzzaSchedulerPolicy::AUTO && has_probe && probe.is_metadata_only_agg) return false;

    const int32_t dev_i32 = static_cast<int32_t>(device_id);
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    const bool avail = ProbeGpuSchedAvail(papi, dev_i32);

    AqeSchedulerSelectInput sin;
    sin.policy = policy; sin.gpu_scheduler_available = avail;
    sin.static_route = (graph.gpu_sched_route != GpuSchedulerRouteKind::CpuOnly) ? graph.gpu_sched_route : root.phys_plan.gpu_sched_route;
    if (sin.static_route == GpuSchedulerRouteKind::CpuOnly && has_probe && probe.has_stage_ir_ext && probe.candidate_route != GpuSchedulerRouteKind::CpuOnly) sin.static_route = probe.candidate_route;
    sin.supports_spill = graph.gpu_sched_supports_spill || root.phys_plan.gpu_sched_supports_spill;
    sin.static_ineligible_reason = !graph.gpu_sched_ineligible_reason.empty() ? graph.gpu_sched_ineligible_reason : root.phys_plan.gpu_sched_ineligible_reason;
    sin.has_forced_variant = !opts.forced_variant.empty(); sin.stage_id = graph.root_stage_id;

    if (avail && sin.static_route != GpuSchedulerRouteKind::CpuOnly && !sin.has_forced_variant && has_probe) {
        sin.is_tzdb_source = true; sin.measured_input_rows = probe.total_rows;
        const auto *store = NativeEngineBackend::FastGpuColumnStoreAPI();
        bool all_res = !probe.required_tzdb_cols.empty(); uint64_t cold_b = 0ULL;
        for (size_t i = 0u; i < probe.required_tzdb_cols.size(); ++i) {
            const uint32_t cidx = probe.required_tzdb_cols[i];
            if (!(dev_i32 == 0 && store && store->has_col && store->has_col(TenzzaColKey{probe.tz_handle->table_hash(), probe.total_rows, cidx, 0u}) != TENZZA_COL_ABSENT)) {
                all_res = false; cold_b += ComputeTzdbColMeasuredBytes(*probe.tz_handle, cidx);
            }
        }
        sin.all_cols_resident_in_store = all_res; sin.cold_col_bytes = cold_b;
        const char *eb = std::getenv("TENZZA_VRAM_BUDGET_MB");
        if (eb && eb[0]) { char *ep = nullptr; const long mb = std::strtol(eb, &ep, 10); sin.has_explicit_tight_budget = (ep != eb && mb > 0L && mb <= 2048L); }
        TenzzaMemoryArbitratorStats mst{};
        if (papi.mem_arbitrator_stats && papi.mem_arbitrator_stats(dev_i32, &mst) == TENZZA_PRIM_OK) {
            sin.live_effective_budget_bytes = mst.effective_budget_bytes;
            const uint64_t live = mst.store_live_bytes + mst.query_live_bytes + mst.scratch_live_bytes;
            sin.live_store_headroom_bytes = std::min<uint64_t>(mst.effective_budget_bytes > live ? mst.effective_budget_bytes - live : 0ULL, mst.effective_budget_bytes / 2ULL);
        }
    }

    const auto sdec = AqeRuntimeDriver::SelectActiveScheduler(sin, profile_opt, aqe_driver_opt);
    ExecRegimeKind regime = ExecRegimeKind::None; GpuSchedulerRouteKind effective_route = sdec.effective_route;
    if (policy == TenzzaSchedulerPolicy::GPU) {
        if (sdec.active != ActiveSchedulerKind::GpuScheduler) { out.is_gpu_policy_fallback = sdec.is_gpu_policy_fallback; out.fallback_reason = sdec.reason; return false; }
        regime = ExecRegimeKind::ExplicitGpu;
    } else {
        if (sdec.active == ActiveSchedulerKind::GpuScheduler) regime = ExecRegimeKind::AutoOoc;
        else if (avail && !sin.has_forced_variant && has_probe && sin.static_route != GpuSchedulerRouteKind::CpuOnly && dev_i32 == 0 && probe.total_rows > 0ULL && papi.HasGpuSchedulerStageApi()) {
            effective_route = (sin.static_route == GpuSchedulerRouteKind::GpuSpillAgg) ? GpuSchedulerRouteKind::GpuScanAgg : sin.static_route;
            if (effective_route == GpuSchedulerRouteKind::GpuSipProbe) {
                if (!sin.all_cols_resident_in_store) regime = ExecRegimeKind::AutoOoc;
            }
            else if (sin.all_cols_resident_in_store) regime = ExecRegimeKind::AutoFitWarm;
            else if (!sin.has_explicit_tight_budget && papi.HasStorageRgIngestApi() && (sin.live_effective_budget_bytes == 0ULL || sin.cold_col_bytes <= sin.live_store_headroom_bytes))
                regime = (probe.total_rows >= 1000000ULL && probe.has_preds && !probe.has_varchar_dict_group_key) ? ExecRegimeKind::AutoFitColdFilteredGate : ExecRegimeKind::AutoFitColdPopulate;
        }
        if (regime == ExecRegimeKind::None) return false;
    }

    const bool is_tier1 = (graph.execution_tier == ExecutionTier::Tier1Base);
    GpuSchedulerLoweredPlan plan; std::string err;
    if (!papi.HasGpuSchedulerStageApi() || !LowerExecTreeForGpuScheduler(exec_ctx.client, root, effective_route, sin.supports_spill, true, plan, err, !is_tier1))
        return MarkFallback(policy, err.empty() ? "[OWNER:AQE_RUNTIME] stage_api_unavailable" : err, out);
    if (!is_tier1 &&
        (regime == ExecRegimeKind::AutoFitWarm || regime == ExecRegimeKind::AutoFitColdPopulate) &&
        !plan.has_having_expr && plan.offset_m == 0ULL &&
        plan.has_varchar_dict_group_key && plan.limit_k > 0u && plan.has_topn_order) return false;

    TenzzaGpuSchedulerConfig cfg{}; cfg.sq_ring_capacity = 1024u; cfg.wave_budget_ms = 3u; cfg.max_in_flight_ios = 64u; cfg.enable_coalescing = 1u; cfg.prefer_o_direct = 1u;
    const PoolKey pkey{dev_i32, 0ULL, 0ULL, 1024u, 3u, 64u, 1u, 1u};
    const uint32_t ng = static_cast<uint32_t>(plan.group_key_outs.size()), na = static_cast<uint32_t>(plan.agg_specs.size());
    uint64_t live_budget = sin.live_effective_budget_bytes; std::vector<uint8_t> empty_blob;

    auto finish_agg = [&](uint64_t rows, const GpuSchedAggHostBufs &bufs, const TenzzaGpuSchedulerStats &st, const char *vid, const char *fam) -> bool {
        if (!EmitGpuSchedAggResultToCollection(exec_ctx.client, plan, rows, bufs, out_collection, err)) return MarkFallback(policy, err, out);
        out.executed_on_gpu_scheduler = true; out.stats = st; out.variant_id = vid; out.operator_family = fam; return true;
    };
    auto run_spill_agg = [&]() -> bool {
        const uint32_t mg = ComputeSafeSpillAggMaxGroups(plan.tz_handle->total_rows()); GpuSchedAggHostBufs bufs; bufs.Allocate(ng, na, mg);
        TenzzaGpuSchedulerStageResult sres{}; int32_t rc = TENZZA_PRIM_OK;
        if (!RunGpuSchedAttempt(papi, pkey, cfg, dev_i32, live_budget, [&](uint64_t h) {
                TenzzaGpuSchedSpillAggDesc d; FillGpuSchedSpillAggDesc(plan, opts.query_id, opts.cancel_token_handle, live_budget, mg, bufs, d);
                TenzzaGpuSchedulerStageReq req; FillStageReqCommon(plan, is_tier1, TENZZA_MORSEL_SPILL_SLAB, TENZZA_SCHED_STAGE_OP_SPILL_RADIX_AGG, &d, sizeof(d), empty_blob, 0ULL, 0u, dev_i32, nullptr, mg, req);
                sres = {}; return papi.gpu_scheduler_exec_stage(h, &req, &sres);
            }, rc)) return MarkFallback(policy, "[OWNER:AQE_RUNTIME] scheduler_create_failed", out);
        if (rc != TENZZA_PRIM_OK) return MarkFallback(policy, FormatGpuSchedRcReason("spill_agg", rc), out);
        if (plan.tz_handle) SetTzdbStorageStatsMeta(*plan.tz_handle);
        return finish_agg(sres.out_num_groups, bufs, sres.stats, "gpu_scheduler.spill_agg", "gpu_scheduler_spill_agg");
    };
    auto run_cold_scan_agg = [&](uint32_t eflags, TenzzaGpuSchedulerStageResult &sres_out, GpuSchedAggHostBufs &bufs_out, int32_t &rc_out) -> bool {
        return RunGpuSchedAttempt(papi, pkey, cfg, dev_i32, live_budget, [&](uint64_t h) {
            const uint32_t mg = ComputeSafeScanAggMaxGroups(plan.tz_handle->total_rows(), ng, na, live_budget); bufs_out.Allocate(ng, na, mg);
            TenzzaGpuSchedScanAggDesc d; FillGpuSchedScanAggDesc(plan, opts.query_id, opts.cancel_token_handle, mg, bufs_out, d);
            TenzzaGpuSchedulerStageReq req; FillStageReqCommon(plan, is_tier1, TENZZA_MORSEL_COLD_SUBPAGE, TENZZA_SCHED_STAGE_OP_SCAN_FILTER_AGG, &d, sizeof(d), plan.stage_ir_blob, 0ULL, eflags, dev_i32, nullptr, mg, req);
            sres_out = {}; return papi.gpu_scheduler_exec_stage(h, &req, &sres_out);
        }, rc_out);
    };

    if (regime == ExecRegimeKind::AutoFitWarm || regime == ExecRegimeKind::AutoFitColdPopulate ||
        (regime == ExecRegimeKind::ExplicitGpu && plan.has_varchar_dict_group_key)) {
        GpuSchedAggHostBufs bufs; TenzzaGpuSchedulerStageResult sres{}; int32_t rc = TENZZA_PRIM_OK;
        if (!PopulateColdColsAndRunWarmStage(papi, pkey, cfg, dev_i32, is_tier1, opts.query_id, opts.cancel_token_handle, live_budget, plan, regime != ExecRegimeKind::AutoFitWarm, bufs, sres, rc) || rc != TENZZA_PRIM_OK)
            return MarkFallback(policy, FormatGpuSchedRcReason("warm_stage", rc), out);
        const bool w = (regime == ExecRegimeKind::AutoFitWarm);
        if (!finish_agg(sres.out_num_groups, bufs, sres.stats, w ? "gpu_scheduler.warm_store_stage" : "gpu_scheduler.stream_populate_stage", w ? "gpu_scheduler_warm_store" : "gpu_scheduler_stream_populate")) return false;
    } else if (regime == ExecRegimeKind::AutoFitColdFilteredGate) {
        int32_t rc = TENZZA_PRIM_OK; TenzzaGpuSchedulerStageResult sres{}; GpuSchedAggHostBufs bufs;
        if (!run_cold_scan_agg(TENZZA_SCHED_STAGE_FLAG_TRANSIENT_SUBPAGE, sres, bufs, rc)) return MarkFallback(policy, "[OWNER:AQE_RUNTIME] scheduler_create_failed", out);
        if (rc == TENZZA_PRIM_ERR_OVERFLOW && plan.supports_spill) { if (!run_spill_agg()) return false; }
        else if (rc != TENZZA_PRIM_OK) return MarkFallback(policy, FormatGpuSchedRcReason("scan_agg", rc), out);
        else {
            const uint64_t sp_tot = sres.stats.subpages_read + sres.stats.subpages_skipped;
            const bool stay_trans = (sp_tot > 0ULL && sres.stats.subpages_read * 10ULL < sp_tot);
            uint64_t ih = 0ULL, cb = 0ULL; bool pa = false;
            if (!stay_trans && plan.warm_plan_valid) (void)IngestColdColsToStore(papi, dev_i32, *plan.tz_handle, plan.warm_tzdb_cols, live_budget, false, nullptr, nullptr, nullptr, ih, cb, pa);
            else if (plan.tz_handle) SetTzdbStorageStatsMeta(*plan.tz_handle);
            if (!finish_agg(sres.out_num_groups, bufs, sres.stats, stay_trans ? "gpu_scheduler.transient_subpage" : "gpu_scheduler.stream_populate_stage", stay_trans ? "gpu_scheduler_transient_subpage" : "gpu_scheduler_stream_populate")) return false;
        }
    } else if (plan.route == GpuSchedulerRouteKind::GpuSpillAgg) {
        if (!run_spill_agg()) return false;
    } else if (plan.route == GpuSchedulerRouteKind::GpuScanAgg) {
        int32_t rc = TENZZA_PRIM_OK; TenzzaGpuSchedulerStageResult sres{}; GpuSchedAggHostBufs bufs;
        if (!run_cold_scan_agg(TENZZA_SCHED_STAGE_FLAG_NONE, sres, bufs, rc)) return MarkFallback(policy, "[OWNER:AQE_RUNTIME] scheduler_create_failed", out);
        if (rc == TENZZA_PRIM_ERR_OVERFLOW && plan.supports_spill) { if (!run_spill_agg()) return false; }
        else if (rc != TENZZA_PRIM_OK) return MarkFallback(policy, FormatGpuSchedRcReason("scan_agg", rc), out);
        else { if (plan.tz_handle) SetTzdbStorageStatsMeta(*plan.tz_handle); if (!finish_agg(sres.out_num_groups, bufs, sres.stats, "gpu_scheduler.scan_agg", "gpu_scheduler_scan_agg")) return false; }
    } else if (plan.route == GpuSchedulerRouteKind::GpuSipProbe) {
        if (!plan.sip_build_child) return MarkFallback(policy, "[OWNER:PLANNER_LOWER] missing_sip_build", out);
        ColumnDataCollection build_coll(exec_ctx.client, plan.sip_build_child->output_types);
        {
            ExecutionStats bstats; ExecRuntimeState brt(exec_ctx, dev_i32, std::string(), bstats, hook_state);
            brt.execution_tier = graph.execution_tier; brt.cancel_token_handle = opts.cancel_token_handle;
            DeviceTable btbl = ExecutePipelineNode(brt, *plan.sip_build_child);
            if (!DrainHostBackedTableToCollection(brt, btbl, build_coll)) { EnsureHostTableUploadedToGpu(brt, btbl); DownloadTableToCollection(exec_ctx.client, btbl, dev_i32, build_coll); }
        }
        GpuSchedSipHostTables st; bool null_bp = false;
        if (!BuildSipHostTables(plan, build_coll, st, null_bp, err)) return MarkFallback(policy, null_bp ? "[OWNER:AQE_RUNTIME] sip_null_build_payload" : err, out);
        DeviceBuffer d_bloom(st.bloom_bits.size() * 8u, dev_i32), d_keys(st.ht_keys.size() * 8u, dev_i32), d_occ(st.ht_occupied.size(), dev_i32), d_pay(st.ht_payloads.size() * 8u, dev_i32);
        d_bloom.CopyFromHost(st.bloom_bits.data(), d_bloom.SizeBytes()); d_keys.CopyFromHost(st.ht_keys.data(), d_keys.SizeBytes());
        d_occ.CopyFromHost(st.ht_occupied.data(), d_occ.SizeBytes()); d_pay.CopyFromHost(st.ht_payloads.data(), d_pay.SizeBytes());
        TenzzaGpuSchedulerStageResult sres{}; int32_t rc = TENZZA_PRIM_OK;
        std::vector<int64_t> rids; std::vector<uint64_t> bidx; std::vector<uint8_t> bval; GpuSchedAggHostBufs bufs;
        const bool ran = RunGpuSchedAttempt(papi, pkey, cfg, dev_i32, live_budget, [&](uint64_t h) {
            const uint32_t mg = plan.sip_pair_mode ? static_cast<uint32_t>(std::min<uint64_t>(std::max<uint64_t>(65536ULL, plan.tz_handle->total_rows()), 4194304ULL))
                                                   : ComputeSafeScanAggMaxGroups(plan.tz_handle->total_rows(), ng, na, live_budget);
            TenzzaGpuSchedSipProbeDesc d; sres = {}; int64_t *rp = nullptr; uint64_t *bp = nullptr; uint8_t *vp = nullptr;
            if (plan.sip_pair_mode) {
                rids.assign(mg, 0LL); bidx.assign(mg, 0ULL); bval.assign(mg, 0u); rp = rids.data(); bp = bidx.data(); vp = bval.data();
                FillGpuSchedSipProbeDesc(plan, opts.query_id, opts.cancel_token_handle, st, d_bloom.As<uint64_t>(), d_keys.As<int64_t>(), d_occ.As<uint8_t>(), d_pay.As<int64_t>(), mg, nullptr, &rp, &bp, &vp, d);
            } else {
                bufs.Allocate(ng, na, mg);
                FillGpuSchedSipProbeDesc(plan, opts.query_id, opts.cancel_token_handle, st, d_bloom.As<uint64_t>(), d_keys.As<int64_t>(), d_occ.As<uint8_t>(), d_pay.As<int64_t>(), mg, &bufs, nullptr, nullptr, nullptr, d);
            }
            TenzzaGpuSchedulerStageReq req;
            FillStageReqCommon(plan, is_tier1, TENZZA_MORSEL_COLD_SUBPAGE, TENZZA_SCHED_STAGE_OP_SIP_PROBE_AGG, &d, sizeof(d), empty_blob, 0ULL, 0u, dev_i32, plan.has_having_expr ? static_cast<void *>(&plan.having_expr) : nullptr, mg, req);
            return papi.gpu_scheduler_exec_stage(h, &req, &sres);
        }, rc);
        d_bloom.Reset(); d_keys.Reset(); d_occ.Reset(); d_pay.Reset();
        if (!ran) return MarkFallback(policy, "[OWNER:AQE_RUNTIME] scheduler_create_failed", out);
        if (rc != TENZZA_PRIM_OK) return MarkFallback(policy, FormatGpuSchedRcReason(plan.sip_pair_mode ? "sip_pair" : "sip_agg", rc), out);
        if (plan.tz_handle) {
            SetTzdbStorageStatsMeta(*plan.tz_handle);
            if (sres.stats.subpages_skipped > 0ULL && plan.tz_handle->rg_count() > 0u) {
                const uint64_t nrg = static_cast<uint64_t>(plan.tz_handle->rg_count());
                uint64_t sp_tot = 0ULL;
                if (plan.num_rgs > 0u && plan.filter_chunks.size() >= plan.num_rgs) {
                    const size_t np = plan.payload_tzdb_cols.size();
                    for (uint32_t rg = 0u; rg < plan.num_rgs; ++rg) {
                        const auto &ref_m = plan.filter_chunks[rg];
                        const TenzzaGpuSchedColChunkMeta *sp_ref = &ref_m;
                        uint32_t best_nsp = (ref_m.subpage_entry.num_subpages <= TZDB_SUBPAGES_PER_RG) ? ref_m.subpage_entry.num_subpages : 0u;
                        for (size_t pc = 0u; pc < np && pc * plan.num_rgs + rg < plan.payload_chunks.size(); ++pc) {
                            const auto &cand = plan.payload_chunks[pc * plan.num_rgs + rg];
                            if (cand.subpage_entry.num_subpages > best_nsp && cand.subpage_entry.num_subpages <= TZDB_SUBPAGES_PER_RG) {
                                best_nsp = cand.subpage_entry.num_subpages; sp_ref = &cand;
                            }
                        }
                        const uint32_t rg_rows = ref_m.row_count;
                        const uint32_t rps = sp_ref->subpage_entry.rows_per_sp ? sp_ref->subpage_entry.rows_per_sp : TZDB_SUBPAGE_ROWS;
                        const uint32_t nsp = (sp_ref->subpage_entry.num_subpages > 0u && sp_ref->subpage_entry.num_subpages <= TZDB_SUBPAGES_PER_RG)
                                                 ? sp_ref->subpage_entry.num_subpages
                                                 : (rg_rows == 0u ? 1u : std::min<uint32_t>(TZDB_SUBPAGES_PER_RG, (rg_rows + rps - 1u) / rps));
                        sp_tot += nsp;
                    }
                }
                const uint64_t sp_per_rg = (sp_tot > 0ULL) ? std::max<uint64_t>(1ULL, (sp_tot + nrg - 1ULL) / nrg) : static_cast<uint64_t>(TZDB_SUBPAGES_PER_RG);
                const uint64_t rg_eq = (sp_tot > 0ULL && sres.stats.subpages_skipped >= sp_tot) ? nrg : (sres.stats.subpages_skipped / sp_per_rg);
                if (rg_eq > 0ULL) AddStorageRgPruned(static_cast<int64_t>(std::min<uint64_t>(nrg, rg_eq)));
            }
        }
        if (plan.sip_pair_mode) {
            if (!EmitGpuSchedSipPairsToCollection(exec_ctx.client, plan, build_coll, sres.out_num_groups, rids, bidx, bval, out_collection, err)) return MarkFallback(policy, err, out);
            out.executed_on_gpu_scheduler = true; out.stats = sres.stats; out.variant_id = "gpu_scheduler.sip_probe"; out.operator_family = "gpu_scheduler_sip_probe";
        } else if (!finish_agg(sres.out_num_groups, bufs, sres.stats, "gpu_scheduler.sip_probe", "gpu_scheduler_sip_probe")) return false;
    } else return false;

    stats_out.executed_on_gpu = true; stats_out.storage_backend = StorageBackendKind::DUCKDB;
    stats_out.primary_variant = out.variant_id; stats_out.primary_operator_family = out.operator_family;
    stats_out.spill_bytes = out.stats.spill_bytes; stats_out.gpu_kernel_launches = std::max<uint64_t>(1ULL, out.stats.waves_executed);
    return true;
}

} // namespace tenzza
} // namespace duckdb
