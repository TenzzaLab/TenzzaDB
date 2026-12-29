// SPDX-License-Identifier: Apache-2.0
// Thin deterministic C ABI bridge for GPU-Based Scheduler ([OWNER:EXECUTOR_EXEC]).
// Strict -std=c++11; ZERO optimizer/ includes; ZERO Try*; ZERO SC-19b; ZERO SC-18c.

#include "executor/gpu_scheduler_adapter.hpp"

#include "abi/column_bridge.hpp"
#include "abi/engine_loader.hpp"
#include "abi/primitives_loader.hpp"
#include "common/config_flags.hpp"
#include "executor/ops_internal.hpp"
#include "planner/gpu_scheduler_lowerer.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/main/client_context.hpp"

#include <algorithm>
#include <cstdlib>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

namespace duckdb {
namespace tenzza {

bool DrainHostBackedTableToCollection(const ExecRuntimeState &state, const DeviceTable &tbl, ColumnDataCollection &dst);

namespace {

struct PoolKey {
    int32_t dev; uint64_t vb, hsc; uint32_t sq, wm, mio; uint8_t coal, dir;
    bool operator==(const PoolKey &o) const {
        return dev == o.dev && vb == o.vb && hsc == o.hsc && sq == o.sq && wm == o.wm && mio == o.mio && coal == o.coal && dir == o.dir;
    }
};
// Immortal heap singleton avoids cudaErrorCudartUnloading during static teardown.
struct GpuSchedHandlePool {
    std::mutex mu;
    std::vector<std::pair<PoolKey, uint64_t>> idle;
    std::unordered_map<int32_t, bool> avail_cache;
};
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
                if (pool.idle[i - 1u].first == key_) {
                    handle_ = pool.idle[i - 1u].second;
                    pool.idle.erase(pool.idle.begin() + static_cast<ptrdiff_t>(i - 1u));
                    return;
                }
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
    out.executed_on_gpu_scheduler = false; out.is_gpu_policy_fallback = (pol == TenzzaSchedulerPolicy::GPU);
    out.fallback_reason = rsn; return false;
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
    const int32_t dev_i32 = static_cast<int32_t>(device_id);
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    const bool avail = ProbeGpuSchedAvail(papi, dev_i32);

    AqeSchedulerSelectInput sin;
    sin.policy = policy; sin.gpu_scheduler_available = avail;
    sin.static_route = (graph.gpu_sched_route != GpuSchedulerRouteKind::CpuOnly) ? graph.gpu_sched_route : root.phys_plan.gpu_sched_route;
    sin.supports_spill = graph.gpu_sched_supports_spill || root.phys_plan.gpu_sched_supports_spill;
    sin.static_ineligible_reason = !graph.gpu_sched_ineligible_reason.empty() ? graph.gpu_sched_ineligible_reason : root.phys_plan.gpu_sched_ineligible_reason;
    sin.has_forced_variant = !opts.forced_variant.empty(); sin.stage_id = graph.root_stage_id;

    GpuSchedulerQuickProbe probe;
    if (avail && sin.static_route != GpuSchedulerRouteKind::CpuOnly && !sin.has_forced_variant &&
        ProbeGpuSchedulerTzdbFootprint(exec_ctx.client, root, probe) && probe.tz_handle) {
        sin.is_tzdb_source = true; sin.measured_input_rows = probe.total_rows;
        const auto *store = NativeEngineBackend::FastGpuColumnStoreAPI();
        bool all_res = !probe.required_tzdb_cols.empty(); uint64_t cold_b = 0ULL;
        for (size_t i = 0u; i < probe.required_tzdb_cols.size(); ++i) {
            const uint32_t cidx = probe.required_tzdb_cols[i];
            const bool res = (dev_i32 == 0 && store && store->has_col &&
                              store->has_col(TenzzaColKey{probe.tz_handle->table_hash(), probe.total_rows, cidx, 0u}) != TENZZA_COL_ABSENT);
            if (!res) { all_res = false; cold_b += ComputeTzdbColMeasuredBytes(*probe.tz_handle, cidx); }
        }
        sin.all_cols_resident_in_store = all_res; sin.cold_col_bytes = cold_b;
        const char *eb = std::getenv("TENZZA_VRAM_BUDGET_MB");
        if (eb && eb[0]) { char *ep = nullptr; const long mb = std::strtol(eb, &ep, 10); sin.has_explicit_tight_budget = (ep != eb && mb > 0L && mb <= 2048L); }
        TenzzaMemoryArbitratorStats mst{};
        if (papi.mem_arbitrator_stats && papi.mem_arbitrator_stats(dev_i32, &mst) == TENZZA_PRIM_OK) {
            sin.live_effective_budget_bytes = mst.effective_budget_bytes;
            const uint64_t live = mst.store_live_bytes + mst.query_live_bytes + mst.scratch_live_bytes;
            sin.live_store_headroom_bytes = std::min<uint64_t>(mst.effective_budget_bytes > live ? mst.effective_budget_bytes - live : 0ULL,
                                                               mst.effective_budget_bytes / 2ULL);
        }
    }
    const auto sdec = AqeRuntimeDriver::SelectActiveScheduler(sin, profile_opt, aqe_driver_opt);
    if (sdec.active != ActiveSchedulerKind::GpuScheduler) {
        out.is_gpu_policy_fallback = sdec.is_gpu_policy_fallback; out.fallback_reason = sdec.reason; return false;
    }

    GpuSchedulerLoweredPlan plan; std::string err;
    if (!LowerExecTreeForGpuScheduler(exec_ctx.client, root, sdec.effective_route, sin.supports_spill, true, plan, err))
        return MarkFallback(policy, err, out);
    TenzzaGpuSchedulerConfig cfg{}; cfg.sq_ring_capacity = 1024u; cfg.wave_budget_ms = 3u;
    cfg.max_in_flight_ios = 64u; cfg.enable_coalescing = 1u; cfg.prefer_o_direct = 1u;
    const PoolKey pkey{dev_i32, 0ULL, 0ULL, 1024u, 3u, 64u, 1u, 1u};
    const uint32_t ng = static_cast<uint32_t>(plan.group_key_outs.size()), na = static_cast<uint32_t>(plan.agg_specs.size());

    auto finish_agg = [&](uint64_t rows, const GpuSchedAggHostBufs &bufs, const TenzzaGpuSchedulerStats &st,
                          const char *vid, const char *fam) -> bool {
        if (!EmitGpuSchedAggResultToCollection(exec_ctx.client, plan, rows, bufs, out_collection, err)) return MarkFallback(policy, err, out);
        out.executed_on_gpu_scheduler = true; out.stats = st; out.variant_id = vid; out.operator_family = fam; return true;
    };
    auto run_spill_agg = [&]() -> bool {
        ExclusiveGpuSchedHandle sh(papi, pkey, cfg);
        if (!sh.Handle()) return MarkFallback(policy, "[OWNER:AQE_RUNTIME] scheduler_create_failed", out);
        const uint32_t mg = ComputeSafeSpillAggMaxGroups(plan.tz_handle->total_rows());
        GpuSchedAggHostBufs bufs; bufs.Allocate(ng, na, mg);
        TenzzaGpuSchedSpillAggDesc d; FillGpuSchedSpillAggDesc(plan, opts.query_id, opts.cancel_token_handle, sin.live_effective_budget_bytes, mg, bufs, d);
        TenzzaGpuSchedSpillAggResult res{}; const int32_t rc = papi.gpu_scheduler_exec_spill_agg(sh.Handle(), &d, &res);
        HandlePrimStatus(rc, sh);
        if (rc != TENZZA_PRIM_OK) return MarkFallback(policy, "[OWNER:AQE_RUNTIME] spill_agg_rc_" + std::to_string(rc), out);
        return finish_agg(res.out_group_count, bufs, res.stats, "gpu_scheduler.spill_agg", "gpu_scheduler_spill_agg");
    };

    if (plan.route == GpuSchedulerRouteKind::GpuSpillAgg) { if (!run_spill_agg()) return false; }
    else if (plan.route == GpuSchedulerRouteKind::GpuScanAgg) {
        int32_t rc = TENZZA_PRIM_OK; TenzzaGpuSchedScanAggResult res{}; GpuSchedAggHostBufs bufs;
        {
            ExclusiveGpuSchedHandle sh(papi, pkey, cfg);
            if (!sh.Handle()) return MarkFallback(policy, "[OWNER:AQE_RUNTIME] scheduler_create_failed", out);
            const uint32_t mg = ComputeSafeScanAggMaxGroups(plan.tz_handle->total_rows(), ng, na, sin.live_effective_budget_bytes);
            bufs.Allocate(ng, na, mg);
            TenzzaGpuSchedScanAggDesc d; FillGpuSchedScanAggDesc(plan, opts.query_id, opts.cancel_token_handle, mg, bufs, d);
            rc = papi.gpu_scheduler_exec_scan_agg(sh.Handle(), &d, &res);
            HandlePrimStatus(rc, sh);
        }
        if (rc == TENZZA_PRIM_ERR_OVERFLOW && plan.supports_spill) { if (!run_spill_agg()) return false; }
        else if (rc != TENZZA_PRIM_OK) return MarkFallback(policy, "[OWNER:AQE_RUNTIME] scan_agg_rc_" + std::to_string(rc), out);
        else if (!finish_agg(res.out_group_count, bufs, res.stats, "gpu_scheduler.scan_agg", "gpu_scheduler_scan_agg")) return false;
    } else if (plan.route == GpuSchedulerRouteKind::GpuSipProbe) {
        if (!plan.sip_build_child) return MarkFallback(policy, "[OWNER:PLANNER_LOWER] missing_sip_build", out);
        ColumnDataCollection build_coll(exec_ctx.client, plan.sip_build_child->output_types);
        {
            ExecutionStats bstats; ExecRuntimeState brt(exec_ctx, dev_i32, std::string(), bstats, hook_state);
            brt.execution_tier = graph.execution_tier; brt.cancel_token_handle = opts.cancel_token_handle;
            DeviceTable btbl = ExecutePipelineNode(brt, *plan.sip_build_child);
            if (!DrainHostBackedTableToCollection(brt, btbl, build_coll)) {
                EnsureHostTableUploadedToGpu(brt, btbl);
                DownloadTableToCollection(exec_ctx.client, btbl, dev_i32, build_coll);
            }
        }
        GpuSchedSipHostTables st; bool null_bp = false;
        if (!BuildSipHostTables(plan, build_coll, st, null_bp, err)) return MarkFallback(policy, null_bp ? "[OWNER:AQE_RUNTIME] sip_null_build_payload" : err, out);
        DeviceBuffer d_bloom(st.bloom_bits.size() * 8u, dev_i32), d_keys(st.ht_keys.size() * 8u, dev_i32);
        DeviceBuffer d_occ(st.ht_occupied.size(), dev_i32), d_pay(st.ht_payloads.size() * 8u, dev_i32);
        d_bloom.CopyFromHost(st.bloom_bits.data(), d_bloom.SizeBytes());
        d_keys.CopyFromHost(st.ht_keys.data(), d_keys.SizeBytes());
        d_occ.CopyFromHost(st.ht_occupied.data(), d_occ.SizeBytes());
        d_pay.CopyFromHost(st.ht_payloads.data(), d_pay.SizeBytes());

        ExclusiveGpuSchedHandle sh(papi, pkey, cfg);
        if (!sh.Handle()) return MarkFallback(policy, "[OWNER:AQE_RUNTIME] scheduler_create_failed", out);
        const uint32_t mg = plan.sip_pair_mode
            ? static_cast<uint32_t>(std::min<uint64_t>(std::max<uint64_t>(65536ULL, plan.tz_handle->total_rows()), 4194304ULL))
            : ComputeSafeScanAggMaxGroups(plan.tz_handle->total_rows(), ng, na, sin.live_effective_budget_bytes);
        TenzzaGpuSchedSipProbeDesc d; TenzzaGpuSchedSipProbeResult res{};
        if (plan.sip_pair_mode) {
            std::vector<int64_t> rids(mg, 0LL); std::vector<uint64_t> bidx(mg, 0ULL); std::vector<uint8_t> bval(mg, 0u);
            int64_t *rp = rids.data(); uint64_t *bp = bidx.data(); uint8_t *vp = bval.data();
            FillGpuSchedSipProbeDesc(plan, opts.query_id, opts.cancel_token_handle, st, d_bloom.As<uint64_t>(), d_keys.As<int64_t>(), d_occ.As<uint8_t>(), d_pay.As<int64_t>(), mg, nullptr, &rp, &bp, &vp, d);
            const int32_t rc = papi.gpu_scheduler_exec_sip_probe(sh.Handle(), &d, &res);
            d_bloom.Reset(); d_keys.Reset(); d_occ.Reset(); d_pay.Reset(); HandlePrimStatus(rc, sh);
            if (rc != TENZZA_PRIM_OK) return MarkFallback(policy, "[OWNER:AQE_RUNTIME] sip_pair_rc_" + std::to_string(rc), out);
            if (!EmitGpuSchedSipPairsToCollection(exec_ctx.client, plan, build_coll, res.out_row_or_group_count, rids, bidx, bval, out_collection, err))
                return MarkFallback(policy, err, out);
            out.executed_on_gpu_scheduler = true; out.stats = res.stats;
            out.variant_id = "gpu_scheduler.sip_probe"; out.operator_family = "gpu_scheduler_sip_probe";
        } else {
            GpuSchedAggHostBufs bufs; bufs.Allocate(ng, na, mg);
            FillGpuSchedSipProbeDesc(plan, opts.query_id, opts.cancel_token_handle, st, d_bloom.As<uint64_t>(), d_keys.As<int64_t>(), d_occ.As<uint8_t>(), d_pay.As<int64_t>(), mg, &bufs, nullptr, nullptr, nullptr, d);
            const int32_t rc = papi.gpu_scheduler_exec_sip_probe(sh.Handle(), &d, &res);
            d_bloom.Reset(); d_keys.Reset(); d_occ.Reset(); d_pay.Reset(); HandlePrimStatus(rc, sh);
            if (rc != TENZZA_PRIM_OK) return MarkFallback(policy, "[OWNER:AQE_RUNTIME] sip_agg_rc_" + std::to_string(rc), out);
            if (!finish_agg(res.out_row_or_group_count, bufs, res.stats, "gpu_scheduler.sip_probe", "gpu_scheduler_sip_probe")) return false;
        }
    } else return false;

    stats_out.executed_on_gpu = true; stats_out.storage_backend = StorageBackendKind::DUCKDB;
    stats_out.primary_variant = out.variant_id; stats_out.primary_operator_family = out.operator_family;
    stats_out.spill_bytes = out.stats.spill_bytes;
    stats_out.gpu_kernel_launches = std::max<uint64_t>(1ULL, out.stats.waves_executed);
    return true;
}

} // namespace tenzza
} // namespace duckdb
