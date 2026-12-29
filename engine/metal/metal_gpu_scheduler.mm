// SPDX-License-Identifier: Apache-2.0
// Apple Silicon Metal UMA Backend for TenzzaDB GPU-Based Scheduler (7 C ABI exports).
// Uses MTLResourceStorageModeShared zero-DMA buffers with mandatory m8::flush() UMA fence.
// Strictly zero CUDA, HIP, Linux io_uring, syscall, cuFile, or gpu_compat includes.

#include "metal_context.hpp"
#include "metal_memory.hpp"
#include "common/semantics/duckdb_semantics.hpp"
#include "tenzza_primitives_api.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace {

constexpr uint32_t kMetalMaxFilterCols = 16u;
constexpr uint32_t kMetalMaxPayloadCols = 16u;
constexpr uint32_t kMetalMaxPreds = 32u;
constexpr uint32_t kMetalMaxGroupKeys = 4u;
constexpr uint32_t kMetalMaxAggs = 16u;
constexpr uint64_t kMetalUnusedF64Sentinel = 0xFFF8000000000001ULL;

struct MetalSchedHandle {
    int32_t device_id = 0;
    TenzzaGpuSchedulerConfig cfg{};
    std::mutex mu;
    TenzzaGpuSchedulerStats last_stats{};
};

struct MetalSchedRegistry {
    std::mutex mu;
    std::atomic<uint64_t> next_handle{1ULL};
    std::unordered_map<uint64_t, std::shared_ptr<MetalSchedHandle>> handles;
};

MetalSchedRegistry &GetMetalSchedRegistry() {
    static auto *reg = new MetalSchedRegistry();
    return *reg;
}

std::shared_ptr<MetalSchedHandle> LookupMetalHandle(uint64_t handle) {
    if (handle == 0ULL) return nullptr;
    auto &reg = GetMetalSchedRegistry();
    std::lock_guard<std::mutex> lk(reg.mu);
    auto it = reg.handles.find(handle);
    return (it == reg.handles.end()) ? nullptr : it->second;
}

bool IsUmaCancelled(uint64_t cancel_token_handle) noexcept {
    if (cancel_token_handle != 0ULL) {
        return tenzza_cancel_token_is_cancelled(cancel_token_handle) != 0;
    }
    return m8::cancelled();
}

bool CanUseContiguousSubPage(const TenzzaGpuSchedColChunkMeta &pm,
                             uint32_t nsp,
                             uint32_t rows_per_sp) noexcept {
    if (pm.subpage_entry.layout_kind != TZDB_SP_LAYOUT_CONTIGUOUS_INNER ||
        pm.subpage_entry.num_subpages != nsp ||
        pm.validity_mode == TZDB_VAL_ALL_NULL ||
        (rows_per_sp % 64u) != 0u) {
        return false;
    }
    if (pm.validity_mode == TZDB_VAL_BITMASK) {
        if (pm.subpage_entry.valid_bytes == 0u || pm.subpage_entry.valid_offset == 0u ||
            static_cast<uint64_t>(pm.subpage_entry.valid_offset) +
                    static_cast<uint64_t>(pm.subpage_entry.valid_bytes) >
                pm.compressed_bytes) {
            return false;
        }
    }
    for (uint32_t s = 0u; s < nsp; ++s) {
        if (pm.subpage_entry.sp_offsets[s + 1u] < pm.subpage_entry.sp_offsets[s] ||
            pm.subpage_entry.sp_offsets[s + 1u] > pm.compressed_bytes) {
            return false;
        }
    }
    return true;
}

bool CodecSupportedUma(const TenzzaGpuSchedColChunkMeta &m) noexcept {
    if (m.outer_codec != 0u) return false;
    if (m.inner_codec != TZDB_INNER_RAW_FIXED && m.inner_codec != TZDB_INNER_FOR_BP) return false;
    return (m.elem_bytes == 1u || m.elem_bytes == 2u || m.elem_bytes == 4u || m.elem_bytes == 8u);
}

bool PreadExact(int fd, uint64_t offset, uint64_t len, uint8_t *dst) noexcept {
    if (fd < 0) return false;
    uint64_t done = 0ULL;
    while (done < len) {
        const ssize_t n = ::pread(fd, dst + done, static_cast<size_t>(len - done),
                                  static_cast<off_t>(offset + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        done += static_cast<uint64_t>(n);
    }
    return true;
}

int64_t NarrowExtend(uint64_t raw, uint8_t elem_bytes, uint8_t is_signed) noexcept {
    if (elem_bytes == 1u) {
        return is_signed ? static_cast<int64_t>(static_cast<int8_t>(raw & 0xFFULL))
                         : static_cast<int64_t>(raw & 0xFFULL);
    }
    if (elem_bytes == 2u) {
        return is_signed ? static_cast<int64_t>(static_cast<int16_t>(raw & 0xFFFFULL))
                         : static_cast<int64_t>(raw & 0xFFFFULL);
    }
    if (elem_bytes == 4u) {
        return is_signed ? static_cast<int64_t>(static_cast<int32_t>(raw & 0xFFFFFFFFULL))
                         : static_cast<int64_t>(raw & 0xFFFFFFFFULL);
    }
    return static_cast<int64_t>(raw);
}

bool DecodeFixedChunkRow(const uint8_t *base, const TenzzaGpuSchedColChunkMeta &m,
                         uint32_t row_in_rg, int64_t &iv_out, double &fv_out) noexcept {
    if (m.validity_mode == TZDB_VAL_ALL_NULL) return false;
    uint64_t raw = 0ULL;
    uint64_t val_off = 0ULL;
    if (m.inner_codec == TZDB_INNER_RAW_FIXED) {
        const uint8_t *data = base + 16u;
        const uint64_t data_bytes = static_cast<uint64_t>(m.row_count) * m.elem_bytes;
        val_off = tzdb_align_up_u64(16ULL + data_bytes, 8ULL);
        const uint8_t *p = data + static_cast<uint64_t>(row_in_rg) * m.elem_bytes;
        if (m.elem_bytes == 1u) raw = p[0];
        else if (m.elem_bytes == 2u) raw = static_cast<uint64_t>(p[0]) | (static_cast<uint64_t>(p[1]) << 8u);
        else if (m.elem_bytes == 4u) raw = tzdb_read_u32_le(p);
        else raw = tzdb_read_u64_le(p);
    } else {
        const int64_t base_val = static_cast<int64_t>(tzdb_read_u64_le(base));
        const uint32_t bit_width = tzdb_read_u32_le(base + 8u);
        const uint32_t n_rows = tzdb_read_u32_le(base + 12u);
        const uint64_t delta = tzdb_unpack_u64(base + 24u, row_in_rg, bit_width);
        raw = static_cast<uint64_t>(base_val) + delta;
        val_off = tzdb_align_up_u64(24ULL + tzdb_bitpack_bytes_u64(n_rows, bit_width), 8ULL);
    }
    if (m.validity_mode == TZDB_VAL_BITMASK) {
        const uint64_t word = tzdb_read_u64_le(base + val_off + (static_cast<uint64_t>(row_in_rg >> 6u) * 8ULL));
        if (((word >> (row_in_rg & 63u)) & 1ULL) == 0ULL) return false;
    }
    if (m.is_floating != 0u) {
        if (m.elem_bytes == 4u) {
            const float fv32 =
                tenzza::common::semantics::BitsToFloat(static_cast<uint32_t>(raw));
            const float cf32 = tenzza::common::semantics::CanonicalizeF32(fv32);
            fv_out = static_cast<double>(fv32);
            iv_out = static_cast<int64_t>(
                static_cast<uint64_t>(tenzza::common::semantics::FloatToBits(cf32)));
        } else {
            const double fv64 = tenzza::common::semantics::BitsToDouble(raw);
            const double cf64 = tenzza::common::semantics::CanonicalizeF64(fv64);
            fv_out = fv64;
            iv_out = static_cast<int64_t>(tenzza::common::semantics::DoubleToBits(cf64));
        }
    } else {
        iv_out = NarrowExtend(raw, m.elem_bytes, m.is_signed);
        fv_out = static_cast<double>(iv_out);
    }
    return true;
}

bool DecodeSubPageRow(const uint8_t *base, const TenzzaGpuSchedColChunkMeta &m,
                      uint32_t sp_local, uint32_t sp_row_start, uint32_t row_in_sp,
                      int64_t &iv_out, double &fv_out) noexcept {
    if (m.validity_mode == TZDB_VAL_ALL_NULL) return false;
    if (m.subpage_entry.layout_kind != TZDB_SP_LAYOUT_CONTIGUOUS_INNER) {
        return DecodeFixedChunkRow(base, m, sp_row_start + row_in_sp, iv_out, fv_out);
    }
    const uint64_t sp_data_bytes =
        static_cast<uint64_t>(m.subpage_entry.sp_offsets[sp_local + 1u] - m.subpage_entry.sp_offsets[sp_local]);
    uint64_t raw = 0ULL;
    uint64_t val_off = 0ULL;
    if (m.inner_codec == TZDB_INNER_RAW_FIXED) {
        val_off = tzdb_align_up_u64(sp_data_bytes, 8ULL);
        const uint8_t *p = base + static_cast<uint64_t>(row_in_sp) * m.elem_bytes;
        if (m.elem_bytes == 1u) raw = p[0];
        else if (m.elem_bytes == 2u) raw = static_cast<uint64_t>(p[0]) | (static_cast<uint64_t>(p[1]) << 8u);
        else if (m.elem_bytes == 4u) raw = tzdb_read_u32_le(p);
        else raw = tzdb_read_u64_le(p);
    } else {
        const int64_t base_val = static_cast<int64_t>(tzdb_read_u64_le(base));
        const uint32_t bit_width = tzdb_read_u32_le(base + 8u);
        const uint64_t delta = tzdb_unpack_u64(base + 24u, row_in_sp, bit_width);
        raw = static_cast<uint64_t>(base_val) + delta;
        val_off = tzdb_align_up_u64(24ULL + sp_data_bytes, 8ULL);
    }
    if (m.validity_mode == TZDB_VAL_BITMASK) {
        const uint64_t word = tzdb_read_u64_le(base + val_off + (static_cast<uint64_t>(row_in_sp >> 6u) * 8ULL));
        if (((word >> (row_in_sp & 63u)) & 1ULL) == 0ULL) return false;
    }
    if (m.is_floating != 0u) {
        if (m.elem_bytes == 4u) {
            const float fv32 =
                tenzza::common::semantics::BitsToFloat(static_cast<uint32_t>(raw));
            const float cf32 = tenzza::common::semantics::CanonicalizeF32(fv32);
            fv_out = static_cast<double>(fv32);
            iv_out = static_cast<int64_t>(
                static_cast<uint64_t>(tenzza::common::semantics::FloatToBits(cf32)));
        } else {
            const double fv64 = tenzza::common::semantics::BitsToDouble(raw);
            const double cf64 = tenzza::common::semantics::CanonicalizeF64(fv64);
            fv_out = fv64;
            iv_out = static_cast<int64_t>(tenzza::common::semantics::DoubleToBits(cf64));
        }
    } else {
        iv_out = NarrowExtend(raw, m.elem_bytes, m.is_signed);
        fv_out = static_cast<double>(iv_out);
    }
    return true;
}

bool EvalPredUma(const TenzzaGpuSchedPredSpec &pred, bool valid, int64_t iv, double fv) noexcept {
    if (pred.op == TENZZA_GPUSCHED_PRED_IS_NULL) return !valid;
    if (pred.op == TENZZA_GPUSCHED_PRED_IS_NOT_NULL) return valid;
    if (!valid) return false;
    const bool is_float = (pred.flags & 1u) != 0u;
    const bool is_uns = (pred.flags & 2u) != 0u;
    if (is_float) {
        const uint64_t vk = tenzza::common::semantics::DoubleTotalOrderKey(fv);
        const uint64_t lok = tenzza::common::semantics::DoubleTotalOrderKey(pred.lo_f64);
        const uint64_t hik = tenzza::common::semantics::DoubleTotalOrderKey(pred.hi_f64);
        switch (pred.op) {
            case TENZZA_GPUSCHED_PRED_EQ: return vk == lok;
            case TENZZA_GPUSCHED_PRED_NE: return vk != lok;
            case TENZZA_GPUSCHED_PRED_LT: return vk < lok;
            case TENZZA_GPUSCHED_PRED_LE: return vk <= lok;
            case TENZZA_GPUSCHED_PRED_GT: return vk > lok;
            case TENZZA_GPUSCHED_PRED_GE: return vk >= lok;
            case TENZZA_GPUSCHED_PRED_BETWEEN: return vk >= lok && vk <= hik;
            default: return false;
        }
    }
    if (is_uns) {
        const uint64_t uv = static_cast<uint64_t>(iv);
        const uint64_t ulo = static_cast<uint64_t>(pred.lo_i64);
        const uint64_t uhi = static_cast<uint64_t>(pred.hi_i64);
        switch (pred.op) {
            case TENZZA_GPUSCHED_PRED_EQ: return uv == ulo;
            case TENZZA_GPUSCHED_PRED_NE: return uv != ulo;
            case TENZZA_GPUSCHED_PRED_LT: return uv < ulo;
            case TENZZA_GPUSCHED_PRED_LE: return uv <= ulo;
            case TENZZA_GPUSCHED_PRED_GT: return uv > ulo;
            case TENZZA_GPUSCHED_PRED_GE: return uv >= ulo;
            case TENZZA_GPUSCHED_PRED_BETWEEN: return uv >= ulo && uv <= uhi;
            case TENZZA_GPUSCHED_PRED_IN_SET:
                for (uint32_t i = 0u; i < pred.in_set_count; ++i) {
                    if (uv == static_cast<uint64_t>(pred.in_set_vals[i])) return true;
                }
                return false;
            default: return false;
        }
    }
    switch (pred.op) {
        case TENZZA_GPUSCHED_PRED_EQ: return iv == pred.lo_i64;
        case TENZZA_GPUSCHED_PRED_NE: return iv != pred.lo_i64;
        case TENZZA_GPUSCHED_PRED_LT: return iv < pred.lo_i64;
        case TENZZA_GPUSCHED_PRED_LE: return iv <= pred.lo_i64;
        case TENZZA_GPUSCHED_PRED_GT: return iv > pred.lo_i64;
        case TENZZA_GPUSCHED_PRED_GE: return iv >= pred.lo_i64;
        case TENZZA_GPUSCHED_PRED_BETWEEN: return iv >= pred.lo_i64 && iv <= pred.hi_i64;
        case TENZZA_GPUSCHED_PRED_IN_SET:
            for (uint32_t i = 0u; i < pred.in_set_count; ++i) {
                if (iv == pred.in_set_vals[i]) return true;
            }
            return false;
        default: return false;
    }
}

struct UmaGroupKey {
    uint32_t valid_mask = 0u;
    int64_t keys[kMetalMaxGroupKeys] = {0LL, 0LL, 0LL, 0LL};

    bool operator==(const UmaGroupKey &o) const noexcept {
        return valid_mask == o.valid_mask &&
               keys[0] == o.keys[0] && keys[1] == o.keys[1] &&
               keys[2] == o.keys[2] && keys[3] == o.keys[3];
    }
};

struct UmaGroupKeyHash {
    size_t operator()(const UmaGroupKey &k) const noexcept {
        uint64_t h = tzdb_mix64(k.valid_mask ^ 0x9E3779B97F4A7C15ULL);
        for (uint32_t i = 0u; i < kMetalMaxGroupKeys; ++i) {
            h = tzdb_mix64(h ^ static_cast<uint64_t>(k.keys[i]));
        }
        return static_cast<size_t>(h);
    }
};

struct UmaAggState {
    uint64_t lo = 0ULL;
    int64_t hi = 0LL;
    uint32_t non_null = 0u;
};

} // namespace

extern "C" {

int32_t tenzza_gpu_scheduler_probe(int32_t device_id, TenzzaGpuSchedulerCaps *caps_out) {
    if (caps_out == nullptr) return TENZZA_PRIM_ERR_INVALID_ARG;
    std::memset(caps_out, 0, sizeof(*caps_out));
    if (device_id != 0) return TENZZA_PRIM_ERR_INVALID_ARG;
    id<MTLDevice> dev = m8::device();
    if (dev == nil) return TENZZA_PRIM_ERR_INVALID_ARG;

    caps_out->abi_version = TENZZA_PRIMITIVES_ABI_VERSION;
    caps_out->transport_kind = TENZZA_GPUSCHED_TRANSPORT_METAL_UMA;
    caps_out->available = 1u;
    caps_out->mapped_ring_ok = 1u;
    caps_out->io_uring_ok = 0u;
    caps_out->uma_zero_dma = 1u;
    caps_out->gds_ok = 0u;
    const uint64_t rec = static_cast<uint64_t>([dev recommendedMaxWorkingSetSize]) / 4ULL;
    caps_out->recommended_pool_bytes = std::min<uint64_t>(rec, 512ULL << 20);
    return TENZZA_PRIM_OK;
}

int32_t tenzza_gpu_scheduler_create(int32_t device_id,
                                    const TenzzaGpuSchedulerConfig *cfg,
                                    uint64_t *handle_out) {
    if (handle_out == nullptr || device_id != 0 || m8::device() == nil) {
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }
    *handle_out = 0ULL;
    auto inst = std::make_shared<MetalSchedHandle>();
    inst->device_id = device_id;
    if (cfg != nullptr) {
        inst->cfg = *cfg;
    } else {
        inst->cfg.enable_coalescing = 1u;
        inst->cfg.wave_budget_ms = 3u;
    }
    inst->last_stats.transport_kind = TENZZA_GPUSCHED_TRANSPORT_METAL_UMA;

    auto &reg = GetMetalSchedRegistry();
    const uint64_t h = reg.next_handle.fetch_add(1ULL, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(reg.mu);
        reg.handles[h] = std::move(inst);
    }
    *handle_out = h;
    return TENZZA_PRIM_OK;
}

int32_t tenzza_gpu_scheduler_destroy(uint64_t handle) {
    if (handle == 0ULL) return TENZZA_PRIM_OK;
    auto &reg = GetMetalSchedRegistry();
    std::lock_guard<std::mutex> lk(reg.mu);
    reg.handles.erase(handle);
    return TENZZA_PRIM_OK;
}

int32_t tenzza_gpu_scheduler_stats(uint64_t handle, TenzzaGpuSchedulerStats *stats_out) {
    if (stats_out == nullptr) return TENZZA_PRIM_ERR_INVALID_ARG;
    auto inst = LookupMetalHandle(handle);
    if (!inst) return TENZZA_PRIM_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(inst->mu);
    *stats_out = inst->last_stats;
    return TENZZA_PRIM_OK;
}

int32_t tenzza_gpu_scheduler_exec_sip_probe(uint64_t handle,
                                            const TenzzaGpuSchedSipProbeDesc *desc,
                                            TenzzaGpuSchedSipProbeResult *result_out) {
    if (desc == nullptr || result_out == nullptr) return TENZZA_PRIM_ERR_INVALID_ARG;
    auto inst = LookupMetalHandle(handle);
    if (!inst) return TENZZA_PRIM_ERR_INVALID_ARG;
    std::memset(result_out, 0, sizeof(*result_out));
    result_out->stats.transport_kind = TENZZA_GPUSCHED_TRANSPORT_METAL_UMA;
    result_out->status = TENZZA_PRIM_ERR_UNSUPPORTED;
    return TENZZA_PRIM_ERR_UNSUPPORTED;
}

int32_t tenzza_gpu_scheduler_exec_spill_agg(uint64_t handle,
                                            const TenzzaGpuSchedSpillAggDesc *desc,
                                            TenzzaGpuSchedSpillAggResult *result_out) {
    if (desc == nullptr || result_out == nullptr) return TENZZA_PRIM_ERR_INVALID_ARG;
    auto inst = LookupMetalHandle(handle);
    if (!inst) return TENZZA_PRIM_ERR_INVALID_ARG;
    std::memset(result_out, 0, sizeof(*result_out));
    result_out->stats.transport_kind = TENZZA_GPUSCHED_TRANSPORT_METAL_UMA;
    result_out->status = TENZZA_PRIM_ERR_UNSUPPORTED;
    return TENZZA_PRIM_ERR_UNSUPPORTED;
}

int32_t tenzza_gpu_scheduler_exec_scan_agg(uint64_t handle,
                                           const TenzzaGpuSchedScanAggDesc *desc,
                                           TenzzaGpuSchedScanAggResult *result_out) {
    if (desc == nullptr || result_out == nullptr) return TENZZA_PRIM_ERR_INVALID_ARG;
    std::memset(result_out, 0, sizeof(*result_out));
    auto inst = LookupMetalHandle(handle);
    if (!inst) {
        result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }

    std::lock_guard<std::mutex> lk(inst->mu);
    result_out->stats.transport_kind = TENZZA_GPUSCHED_TRANSPORT_METAL_UMA;

    if (desc->limit_k != 0u) {
        result_out->status = TENZZA_PRIM_ERR_UNSUPPORTED;
        return TENZZA_PRIM_ERR_UNSUPPORTED;
    }
    if (desc->max_groups == 0u || desc->max_groups > (1u << 26) ||
        desc->num_filter_cols > kMetalMaxFilterCols ||
        desc->num_payload_cols > kMetalMaxPayloadCols || desc->num_preds > kMetalMaxPreds ||
        desc->num_group_keys > kMetalMaxGroupKeys || desc->num_aggs == 0u ||
        desc->num_aggs > kMetalMaxAggs ||
        (desc->num_rgs > 0u && desc->num_filter_cols == 0u && desc->num_payload_cols == 0u)) {
        result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }
    if ((desc->num_filter_cols > 0u && desc->filter_chunks == nullptr) ||
        (desc->num_payload_cols > 0u && desc->payload_chunks == nullptr) ||
        (desc->num_preds > 0u && desc->preds == nullptr) ||
        (desc->num_group_keys > 0u &&
         (desc->group_key_payload_slots == nullptr || desc->out_group_keys == nullptr)) ||
        desc->aggs == nullptr || desc->out_agg_lo == nullptr) {
        result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }
    for (uint32_t k = 0u; k < desc->num_group_keys; ++k) {
        if (desc->group_key_payload_slots[k] >= desc->num_payload_cols ||
            desc->out_group_keys[k] == nullptr) {
            result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
            return TENZZA_PRIM_ERR_INVALID_ARG;
        }
    }
    uint32_t dst_slot_mask = 0u;
    for (uint32_t a = 0u; a < desc->num_aggs; ++a) {
        const uint32_t dslot = desc->aggs[a].dst_slot;
        if (dslot >= desc->num_aggs || ((dst_slot_mask >> dslot) & 1u) != 0u ||
            desc->out_agg_lo[dslot] == nullptr) {
            result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
            return TENZZA_PRIM_ERR_INVALID_ARG;
        }
        dst_slot_mask |= (1u << dslot);
        if (desc->aggs[a].agg_op != TENZZA_GPUSCHED_AGG_COUNT_STAR &&
            desc->aggs[a].payload_col_slot >= desc->num_payload_cols) {
            result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
            return TENZZA_PRIM_ERR_INVALID_ARG;
        }
    }
    for (uint32_t p = 0u; p < desc->num_preds; ++p) {
        if (desc->preds[p].e3_prog_or_null != nullptr) {
            result_out->status = TENZZA_PRIM_ERR_UNSUPPORTED;
            return TENZZA_PRIM_ERR_UNSUPPORTED;
        }
        if (desc->preds[p].col_slot >= desc->num_filter_cols) {
            result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
            return TENZZA_PRIM_ERR_INVALID_ARG;
        }
        if (desc->preds[p].op == TENZZA_GPUSCHED_PRED_IN_SET &&
            desc->preds[p].in_set_count > 0u && desc->preds[p].in_set_vals == nullptr) {
            result_out->status = TENZZA_PRIM_ERR_INVALID_ARG;
            return TENZZA_PRIM_ERR_INVALID_ARG;
        }
    }

    if (IsUmaCancelled(desc->cancel_token_handle)) {
        result_out->status = TENZZA_PRIM_ERR_CANCELLED;
        return TENZZA_PRIM_ERR_CANCELLED;
    }

    // Mandatory UMA coherence fence before inspecting shared Metal memory.
    if (!m8::flush()) {
        result_out->status = TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }

    // Empty input fast path (0 RGs).
    if (desc->num_rgs == 0u) {
        if (desc->num_group_keys == 0u) {
            result_out->out_group_count = 1ULL;
            for (uint32_t a = 0u; a < desc->num_aggs; ++a) {
                const uint32_t dslot = desc->aggs[a].dst_slot;
                const bool is_cnt = (desc->aggs[a].agg_op == TENZZA_GPUSCHED_AGG_COUNT_STAR ||
                                     desc->aggs[a].agg_op == TENZZA_GPUSCHED_AGG_COUNT_COL);
                desc->out_agg_lo[dslot][0] = 0ULL;
                if (desc->out_agg_hi != nullptr && desc->out_agg_hi[dslot] != nullptr) {
                    desc->out_agg_hi[dslot][0] = 0LL;
                }
                if (desc->out_agg_valid != nullptr && desc->out_agg_valid[dslot] != nullptr) {
                    desc->out_agg_valid[dslot][0] = is_cnt ? 1u : 0u;
                }
            }
        }
        result_out->status = TENZZA_PRIM_OK;
        return TENZZA_PRIM_OK;
    }

    auto resolve_rg_sp_layout = [&](uint32_t rg, uint32_t &rg_rows_out, uint32_t &rows_per_sp_out,
                                    uint32_t &nsp_out) {
        const TenzzaGpuSchedColChunkMeta &ref_m =
            (desc->num_filter_cols > 0u) ? desc->filter_chunks[rg] : desc->payload_chunks[rg];
        const TenzzaGpuSchedColChunkMeta *sp_ref_ptr = &ref_m;
        uint32_t best_nsp =
            (ref_m.subpage_entry.num_subpages <= TZDB_SUBPAGES_PER_RG)
                ? static_cast<uint32_t>(ref_m.subpage_entry.num_subpages)
                : 0u;
        for (uint32_t pc = 0u; pc < desc->num_payload_cols; ++pc) {
            const auto &cand = desc->payload_chunks[pc * desc->num_rgs + rg];
            const uint32_t cn = cand.subpage_entry.num_subpages;
            if (cn > best_nsp && cn <= TZDB_SUBPAGES_PER_RG) {
                best_nsp = cn;
                sp_ref_ptr = &cand;
            }
        }
        rg_rows_out = ref_m.row_count;
        rows_per_sp_out = (sp_ref_ptr->subpage_entry.rows_per_sp > 0u)
                              ? sp_ref_ptr->subpage_entry.rows_per_sp
                              : TZDB_SUBPAGE_ROWS;
        nsp_out = (sp_ref_ptr->subpage_entry.num_subpages > 0u &&
                   sp_ref_ptr->subpage_entry.num_subpages <= TZDB_SUBPAGES_PER_RG)
                      ? sp_ref_ptr->subpage_entry.num_subpages
                      : std::min<uint32_t>(
                            TZDB_SUBPAGES_PER_RG,
                            std::max<uint32_t>(1u, (rg_rows_out + rows_per_sp_out - 1u) / rows_per_sp_out));
    };

    // Determine exact transient shared UMA staging size and run Oversized Chunk Pre-Check.
    uint64_t pool_need = 4096ULL;
    uint64_t max_single_io_bytes = 0ULL;
    for (uint32_t rg = 0u; rg < desc->num_rgs; ++rg) {
        uint32_t rg_rows = 0u;
        uint32_t rows_per_sp = TZDB_SUBPAGE_ROWS;
        uint32_t nsp = 1u;
        resolve_rg_sp_layout(rg, rg_rows, rows_per_sp, nsp);

        uint64_t rg_need = 0ULL;
        for (uint32_t fc = 0u; fc < desc->num_filter_cols; ++fc) {
            const auto &m = desc->filter_chunks[fc * desc->num_rgs + rg];
            if (!CodecSupportedUma(m)) {
                result_out->status = TENZZA_PRIM_ERR_UNSUPPORTED;
                return TENZZA_PRIM_ERR_UNSUPPORTED;
            }
            rg_need = tzdb_align_up_u64(rg_need + m.compressed_bytes, 16ULL);
            max_single_io_bytes = std::max<uint64_t>(max_single_io_bytes, m.compressed_bytes);
        }
        for (uint32_t pc = 0u; pc < desc->num_payload_cols; ++pc) {
            const auto &m = desc->payload_chunks[pc * desc->num_rgs + rg];
            if (!CodecSupportedUma(m)) {
                result_out->status = TENZZA_PRIM_ERR_UNSUPPORTED;
                return TENZZA_PRIM_ERR_UNSUPPORTED;
            }
            uint64_t col_need = tzdb_align_up_u64(m.compressed_bytes, 16ULL);
            if (CanUseContiguousSubPage(m, nsp, rows_per_sp)) {
                uint64_t sp_total = 0ULL;
                const uint64_t hdr_len = (m.inner_codec == TZDB_INNER_FOR_BP) ? 24ULL : 0ULL;
                for (uint32_t s = 0u; s < nsp; ++s) {
                    const uint32_t r0 = s * rows_per_sp;
                    const uint32_t r1 =
                        (s + 1u == nsp) ? rg_rows : std::min<uint32_t>(rg_rows, r0 + rows_per_sp);
                    const uint32_t sp_rows = (r1 > r0) ? (r1 - r0) : 0u;
                    const uint64_t dlen = static_cast<uint64_t>(
                        m.subpage_entry.sp_offsets[s + 1u] - m.subpage_entry.sp_offsets[s]);
                    uint64_t end_off = tzdb_align_up_u64(hdr_len + dlen, 8ULL);
                    if (m.validity_mode == TZDB_VAL_BITMASK) {
                        end_off += tzdb_valid_bitmask_bytes(sp_rows);
                    }
                    sp_total += tzdb_align_up_u64(end_off, 16ULL);
                    max_single_io_bytes = std::max<uint64_t>(max_single_io_bytes, dlen);
                }
                const uint64_t sp_headroom =
                    static_cast<uint64_t>(TZDB_SUBPAGES_PER_RG) * (24ULL + 8ULL + 16ULL);
                col_need = std::max<uint64_t>(col_need, sp_total + sp_headroom);
            } else {
                max_single_io_bytes = std::max<uint64_t>(max_single_io_bytes, m.compressed_bytes);
            }
            rg_need = tzdb_align_up_u64(rg_need + col_need, 16ULL);
        }
        pool_need = std::max<uint64_t>(pool_need, rg_need);
    }

    if (max_single_io_bytes > (60ULL << 20) ||
        (inst->cfg.vram_pool_budget_bytes > 0ULL && pool_need > inst->cfg.vram_pool_budget_bytes)) {
        result_out->status = TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS;
        return TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS;
    }

    // Direct zero-DMA shared UMA MTLBuffer (MTLResourceStorageModeShared).
    id<MTLBuffer> shared_uma_buf =
        [m8::device() newBufferWithLength:static_cast<NSUInteger>(pool_need)
                                  options:MTLResourceStorageModeShared];
    if (shared_uma_buf == nil) {
        result_out->status = TENZZA_PRIM_ERR_DEVICE_ALLOC;
        return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    }
    uint8_t *uma_ptr = static_cast<uint8_t *>([shared_uma_buf contents]);

    std::unordered_map<UmaGroupKey, std::vector<UmaAggState>, UmaGroupKeyHash> groups;
    auto init_group_states = [&]() {
        std::vector<UmaAggState> s(desc->num_aggs);
        for (uint32_t a = 0u; a < desc->num_aggs; ++a) {
            if (desc->aggs[a].agg_op == TENZZA_GPUSCHED_AGG_MIN_I64) {
                s[a].lo = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
            } else if (desc->aggs[a].agg_op == TENZZA_GPUSCHED_AGG_MAX_I64) {
                s[a].lo = static_cast<uint64_t>(std::numeric_limits<int64_t>::min());
            } else if (desc->aggs[a].agg_op == TENZZA_GPUSCHED_AGG_MIN_F64 ||
                       desc->aggs[a].agg_op == TENZZA_GPUSCHED_AGG_MAX_F64) {
                s[a].lo = kMetalUnusedF64Sentinel;
            }
        }
        return s;
    };

    if (desc->num_group_keys == 0u) {
        groups.emplace(UmaGroupKey{}, init_group_states());
    }

    TenzzaGpuSchedulerStats qstats{};
    qstats.transport_kind = TENZZA_GPUSCHED_TRANSPORT_METAL_UMA;
    qstats.vram_pool_bytes = pool_need;
    uint64_t matched_rows = 0ULL;

    auto finish_err = [&](int32_t code) -> int32_t {
        inst->last_stats = qstats;
        result_out->stats = qstats;
        result_out->status = code;
        return code;
    };

    for (uint32_t rg = 0u; rg < desc->num_rgs; ++rg) {
        if (IsUmaCancelled(desc->cancel_token_handle)) {
            return finish_err(TENZZA_PRIM_ERR_CANCELLED);
        }
        ++qstats.waves_executed;

        uint32_t rg_rows = 0u;
        uint32_t rows_per_sp = TZDB_SUBPAGE_ROWS;
        uint32_t nsp = 1u;
        resolve_rg_sp_layout(rg, rg_rows, rows_per_sp, nsp);

        std::vector<uint8_t *> filter_ptrs(desc->num_filter_cols, nullptr);
        uint64_t cursor = 0ULL;
        for (uint32_t fc = 0u; fc < desc->num_filter_cols; ++fc) {
            const auto &fm = desc->filter_chunks[fc * desc->num_rgs + rg];
            if (cursor + fm.compressed_bytes > pool_need) {
                return finish_err(TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS);
            }
            filter_ptrs[fc] = uma_ptr + cursor;
            if (!PreadExact(fm.fd, fm.file_offset, fm.compressed_bytes, filter_ptrs[fc])) {
                ++qstats.io_error_count;
                return finish_err(TENZZA_PRIM_ERR_IO);
            }
            cursor = tzdb_align_up_u64(cursor + fm.compressed_bytes, 16ULL);
        }

        std::vector<uint8_t> row_mask(rg_rows, 1u);
        if (desc->num_preds > 0u) {
            for (uint32_t r = 0u; r < rg_rows; ++r) {
                bool ok = true;
                for (uint32_t p = 0u; p < desc->num_preds; ++p) {
                    const auto &pred = desc->preds[p];
                    const auto &fm = desc->filter_chunks[pred.col_slot * desc->num_rgs + rg];
                    int64_t iv = 0LL;
                    double fv = 0.0;
                    const bool v = DecodeFixedChunkRow(filter_ptrs[pred.col_slot], fm, r, iv, fv);
                    if (!EvalPredUma(pred, v, iv, fv)) {
                        ok = false;
                        break;
                    }
                }
                row_mask[r] = ok ? 1u : 0u;
            }
        }

        std::vector<uint32_t> hit_sps;
        for (uint32_t s = 0u; s < nsp; ++s) {
            const uint32_t r0 = s * rows_per_sp;
            const uint32_t r1 = (s + 1u == nsp) ? rg_rows : std::min<uint32_t>(rg_rows, r0 + rows_per_sp);
            uint32_t hits = 0u;
            for (uint32_t r = r0; r < r1; ++r) hits += row_mask[r];
            matched_rows += hits;
            if (hits == 0u) {
                ++qstats.subpages_skipped;
            } else {
                hit_sps.push_back(s);
            }
        }

        if (hit_sps.empty()) continue;
        if (desc->num_payload_cols == 0u && desc->num_group_keys == 0u) {
            auto &st = groups[UmaGroupKey{}];
            for (uint32_t a = 0u; a < desc->num_aggs; ++a) {
                if (desc->aggs[a].agg_op == TENZZA_GPUSCHED_AGG_COUNT_STAR) {
                    st[a].lo = matched_rows;
                }
            }
            continue;
        }

        qstats.subpages_read += hit_sps.size();
        if (inst->cfg.enable_coalescing != 0u && hit_sps.size() >= 2u) {
            for (size_t i = 1u; i < hit_sps.size(); ++i) {
                if (hit_sps[i] == hit_sps[i - 1u] + 1u) {
                    qstats.coalesced_ios += desc->num_payload_cols;
                }
            }
        }

        std::vector<uint8_t *> payload_ptrs(desc->num_payload_cols, nullptr);
        std::vector<bool> payload_is_whole(desc->num_payload_cols, true);
        for (uint32_t pc = 0u; pc < desc->num_payload_cols; ++pc) {
            const auto &pm = desc->payload_chunks[pc * desc->num_rgs + rg];
            payload_ptrs[pc] = uma_ptr + cursor;
            if (CanUseContiguousSubPage(pm, nsp, rows_per_sp) && hit_sps.size() < nsp) {
                payload_is_whole[pc] = false;
                // Read only surviving sub-pages (and 24B FOR_BP header once if needed).
                uint8_t for_hdr[24]{};
                if (pm.inner_codec == TZDB_INNER_FOR_BP) {
                    if (!PreadExact(pm.fd, pm.file_offset, 24ULL, for_hdr)) {
                        ++qstats.io_error_count;
                        return finish_err(TENZZA_PRIM_ERR_IO);
                    }
                }
                for (uint32_t s : hit_sps) {
                    const uint32_t r0 = s * rows_per_sp;
                    const uint32_t r1 = (s + 1u == nsp) ? rg_rows : std::min<uint32_t>(rg_rows, r0 + rows_per_sp);
                    const uint32_t sp_rows = r1 - r0;
                    const uint64_t dlen = static_cast<uint64_t>(
                        pm.subpage_entry.sp_offsets[s + 1u] - pm.subpage_entry.sp_offsets[s]);
                    const uint64_t hdr_len = (pm.inner_codec == TZDB_INNER_FOR_BP) ? 24ULL : 0ULL;
                    const uint64_t val_off = tzdb_align_up_u64(hdr_len + dlen, 8ULL);
                    const uint64_t vlen =
                        (pm.validity_mode == TZDB_VAL_BITMASK)
                            ? tzdb_valid_bitmask_bytes(sp_rows)
                            : 0ULL;
                    const uint64_t end_off = val_off + vlen;
                    if (cursor + end_off > pool_need) {
                        return finish_err(TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS);
                    }
                    uint8_t *sp_dst = uma_ptr + cursor;
                    if (hdr_len > 0ULL) {
                        std::memcpy(sp_dst, for_hdr, 24u);
                    }
                    if (!PreadExact(pm.fd, pm.file_offset + pm.subpage_entry.sp_offsets[s], dlen,
                                    sp_dst + hdr_len)) {
                        ++qstats.io_error_count;
                        return finish_err(TENZZA_PRIM_ERR_IO);
                    }
                    if (vlen > 0ULL) {
                        const uint64_t voff = pm.file_offset + pm.subpage_entry.valid_offset +
                                              (static_cast<uint64_t>(s) * rows_per_sp) / 8ULL;
                        if (!PreadExact(pm.fd, voff, vlen, sp_dst + val_off)) {
                            ++qstats.io_error_count;
                            return finish_err(TENZZA_PRIM_ERR_IO);
                        }
                    }
                    cursor = tzdb_align_up_u64(cursor + end_off, 16ULL);
                }
            } else {
                payload_is_whole[pc] = true;
                if (cursor + pm.compressed_bytes > pool_need) {
                    return finish_err(TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS);
                }
                if (!PreadExact(pm.fd, pm.file_offset, pm.compressed_bytes, payload_ptrs[pc])) {
                    ++qstats.io_error_count;
                    return finish_err(TENZZA_PRIM_ERR_IO);
                }
                cursor = tzdb_align_up_u64(cursor + pm.compressed_bytes, 16ULL);
            }
        }

        // Precompute per-(pc, hit_idx) sub-page buffer offsets when sparse sub-page reads were used.
        std::vector<std::vector<uint8_t *>> sp_col_ptrs(desc->num_payload_cols);
        for (uint32_t pc = 0u; pc < desc->num_payload_cols; ++pc) {
            sp_col_ptrs[pc].resize(hit_sps.size(), payload_ptrs[pc]);
            if (!payload_is_whole[pc]) {
                const auto &pm = desc->payload_chunks[pc * desc->num_rgs + rg];
                uint8_t *pcur = payload_ptrs[pc];
                for (size_t hi = 0u; hi < hit_sps.size(); ++hi) {
                    const uint32_t s = hit_sps[hi];
                    sp_col_ptrs[pc][hi] = pcur;
                    const uint32_t r0 = s * rows_per_sp;
                    const uint32_t r1 = (s + 1u == nsp) ? rg_rows : std::min<uint32_t>(rg_rows, r0 + rows_per_sp);
                    const uint32_t sp_rows = r1 - r0;
                    const uint64_t hdr_len = (pm.inner_codec == TZDB_INNER_FOR_BP) ? 24ULL : 0ULL;
                    const uint64_t dlen = static_cast<uint64_t>(
                        pm.subpage_entry.sp_offsets[s + 1u] - pm.subpage_entry.sp_offsets[s]);
                    uint64_t end_off = tzdb_align_up_u64(hdr_len + dlen, 8ULL);
                    if (pm.validity_mode == TZDB_VAL_BITMASK && pm.subpage_entry.valid_bytes > 0u) {
                        end_off += tzdb_valid_bitmask_bytes(sp_rows);
                    }
                    pcur += tzdb_align_up_u64(end_off, 16ULL);
                }
            }
        }

        for (size_t hi = 0u; hi < hit_sps.size(); ++hi) {
            const uint32_t s = hit_sps[hi];
            const uint32_t r0 = s * rows_per_sp;
            const uint32_t r1 = (s + 1u == nsp) ? rg_rows : std::min<uint32_t>(rg_rows, r0 + rows_per_sp);
            for (uint32_t r = r0; r < r1; ++r) {
                if (!row_mask[r]) continue;
                UmaGroupKey gk{};
                for (uint32_t k = 0u; k < desc->num_group_keys; ++k) {
                    const uint32_t pc = desc->group_key_payload_slots[k];
                    const auto &pm = desc->payload_chunks[pc * desc->num_rgs + rg];
                    int64_t kv = 0LL;
                    double kfv = 0.0;
                    const bool valid = payload_is_whole[pc]
                                           ? DecodeFixedChunkRow(payload_ptrs[pc], pm, r, kv, kfv)
                                           : DecodeSubPageRow(sp_col_ptrs[pc][hi], pm, s, r0, r - r0, kv, kfv);
                    if (valid) {
                        gk.keys[k] = kv;
                        gk.valid_mask |= (1u << k);
                    }
                }
                auto it = groups.find(gk);
                if (it == groups.end()) {
                    if (groups.size() >= desc->max_groups) {
                        return finish_err(TENZZA_PRIM_ERR_OVERFLOW);
                    }
                    it = groups.emplace(gk, init_group_states()).first;
                }
                auto &ag = it->second;
                for (uint32_t a = 0u; a < desc->num_aggs; ++a) {
                    const auto &as = desc->aggs[a];
                    if (as.agg_op == TENZZA_GPUSCHED_AGG_COUNT_STAR) {
                        ++ag[a].lo;
                        continue;
                    }
                    const uint32_t pc = as.payload_col_slot;
                    const auto &pm = desc->payload_chunks[pc * desc->num_rgs + rg];
                    int64_t iv = 0LL;
                    double fv = 0.0;
                    const bool valid = payload_is_whole[pc]
                                           ? DecodeFixedChunkRow(payload_ptrs[pc], pm, r, iv, fv)
                                           : DecodeSubPageRow(sp_col_ptrs[pc][hi], pm, s, r0, r - r0, iv, fv);
                    if (!valid) continue;
                    ++ag[a].non_null;
                    switch (as.agg_op) {
                        case TENZZA_GPUSCHED_AGG_COUNT_COL:
                            ++ag[a].lo;
                            break;
                        case TENZZA_GPUSCHED_AGG_SUM_I128: {
                            const uint64_t prev = ag[a].lo;
                            const uint64_t add = static_cast<uint64_t>(iv);
                            ag[a].lo += add;
                            if (ag[a].lo < prev) ++ag[a].hi;
                            if (pm.is_signed != 0u && iv < 0LL) --ag[a].hi;
                            break;
                        }
                        case TENZZA_GPUSCHED_AGG_SUM_F64: {
                            const double next = tenzza::common::semantics::CanonicalizeNaNF64(
                                tenzza::common::semantics::BitsToDouble(ag[a].lo) + fv);
                            ag[a].lo = tenzza::common::semantics::DoubleToBits(next);
                            break;
                        }
                        case TENZZA_GPUSCHED_AGG_MIN_I64:
                            if (iv < static_cast<int64_t>(ag[a].lo)) ag[a].lo = static_cast<uint64_t>(iv);
                            break;
                        case TENZZA_GPUSCHED_AGG_MAX_I64:
                            if (iv > static_cast<int64_t>(ag[a].lo)) ag[a].lo = static_cast<uint64_t>(iv);
                            break;
                        case TENZZA_GPUSCHED_AGG_MIN_F64:
                        case TENZZA_GPUSCHED_AGG_MAX_F64: {
                            const double canon = tenzza::common::semantics::CanonicalizeNaNF64(fv);
                            const uint64_t nb = tenzza::common::semantics::DoubleToBits(canon);
                            if (ag[a].lo == kMetalUnusedF64Sentinel) {
                                ag[a].lo = nb;
                            } else {
                                const uint64_t nk = tenzza::common::semantics::DoubleSignPreservingOrderKey(canon);
                                const uint64_t ck = tenzza::common::semantics::DoubleSignPreservingOrderKey(
                                    tenzza::common::semantics::BitsToDouble(ag[a].lo));
                                const bool is_max = (as.agg_op == TENZZA_GPUSCHED_AGG_MAX_F64);
                                if (is_max ? (nk > ck) : (nk < ck)) ag[a].lo = nb;
                            }
                            break;
                        }
                        default:
                            break;
                    }
                }
            }
        }
    }

    // Write output buffers directly (shared UMA memory is host-coherent after m8::flush()).
    if (!m8::flush()) {
        return finish_err(TENZZA_PRIM_ERR_KERNEL_LAUNCH);
    }

    size_t idx = 0u;
    for (const auto &entry : groups) {
        for (uint32_t k = 0u; k < desc->num_group_keys; ++k) {
            desc->out_group_keys[k][idx] = entry.first.keys[k];
            if (desc->out_group_key_valid != nullptr && desc->out_group_key_valid[k] != nullptr) {
                desc->out_group_key_valid[k][idx] = ((entry.first.valid_mask >> k) & 1u) ? 1u : 0u;
            }
        }
        for (uint32_t a = 0u; a < desc->num_aggs; ++a) {
            const uint32_t dslot = desc->aggs[a].dst_slot;
            const bool is_cnt = (desc->aggs[a].agg_op == TENZZA_GPUSCHED_AGG_COUNT_STAR ||
                                 desc->aggs[a].agg_op == TENZZA_GPUSCHED_AGG_COUNT_COL);
            const bool valid = is_cnt || (entry.second[a].non_null > 0u);
            desc->out_agg_lo[dslot][idx] = valid ? entry.second[a].lo : 0ULL;
            if (desc->out_agg_hi != nullptr && desc->out_agg_hi[dslot] != nullptr) {
                desc->out_agg_hi[dslot][idx] = valid ? entry.second[a].hi : 0LL;
            }
            if (desc->out_agg_valid != nullptr && desc->out_agg_valid[dslot] != nullptr) {
                desc->out_agg_valid[dslot][idx] = valid ? 1u : 0u;
            }
        }
        ++idx;
    }

    inst->last_stats = qstats;
    result_out->out_group_count = static_cast<uint64_t>(idx);
    result_out->matched_rows = matched_rows;
    result_out->stats = qstats;
    result_out->status = TENZZA_PRIM_OK;
    return TENZZA_PRIM_OK;
}

} // extern "C"
