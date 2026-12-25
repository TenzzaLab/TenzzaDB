// SPDX-License-Identifier: Apache-2.0
// Pure backend-agnostic MemoryArbitrator core data structures and accounting logic:
// extent coalescing, best-fit slab carving, idle slab eviction selection, query lease
// accounting, and runtime environment limit parsing.
// Zero backend stream/event handles or GPU runtime headers.
#pragma once

#include "tenzza_primitives_api.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <unordered_map>
#include <vector>

namespace tenzza::common::runtime_utils {

inline constexpr uint64_t kDefaultPoolArenaAlignBytes = 256ULL;
inline constexpr uint64_t kPoolMinBlockBytes = 4096ULL;
inline constexpr uint64_t kPoolHeadroomCheckMinBytes = 32ULL << 20;
inline constexpr uint64_t kLargeIdleSlabCheckBytes = 64ULL << 20;

struct PoolArenaExtent {
    uint64_t off = 0ULL;
    uint64_t len = 0ULL;
};

struct PoolArenaSlab {
    uint64_t id = 0ULL;
    uint8_t *base = nullptr;
    uint64_t bytes = 0ULL;
    uint64_t used_bytes = 0ULL;
    uint64_t last_use_seq = 0ULL;
    std::vector<PoolArenaExtent> free_extents; // ascending by off, always coalesced
};

struct LiveAllocMeta {
    uint64_t req_bytes = 0ULL;
    uint64_t alloc_bytes = 0ULL;
    uint64_t slab_id = 0ULL; // 0 == standalone unpooled device allocation
    uint64_t slab_off = 0ULL;
    uint64_t query_id = 0ULL;
    int32_t pool_class = static_cast<int32_t>(TENZZA_MEM_POOL_QUERY);
    int32_t _pad = 0;
};

struct QueryLease {
    uint64_t query_id = 0ULL;
    uint64_t soft_quota_bytes = 0ULL;
    uint64_t live_bytes = 0ULL;
    uint64_t peak_bytes = 0ULL;
};

struct RuntimeEnvConfig {
    uint64_t force_oom_bytes = 0ULL;
    uint64_t vram_limit_bytes = 0ULL;
    uint64_t pool_max_override_bytes = 0ULL;
    bool pool_disabled = false;
};

struct LeaseAccountingState {
    uint64_t total_live_bytes = 0ULL;
    uint64_t query_live_bytes = 0ULL;
    uint64_t query_peak_bytes = 0ULL;
    uint64_t scratch_arb_live_bytes = 0ULL;
    uint64_t store_arb_live_bytes = 0ULL;
    std::unordered_map<uint64_t, QueryLease> queries;
};

// ============================================================================
// Pure Environment Parsing & Alignment Helpers
// ============================================================================

inline uint64_t ParseEnvU64OrZero(const char *name) {
    if (!name) return 0ULL;
    const char *raw = std::getenv(name);
    if (!raw || raw[0] == '\0') return 0ULL;
    char *end = nullptr;
    const unsigned long long val = std::strtoull(raw, &end, 10);
    if (end == raw || !end || *end != '\0') return 0ULL;
    return static_cast<uint64_t>(val);
}

inline uint64_t MiBToBytesClamped(uint64_t mb) {
    if (mb == 0ULL) return 0ULL;
    if (mb > (std::numeric_limits<uint64_t>::max() >> 20u)) {
        return std::numeric_limits<uint64_t>::max();
    }
    return mb << 20u;
}

inline uint64_t AlignArenaBytes(uint64_t req, uint64_t align_bytes = kDefaultPoolArenaAlignBytes) {
    if (req == 0ULL || align_bytes <= 1ULL) return req;
    const uint64_t mask = align_bytes - 1ULL;
    if (req > std::numeric_limits<uint64_t>::max() - mask) return req;
    return (req + mask) & ~mask;
}

inline RuntimeEnvConfig ReadArbitratorEnvConfig() noexcept {
    RuntimeEnvConfig cfg{};
    cfg.force_oom_bytes = ParseEnvU64OrZero("TENZZA_TEST_FORCE_GPU_OOM_BYTES");
    cfg.vram_limit_bytes = MiBToBytesClamped(ParseEnvU64OrZero("TENZZA_GPU_VRAM_LIMIT_MB"));
    cfg.pool_max_override_bytes = MiBToBytesClamped(ParseEnvU64OrZero("TENZZA_POOL_MAX_MB"));
    cfg.pool_disabled =
        (ParseEnvU64OrZero("TENZZA_POOL_DISABLE") != 0ULL) || (cfg.force_oom_bytes != 0ULL);
    return cfg;
}

inline bool ExceedsHardVramLimit(uint64_t force_oom_bytes, uint64_t vram_limit_bytes,
                                 uint64_t live_bytes, uint64_t req_bytes) noexcept {
    if (force_oom_bytes > 0ULL &&
        (req_bytes >= force_oom_bytes ||
         live_bytes > std::numeric_limits<uint64_t>::max() - req_bytes ||
         (live_bytes + req_bytes) >= force_oom_bytes)) {
        return true;
    }
    if (vram_limit_bytes > 0ULL) {
        if (live_bytes > vram_limit_bytes || req_bytes > (vram_limit_bytes - live_bytes)) {
            return true;
        }
    }
    return false;
}

// ============================================================================
// Pure Extent Coalescing, Best-Fit Slab Carving & Idle Slab Eviction
// ============================================================================

inline void ArenaFreeExtentLocked(PoolArenaSlab &slab, uint64_t off, uint64_t len) {
    slab.used_bytes = (len <= slab.used_bytes) ? (slab.used_bytes - len) : 0ULL;
    size_t pos = 0u;
    while (pos < slab.free_extents.size() && slab.free_extents[pos].off < off) {
        ++pos;
    }
    const bool merge_left =
        (pos > 0u && slab.free_extents[pos - 1u].off + slab.free_extents[pos - 1u].len == off);
    const bool merge_right =
        (pos < slab.free_extents.size() && off + len == slab.free_extents[pos].off);
    if (merge_left && merge_right) {
        slab.free_extents[pos - 1u].len += len + slab.free_extents[pos].len;
        slab.free_extents.erase(slab.free_extents.begin() + static_cast<std::ptrdiff_t>(pos));
    } else if (merge_left) {
        slab.free_extents[pos - 1u].len += len;
    } else if (merge_right) {
        slab.free_extents[pos].off = off;
        slab.free_extents[pos].len += len;
    } else {
        slab.free_extents.insert(slab.free_extents.begin() + static_cast<std::ptrdiff_t>(pos),
                                 PoolArenaExtent{off, len});
    }
}

inline uint64_t ArenaIdleBytesLocked(const std::vector<PoolArenaSlab> &slabs) noexcept {
    uint64_t idle = 0ULL;
    for (const auto &slab : slabs) {
        if (slab.used_bytes == 0ULL) idle += slab.bytes;
    }
    return idle;
}

inline bool ArenaFindBestFitLocked(const std::vector<PoolArenaSlab> &slabs, uint64_t need_bytes,
                                   bool prefer_used_slab, size_t &slab_idx_out,
                                   size_t &ext_idx_out) noexcept {
    size_t best_s = slabs.size();
    size_t best_e = 0u;
    uint64_t best_len = std::numeric_limits<uint64_t>::max();
    bool best_used_slab = false;
    for (size_t s = 0u; s < slabs.size(); ++s) {
        const auto &slab = slabs[s];
        const bool is_used = (slab.used_bytes > 0ULL);
        for (size_t e = 0u; e < slab.free_extents.size(); ++e) {
            const uint64_t elen = slab.free_extents[e].len;
            if (elen < need_bytes) continue;
            bool better = false;
            if (best_s == slabs.size()) {
                better = true;
            } else if (prefer_used_slab && is_used != best_used_slab) {
                better = is_used;
            } else if (elen < best_len) {
                better = true;
            }
            if (better) {
                best_s = s;
                best_e = e;
                best_len = elen;
                best_used_slab = is_used;
            }
        }
    }
    if (best_s == slabs.size()) return false;
    slab_idx_out = best_s;
    ext_idx_out = best_e;
    return true;
}

inline uint64_t ArenaCarveExtentLocked(PoolArenaSlab &slab, size_t ext_idx, uint64_t need_bytes,
                                       uint64_t next_use_seq) {
    const uint64_t off = slab.free_extents[ext_idx].off;
    if (slab.free_extents[ext_idx].len == need_bytes) {
        slab.free_extents.erase(slab.free_extents.begin() + static_cast<std::ptrdiff_t>(ext_idx));
    } else {
        slab.free_extents[ext_idx].off += need_bytes;
        slab.free_extents[ext_idx].len -= need_bytes;
    }
    slab.used_bytes += need_bytes;
    slab.last_use_seq = next_use_seq;
    return off;
}

inline uint64_t EvictIdleSlabsLocked(std::vector<PoolArenaSlab> &slabs, uint64_t &total_slab_bytes,
                                     uint64_t target_free_bytes, std::vector<void *> &to_free) {
    uint64_t freed = 0ULL;
    while (freed < target_free_bytes) {
        size_t best_s = slabs.size();
        uint64_t best_seq = std::numeric_limits<uint64_t>::max();
        for (size_t s = 0u; s < slabs.size(); ++s) {
            const auto &slab = slabs[s];
            if (slab.used_bytes != 0ULL) continue;
            if (slab.last_use_seq < best_seq) {
                best_seq = slab.last_use_seq;
                best_s = s;
            }
        }
        if (best_s == slabs.size()) break;
        const uint64_t ev_bytes = slabs[best_s].bytes;
        to_free.push_back(static_cast<void *>(slabs[best_s].base));
        total_slab_bytes =
            (ev_bytes <= total_slab_bytes) ? (total_slab_bytes - ev_bytes) : 0ULL;
        slabs.erase(slabs.begin() + static_cast<std::ptrdiff_t>(best_s));
        freed += ev_bytes;
    }
    return freed;
}

// ============================================================================
// Pure Query Lease & Pool-Class Live/Peak Byte Accounting
// ============================================================================

inline void AddLiveLocked(LeaseAccountingState &state, uint64_t query_id, int32_t pool_class,
                          uint64_t bytes) {
    state.total_live_bytes += bytes;
    if (pool_class == static_cast<int32_t>(TENZZA_MEM_POOL_QUERY)) {
        state.query_live_bytes += bytes;
        if (state.query_live_bytes > state.query_peak_bytes) {
            state.query_peak_bytes = state.query_live_bytes;
        }
    } else if (pool_class == static_cast<int32_t>(TENZZA_MEM_POOL_SCRATCH)) {
        state.scratch_arb_live_bytes += bytes;
    } else if (pool_class == static_cast<int32_t>(TENZZA_MEM_POOL_STORE)) {
        state.store_arb_live_bytes += bytes;
    }
    if (query_id != 0ULL) {
        auto qit = state.queries.find(query_id);
        if (qit != state.queries.end()) {
            qit->second.live_bytes += bytes;
            if (qit->second.live_bytes > qit->second.peak_bytes) {
                qit->second.peak_bytes = qit->second.live_bytes;
            }
        }
    }
}

inline void SubLiveLocked(LeaseAccountingState &state, uint64_t query_id, int32_t pool_class,
                          uint64_t bytes) {
    state.total_live_bytes =
        (bytes <= state.total_live_bytes) ? (state.total_live_bytes - bytes) : 0ULL;
    if (pool_class == static_cast<int32_t>(TENZZA_MEM_POOL_QUERY)) {
        state.query_live_bytes =
            (bytes <= state.query_live_bytes) ? (state.query_live_bytes - bytes) : 0ULL;
    } else if (pool_class == static_cast<int32_t>(TENZZA_MEM_POOL_SCRATCH)) {
        state.scratch_arb_live_bytes =
            (bytes <= state.scratch_arb_live_bytes) ? (state.scratch_arb_live_bytes - bytes) : 0ULL;
    } else if (pool_class == static_cast<int32_t>(TENZZA_MEM_POOL_STORE)) {
        state.store_arb_live_bytes =
            (bytes <= state.store_arb_live_bytes) ? (state.store_arb_live_bytes - bytes) : 0ULL;
    }
    if (query_id != 0ULL) {
        auto qit = state.queries.find(query_id);
        if (qit != state.queries.end()) {
            qit->second.live_bytes =
                (bytes <= qit->second.live_bytes) ? (qit->second.live_bytes - bytes) : 0ULL;
        }
    }
}

} // namespace tenzza::common::runtime_utils
