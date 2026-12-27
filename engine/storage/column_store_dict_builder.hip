// SPDX-License-Identifier: Apache-2.0
// Streaming Lock-Free Spin-Free GPU Global Dictionary Builder (TENZZA_COL_VARCHAR_DICT).
// Pure native GPU dependency; compiles identically for NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).
#include "storage/block_fsst_sym_cache.hpp"
#include "storage/column_store_internal.hpp"

namespace tenzza::storage::internal {
namespace {

// ============================================================================
// 3b. Streaming Lock-Free Spin-Free GPU Global Dictionary Builder (TENZZA_COL_VARCHAR_DICT)
// ============================================================================
// 100% deadlock-free on CUDA warps and AMD ROCm wave32/wave64:
// Publishers allocate pool bytes & code ID, write payload + (off,len), issue __threadfence(),
// and publish with ONE atomicCAS(&table[s], 0, my_code). Readers use ACQUIRE + volatile reads.
__device__ __forceinline__ uint32_t DictInternOne(
    const uint8_t *src, uint32_t len, uint64_t h,
    uint32_t *__restrict__ table, uint32_t mask, uint32_t max_unique,
    uint8_t *__restrict__ pool, uint64_t pool_cap,
    uint32_t *__restrict__ tmp_off, uint32_t *__restrict__ tmp_len,
    uint32_t *__restrict__ next_code, uint64_t *__restrict__ pool_pos,
    uint32_t *__restrict__ retry) {
    if (len == 0u) return 0u;
    const uint32_t base = static_cast<uint32_t>(h ^ (h >> 32)) & mask;
    const volatile uint8_t *v_pool = pool;
    const volatile uint32_t *v_off = tmp_off;
    const volatile uint32_t *v_len = tmp_len;

    uint32_t my_code = 0u;
    for (uint32_t p = 0u; p < 512u; ++p) {
        const uint32_t s = (base + p) & mask;
        uint32_t cur = __hip_atomic_load(table + s, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        if (cur == 0u) {
            if (my_code == 0u) {
                const uint64_t alen = (static_cast<uint64_t>(len) + 3ULL) & ~3ULL;
                const uint64_t off = atomicAdd(reinterpret_cast<U64 *>(pool_pos), static_cast<U64>(alen));
                if (off > pool_cap || alen > pool_cap - off) {
                    atomicOr(retry, 1u);
                    return 0u;
                }
                uint8_t *dst = pool + off;
                uint32_t k = 0u;
                for (; k + 4u <= len; k += 4u) {
                    uint32_t w;
                    __builtin_memcpy(&w, src + k, 4);
                    __builtin_memcpy(dst + k, &w, 4);
                }
                for (; k < len; ++k) dst[k] = src[k];

                const uint32_t cid = atomicAdd(next_code, 1u) + 1u;
                if (cid > max_unique) {
                    atomicOr(retry, 2u);
                    return 0u;
                }
                tmp_off[cid] = static_cast<uint32_t>(off);
                tmp_len[cid] = len;
                __threadfence();
                my_code = cid;
            }
            const uint32_t prev = atomicCAS(table + s, 0u, my_code);
            if (prev == 0u) return my_code;
            cur = prev;
        }
        const uint32_t clen = v_len[cur];
        if (clen == len) {
            const uint32_t coff = v_off[cur];
            if (VolatileBytesEq4(src, v_pool + coff, len)) {
                if (my_code != 0u) {
                    tmp_len[my_code] = 0u;
                    tmp_off[my_code] = 0u;
                }
                return cur;
            }
        }
    }
    if (my_code != 0u) {
        tmp_len[my_code] = 0u;
        tmp_off[my_code] = 0u;
    }
    atomicOr(retry, 4u);
    return 0u;
}

__global__ void DictInternSegEntriesKernel(
    const uint8_t *__restrict__ dict_bytes, const uint32_t *__restrict__ dict_ends,
    const uint64_t *__restrict__ hashes, uint32_t num_entries, uint32_t empty_code,
    uint32_t *__restrict__ table, uint32_t mask, uint32_t max_unique,
    uint8_t *__restrict__ pool, uint64_t pool_cap,
    uint32_t *__restrict__ tmp_off, uint32_t *__restrict__ tmp_len,
    uint32_t *__restrict__ next_code, uint64_t *__restrict__ pool_pos,
    uint32_t *__restrict__ seg_map, uint32_t *__restrict__ retry) {
    const uint32_t e = blockIdx.x * 256u + threadIdx.x;
    if (e >= num_entries) return;
    if (e == 0u) {
        seg_map[0] = 0xFFFFFFFFu;
        return;
    }
    if (e == empty_code) {
        seg_map[e] = 0u;
        return;
    }
    const uint32_t b0 = dict_ends[e], b1 = dict_ends[e + 1u];
    const uint32_t len = b1 - b0;
    if (len == 0u) {
        seg_map[e] = 0u;
        return;
    }
    seg_map[e] = DictInternOne(dict_bytes + b0, len, hashes[e],
                               table, mask, max_unique, pool, pool_cap,
                               tmp_off, tmp_len, next_code, pool_pos, retry);
}

__global__ void DictScatterSegCodesKernel(
    const uint32_t *__restrict__ seg_codes, const uint32_t *__restrict__ seg_map,
    uint32_t num_entries, uint32_t n, uint32_t dst_start,
    uint32_t *__restrict__ row_codes, uint32_t *__restrict__ retry) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= n) return;
    const uint32_t sc = seg_codes[i];
    if (sc >= num_entries) {
        atomicOr(retry, 8u);
        return;
    }
    row_codes[dst_start + i] = seg_map[sc];
}

__global__ void DictFsstMeasureKernel(
    const uint8_t *__restrict__ cbytes, const uint32_t *__restrict__ coffs,
    const uint32_t *__restrict__ clens, const uint8_t *__restrict__ sym_len,
    uint32_t n, uint32_t *__restrict__ out_lens) {
    __shared__ tenzza::storage::BlockFsstLenCache s_len;
    s_len.LoadSingleShot(sym_len);
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i < n) {
        out_lens[i] = FsstMeasureLen(cbytes, coffs[i], clens[i], s_len.slen);
    }
}

__global__ void DictFsstDecodeKernel(
    const uint8_t *__restrict__ cbytes, const uint32_t *__restrict__ coffs,
    const uint32_t *__restrict__ clens, const uint64_t *__restrict__ sym_table,
    const uint8_t *__restrict__ sym_len, const uint32_t *__restrict__ dec_ends,
    uint32_t n, uint32_t dec_cap, uint8_t *__restrict__ out_dec,
    uint32_t *__restrict__ retry) {
    __shared__ tenzza::storage::BlockFsstSymCache s_fsst;
    s_fsst.LoadSingleShotFromPtrs(sym_table, sym_len);
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i < n) {
        const uint32_t d0 = dec_ends[i];
        const uint32_t d1 = dec_ends[i + 1u];
        if (d1 > dec_cap || d1 < d0) {
            atomicOr(retry, 16u);
            return;
        }
        FsstDecompressTo(cbytes, coffs[i], clens[i], s_fsst.sym, s_fsst.slen, out_dec, d0);
    }
}

__global__ void DictInternRowsKernel(
    const uint8_t *__restrict__ bytes, const uint32_t *__restrict__ ends,
    const uint64_t *__restrict__ hashes, const uint32_t *__restrict__ abs_row_ids,
    uint32_t n, uint64_t total_rows,
    uint32_t *__restrict__ table, uint32_t mask, uint32_t max_unique,
    uint8_t *__restrict__ pool, uint64_t pool_cap,
    uint32_t *__restrict__ tmp_off, uint32_t *__restrict__ tmp_len,
    uint32_t *__restrict__ next_code, uint64_t *__restrict__ pool_pos,
    uint32_t *__restrict__ row_codes, uint32_t *__restrict__ retry) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= n) return;
    const uint32_t rid = abs_row_ids[i];
    if (rid >= total_rows) {
        atomicOr(retry, 32u);
        return;
    }
    const uint32_t b0 = ends[i], b1 = ends[i + 1u];
    const uint32_t len = b1 - b0;
    row_codes[rid] = (len == 0u)
                         ? 0u
                         : DictInternOne(bytes + b0, len, hashes[i],
                                         table, mask, max_unique, pool, pool_cap,
                                         tmp_off, tmp_len, next_code, pool_pos, retry);
}

__global__ void DictMarkNullsKernel(
    const uint32_t *__restrict__ null_rids, uint32_t n, uint64_t total_rows,
    uint32_t *__restrict__ row_codes, uint32_t *__restrict__ retry) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= n) return;
    const uint32_t rid = null_rids[i];
    if (rid >= total_rows) {
        atomicOr(retry, 64u);
        return;
    }
    row_codes[rid] = 0xFFFFFFFFu;
}

__global__ void BuildRowLenAndStatsKernel(
    const uint32_t *__restrict__ row_codes, const uint32_t *__restrict__ dict_len,
    uint64_t total_rows, uint32_t num_unique,
    uint16_t *__restrict__ row_len, uint64_t *__restrict__ stats) {
    __shared__ uint64_t s_emp[256];
    __shared__ uint64_t s_nul[256];
    __shared__ uint64_t s_ne[256];
    __shared__ uint32_t s_ovf[256];
    uint64_t le = 0, ln = 0, lne = 0;
    uint32_t lov = 0;
    for (uint64_t i = uint64_t(blockIdx.x) * 256ULL + threadIdx.x; i < total_rows;
         i += uint64_t(gridDim.x) * 256ULL) {
        const uint32_t c = row_codes[i];
        if (c == 0u) {
            row_len[i] = 0u;
            ++le;
        } else if (c == 0xFFFFFFFFu) {
            row_len[i] = 0xFFFFu;
            ++ln;
        } else {
            const uint32_t len = (c <= num_unique) ? dict_len[c] : 0u;
            if (len >= 65534u) {
                row_len[i] = 0xFFFEu;
                lov = 1u;
            } else {
                row_len[i] = static_cast<uint16_t>(len);
            }
            ++lne;
        }
    }
    const uint32_t tx = threadIdx.x;
    s_emp[tx] = le; s_nul[tx] = ln; s_ne[tx] = lne; s_ovf[tx] = lov;
    __syncthreads();
    for (uint32_t off = 128u; off > 0u; off >>= 1u) {
        if (tx < off) {
            s_emp[tx] += s_emp[tx + off];
            s_nul[tx] += s_nul[tx + off];
            s_ne[tx]  += s_ne[tx + off];
            s_ovf[tx] |= s_ovf[tx + off];
        }
        __syncthreads();
    }
    if (tx == 0u) {
        if (s_emp[0]) atomicAdd(reinterpret_cast<U64 *>(&stats[0]), static_cast<U64>(s_emp[0]));
        if (s_nul[0]) atomicAdd(reinterpret_cast<U64 *>(&stats[1]), static_cast<U64>(s_nul[0]));
        if (s_ne[0])  atomicAdd(reinterpret_cast<U64 *>(&stats[2]), static_cast<U64>(s_ne[0]));
        if (s_ovf[0]) atomicAdd(reinterpret_cast<U64 *>(&stats[3]), static_cast<U64>(s_ovf[0]));
    }
}

__global__ void CompactSparseNeCodesKernel(
    const uint32_t *__restrict__ row_codes, uint64_t total_rows, uint32_t ne_cap,
    uint32_t *__restrict__ ne_row_ids, uint32_t *__restrict__ ne_codes,
    uint32_t *__restrict__ ne_pos) {
    __shared__ uint32_t s_scan[256];
    __shared__ uint32_t s_base;
    const uint32_t tx = threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * 256ULL;
    for (uint64_t tile = uint64_t(blockIdx.x) * 256ULL; tile < total_rows; tile += stride) {
        const uint64_t i = tile + tx;
        uint32_t c = 0u;
        uint32_t hit = 0u;
        if (i < total_rows) {
            c = row_codes[i];
            hit = (c != 0u && c != 0xFFFFFFFFu) ? 1u : 0u;
        }
        s_scan[tx] = hit;
        __syncthreads();
        for (uint32_t off = 1u; off < 256u; off <<= 1u) {
            const uint32_t add = (tx >= off) ? s_scan[tx - off] : 0u;
            __syncthreads();
            s_scan[tx] += add;
            __syncthreads();
        }
        if (tx == 255u) {
            s_base = s_scan[255u] ? atomicAdd(ne_pos, s_scan[255u]) : 0u;
        }
        __syncthreads();
        if (hit) {
            const uint32_t pos = s_base + (s_scan[tx] - 1u);
            if (pos < ne_cap) {
                ne_row_ids[pos] = static_cast<uint32_t>(i);
                ne_codes[pos] = c;
            }
        }
        __syncthreads();
    }
}

struct GpuDictBuilder {
    static constexpr uint32_t kStageBytes    = 16u << 20; // 16 MiB compressed/flat staging
    static constexpr uint32_t kStageDecBytes = 64u << 20; // 64 MiB FSST decode staging
    static constexpr uint32_t kStageRows     = 262144u;   // 256K rows per staging slice
    static constexpr uint32_t kFsstSafeCBytes = 8u << 20; // <= 8 MiB compressed => <= 64 MiB decoded

    TenzzaColKey key{};
    uint64_t total_rows = 0;

    tenzza::runtime::arena_pool::ExecSlotLease lease; // atomic/CV slot lease (cross-thread UB-free)
    std::mutex push_mu;                   // serializes concurrent parallel worker pushes
    hipStream_t stream = nullptr;

    uint32_t cap = 0;
    uint32_t max_unique = 0;
    uint64_t pool_cap = 0;

    // Permanent allocation (transferred to GpuVarcharDictCol on Finish)
    uint32_t *d_row_codes = nullptr;

    // Scratch arena pointers
    uint32_t *d_table = nullptr;
    uint8_t  *d_pool = nullptr;
    uint32_t *d_tmp_off = nullptr;
    uint32_t *d_tmp_len = nullptr;
    uint32_t *d_next_code = nullptr;
    uint64_t *d_pool_pos = nullptr;
    uint32_t *d_retry = nullptr;
    uint64_t *d_stats = nullptr;
    uint32_t *d_ne_pos = nullptr;

    uint8_t  *d_stage_in = nullptr;
    uint8_t  *d_stage_dec = nullptr;
    uint32_t *d_stage_ends = nullptr;
    uint32_t *d_stage_lens = nullptr;
    uint32_t *d_stage_coffs = nullptr;
    uint32_t *d_stage_clens = nullptr;
    uint32_t *d_stage_rids = nullptr;
    uint64_t *d_stage_hashes = nullptr;
    uint32_t *d_stage_codes = nullptr;
    uint32_t *d_stage_map = nullptr;
    uint32_t *d_scan_tmp = nullptr;
    uint64_t *d_sym_table = nullptr;
    uint8_t  *d_sym_len = nullptr;

    uint64_t host_empty_delta = 0;
    bool failed = false;

    ~GpuDictBuilder() {
        if (stream) (void)hipStreamSynchronize(stream);
        if (d_row_codes) {
            (void)hipFree(d_row_codes);
            d_row_codes = nullptr;
        }
        stream = nullptr;
        lease.Release();
    }
};

__global__ void WarmupColumnStoreDictBuilderNoopKernel() {}

} // namespace

void *DictBuilderCreate(TenzzaColKey key, uint64_t total_rows) {
    if (!total_rows || total_rows > (1ULL << 30)) return nullptr;
    int dev = -1;
    if (hipGetDevice(&dev) != hipSuccess || dev != 0) {
        if (hipSetDevice(0) != hipSuccess) return nullptr;
    }

    std::unique_ptr<GpuDictBuilder> b(new GpuDictBuilder());
    b->key = key;
    b->total_rows = total_rows;
    b->lease = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::HEAVY, 0u, 0,
                                                    /*track_thread_order=*/true);
    if (!b->lease) return nullptr;

    b->cap = (total_rows >= 25000000ULL) ? (1u << 26)
                                         : ((total_rows >= 2000000ULL) ? (1u << 24) : (1u << 21));
    b->max_unique = b->cap / 2u;

    const size_t row_codes_bytes = size_t(total_rows) * sizeof(uint32_t);
    EnsureColdUploadVramHeadroom(row_codes_bytes);
    EvictStoreForBudgetOutsideLock(row_codes_bytes);
    if (!StoreAllocWithEvict(&b->d_row_codes, row_codes_bytes)) return nullptr;

    const size_t fixed_need =
        Align256(size_t(b->cap) * sizeof(uint32_t)) +
        2u * Align256(size_t(b->max_unique + 1u) * sizeof(uint32_t)) +
        Align256(GpuDictBuilder::kStageBytes) +
        Align256(GpuDictBuilder::kStageDecBytes) +
        2u * Align256(size_t(GpuDictBuilder::kStageRows + 1u) * sizeof(uint32_t)) +
        5u * Align256(size_t(GpuDictBuilder::kStageRows) * sizeof(uint32_t)) +
        Align256(size_t(GpuDictBuilder::kStageRows) * sizeof(uint64_t)) +
        Align256(196608u * sizeof(uint32_t)) +
        Align256(256u * sizeof(uint64_t)) +
        Align256(256u * sizeof(uint8_t)) +
        8192u;

    size_t free_b = 0, total_b = 0;
    const uint64_t desired_pool = (total_rows >= 25000000ULL) ? (3900ULL << 20) : (512ULL << 20);
    uint64_t eff_headroom = 0ULL;
    bool have_headroom = false;
    if (hipMemGetInfo(&free_b, &total_b) == hipSuccess && total_b > 0) {
        eff_headroom = static_cast<uint64_t>(free_b) + tenzza_pool_idle_bytes(0);
        have_headroom = true;
    } else {
        (void)hipGetLastError();
    }
    TenzzaMemoryArbitratorStats mst{};
    if (tenzza_mem_arbitrator_stats(0, &mst) == TENZZA_PRIM_OK &&
        mst.effective_budget_bytes > 0ULL) {
        const uint64_t used_b =
            mst.store_live_bytes + mst.query_live_bytes + mst.scratch_live_bytes;
        const uint64_t arb_headroom =
            (mst.effective_budget_bytes > used_b) ? (mst.effective_budget_bytes - used_b) : 0ULL;
        eff_headroom = have_headroom ? std::min<uint64_t>(eff_headroom, arb_headroom) : arb_headroom;
        have_headroom = true;
    }
    uint64_t pool_avail = desired_pool;
    if (have_headroom) {
        const uint64_t eff_total =
            (mst.effective_budget_bytes > 0ULL && total_b > 0)
                ? std::min<uint64_t>(static_cast<uint64_t>(total_b), mst.effective_budget_bytes)
                : static_cast<uint64_t>(total_b);
        const uint64_t reserve = (eff_total >= (8ULL << 30)) ? (512ULL << 20) : (256ULL << 20);
        const uint64_t after_fixed =
            (eff_headroom > reserve + fixed_need) ? (eff_headroom - reserve - fixed_need) : (64ULL << 20);
        pool_avail = std::min<uint64_t>(after_fixed, eff_headroom / 2ULL);
    }
    // Keep pool_cap <= 3950 MiB so all 4B-aligned byte offsets fit safely in uint32_t!
    uint64_t pool_cap = std::min<uint64_t>(desired_pool, std::min<uint64_t>(3950ULL << 20, pool_avail));
    pool_cap = (pool_cap / (16ULL << 20)) * (16ULL << 20);
    if (pool_cap < (64ULL << 20)) pool_cap = 64ULL << 20;
    b->pool_cap = pool_cap;

    const size_t total_need = fixed_need + Align256(static_cast<size_t>(pool_cap));
    if (!b->lease.Ensure(total_need)) return nullptr;
    b->stream = b->lease.stream();

    BumpAlloc ba(b->lease.d_base(), b->lease.d_cap());
    b->d_table        = ba.Alloc<uint32_t>(b->cap);
    b->d_pool         = ba.Alloc<uint8_t>(static_cast<size_t>(b->pool_cap));
    b->d_tmp_off      = ba.Alloc<uint32_t>(b->max_unique + 1u);
    b->d_tmp_len      = ba.Alloc<uint32_t>(b->max_unique + 1u);
    b->d_next_code    = ba.Alloc<uint32_t>(1);
    b->d_pool_pos     = ba.Alloc<uint64_t>(1);
    b->d_retry        = ba.Alloc<uint32_t>(1);
    b->d_stats        = ba.Alloc<uint64_t>(4);
    b->d_ne_pos       = ba.Alloc<uint32_t>(1);
    b->d_stage_in     = ba.Alloc<uint8_t>(GpuDictBuilder::kStageBytes);
    b->d_stage_dec    = ba.Alloc<uint8_t>(GpuDictBuilder::kStageDecBytes);
    b->d_stage_ends   = ba.Alloc<uint32_t>(GpuDictBuilder::kStageRows + 1u);
    b->d_stage_lens   = ba.Alloc<uint32_t>(GpuDictBuilder::kStageRows + 1u);
    b->d_stage_coffs  = ba.Alloc<uint32_t>(GpuDictBuilder::kStageRows);
    b->d_stage_clens  = ba.Alloc<uint32_t>(GpuDictBuilder::kStageRows);
    b->d_stage_rids   = ba.Alloc<uint32_t>(GpuDictBuilder::kStageRows);
    b->d_stage_hashes = ba.Alloc<uint64_t>(GpuDictBuilder::kStageRows);
    b->d_stage_codes  = ba.Alloc<uint32_t>(GpuDictBuilder::kStageRows);
    b->d_stage_map    = ba.Alloc<uint32_t>(GpuDictBuilder::kStageRows);
    b->d_scan_tmp     = ba.Alloc<uint32_t>(196608u);
    b->d_sym_table    = ba.Alloc<uint64_t>(256u);
    b->d_sym_len      = ba.Alloc<uint8_t>(256u);

    if (!b->d_table || !b->d_pool || !b->d_tmp_off || !b->d_tmp_len ||
        !b->d_stage_in || !b->d_stage_dec || !b->d_sym_len)
        return nullptr;

    if (hipMemsetAsync(b->d_row_codes, 0, row_codes_bytes, b->stream) != hipSuccess ||
        hipMemsetAsync(b->d_table, 0, size_t(b->cap) * sizeof(uint32_t), b->stream) != hipSuccess ||
        hipMemsetAsync(b->d_tmp_off, 0, sizeof(uint32_t), b->stream) != hipSuccess ||
        hipMemsetAsync(b->d_tmp_len, 0, sizeof(uint32_t), b->stream) != hipSuccess ||
        hipMemsetAsync(b->d_next_code, 0, sizeof(uint32_t), b->stream) != hipSuccess ||
        hipMemsetAsync(b->d_pool_pos, 0, sizeof(uint64_t), b->stream) != hipSuccess ||
        hipMemsetAsync(b->d_retry, 0, sizeof(uint32_t), b->stream) != hipSuccess) {
        return nullptr;
    }
    b->lease.DetachThreadOwnership();
    return b.release();
}

int DictBuilderPushDictSeg(void *raw,
                                  const uint8_t *dict_bytes, uint32_t dict_nbytes,
                                  const uint32_t *dict_ends, uint32_t num_entries,
                                  const uint32_t *row_seg_codes, uint32_t seg_start_row,
                                  uint32_t seg_rows, uint32_t empty_code) {
    auto *b = static_cast<GpuDictBuilder *>(raw);
    if (!b) return -1;
    std::lock_guard<std::mutex> lk(b->push_mu);
    if (b->failed) return 1;
    if (seg_rows == 0u) return 0;
    if (num_entries == 0u || !dict_ends || !row_seg_codes ||
        uint64_t(seg_start_row) + uint64_t(seg_rows) > b->total_rows ||
        num_entries > GpuDictBuilder::kStageRows ||
        dict_nbytes > GpuDictBuilder::kStageBytes ||
        (dict_nbytes > 0u && !dict_bytes)) {
        b->failed = true;
        return 1;
    }

    if (dict_nbytes > 0u &&
        hipMemcpyAsync(b->d_stage_in, dict_bytes, dict_nbytes,
                       hipMemcpyHostToDevice, b->stream) != hipSuccess) {
        b->failed = true;
        return 1;
    }
    if (hipMemcpyAsync(b->d_stage_ends, dict_ends, size_t(num_entries + 1u) * sizeof(uint32_t),
                       hipMemcpyHostToDevice, b->stream) != hipSuccess) {
        b->failed = true;
        return 1;
    }

    const unsigned eblks = (num_entries + 255u) / 256u;
    tl_string_hash_batch_kernel<<<eblks, 256, 0, b->stream>>>(
        b->d_stage_in, b->d_stage_ends, b->d_stage_hashes,
        static_cast<int>(dict_nbytes), static_cast<int>(num_entries));
    DictInternSegEntriesKernel<<<eblks, 256, 0, b->stream>>>(
        b->d_stage_in, b->d_stage_ends, b->d_stage_hashes, num_entries, empty_code,
        b->d_table, b->cap - 1u, b->max_unique, b->d_pool, b->pool_cap,
        b->d_tmp_off, b->d_tmp_len, b->d_next_code, b->d_pool_pos,
        b->d_stage_map, b->d_retry);

    for (uint32_t off = 0u; off < seg_rows; off += GpuDictBuilder::kStageRows) {
        const uint32_t m = std::min<uint32_t>(GpuDictBuilder::kStageRows, seg_rows - off);
        if (hipMemcpyAsync(b->d_stage_codes, row_seg_codes + off, size_t(m) * sizeof(uint32_t),
                           hipMemcpyHostToDevice, b->stream) != hipSuccess) {
            b->failed = true;
            return 1;
        }
        const unsigned rblks = (m + 255u) / 256u;
        DictScatterSegCodesKernel<<<rblks, 256, 0, b->stream>>>(
            b->d_stage_codes, b->d_stage_map, num_entries, m,
            seg_start_row + off, b->d_row_codes, b->d_retry);
    }
    if (hipGetLastError() != hipSuccess) {
        b->failed = true;
        return 1;
    }
    return 0;
}

int DictBuilderPushFsstSeg(void *raw,
                                  const uint8_t *cbytes, uint32_t cbytes_len,
                                  const uint32_t *coffs, const uint32_t *clens,
                                  const uint32_t *abs_row_ids, uint32_t num_ne_rows,
                                  const uint64_t sym_table[256], const uint8_t sym_len[256]) {
    auto *b = static_cast<GpuDictBuilder *>(raw);
    if (!b) return -1;
    std::lock_guard<std::mutex> lk(b->push_mu);
    if (b->failed) return 1;
    if (num_ne_rows == 0u) return 0;
    if (!cbytes || !coffs || !clens || !abs_row_ids || !sym_table || !sym_len || !cbytes_len) {
        b->failed = true;
        return 1;
    }

    if (hipMemcpyAsync(b->d_sym_table, sym_table, 256u * sizeof(uint64_t),
                       hipMemcpyHostToDevice, b->stream) != hipSuccess ||
        hipMemcpyAsync(b->d_sym_len, sym_len, 256u * sizeof(uint8_t),
                       hipMemcpyHostToDevice, b->stream) != hipSuccess) {
        b->failed = true;
        return 1;
    }

    auto run_fsst_chunk = [&](const uint32_t *h_coffs, const uint32_t *h_clens,
                              const uint32_t *h_rids, uint32_t m) -> bool {
        if (hipMemcpyAsync(b->d_stage_coffs, h_coffs, size_t(m) * sizeof(uint32_t),
                           hipMemcpyHostToDevice, b->stream) != hipSuccess ||
            hipMemcpyAsync(b->d_stage_clens, h_clens, size_t(m) * sizeof(uint32_t),
                           hipMemcpyHostToDevice, b->stream) != hipSuccess ||
            hipMemcpyAsync(b->d_stage_rids, h_rids, size_t(m) * sizeof(uint32_t),
                           hipMemcpyHostToDevice, b->stream) != hipSuccess) {
            return false;
        }
        const unsigned blks = (m + 255u) / 256u;
        DictFsstMeasureKernel<<<blks, 256, 0, b->stream>>>(
            b->d_stage_in, b->d_stage_coffs, b->d_stage_clens, b->d_sym_len,
            m, b->d_stage_lens);
        LaunchExclusiveScanU32(b->d_stage_lens, b->d_stage_ends, b->d_scan_tmp, m, b->stream);
        DictFsstDecodeKernel<<<blks, 256, 0, b->stream>>>(
            b->d_stage_in, b->d_stage_coffs, b->d_stage_clens, b->d_sym_table, b->d_sym_len,
            b->d_stage_ends, m, GpuDictBuilder::kStageDecBytes, b->d_stage_dec, b->d_retry);
        tl_string_hash_batch_kernel<<<blks, 256, 0, b->stream>>>(
            b->d_stage_dec, b->d_stage_ends, b->d_stage_hashes,
            static_cast<int>(GpuDictBuilder::kStageDecBytes), static_cast<int>(m));
        DictInternRowsKernel<<<blks, 256, 0, b->stream>>>(
            b->d_stage_dec, b->d_stage_ends, b->d_stage_hashes, b->d_stage_rids,
            m, b->total_rows, b->d_table, b->cap - 1u, b->max_unique,
            b->d_pool, b->pool_cap, b->d_tmp_off, b->d_tmp_len,
            b->d_next_code, b->d_pool_pos, b->d_row_codes, b->d_retry);
        return hipGetLastError() == hipSuccess;
    };

    if (cbytes_len <= GpuDictBuilder::kFsstSafeCBytes) {
        if (hipMemcpyAsync(b->d_stage_in, cbytes, cbytes_len,
                           hipMemcpyHostToDevice, b->stream) != hipSuccess) {
            b->failed = true;
            return 1;
        }
        for (uint32_t off = 0u; off < num_ne_rows; off += GpuDictBuilder::kStageRows) {
            const uint32_t m = std::min<uint32_t>(GpuDictBuilder::kStageRows, num_ne_rows - off);
            if (!run_fsst_chunk(coffs + off, clens + off, abs_row_ids + off, m)) {
                b->failed = true;
                return 1;
            }
        }
    } else {
        std::vector<uint8_t> sub_cb;
        std::vector<uint32_t> sub_coffs, sub_clens, sub_rids;
        uint32_t i = 0u;
        while (i < num_ne_rows) {
            sub_cb.clear();
            sub_coffs.clear();
            sub_clens.clear();
            sub_rids.clear();
            while (i < num_ne_rows && sub_rids.size() < GpuDictBuilder::kStageRows) {
                const uint32_t cl = clens[i];
                if (cl > GpuDictBuilder::kFsstSafeCBytes) {
                    b->failed = true;
                    return 1;
                }
                if (!sub_rids.empty() && sub_cb.size() + cl > GpuDictBuilder::kFsstSafeCBytes) break;
                const uint32_t co = coffs[i];
                if (uint64_t(co) + uint64_t(cl) > uint64_t(cbytes_len)) {
                    b->failed = true;
                    return 1;
                }
                sub_coffs.push_back(static_cast<uint32_t>(sub_cb.size()));
                sub_clens.push_back(cl);
                sub_rids.push_back(abs_row_ids[i]);
                sub_cb.insert(sub_cb.end(), cbytes + co, cbytes + co + cl);
                ++i;
            }
            if (!sub_cb.empty() &&
                hipMemcpyAsync(b->d_stage_in, sub_cb.data(), sub_cb.size(),
                               hipMemcpyHostToDevice, b->stream) != hipSuccess) {
                b->failed = true;
                return 1;
            }
            if (!run_fsst_chunk(sub_coffs.data(), sub_clens.data(), sub_rids.data(),
                                static_cast<uint32_t>(sub_rids.size()))) {
                b->failed = true;
                return 1;
            }
        }
    }
    return 0;
}

int DictBuilderPushFlatRows(void *raw,
                                   const uint8_t *bytes, uint32_t nbytes,
                                   const uint32_t *ends, const uint32_t *abs_row_ids,
                                   uint32_t num_ne_rows) {
    auto *b = static_cast<GpuDictBuilder *>(raw);
    if (!b) return -1;
    std::lock_guard<std::mutex> lk(b->push_mu);
    if (b->failed) return 1;
    if (num_ne_rows == 0u) return 0;
    if (!ends || !abs_row_ids || (nbytes > 0u && !bytes)) {
        b->failed = true;
        return 1;
    }

    auto run_flat_chunk = [&](const uint8_t *h_bytes, uint32_t nb, const uint32_t *h_ends,
                              const uint32_t *h_rids, uint32_t m) -> bool {
        if (nb > 0u && hipMemcpyAsync(b->d_stage_in, h_bytes, nb,
                                      hipMemcpyHostToDevice, b->stream) != hipSuccess) {
            return false;
        }
        if (hipMemcpyAsync(b->d_stage_ends, h_ends, size_t(m + 1u) * sizeof(uint32_t),
                           hipMemcpyHostToDevice, b->stream) != hipSuccess ||
            hipMemcpyAsync(b->d_stage_rids, h_rids, size_t(m) * sizeof(uint32_t),
                           hipMemcpyHostToDevice, b->stream) != hipSuccess) {
            return false;
        }
        const unsigned blks = (m + 255u) / 256u;
        tl_string_hash_batch_kernel<<<blks, 256, 0, b->stream>>>(
            b->d_stage_in, b->d_stage_ends, b->d_stage_hashes,
            static_cast<int>(nb), static_cast<int>(m));
        DictInternRowsKernel<<<blks, 256, 0, b->stream>>>(
            b->d_stage_in, b->d_stage_ends, b->d_stage_hashes, b->d_stage_rids,
            m, b->total_rows, b->d_table, b->cap - 1u, b->max_unique,
            b->d_pool, b->pool_cap, b->d_tmp_off, b->d_tmp_len,
            b->d_next_code, b->d_pool_pos, b->d_row_codes, b->d_retry);
        return hipGetLastError() == hipSuccess;
    };

    if (num_ne_rows <= GpuDictBuilder::kStageRows && nbytes <= GpuDictBuilder::kStageBytes &&
        ends[0] == 0u) {
        if (!run_flat_chunk(bytes, nbytes, ends, abs_row_ids, num_ne_rows)) {
            b->failed = true;
            return 1;
        }
        return 0;
    }

    std::vector<uint32_t> tmp_ends;
    uint32_t off = 0u;
    while (off < num_ne_rows) {
        const uint32_t base_b = ends[off];
        uint32_t end_r = off;
        while (end_r < num_ne_rows && (end_r - off) < GpuDictBuilder::kStageRows &&
               (ends[end_r + 1u] - base_b) <= GpuDictBuilder::kStageBytes) {
            ++end_r;
        }
        if (end_r == off) {
            b->failed = true;
            return 1;
        }
        const uint32_t m = end_r - off;
        const uint32_t nb = ends[end_r] - base_b;
        tmp_ends.resize(size_t(m) + 1u);
        for (uint32_t k = 0u; k <= m; ++k) tmp_ends[k] = ends[off + k] - base_b;
        if (!run_flat_chunk(bytes + base_b, nb, tmp_ends.data(), abs_row_ids + off, m)) {
            b->failed = true;
            return 1;
        }
        off = end_r;
    }
    return 0;
}

int DictBuilderMarkNulls(void *raw,
                                const uint32_t *null_row_ids, uint32_t num_nulls,
                                uint64_t empty_rows_delta) {
    auto *b = static_cast<GpuDictBuilder *>(raw);
    if (!b) return -1;
    std::lock_guard<std::mutex> lk(b->push_mu);
    if (b->failed) return 1;
    b->host_empty_delta += empty_rows_delta;
    if (num_nulls == 0u) return 0;
    if (!null_row_ids) {
        b->failed = true;
        return 1;
    }
    for (uint32_t off = 0u; off < num_nulls; off += GpuDictBuilder::kStageRows) {
        const uint32_t m = std::min<uint32_t>(GpuDictBuilder::kStageRows, num_nulls - off);
        if (hipMemcpyAsync(b->d_stage_rids, null_row_ids + off, size_t(m) * sizeof(uint32_t),
                           hipMemcpyHostToDevice, b->stream) != hipSuccess) {
            b->failed = true;
            return 1;
        }
        const unsigned blks = (m + 255u) / 256u;
        DictMarkNullsKernel<<<blks, 256, 0, b->stream>>>(
            b->d_stage_rids, m, b->total_rows, b->d_row_codes, b->d_retry);
    }
    if (hipGetLastError() != hipSuccess) {
        b->failed = true;
        return 1;
    }
    return 0;
}

int DictBuilderFinish(void *raw) {
    auto *b = static_cast<GpuDictBuilder *>(raw);
    if (!b) return -1;
    std::lock_guard<std::mutex> lk(b->push_mu);
    if (b->failed || !b->d_row_codes) return 1;

    uint32_t h_retry = 0u;
    uint32_t h_next = 0u;
    uint64_t h_ppos = 0ULL;
    if (hipMemcpyAsync(&h_retry, b->d_retry, sizeof(uint32_t), hipMemcpyDeviceToHost, b->stream) != hipSuccess ||
        hipMemcpyAsync(&h_next, b->d_next_code, sizeof(uint32_t), hipMemcpyDeviceToHost, b->stream) != hipSuccess ||
        hipMemcpyAsync(&h_ppos, b->d_pool_pos, sizeof(uint64_t), hipMemcpyDeviceToHost, b->stream) != hipSuccess ||
        hipStreamSynchronize(b->stream) != hipSuccess) {
        return -1;
    }
    if (h_retry != 0u || h_next > b->max_unique || h_ppos > b->pool_cap) {
        return 1;
    }

    const uint32_t U = h_next;
    const uint64_t dict_nbytes = h_ppos;

    const size_t b_row_codes = size_t(b->total_rows) * sizeof(uint32_t);
    const size_t b_row_len   = size_t(b->total_rows) * sizeof(uint16_t);
    const size_t b_dbytes    = std::max<size_t>(16u, static_cast<size_t>(dict_nbytes));
    const size_t b_doff      = size_t(U + 1u) * sizeof(uint32_t);
    const size_t b_dlen      = size_t(U + 1u) * sizeof(uint32_t);
    const size_t base_vram   = b_row_codes + b_row_len + b_dbytes + b_doff + b_dlen;

    EnsureColdUploadVramHeadroom(base_vram);
    EvictStoreForBudgetOutsideLock(base_vram);

    auto col = std::make_shared<GpuVarcharDictCol>();
    if (!StoreAllocWithEvict(&col->d_row_len, b_row_len)) return 1;

    if (hipMemsetAsync(b->d_stats, 0, 4u * sizeof(uint64_t), b->stream) != hipSuccess) return -1;
    BuildRowLenAndStatsKernel<<<1024, 256, 0, b->stream>>>(
        b->d_row_codes, b->d_tmp_len, b->total_rows, U, col->d_row_len, b->d_stats);

    uint64_t h_stats[4]{};
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_stats, b->d_stats, 4u * sizeof(uint64_t), hipMemcpyDeviceToHost, b->stream) != hipSuccess ||
        hipStreamSynchronize(b->stream) != hipSuccess) {
        return -1;
    }
    const uint64_t empty_rows = h_stats[0];
    const uint64_t null_rows  = h_stats[1];
    const uint64_t ne_rows    = h_stats[2];
    const bool has_overflow   = (h_stats[3] != 0ULL);

    const bool build_sparse = (ne_rows > 0ULL && ne_rows <= b->total_rows / 4ULL);
    const size_t b_sparse   = build_sparse ? (2u * size_t(ne_rows) * sizeof(uint32_t)) : 0u;
    const size_t final_vram = base_vram + b_sparse;

    EnsureColdUploadVramHeadroom(b_dbytes + b_doff + b_dlen + b_sparse);
    EvictStoreForBudgetOutsideLock(final_vram);

    if (!StoreAllocWithEvict(&col->d_dict_bytes, b_dbytes) ||
        !StoreAllocWithEvict(&col->d_dict_off, b_doff) ||
        !StoreAllocWithEvict(&col->d_dict_len, b_dlen)) {
        return 1;
    }
    if (build_sparse) {
        const size_t b_ne = size_t(ne_rows) * sizeof(uint32_t);
        if (!StoreAllocWithEvict(&col->d_ne_row_ids, b_ne) ||
            !StoreAllocWithEvict(&col->d_ne_codes, b_ne)) {
            return 1;
        }
    }

    if (dict_nbytes > 0ULL &&
        hipMemcpyAsync(col->d_dict_bytes, b->d_pool, static_cast<size_t>(dict_nbytes),
                       hipMemcpyDeviceToDevice, b->stream) != hipSuccess) {
        return -1;
    }
    if (hipMemcpyAsync(col->d_dict_off, b->d_tmp_off, b_doff, hipMemcpyDeviceToDevice, b->stream) != hipSuccess ||
        hipMemcpyAsync(col->d_dict_len, b->d_tmp_len, b_dlen, hipMemcpyDeviceToDevice, b->stream) != hipSuccess) {
        return -1;
    }

    if (build_sparse) {
        if (hipMemsetAsync(b->d_ne_pos, 0, sizeof(uint32_t), b->stream) != hipSuccess) return -1;
        CompactSparseNeCodesKernel<<<1024, 256, 0, b->stream>>>(
            b->d_row_codes, b->total_rows, static_cast<uint32_t>(ne_rows),
            col->d_ne_row_ids, col->d_ne_codes, b->d_ne_pos);
    }

    if (hipGetLastError() != hipSuccess || hipStreamSynchronize(b->stream) != hipSuccess) {
        return -1;
    }

    // Release temporary Heavy Lane scratch immediately before publishing the finished column.
    b->stream = nullptr;
    b->lease.Release();

    col->total_rows = b->total_rows;
    col->empty_rows = empty_rows;
    col->null_rows = null_rows;
    col->num_unique = U;
    col->dict_nbytes = dict_nbytes;
    col->has_len_overflow = has_overflow;
    col->ne_rows = static_cast<uint32_t>(ne_rows);
    col->d_row_codes = b->d_row_codes;
    b->d_row_codes = nullptr; // ownership transferred cleanly!
    col->vram_bytes = final_vram;

    auto entry = std::make_shared<GpuColEntry>();
    entry->layout = TENZZA_COL_VARCHAR_DICT;
    entry->vram_bytes = final_vram;
    entry->vdict = std::move(col);
    TrimIdlePoolsIfStoreWouldEvict(entry->vram_bytes);
    Store().Insert(b->key, std::move(entry));
    MaybeDrainIdleFastPoolAfterColdUpload();
    return 0;
}

void DictBuilderDestroy(void *raw) {
    delete static_cast<GpuDictBuilder *>(raw);
}

void WarmupColumnStoreDictBuilderModule(hipStream_t stream) {
    WarmupColumnStoreDictBuilderNoopKernel<<<1, 1, 0, stream>>>();
    (void)hipGetLastError();
}

} // namespace tenzza::storage::internal
