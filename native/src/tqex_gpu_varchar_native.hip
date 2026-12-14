// SPDX-License-Identifier: Apache-2.0
// Native compressed VARCHAR column store engine (COL_VARCHAR_NATIVE_COMP):
//   - Async PinnedRingPool upload + GPU LocalDict weight histogram & FSST bitpack prefix scan
//   - Register-only FSST / LocalDict / backwards-uncompressed / flat GPU operators:
//       NativeVarcharContainsCount, NativeVarcharLenAvgTopN, NativeVarcharKeyAgg,
//       NativeVarcharCountTopN (Cascaded 2-Level L2 Blocked Bloom + LocalDict weighted),
//       NativeVarcharDistinct, NativeVarcharFilteredTopN, EnsureVarcharHashIndex
// Portable NVIDIA CUDA + AMD ROCm HIP (wave32/wave64 safe, zero LibTorch).
#include "tqex_fast_pool.hpp"
#include "tqex_gpu_column_store_internal.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <functional>
#include <thread>
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__CUDACC_RTC__)
#include <emmintrin.h>
#endif

namespace tqex_gpu_store_internal {

static_assert(tqex_tl::kVNativeEncLocalDict == TQEX_VNATIVE_SEG_LOCAL_DICT, "enc mismatch");
static_assert(tqex_tl::kVNativeEncFsst == TQEX_VNATIVE_SEG_FSST, "enc mismatch");
static_assert(tqex_tl::kVNativeEncUncompInblock == TQEX_VNATIVE_SEG_UNCOMPRESSED_INBLOCK,
              "enc mismatch");
static_assert(tqex_tl::kVNativeEncFallbackFlat == TQEX_VNATIVE_SEG_FALLBACK_FLAT, "enc mismatch");
static_assert(tqex_tl::kVNativeValidAllValid == TQEX_VALID_ALL_VALID, "valid mismatch");
static_assert(tqex_tl::kVNativeValidAllNull == TQEX_VALID_ALL_NULL, "valid mismatch");
static_assert(tqex_tl::kVNativeValidBitmask == TQEX_VALID_BITMASK, "valid mismatch");

namespace {

// ============================================================================
// 0. Shared Device Views, Reference Packing & RAII Helpers
// ============================================================================
constexpr uint32_t kVNativeMaxSegs = 1u << 20;
constexpr uint32_t kVNativeMaxLocalId = 1u << 28;
constexpr uint32_t kVNativeTileRows = 1024u;
constexpr uint32_t kVNativeUploadTileRows = 4096u;
constexpr uint32_t kVNativeMaxCands = 16384u;
constexpr uint32_t kVNativeKeyAggMaxCands = 4096u;
constexpr uint32_t kVNativeHostSmemCap = 64u;
constexpr uint32_t kVNativeHostSmemStride = 68u; // 17x4B banks: gcd(17,32)=1 => zero bank conflicts

struct VNativeDevView {
    const VarcharNativeSegDesc *d_segs = nullptr;
    const uint8_t *d_packed = nullptr;
    const uint32_t *d_idx = nullptr;
    const uint8_t *d_bytes = nullptr;
    const uint32_t *d_local_weights = nullptr;
    const uint32_t *d_fsst_coffs = nullptr;
    const uint32_t *d_fsst_clens = nullptr;
    const uint64_t *d_fsst_syms = nullptr;
    const uint8_t *d_fsst_slens = nullptr;
    const uint8_t *d_fsst_utf8_lens = nullptr;
    const uint64_t *d_fsst_has_nl = nullptr;
    const uint64_t *d_valid_bits = nullptr;
    uint32_t num_segs = 0u;
    uint32_t _pad = 0u;
};

static inline VNativeDevView MakeVNativeDevView(const GpuVarcharNativeCompCol &col) {
    VNativeDevView v{};
    v.d_segs = col.d_segs;
    v.d_packed = col.d_packed;
    v.d_idx = col.d_idx;
    v.d_bytes = col.d_bytes;
    v.d_local_weights = col.d_local_weights;
    v.d_fsst_coffs = col.d_fsst_coffs;
    v.d_fsst_clens = col.d_fsst_clens;
    v.d_fsst_syms = col.d_fsst_syms;
    v.d_fsst_slens = col.d_fsst_slens;
    v.d_fsst_utf8_lens = col.d_fsst_utf8_lens;
    v.d_fsst_has_nl = col.d_fsst_has_nl;
    v.d_valid_bits = col.d_valid_bits;
    v.num_segs = col.num_segs;
    return v;
}

static inline bool CheckVNativeRefBounds(const GpuVarcharNativeCompCol &col) {
    if (col.num_segs >= kVNativeMaxSegs) return false;
    for (const auto &s : col.h_segs) {
        if (s.row_count >= kVNativeMaxLocalId || s.num_entries >= kVNativeMaxLocalId) {
            return false;
        }
    }
    return true;
}

struct VNativeSegTile {
    uint32_t seg_idx;
    uint32_t start; // entry start (for LOCAL_DICT entry pass) or row start
    uint32_t count; // entry count or row count
    uint32_t _pad;
};

struct VNativeRefItem {
    uint32_t seg_idx;
    uint32_t local_id; // entry code for LOCAL_DICT; row_in_seg for FSST/UNCOMP/FLAT
};

__host__ __device__ __forceinline__ uint64_t PackVNativeRefTag(uint32_t seg_idx, uint32_t local_id,
                                                               uint64_t hash64) {
    const uint64_t tag16 = ((hash64 >> 48u) & 0xFFFFULL) | 1ULL;
    return (tag16 << 48u) | (static_cast<uint64_t>(seg_idx) << 28u) |
           static_cast<uint64_t>(local_id);
}

__host__ __device__ __forceinline__ uint32_t UnpackRefSeg(uint64_t packed) {
    return static_cast<uint32_t>((packed >> 28u) & 0xFFFFFULL);
}

__host__ __device__ __forceinline__ uint32_t UnpackRefLocal(uint64_t packed) {
    return static_cast<uint32_t>(packed & 0x0FFFFFFFULL);
}

__device__ __forceinline__ uint64_t MixHash64Dev(uint64_t x) {
    x ^= x >> 30u;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27u;
    x *= 0x94D049BB133111EBULL;
    return x ^ (x >> 31u);
}

// Portable Wave32 (CUDA / RDNA) + Wave64 (CDNA) device primitives (file-local).
#if defined(TQEX_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
using VNativeSubgroupMask = unsigned long long;
__device__ __forceinline__ unsigned VNativeLaneId() {
    return threadIdx.x & static_cast<unsigned>(warpSize - 1);
}
template <class T>
__device__ __forceinline__ T VNativeSubgroupShflUp(T val, unsigned delta) {
    return __shfl_up(val, delta);
}
template <class T>
__device__ __forceinline__ T VNativeSubgroupShflDown(T val, unsigned delta) {
    return __shfl_down(val, delta);
}
template <class T>
__device__ __forceinline__ T VNativeAtomicLoadRelaxed(const T *ptr) {
    return __hip_atomic_load(ptr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
#else
using VNativeSubgroupMask = unsigned int;
__device__ __forceinline__ unsigned VNativeLaneId() {
    return threadIdx.x & 31u;
}
template <class T>
__device__ __forceinline__ T VNativeSubgroupShflUp(T val, unsigned delta) {
    return __shfl_up_sync(0xFFFFFFFFu, val, delta);
}
template <class T>
__device__ __forceinline__ T VNativeSubgroupShflDown(T val, unsigned delta) {
    return __shfl_down_sync(0xFFFFFFFFu, val, delta);
}
template <class T>
__device__ __forceinline__ T VNativeAtomicLoadRelaxed(const T *ptr) {
    cuda::atomic_ref<const T, cuda::thread_scope_device> ref(*ptr);
    return ref.load(cuda::memory_order_relaxed);
}
#endif

__device__ __forceinline__ uint64_t VNativeBlockReduceSum256U64(uint64_t val) {
    __shared__ uint64_t s_wave_sums[8];
    const unsigned tx = threadIdx.x;
    const unsigned ws = static_cast<unsigned>(warpSize);
    const unsigned lane = tx & (ws - 1u);
    const unsigned wid = tx / ws;
    const unsigned nwaves = 256u / ws;
    for (unsigned off = ws >> 1; off > 0u; off >>= 1) {
        val += VNativeSubgroupShflDown(val, off);
    }
    if (lane == 0u) s_wave_sums[wid] = val;
    __syncthreads();
    uint64_t total = 0ULL;
    if (tx == 0u) {
        for (unsigned w = 0u; w < nwaves; ++w) total += s_wave_sums[w];
    }
    return total;
}

// Lightweight per-column repeat-access counter so cold (first) runs skip lazy index build
// while warm repeat runs lazily materialize hash side-indexes once.
static uint32_t BumpVNativeColAccessCount(const GpuVarcharNativeCompCol &col, uint32_t tag) {
    struct AccessEntry {
        uint64_t sig = 0ULL;
        uint32_t count = 0u;
    };
    static std::mutex mu;
    static AccessEntry ring[64];
    static uint32_t cursor = 0u;
    const uint64_t sig =
        (reinterpret_cast<uintptr_t>(&col) ^ (col.total_rows * 0x9E3779B97F4A7C15ULL) ^
         (static_cast<uint64_t>(col.vram_bytes) * 0xBF58476D1CE4E5B9ULL) ^
         (static_cast<uint64_t>(tag) << 56u)) |
        1ULL;
    std::lock_guard<std::mutex> lk(mu);
    for (auto &ent : ring) {
        if (ent.sig == sig) {
            return ent.count++;
        }
    }
    ring[cursor & 63u] = {sig, 1u};
    ++cursor;
    return 0u;
}

// Per-column weak-ptr-keyed device bitset recording which LocalDict/Flat segments contain '\n'
// in any http[s]://<host>/... path. Allows zero-tail-scan host extraction on clean segments
// while guaranteeing 100% exactness and automatic cleanup when columns are evicted.
struct VNativeSegNlEntry {
    std::weak_ptr<GpuVarcharNativeCompCol> owner;
    uint8_t *d_seg_has_nl = nullptr;
    uint32_t num_segs = 0u;
    ~VNativeSegNlEntry() {
        if (d_seg_has_nl) (void)hipFree(d_seg_has_nl);
    }
};

struct VNativeSegNlCache {
    std::mutex mu;
    std::vector<std::shared_ptr<VNativeSegNlEntry>> entries;

    static VNativeSegNlCache &Instance() {
        static VNativeSegNlCache *inst = new VNativeSegNlCache();
        return *inst;
    }

    std::shared_ptr<VNativeSegNlEntry> Find(const std::shared_ptr<GpuVarcharNativeCompCol> &col) {
        if (!col) return nullptr;
        std::vector<std::shared_ptr<VNativeSegNlEntry>> garbage;
        std::shared_ptr<VNativeSegNlEntry> found;
        {
            std::lock_guard<std::mutex> lk(mu);
            for (auto it = entries.begin(); it != entries.end();) {
                auto sp = (*it)->owner.lock();
                if (!sp) {
                    garbage.push_back(std::move(*it));
                    it = entries.erase(it);
                    continue;
                }
                if (sp.get() == col.get()) {
                    found = *it;
                    break;
                }
                ++it;
            }
        }
        garbage.clear();
        return found;
    }

    void Put(const std::shared_ptr<GpuVarcharNativeCompCol> &col,
             std::shared_ptr<VNativeSegNlEntry> ent) {
        if (!col || !ent) return;
        std::vector<std::shared_ptr<VNativeSegNlEntry>> garbage;
        {
            std::lock_guard<std::mutex> lk(mu);
            for (auto it = entries.begin(); it != entries.end();) {
                auto sp = (*it)->owner.lock();
                if (!sp || sp.get() == col.get()) {
                    garbage.push_back(std::move(*it));
                    it = entries.erase(it);
                    continue;
                }
                ++it;
            }
            entries.push_back(std::move(ent));
        }
        garbage.clear();
    }
};

// 8-byte aligned SWAR UTF-8 codepoint counter (exact match to CountUtf8Codepoints).
__device__ __forceinline__ uint32_t CountUtf8SwarDev(const uint8_t *bytes, uint32_t len) {
    uint32_t cont = 0u;
    uint32_t pos = 0u;
    while (pos < len && (reinterpret_cast<uintptr_t>(bytes + pos) & 7u) != 0u) {
        cont += ((bytes[pos] & 0xC0u) == 0x80u) ? 1u : 0u;
        ++pos;
    }
    while (pos + 8u <= len) {
        const uint64_t w = *reinterpret_cast<const uint64_t *>(bytes + pos);
        const uint64_t m = w & ~(w << 1u) & 0x8080808080808080ULL;
        cont += static_cast<uint32_t>(__popcll(static_cast<unsigned long long>(m)));
        pos += 8u;
    }
    while (pos < len) {
        cont += ((bytes[pos] & 0xC0u) == 0x80u) ? 1u : 0u;
        ++pos;
    }
    return len - cont;
}

__device__ __forceinline__ uint32_t ResolveSegForAbsRow(const VarcharNativeSegDesc *segs,
                                                        uint32_t num_segs, uint64_t abs_row,
                                                        uint32_t &row_in_seg_out) {
    uint32_t lo = 0u;
    uint32_t hi = num_segs;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        const uint64_t rs = segs[mid].row_start;
        if (abs_row < rs) {
            hi = mid;
        } else if (abs_row >= rs + static_cast<uint64_t>(segs[mid].row_count)) {
            lo = mid + 1u;
        } else {
            row_in_seg_out = static_cast<uint32_t>(abs_row - rs);
            return mid;
        }
    }
    row_in_seg_out = 0u;
    return 0xFFFFFFFFu;
}

__device__ __forceinline__ VarcharNativeRowSpan ReadVNativeRefDev(
    const VNativeDevView &v, uint32_t seg_idx, uint32_t local_id,
    const uint64_t *&sym_out, const uint8_t *&slen_out) {
    sym_out = nullptr;
    slen_out = nullptr;
    const VarcharNativeSegDesc &seg = v.d_segs[seg_idx];
    const uint8_t *seg_bytes = v.d_bytes + seg.bytes_off;
    if (seg.encoding == TQEX_VNATIVE_SEG_LOCAL_DICT) {
        return VarcharNativeReadLocalDictEntry(local_id, seg.num_entries, seg.empty_code,
                                               seg.bytes_len, v.d_idx + seg.idx_off, seg_bytes);
    }
    if (seg.encoding == TQEX_VNATIVE_SEG_FSST && seg.has_symtable) {
        const size_t fbase = static_cast<size_t>(seg.fsst_seg_id) * 256u;
        sym_out = v.d_fsst_syms + fbase;
        slen_out = v.d_fsst_slens + fbase;
    }
    const uint64_t *vwords =
        (seg.valid_kind == TQEX_VALID_BITMASK) ? (v.d_valid_bits + (seg.valid_off >> 3u)) : nullptr;
    return VarcharNativeReadBackwards(
        seg.encoding, seg.bit_width, seg.has_symtable, seg.valid_kind, seg.num_entries,
        seg.empty_code, seg.bytes_len, v.d_packed + seg.packed_off, v.d_idx + seg.idx_off,
        seg_bytes,
        (seg.encoding == TQEX_VNATIVE_SEG_FSST) ? (v.d_fsst_coffs + seg.fsst_row_off) : nullptr,
        (seg.encoding == TQEX_VNATIVE_SEG_FSST) ? (v.d_fsst_clens + seg.fsst_row_off) : nullptr,
        vwords, local_id);
}

__device__ __forceinline__ VarcharNativeRowSpan ReadVNativeRowDev(
    const VNativeDevView &v, uint32_t seg_idx, uint32_t row_in_seg,
    const uint64_t *&sym_out, const uint8_t *&slen_out) {
    sym_out = nullptr;
    slen_out = nullptr;
    const VarcharNativeSegDesc &seg = v.d_segs[seg_idx];
    if (seg.encoding == TQEX_VNATIVE_SEG_FSST && seg.has_symtable) {
        const size_t fbase = static_cast<size_t>(seg.fsst_seg_id) * 256u;
        sym_out = v.d_fsst_syms + fbase;
        slen_out = v.d_fsst_slens + fbase;
    }
    const uint64_t *vwords =
        (seg.valid_kind == TQEX_VALID_BITMASK) ? (v.d_valid_bits + (seg.valid_off >> 3u)) : nullptr;
    return VarcharNativeReadBackwards(
        seg.encoding, seg.bit_width, seg.has_symtable, seg.valid_kind, seg.num_entries,
        seg.empty_code, seg.bytes_len, v.d_packed + seg.packed_off, v.d_idx + seg.idx_off,
        v.d_bytes + seg.bytes_off,
        (seg.encoding == TQEX_VNATIVE_SEG_FSST) ? (v.d_fsst_coffs + seg.fsst_row_off) : nullptr,
        (seg.encoding == TQEX_VNATIVE_SEG_FSST) ? (v.d_fsst_clens + seg.fsst_row_off) : nullptr,
        vwords, row_in_seg);
}

__device__ __forceinline__ bool VNativeRefsEqualDev(const VNativeDevView &v, uint32_t seg_a,
                                                    uint32_t id_a, uint32_t seg_b, uint32_t id_b) {
    if (seg_a == seg_b && id_a == id_b) return true;
    const uint64_t *sym_a = nullptr;
    const uint8_t *slen_a = nullptr;
    const uint64_t *sym_b = nullptr;
    const uint8_t *slen_b = nullptr;
    const VarcharNativeRowSpan a = ReadVNativeRefDev(v, seg_a, id_a, sym_a, slen_a);
    const VarcharNativeRowSpan b = ReadVNativeRefDev(v, seg_b, id_b, sym_b, slen_b);
    if (a.is_null != b.is_null) return false;
    if (a.is_null) return true;
    if (!a.is_fsst && !b.is_fsst) {
        return a.len == b.len && (a.len == 0u || BytesEqUnaligned(a.ptr, b.ptr, a.len));
    }
    if (a.is_fsst && !b.is_fsst) {
        return FsstEqualsFlat(a.ptr, 0u, a.len, sym_a, slen_a, b.ptr, b.len);
    }
    if (!a.is_fsst && b.is_fsst) {
        return FsstEqualsFlat(b.ptr, 0u, b.len, sym_b, slen_b, a.ptr, a.len);
    }
    if (sym_a == sym_b && a.len == b.len &&
        (a.len == 0u || BytesEqUnaligned(a.ptr, b.ptr, a.len))) {
        return true;
    }
    return FsstCompareFsst(a.ptr, 0u, a.len, sym_a, slen_a, b.ptr, 0u, b.len, sym_b, slen_b) == 0;
}

__device__ __forceinline__ bool VNativeFsstEqualsRefDev(
    const VNativeDevView &v, const uint8_t *seg_a_bytes, uint32_t co_a, uint32_t cl_a,
    const uint64_t *sym_a, const uint8_t *slen_a, uint32_t seg_a, uint32_t id_a,
    uint32_t seg_b, uint32_t id_b) {
    if (seg_a == seg_b && id_a == id_b) return true;
    const uint64_t *sym_b = nullptr;
    const uint8_t *slen_b = nullptr;
    const VarcharNativeRowSpan b = ReadVNativeRefDev(v, seg_b, id_b, sym_b, slen_b);
    if (b.is_null) return false;
    if (!b.is_fsst) {
        return FsstEqualsFlat(seg_a_bytes, co_a, cl_a, sym_a, slen_a, b.ptr, b.len);
    }
    if (seg_a == seg_b && cl_a == b.len &&
        (cl_a == 0u || BytesEqUnaligned(seg_a_bytes + co_a, b.ptr, cl_a))) {
        return true;
    }
    return FsstCompareFsst(seg_a_bytes, co_a, cl_a, sym_a, slen_a, b.ptr, 0u, b.len, sym_b,
                           slen_b) == 0;
}

__device__ __forceinline__ int VNativeRefsCompareDev(const VNativeDevView &v, uint32_t seg_a,
                                                     uint32_t id_a, uint32_t seg_b,
                                                     uint32_t id_b) {
    if (seg_a == seg_b && id_a == id_b) return 0;
    const uint64_t *sym_a = nullptr;
    const uint8_t *slen_a = nullptr;
    const uint64_t *sym_b = nullptr;
    const uint8_t *slen_b = nullptr;
    const VarcharNativeRowSpan a = ReadVNativeRefDev(v, seg_a, id_a, sym_a, slen_a);
    const VarcharNativeRowSpan b = ReadVNativeRefDev(v, seg_b, id_b, sym_b, slen_b);
    return FsstCompareRow(a, sym_a, slen_a, b, sym_b, slen_b);
}

// Temporary GPU allocation RAII guard (freed strictly outside Store().mu).
struct TempGpuBuf {
    void *ptr = nullptr;
    size_t bytes = 0u;
    hipStream_t sync_stream = nullptr;
    ~TempGpuBuf() {
        if (ptr) {
            if (sync_stream) (void)hipStreamSynchronize(sync_stream);
            (void)hipFree(ptr);
            ptr = nullptr;
        }
    }
    template <class T>
    bool Alloc(size_t count, const void *protect = nullptr) {
        const size_t need = std::max<size_t>(16u, Align256(count * sizeof(T)));
        T *p = nullptr;
        if (!StoreAllocWithEvict(&p, need, protect)) return false;
        ptr = p;
        bytes = need;
        return true;
    }
    template <class T>
    T *As() const {
        return static_cast<T *>(ptr);
    }
};

struct UploadSpan {
    const void *src = nullptr;
    size_t len = 0u;
    size_t dst_off = 0u;
};

struct StagingCopyPiece {
    const uint8_t *src = nullptr;
    size_t buf_off = 0u;
    size_t len = 0u;
    size_t gap_off = 0u;
    size_t gap_len = 0u;
    size_t byte_prefix = 0u;
};

// Persistent reusable host staging thread pool (zero per-chunk std::thread spawn overhead).
// Intentionally immortal singleton so process teardown never races with detached worker threads.
class StagingCopyPool {
public:
    static StagingCopyPool &Instance() {
        static StagingCopyPool *inst = new StagingCopyPool();
        return *inst;
    }

    static unsigned ResolveThreadCount() {
        unsigned hw = std::thread::hardware_concurrency();
        if (hw == 0u) hw = 4u;
        unsigned cap = 4u;
        if (const char *env = std::getenv("TQEX_MAX_CPU_THREADS")) {
            const long v = std::strtol(env, nullptr, 10);
            if (v >= 1L && v <= 32L) cap = std::min<unsigned>(8u, static_cast<unsigned>(v));
        }
        return std::max<unsigned>(1u, std::min<unsigned>(cap, hw));
    }

    void CopyPiecesParallel(uint8_t *dst_buf, const StagingCopyPiece *pieces, size_t num_pieces,
                            size_t total_copy_bytes) {
        if (num_pieces == 0u || total_copy_bytes == 0u) return;
        const unsigned max_t = ResolveThreadCount();
        const unsigned want_t = std::min<unsigned>(
            max_t,
            static_cast<unsigned>(std::max<size_t>(1u, total_copy_bytes / (512u << 10))));
        if (want_t <= 1u) {
            CopyRange(dst_buf, pieces, num_pieces, 0u, total_copy_bytes);
            return;
        }
        std::unique_lock<std::mutex> call_lk(call_mu_, std::try_to_lock);
        if (!call_lk.owns_lock()) {
            // Another concurrent uploader is already saturating the worker pool.
            CopyRange(dst_buf, pieces, num_pieces, 0u, total_copy_bytes);
            return;
        }
        EnsureWorkers(max_t - 1u);
        const unsigned active_workers = std::min<unsigned>(want_t - 1u, num_workers_);
        const unsigned total_t = active_workers + 1u;
        if (active_workers == 0u) {
            CopyRange(dst_buf, pieces, num_pieces, 0u, total_copy_bytes);
            return;
        }

        const size_t per_t = (total_copy_bytes + total_t - 1u) / total_t;
        {
            std::lock_guard<std::mutex> lk(mu_);
            cur_dst_ = dst_buf;
            cur_pieces_ = pieces;
            cur_num_pieces_ = num_pieces;
            cur_total_bytes_ = total_copy_bytes;
            cur_per_t_ = per_t;
            cur_active_workers_ = active_workers;
            done_count_.store(0u, std::memory_order_relaxed);
            gen_atomic_.fetch_add(1ULL, std::memory_order_release);
        }
        cv_start_.notify_all();

        // Caller thread executes slice 0 [0, min(per_t, total_copy_bytes)).
        const size_t my_hi = std::min<size_t>(per_t, total_copy_bytes);
        CopyRange(dst_buf, pieces, num_pieces, 0u, my_hi);

        // Adaptive spin wait (zero futex wake latency during back-to-back 16 MiB chunks).
        for (unsigned sp = 0u; sp < 4096u; ++sp) {
            if (done_count_.load(std::memory_order_acquire) >= active_workers) return;
            CpuPause();
        }
        if (done_count_.load(std::memory_order_acquire) < active_workers) {
            std::unique_lock<std::mutex> lk(mu_);
            cv_done_.wait(lk, [&]() {
                return done_count_.load(std::memory_order_acquire) >= active_workers;
            });
        }
    }

private:
    static inline void CpuPause() {
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__CUDACC_RTC__) && defined(__SSE2__)
        _mm_pause();
#endif
    }

    static void CopyRange(uint8_t *dst_buf, const StagingCopyPiece *pieces, size_t num_pieces,
                          size_t lo, size_t hi) {
        if (lo >= hi || num_pieces == 0u) return;
        // Binary search for the first piece with byte_prefix + len > lo.
        size_t l = 0u, r = num_pieces;
        while (l < r) {
            const size_t m = l + ((r - l) >> 1u);
            if (pieces[m].byte_prefix + pieces[m].len <= lo) l = m + 1u;
            else r = m;
        }
        for (size_t idx = l; idx < num_pieces; ++idx) {
            const StagingCopyPiece &pc = pieces[idx];
            if (pc.byte_prefix >= hi) break;
            if (pc.gap_len > 0u && pc.byte_prefix >= lo && pc.byte_prefix < hi) {
                std::memset(dst_buf + pc.gap_off, 0, pc.gap_len);
            }
            const size_t seg_lo = (lo > pc.byte_prefix) ? (lo - pc.byte_prefix) : 0u;
            const size_t seg_hi =
                (hi < pc.byte_prefix + pc.len) ? (hi - pc.byte_prefix) : pc.len;
            if (seg_hi > seg_lo) {
                std::memcpy(dst_buf + pc.buf_off + seg_lo, pc.src + seg_lo, seg_hi - seg_lo);
            }
        }
    }

    void EnsureWorkers(unsigned target_workers) {
        if (workers_ready_.load(std::memory_order_acquire)) return;
        std::lock_guard<std::mutex> lk(mu_);
        if (workers_ready_.load(std::memory_order_relaxed)) return;
        num_workers_ = target_workers;
        for (unsigned w = 0u; w < num_workers_; ++w) {
            std::thread([this, w]() { WorkerLoop(w); }).detach();
        }
        workers_ready_.store(true, std::memory_order_release);
    }

    void WorkerLoop(unsigned worker_idx) {
        uint64_t seen_gen = 0ULL;
        while (true) {
            uint64_t next_gen = seen_gen;
            for (unsigned sp = 0u; sp < 4096u; ++sp) {
                next_gen = gen_atomic_.load(std::memory_order_acquire);
                if (next_gen != seen_gen) break;
                CpuPause();
            }
            uint8_t *dst = nullptr;
            const StagingCopyPiece *pieces = nullptr;
            size_t num_pieces = 0u;
            size_t total_bytes = 0u;
            size_t per_t = 0u;
            unsigned active_workers = 0u;
            if (next_gen == seen_gen) {
                std::unique_lock<std::mutex> lk(mu_);
                cv_start_.wait(lk, [&]() {
                    return gen_atomic_.load(std::memory_order_acquire) != seen_gen;
                });
                seen_gen = gen_atomic_.load(std::memory_order_relaxed);
                dst = cur_dst_;
                pieces = cur_pieces_;
                num_pieces = cur_num_pieces_;
                total_bytes = cur_total_bytes_;
                per_t = cur_per_t_;
                active_workers = cur_active_workers_;
            } else {
                seen_gen = next_gen;
                dst = cur_dst_;
                pieces = cur_pieces_;
                num_pieces = cur_num_pieces_;
                total_bytes = cur_total_bytes_;
                per_t = cur_per_t_;
                active_workers = cur_active_workers_;
            }
            if (worker_idx < active_workers) {
                const size_t slice_idx = static_cast<size_t>(worker_idx) + 1u;
                const size_t lo = std::min<size_t>(slice_idx * per_t, total_bytes);
                const size_t hi = std::min<size_t>((slice_idx + 1u) * per_t, total_bytes);
                CopyRange(dst, pieces, num_pieces, lo, hi);
                if (done_count_.fetch_add(1u, std::memory_order_acq_rel) + 1u >= active_workers) {
                    std::lock_guard<std::mutex> lk(mu_);
                    cv_done_.notify_one();
                }
            }
        }
    }

    std::mutex call_mu_;
    std::mutex mu_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    std::atomic<bool> workers_ready_{false};
    std::atomic<unsigned> done_count_{0u};
    std::atomic<uint64_t> gen_atomic_{0ULL};
    unsigned num_workers_ = 0u;
    uint8_t *cur_dst_ = nullptr;
    const StagingCopyPiece *cur_pieces_ = nullptr;
    size_t cur_num_pieces_ = 0u;
    size_t cur_total_bytes_ = 0u;
    size_t cur_per_t_ = 0u;
    unsigned cur_active_workers_ = 0u;
};

// Ping-pong 2 x 16 MiB double-buffered pinned H2D uploader holding strictly ONE PinnedSlotLease.
// Overlaps multi-threaded CPU staging into half (cur ^ 1) concurrently with PCIe DMA of half (cur).
class PinnedStreamUploader {
public:
    explicit PinnedStreamUploader(tqex_fast_pool::PinnedSlotLease &lease) : lease_(lease) {
        buf_[0] = lease_.pinned;
        buf_[1] = lease_.pinned;
        ev_[0] = lease_.event;
        ev_[1] = nullptr;
        half_bytes_ = lease_.bytes;
        if (lease_.bytes >= 131072u) {
            hipEvent_t e1 = nullptr;
            if (hipEventCreateWithFlags(&e1, hipEventDisableTiming) == hipSuccess && e1) {
                ev1_owned_ = e1;
                ev_[1] = e1;
                half_bytes_ = (lease_.bytes / 2u) & ~size_t(255u);
                buf_[1] = lease_.pinned + half_bytes_;
                double_buf_ = true;
            } else {
                (void)hipGetLastError();
            }
        }
    }

    ~PinnedStreamUploader() {
        (void)SyncAll();
        if (ev1_owned_) {
            (void)hipEventDestroy(ev1_owned_);
            ev1_owned_ = nullptr;
        }
    }

    PinnedStreamUploader(const PinnedStreamUploader &) = delete;
    PinnedStreamUploader &operator=(const PinnedStreamUploader &) = delete;

    bool BeginTarget(void *d_target) {
        if (!Flush()) return false;
        dst_base_ = static_cast<uint8_t *>(d_target);
        dst_cursor_ = 0u;
        return true;
    }

    // Uploads sorted non-overlapping spans into a single device allocation `d_target`.
    // Dispatches multi-threaded host staging into the ping-pong pinned half-buffer for large uploads
    // while strictly preserving cross-allocation DMA boundaries via BeginTarget() + Flush().
    bool UploadSpans(void *d_target, const UploadSpan *spans, size_t count, size_t total_len) {
        if (!BeginTarget(d_target)) return false;
        if (count == 0u || total_len == 0u) return true;
        if (total_len < (4ULL << 20) || !double_buf_ || half_bytes_ < (2ULL << 20)) {
            for (size_t i = 0u; i < count; ++i) {
                if (spans[i].len > 0u && !Append(spans[i].src, spans[i].len, spans[i].dst_off)) {
                    return false;
                }
            }
            return Flush();
        }

        auto &pool = StagingCopyPool::Instance();
        std::vector<StagingCopyPiece> pieces;
        pieces.reserve(256u);
        size_t s_idx = 0u;
        size_t s_pos = 0u;

        while (s_idx < count) {
            while (s_idx < count && s_pos >= spans[s_idx].len) {
                ++s_idx;
                s_pos = 0u;
            }
            if (s_idx >= count) break;
            if (!spans[s_idx].src) return false;

            const size_t chunk_dst = spans[s_idx].dst_off + s_pos;
            size_t buf_used = 0u;
            size_t copy_bytes = 0u;
            pieces.clear();

            while (s_idx < count && buf_used < half_bytes_) {
                const UploadSpan &sp = spans[s_idx];
                if (s_pos >= sp.len) {
                    ++s_idx;
                    s_pos = 0u;
                    continue;
                }
                if (!sp.src) return false;
                const size_t cur_dst = sp.dst_off + s_pos;
                const size_t expected = chunk_dst + buf_used;
                size_t gap = 0u;
                if (cur_dst != expected) {
                    if (cur_dst > expected) {
                        const size_t diff = cur_dst - expected;
                        if (diff <= 256u && buf_used + diff < half_bytes_) {
                            gap = diff;
                        } else {
                            break;
                        }
                    } else {
                        break;
                    }
                }
                const size_t gap_off = buf_used;
                buf_used += gap;
                const size_t space = half_bytes_ - buf_used;
                const size_t rem = sp.len - s_pos;
                const size_t take = std::min(rem, space);
                pieces.push_back({static_cast<const uint8_t *>(sp.src) + s_pos, buf_used, take,
                                  gap_off, gap, copy_bytes});
                buf_used += take;
                copy_bytes += take;
                s_pos += take;
                if (s_pos == sp.len) {
                    ++s_idx;
                    s_pos = 0u;
                }
            }

            if (buf_used > 0u) {
                if (!WaitCurrentHalf()) return false;
                pool.CopyPiecesParallel(buf_[cur_], pieces.data(), pieces.size(), copy_bytes);
                dst_cursor_ = chunk_dst;
                buf_used_ = buf_used;
                if (!Flush()) return false;
            }
        }
        return true;
    }

    bool Append(const void *src, size_t len, size_t dst_offset) {
        if (len == 0u) return true;
        if (!dst_base_ || !src) return false;
        const size_t expected = dst_cursor_ + buf_used_;
        if (dst_offset != expected) {
            if (dst_offset > expected) {
                const size_t gap = dst_offset - expected;
                if (gap <= 256u && buf_used_ + gap <= half_bytes_) {
                    if (buf_used_ == 0u && !WaitCurrentHalf()) return false;
                    std::memset(buf_[cur_] + buf_used_, 0, gap);
                    buf_used_ += gap;
                } else {
                    if (!Flush()) return false;
                    dst_cursor_ = dst_offset;
                }
            } else {
                if (!Flush()) return false;
                dst_cursor_ = dst_offset;
            }
        }
        const uint8_t *p = static_cast<const uint8_t *>(src);
        while (len > 0u) {
            if (buf_used_ == half_bytes_) {
                if (!Flush()) return false;
            }
            if (buf_used_ == 0u && !WaitCurrentHalf()) return false;
            const size_t space = half_bytes_ - buf_used_;
            const size_t take = std::min(len, space);
            std::memcpy(buf_[cur_] + buf_used_, p, take);
            buf_used_ += take;
            p += take;
            len -= take;
        }
        return true;
    }

    bool Flush() {
        if (buf_used_ == 0u) return true;
        if (hipMemcpyAsync(dst_base_ + dst_cursor_, buf_[cur_], buf_used_,
                           hipMemcpyHostToDevice, lease_.stream) != hipSuccess ||
            hipEventRecord(ev_[cur_], lease_.stream) != hipSuccess) {
            return false;
        }
        in_flight_[cur_] = true;
        dst_cursor_ += buf_used_;
        buf_used_ = 0u;
        if (double_buf_) {
            cur_ ^= 1u;
            return true;
        }
        return WaitCurrentHalf();
    }

    bool SyncAll() {
        bool ok = true;
        for (int i = 0; i < 2; ++i) {
            if (in_flight_[i]) {
                if (hipEventSynchronize(ev_[i]) != hipSuccess) ok = false;
                in_flight_[i] = false;
            }
        }
        return ok;
    }

    void MarkStreamSynced() {
        in_flight_[0] = false;
        in_flight_[1] = false;
    }

private:
    bool WaitCurrentHalf() {
        if (in_flight_[cur_]) {
            if (hipEventSynchronize(ev_[cur_]) != hipSuccess) return false;
            in_flight_[cur_] = false;
        }
        return true;
    }

    tqex_fast_pool::PinnedSlotLease &lease_;
    uint8_t *buf_[2]{nullptr, nullptr};
    hipEvent_t ev_[2]{nullptr, nullptr};
    hipEvent_t ev1_owned_ = nullptr;
    bool in_flight_[2]{false, false};
    bool double_buf_ = false;
    uint32_t cur_ = 0u;
    size_t half_bytes_ = 0u;
    uint8_t *dst_base_ = nullptr;
    size_t dst_cursor_ = 0u;
    size_t buf_used_ = 0u;
};

static std::shared_ptr<GpuFixedCol> ResolveFixedColOrLazy(
    ColKey key, const std::shared_ptr<GpuColEntry> &ek) {
    return ResolveFixedColView(key, ek, nullptr);
}

// ============================================================================
// 1. Upload-Time Preprocessing Kernels (LocalDict Weights, FSST Unpack/Scan, Stats)
// ============================================================================
__global__ void LocalDictWeightsAndStatsKernel(const VarcharNativeSegDesc *__restrict__ segs,
                                               const VNativeSegTile *__restrict__ tiles,
                                               uint32_t num_tiles,
                                               const uint8_t *__restrict__ d_packed,
                                               const uint32_t *__restrict__ d_idx,
                                               const uint64_t *__restrict__ d_valid_bits,
                                               uint32_t *__restrict__ d_local_weights,
                                               uint64_t *__restrict__ d_stats,
                                               uint32_t *__restrict__ d_err) {
    __shared__ uint32_t s_code[256];
    __shared__ uint32_t s_cnt[256];
    __shared__ uint64_t s_emp[256];
    __shared__ uint64_t s_nul[256];

    const uint32_t tx = threadIdx.x;
    const VNativeSegTile tile = tiles[blockIdx.x];
    const VarcharNativeSegDesc seg = segs[tile.seg_idx];

    s_code[tx] = 0xFFFFFFFFu;
    s_cnt[tx] = 0u;
    __syncthreads();

    const uint8_t *packed = d_packed + seg.packed_off;
    const uint32_t *idx_buf = d_idx + seg.idx_off;
    uint32_t *weights = d_local_weights + seg.weights_off;
    const uint64_t *vwords =
        (seg.valid_kind == TQEX_VALID_BITMASK) ? (d_valid_bits + (seg.valid_off >> 3u)) : nullptr;

    uint64_t loc_emp = 0ULL;
    uint64_t loc_nul = 0ULL;

    const uint32_t r_end = tile.start + tile.count;
    for (uint32_t r = tile.start + tx; r < r_end; r += 256u) {
        uint32_t code = 0u;
        if (!ValidityBitIsValid(seg.valid_kind, vwords, r)) {
            code = 0u;
        } else {
            code = UnpackBitpackedU32(packed, r, seg.bit_width);
            if (code >= seg.num_entries) {
                atomicOr(d_err, 1u);
                continue;
            }
        }
        if (code == 0u) {
            ++loc_nul;
        } else if (code == seg.empty_code || idx_buf[code] == idx_buf[code - 1u]) {
            ++loc_emp;
        }
        const uint32_t b = code & 255u;
        uint32_t cur = *static_cast<const volatile uint32_t *>(&s_code[b]);
        if (cur == 0xFFFFFFFFu) {
            const uint32_t old = atomicCAS(&s_code[b], 0xFFFFFFFFu, code);
            cur = (old == 0xFFFFFFFFu) ? code : old;
        }
        if (cur == code) {
            atomicAdd(&s_cnt[b], 1u);
        } else {
            atomicAdd(weights + code, 1u);
        }
    }

    __syncthreads();
    if (s_code[tx] != 0xFFFFFFFFu && s_cnt[tx] > 0u) {
        atomicAdd(weights + s_code[tx], s_cnt[tx]);
    }
    s_emp[tx] = loc_emp;
    s_nul[tx] = loc_nul;
    __syncthreads();
    for (uint32_t off = 128u; off > 0u; off >>= 1u) {
        if (tx < off) {
            s_emp[tx] += s_emp[tx + off];
            s_nul[tx] += s_nul[tx + off];
        }
        __syncthreads();
    }
    if (tx == 0u) {
        if (s_emp[0] > 0ULL) {
            atomicAdd(reinterpret_cast<U64 *>(&d_stats[0]), static_cast<U64>(s_emp[0]));
        }
        if (s_nul[0] > 0ULL) {
            atomicAdd(reinterpret_cast<U64 *>(&d_stats[1]), static_cast<U64>(s_nul[0]));
        }
    }
}

// Single-kernel GPU bitpack unpack + backwards exclusive/inclusive prefix scan for FSST segments.
// One 256-thread block per FSST segment (zero extra temp VRAM, wave32/wave64 safe).
__global__ void FsstUnpackAndScanSegsKernel(const VarcharNativeSegDesc *__restrict__ segs,
                                            const uint32_t *__restrict__ fsst_seg_indices,
                                            uint32_t num_segs_to_scan,
                                            const uint8_t *__restrict__ d_packed,
                                            const uint64_t *__restrict__ d_valid_bits,
                                            uint32_t *__restrict__ d_fsst_coffs,
                                            uint32_t *__restrict__ d_fsst_clens,
                                            uint64_t *__restrict__ d_stats,
                                            uint32_t *__restrict__ d_err) {
    __shared__ uint32_t s_scan[256];
    __shared__ uint64_t s_emp[256];
    __shared__ uint64_t s_nul[256];

    const uint32_t tx = threadIdx.x;
    if (blockIdx.x >= num_segs_to_scan) return;
    const VarcharNativeSegDesc seg = segs[fsst_seg_indices[blockIdx.x]];

    const uint8_t *packed = d_packed + seg.packed_off;
    uint32_t *coffs = d_fsst_coffs + seg.fsst_row_off;
    uint32_t *clens = d_fsst_clens + seg.fsst_row_off;
    const uint64_t *vwords =
        (seg.valid_kind == TQEX_VALID_BITMASK) ? (d_valid_bits + (seg.valid_off >> 3u)) : nullptr;

    uint32_t running_end = 0u;
    uint64_t loc_emp = 0ULL;
    uint64_t loc_nul = 0ULL;

    for (uint32_t base = 0u; base < seg.row_count; base += 256u) {
        const uint32_t r = base + tx;
        uint32_t cl = 0u;
        if (r < seg.row_count) {
            if (seg.has_symtable && seg.bit_width > 0u) {
                cl = UnpackBitpackedU32(packed, r, seg.bit_width);
            }
            const bool valid = ValidityBitIsValid(seg.valid_kind, vwords, r);
            if (!valid) {
                ++loc_nul;
            } else if (!seg.has_symtable || cl == 0u) {
                ++loc_emp;
            }
        }
        s_scan[tx] = cl;
        __syncthreads();
        for (uint32_t off = 1u; off < 256u; off <<= 1u) {
            const uint32_t add = (tx >= off) ? s_scan[tx - off] : 0u;
            __syncthreads();
            s_scan[tx] += add;
            __syncthreads();
        }
        const uint32_t incl = running_end + s_scan[tx];
        if (r < seg.row_count) {
            clens[r] = seg.has_symtable ? cl : 0u;
            if (seg.has_symtable && cl > 0u) {
                if (incl > seg.bytes_len || incl < running_end) {
                    atomicOr(d_err, 2u);
                    coffs[r] = 0u;
                } else {
                    coffs[r] = seg.bytes_len - incl;
                }
            } else {
                coffs[r] = 0u;
            }
        }
        running_end += s_scan[255u];
        __syncthreads();
    }

    s_emp[tx] = loc_emp;
    s_nul[tx] = loc_nul;
    __syncthreads();
    for (uint32_t off = 128u; off > 0u; off >>= 1u) {
        if (tx < off) {
            s_emp[tx] += s_emp[tx + off];
            s_nul[tx] += s_nul[tx + off];
        }
        __syncthreads();
    }
    if (tx == 0u) {
        if (s_emp[0] > 0ULL) {
            atomicAdd(reinterpret_cast<U64 *>(&d_stats[0]), static_cast<U64>(s_emp[0]));
        }
        if (s_nul[0] > 0ULL) {
            atomicAdd(reinterpret_cast<U64 *>(&d_stats[1]), static_cast<U64>(s_nul[0]));
        }
    }
}

// Multi-block unpack for giant (> 262,144 rows) FSST segments paired with LaunchExclusiveScanU32.
__global__ void FsstUnpackClensOnlyKernel(VarcharNativeSegDesc seg,
                                          const uint8_t *__restrict__ d_packed,
                                          const uint64_t *__restrict__ d_valid_bits,
                                          uint32_t *__restrict__ clens,
                                          uint64_t *__restrict__ d_stats) {
    __shared__ uint64_t s_emp[256];
    __shared__ uint64_t s_nul[256];
    const uint32_t tx = threadIdx.x;
    const uint8_t *packed = d_packed + seg.packed_off;
    const uint64_t *vwords =
        (seg.valid_kind == TQEX_VALID_BITMASK) ? (d_valid_bits + (seg.valid_off >> 3u)) : nullptr;
    uint64_t loc_emp = 0ULL;
    uint64_t loc_nul = 0ULL;
    const uint32_t stride = gridDim.x * 256u;
    for (uint32_t r = blockIdx.x * 256u + tx; r < seg.row_count; r += stride) {
        const uint32_t cl =
            (seg.has_symtable && seg.bit_width > 0u) ? UnpackBitpackedU32(packed, r, seg.bit_width) : 0u;
        clens[r] = cl;
        if (!ValidityBitIsValid(seg.valid_kind, vwords, r)) {
            ++loc_nul;
        } else if (cl == 0u) {
            ++loc_emp;
        }
    }
    s_emp[tx] = loc_emp;
    s_nul[tx] = loc_nul;
    __syncthreads();
    for (uint32_t off = 128u; off > 0u; off >>= 1u) {
        if (tx < off) {
            s_emp[tx] += s_emp[tx + off];
            s_nul[tx] += s_nul[tx + off];
        }
        __syncthreads();
    }
    if (tx == 0u) {
        if (s_emp[0] > 0ULL) {
            atomicAdd(reinterpret_cast<U64 *>(&d_stats[0]), static_cast<U64>(s_emp[0]));
        }
        if (s_nul[0] > 0ULL) {
            atomicAdd(reinterpret_cast<U64 *>(&d_stats[1]), static_cast<U64>(s_nul[0]));
        }
    }
}

__global__ void FsstConvertExclToBackwardsCoffsKernel(const uint32_t *__restrict__ clens,
                                                      uint32_t *__restrict__ coffs,
                                                      uint32_t row_count, uint32_t bytes_len,
                                                      uint32_t *__restrict__ d_err) {
    const uint32_t stride = gridDim.x * 256u;
    for (uint32_t r = blockIdx.x * 256u + threadIdx.x; r < row_count; r += stride) {
        const uint32_t cl = clens[r];
        if (cl == 0u) {
            coffs[r] = 0u;
        } else {
            const uint32_t incl = coffs[r] + cl;
            if (incl > bytes_len || incl < coffs[r]) {
                atomicOr(d_err, 2u);
                coffs[r] = 0u;
            } else {
                coffs[r] = bytes_len - incl;
            }
        }
    }
}

__global__ void UncompFlatStatsKernel(const VarcharNativeSegDesc *__restrict__ segs,
                                      const VNativeSegTile *__restrict__ tiles,
                                      const uint32_t *__restrict__ d_idx,
                                      const uint64_t *__restrict__ d_valid_bits,
                                      uint64_t *__restrict__ d_stats,
                                      uint32_t *__restrict__ d_err) {
    __shared__ uint64_t s_emp[256];
    __shared__ uint64_t s_nul[256];
    const uint32_t tx = threadIdx.x;
    const VNativeSegTile tile = tiles[blockIdx.x];
    const VarcharNativeSegDesc seg = segs[tile.seg_idx];
    const uint32_t *idx = d_idx + seg.idx_off;
    const uint64_t *vwords =
        (seg.valid_kind == TQEX_VALID_BITMASK) ? (d_valid_bits + (seg.valid_off >> 3u)) : nullptr;

    uint64_t loc_emp = 0ULL;
    uint64_t loc_nul = 0ULL;
    const uint32_t r_end = tile.start + tile.count;
    for (uint32_t r = tile.start + tx; r < r_end; r += 256u) {
        if (!ValidityBitIsValid(seg.valid_kind, vwords, r)) {
            ++loc_nul;
            continue;
        }
        uint32_t len = 0u;
        if (seg.encoding == TQEX_VNATIVE_SEG_UNCOMPRESSED_INBLOCK) {
            const uint32_t end_off = idx[r];
            const uint32_t prev_off = (r > 0u) ? idx[r - 1u] : 0u;
            if (end_off < prev_off || end_off > seg.bytes_len) {
                atomicOr(d_err, 4u);
                continue;
            }
            len = end_off - prev_off;
        } else {
            const uint32_t b0 = idx[r];
            const uint32_t b1 = idx[r + 1u];
            if (b1 < b0 || b1 > seg.bytes_len) {
                atomicOr(d_err, 4u);
                continue;
            }
            len = b1 - b0;
        }
        if (len == 0u) ++loc_emp;
    }

    s_emp[tx] = loc_emp;
    s_nul[tx] = loc_nul;
    __syncthreads();
    for (uint32_t off = 128u; off > 0u; off >>= 1u) {
        if (tx < off) {
            s_emp[tx] += s_emp[tx + off];
            s_nul[tx] += s_nul[tx + off];
        }
        __syncthreads();
    }
    if (tx == 0u) {
        if (s_emp[0] > 0ULL) {
            atomicAdd(reinterpret_cast<U64 *>(&d_stats[0]), static_cast<U64>(s_emp[0]));
        }
        if (s_nul[0] > 0ULL) {
            atomicAdd(reinterpret_cast<U64 *>(&d_stats[1]), static_cast<U64>(s_nul[0]));
        }
    }
}

struct DictFsstMode0Desc {
    uint32_t seg_idx;
    uint32_t raw_bytes_len;
    uint64_t raw_bytes_off;
};

struct DictFsstMode1Desc {
    uint32_t seg_idx;
    uint32_t num_entries;
    uint32_t tmp_sym_id;
    uint32_t raw_bytes_len;
    uint64_t raw_bytes_off;
    uint64_t raw_ends_off;
    uint64_t out_idx_off;
};

struct DictFsstMode2Tile {
    uint32_t seg_idx;
    uint32_t row_start;
    uint32_t row_count;
    uint32_t _pad;
    uint64_t raw_ends_off;
};

// Pass 1 for DuckDB 1.3.0 COMPRESSION_DICT_FSST mode 1 (DICT_FSST):
// Measures decompressed byte length of each unique dict entry and writes cumulative ends to d_idx.
__global__ void DictFsstMeasureAndScanKernel(const DictFsstMode1Desc *__restrict__ descs,
                                             const uint8_t *__restrict__ d_raw_bytes,
                                             const uint32_t *__restrict__ d_raw_ends,
                                             const uint8_t *__restrict__ d_tmp_slens,
                                             uint32_t *__restrict__ d_out_idx,
                                             uint32_t *__restrict__ d_out_exp_lens,
                                             uint32_t *__restrict__ d_err) {
    __shared__ uint8_t s_slen[256];
    __shared__ uint64_t s_scan[256];

    const uint32_t tx = threadIdx.x;
    const DictFsstMode1Desc m = descs[blockIdx.x];
    s_slen[tx] = (m.tmp_sym_id != 0xFFFFFFFFu)
                     ? d_tmp_slens[static_cast<size_t>(m.tmp_sym_id) * 256u + tx]
                     : 0u;
    __syncthreads();

    const uint8_t *raw_bytes = d_raw_bytes + m.raw_bytes_off;
    const uint32_t *raw_ends = d_raw_ends + m.raw_ends_off;
    uint32_t *out_idx = d_out_idx + m.out_idx_off;

    uint32_t carry = 0u;
    for (uint32_t base_i = 0u; base_i < m.num_entries; base_i += 256u) {
        const uint32_t i = base_i + tx;
        uint32_t len = 0u;
        if (i > 0u && i < m.num_entries) {
            const uint32_t c_start = raw_ends[i - 1u];
            const uint32_t c_end = raw_ends[i];
            if (c_end < c_start || c_end > m.raw_bytes_len) {
                atomicOr(d_err, 8u);
            } else if (c_end > c_start) {
                if (m.tmp_sym_id == 0xFFFFFFFFu) {
                    atomicOr(d_err, 8u);
                } else {
                    len = tqex_tl::FsstMeasureLen(raw_bytes, c_start, c_end - c_start, s_slen);
                }
            }
        }
        s_scan[tx] = static_cast<uint64_t>(len);
        __syncthreads();
        for (uint32_t off = 1u; off < 256u; off <<= 1u) {
            const uint64_t v = (tx >= off) ? (s_scan[tx] + s_scan[tx - off]) : s_scan[tx];
            __syncthreads();
            s_scan[tx] = v;
            __syncthreads();
        }
        const uint64_t end64 = static_cast<uint64_t>(carry) + s_scan[tx];
        if (i < m.num_entries) {
            if (end64 > 0xFFFFFFFFULL) {
                atomicOr(d_err, 8u);
                out_idx[i] = 0u;
            } else {
                out_idx[i] = static_cast<uint32_t>(end64);
            }
        }
        const uint64_t block_total = static_cast<uint64_t>(carry) + s_scan[255];
        if (block_total > 0xFFFFFFFFULL) {
            if (tx == 0u) atomicOr(d_err, 8u);
            carry = 0u;
        } else {
            carry = static_cast<uint32_t>(block_total);
        }
        __syncthreads();
    }
    if (tx == 0u) {
        d_out_exp_lens[blockIdx.x] = carry;
    }
}

// Pass 2 for COMPRESSION_DICT_FSST mode 1 (DICT_FSST):
// Decompresses unique dict entries directly into backwards TQEX_VNATIVE_SEG_LOCAL_DICT layout.
__global__ void DictFsstDecompressToLocalDictKernel(const VarcharNativeSegDesc *__restrict__ segs,
                                                    const DictFsstMode1Desc *__restrict__ descs,
                                                    const uint8_t *__restrict__ d_raw_bytes,
                                                    const uint32_t *__restrict__ d_raw_ends,
                                                    const uint64_t *__restrict__ d_tmp_syms,
                                                    const uint8_t *__restrict__ d_tmp_slens,
                                                    const uint32_t *__restrict__ d_idx,
                                                    uint8_t *__restrict__ d_bytes,
                                                    uint32_t *__restrict__ d_err) {
    __shared__ uint64_t s_sym[256];
    __shared__ uint8_t s_slen[256];

    const uint32_t tx = threadIdx.x;
    const DictFsstMode1Desc m = descs[blockIdx.x];
    const VarcharNativeSegDesc seg = segs[m.seg_idx];
    if (seg.bytes_len == 0u || m.num_entries <= 1u) return;

    const size_t sym_base = static_cast<size_t>(m.tmp_sym_id) * 256u;
    s_sym[tx] = (m.tmp_sym_id != 0xFFFFFFFFu) ? d_tmp_syms[sym_base + tx] : 0ULL;
    s_slen[tx] = (m.tmp_sym_id != 0xFFFFFFFFu) ? d_tmp_slens[sym_base + tx] : 0u;
    __syncthreads();

    const uint8_t *raw_bytes = d_raw_bytes + m.raw_bytes_off;
    const uint32_t *raw_ends = d_raw_ends + m.raw_ends_off;
    const uint32_t *out_idx = d_idx + seg.idx_off;
    uint8_t *dst_bytes = d_bytes + seg.bytes_off;

    for (uint32_t i = 1u + tx; i < m.num_entries; i += 256u) {
        const uint32_t exp_prev = out_idx[i - 1u];
        const uint32_t exp_end = out_idx[i];
        const uint32_t exp_len = exp_end - exp_prev;
        if (exp_len == 0u) continue;
        const uint32_t c_start = raw_ends[i - 1u];
        const uint32_t c_end = raw_ends[i];
        const uint32_t wrote = tqex_tl::FsstDecompressTo(
            raw_bytes, c_start, c_end - c_start, s_sym, s_slen, dst_bytes, seg.bytes_len - exp_end);
        if (wrote != exp_len) {
            atomicOr(d_err, 16u);
        }
    }
}

// Reverses forward plain dictionary entries (COMPRESSION_DICT_FSST mode 0) into backwards
// TQEX_VNATIVE_SEG_LOCAL_DICT layout (d_bytes + seg.bytes_off + (seg.bytes_len - idx[i])).
__global__ void ReverseForwardDictKernel(const VarcharNativeSegDesc *__restrict__ segs,
                                         const DictFsstMode0Desc *__restrict__ descs,
                                         const uint8_t *__restrict__ d_raw_bytes,
                                         const uint32_t *__restrict__ d_idx,
                                         uint8_t *__restrict__ d_bytes,
                                         uint32_t *__restrict__ d_err) {
    const uint32_t tx = threadIdx.x;
    const DictFsstMode0Desc m = descs[blockIdx.x];
    const VarcharNativeSegDesc seg = segs[m.seg_idx];
    if (seg.bytes_len == 0u || seg.num_entries <= 1u) return;

    const uint32_t *idx_buf = d_idx + seg.idx_off;
    const uint8_t *raw_bytes = d_raw_bytes + m.raw_bytes_off;
    uint8_t *dst_bytes = d_bytes + seg.bytes_off;

    for (uint32_t i = 1u + tx; i < seg.num_entries; i += 256u) {
        const uint32_t f_start = idx_buf[i - 1u];
        const uint32_t f_end = idx_buf[i];
        if (f_end < f_start || f_end > seg.bytes_len) {
            atomicOr(d_err, 32u);
            continue;
        }
        const uint32_t slen = f_end - f_start;
        const uint32_t dst_off = seg.bytes_len - f_end;
        for (uint32_t k = 0u; k < slen; ++k) {
            dst_bytes[dst_off + k] = raw_bytes[f_start + k];
        }
    }
}

// Populates per-row FSST coffs/clens and empty/null stats for COMPRESSION_DICT_FSST mode 2 (FSST_ONLY).
__global__ void DictFsstOnlyOffsetsAndStatsKernel(const VarcharNativeSegDesc *__restrict__ segs,
                                                  const DictFsstMode2Tile *__restrict__ tiles,
                                                  const uint32_t *__restrict__ d_raw_ends,
                                                  const uint64_t *__restrict__ d_valid_bits,
                                                  uint32_t *__restrict__ d_fsst_coffs,
                                                  uint32_t *__restrict__ d_fsst_clens,
                                                  uint64_t *__restrict__ d_stats,
                                                  uint32_t *__restrict__ d_err) {
    __shared__ uint64_t s_emp[256];
    __shared__ uint64_t s_nul[256];

    const uint32_t tx = threadIdx.x;
    const DictFsstMode2Tile tile = tiles[blockIdx.x];
    const VarcharNativeSegDesc seg = segs[tile.seg_idx];
    const uint32_t *raw_ends = d_raw_ends + tile.raw_ends_off;
    uint32_t *coffs = d_fsst_coffs + seg.fsst_row_off;
    uint32_t *clens = d_fsst_clens + seg.fsst_row_off;
    const uint64_t *vwords =
        (seg.valid_kind == TQEX_VALID_BITMASK) ? (d_valid_bits + (seg.valid_off >> 3u)) : nullptr;

    uint64_t loc_emp = 0ULL;
    uint64_t loc_nul = 0ULL;
    const uint32_t r_end = tile.row_start + tile.row_count;
    for (uint32_t r = tile.row_start + tx; r < r_end; r += 256u) {
        if (!ValidityBitIsValid(seg.valid_kind, vwords, r)) {
            coffs[r] = 0u;
            clens[r] = 0u;
            ++loc_nul;
            continue;
        }
        const uint32_t c_start = raw_ends[r];
        const uint32_t c_end = raw_ends[r + 1u];
        if (c_end < c_start || c_end > seg.bytes_len) {
            atomicOr(d_err, 64u);
            coffs[r] = 0u;
            clens[r] = 0u;
            continue;
        }
        const uint32_t c_len = c_end - c_start;
        coffs[r] = c_start;
        clens[r] = c_len;
        if (c_len == 0u) ++loc_emp;
    }

    s_emp[tx] = loc_emp;
    s_nul[tx] = loc_nul;
    __syncthreads();
    for (uint32_t off = 128u; off > 0u; off >>= 1u) {
        if (tx < off) {
            s_emp[tx] += s_emp[tx + off];
            s_nul[tx] += s_nul[tx + off];
        }
        __syncthreads();
    }
    if (tx == 0u) {
        if (s_emp[0] > 0ULL) {
            atomicAdd(reinterpret_cast<U64 *>(&d_stats[0]), static_cast<U64>(s_emp[0]));
        }
        if (s_nul[0] > 0ULL) {
            atomicAdd(reinterpret_cast<U64 *>(&d_stats[1]), static_cast<U64>(s_nul[0]));
        }
    }
}

// ============================================================================
// 2. Shared Ref Materialization Kernels (for winning Top-K / MIN / Top-N strings)
// ============================================================================
__global__ void MeasureVNativeRefsKernel(VNativeDevView v,
                                         const VNativeRefItem *__restrict__ refs,
                                         uint32_t n,
                                         uint32_t *__restrict__ out_lens,
                                         uint8_t *__restrict__ out_nulls) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= n) return;
    const uint64_t *sym = nullptr;
    const uint8_t *slen = nullptr;
    const VarcharNativeRowSpan sp = ReadVNativeRefDev(v, refs[i].seg_idx, refs[i].local_id, sym, slen);
    out_nulls[i] = sp.is_null;
    if (sp.is_null) {
        out_lens[i] = 0u;
    } else if (sp.is_fsst) {
        out_lens[i] = FsstMeasureLen(sp.ptr, 0u, sp.len, slen);
    } else {
        out_lens[i] = sp.len;
    }
}

__global__ void MaterializeVNativeRefsKernel(VNativeDevView v,
                                             const VNativeRefItem *__restrict__ refs,
                                             const uint32_t *__restrict__ offs,
                                             uint32_t n,
                                             uint8_t *__restrict__ out_bytes) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= n) return;
    const uint64_t *sym = nullptr;
    const uint8_t *slen = nullptr;
    const VarcharNativeRowSpan sp = ReadVNativeRefDev(v, refs[i].seg_idx, refs[i].local_id, sym, slen);
    if (sp.is_null || sp.len == 0u) return;
    const uint32_t dst_off = offs[i];
    if (sp.is_fsst) {
        FsstDecompressTo(sp.ptr, 0u, sp.len, sym, slen, out_bytes, dst_off);
    } else {
        uint8_t *dst = out_bytes + dst_off;
        for (uint32_t k = 0u; k < sp.len; ++k) dst[k] = sp.ptr[k];
    }
}

// Fetches exact decoded strings for `refs` using caller-held scratch memory (zero extra hipMalloc).
static bool FetchVNativeRefsToHost(const GpuVarcharNativeCompCol &col,
                                   const std::vector<VNativeRefItem> &refs,
                                   hipStream_t stream, uint8_t *scratch_base, size_t scratch_cap,
                                   std::vector<std::vector<uint8_t>> &out_strs,
                                   std::vector<uint8_t> &out_nulls) {
    const uint32_t n = static_cast<uint32_t>(refs.size());
    out_strs.assign(n, {});
    out_nulls.assign(n, 0u);
    if (n == 0u) return true;

    const VNativeDevView view = MakeVNativeDevView(col);
    BumpAlloc ba(scratch_base, scratch_cap);
    VNativeRefItem *d_refs = ba.Alloc<VNativeRefItem>(n);
    uint32_t *d_lens = ba.Alloc<uint32_t>(n);
    uint8_t *d_nulls = ba.Alloc<uint8_t>(n);
    uint32_t *d_offs = ba.Alloc<uint32_t>(n);
    if (!d_refs || !d_lens || !d_nulls || !d_offs) return false;

    if (hipMemcpyAsync(d_refs, refs.data(), size_t(n) * sizeof(VNativeRefItem),
                       hipMemcpyHostToDevice, stream) != hipSuccess) {
        return false;
    }
    const unsigned blks = (n + 255u) / 256u;
    MeasureVNativeRefsKernel<<<blks, 256, 0, stream>>>(view, d_refs, n, d_lens, d_nulls);

    std::vector<uint32_t> h_lens(n, 0u);
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_lens.data(), d_lens, size_t(n) * sizeof(uint32_t),
                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipMemcpyAsync(out_nulls.data(), d_nulls, size_t(n),
                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return false;
    }

    const size_t rem_cap = static_cast<size_t>(ba.end - ba.cur);
    uint8_t *d_out = ba.cur;
    if (rem_cap < 4096u) return false;

    // Chunk materialization if total decoded bytes exceed remaining scratch.
    uint32_t pos = 0u;
    std::vector<uint32_t> chunk_offs;
    std::vector<uint8_t> h_buf;
    while (pos < n) {
        uint32_t end = pos;
        size_t chunk_bytes = 0u;
        chunk_offs.clear();
        while (end < n) {
            const uint32_t len = out_nulls[end] ? 0u : h_lens[end];
            if (len > rem_cap) return false;
            if (end > pos && chunk_bytes + len > rem_cap) break;
            chunk_offs.push_back(static_cast<uint32_t>(chunk_bytes));
            chunk_bytes += len;
            ++end;
        }
        const uint32_t m = end - pos;
        if (chunk_bytes > 0u) {
            if (hipMemcpyAsync(d_offs, chunk_offs.data(), size_t(m) * sizeof(uint32_t),
                               hipMemcpyHostToDevice, stream) != hipSuccess) {
                return false;
            }
            const unsigned mblks = (m + 255u) / 256u;
            MaterializeVNativeRefsKernel<<<mblks, 256, 0, stream>>>(view, d_refs + pos, d_offs, m,
                                                                    d_out);
            h_buf.resize(chunk_bytes);
            if (hipGetLastError() != hipSuccess ||
                hipMemcpyAsync(h_buf.data(), d_out, chunk_bytes, hipMemcpyDeviceToHost, stream) !=
                    hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                return false;
            }
            for (uint32_t k = 0u; k < m; ++k) {
                const uint32_t len = out_nulls[pos + k] ? 0u : h_lens[pos + k];
                if (len > 0u) {
                    const uint32_t o = chunk_offs[k];
                    out_strs[pos + k].assign(h_buf.data() + o, h_buf.data() + o + len);
                }
            }
        }
        pos = end;
    }
    return true;
}

// Builds encoding-grouped segment work tiles cleanly on host.
static void BuildSegmentWorkTiles(const GpuVarcharNativeCompCol &col,
                                  uint32_t row_tile_size,
                                  std::vector<VNativeSegTile> &dict_entry_tiles,
                                  std::vector<VNativeSegTile> &fsst_tiles,
                                  std::vector<VNativeSegTile> &flat_tiles) {
    dict_entry_tiles.clear();
    fsst_tiles.clear();
    flat_tiles.clear();
    for (uint32_t s = 0u; s < col.num_segs; ++s) {
        const auto &seg = col.h_segs[s];
        if (seg.encoding == TQEX_VNATIVE_SEG_LOCAL_DICT) {
            // Entries [1 .. seg.num_entries - 1]; code 0 is SQL NULL.
            if (seg.num_entries > 1u) {
                const uint32_t n_ent = seg.num_entries - 1u;
                for (uint32_t off = 0u; off < n_ent; off += row_tile_size) {
                    const uint32_t cnt = std::min(row_tile_size, n_ent - off);
                    dict_entry_tiles.push_back({s, 1u + off, cnt, 0u});
                }
            }
        } else if (seg.encoding == TQEX_VNATIVE_SEG_FSST) {
            for (uint32_t off = 0u; off < seg.row_count; off += row_tile_size) {
                const uint32_t cnt = std::min(row_tile_size, seg.row_count - off);
                fsst_tiles.push_back({s, off, cnt, 0u});
            }
        } else {
            for (uint32_t off = 0u; off < seg.row_count; off += row_tile_size) {
                const uint32_t cnt = std::min(row_tile_size, seg.row_count - off);
                flat_tiles.push_back({s, off, cnt, 0u});
            }
        }
    }
}

static void BuildAllRowTiles(const GpuVarcharNativeCompCol &col, uint32_t row_tile_size,
                             std::vector<VNativeSegTile> &dict_row_tiles,
                             std::vector<VNativeSegTile> &fsst_tiles,
                             std::vector<VNativeSegTile> &flat_tiles) {
    dict_row_tiles.clear();
    fsst_tiles.clear();
    flat_tiles.clear();
    for (uint32_t s = 0u; s < col.num_segs; ++s) {
        const auto &seg = col.h_segs[s];
        auto &dst = (seg.encoding == TQEX_VNATIVE_SEG_LOCAL_DICT)
                        ? dict_row_tiles
                        : ((seg.encoding == TQEX_VNATIVE_SEG_FSST) ? fsst_tiles : flat_tiles);
        for (uint32_t off = 0u; off < seg.row_count; off += row_tile_size) {
            const uint32_t cnt = std::min(row_tile_size, seg.row_count - off);
            dst.push_back({s, off, cnt, 0u});
        }
    }
}

// ============================================================================
// 3. NativeVarcharContainsCount Kernels (Coalesced uint4 SMEM SWAR Dict/Flat + Staged Fast16 FSST)
// ============================================================================
constexpr uint32_t kContainsSwarTileEntries = 4096u;
constexpr uint32_t kContainsSwarChunkBytes = 4096u;
constexpr uint32_t kContainsSwarSmemBytes = 4192u; // 4096 + 64 overlap + 32 alignment pad

__device__ __forceinline__ uint64_t LoadU64UnalignedDev(const uint8_t *p) {
    uint64_t w = 0ULL;
    __builtin_memcpy(&w, p, 8u);
    return w;
}

// Exact cross-lane-independent SWAR zero-byte detector:
// bit 7 of byte lane i is 1 iff byte lane i == 0x00 (zero cross-lane carry/borrow).
__device__ __forceinline__ uint64_t SwarEqZeroMaskDev(uint64_t x) {
    return ~(((x & 0x7F7F7F7F7F7F7F7FULL) + 0x7F7F7F7F7F7F7F7FULL) | x | 0x7F7F7F7F7F7F7F7FULL);
}

__device__ __forceinline__ uint8_t AsciiLowerDev(uint8_t c) {
    return (c >= 'A' && c <= 'Z') ? static_cast<uint8_t>(c + ('a' - 'A')) : c;
}

template <bool CaseInsensitive, bool IsLocalDict>
__device__ __forceinline__ void ScanContiguousPoolSwarTile(
    const uint8_t *__restrict__ seg_bytes, uint32_t seg_bytes_len,
    const uint32_t *__restrict__ idx_buf, int32_t encoding,
    uint32_t empty_code, uint32_t tile_start, uint32_t tile_count,
    const uint8_t *__restrict__ s_pat, uint32_t m,
    uint8_t *__restrict__ s_chunk, uint32_t *__restrict__ s_matched) {
    const uint32_t tx = threadIdx.x;
    if (tile_count == 0u || m == 0u || seg_bytes_len == 0u) return;

    const uint32_t e_end = tile_start + tile_count;
    const bool is_backwards = (IsLocalDict || encoding == TQEX_VNATIVE_SEG_UNCOMPRESSED_INBLOCK);
    uint32_t pool_lo = 0u;
    uint32_t pool_hi = 0u;
    if (is_backwards) {
        const uint32_t end_hi = idx_buf[e_end - 1u];
        const uint32_t end_lo = (tile_start > 0u) ? idx_buf[tile_start - 1u] : 0u;
        if (end_hi > seg_bytes_len || end_lo > end_hi) return;
        pool_lo = seg_bytes_len - end_hi;
        pool_hi = seg_bytes_len - end_lo;
    } else {
        const uint32_t b0 = idx_buf[tile_start];
        const uint32_t b1 = idx_buf[e_end];
        if (b1 > seg_bytes_len || b0 > b1) return;
        pool_lo = b0;
        pool_hi = b1;
    }
    if (pool_hi <= pool_lo || (pool_hi - pool_lo) < m) return;

    const uint8_t b0 = CaseInsensitive ? AsciiLowerDev(s_pat[0]) : s_pat[0];
    const uint8_t bL = CaseInsensitive ? AsciiLowerDev(s_pat[m - 1u]) : s_pat[m - 1u];
    const bool b0_alpha = CaseInsensitive && (b0 >= 'a' && b0 <= 'z');
    const bool bL_alpha = CaseInsensitive && (bL >= 'a' && bL <= 'z');
    const uint64_t splat0 = static_cast<uint64_t>(b0) * 0x0101010101010101ULL;
    const uint64_t splatL = static_cast<uint64_t>(bL) * 0x0101010101010101ULL;
    const uint64_t mask_case0 = b0_alpha ? 0x2020202020202020ULL : 0ULL;
    const uint64_t mask_caseL = bL_alpha ? 0x2020202020202020ULL : 0ULL;

    for (uint32_t base = pool_lo; base < pool_hi; base += kContainsSwarChunkBytes) {
        const uint32_t rem_pool = pool_hi - base;
        if (rem_pool < m) break;
        const uint32_t chunk_len =
            (rem_pool < kContainsSwarChunkBytes) ? rem_pool : kContainsSwarChunkBytes;
        const uint32_t max_load = kContainsSwarChunkBytes + m - 1u;
        const uint32_t load_len = (rem_pool < max_load) ? rem_pool : max_load;

        const uint32_t aligned_base = base & ~15u;
        const uint32_t pad = base - aligned_base;
        const uint32_t want_end = base + load_len;
        const uint32_t span_bytes = want_end - aligned_base;
        const uint32_t n_vec = span_bytes >> 4u;

        const uint4 *src_v = reinterpret_cast<const uint4 *>(seg_bytes + aligned_base);
        uint4 *dst_v = reinterpret_cast<uint4 *>(s_chunk);
        for (uint32_t vi = tx; vi < n_vec; vi += 256u) {
            dst_v[vi] = src_v[vi];
        }
        const uint32_t tail_off = n_vec << 4u;
        if (tail_off + tx < span_bytes) {
            s_chunk[tail_off + tx] = seg_bytes[aligned_base + tail_off + tx];
        }
        __syncthreads();

        const uint8_t *cbuf = s_chunk + pad;
        const uint32_t base_off = tx << 4u;
        if (base_off < chunk_len && base_off + m <= load_len) {
#pragma unroll
            for (uint32_t q = 0u; q < 2u; ++q) {
                const uint32_t off = base_off + (q << 3u);
                if (off >= chunk_len || off + m > load_len) break;
                const uint64_t w0 = LoadU64UnalignedDev(cbuf + off) | mask_case0;
                const uint64_t wL = LoadU64UnalignedDev(cbuf + off + (m - 1u)) | mask_caseL;
                const uint64_t m0 = SwarEqZeroMaskDev(w0 ^ splat0);
                const uint64_t mL = SwarEqZeroMaskDev(wL ^ splatL);
                uint64_t hits = m0 & mL;
                while (hits != 0ULL) {
                    const uint32_t bit =
                        static_cast<uint32_t>(__ffsll(static_cast<long long>(hits)) - 1);
                    hits &= (hits - 1ULL);
                    const uint32_t p_local = off + (bit >> 3u);
                    if (p_local >= chunk_len || p_local + m > load_len) continue;
                    bool ok = true;
                    for (uint32_t k = 1u; k + 1u < m; ++k) {
                        const uint8_t ch =
                            CaseInsensitive ? AsciiLowerDev(cbuf[p_local + k]) : cbuf[p_local + k];
                        if (ch != s_pat[k]) {
                            ok = false;
                            break;
                        }
                    }
                    if (!ok) continue;

                    const uint32_t gpos = base + p_local;
                    if (is_backwards) {
                        const uint32_t rev = seg_bytes_len - gpos;
                        uint32_t lo = tile_start;
                        uint32_t hi = e_end;
                        while (lo < hi) {
                            const uint32_t mid = lo + ((hi - lo) >> 1u);
                            if (idx_buf[mid] < rev) lo = mid + 1u;
                            else hi = mid;
                        }
                        if (lo < e_end && (!IsLocalDict || lo != empty_code)) {
                            const uint32_t prev_off = (lo > 0u) ? idx_buf[lo - 1u] : 0u;
                            if (idx_buf[lo] >= rev && rev >= prev_off + m) {
                                const uint32_t rel = lo - tile_start;
                                atomicOr(&s_matched[rel >> 5u], 1u << (rel & 31u));
                            }
                        }
                    } else {
                        uint32_t lo = tile_start;
                        uint32_t hi = e_end;
                        while (lo < hi) {
                            const uint32_t mid = lo + ((hi - lo) >> 1u);
                            if (idx_buf[mid + 1u] <= gpos) lo = mid + 1u;
                            else hi = mid;
                        }
                        if (lo < e_end && idx_buf[lo] <= gpos && gpos + m <= idx_buf[lo + 1u]) {
                            const uint32_t rel = lo - tile_start;
                            atomicOr(&s_matched[rel >> 5u], 1u << (rel & 31u));
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

template <bool CaseInsensitive>
__launch_bounds__(256)
__global__ void NativeDictContainsCountKernel(VNativeDevView v,
                                              const VNativeSegTile *__restrict__ tiles,
                                              const uint8_t *__restrict__ d_pat,
                                              const uint8_t *__restrict__ d_shift256,
                                              const uint64_t *__restrict__ d_char_mask,
                                              int pat_len, int negate,
                                              uint64_t *__restrict__ out_count) {
    (void)d_shift256;
    (void)d_char_mask;
    alignas(16) __shared__ uint8_t s_chunk[kContainsSwarSmemBytes];
    __shared__ uint32_t s_matched[kContainsSwarTileEntries / 32u];
    __shared__ uint8_t s_pat[64];

    const uint32_t tx = threadIdx.x;
    if (tx < 64u) {
        const uint8_t c = d_pat[tx];
        s_pat[tx] = CaseInsensitive ? AsciiLowerDev(c) : c;
    }
    if (tx < (kContainsSwarTileEntries / 32u)) s_matched[tx] = 0u;
    __syncthreads();

    const VNativeSegTile tile = tiles[blockIdx.x];
    const VarcharNativeSegDesc seg = v.d_segs[tile.seg_idx];
    const uint32_t *idx_buf = v.d_idx + seg.idx_off;
    const uint8_t *seg_bytes = v.d_bytes + seg.bytes_off;
    const uint32_t *weights = v.d_local_weights + seg.weights_off;

    ScanContiguousPoolSwarTile<CaseInsensitive, true>(
        seg_bytes, seg.bytes_len, idx_buf, seg.encoding, seg.empty_code, tile.start, tile.count,
        s_pat, static_cast<uint32_t>(pat_len), s_chunk, s_matched);

    uint64_t acc = 0ULL;
    for (uint32_t off = tx; off < tile.count; off += 256u) {
        const uint32_t e = tile.start + off;
        const uint32_t wt = weights[e];
        if (wt == 0u) continue;
        const uint32_t hit = (s_matched[off >> 5u] >> (off & 31u)) & 1u;
        if (negate ? (hit == 0u) : (hit != 0u)) {
            acc += static_cast<uint64_t>(wt);
        }
    }

    const uint64_t blk = VNativeBlockReduceSum256U64(acc);
    if (tx == 0u && blk > 0ULL) {
        atomicAdd(reinterpret_cast<U64 *>(out_count), static_cast<U64>(blk));
    }
}

// Fast compressed-domain FSST Shift-And for pat_len <= 16:
// - Compact 3.25 KB SMEM (100% occupancy, zero per-wave barriers)
// - Aligned 4-byte global loads + 256B s_fast[c] skips 4 compressed bytes/step whenever state == 0
__launch_bounds__(256)
__global__ void NativeFsstContainsCountFast16Kernel(VNativeDevView v,
                                                    const VNativeSegTile *__restrict__ tiles,
                                                    const uint64_t *__restrict__ d_char_mask,
                                                    int pat_len, int negate,
                                                    uint64_t *__restrict__ out_count) {
    __shared__ uint64_t s_packed[256];  // 2 KB
    __shared__ uint32_t s_cmask32[256]; // 1 KB
    __shared__ uint8_t s_fast[256];     // 256 B: 0 iff c != 255 && B == 0 && self == 0

    const uint32_t tx = threadIdx.x;
    const VNativeSegTile tile = tiles[blockIdx.x];
    const VarcharNativeSegDesc seg = v.d_segs[tile.seg_idx];

    s_cmask32[tx] = static_cast<uint32_t>(d_char_mask[tx] & 0xFFFFULL);
    if (seg.has_symtable) {
        const size_t fbase = static_cast<size_t>(seg.fsst_seg_id) * 256u;
        const uint64_t sw = v.d_fsst_syms[fbase + tx];
        const uint8_t sl = v.d_fsst_slens[fbase + tx];
        if (sl == 0u) {
            s_packed[tx] = static_cast<uint64_t>(0xFFFFu) << 16u;
            s_fast[tx] = (tx == 255u) ? 1u : 0u;
        } else {
            uint64_t A = 0ULL, B = 0ULL, H = 0ULL;
            uint32_t sh = 0u;
            FsstBuildShiftAndSymEntry(sw, static_cast<uint32_t>(sl), d_char_mask, pat_len, A, B, H,
                                      sh);
            s_packed[tx] = (B & 0xFFFFULL) | ((A & 0xFFFFULL) << 16u) | ((H & 0xFFFFULL) << 32u) |
                           ((static_cast<uint64_t>(sl) & 0xFULL) << 48u) |
                           (sh ? (1ULL << 52u) : 0ULL);
            s_fast[tx] = (tx == 255u || sh != 0u || (B & 0xFFFFULL) != 0ULL) ? 1u : 0u;
        }
    }
    __syncthreads();

    const uint8_t *seg_bytes = v.d_bytes + seg.bytes_off;
    const uint32_t *coffs = v.d_fsst_coffs + seg.fsst_row_off;
    const uint32_t *clens = v.d_fsst_clens + seg.fsst_row_off;
    const uint64_t *vwords =
        (seg.valid_kind == TQEX_VALID_BITMASK) ? (v.d_valid_bits + (seg.valid_off >> 3u)) : nullptr;
    const uint32_t accept = 1u << static_cast<uint32_t>(pat_len - 1);

    uint64_t acc = 0ULL;
    const uint32_t r_end = tile.start + tile.count;
    for (uint32_t r = tile.start + tx; r < r_end; r += 256u) {
        if (!ValidityBitIsValid(seg.valid_kind, vwords, r)) continue;
        uint32_t hit = 0u;
        if (seg.has_symtable) {
            const uint32_t cl = clens[r];
            if (cl > 0u) {
                const uint8_t *p = seg_bytes + coffs[r];
                uint32_t state = 0u;
                uint32_t i = 0u;
                while (i < cl) {
                    if (state == 0u) {
                        while (i < cl && ((reinterpret_cast<uintptr_t>(p + i) & 7u) != 0u)) {
                            if (s_fast[p[i]] != 0u) break;
                            ++i;
                        }
                        if (((reinterpret_cast<uintptr_t>(p + i) & 7u) == 0u)) {
                            while (i + 8u <= cl) {
                                const uint64_t w8 = *reinterpret_cast<const uint64_t *>(p + i);
                                const uint32_t lo = static_cast<uint32_t>(w8);
                                const uint32_t hi = static_cast<uint32_t>(w8 >> 32u);
                                if ((s_fast[lo & 0xFFu] | s_fast[(lo >> 8u) & 0xFFu] |
                                     s_fast[(lo >> 16u) & 0xFFu] | s_fast[lo >> 24u] |
                                     s_fast[hi & 0xFFu] | s_fast[(hi >> 8u) & 0xFFu] |
                                     s_fast[(hi >> 16u) & 0xFFu] | s_fast[hi >> 24u]) == 0u) {
                                    i += 8u;
                                } else {
                                    break;
                                }
                            }
                        }
                        while (i < cl && s_fast[p[i]] == 0u) ++i;
                        if (i >= cl) break;
                    }
                    const uint8_t c = p[i];
                    if (c == 255u) {
                        if (i + 1u < cl) {
                            state = ((state << 1u) | 1u) & s_cmask32[p[i + 1u]];
                            if ((state & accept) != 0u) {
                                hit = 1u;
                                break;
                            }
                        }
                        i += 2u;
                    } else {
                        const uint64_t ent = s_packed[c];
                        const uint32_t hi = static_cast<uint32_t>(ent >> 32u);
                        if (((hi & (1u << 20u)) | (state & (hi & 0xFFFFu))) != 0u) {
                            hit = 1u;
                            break;
                        }
                        const uint32_t lo = static_cast<uint32_t>(ent);
                        state = ((state << ((hi >> 16u) & 0xFu)) & (lo >> 16u)) | (lo & 0xFFFFu);
                        i += 1u;
                    }
                }
            }
        }
        if (negate ? (hit == 0u) : (hit != 0u)) ++acc;
    }

    const uint64_t blk = VNativeBlockReduceSum256U64(acc);
    if (tx == 0u && blk > 0ULL) {
        atomicAdd(reinterpret_cast<U64 *>(out_count), static_cast<U64>(blk));
    }
}

__launch_bounds__(256)
__global__ void NativeFsstContainsCountKernel(VNativeDevView v,
                                              const VNativeSegTile *__restrict__ tiles,
                                              const uint64_t *__restrict__ d_char_mask,
                                              int pat_len, int negate,
                                              uint64_t *__restrict__ out_count) {
    __shared__ uint64_t s_char_mask[256];
    __shared__ uint64_t s_sym_A[256];
    __shared__ uint64_t s_sym_B[256];
    __shared__ uint64_t s_sym_H[256];
    __shared__ uint8_t s_slen[256];
    __shared__ uint64_t s_self_bits[4];

    const uint32_t tx = threadIdx.x;
    const VNativeSegTile tile = tiles[blockIdx.x];
    const VarcharNativeSegDesc seg = v.d_segs[tile.seg_idx];

    s_char_mask[tx] = d_char_mask[tx];
    if (tx < 4u) s_self_bits[tx] = 0ULL;
    __syncthreads();

    if (seg.has_symtable) {
        const size_t fbase = static_cast<size_t>(seg.fsst_seg_id) * 256u;
        const uint64_t sw = v.d_fsst_syms[fbase + tx];
        const uint8_t sl = v.d_fsst_slens[fbase + tx];
        s_slen[tx] = sl;
        uint64_t A = 0ULL, B = 0ULL, H = 0ULL;
        uint32_t sh = 0u;
        FsstBuildShiftAndSymEntry(sw, static_cast<uint32_t>(sl), s_char_mask, pat_len, A, B, H, sh);
        s_sym_A[tx] = A;
        s_sym_B[tx] = B;
        s_sym_H[tx] = H;
        if (sh != 0u) {
            atomicOr(reinterpret_cast<U64 *>(&s_self_bits[tx >> 6u]),
                     static_cast<U64>(1ULL << (tx & 63u)));
        }
    }
    __syncthreads();

    const uint8_t *seg_bytes = v.d_bytes + seg.bytes_off;
    const uint32_t *coffs = v.d_fsst_coffs + seg.fsst_row_off;
    const uint32_t *clens = v.d_fsst_clens + seg.fsst_row_off;
    const uint64_t *vwords =
        (seg.valid_kind == TQEX_VALID_BITMASK) ? (v.d_valid_bits + (seg.valid_off >> 3u)) : nullptr;

    uint64_t acc = 0ULL;
    const uint32_t r_end = tile.start + tile.count;
    for (uint32_t r = tile.start + tx; r < r_end; r += 256u) {
        if (!ValidityBitIsValid(seg.valid_kind, vwords, r)) continue;
        uint32_t hit = 0u;
        if (seg.has_symtable) {
            const uint32_t cl = clens[r];
            if (cl > 0u) {
                hit = FsstContainsPrecompRegOnly(seg_bytes, coffs[r], cl, s_slen, s_sym_A, s_sym_B,
                                                 s_sym_H, s_self_bits, s_char_mask, pat_len);
            }
        }
        if (negate ? (hit == 0u) : (hit != 0u)) ++acc;
    }

    const uint64_t blk = VNativeBlockReduceSum256U64(acc);
    if (tx == 0u && blk > 0ULL) {
        atomicAdd(reinterpret_cast<U64 *>(out_count), static_cast<U64>(blk));
    }
}

template <bool CaseInsensitive>
__launch_bounds__(256)
__global__ void NativeFlatContainsCountKernel(VNativeDevView v,
                                              const VNativeSegTile *__restrict__ tiles,
                                              const uint8_t *__restrict__ d_pat,
                                              const uint8_t *__restrict__ d_shift256,
                                              const uint64_t *__restrict__ d_char_mask,
                                              int pat_len, int negate,
                                              uint64_t *__restrict__ out_count) {
    (void)d_shift256;
    (void)d_char_mask;
    alignas(16) __shared__ uint8_t s_chunk[kContainsSwarSmemBytes];
    __shared__ uint32_t s_matched[kContainsSwarTileEntries / 32u];
    __shared__ uint8_t s_pat[64];

    const uint32_t tx = threadIdx.x;
    if (tx < 64u) {
        const uint8_t c = d_pat[tx];
        s_pat[tx] = CaseInsensitive ? AsciiLowerDev(c) : c;
    }
    if (tx < (kContainsSwarTileEntries / 32u)) s_matched[tx] = 0u;
    __syncthreads();

    const VNativeSegTile tile = tiles[blockIdx.x];
    const VarcharNativeSegDesc seg = v.d_segs[tile.seg_idx];
    const uint32_t *idx_buf = v.d_idx + seg.idx_off;
    const uint8_t *seg_bytes = v.d_bytes + seg.bytes_off;
    const uint64_t *vwords =
        (seg.valid_kind == TQEX_VALID_BITMASK) ? (v.d_valid_bits + (seg.valid_off >> 3u)) : nullptr;

    ScanContiguousPoolSwarTile<CaseInsensitive, false>(
        seg_bytes, seg.bytes_len, idx_buf, seg.encoding, seg.empty_code, tile.start, tile.count,
        s_pat, static_cast<uint32_t>(pat_len), s_chunk, s_matched);

    uint64_t acc = 0ULL;
    for (uint32_t off = tx; off < tile.count; off += 256u) {
        const uint32_t r = tile.start + off;
        if (!ValidityBitIsValid(seg.valid_kind, vwords, r)) continue;
        const uint32_t hit = (s_matched[off >> 5u] >> (off & 31u)) & 1u;
        if (negate ? (hit == 0u) : (hit != 0u)) ++acc;
    }

    const uint64_t blk = VNativeBlockReduceSum256U64(acc);
    if (tx == 0u && blk > 0ULL) {
        atomicAdd(reinterpret_cast<U64 *>(out_count), static_cast<U64>(blk));
    }
}

// ============================================================================
// 4. NativeVarcharLenAvgTopN Kernels (STRLEN byte_length==1 & LENGTH byte_length==0)
// ============================================================================
constexpr uint64_t kLenAvgEmptyMask = 0x5A5A5A5A5A5A5A5AULL;
constexpr uint32_t kLenAvgTileRows = 16384u;
constexpr uint32_t kLenAvgMaxHotKeys = 1024u;

struct LenAvgHashSlot {
    uint64_t key_enc; // 0 = empty; else key ^ kLenAvgEmptyMask
    uint64_t count;
    uint64_t len_sum;
    uint64_t _pad;
};

// Fast 8-byte aligned SWAR FSST byte/UTF-8 length measurement (half the global loads of 4B SWAR;
// 100% exact handling of escape byte 255 + literal byte).
__device__ __forceinline__ uint32_t FsstMeasureLenFast8Dev(const uint8_t *p, uint32_t clen,
                                                           const uint8_t *len_lut,
                                                           int byte_length) {
    uint32_t out = 0u;
    uint32_t i = 0u;
    while (i < clen && ((reinterpret_cast<uintptr_t>(p + i) & 7u) != 0u)) {
        const uint8_t c = p[i];
        if (c == 255u) {
            if (i + 1u < clen) {
                const uint8_t x = p[i + 1u];
                out += byte_length ? 1u : (((x & 0xC0u) != 0x80u) ? 1u : 0u);
            }
            i += 2u;
        } else {
            out += static_cast<uint32_t>(len_lut[c]);
            i += 1u;
        }
    }
    while (i + 8u <= clen) {
        const uint64_t w8 = *reinterpret_cast<const uint64_t *>(p + i);
        const uint64_t inv = ~w8;
        if (((inv - 0x0101010101010101ULL) & w8 & 0x8080808080808080ULL) == 0ULL) {
            const uint32_t lo = static_cast<uint32_t>(w8);
            const uint32_t hi = static_cast<uint32_t>(w8 >> 32u);
            out += static_cast<uint32_t>(len_lut[lo & 0xFFu]) +
                   static_cast<uint32_t>(len_lut[(lo >> 8u) & 0xFFu]) +
                   static_cast<uint32_t>(len_lut[(lo >> 16u) & 0xFFu]) +
                   static_cast<uint32_t>(len_lut[lo >> 24u]) +
                   static_cast<uint32_t>(len_lut[hi & 0xFFu]) +
                   static_cast<uint32_t>(len_lut[(hi >> 8u) & 0xFFu]) +
                   static_cast<uint32_t>(len_lut[(hi >> 16u) & 0xFFu]) +
                   static_cast<uint32_t>(len_lut[hi >> 24u]);
            i += 8u;
            continue;
        }
        const uint8_t c = p[i];
        if (c == 255u) {
            if (i + 1u < clen) {
                const uint8_t x = p[i + 1u];
                out += byte_length ? 1u : (((x & 0xC0u) != 0x80u) ? 1u : 0u);
            }
            i += 2u;
        } else {
            out += static_cast<uint32_t>(len_lut[c]);
            i += 1u;
        }
        while (i < clen && ((reinterpret_cast<uintptr_t>(p + i) & 7u) != 0u)) {
            const uint8_t cb = p[i];
            if (cb == 255u) {
                if (i + 1u < clen) {
                    const uint8_t x = p[i + 1u];
                    out += byte_length ? 1u : (((x & 0xC0u) != 0x80u) ? 1u : 0u);
                }
                i += 2u;
            } else {
                out += static_cast<uint32_t>(len_lut[cb]);
                i += 1u;
            }
        }
    }
    while (i < clen) {
        const uint8_t c = p[i];
        if (c == 255u) {
            if (i + 1u < clen) {
                const uint8_t x = p[i + 1u];
                out += byte_length ? 1u : (((x & 0xC0u) != 0x80u) ? 1u : 0u);
            }
            i += 2u;
        } else {
            out += static_cast<uint32_t>(len_lut[c]);
            i += 1u;
        }
    }
    return out;
}

// Fast 4-byte aligned SWAR FSST byte/UTF-8 length measurement (zero byte-by-byte overhead
// for non-escape runs; 100% exact handling of escape byte 255 + literal byte).
__device__ __forceinline__ uint32_t FsstMeasureLenFast4Dev(const uint8_t *p, uint32_t clen,
                                                           const uint8_t *len_lut,
                                                           int byte_length) {
    uint32_t out = 0u;
    uint32_t i = 0u;
    while (i < clen && ((reinterpret_cast<uintptr_t>(p + i) & 3u) != 0u)) {
        const uint8_t c = p[i];
        if (c == 255u) {
            if (i + 1u < clen) {
                const uint8_t x = p[i + 1u];
                out += byte_length ? 1u : (((x & 0xC0u) != 0x80u) ? 1u : 0u);
            }
            i += 2u;
        } else {
            out += static_cast<uint32_t>(len_lut[c]);
            i += 1u;
        }
    }
    while (i + 4u <= clen) {
        const uint32_t w4 = *reinterpret_cast<const uint32_t *>(p + i);
        const uint32_t inv = ~w4;
        if (((inv - 0x01010101u) & w4 & 0x80808080u) == 0u) {
            out += static_cast<uint32_t>(len_lut[w4 & 0xFFu]) +
                   static_cast<uint32_t>(len_lut[(w4 >> 8u) & 0xFFu]) +
                   static_cast<uint32_t>(len_lut[(w4 >> 16u) & 0xFFu]) +
                   static_cast<uint32_t>(len_lut[w4 >> 24u]);
            i += 4u;
            continue;
        }
        const uint8_t c = p[i];
        if (c == 255u) {
            if (i + 1u < clen) {
                const uint8_t x = p[i + 1u];
                out += byte_length ? 1u : (((x & 0xC0u) != 0x80u) ? 1u : 0u);
            }
            i += 2u;
        } else {
            out += static_cast<uint32_t>(len_lut[c]);
            i += 1u;
        }
        while (i < clen && ((reinterpret_cast<uintptr_t>(p + i) & 3u) != 0u)) {
            const uint8_t cb = p[i];
            if (cb == 255u) {
                if (i + 1u < clen) {
                    const uint8_t x = p[i + 1u];
                    out += byte_length ? 1u : (((x & 0xC0u) != 0x80u) ? 1u : 0u);
                }
                i += 2u;
            } else {
                out += static_cast<uint32_t>(len_lut[cb]);
                i += 1u;
            }
        }
    }
    while (i < clen) {
        const uint8_t c = p[i];
        if (c == 255u) {
            if (i + 1u < clen) {
                const uint8_t x = p[i + 1u];
                out += byte_length ? 1u : (((x & 0xC0u) != 0x80u) ? 1u : 0u);
            }
            i += 2u;
        } else {
            out += static_cast<uint32_t>(len_lut[c]);
            i += 1u;
        }
    }
    return out;
}

__global__ void PrecomputeDictEntryUtf8LenKernel(VNativeDevView v,
                                                 const VNativeSegTile *__restrict__ entry_tiles,
                                                 uint32_t *__restrict__ out_entry_len) {
    const VNativeSegTile tile = entry_tiles[blockIdx.x];
    const VarcharNativeSegDesc seg = v.d_segs[tile.seg_idx];
    const uint32_t *idx_buf = v.d_idx + seg.idx_off;
    const uint8_t *seg_bytes = v.d_bytes + seg.bytes_off;
    uint32_t *dst = out_entry_len + seg.weights_off;
    const uint32_t e_end = tile.start + tile.count;
    for (uint32_t e = tile.start + threadIdx.x; e < e_end; e += 256u) {
        const VarcharNativeRowSpan sp = VarcharNativeReadLocalDictEntry(
            e, seg.num_entries, seg.empty_code, seg.bytes_len, idx_buf, seg_bytes);
        dst[e] = (sp.is_null || sp.len == 0u) ? 0u : CountUtf8SwarDev(sp.ptr, sp.len);
    }
}

// Pass 1 (Dense HAVING): fast key-only upper-bound frequency count over dense fixed key column.
__launch_bounds__(256)
__global__ void LenAvgDenseKeyCountKernel(const void *__restrict__ key_data, uint8_t key_width,
                                          const uint8_t *__restrict__ key_valid, uint64_t rows,
                                          int64_t min_key, uint32_t *__restrict__ out_key_cnt) {
    __shared__ uint32_t s_slot[512];
    __shared__ uint32_t s_cnt[512];
    const uint32_t tx = threadIdx.x;
    s_slot[tx] = 0xFFFFFFFFu;
    s_slot[tx + 256u] = 0xFFFFFFFFu;
    s_cnt[tx] = 0u;
    s_cnt[tx + 256u] = 0u;
    __syncthreads();

    auto flush_smem = [&](uint32_t slot, uint32_t add_n) {
        const uint32_t b = slot & 511u;
        uint32_t cur = *static_cast<const volatile uint32_t *>(&s_slot[b]);
        if (cur == 0xFFFFFFFFu) {
            const uint32_t old = atomicCAS(&s_slot[b], 0xFFFFFFFFu, slot);
            cur = (old == 0xFFFFFFFFu) ? slot : old;
        }
        if (cur == slot) atomicAdd(&s_cnt[b], add_n);
        else atomicAdd(out_key_cnt + slot, add_n);
    };

    const uint64_t nb = static_cast<uint64_t>(gridDim.x);
    const uint64_t raw_chunk = (rows + nb - 1ULL) / nb;
    const uint64_t chunk = (raw_chunk + 255ULL) & ~255ULL;
    const uint64_t start = static_cast<uint64_t>(blockIdx.x) * chunk;
    if (start >= rows) return;
    const uint64_t end = (start + chunk < rows) ? (start + chunk) : rows;

    uint32_t rs0 = 0xFFFFFFFFu, rc0 = 0u;
    uint32_t rs1 = 0xFFFFFFFFu, rc1 = 0u;
    uint32_t rr = 0u;
    for (uint64_t r = start + tx; r < end; r += 256ULL) {
        if (key_valid && !key_valid[r]) continue;
        const int64_t kv = ReadFixedValDev(key_data, key_width, r);
        const uint32_t slot = static_cast<uint32_t>(kv - min_key);
        if (slot == rs0) {
            ++rc0;
        } else if (slot == rs1) {
            ++rc1;
        } else if (rc0 == 0u) {
            rs0 = slot;
            rc0 = 1u;
        } else if (rc1 == 0u) {
            rs1 = slot;
            rc1 = 1u;
        } else if ((rc0 < rc1) | ((rc0 == rc1) & (((rr++) & 1u) == 0u))) {
            flush_smem(rs0, rc0);
            rs0 = slot;
            rc0 = 1u;
        } else {
            flush_smem(rs1, rc1);
            rs1 = slot;
            rc1 = 1u;
        }
    }
    if (rc0 > 0u) flush_smem(rs0, rc0);
    if (rc1 > 0u) flush_smem(rs1, rc1);
    __syncthreads();
    for (uint32_t k = tx; k < 512u; k += 256u) {
        if (s_slot[k] != 0xFFFFFFFFu && s_cnt[k] > 0u) {
            atomicAdd(out_key_cnt + s_slot[k], s_cnt[k]);
        }
    }
}

__launch_bounds__(256)
__global__ void LenAvgBuildHotMapKernel(const uint32_t *__restrict__ key_cnt, uint32_t span,
                                        uint64_t min_count_excl, int16_t *__restrict__ out_hot_id,
                                        uint32_t *__restrict__ out_hot_slot,
                                        uint32_t *__restrict__ out_hot_cnt) {
    const uint32_t stride = gridDim.x * 256u;
    for (uint32_t s = blockIdx.x * 256u + threadIdx.x; s < span; s += stride) {
        if (static_cast<uint64_t>(key_cnt[s]) > min_count_excl) {
            const uint32_t pos = atomicAdd(out_hot_cnt, 1u);
            if (pos < kLenAvgMaxHotKeys) {
                out_hot_id[s] = static_cast<int16_t>(pos);
                out_hot_slot[pos] = s;
            } else {
                out_hot_id[s] = -1;
            }
        } else {
            out_hot_id[s] = -1;
        }
    }
}

// Pass 2 (Dense HAVING, num_hot <= 1024): collision-free SMEM accumulator for all surviving keys
// with key-first pruning BEFORE string unpack/decode + dynamic tile_cursor + 8B SWAR FSST length.
template <int SegKind>
__launch_bounds__(256)
__global__ void NativeLenAvgDenseHotKernel(VNativeDevView v,
                                           const VNativeSegTile *__restrict__ tiles,
                                           uint32_t num_tiles,
                                           const void *__restrict__ key_data, uint8_t key_width,
                                           const uint8_t *__restrict__ key_valid, int64_t min_key,
                                           const int16_t *__restrict__ hot_id_map, uint32_t num_hot,
                                           const uint32_t *__restrict__ dict_utf8_len,
                                           int byte_length, int filter_nonempty,
                                           uint64_t *__restrict__ out_hot_cnt,
                                           uint64_t *__restrict__ out_hot_lsum,
                                           uint64_t *__restrict__ null_cnt,
                                           uint64_t *__restrict__ null_lsum,
                                           uint32_t *__restrict__ tile_cursor) {
    __shared__ uint8_t s_len_lut[256];
    __shared__ uint32_t s_cnt[kLenAvgMaxHotKeys];
    __shared__ uint64_t s_lsum[kLenAvgMaxHotKeys];
    __shared__ uint32_t s_tbase;

    const uint32_t tx = threadIdx.x;
    for (uint32_t h = tx; h < num_hot; h += 256u) {
        s_cnt[h] = 0u;
        s_lsum[h] = 0ULL;
    }
    __syncthreads();

    uint32_t cached_fsst_id = 0xFFFFFFFFu;
    uint32_t rh0 = 0xFFFFFFFFu, rc0 = 0u;
    uint64_t rl0 = 0ULL;
    uint32_t rh1 = 0xFFFFFFFFu, rc1 = 0u;
    uint64_t rl1 = 0ULL;
    uint32_t rr = 0u;
    uint64_t loc_nc = 0ULL;
    uint64_t loc_nl = 0ULL;

    auto accum_hot = [&](uint32_t hid, uint32_t slen_val) {
        if (hid == rh0) {
            ++rc0;
            rl0 += static_cast<uint64_t>(slen_val);
        } else if (hid == rh1) {
            ++rc1;
            rl1 += static_cast<uint64_t>(slen_val);
        } else if (rc0 == 0u) {
            rh0 = hid;
            rc0 = 1u;
            rl0 = static_cast<uint64_t>(slen_val);
        } else if (rc1 == 0u) {
            rh1 = hid;
            rc1 = 1u;
            rl1 = static_cast<uint64_t>(slen_val);
        } else if ((rc0 < rc1) | ((rc0 == rc1) & (((rr++) & 1u) == 0u))) {
            atomicAdd(&s_cnt[rh0], rc0);
            atomicAdd(reinterpret_cast<U64 *>(&s_lsum[rh0]), static_cast<U64>(rl0));
            rh0 = hid;
            rc0 = 1u;
            rl0 = static_cast<uint64_t>(slen_val);
        } else {
            atomicAdd(&s_cnt[rh1], rc1);
            atomicAdd(reinterpret_cast<U64 *>(&s_lsum[rh1]), static_cast<U64>(rl1));
            rh1 = hid;
            rc1 = 1u;
            rl1 = static_cast<uint64_t>(slen_val);
        }
    };

    while (true) {
        __syncthreads();
        if (tx == 0u) s_tbase = atomicAdd(tile_cursor, 4u);
        __syncthreads();
        const uint32_t t_start = s_tbase;
        if (t_start >= num_tiles) break;
        const uint32_t t_end = (t_start + 4u < num_tiles) ? (t_start + 4u) : num_tiles;

        for (uint32_t t = t_start; t < t_end; ++t) {
            const VNativeSegTile tile = tiles[t];
            const VarcharNativeSegDesc seg = v.d_segs[tile.seg_idx];

            if constexpr (SegKind == TQEX_VNATIVE_SEG_FSST) {
                if (seg.has_symtable && seg.fsst_seg_id != cached_fsst_id) {
                    __syncthreads();
                    const size_t fbase = static_cast<size_t>(seg.fsst_seg_id) * 256u;
                    s_len_lut[tx] = byte_length ? v.d_fsst_slens[fbase + tx]
                                                : v.d_fsst_utf8_lens[fbase + tx];
                    cached_fsst_id = seg.fsst_seg_id;
                    __syncthreads();
                }
            }

            const uint8_t *packed = v.d_packed + seg.packed_off;
            const uint32_t *idx_buf = v.d_idx + seg.idx_off;
            const uint8_t *seg_bytes = v.d_bytes + seg.bytes_off;
            const uint32_t *coffs =
                (SegKind == TQEX_VNATIVE_SEG_FSST) ? (v.d_fsst_coffs + seg.fsst_row_off) : nullptr;
            const uint32_t *clens =
                (SegKind == TQEX_VNATIVE_SEG_FSST) ? (v.d_fsst_clens + seg.fsst_row_off) : nullptr;
            const uint64_t *vwords = (seg.valid_kind == TQEX_VALID_BITMASK)
                                         ? (v.d_valid_bits + (seg.valid_off >> 3u))
                                         : nullptr;
            const uint32_t *d_utf8 = dict_utf8_len ? (dict_utf8_len + seg.weights_off) : nullptr;

            const uint32_t r_end = tile.start + tile.count;
            for (uint32_t r = tile.start + tx; r < r_end; r += 256u) {
                const uint64_t abs_row = seg.row_start + static_cast<uint64_t>(r);
                int32_t hid = -2;
                if (key_valid && !key_valid[abs_row]) {
                    hid = -1;
                } else {
                    const int64_t kv = ReadFixedValDev(key_data, key_width, abs_row);
                    const int16_t h16 = hot_id_map[static_cast<uint32_t>(kv - min_key)];
                    if (h16 < 0) continue;
                    hid = static_cast<int32_t>(h16);
                }
                if (!ValidityBitIsValid(seg.valid_kind, vwords, r)) continue;
                uint32_t slen_val = 0u;
                if constexpr (SegKind == TQEX_VNATIVE_SEG_LOCAL_DICT) {
                    const uint32_t code = UnpackBitpackedU32(packed, r, seg.bit_width);
                    if (code == 0u || code >= seg.num_entries) continue;
                    if (code == seg.empty_code) {
                        slen_val = 0u;
                    } else if (byte_length) {
                        slen_val = idx_buf[code] - idx_buf[code - 1u];
                    } else {
                        slen_val = d_utf8[code];
                    }
                } else if constexpr (SegKind == TQEX_VNATIVE_SEG_FSST) {
                    if (seg.has_symtable) {
                        const uint32_t cl = clens[r];
                        if (cl > 0u) {
                            slen_val = FsstMeasureLenFast8Dev(seg_bytes + coffs[r], cl, s_len_lut,
                                                              byte_length);
                        }
                    }
                } else {
                    const VarcharNativeRowSpan sp = VarcharNativeReadBackwards(
                        seg.encoding, seg.bit_width, seg.has_symtable, TQEX_VALID_ALL_VALID,
                        seg.num_entries, seg.empty_code, seg.bytes_len, nullptr, idx_buf, seg_bytes,
                        nullptr, nullptr, nullptr, r);
                    if (sp.is_null) continue;
                    slen_val = (sp.len == 0u)
                                   ? 0u
                                   : (byte_length ? sp.len : CountUtf8SwarDev(sp.ptr, sp.len));
                }
                if (filter_nonempty && slen_val == 0u) continue;
                if (hid < 0) {
                    ++loc_nc;
                    loc_nl += static_cast<uint64_t>(slen_val);
                } else {
                    accum_hot(static_cast<uint32_t>(hid), slen_val);
                }
            }
        }
    }

    if (rc0 > 0u) {
        atomicAdd(&s_cnt[rh0], rc0);
        atomicAdd(reinterpret_cast<U64 *>(&s_lsum[rh0]), static_cast<U64>(rl0));
    }
    if (rc1 > 0u) {
        atomicAdd(&s_cnt[rh1], rc1);
        atomicAdd(reinterpret_cast<U64 *>(&s_lsum[rh1]), static_cast<U64>(rl1));
    }
    __syncthreads();
    for (uint32_t h = tx; h < num_hot; h += 256u) {
        if (s_cnt[h] > 0u) {
            atomicAdd(reinterpret_cast<U64 *>(out_hot_cnt + h), static_cast<U64>(s_cnt[h]));
            atomicAdd(reinterpret_cast<U64 *>(out_hot_lsum + h), static_cast<U64>(s_lsum[h]));
        }
    }
    if (key_valid) {
        const uint64_t bnc = VNativeBlockReduceSum256U64(loc_nc);
        const uint64_t bnl = VNativeBlockReduceSum256U64(loc_nl);
        if (tx == 0u && bnc > 0ULL) {
            atomicAdd(reinterpret_cast<U64 *>(null_cnt), static_cast<U64>(bnc));
            atomicAdd(reinterpret_cast<U64 *>(null_lsum), static_cast<U64>(bnl));
        }
    }
}

// Dense bounded-span key accumulator (span <= 524,288) with 2-slot reg + 1024-slot SMEM combiner.
template <int SegKind>
__launch_bounds__(256)
__global__ void NativeLenAvgDenseKernel(VNativeDevView v,
                                        const VNativeSegTile *__restrict__ tiles,
                                        uint32_t num_tiles,
                                        const void *__restrict__ key_data, uint8_t key_width,
                                        const uint8_t *__restrict__ key_valid, int64_t min_key,
                                        const uint32_t *__restrict__ dict_utf8_len,
                                        int byte_length, int filter_nonempty,
                                        uint64_t *__restrict__ out_cnt,
                                        uint64_t *__restrict__ out_lsum,
                                        uint64_t *__restrict__ null_cnt,
                                        uint64_t *__restrict__ null_lsum) {
    constexpr uint32_t kSmemSlots = 1024u;
    __shared__ uint8_t s_len_lut[256];
    __shared__ uint32_t s_slot[kSmemSlots];
    __shared__ uint32_t s_cnt[kSmemSlots];
    __shared__ uint64_t s_lsum[kSmemSlots];

    const uint32_t tx = threadIdx.x;
    for (uint32_t k = tx; k < kSmemSlots; k += 256u) {
        s_slot[k] = 0xFFFFFFFFu;
        s_cnt[k] = 0u;
        s_lsum[k] = 0ULL;
    }
    __syncthreads();

    auto flush_smem = [&](uint32_t slot, uint32_t add_c, uint64_t add_l) {
        const uint32_t b = slot & (kSmemSlots - 1u);
        uint32_t cur = *static_cast<const volatile uint32_t *>(&s_slot[b]);
        if (cur == 0xFFFFFFFFu) {
            const uint32_t old = atomicCAS(&s_slot[b], 0xFFFFFFFFu, slot);
            cur = (old == 0xFFFFFFFFu) ? slot : old;
        }
        if (cur == slot) {
            atomicAdd(&s_cnt[b], add_c);
            atomicAdd(reinterpret_cast<U64 *>(&s_lsum[b]), static_cast<U64>(add_l));
        } else {
            atomicAdd(reinterpret_cast<U64 *>(out_cnt + slot), static_cast<U64>(add_c));
            atomicAdd(reinterpret_cast<U64 *>(out_lsum + slot), static_cast<U64>(add_l));
        }
    };

    const uint32_t tiles_per_blk = (num_tiles + gridDim.x - 1u) / gridDim.x;
    const uint32_t t_start = blockIdx.x * tiles_per_blk;
    const uint32_t t_end = (t_start < num_tiles)
                               ? ((t_start + tiles_per_blk < num_tiles) ? (t_start + tiles_per_blk)
                                                                        : num_tiles)
                               : t_start;

    uint32_t cached_fsst_id = 0xFFFFFFFFu;
    uint32_t rs0 = 0xFFFFFFFFu, rc0 = 0u;
    uint64_t rl0 = 0ULL;
    uint32_t rs1 = 0xFFFFFFFFu, rc1 = 0u;
    uint64_t rl1 = 0ULL;
    uint32_t rr = 0u;
    uint64_t loc_nc = 0ULL;
    uint64_t loc_nl = 0ULL;

    for (uint32_t t = t_start; t < t_end; ++t) {
        const VNativeSegTile tile = tiles[t];
        const VarcharNativeSegDesc seg = v.d_segs[tile.seg_idx];

        if constexpr (SegKind == TQEX_VNATIVE_SEG_FSST) {
            if (seg.has_symtable && seg.fsst_seg_id != cached_fsst_id) {
                __syncthreads();
                const size_t fbase = static_cast<size_t>(seg.fsst_seg_id) * 256u;
                s_len_lut[tx] = byte_length ? v.d_fsst_slens[fbase + tx]
                                            : v.d_fsst_utf8_lens[fbase + tx];
                cached_fsst_id = seg.fsst_seg_id;
                __syncthreads();
            }
        }

        const uint8_t *packed = v.d_packed + seg.packed_off;
        const uint32_t *idx_buf = v.d_idx + seg.idx_off;
        const uint8_t *seg_bytes = v.d_bytes + seg.bytes_off;
        const uint32_t *coffs =
            (SegKind == TQEX_VNATIVE_SEG_FSST) ? (v.d_fsst_coffs + seg.fsst_row_off) : nullptr;
        const uint32_t *clens =
            (SegKind == TQEX_VNATIVE_SEG_FSST) ? (v.d_fsst_clens + seg.fsst_row_off) : nullptr;
        const uint64_t *vwords = (seg.valid_kind == TQEX_VALID_BITMASK)
                                     ? (v.d_valid_bits + (seg.valid_off >> 3u))
                                     : nullptr;
        const uint32_t *d_utf8 = dict_utf8_len ? (dict_utf8_len + seg.weights_off) : nullptr;

        const uint32_t r_end = tile.start + tile.count;
        for (uint32_t r = tile.start + tx; r < r_end; r += 256u) {
            if (!ValidityBitIsValid(seg.valid_kind, vwords, r)) continue;
            uint32_t slen_val = 0u;
            if constexpr (SegKind == TQEX_VNATIVE_SEG_LOCAL_DICT) {
                const uint32_t code = UnpackBitpackedU32(packed, r, seg.bit_width);
                if (code == 0u || code >= seg.num_entries) continue;
                if (code == seg.empty_code) {
                    slen_val = 0u;
                } else if (byte_length) {
                    slen_val = idx_buf[code] - idx_buf[code - 1u];
                } else {
                    slen_val = d_utf8[code];
                }
            } else if constexpr (SegKind == TQEX_VNATIVE_SEG_FSST) {
                if (seg.has_symtable) {
                    const uint32_t cl = clens[r];
                    if (cl > 0u) {
                        slen_val =
                            FsstMeasureLenFast4Dev(seg_bytes + coffs[r], cl, s_len_lut, byte_length);
                    }
                }
            } else {
                const VarcharNativeRowSpan sp = VarcharNativeReadBackwards(
                    seg.encoding, seg.bit_width, seg.has_symtable, TQEX_VALID_ALL_VALID,
                    seg.num_entries, seg.empty_code, seg.bytes_len, nullptr, idx_buf, seg_bytes,
                    nullptr, nullptr, nullptr, r);
                if (sp.is_null) continue;
                slen_val = (sp.len == 0u)
                               ? 0u
                               : (byte_length ? sp.len : CountUtf8SwarDev(sp.ptr, sp.len));
            }

            if (filter_nonempty && slen_val == 0u) continue;
            const uint64_t abs_row = seg.row_start + static_cast<uint64_t>(r);
            if (key_valid && !key_valid[abs_row]) {
                ++loc_nc;
                loc_nl += static_cast<uint64_t>(slen_val);
                continue;
            }
            const int64_t kv = ReadFixedValDev(key_data, key_width, abs_row);
            const uint32_t slot = static_cast<uint32_t>(kv - min_key);
            if (slot == rs0) {
                ++rc0;
                rl0 += static_cast<uint64_t>(slen_val);
            } else if (slot == rs1) {
                ++rc1;
                rl1 += static_cast<uint64_t>(slen_val);
            } else if (rc0 == 0u) {
                rs0 = slot;
                rc0 = 1u;
                rl0 = static_cast<uint64_t>(slen_val);
            } else if (rc1 == 0u) {
                rs1 = slot;
                rc1 = 1u;
                rl1 = static_cast<uint64_t>(slen_val);
            } else if ((rc0 < rc1) | ((rc0 == rc1) & (((rr++) & 1u) == 0u))) {
                flush_smem(rs0, rc0, rl0);
                rs0 = slot;
                rc0 = 1u;
                rl0 = static_cast<uint64_t>(slen_val);
            } else {
                flush_smem(rs1, rc1, rl1);
                rs1 = slot;
                rc1 = 1u;
                rl1 = static_cast<uint64_t>(slen_val);
            }
        }
    }

    if (rc0 > 0u) flush_smem(rs0, rc0, rl0);
    if (rc1 > 0u) flush_smem(rs1, rc1, rl1);
    __syncthreads();
    for (uint32_t k = tx; k < kSmemSlots; k += 256u) {
        if (s_slot[k] != 0xFFFFFFFFu && s_cnt[k] > 0u) {
            const uint32_t fs = s_slot[k];
            atomicAdd(reinterpret_cast<U64 *>(out_cnt + fs), static_cast<U64>(s_cnt[k]));
            atomicAdd(reinterpret_cast<U64 *>(out_lsum + fs), static_cast<U64>(s_lsum[k]));
        }
    }
    if (key_valid) {
        const uint64_t bnc = VNativeBlockReduceSum256U64(loc_nc);
        const uint64_t bnl = VNativeBlockReduceSum256U64(loc_nl);
        if (tx == 0u && bnc > 0ULL) {
            atomicAdd(reinterpret_cast<U64 *>(null_cnt), static_cast<U64>(bnc));
            atomicAdd(reinterpret_cast<U64 *>(null_lsum), static_cast<U64>(bnl));
        }
    }
}

// Hash-grouped wide-span fixed key length-avg kernel (general fallback when span > 524,288)
// with 2-slot reg + 512-slot SMEM hot-key combiner and 4-byte SWAR FSST length measurement.
template <int SegKind>
__launch_bounds__(256)
__global__ void NativeLenAvgHashKernel(VNativeDevView v,
                                       const VNativeSegTile *__restrict__ tiles,
                                       uint32_t num_tiles,
                                       const void *__restrict__ key_data, uint8_t key_width,
                                       const uint8_t *__restrict__ key_valid,
                                       const uint32_t *__restrict__ dict_utf8_len,
                                       int byte_length, int filter_nonempty,
                                       LenAvgHashSlot *__restrict__ table, uint32_t table_mask,
                                       uint64_t *__restrict__ null_cnt,
                                       uint64_t *__restrict__ null_lsum,
                                       uint32_t *__restrict__ retry) {
    constexpr uint32_t kHashSmem = 512u;
    __shared__ uint8_t s_len_lut[256];
    __shared__ uint32_t s_slot[kHashSmem];
    __shared__ uint32_t s_cnt[kHashSmem];
    __shared__ uint64_t s_lsum[kHashSmem];

    const uint32_t tx = threadIdx.x;
    for (uint32_t k = tx; k < kHashSmem; k += 256u) {
        s_slot[k] = 0xFFFFFFFFu;
        s_cnt[k] = 0u;
        s_lsum[k] = 0ULL;
    }
    __syncthreads();

    auto flush_smem = [&](uint32_t slot, uint32_t add_c, uint64_t add_l) {
        const uint32_t b = slot & (kHashSmem - 1u);
        uint32_t cur = *static_cast<const volatile uint32_t *>(&s_slot[b]);
        if (cur == 0xFFFFFFFFu) {
            const uint32_t old = atomicCAS(&s_slot[b], 0xFFFFFFFFu, slot);
            cur = (old == 0xFFFFFFFFu) ? slot : old;
        }
        if (cur == slot) {
            atomicAdd(&s_cnt[b], add_c);
            atomicAdd(reinterpret_cast<U64 *>(&s_lsum[b]), static_cast<U64>(add_l));
        } else {
            atomicAdd(reinterpret_cast<U64 *>(&table[slot].count), static_cast<U64>(add_c));
            atomicAdd(reinterpret_cast<U64 *>(&table[slot].len_sum), static_cast<U64>(add_l));
        }
    };

    const uint32_t tiles_per_blk = (num_tiles + gridDim.x - 1u) / gridDim.x;
    const uint32_t t_start = blockIdx.x * tiles_per_blk;
    const uint32_t t_end = (t_start < num_tiles)
                               ? ((t_start + tiles_per_blk < num_tiles) ? (t_start + tiles_per_blk)
                                                                        : num_tiles)
                               : t_start;

    uint32_t cached_fsst_id = 0xFFFFFFFFu;
    uint32_t rs0 = 0xFFFFFFFFu, rc0 = 0u;
    uint64_t rl0 = 0ULL;
    uint64_t loc_nc = 0ULL, loc_nl = 0ULL;

    for (uint32_t t = t_start; t < t_end; ++t) {
        const VNativeSegTile tile = tiles[t];
        const VarcharNativeSegDesc seg = v.d_segs[tile.seg_idx];

        if constexpr (SegKind == TQEX_VNATIVE_SEG_FSST) {
            if (seg.has_symtable && seg.fsst_seg_id != cached_fsst_id) {
                __syncthreads();
                const size_t fbase = static_cast<size_t>(seg.fsst_seg_id) * 256u;
                s_len_lut[tx] = byte_length ? v.d_fsst_slens[fbase + tx]
                                            : v.d_fsst_utf8_lens[fbase + tx];
                cached_fsst_id = seg.fsst_seg_id;
                __syncthreads();
            }
        }

        const uint8_t *packed = v.d_packed + seg.packed_off;
        const uint32_t *idx_buf = v.d_idx + seg.idx_off;
        const uint8_t *seg_bytes = v.d_bytes + seg.bytes_off;
        const uint32_t *coffs =
            (SegKind == TQEX_VNATIVE_SEG_FSST) ? (v.d_fsst_coffs + seg.fsst_row_off) : nullptr;
        const uint32_t *clens =
            (SegKind == TQEX_VNATIVE_SEG_FSST) ? (v.d_fsst_clens + seg.fsst_row_off) : nullptr;
        const uint64_t *vwords = (seg.valid_kind == TQEX_VALID_BITMASK)
                                     ? (v.d_valid_bits + (seg.valid_off >> 3u))
                                     : nullptr;
        const uint32_t *d_utf8 = dict_utf8_len ? (dict_utf8_len + seg.weights_off) : nullptr;

        const uint32_t r_end = tile.start + tile.count;
        for (uint32_t r = tile.start + tx; r < r_end; r += 256u) {
            if (!ValidityBitIsValid(seg.valid_kind, vwords, r)) continue;
            uint32_t slen_val = 0u;
            if constexpr (SegKind == TQEX_VNATIVE_SEG_LOCAL_DICT) {
                const uint32_t code = UnpackBitpackedU32(packed, r, seg.bit_width);
                if (code == 0u || code >= seg.num_entries) continue;
                if (code == seg.empty_code) slen_val = 0u;
                else if (byte_length) slen_val = idx_buf[code] - idx_buf[code - 1u];
                else slen_val = d_utf8[code];
            } else if constexpr (SegKind == TQEX_VNATIVE_SEG_FSST) {
                if (seg.has_symtable) {
                    const uint32_t cl = clens[r];
                    if (cl > 0u) {
                        slen_val =
                            FsstMeasureLenFast4Dev(seg_bytes + coffs[r], cl, s_len_lut, byte_length);
                    }
                }
            } else {
                const VarcharNativeRowSpan sp = VarcharNativeReadBackwards(
                    seg.encoding, seg.bit_width, seg.has_symtable, TQEX_VALID_ALL_VALID,
                    seg.num_entries, seg.empty_code, seg.bytes_len, nullptr, idx_buf, seg_bytes,
                    nullptr, nullptr, nullptr, r);
                if (sp.is_null) continue;
                slen_val = (sp.len == 0u)
                               ? 0u
                               : (byte_length ? sp.len : CountUtf8SwarDev(sp.ptr, sp.len));
            }
            if (filter_nonempty && slen_val == 0u) continue;

            const uint64_t abs_row = seg.row_start + static_cast<uint64_t>(r);
            if (key_valid && !key_valid[abs_row]) {
                ++loc_nc;
                loc_nl += static_cast<uint64_t>(slen_val);
                continue;
            }
            const int64_t kv = ReadFixedValDev(key_data, key_width, abs_row);
            const uint64_t enc = static_cast<uint64_t>(kv) ^ kLenAvgEmptyMask;
            if (enc == 0ULL) {
                atomicAdd(reinterpret_cast<U64 *>(&table[table_mask + 1u].count), 1ULL);
                atomicAdd(reinterpret_cast<U64 *>(&table[table_mask + 1u].len_sum),
                          static_cast<U64>(slen_val));
                continue;
            }
            const uint32_t base = MixU64To32(static_cast<uint64_t>(kv)) & table_mask;
            uint32_t found = 0xFFFFFFFFu;
            for (uint32_t p = 0u; p < 512u; ++p) {
                const uint32_t s = (base + p) & table_mask;
                uint64_t cur = table[s].key_enc;
                if (cur == enc) {
                    found = s;
                    break;
                }
                if (cur == 0ULL) {
                    const uint64_t old = atomicCAS(reinterpret_cast<U64 *>(&table[s].key_enc),
                                                   static_cast<U64>(0ULL), static_cast<U64>(enc));
                    if (old == 0ULL || old == enc) {
                        found = s;
                        break;
                    }
                }
            }
            if (found == 0xFFFFFFFFu) {
                atomicOr(retry, 1u);
                continue;
            }
            if (found == rs0) {
                ++rc0;
                rl0 += static_cast<uint64_t>(slen_val);
            } else {
                if (rc0 > 0u) flush_smem(rs0, rc0, rl0);
                rs0 = found;
                rc0 = 1u;
                rl0 = static_cast<uint64_t>(slen_val);
            }
        }
    }

    if (rc0 > 0u) flush_smem(rs0, rc0, rl0);
    __syncthreads();
    for (uint32_t k = tx; k < kHashSmem; k += 256u) {
        if (s_slot[k] != 0xFFFFFFFFu && s_cnt[k] > 0u) {
            const uint32_t fs = s_slot[k];
            atomicAdd(reinterpret_cast<U64 *>(&table[fs].count), static_cast<U64>(s_cnt[k]));
            atomicAdd(reinterpret_cast<U64 *>(&table[fs].len_sum), static_cast<U64>(s_lsum[k]));
        }
    }
    if (key_valid) {
        const uint64_t bnc = VNativeBlockReduceSum256U64(loc_nc);
        const uint64_t bnl = VNativeBlockReduceSum256U64(loc_nl);
        if (tx == 0u && bnc > 0ULL) {
            atomicAdd(reinterpret_cast<U64 *>(null_cnt), static_cast<U64>(bnc));
            atomicAdd(reinterpret_cast<U64 *>(null_lsum), static_cast<U64>(bnl));
        }
    }
}

__global__ void CollectLenAvgHashKernel(const LenAvgHashSlot *__restrict__ table, uint32_t cap,
                                        uint64_t min_count_excl, FixedLenAvgRow *__restrict__ out,
                                        uint32_t *__restrict__ out_cnt) {
    const uint32_t stride = gridDim.x * 256u;
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < cap; i += stride) {
        if (table[i].key_enc != 0ULL && table[i].count > min_count_excl) {
            const uint32_t pos = atomicAdd(out_cnt, 1u);
            if (pos < kVNativeMaxCands) {
                out[pos] = {static_cast<int64_t>(table[i].key_enc ^ kLenAvgEmptyMask),
                            table[i].count, table[i].len_sum, 0, 0};
            }
        }
    }
}

// ============================================================================
// 5. Lazy GPU 64-bit String / Host Hash Side-Index Builder Kernels
// ============================================================================
// Exact host span extractor that reports whether a '\n' appeared in the path of an http[s]://<host>/...
// string (used during index build to record per-segment seg_has_nl) and fast no-newline variant.
__device__ __forceinline__ uint64_t ExtractHostSpanFastWithNlDev(const uint8_t *bytes,
                                                                 uint32_t begin, uint32_t end,
                                                                 bool &out_matched,
                                                                 bool &out_found_nl) {
    out_matched = false;
    out_found_nl = false;
    uint32_t host = begin;
    uint32_t host_end = end;
    if (end - begin >= 7u && bytes[begin] == 'h' && bytes[begin + 1u] == 't' &&
        bytes[begin + 2u] == 't' && bytes[begin + 3u] == 'p') {
        uint32_t colon = begin + 4u;
        if (bytes[colon] == 's') ++colon;
        if (end - colon >= 3u && bytes[colon] == ':' && bytes[colon + 1u] == '/' &&
            bytes[colon + 2u] == '/') {
            const uint32_t first = colon + 3u;
            uint32_t slash = first;
            while (slash < end && bytes[slash] != '/') ++slash;
            if (slash > first && slash < end) {
                uint32_t path = slash + 1u;
                bool has_nl = false;
                while (path < end && (reinterpret_cast<uintptr_t>(bytes + path) & 7u) != 0u) {
                    if (bytes[path] == '\n') {
                        has_nl = true;
                        break;
                    }
                    ++path;
                }
                if (!has_nl) {
                    while (path + 8u <= end) {
                        const uint64_t w = *reinterpret_cast<const uint64_t *>(bytes + path);
                        const uint64_t x = w ^ 0x0A0A0A0A0A0A0A0AULL;
                        if (((x - 0x0101010101010101ULL) & ~x & 0x8080808080808080ULL) != 0ULL) {
                            has_nl = true;
                            break;
                        }
                        path += 8u;
                    }
                }
                if (!has_nl) {
                    while (path < end) {
                        if (bytes[path] == '\n') {
                            has_nl = true;
                            break;
                        }
                        ++path;
                    }
                }
                if (has_nl) {
                    out_found_nl = true;
                } else {
                    out_matched = true;
                    host = first;
                    host_end = slash;
                    if (slash - first > 4u && bytes[first] == 'w' && bytes[first + 1u] == 'w' &&
                        bytes[first + 2u] == 'w' && bytes[first + 3u] == '.') {
                        host += 4u;
                    }
                }
            }
        }
    }
    return (static_cast<uint64_t>(host) << 32u) | static_cast<uint64_t>(host_end);
}

// Zero-tail-scan host extractor valid ONLY on segments proven to contain zero '\n' in http[s] paths.
__device__ __forceinline__ uint64_t ExtractHostSpanNoNlDev(const uint8_t *bytes, uint32_t begin,
                                                           uint32_t end) {
    uint32_t host = begin;
    uint32_t host_end = end;
    if (end - begin >= 7u && bytes[begin] == 'h' && bytes[begin + 1u] == 't' &&
        bytes[begin + 2u] == 't' && bytes[begin + 3u] == 'p') {
        uint32_t colon = begin + 4u;
        if (bytes[colon] == 's') ++colon;
        if (end - colon >= 3u && bytes[colon] == ':' && bytes[colon + 1u] == '/' &&
            bytes[colon + 2u] == '/') {
            const uint32_t first = colon + 3u;
            uint32_t slash = first;
            while (slash < end && bytes[slash] != '/') ++slash;
            if (slash > first && slash < end) {
                host = first;
                host_end = slash;
                if (slash - first > 4u && bytes[first] == 'w' && bytes[first + 1u] == 'w' &&
                    bytes[first + 2u] == 'w' && bytes[first + 3u] == '.') {
                    host += 4u;
                }
            }
        }
    }
    return (static_cast<uint64_t>(host) << 32u) | static_cast<uint64_t>(host_end);
}

// Encodes exact byte length (< 32766) plus bit 15 = verified host match (zero '\n', host <= 64B).
__device__ __forceinline__ uint16_t EncodeHashIndexRowLenDev(uint32_t byte_len,
                                                             bool verified_host_le64) {
    if (byte_len >= 32766u) return 0x7FFEu;
    return static_cast<uint16_t>(byte_len | (verified_host_le64 ? 0x8000u : 0u));
}

__global__ void BuildLocalDictHashEntryKernel(VNativeDevView v,
                                              const VNativeSegTile *__restrict__ entry_tiles,
                                              uint32_t flags,
                                              uint64_t *__restrict__ entry_full_h,
                                              uint64_t *__restrict__ entry_host_h,
                                              uint16_t *__restrict__ entry_rlen,
                                              uint8_t *__restrict__ seg_has_nl) {
    const VNativeSegTile tile = entry_tiles[blockIdx.x];
    const VarcharNativeSegDesc seg = v.d_segs[tile.seg_idx];
    const uint32_t *idx_buf = v.d_idx + seg.idx_off;
    const uint8_t *seg_bytes = v.d_bytes + seg.bytes_off;

    uint32_t loc_nl = 0u;
    const uint32_t e_end = tile.start + tile.count;
    for (uint32_t e = tile.start + threadIdx.x; e < e_end; e += 256u) {
        const size_t pos = seg.weights_off + static_cast<size_t>(e);
        const VarcharNativeRowSpan sp = VarcharNativeReadLocalDictEntry(
            e, seg.num_entries, seg.empty_code, seg.bytes_len, idx_buf, seg_bytes);
        if (sp.is_null) {
            if (entry_full_h) entry_full_h[pos] = 0ULL;
            if (entry_host_h) entry_host_h[pos] = 0ULL;
            if (entry_rlen) entry_rlen[pos] = 0xFFFFu;
            continue;
        }
        if (sp.len == 0u) {
            if (entry_full_h) entry_full_h[pos] = 0ULL;
            if (entry_host_h) entry_host_h[pos] = 0ULL;
            if (entry_rlen) entry_rlen[pos] = 0u;
            continue;
        }
        if (entry_full_h && (flags & kVarcharHashFlagFull)) {
            entry_full_h[pos] = HashBytes64(sp.ptr, 0u, sp.len);
        }
        bool host_matched_le64 = false;
        if (entry_host_h && (flags & kVarcharHashFlagHost)) {
            bool matched = false, found_nl = false;
            const uint64_t span =
                ExtractHostSpanFastWithNlDev(sp.ptr, 0u, sp.len, matched, found_nl);
            if (found_nl) loc_nl = 1u;
            const uint32_t h0 = static_cast<uint32_t>(span >> 32u);
            const uint32_t h1 = static_cast<uint32_t>(span & 0xFFFFFFFFULL);
            host_matched_le64 = (matched && (h1 - h0) <= kVNativeHostSmemCap);
            entry_host_h[pos] = HashBytes64(sp.ptr, h0, h1);
        }
        if (entry_rlen) {
            entry_rlen[pos] = EncodeHashIndexRowLenDev(sp.len, host_matched_le64);
        }
    }
    if (seg_has_nl && loc_nl != 0u) {
        seg_has_nl[tile.seg_idx] = 1u;
    }
}

__global__ void ScatterLocalDictHashKernel(VNativeDevView v,
                                           const VNativeSegTile *__restrict__ row_tiles,
                                           const uint64_t *__restrict__ entry_full_h,
                                           const uint64_t *__restrict__ entry_host_h,
                                           const uint16_t *__restrict__ entry_rlen,
                                           uint64_t *__restrict__ out_full_h,
                                           uint64_t *__restrict__ out_host_h,
                                           uint16_t *__restrict__ out_rlen) {
    const VNativeSegTile tile = row_tiles[blockIdx.x];
    const VarcharNativeSegDesc seg = v.d_segs[tile.seg_idx];
    const uint8_t *packed = v.d_packed + seg.packed_off;
    const uint64_t *vwords =
        (seg.valid_kind == TQEX_VALID_BITMASK) ? (v.d_valid_bits + (seg.valid_off >> 3u)) : nullptr;

    const uint32_t r_end = tile.start + tile.count;
    for (uint32_t r = tile.start + threadIdx.x; r < r_end; r += 256u) {
        const uint64_t abs_row = seg.row_start + static_cast<uint64_t>(r);
        uint32_t code = 0u;
        if (ValidityBitIsValid(seg.valid_kind, vwords, r)) {
            code = UnpackBitpackedU32(packed, r, seg.bit_width);
            if (code >= seg.num_entries) code = 0u;
        }
        if (code == 0u) {
            if (out_full_h) out_full_h[abs_row] = 0ULL;
            if (out_host_h) out_host_h[abs_row] = 0ULL;
            if (out_rlen) out_rlen[abs_row] = 0xFFFFu;
        } else {
            const size_t pos = seg.weights_off + static_cast<size_t>(code);
            if (out_full_h) out_full_h[abs_row] = entry_full_h[pos];
            if (out_host_h) out_host_h[abs_row] = entry_host_h[pos];
            if (out_rlen) out_rlen[abs_row] = entry_rlen[pos];
        }
    }
}

// Zero-buffer, register-only 2-mini-pass streaming FSST host extractor & hasher.
// Exact bit-for-bit match to ExtractHostSpan + HashBytes64 for arbitrarily long hostnames
// (> 64 bytes) with zero stack arrays and zero local memory spill.
__device__ __forceinline__ void FsstHashHostStreamingDev(
    const uint8_t *cbytes, uint32_t coff, uint32_t clen,
    const uint64_t *sym, const uint8_t *slen, const uint8_t *len_lut,
    const uint64_t *sym_has_nl, int byte_length,
    int &out_matched, uint32_t &out_str_len, uint64_t &out_str_pfx64,
    uint32_t &out_dec_bytes, uint64_t &out_hash) {
    out_matched = 0;
    out_str_len = 0u;
    out_str_pfx64 = 0ULL;
    out_dec_bytes = 0u;
    out_hash = 0ULL;
    if (clen == 0u) return;

    uint32_t phase = 0u; // 0=scheme, 1=host, 2=path(matched), 3=failed
    uint32_t scheme_pos = 0u;
    uint32_t scheme_len = 0u;
    uint32_t host_len = 0u;
    uint32_t www_word = 0u;
    uint32_t out_pos = 0u;
    uint32_t total_len = 0u;
    uint32_t dec_bytes = 0u;
    uint64_t pfx64 = 0ULL;

    auto adv_byte = [&](uint8_t b) {
        if (out_pos < 8u) {
            pfx64 |= static_cast<uint64_t>(b) << (56u - (out_pos << 3u));
        }
        ++out_pos;
        if (phase == 0u) {
            switch (scheme_pos) {
            case 0u: phase = (b == 'h') ? 0u : 3u; scheme_pos = 1u; break;
            case 1u: phase = (b == 't') ? 0u : 3u; scheme_pos = 2u; break;
            case 2u: phase = (b == 't') ? 0u : 3u; scheme_pos = 3u; break;
            case 3u: phase = (b == 'p') ? 0u : 3u; scheme_pos = 4u; break;
            case 4u:
                if (b == 's') scheme_pos = 5u;
                else if (b == ':') scheme_pos = 6u;
                else phase = 3u;
                break;
            case 5u:
                if (b == ':') scheme_pos = 6u;
                else phase = 3u;
                break;
            case 6u:
                if (b == '/') scheme_pos = 7u;
                else phase = 3u;
                break;
            default:
                if (b == '/') {
                    phase = 1u;
                    scheme_len = out_pos;
                } else {
                    phase = 3u;
                }
                break;
            }
        } else if (phase == 1u) {
            if (b == '/') {
                phase = (host_len > 0u) ? 2u : 3u;
            } else {
                if (host_len < 4u) {
                    www_word |= static_cast<uint32_t>(b) << (host_len << 3u);
                }
                ++host_len;
            }
        } else if (phase == 2u) {
            if (b == '\n') phase = 3u;
        }
    };

    const uint8_t *p = cbytes + coff;
    uint32_t i = 0u;
    while (i < clen) {
        const uint8_t c = p[i];
        if (c == 255u) {
            if (i + 1u < clen) {
                const uint8_t x = p[i + 1u];
                total_len += byte_length ? 1u : (((x & 0xC0u) != 0x80u) ? 1u : 0u);
                ++dec_bytes;
                adv_byte(x);
            }
            i += 2u;
        } else {
            uint64_t w = sym[c];
            const uint32_t L = static_cast<uint32_t>(slen[c]);
            total_len += static_cast<uint32_t>(len_lut[c]);
            dec_bytes += L;
            for (uint32_t k = 0u; k < L; ++k) {
                adv_byte(static_cast<uint8_t>(w & 0xFFu));
                w >>= 8u;
            }
            i += 1u;
        }
        if (phase == 2u || (phase == 3u && out_pos >= 8u)) {
            break;
        }
    }
    while (i < clen) {
        const uint8_t c = p[i];
        if (c == 255u) {
            if (i + 1u < clen) {
                const uint8_t x = p[i + 1u];
                if (phase == 2u && x == '\n') phase = 3u;
                total_len += byte_length ? 1u : (((x & 0xC0u) != 0x80u) ? 1u : 0u);
                ++dec_bytes;
            }
            i += 2u;
        } else {
            if (phase == 2u && ((sym_has_nl[c >> 6u] >> (c & 63u)) & 1ULL) != 0ULL) {
                phase = 3u;
            }
            total_len += static_cast<uint32_t>(len_lut[c]);
            dec_bytes += static_cast<uint32_t>(slen[c]);
            i += 1u;
        }
    }

    out_str_len = total_len;
    out_str_pfx64 = pfx64;
    out_dec_bytes = dec_bytes;
    if (phase != 2u) {
        out_matched = 0;
        out_hash = FsstHashBytes64WithLen(cbytes, coff, clen, sym, slen, dec_bytes);
        return;
    }

    const bool strip_www = (host_len > 4u && www_word == 0x2E777777u);
    const uint32_t h_begin = scheme_len + (strip_www ? 4u : 0u);
    const uint32_t h_end = scheme_len + host_len;
    const uint32_t h_len = h_end - h_begin;

    uint64_t h = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(h_len) * 0xBF58476D1CE4E5B9ULL);
    uint64_t acc = 0ULL;
    uint32_t acc_cnt = 0u;
    uint32_t pos = 0u;
    for (uint32_t j = 0u; j < clen && pos < h_end;) {
        const uint8_t c = p[j];
        if (c == 255u) {
            if (j + 1u < clen) {
                if (pos >= h_begin) {
                    acc |= static_cast<uint64_t>(p[j + 1u]) << (acc_cnt << 3u);
                    ++acc_cnt;
                    if (acc_cnt == 8u) {
                        h ^= acc;
                        h *= 0x9E3779B185EBCA87ULL;
                        h ^= h >> 31u;
                        acc = 0ULL;
                        acc_cnt = 0u;
                    }
                }
                ++pos;
            }
            j += 2u;
        } else {
            const uint32_t L = static_cast<uint32_t>(slen[c]);
            if (pos + L <= h_begin) {
                pos += L;
            } else {
                uint64_t w = sym[c];
                for (uint32_t k = 0u; k < L && pos < h_end; ++k) {
                    const uint8_t b = static_cast<uint8_t>(w & 0xFFu);
                    w >>= 8u;
                    if (pos >= h_begin) {
                        acc |= static_cast<uint64_t>(b) << (acc_cnt << 3u);
                        ++acc_cnt;
                        if (acc_cnt == 8u) {
                            h ^= acc;
                            h *= 0x9E3779B185EBCA87ULL;
                            h ^= h >> 31u;
                            acc = 0ULL;
                            acc_cnt = 0u;
                        }
                    }
                    ++pos;
                }
            }
            j += 1u;
        }
    }
    h ^= acc;
    h *= 0xFF51AFD7ED558CCDULL;
    h ^= h >> 33u;
    h *= 0xC4CEB9FE1A85EC53ULL;
    h ^= h >> 33u;
    out_matched = 1;
    out_hash = h ? h : 1ULL;
}

// Parameterized zero-buffer streaming FSST delimited capture extractor & 64-bit hasher.
// Exact bit-for-bit match to ExtractDelimitedCaptureSpan + HashBytes64 for arbitrarily long captures.
__device__ __forceinline__ void FsstHashDelimitedCaptureStreamingDev(
    const uint8_t *cbytes, uint32_t coff, uint32_t clen,
    const uint64_t *sym, const uint8_t *slen, const uint8_t *len_lut,
    const uint64_t *sym_has_nl, int byte_length,
    const ::TqexDelimitedCaptureSpec &spec,
    int &out_matched, uint32_t &out_str_len, uint64_t &out_str_pfx64,
    uint32_t &out_dec_bytes, uint64_t &out_hash) {
    out_matched = 0;
    out_str_len = 0u;
    out_str_pfx64 = 0ULL;
    out_dec_bytes = 0u;
    out_hash = 0ULL;
    if (clen == 0u) return;

    uint32_t cap_begin = 0u, cap_len = 0u, dec_bytes = 0u, str_len = 0u;
    uint64_t pfx64 = 0ULL;
    const int matched = tqex_tl::FsstDelimitedCaptureCore<false, true>(
        cbytes, coff, clen, sym, slen, len_lut, sym_has_nl, byte_length, spec, nullptr, 0u,
        cap_begin, cap_len, dec_bytes, str_len, pfx64);
    out_str_len = str_len;
    out_str_pfx64 = pfx64;
    out_dec_bytes = dec_bytes;
    if (matched == 0) {
        out_matched = 0;
        out_hash = FsstHashBytes64WithLen(cbytes, coff, clen, sym, slen, dec_bytes);
        return;
    }

    const uint32_t h_begin = cap_begin;
    const uint32_t h_end = cap_begin + cap_len;
    const uint8_t *p = cbytes + coff;
    uint64_t h = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(cap_len) * 0xBF58476D1CE4E5B9ULL);
    uint64_t acc = 0ULL;
    uint32_t acc_cnt = 0u;
    uint32_t pos = 0u;
    for (uint32_t j = 0u; j < clen && pos < h_end;) {
        const uint8_t c = p[j];
        if (c == 255u) {
            if (j + 1u < clen) {
                if (pos >= h_begin) {
                    acc |= static_cast<uint64_t>(p[j + 1u]) << (acc_cnt << 3u);
                    ++acc_cnt;
                    if (acc_cnt == 8u) {
                        h ^= acc;
                        h *= 0x9E3779B185EBCA87ULL;
                        h ^= h >> 31u;
                        acc = 0ULL;
                        acc_cnt = 0u;
                    }
                }
                ++pos;
            }
            j += 2u;
        } else {
            const uint32_t L = static_cast<uint32_t>(slen[c]);
            if (pos + L <= h_begin) {
                pos += L;
            } else {
                uint64_t w = sym[c];
                for (uint32_t k = 0u; k < L && pos < h_end; ++k) {
                    const uint8_t b = static_cast<uint8_t>(w & 0xFFu);
                    w >>= 8u;
                    if (pos >= h_begin) {
                        acc |= static_cast<uint64_t>(b) << (acc_cnt << 3u);
                        ++acc_cnt;
                        if (acc_cnt == 8u) {
                            h ^= acc;
                            h *= 0x9E3779B185EBCA87ULL;
                            h ^= h >> 31u;
                            acc = 0ULL;
                            acc_cnt = 0u;
                        }
                    }
                    ++pos;
                }
            }
            j += 1u;
        }
    }
    h ^= acc;
    h *= 0xFF51AFD7ED558CCDULL;
    h ^= h >> 33u;
    h *= 0xC4CEB9FE1A85EC53ULL;
    h ^= h >> 33u;
    out_matched = 1;
    out_hash = h ? h : 1ULL;
}

__launch_bounds__(256)
__global__ void BuildFsstHashIndexKernel(VNativeDevView v,
                                         const VNativeSegTile *__restrict__ tiles,
                                         uint32_t flags,
                                         uint64_t *__restrict__ out_full_h,
                                         uint64_t *__restrict__ out_host_h,
                                         uint16_t *__restrict__ out_rlen,
                                         uint32_t *__restrict__ host_ovf_flag) {
    __shared__ uint64_t s_sym[256];
    __shared__ uint8_t s_slen[256];
    __shared__ uint64_t s_has_nl[4];
    __shared__ uint8_t s_hbuf[256u * kVNativeHostSmemStride];

    const uint32_t tx = threadIdx.x;
    const VNativeSegTile tile = tiles[blockIdx.x];
    const VarcharNativeSegDesc seg = v.d_segs[tile.seg_idx];
    if (seg.has_symtable) {
        const size_t fbase = static_cast<size_t>(seg.fsst_seg_id) * 256u;
        s_sym[tx] = v.d_fsst_syms[fbase + tx];
        s_slen[tx] = v.d_fsst_slens[fbase + tx];
        if (tx < 4u) s_has_nl[tx] = v.d_fsst_has_nl[static_cast<size_t>(seg.fsst_seg_id) * 4u + tx];
    }
    __syncthreads();
    const bool seg_has_nl_flag =
        seg.has_symtable ? ((s_has_nl[0] | s_has_nl[1] | s_has_nl[2] | s_has_nl[3]) != 0ULL) : false;

    const uint8_t *seg_bytes = v.d_bytes + seg.bytes_off;
    const uint32_t *coffs = v.d_fsst_coffs + seg.fsst_row_off;
    const uint32_t *clens = v.d_fsst_clens + seg.fsst_row_off;
    const uint64_t *vwords =
        (seg.valid_kind == TQEX_VALID_BITMASK) ? (v.d_valid_bits + (seg.valid_off >> 3u)) : nullptr;
    uint8_t *my_hbuf = s_hbuf + tx * kVNativeHostSmemStride;

    const uint32_t r_end = tile.start + tile.count;
    for (uint32_t r = tile.start + tx; r < r_end; r += 256u) {
        const uint64_t abs_row = seg.row_start + static_cast<uint64_t>(r);
        if (!ValidityBitIsValid(seg.valid_kind, vwords, r)) {
            if (out_full_h) out_full_h[abs_row] = 0ULL;
            if (out_host_h) out_host_h[abs_row] = 0ULL;
            if (out_rlen) out_rlen[abs_row] = 0xFFFFu;
            continue;
        }
        const uint32_t cl = seg.has_symtable ? clens[r] : 0u;
        if (cl == 0u) {
            if (out_full_h) out_full_h[abs_row] = 0ULL;
            if (out_host_h) out_host_h[abs_row] = 0ULL;
            if (out_rlen) out_rlen[abs_row] = 0u;
            continue;
        }
        const uint32_t co = coffs[r];
        uint32_t dec_len = 0u;
        uint64_t full_h = 0ULL;
        bool host_matched_le64 = false;
        bool host_ovf_row = false;
        if (flags & kVarcharHashFlagHost) {
            uint32_t hoff = 0u, hlen = 0u;
            uint64_t pfx = 0ULL;
            int st = 0;
            if (!seg_has_nl_flag) {
                // Fast 4-byte SWAR tail scan when segment symbol table contains no '\n'.
                uint32_t phase = 0u, scheme_pos = 0u, host_len = 0u, total_len = 0u;
                auto adv = [&](uint8_t b) {
                    if (phase == 0u) {
                        switch (scheme_pos) {
                        case 0u: phase = (b == 'h') ? 0u : 3u; scheme_pos = 1u; break;
                        case 1u: phase = (b == 't') ? 0u : 3u; scheme_pos = 2u; break;
                        case 2u: phase = (b == 't') ? 0u : 3u; scheme_pos = 3u; break;
                        case 3u: phase = (b == 'p') ? 0u : 3u; scheme_pos = 4u; break;
                        case 4u:
                            if (b == 's') scheme_pos = 5u;
                            else if (b == ':') scheme_pos = 6u;
                            else phase = 3u;
                            break;
                        case 5u: phase = (b == ':') ? 0u : 3u; scheme_pos = 6u; break;
                        case 6u: phase = (b == '/') ? 0u : 3u; scheme_pos = 7u; break;
                        default: phase = (b == '/') ? 1u : 3u; break;
                        }
                    } else if (phase == 1u) {
                        if (b == '/') phase = (host_len > 0u) ? 2u : 3u;
                        else if (host_len < kVNativeHostSmemCap) my_hbuf[host_len++] = b;
                        else phase = 4u;
                    } else if (phase == 2u) {
                        if (b == '\n') phase = 3u;
                    }
                };
                const uint8_t *p = seg_bytes + co;
                uint32_t i = 0u;
                while (i < cl) {
                    const uint8_t c = p[i];
                    if (c == 255u) {
                        if (i + 1u < cl) {
                            total_len += 1u;
                            adv(p[i + 1u]);
                        }
                        i += 2u;
                    } else {
                        uint64_t w = s_sym[c];
                        const uint32_t L = static_cast<uint32_t>(s_slen[c]);
                        total_len += L;
                        for (uint32_t k = 0u; k < L; ++k) {
                            adv(static_cast<uint8_t>(w & 0xFFu));
                            w >>= 8u;
                        }
                        i += 1u;
                    }
                    if (phase >= 2u) break;
                }
                while (i < cl) {
                    if (i + 4u <= cl && ((reinterpret_cast<uintptr_t>(p + i) & 3u) == 0u)) {
                        const uint32_t w4 = *reinterpret_cast<const uint32_t *>(p + i);
                        const uint32_t inv = ~w4;
                        if (((inv - 0x01010101u) & w4 & 0x80808080u) == 0u) {
                            total_len += static_cast<uint32_t>(s_slen[w4 & 0xFFu]) +
                                         static_cast<uint32_t>(s_slen[(w4 >> 8u) & 0xFFu]) +
                                         static_cast<uint32_t>(s_slen[(w4 >> 16u) & 0xFFu]) +
                                         static_cast<uint32_t>(s_slen[w4 >> 24u]);
                            i += 4u;
                            continue;
                        }
                    }
                    const uint8_t c = p[i];
                    if (c == 255u) {
                        if (i + 1u < cl) {
                            if (phase == 2u && p[i + 1u] == '\n') phase = 3u;
                            total_len += 1u;
                        }
                        i += 2u;
                    } else {
                        total_len += static_cast<uint32_t>(s_slen[c]);
                        i += 1u;
                    }
                }
                dec_len = total_len;
                if (phase == 4u) {
                    st = -1;
                } else if (phase == 2u) {
                    if (host_len > 4u && my_hbuf[0] == 'w' && my_hbuf[1] == 'w' &&
                        my_hbuf[2] == 'w' && my_hbuf[3] == '.') {
                        hoff = 4u;
                        hlen = host_len - 4u;
                    } else {
                        hoff = 0u;
                        hlen = host_len;
                    }
                    st = 1;
                } else {
                    st = 0;
                }
            } else {
                st = FsstExtractHostEarlyExit(seg_bytes, co, cl, s_sym, s_slen, s_slen, s_has_nl,
                                              1, my_hbuf, kVNativeHostSmemCap, hoff, hlen, dec_len,
                                              pfx);
            }
            if (st == 1) {
                host_matched_le64 = true;
                if (out_host_h) out_host_h[abs_row] = HashBytes64(my_hbuf, hoff, hoff + hlen);
            } else if (st == 0) {
                full_h = FsstHashBytes64WithLen(seg_bytes, co, cl, s_sym, s_slen, dec_len);
                if (out_host_h) out_host_h[abs_row] = full_h;
            } else {
                // Arbitrarily long > 64B host/non-matching URL: exact streaming register-only hash!
                (void)host_ovf_flag;
                host_ovf_row = true;
                int st_m = 0;
                uint32_t dlen_s = 0u, dbytes_s = 0u;
                uint64_t pfx_s = 0ULL, sh = 0ULL;
                FsstHashHostStreamingDev(seg_bytes, co, cl, s_sym, s_slen, s_slen, s_has_nl, 1,
                                         st_m, dlen_s, pfx_s, dbytes_s, sh);
                dec_len = dbytes_s;
                if (out_host_h) out_host_h[abs_row] = sh;
                if (st_m == 0) full_h = sh;
            }
        } else {
            dec_len = FsstMeasureLenFast8Dev(seg_bytes + co, cl, s_slen, 1);
        }
        if (out_rlen) {
            out_rlen[abs_row] =
                host_ovf_row ? 0x7FFEu : EncodeHashIndexRowLenDev(dec_len, host_matched_le64);
        }
        if (out_full_h && (flags & kVarcharHashFlagFull)) {
            if (full_h == 0ULL) {
                full_h = FsstHashBytes64WithLen(seg_bytes, co, cl, s_sym, s_slen, dec_len);
            }
            out_full_h[abs_row] = full_h;
        }
    }
}

__global__ void BuildFlatHashIndexKernel(VNativeDevView v,
                                         const VNativeSegTile *__restrict__ tiles,
                                         uint32_t flags,
                                         uint64_t *__restrict__ out_full_h,
                                         uint64_t *__restrict__ out_host_h,
                                         uint16_t *__restrict__ out_rlen,
                                         uint8_t *__restrict__ seg_has_nl) {
    const VNativeSegTile tile = tiles[blockIdx.x];
    const VarcharNativeSegDesc seg = v.d_segs[tile.seg_idx];
    const uint32_t *idx_buf = v.d_idx + seg.idx_off;
    const uint8_t *seg_bytes = v.d_bytes + seg.bytes_off;
    const uint64_t *vwords =
        (seg.valid_kind == TQEX_VALID_BITMASK) ? (v.d_valid_bits + (seg.valid_off >> 3u)) : nullptr;

    uint32_t loc_nl = 0u;
    const uint32_t r_end = tile.start + tile.count;
    for (uint32_t r = tile.start + threadIdx.x; r < r_end; r += 256u) {
        const uint64_t abs_row = seg.row_start + static_cast<uint64_t>(r);
        const VarcharNativeRowSpan sp = VarcharNativeReadBackwards(
            seg.encoding, seg.bit_width, seg.has_symtable, seg.valid_kind, seg.num_entries,
            seg.empty_code, seg.bytes_len, nullptr, idx_buf, seg_bytes, nullptr, nullptr, vwords, r);
        if (sp.is_null) {
            if (out_full_h) out_full_h[abs_row] = 0ULL;
            if (out_host_h) out_host_h[abs_row] = 0ULL;
            if (out_rlen) out_rlen[abs_row] = 0xFFFFu;
            continue;
        }
        if (sp.len == 0u) {
            if (out_full_h) out_full_h[abs_row] = 0ULL;
            if (out_host_h) out_host_h[abs_row] = 0ULL;
            if (out_rlen) out_rlen[abs_row] = 0u;
            continue;
        }
        if (out_full_h && (flags & kVarcharHashFlagFull)) {
            out_full_h[abs_row] = HashBytes64(sp.ptr, 0u, sp.len);
        }
        bool host_matched_le64 = false;
        if (out_host_h && (flags & kVarcharHashFlagHost)) {
            bool matched = false, found_nl = false;
            const uint64_t span =
                ExtractHostSpanFastWithNlDev(sp.ptr, 0u, sp.len, matched, found_nl);
            if (found_nl) loc_nl = 1u;
            const uint32_t h0 = static_cast<uint32_t>(span >> 32u);
            const uint32_t h1 = static_cast<uint32_t>(span & 0xFFFFFFFFULL);
            host_matched_le64 = (matched && (h1 - h0) <= kVNativeHostSmemCap);
            out_host_h[abs_row] = HashBytes64(sp.ptr, h0, h1);
        }
        if (out_rlen) {
            out_rlen[abs_row] = EncodeHashIndexRowLenDev(sp.len, host_matched_le64);
        }
    }
    if (seg_has_nl && loc_nl != 0u) {
        seg_has_nl[tile.seg_idx] = 1u;
    }
}

// ============================================================================
// 6. NativeVarcharKeyAgg Kernels (8K LDS HAVING Sketch + 512 Combiner + Relaxed Min)
// ============================================================================
struct NativeKeyAggSlot {
    // 0 = empty; else (uint64_t(key_len) << 39) | (tag6 << 33) | (uint64_t(key_off) + 1ULL)
    uint64_t key_ol;
    uint64_t count;
    uint64_t len_sum;
    uint64_t min_pfx; // initialized to UINT64_MAX
    uint64_t min_ref; // 0 = unset; else PackVNativeRefTag(seg_idx, local_id, 1)
    uint64_t min_ord; // initialized to UINT64_MAX; exact 64-bit post-key order bound
};
static_assert(sizeof(NativeKeyAggSlot) == 48u, "NativeKeyAggSlot must be 48B");

struct NativeKeyAggCand {
    uint32_t key_off;
    uint32_t key_len;
    uint64_t count;
    uint64_t len_sum;
    uint64_t min_ref;
};

constexpr uint32_t kVNativeHavingSketchBits = 20u;
constexpr uint32_t kVNativeHavingSketchSize = 1u << kVNativeHavingSketchBits; // 1M * 4B = 4 MiB L2
constexpr uint32_t kVNativeHavingSketchMask = kVNativeHavingSketchSize - 1u;
constexpr uint64_t kVNativeHostOvfHash = 0xFFFFFFFFFFFFFFFFULL;

__device__ __forceinline__ uint32_t VNativeHavingBktDev(uint64_t h) {
    return static_cast<uint32_t>(h ^ (h >> 32u)) & kVNativeHavingSketchMask;
}

// Fast Pass 1 (Warm): Single sequential scan of precomputed d_host_hash[0..total_rows)
// into 4 MiB L2 sketch with 2-slot register + 512-slot packed atomic LDS combiner!
__launch_bounds__(256)
__global__ void NativeHavingSketchFlatHashKernel(const uint64_t *__restrict__ precomp_h,
                                                 uint64_t total_items,
                                                 uint32_t *__restrict__ d_sketch,
                                                 uint32_t *__restrict__ d_ovf_cnt,
                                                 const uint32_t *__restrict__ weights = nullptr) {
    constexpr uint64_t kEmptyEnt = 0xFFFFFFFF00000000ULL;
    __shared__ uint64_t s_ent[512]; // 4 KB LDS
    const uint32_t tx = threadIdx.x;
    s_ent[tx] = kEmptyEnt;
    s_ent[tx + 256u] = kEmptyEnt;
    __syncthreads();

    auto flush_lds = [&](uint32_t bkt, uint32_t add_n) {
        const uint32_t slot = bkt & 511u;
        uint64_t cur = *reinterpret_cast<const volatile uint64_t *>(&s_ent[slot]);
        uint32_t cur_b = static_cast<uint32_t>(cur >> 32u);
        uint32_t cur_c = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
        if (cur_b == bkt && cur_c >= 2u) {
            atomicAdd(reinterpret_cast<U64 *>(&s_ent[slot]), static_cast<U64>(add_n));
            return;
        }
        if (cur_b == 0xFFFFFFFFu) {
            const uint64_t des = (static_cast<uint64_t>(bkt) << 32u) | static_cast<uint64_t>(add_n);
            const uint64_t prev = atomicCAS(reinterpret_cast<U64 *>(&s_ent[slot]),
                                            static_cast<U64>(cur), static_cast<U64>(des));
            if (prev == cur) return;
            cur = prev;
            cur_b = static_cast<uint32_t>(cur >> 32u);
            cur_c = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
        }
        if (cur_b == bkt) {
            if (cur_c >= 2u) {
                atomicAdd(reinterpret_cast<U64 *>(&s_ent[slot]), static_cast<U64>(add_n));
                return;
            }
            const uint64_t des =
                (static_cast<uint64_t>(bkt) << 32u) | static_cast<uint64_t>(cur_c + add_n);
            const uint64_t prev = atomicCAS(reinterpret_cast<U64 *>(&s_ent[slot]),
                                            static_cast<U64>(cur), static_cast<U64>(des));
            if (prev == cur) return;
            if (static_cast<uint32_t>(prev >> 32u) == bkt &&
                static_cast<uint32_t>(prev & 0xFFFFFFFFULL) >= 2u) {
                atomicAdd(reinterpret_cast<U64 *>(&s_ent[slot]), static_cast<U64>(add_n));
                return;
            }
            atomicAdd(d_sketch + bkt, add_n);
            return;
        }
        if (cur_c == 1u) {
            const uint64_t des = (static_cast<uint64_t>(bkt) << 32u) | static_cast<uint64_t>(add_n);
            const uint64_t prev = atomicCAS(reinterpret_cast<U64 *>(&s_ent[slot]),
                                            static_cast<U64>(cur), static_cast<U64>(des));
            if (prev == cur) {
                atomicAdd(d_sketch + cur_b, 1u);
                return;
            }
        }
        atomicAdd(d_sketch + bkt, add_n);
    };

    const uint64_t nb = static_cast<uint64_t>(gridDim.x);
    const uint64_t raw_chunk = (total_items + nb - 1ULL) / nb;
    const uint64_t chunk = (raw_chunk + 255ULL) & ~255ULL;
    const uint64_t blk_start = static_cast<uint64_t>(blockIdx.x) * chunk;
    if (blk_start >= total_items) return;
    const uint64_t blk_end = (blk_start + chunk < total_items) ? (blk_start + chunk) : total_items;

    uint32_t rb0 = 0xFFFFFFFFu, rc0 = 0u;
    uint32_t rb1 = 0xFFFFFFFFu, rc1 = 0u;
    uint32_t rr = 0u;
    uint64_t loc_ovf = 0ULL;

    for (uint64_t i = blk_start + tx; i < blk_end; i += 256ULL) {
        const uint32_t wt = weights ? weights[i] : 1u;
        if (wt == 0u) continue;
        const uint64_t h = precomp_h[i];
        if (h == 0ULL) continue;
        if (h == kVNativeHostOvfHash) {
            loc_ovf += static_cast<uint64_t>(wt);
            continue;
        }
        const uint32_t b = VNativeHavingBktDev(h);
        if (b == rb0) {
            rc0 += wt;
        } else if (b == rb1) {
            rc1 += wt;
        } else if (rc0 == 0u) {
            rb0 = b;
            rc0 = wt;
        } else if (rc1 == 0u) {
            rb1 = b;
            rc1 = wt;
        } else if ((rc0 < rc1) | ((rc0 == rc1) & (((rr++) & 1u) == 0u))) {
            flush_lds(rb0, rc0);
            rb0 = b;
            rc0 = wt;
        } else {
            flush_lds(rb1, rc1);
            rb1 = b;
            rc1 = wt;
        }
    }

    if (rc0 > 0u) flush_lds(rb0, rc0);
    if (rc1 > 0u) flush_lds(rb1, rc1);
    __syncthreads();
    for (uint32_t k = tx; k < 512u; k += 256u) {
        const uint64_t ent = s_ent[k];
        const uint32_t fb = static_cast<uint32_t>(ent >> 32u);
        const uint32_t fc = static_cast<uint32_t>(ent & 0xFFFFFFFFULL);
        if (fb != 0xFFFFFFFFu && fc > 0u) atomicAdd(d_sketch + fb, fc);
    }
    const uint64_t blk_ovf = VNativeBlockReduceSum256U64(loc_ovf);
    if (tx == 0u && blk_ovf > 0ULL) atomicAdd(d_ovf_cnt, static_cast<uint32_t>(blk_ovf));
}

// Pass 1 (Cold): 1M-bucket L2-resident HAVING sketch with 4 KB packed LDS combiner + SMEM host buffer
// (ZERO local memory spill! Eliminates 99.99% of cold groups before Pass 2!).
template <int SegKind, bool DoHostExtract, bool UseCustomCapture = false>
__launch_bounds__(256)
__global__ void NativeKeyAggHavingSketchKernel(VNativeDevView v,
                                               const VNativeSegTile *__restrict__ tiles,
                                               uint32_t num_tiles,
                                               uint32_t *__restrict__ d_sketch,
                                               uint32_t *__restrict__ d_ovf_cnt,
                                               ::TqexDelimitedCaptureSpec cap_spec) {
    (void)cap_spec;
    constexpr uint64_t kEmptyEnt = 0xFFFFFFFF00000000ULL;
    __shared__ uint64_t s_ent[512]; // 4 KB LDS combiner
    __shared__ uint64_t s_sym[SegKind == TQEX_VNATIVE_SEG_FSST ? 256 : 1];
    __shared__ uint8_t s_slen[SegKind == TQEX_VNATIVE_SEG_FSST ? 256 : 1];
    __shared__ uint64_t s_has_nl[SegKind == TQEX_VNATIVE_SEG_FSST ? 4 : 1];
    __shared__ uint8_t
        s_hbuf[(SegKind == TQEX_VNATIVE_SEG_FSST && DoHostExtract) ? (256u * kVNativeHostSmemStride)
                                                                   : 1u]; // bank-conflict-free

    const uint32_t tx = threadIdx.x;
    s_ent[tx] = kEmptyEnt;
    s_ent[tx + 256u] = kEmptyEnt;
    __syncthreads();

    auto flush_lds = [&](uint32_t bkt, uint32_t add_n) {
        const uint32_t slot = bkt & 511u;
        uint64_t cur = *reinterpret_cast<const volatile uint64_t *>(&s_ent[slot]);
        uint32_t cur_b = static_cast<uint32_t>(cur >> 32u);
        uint32_t cur_c = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
        if (cur_b == bkt && cur_c >= 2u) {
            atomicAdd(reinterpret_cast<U64 *>(&s_ent[slot]), static_cast<U64>(add_n));
            return;
        }
        if (cur_b == 0xFFFFFFFFu) {
            const uint64_t des = (static_cast<uint64_t>(bkt) << 32u) | static_cast<uint64_t>(add_n);
            const uint64_t prev = atomicCAS(reinterpret_cast<U64 *>(&s_ent[slot]),
                                            static_cast<U64>(cur), static_cast<U64>(des));
            if (prev == cur) return;
            cur = prev;
            cur_b = static_cast<uint32_t>(cur >> 32u);
            cur_c = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
        }
        if (cur_b == bkt) {
            if (cur_c >= 2u) {
                atomicAdd(reinterpret_cast<U64 *>(&s_ent[slot]), static_cast<U64>(add_n));
                return;
            }
            const uint64_t des =
                (static_cast<uint64_t>(bkt) << 32u) | static_cast<uint64_t>(cur_c + add_n);
            const uint64_t prev = atomicCAS(reinterpret_cast<U64 *>(&s_ent[slot]),
                                            static_cast<U64>(cur), static_cast<U64>(des));
            if (prev == cur) return;
            if (static_cast<uint32_t>(prev >> 32u) == bkt &&
                static_cast<uint32_t>(prev & 0xFFFFFFFFULL) >= 2u) {
                atomicAdd(reinterpret_cast<U64 *>(&s_ent[slot]), static_cast<U64>(add_n));
                return;
            }
            atomicAdd(d_sketch + bkt, add_n);
            return;
        }
        if (cur_c == 1u) {
            const uint64_t des = (static_cast<uint64_t>(bkt) << 32u) | static_cast<uint64_t>(add_n);
            const uint64_t prev = atomicCAS(reinterpret_cast<U64 *>(&s_ent[slot]),
                                            static_cast<U64>(cur), static_cast<U64>(des));
            if (prev == cur) {
                atomicAdd(d_sketch + cur_b, 1u);
                return;
            }
        }
        atomicAdd(d_sketch + bkt, add_n);
    };

    const uint32_t tiles_per_blk = (num_tiles + gridDim.x - 1u) / gridDim.x;
    const uint32_t t_start = blockIdx.x * tiles_per_blk;
    const uint32_t t_end = (t_start < num_tiles)
                               ? ((t_start + tiles_per_blk < num_tiles) ? (t_start + tiles_per_blk)
                                                                        : num_tiles)
                               : t_start;
    uint32_t cached_fsst_id = 0xFFFFFFFFu;
    uint32_t rb0 = 0xFFFFFFFFu, rc0 = 0u;
    uint32_t rb1 = 0xFFFFFFFFu, rc1 = 0u;
    uint32_t rr = 0u;
    uint64_t loc_ovf = 0ULL;
    uint8_t *my_hbuf = (SegKind == TQEX_VNATIVE_SEG_FSST && DoHostExtract)
                           ? (s_hbuf + tx * kVNativeHostSmemStride)
                           : nullptr;

    for (uint32_t t = t_start; t < t_end; ++t) {
        const VNativeSegTile tile = tiles[t];
        const VarcharNativeSegDesc seg = v.d_segs[tile.seg_idx];

        if constexpr (SegKind == TQEX_VNATIVE_SEG_FSST) {
            if (!seg.has_symtable) continue;
            if (seg.fsst_seg_id != cached_fsst_id) {
                __syncthreads();
                const size_t fbase = static_cast<size_t>(seg.fsst_seg_id) * 256u;
                s_sym[tx] = v.d_fsst_syms[fbase + tx];
                s_slen[tx] = v.d_fsst_slens[fbase + tx];
                if (tx < 4u) {
                    s_has_nl[tx] =
                        v.d_fsst_has_nl[static_cast<size_t>(seg.fsst_seg_id) * 4u + tx];
                }
                cached_fsst_id = seg.fsst_seg_id;
                __syncthreads();
            }
        }

        const uint32_t *idx_buf = v.d_idx + seg.idx_off;
        const uint8_t *seg_bytes = v.d_bytes + seg.bytes_off;
        const uint32_t *weights = (SegKind == TQEX_VNATIVE_SEG_LOCAL_DICT)
                                      ? (v.d_local_weights + seg.weights_off)
                                      : nullptr;
        const uint32_t *coffs = (SegKind == TQEX_VNATIVE_SEG_FSST)
                                    ? (v.d_fsst_coffs + seg.fsst_row_off)
                                    : nullptr;
        const uint32_t *clens = (SegKind == TQEX_VNATIVE_SEG_FSST)
                                    ? (v.d_fsst_clens + seg.fsst_row_off)
                                    : nullptr;
        const uint64_t *vwords =
            (SegKind != TQEX_VNATIVE_SEG_LOCAL_DICT && seg.valid_kind == TQEX_VALID_BITMASK)
                ? (v.d_valid_bits + (seg.valid_off >> 3u))
                : nullptr;

        const uint32_t end_i = tile.start + tile.count;
        for (uint32_t id = tile.start + tx; id < end_i; id += 256u) {
            uint64_t h = 0ULL;
            uint32_t wt = 1u;
            if constexpr (SegKind == TQEX_VNATIVE_SEG_LOCAL_DICT) {
                wt = weights[id];
                if (wt == 0u) continue;
                const VarcharNativeRowSpan sp = VarcharNativeReadLocalDictEntry(
                    id, seg.num_entries, seg.empty_code, seg.bytes_len, idx_buf, seg_bytes);
                if (sp.is_null || sp.len == 0u) continue;
                uint32_t k0 = 0u, k1 = sp.len;
                if constexpr (DoHostExtract) {
                    const uint64_t hspan =
                        UseCustomCapture
                            ? ExtractDelimitedCaptureSpan(sp.ptr, 0u, sp.len, cap_spec)
                            : ExtractHostSpan(sp.ptr, 0u, sp.len);
                    k0 = static_cast<uint32_t>(hspan >> 32u);
                    k1 = static_cast<uint32_t>(hspan & 0xFFFFFFFFULL);
                }
                h = HashBytes64(sp.ptr, k0, k1);
            } else if constexpr (SegKind == TQEX_VNATIVE_SEG_FSST) {
                if (!ValidityBitIsValid(seg.valid_kind, vwords, id)) continue;
                const uint32_t cl = clens[id];
                if (cl == 0u) continue;
                const uint32_t co = coffs[id];
                if constexpr (DoHostExtract) {
                    uint32_t hoff = 0u, hlen = 0u, dlen = 0u;
                    uint64_t pfx = 0ULL;
                    const int st =
                        UseCustomCapture
                            ? FsstExtractDelimitedCaptureEarlyExit(
                                  seg_bytes, co, cl, s_sym, s_slen, s_slen, s_has_nl, 1, cap_spec,
                                  my_hbuf, kVNativeHostSmemCap, hoff, hlen, dlen, pfx)
                            : FsstExtractHostEarlyExit(seg_bytes, co, cl, s_sym, s_slen, s_slen,
                                                       s_has_nl, 1, my_hbuf, kVNativeHostSmemCap,
                                                       hoff, hlen, dlen, pfx);
                    if (st == 1) {
                        h = HashBytes64(my_hbuf, hoff, hoff + hlen);
                    } else if (st == 0) {
                        h = FsstHashBytes64WithLen(seg_bytes, co, cl, s_sym, s_slen, dlen);
                    } else {
                        int st_m = 0;
                        uint32_t dlen_s = 0u, dbytes_s = 0u;
                        uint64_t pfx_s = 0ULL;
                        if constexpr (UseCustomCapture) {
                            FsstHashDelimitedCaptureStreamingDev(
                                seg_bytes, co, cl, s_sym, s_slen, s_slen, s_has_nl, 1, cap_spec,
                                st_m, dlen_s, pfx_s, dbytes_s, h);
                        } else {
                            FsstHashHostStreamingDev(seg_bytes, co, cl, s_sym, s_slen, s_slen,
                                                     s_has_nl, 1, st_m, dlen_s, pfx_s, dbytes_s, h);
                        }
                    }
                } else {
                    h = FsstHashBytes64(seg_bytes, co, cl, s_sym, s_slen);
                }
            } else {
                const VarcharNativeRowSpan sp = VarcharNativeReadBackwards(
                    seg.encoding, seg.bit_width, seg.has_symtable, seg.valid_kind, seg.num_entries,
                    seg.empty_code, seg.bytes_len, nullptr, idx_buf, seg_bytes, nullptr, nullptr,
                    vwords, id);
                if (sp.is_null || sp.len == 0u) continue;
                uint32_t k0 = 0u, k1 = sp.len;
                if constexpr (DoHostExtract) {
                    const uint64_t hspan =
                        UseCustomCapture
                            ? ExtractDelimitedCaptureSpan(sp.ptr, 0u, sp.len, cap_spec)
                            : ExtractHostSpan(sp.ptr, 0u, sp.len);
                    k0 = static_cast<uint32_t>(hspan >> 32u);
                    k1 = static_cast<uint32_t>(hspan & 0xFFFFFFFFULL);
                }
                h = HashBytes64(sp.ptr, k0, k1);
            }
            const uint32_t b = VNativeHavingBktDev(h);
            if (b == rb0) {
                rc0 += wt;
            } else if (b == rb1) {
                rc1 += wt;
            } else if (rc0 == 0u) {
                rb0 = b;
                rc0 = wt;
            } else if (rc1 == 0u) {
                rb1 = b;
                rc1 = wt;
            } else if ((rc0 < rc1) | ((rc0 == rc1) & (((rr++) & 1u) == 0u))) {
                flush_lds(rb0, rc0);
                rb0 = b;
                rc0 = wt;
            } else {
                flush_lds(rb1, rc1);
                rb1 = b;
                rc1 = wt;
            }
        }
    }

    if (rc0 > 0u) flush_lds(rb0, rc0);
    if (rc1 > 0u) flush_lds(rb1, rc1);
    __syncthreads();
    for (uint32_t k = tx; k < 512u; k += 256u) {
        const uint64_t ent = s_ent[k];
        const uint32_t fb = static_cast<uint32_t>(ent >> 32u);
        const uint32_t fc = static_cast<uint32_t>(ent & 0xFFFFFFFFULL);
        if (fb != 0xFFFFFFFFu && fc > 0u) atomicAdd(d_sketch + fb, fc);
    }
    const uint64_t blk_ovf = VNativeBlockReduceSum256U64(loc_ovf);
    if (tx == 0u && blk_ovf > 0ULL) atomicAdd(d_ovf_cnt, static_cast<uint32_t>(blk_ovf));
}

__device__ __forceinline__ bool VNativeHavingIsHotDev(const uint32_t *hot_bits, uint64_t h) {
    const uint32_t bkt = VNativeHavingBktDev(h);
    return ((hot_bits[bkt >> 5u] >> (bkt & 31u)) & 1u) != 0u;
}

__launch_bounds__(256)
__global__ void CountHavingSketchHotKernel(const uint32_t *__restrict__ d_sketch, uint32_t n,
                                           uint64_t min_count_excl,
                                           uint32_t *__restrict__ out_hot_bits,
                                           uint32_t *__restrict__ out_cnt) {
    __shared__ uint32_t s_bits[8];
    const uint32_t tx = threadIdx.x;
    uint64_t loc = 0ULL;
    const uint32_t stride = gridDim.x * 256u;
    for (uint32_t base = blockIdx.x * 256u; base < n; base += stride) {
        if (out_hot_bits) {
            if (tx < 8u) s_bits[tx] = 0u;
            __syncthreads();
        }
        const uint32_t idx = base + tx;
        if (idx < n && static_cast<uint64_t>(d_sketch[idx]) > min_count_excl) {
            ++loc;
            if (out_hot_bits) {
                atomicOr(&s_bits[tx >> 5u], 1u << (tx & 31u));
            }
        }
        if (out_hot_bits) {
            __syncthreads();
            if (tx < 8u && ((base >> 5u) + tx) < ((n + 31u) >> 5u)) {
                out_hot_bits[(base >> 5u) + tx] = s_bits[tx];
            }
            __syncthreads();
        }
    }
    const uint64_t blk = VNativeBlockReduceSum256U64(loc);
    if (tx == 0u && blk > 0ULL) atomicAdd(out_cnt, static_cast<uint32_t>(blk));
}

__launch_bounds__(256)
__global__ void InitNativeKeyAggTableKernel(NativeKeyAggSlot *table, uint32_t cap) {
    const uint32_t stride = gridDim.x * 256u;
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < cap; i += stride) {
        table[i].key_ol = 0ULL;
        table[i].count = 0ULL;
        table[i].len_sum = 0ULL;
        table[i].min_pfx = 0xFFFFFFFFFFFFFFFFULL;
        table[i].min_ref = 0ULL;
        table[i].min_ord = 0xFFFFFFFFFFFFFFFFULL;
    }
}

// Exact 64-bit order-preserving rank key for matched host-extracted strings sharing the same
// group key H: strictly preserves lexicographical order across (scheme, www-prefix, first 7
// path bytes after '/') for every host H not starting with "www." (falls back safely otherwise).
// Exact bit-for-bit match to ExtractHostSpan using 8-byte aligned SWAR scan for '/' and '\n'.
__device__ __forceinline__ uint64_t ExtractHostSpanFastDev(const uint8_t *bytes, uint32_t begin,
                                                           uint32_t end) {
    uint32_t host = begin;
    uint32_t host_end = end;
    if (end - begin >= 7u && bytes[begin] == 'h' && bytes[begin + 1u] == 't' &&
        bytes[begin + 2u] == 't' && bytes[begin + 3u] == 'p') {
        uint32_t colon = begin + 4u;
        if (bytes[colon] == 's') ++colon;
        if (end - colon >= 3u && bytes[colon] == ':' && bytes[colon + 1u] == '/' &&
            bytes[colon + 2u] == '/') {
            const uint32_t first = colon + 3u;
            uint32_t slash = first;
            while (slash < end && bytes[slash] != '/') ++slash;
            if (slash > first && slash < end) {
                uint32_t path = slash + 1u;
                bool has_nl = false;
                while (path < end && (reinterpret_cast<uintptr_t>(bytes + path) & 7u) != 0u) {
                    if (bytes[path] == '\n') {
                        has_nl = true;
                        break;
                    }
                    ++path;
                }
                if (!has_nl) {
                    while (path + 8u <= end) {
                        const uint64_t w = *reinterpret_cast<const uint64_t *>(bytes + path);
                        const uint64_t x = w ^ 0x0A0A0A0A0A0A0A0AULL;
                        if (((x - 0x0101010101010101ULL) & ~x & 0x8080808080808080ULL) != 0ULL) {
                            has_nl = true;
                            break;
                        }
                        path += 8u;
                    }
                }
                if (!has_nl) {
                    while (path < end) {
                        if (bytes[path] == '\n') {
                            has_nl = true;
                            break;
                        }
                        ++path;
                    }
                }
                if (!has_nl) {
                    host = first;
                    host_end = slash;
                    if (slash - first > 4u && bytes[first] == 'w' && bytes[first + 1u] == 'w' &&
                        bytes[first + 2u] == 'w' && bytes[first + 3u] == '.') {
                        host += 4u;
                    }
                }
            }
        }
    }
    return (static_cast<uint64_t>(host) << 32u) | static_cast<uint64_t>(host_end);
}

__device__ __forceinline__ uint64_t ComputeHostMinOrdKeyDev(
    const uint8_t *host_ptr, uint32_t hlen, bool is_https, bool has_www,
    uint64_t path_pfx56, bool &out_valid) {
    if (hlen >= 4u && host_ptr[0] == 'w' && host_ptr[1] == 'w' &&
        host_ptr[2] == 'w' && host_ptr[3] == '.') {
        out_valid = false;
        return 0ULL;
    }
    const uint8_t h0 = (hlen > 0u) ? host_ptr[0] : '/';
    const uint8_t h1 = (hlen > 1u) ? host_ptr[1] : '/';
    const uint8_t h2 = (hlen > 2u) ? host_ptr[2] : '/';
    const uint8_t h3 = (hlen > 3u) ? host_ptr[3] : '/';
    const uint32_t h_be = (static_cast<uint32_t>(h0) << 24u) |
                          (static_cast<uint32_t>(h1) << 16u) |
                          (static_cast<uint32_t>(h2) << 8u) |
                          static_cast<uint32_t>(h3);
    constexpr uint32_t kWwwBe = 0x7777772Eu; // "www." big-endian
    const bool bare_lt_www = (h_be < kWwwBe);
    const uint64_t subrank =
        (is_https ? 2ULL : 0ULL) | ((has_www == bare_lt_www) ? 1ULL : 0ULL);
    out_valid = true;
    return (subrank << 56u) | (path_pfx56 & 0x00FFFFFFFFFFFFFFULL);
}

// Early-exit FSST host extractor that also captures the first 7 decoded path bytes after '/'
// (big-endian in out_path_pfx56) and scheme flag (out_is_https) before compressed-only tail scan.
__device__ __forceinline__ int FsstExtractHostAndPathPfxDev(
    const uint8_t *cbytes, uint32_t coff, uint32_t clen,
    const uint64_t *sym, const uint8_t *slen, const uint8_t *len_lut,
    const uint64_t *sym_has_nl, bool seg_has_nl, int byte_length,
    uint8_t *host_buf, uint32_t host_cap,
    uint32_t &out_host_off, uint32_t &out_host_len,
    uint32_t &out_str_len, uint64_t &out_str_pfx64,
    uint64_t &out_path_pfx56, bool &out_is_https) {
    out_host_off = 0u;
    out_host_len = 0u;
    out_str_len = 0u;
    out_str_pfx64 = 0ULL;
    out_path_pfx56 = 0ULL;
    out_is_https = false;
    if (clen == 0u) return 0;

    uint32_t phase = 0u; // 0=scheme, 1=host, 2=path, 3=failed, 4=overflow
    uint32_t scheme_pos = 0u;
    uint32_t host_len = 0u;
    uint32_t out_pos = 0u;
    uint32_t path_pos = 0u;
    uint32_t total_len = 0u;
    uint64_t pfx64 = 0ULL;
    uint64_t path_pfx56 = 0ULL;
    bool is_https = false;

    auto adv = [&](uint8_t b) {
        if (out_pos < 8u) {
            pfx64 |= static_cast<uint64_t>(b) << (56u - (out_pos << 3u));
        }
        ++out_pos;
        if (phase == 0u) {
            switch (scheme_pos) {
            case 0u: phase = (b == 'h') ? 0u : 3u; scheme_pos = 1u; break;
            case 1u: phase = (b == 't') ? 0u : 3u; scheme_pos = 2u; break;
            case 2u: phase = (b == 't') ? 0u : 3u; scheme_pos = 3u; break;
            case 3u: phase = (b == 'p') ? 0u : 3u; scheme_pos = 4u; break;
            case 4u:
                if (b == 's') {
                    is_https = true;
                    scheme_pos = 5u;
                } else if (b == ':') {
                    scheme_pos = 6u;
                } else {
                    phase = 3u;
                }
                break;
            case 5u:
                if (b == ':') scheme_pos = 6u;
                else phase = 3u;
                break;
            case 6u:
                if (b == '/') scheme_pos = 7u;
                else phase = 3u;
                break;
            default:
                if (b == '/') phase = 1u;
                else phase = 3u;
                break;
            }
        } else if (phase == 1u) {
            if (b == '/') {
                phase = (host_len > 0u) ? 2u : 3u;
            } else if (host_len < host_cap) {
                host_buf[host_len++] = b;
            } else {
                phase = 4u;
            }
        } else if (phase == 2u) {
            if (b == '\n') {
                phase = 3u;
            } else if (path_pos < 7u) {
                path_pfx56 |= static_cast<uint64_t>(b) << (48u - (path_pos << 3u));
                ++path_pos;
            }
        }
    };

    const uint8_t *p = cbytes + coff;
    uint32_t i = 0u;
    while (i < clen) {
        const uint8_t c = p[i];
        if (c == 255u) {
            if (i + 1u < clen) {
                const uint8_t x = p[i + 1u];
                total_len += byte_length ? 1u : (((x & 0xC0u) != 0x80u) ? 1u : 0u);
                adv(x);
            }
            i += 2u;
        } else {
            uint64_t w = sym[c];
            const uint32_t L = static_cast<uint32_t>(slen[c]);
            total_len += static_cast<uint32_t>(len_lut[c]);
            for (uint32_t k = 0u; k < L; ++k) {
                adv(static_cast<uint8_t>(w & 0xFFu));
                w >>= 8u;
            }
            i += 1u;
        }
        if ((phase == 2u && path_pos >= 7u) || (phase >= 3u && out_pos >= 8u)) {
            break;
        }
    }
    if (!seg_has_nl) {
        // Fast 4-byte aligned SWAR tail scan: zero sym_has_nl bit lookups, 4x fewer global loads!
        while (i < clen) {
            if (i + 4u <= clen && ((reinterpret_cast<uintptr_t>(p + i) & 3u) == 0u)) {
                const uint32_t w4 = *reinterpret_cast<const uint32_t *>(p + i);
                const uint32_t inv = ~w4;
                if (((inv - 0x01010101u) & w4 & 0x80808080u) == 0u) {
                    total_len += static_cast<uint32_t>(len_lut[w4 & 0xFFu]) +
                                 static_cast<uint32_t>(len_lut[(w4 >> 8u) & 0xFFu]) +
                                 static_cast<uint32_t>(len_lut[(w4 >> 16u) & 0xFFu]) +
                                 static_cast<uint32_t>(len_lut[w4 >> 24u]);
                    i += 4u;
                    continue;
                }
            }
            const uint8_t c = p[i];
            if (c == 255u) {
                if (i + 1u < clen) {
                    const uint8_t x = p[i + 1u];
                    if (phase == 2u && x == '\n') phase = 3u;
                    total_len += byte_length ? 1u : (((x & 0xC0u) != 0x80u) ? 1u : 0u);
                }
                i += 2u;
            } else {
                total_len += static_cast<uint32_t>(len_lut[c]);
                i += 1u;
            }
        }
    } else {
        while (i < clen) {
            const uint8_t c = p[i];
            if (c == 255u) {
                if (i + 1u < clen) {
                    const uint8_t x = p[i + 1u];
                    if (phase == 2u && x == '\n') phase = 3u;
                    total_len += byte_length ? 1u : (((x & 0xC0u) != 0x80u) ? 1u : 0u);
                }
                i += 2u;
            } else {
                if (phase == 2u && ((sym_has_nl[c >> 6u] >> (c & 63u)) & 1ULL) != 0ULL) {
                    phase = 3u;
                }
                total_len += static_cast<uint32_t>(len_lut[c]);
                i += 1u;
            }
        }
    }

    out_str_len = total_len;
    out_str_pfx64 = pfx64;
    if (phase == 4u) return -1;
    if (phase != 2u) return 0;

    out_path_pfx56 = path_pfx56;
    out_is_https = is_https;
    if (host_len > 4u && host_buf[0] == 'w' && host_buf[1] == 'w' &&
        host_buf[2] == 'w' && host_buf[3] == '.') {
        out_host_off = 4u;
        out_host_len = host_len - 4u;
    } else {
        out_host_off = 0u;
        out_host_len = host_len;
    }
    return 1;
}

__device__ __forceinline__ void UpdateSlotMinRefDev(const VNativeDevView &v,
                                                    NativeKeyAggSlot &slot,
                                                    uint64_t row_pfx, bool has_ord,
                                                    uint64_t row_ord, uint32_t seg_idx,
                                                    uint32_t local_id) {
    const uint64_t cur_pfx = VNativeAtomicLoadRelaxed(&slot.min_pfx);
    if (row_pfx > cur_pfx) return;
    if (has_ord) {
        const uint64_t cur_ord = VNativeAtomicLoadRelaxed(&slot.min_ord);
        if (row_ord > cur_ord) return;
        if (row_ord < cur_ord) {
            const uint64_t prev_ord =
                atomicMin(reinterpret_cast<U64 *>(&slot.min_ord), static_cast<U64>(row_ord));
            if (row_ord > prev_ord) return;
        }
    }
    if (row_pfx < cur_pfx) {
        const uint64_t prev_pfx =
            atomicMin(reinterpret_cast<U64 *>(&slot.min_pfx), static_cast<U64>(row_pfx));
        if (row_pfx > prev_pfx) return;
    }
    const uint64_t my_ref = PackVNativeRefTag(seg_idx, local_id, 1ULL);
    uint64_t cur_ref = VNativeAtomicLoadRelaxed(&slot.min_ref);
    while (true) {
        if (cur_ref != 0ULL) {
            if (VNativeRefsCompareDev(v, seg_idx, local_id, UnpackRefSeg(cur_ref),
                                      UnpackRefLocal(cur_ref)) >= 0) {
                return;
            }
        }
        const uint64_t obs = atomicCAS(reinterpret_cast<U64 *>(&slot.min_ref),
                                       static_cast<U64>(cur_ref), static_cast<U64>(my_ref));
        if (obs == cur_ref) return;
        cur_ref = obs;
    }
}

// 100% spin-free single-CAS flat key insertion (wave32/wave64 deadlock-free).
__device__ __forceinline__ uint32_t FindOrInsertFlatKeyDev(
    const uint8_t *ksrc, uint32_t klen, uint64_t h,
    NativeKeyAggSlot *table, uint32_t table_mask,
    uint8_t *key_arena, uint32_t key_arena_cap, uint32_t *key_pos, uint32_t *retry) {
    if (klen >= (1u << 25u)) {
        atomicOr(retry, 8u);
        return 0xFFFFFFFFu;
    }
    const uint32_t base = static_cast<uint32_t>(h ^ (h >> 32u)) & table_mask;
    const uint64_t tag6 = (h >> 58u) & 0x3FULL;
    const uint64_t cand_hi = (static_cast<uint64_t>(klen) << 6u) | tag6;
    const volatile uint8_t *v_ka = key_arena;

    uint64_t my_ol = 0ULL;
    for (uint32_t probe = 0u; probe < 1024u; ++probe) {
        const uint32_t slot_idx = (base + probe) & table_mask;
        auto &slot = table[slot_idx];
        uint64_t cur =
            __hip_atomic_load(&slot.key_ol, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        if (cur == 0ULL) {
            if (my_ol == 0ULL) {
                uint32_t pos = 0u;
                if (klen > 0u) {
                    const uint32_t alen = (klen + 7u) & ~7u;
                    pos = atomicAdd(key_pos, alen);
                    if (pos > key_arena_cap || alen > key_arena_cap - pos) {
                        atomicOr(retry, 1u);
                        return 0xFFFFFFFFu;
                    }
                    uint8_t *dst = key_arena + pos;
                    uint32_t c = 0u;
                    for (; c + 8u <= klen; c += 8u) {
                        uint64_t w;
                        __builtin_memcpy(&w, ksrc + c, 8u);
                        __builtin_memcpy(dst + c, &w, 8u);
                    }
                    for (; c < klen; ++c) dst[c] = ksrc[c];
                    __threadfence();
                }
                my_ol = (cand_hi << 33u) | (static_cast<uint64_t>(pos) + 1ULL);
            }
            const uint64_t prev = atomicCAS(reinterpret_cast<U64 *>(&slot.key_ol),
                                            static_cast<U64>(0ULL), static_cast<U64>(my_ol));
            if (prev == 0ULL) return slot_idx;
            cur = prev;
        }
        if ((cur >> 33u) == cand_hi) {
            const uint32_t soff = static_cast<uint32_t>((cur & 0x1FFFFFFFFULL) - 1ULL);
            if (klen == 0u || VolatileWordBytesEqRes(ksrc, v_ka + soff, klen)) {
                return slot_idx;
            }
        }
    }
    atomicOr(retry, 2u);
    return 0xFFFFFFFFu;
}

// 100% spin-free single-CAS FSST key insertion with L1-safe volatile equality verification.
__device__ __forceinline__ uint32_t FindOrInsertFsstFullKeyDev(
    const uint8_t *cbytes, uint32_t coff, uint32_t clen,
    const uint64_t *sym, const uint8_t *slen, uint32_t dec_len, uint64_t h,
    NativeKeyAggSlot *table, uint32_t table_mask,
    uint8_t *key_arena, uint32_t key_arena_cap, uint32_t *key_pos, uint32_t *retry) {
    if (dec_len >= (1u << 25u)) {
        atomicOr(retry, 8u);
        return 0xFFFFFFFFu;
    }
    const uint32_t base = static_cast<uint32_t>(h ^ (h >> 32u)) & table_mask;
    const uint64_t tag6 = (h >> 58u) & 0x3FULL;
    const uint64_t cand_hi = (static_cast<uint64_t>(dec_len) << 6u) | tag6;
    const volatile uint8_t *v_ka = key_arena;

    uint64_t my_ol = 0ULL;
    for (uint32_t probe = 0u; probe < 1024u; ++probe) {
        const uint32_t slot_idx = (base + probe) & table_mask;
        auto &slot = table[slot_idx];
        uint64_t cur =
            __hip_atomic_load(&slot.key_ol, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        if (cur == 0ULL) {
            if (my_ol == 0ULL) {
                uint32_t pos = 0u;
                if (dec_len > 0u) {
                    const uint32_t alen = (dec_len + 7u) & ~7u;
                    pos = atomicAdd(key_pos, alen);
                    if (pos > key_arena_cap || alen > key_arena_cap - pos) {
                        atomicOr(retry, 1u);
                        return 0xFFFFFFFFu;
                    }
                    (void)FsstDecompressTo(cbytes, coff, clen, sym, slen, key_arena, pos);
                    __threadfence();
                }
                my_ol = (cand_hi << 33u) | (static_cast<uint64_t>(pos) + 1ULL);
            }
            const uint64_t prev = atomicCAS(reinterpret_cast<U64 *>(&slot.key_ol),
                                            static_cast<U64>(0ULL), static_cast<U64>(my_ol));
            if (prev == 0ULL) return slot_idx;
            cur = prev;
        }
        if ((cur >> 33u) == cand_hi) {
            const uint32_t soff = static_cast<uint32_t>((cur & 0x1FFFFFFFFULL) - 1ULL);
            if (dec_len == 0u ||
                FsstEqualsVolatileFlat(cbytes, coff, clen, sym, slen, v_ka + soff, dec_len)) {
                return slot_idx;
            }
        }
    }
    atomicOr(retry, 2u);
    return 0xFFFFFFFFu;
}

// Zero-tail-scan FSST host extractor valid ONLY when d_row_len bit 15 guarantees exact regex
// match, zero '\n' anywhere in the string, and host_len <= host_cap. Stops immediately after '/'!
__device__ __forceinline__ bool FsstExtractHostNoTailDev(
    const uint8_t *cbytes, uint32_t coff, uint32_t clen,
    const uint64_t *sym, const uint8_t *slen,
    uint8_t *host_buf, uint32_t host_cap,
    uint32_t &out_host_off, uint32_t &out_host_len,
    uint64_t &out_str_pfx64, bool &out_is_https,
    uint32_t &out_next_i, uint32_t &out_path_pos, uint64_t &out_path_pfx56) {
    uint32_t phase = 0u; // 0=scheme, 1=host, 2=path
    uint32_t scheme_pos = 0u;
    uint32_t host_len = 0u;
    uint32_t out_pos = 0u;
    uint32_t path_pos = 0u;
    uint64_t pfx64 = 0ULL;
    uint64_t path_pfx56 = 0ULL;
    bool is_https = false;

    auto adv = [&](uint8_t b) {
        if (out_pos < 8u) {
            pfx64 |= static_cast<uint64_t>(b) << (56u - (out_pos << 3u));
        }
        ++out_pos;
        if (phase == 0u) {
            if (scheme_pos == 4u) {
                if (b == 's') {
                    is_https = true;
                    scheme_pos = 5u;
                } else {
                    scheme_pos = 6u;
                }
            } else if (scheme_pos == 7u) {
                phase = 1u;
            } else {
                ++scheme_pos;
            }
        } else if (phase == 1u) {
            if (b == '/') {
                phase = 2u;
            } else if (host_len < host_cap) {
                host_buf[host_len++] = b;
            } else {
                phase = 4u;
            }
        } else if (phase == 2u && path_pos < 7u) {
            path_pfx56 |= static_cast<uint64_t>(b) << (48u - (path_pos << 3u));
            ++path_pos;
        }
    };

    const uint8_t *p = cbytes + coff;
    uint32_t i = 0u;
    while (i < clen) {
        const uint8_t c = p[i];
        if (c == 255u) {
            if (i + 1u < clen) adv(p[i + 1u]);
            i += 2u;
        } else {
            uint64_t w = sym[c];
            const uint32_t L = static_cast<uint32_t>(slen[c]);
            for (uint32_t k = 0u; k < L; ++k) {
                adv(static_cast<uint8_t>(w & 0xFFu));
                w >>= 8u;
            }
            i += 1u;
        }
        if (phase >= 2u) break;
    }
    if (phase != 2u || host_len == 0u) return false;
    out_str_pfx64 = pfx64;
    out_is_https = is_https;
    out_next_i = i;
    out_path_pos = path_pos;
    out_path_pfx56 = path_pfx56;
    if (host_len > 4u && host_buf[0] == 'w' && host_buf[1] == 'w' &&
        host_buf[2] == 'w' && host_buf[3] == '.') {
        out_host_off = 4u;
        out_host_len = host_len - 4u;
    } else {
        out_host_off = 0u;
        out_host_len = host_len;
    }
    return true;
}

__device__ __forceinline__ void FsstFinishPathPfx56Dev(
    const uint8_t *cbytes, uint32_t coff, uint32_t clen, uint32_t start_i,
    const uint64_t *sym, const uint8_t *slen, uint32_t &path_pos, uint64_t &path_pfx56) {
    const uint8_t *p = cbytes + coff;
    uint32_t i = start_i;
    while (i < clen && path_pos < 7u) {
        const uint8_t c = p[i];
        if (c == 255u) {
            if (i + 1u < clen) {
                path_pfx56 |= static_cast<uint64_t>(p[i + 1u]) << (48u - (path_pos << 3u));
                ++path_pos;
            }
            i += 2u;
        } else {
            uint64_t w = sym[c];
            const uint32_t L = static_cast<uint32_t>(slen[c]);
            for (uint32_t k = 0u; k < L && path_pos < 7u; ++k) {
                path_pfx56 |= static_cast<uint64_t>(w & 0xFFu) << (48u - (path_pos << 3u));
                w >>= 8u;
                ++path_pos;
            }
            i += 1u;
        }
    }
}

__device__ __forceinline__ bool FsstFinishPathPfx56EarlyDev(
    const uint8_t *cbytes, uint32_t coff, uint32_t clen, uint32_t start_i,
    const uint64_t *sym, const uint8_t *slen, uint32_t &path_pos, uint64_t &path_pfx56,
    bool has_ord, uint64_t subrank_ord, uint64_t cur_ord) {
    const uint8_t *p = cbytes + coff;
    uint32_t i = start_i;
    while (i < clen && path_pos < 7u) {
        const uint8_t c = p[i];
        if (c == 255u) {
            if (i + 1u < clen) {
                path_pfx56 |= static_cast<uint64_t>(p[i + 1u]) << (48u - (path_pos << 3u));
                ++path_pos;
                if (has_ord && (subrank_ord | path_pfx56) > cur_ord) return false;
            }
            i += 2u;
        } else {
            uint64_t w = sym[c];
            const uint32_t L = static_cast<uint32_t>(slen[c]);
            for (uint32_t k = 0u; k < L && path_pos < 7u; ++k) {
                path_pfx56 |= static_cast<uint64_t>(w & 0xFFu) << (48u - (path_pos << 3u));
                w >>= 8u;
                ++path_pos;
            }
            if (has_ord && (subrank_ord | path_pfx56) > cur_ord) return false;
            i += 1u;
        }
    }
    return true;
}

// Register-only, zero-SMEM FSST host verifier valid ONLY when d_row_len bit 15 guarantees exact
// regex match, zero '\n', and host_len <= 64. Compares directly against L1-cached key_arena bytes
// and stops immediately on first mismatch or right after '/'.
template <bool ComputeMin>
__device__ __forceinline__ bool FsstVerifyHostNoTailDev(
    const uint8_t *cbytes, uint32_t coff, uint32_t clen,
    const uint64_t *sym, const uint8_t *slen,
    const uint8_t *exp_key, uint32_t exp_hlen,
    bool &out_is_https, bool &out_has_www,
    uint32_t &out_next_i, uint32_t &out_path_pos, uint64_t &out_path_pfx56) {
    uint32_t phase = 0u; // 0=scheme, 1=host, 2=path
    uint32_t scheme_pos = 0u;
    uint32_t raw_hlen = 0u;
    uint32_t matched = 0u;
    uint32_t h4 = 0u;
    bool is_https = false;
    bool has_www = false;
    uint32_t path_pos = 0u;
    uint64_t path_pfx56 = 0ULL;

    auto adv = [&](uint8_t b) -> bool {
        if (phase == 0u) {
            if (scheme_pos == 4u) {
                if (b == 's') {
                    is_https = true;
                    scheme_pos = 5u;
                } else {
                    scheme_pos = 6u;
                }
            } else if (scheme_pos == 7u) {
                phase = 1u;
            } else {
                ++scheme_pos;
            }
            return true;
        }
        if (phase == 1u) {
            if (b == '/') {
                if (raw_hlen <= 4u) {
                    if (raw_hlen != exp_hlen) return false;
                    has_www = false;
                    for (uint32_t j = 0u; j < raw_hlen; ++j) {
                        if (exp_key[j] != static_cast<uint8_t>((h4 >> (j << 3u)) & 0xFFu)) {
                            return false;
                        }
                    }
                    phase = 2u;
                    return true;
                }
                if (matched != exp_hlen) return false;
                phase = 2u;
                return true;
            }
            if (raw_hlen < 4u) {
                h4 |= static_cast<uint32_t>(b) << (raw_hlen << 3u);
                ++raw_hlen;
                return true;
            }
            if (raw_hlen == 4u) {
                if (h4 == 0x2E777777u) {
                    has_www = true;
                    if (exp_hlen == 0u || exp_key[0] != b) return false;
                    matched = 1u;
                } else {
                    has_www = false;
                    if (exp_hlen < 5u ||
                        exp_key[0] != static_cast<uint8_t>(h4 & 0xFFu) ||
                        exp_key[1] != static_cast<uint8_t>((h4 >> 8u) & 0xFFu) ||
                        exp_key[2] != static_cast<uint8_t>((h4 >> 16u) & 0xFFu) ||
                        exp_key[3] != static_cast<uint8_t>(h4 >> 24u) ||
                        exp_key[4] != b) {
                        return false;
                    }
                    matched = 5u;
                }
                raw_hlen = 5u;
                return true;
            }
            if (matched >= exp_hlen || exp_key[matched] != b) return false;
            ++matched;
            ++raw_hlen;
            return true;
        }
        if constexpr (ComputeMin) {
            if (path_pos < 7u) {
                path_pfx56 |= static_cast<uint64_t>(b) << (48u - (path_pos << 3u));
                ++path_pos;
            }
        }
        return true;
    };

    const uint8_t *p = cbytes + coff;
    uint32_t i = 0u;
    while (i < clen) {
        const uint8_t c = p[i];
        if (c == 255u) {
            if (i + 1u < clen) {
                if (!adv(p[i + 1u])) return false;
            }
            i += 2u;
        } else {
            uint64_t w = sym[c];
            const uint32_t L = static_cast<uint32_t>(slen[c]);
            for (uint32_t k = 0u; k < L; ++k) {
                if (!adv(static_cast<uint8_t>(w & 0xFFu))) return false;
                w >>= 8u;
            }
            i += 1u;
        }
        if (phase == 2u) break;
    }
    if (phase != 2u) return false;
    out_is_https = is_https;
    out_has_www = has_www;
    out_next_i = i;
    out_path_pos = path_pos;
    out_path_pfx56 = path_pfx56;
    return true;
}

template <bool ComputeMin>
__device__ __noinline__ uint32_t FsstWarmHostSlowInsertDev(
    const VNativeDevView &v, uint32_t seg_idx, uint32_t r,
    const uint8_t *seg_bytes, uint32_t co, uint32_t cl,
    const uint64_t *s_sym, const uint8_t *s_slen,
    uint64_t ph, uint32_t slot_b, uint32_t *s_slot,
    NativeKeyAggSlot *table, uint32_t table_mask,
    uint8_t *key_arena, uint32_t key_arena_cap, uint32_t *key_pos, uint32_t *retry) {
    uint8_t lbuf[kVNativeHostSmemStride];
    uint32_t hoff = 0u, hlen = 0u, next_i = 0u, path_pos = 0u;
    uint64_t row_pfx = 0ULL, path_pfx56 = 0ULL;
    bool is_https = false;
    if (!FsstExtractHostNoTailDev(seg_bytes, co, cl, s_sym, s_slen, lbuf, kVNativeHostSmemCap,
                                  hoff, hlen, row_pfx, is_https, next_i, path_pos, path_pfx56)) {
        return 0xFFFFFFFFu;
    }
    const uint32_t slot_idx = FindOrInsertFlatKeyDev(
        lbuf + hoff, hlen, ph, table, table_mask, key_arena, key_arena_cap, key_pos, retry);
    if (slot_idx == 0xFFFFFFFFu) return 0xFFFFFFFFu;
    if (*static_cast<const volatile uint32_t *>(&s_slot[slot_b]) == 0xFFFFFFFFu) {
        (void)atomicCAS(&s_slot[slot_b], 0xFFFFFFFFu, slot_idx);
    }
    if constexpr (ComputeMin) {
        bool has_ord = false;
        const uint64_t subrank_ord =
            ComputeHostMinOrdKeyDev(lbuf + hoff, hlen, is_https, hoff == 4u, 0ULL, has_ord);
        const uint64_t cur_ord = VNativeAtomicLoadRelaxed(&table[slot_idx].min_ord);
        if (!has_ord || subrank_ord <= cur_ord) {
            if (path_pos == 0u || !has_ord || (subrank_ord | path_pfx56) <= cur_ord) {
                if (path_pos >= 7u ||
                    FsstFinishPathPfx56EarlyDev(seg_bytes, co, cl, next_i, s_sym, s_slen, path_pos,
                                                path_pfx56, has_ord, subrank_ord, cur_ord)) {
                    const uint64_t row_ord = subrank_ord | path_pfx56;
                    if (!has_ord || row_ord <= cur_ord) {
                        UpdateSlotMinRefDev(v, table[slot_idx], row_pfx, has_ord, row_ord,
                                            seg_idx, r);
                    }
                }
            }
        }
    }
    return slot_idx;
}

template <bool ComputeMin>
__device__ __noinline__ uint32_t FsstWarmOvfFallbackDev(
    const VNativeDevView &v, uint32_t seg_idx, uint32_t r,
    const uint8_t *seg_bytes, uint32_t co, uint32_t cl,
    const uint64_t *s_sym, const uint8_t *s_slen, const uint64_t *s_has_nl, bool seg_has_nl,
    uint64_t ph, const uint32_t *having_hot_bits,
    NativeKeyAggSlot *table, uint32_t table_mask,
    uint8_t *key_arena, uint32_t key_arena_cap, uint32_t *key_pos,
    uint32_t *unmatched_seen,
    VNativeRefItem *ovf_refs, uint32_t max_ovf_refs, uint32_t *ovf_cnt, uint32_t *retry,
    uint32_t &out_rlen, uint32_t &out_slot_b) {
    uint8_t lbuf[kVNativeHostSmemStride];
    uint32_t hoff = 0u, hlen = 0u, rlen = 0u;
    uint64_t row_pfx = 0ULL, path_pfx56 = 0ULL;
    bool is_https = false;
    int st = 0;
    if constexpr (ComputeMin) {
        st = FsstExtractHostAndPathPfxDev(seg_bytes, co, cl, s_sym, s_slen, s_slen, s_has_nl,
                                          seg_has_nl, 1, lbuf, kVNativeHostSmemCap, hoff, hlen,
                                          rlen, row_pfx, path_pfx56, is_https);
    } else {
        st = FsstExtractHostEarlyExit(seg_bytes, co, cl, s_sym, s_slen, s_slen, s_has_nl, 1, lbuf,
                                      kVNativeHostSmemCap, hoff, hlen, rlen, row_pfx);
    }
    if (st == 1) {
        const uint64_t h = (ph != 0ULL && ph != kVNativeHostOvfHash)
                               ? ph
                               : HashBytes64(lbuf, hoff, hoff + hlen);
        if (having_hot_bits && !VNativeHavingIsHotDev(having_hot_bits, h)) return 0xFFFFFFFFu;
        const uint32_t slot_idx = FindOrInsertFlatKeyDev(
            lbuf + hoff, hlen, h, table, table_mask, key_arena, key_arena_cap, key_pos, retry);
        if (slot_idx == 0xFFFFFFFFu) return 0xFFFFFFFFu;
        out_rlen = rlen;
        out_slot_b = static_cast<uint32_t>(h ^ (h >> 32u)) & 255u;
        if constexpr (ComputeMin) {
            bool has_ord = false;
            const uint64_t row_ord =
                ComputeHostMinOrdKeyDev(lbuf + hoff, hlen, is_https, hoff == 4u, path_pfx56, has_ord);
            UpdateSlotMinRefDev(v, table[slot_idx], row_pfx, has_ord, row_ord, seg_idx, r);
        }
        return slot_idx;
    }
    if (st == 0) {
        const uint64_t h = (ph != 0ULL && ph != kVNativeHostOvfHash)
                               ? ph
                               : FsstHashBytes64WithLen(seg_bytes, co, cl, s_sym, s_slen, rlen);
        if (having_hot_bits && !VNativeHavingIsHotDev(having_hot_bits, h)) return 0xFFFFFFFFu;
        const uint32_t slot_idx = FindOrInsertFsstFullKeyDev(
            seg_bytes, co, cl, s_sym, s_slen, rlen, h, table, table_mask, key_arena,
            key_arena_cap, key_pos, retry);
        if (slot_idx == 0xFFFFFFFFu) return 0xFFFFFFFFu;
        out_rlen = rlen;
        out_slot_b = static_cast<uint32_t>(h ^ (h >> 32u)) & 255u;
        if constexpr (ComputeMin) {
            const uint32_t widx = slot_idx >> 5u;
            const uint32_t wbit = 1u << (slot_idx & 31u);
            if ((VNativeAtomicLoadRelaxed(&unmatched_seen[widx]) & wbit) == 0u &&
                (atomicOr(&unmatched_seen[widx], wbit) & wbit) == 0u) {
                UpdateSlotMinRefDev(v, table[slot_idx], row_pfx, false, 0ULL, seg_idx, r);
            }
        }
        return slot_idx;
    }
    int st_m = 0;
    uint32_t dec_bytes = 0u;
    uint64_t sh = 0ULL;
    FsstHashHostStreamingDev(seg_bytes, co, cl, s_sym, s_slen, s_slen, s_has_nl, 1, st_m, rlen,
                             row_pfx, dec_bytes, sh);
    if (having_hot_bits && !VNativeHavingIsHotDev(having_hot_bits, sh)) return 0xFFFFFFFFu;
    if (st_m == 0) {
        const uint32_t slot_idx = FindOrInsertFsstFullKeyDev(
            seg_bytes, co, cl, s_sym, s_slen, dec_bytes, sh, table, table_mask, key_arena,
            key_arena_cap, key_pos, retry);
        if (slot_idx == 0xFFFFFFFFu) return 0xFFFFFFFFu;
        out_rlen = rlen;
        out_slot_b = static_cast<uint32_t>(sh ^ (sh >> 32u)) & 255u;
        if constexpr (ComputeMin) {
            const uint32_t widx = slot_idx >> 5u;
            const uint32_t wbit = 1u << (slot_idx & 31u);
            if ((VNativeAtomicLoadRelaxed(&unmatched_seen[widx]) & wbit) == 0u &&
                (atomicOr(&unmatched_seen[widx], wbit) & wbit) == 0u) {
                UpdateSlotMinRefDev(v, table[slot_idx], row_pfx, false, 0ULL, seg_idx, r);
            }
        }
        return slot_idx;
    }
    const uint32_t pos = atomicAdd(ovf_cnt, 1u);
    if (pos < max_ovf_refs) {
        ovf_refs[pos] = {seg_idx, r};
    } else {
        atomicOr(retry, 4u);
    }
    return 0xFFFFFFFFu;
}

// High-occupancy (7.3 KB SMEM, zero s_hbuf!) warm FSST host-extract kernel.
// Uses precomputed d_host_hash + d_row_len bit 15 for register-only host verification (st==1),
// SMEM-cached L1 FsstEqualsFlat + single-shot min_ref update (st==0), and cold __noinline__
// fallback for initial key inserts and rare >64B hostnames / >=32KB strings.
template <bool ComputeMin>
__launch_bounds__(256)
__global__ void NativeKeyAggFsstWarmHostKernel(VNativeDevView v,
                                               const VNativeSegTile *__restrict__ tiles,
                                               uint32_t num_tiles,
                                               const uint64_t *__restrict__ precomp_h,
                                               const uint16_t *__restrict__ precomp_len,
                                               const uint32_t *__restrict__ having_hot_bits,
                                               NativeKeyAggSlot *__restrict__ table,
                                               uint32_t table_mask,
                                               uint8_t *__restrict__ key_arena,
                                               uint32_t key_arena_cap,
                                               uint32_t *__restrict__ key_pos,
                                               uint32_t *__restrict__ unmatched_seen,
                                               VNativeRefItem *__restrict__ ovf_refs,
                                               uint32_t max_ovf_refs,
                                               uint32_t *__restrict__ ovf_cnt,
                                               uint32_t *__restrict__ tile_cursor,
                                               uint32_t *__restrict__ retry) {
    __shared__ uint64_t s_sym[256];
    __shared__ uint8_t s_slen[256];
    __shared__ uint64_t s_has_nl[4];
    __shared__ uint32_t s_slot[256];
    __shared__ uint64_t s_cnt[256];
    __shared__ uint64_t s_lsum[256];
    __shared__ uint32_t s_tbase;

    const uint32_t tx = threadIdx.x;
    s_slot[tx] = 0xFFFFFFFFu;
    s_cnt[tx] = 0ULL;
    s_lsum[tx] = 0ULL;
    __syncthreads();

    uint32_t cached_fsst_id = 0xFFFFFFFFu;
    bool seg_has_nl = true;
    uint32_t reg_slot = 0xFFFFFFFFu;
    uint32_t reg_b = 0u;
    uint64_t reg_cnt = 0ULL;
    uint64_t reg_lsum = 0ULL;

    auto flush_reg = [&]() {
        if (reg_slot == 0xFFFFFFFFu || reg_cnt == 0ULL) return;
        const uint32_t cur_s = *static_cast<const volatile uint32_t *>(&s_slot[reg_b]);
        if (cur_s == reg_slot) {
            atomicAdd(reinterpret_cast<U64 *>(&s_cnt[reg_b]), static_cast<U64>(reg_cnt));
            atomicAdd(reinterpret_cast<U64 *>(&s_lsum[reg_b]), static_cast<U64>(reg_lsum));
        } else {
            atomicAdd(reinterpret_cast<U64 *>(&table[reg_slot].count), static_cast<U64>(reg_cnt));
            atomicAdd(reinterpret_cast<U64 *>(&table[reg_slot].len_sum),
                      static_cast<U64>(reg_lsum));
        }
        reg_slot = 0xFFFFFFFFu;
        reg_cnt = 0ULL;
        reg_lsum = 0ULL;
    };

    while (true) {
        __syncthreads();
        if (tx == 0u) s_tbase = atomicAdd(tile_cursor, 2u);
        __syncthreads();
        const uint32_t t_start = s_tbase;
        if (t_start >= num_tiles) break;
        const uint32_t t_end = (t_start + 2u < num_tiles) ? (t_start + 2u) : num_tiles;
        for (uint32_t t = t_start; t < t_end; ++t) {
            const VNativeSegTile tile = tiles[t];
            const VarcharNativeSegDesc seg = v.d_segs[tile.seg_idx];
            if (!seg.has_symtable) continue;
            if (seg.fsst_seg_id != cached_fsst_id) {
                __syncthreads();
                const size_t fbase = static_cast<size_t>(seg.fsst_seg_id) * 256u;
                s_sym[tx] = v.d_fsst_syms[fbase + tx];
                s_slen[tx] = v.d_fsst_slens[fbase + tx];
                if (tx < 4u) {
                    s_has_nl[tx] = v.d_fsst_has_nl[static_cast<size_t>(seg.fsst_seg_id) * 4u + tx];
                }
                cached_fsst_id = seg.fsst_seg_id;
                __syncthreads();
                seg_has_nl = ((s_has_nl[0] | s_has_nl[1] | s_has_nl[2] | s_has_nl[3]) != 0ULL);
            }

            const uint8_t *seg_bytes = v.d_bytes + seg.bytes_off;
            const uint32_t *coffs = v.d_fsst_coffs + seg.fsst_row_off;
            const uint32_t *clens = v.d_fsst_clens + seg.fsst_row_off;

            const uint32_t r_end = tile.start + tile.count;
            for (uint32_t r = tile.start + tx; r < r_end; r += 256u) {
                const uint64_t abs_row = seg.row_start + static_cast<uint64_t>(r);
                const uint64_t ph = precomp_h[abs_row];
                if (ph == 0ULL) continue;
                if (having_hot_bits && ph != kVNativeHostOvfHash &&
                    !VNativeHavingIsHotDev(having_hot_bits, ph)) {
                    continue;
                }
                const uint16_t raw_len = precomp_len[abs_row];
                if (raw_len == 0u || raw_len == 0xFFFFu) continue;
                const uint32_t cl = clens[r];
                if (cl == 0u) continue;
                const uint32_t co = coffs[r];

                uint32_t slot_idx = 0xFFFFFFFFu;
                uint32_t slot_b = static_cast<uint32_t>(ph ^ (ph >> 32u)) & 255u;
                uint32_t rlen = 0u;

                if ((raw_len & 0x8000u) != 0u && ph != kVNativeHostOvfHash) {
                    // Case A: Verified regex match (st==1), zero '\n', host <= 64B, exact byte len.
                    rlen = static_cast<uint32_t>(raw_len & 0x7FFFu);
                    const uint32_t cs = *static_cast<const volatile uint32_t *>(&s_slot[slot_b]);
                    if (cs != 0xFFFFFFFFu) {
                        const uint64_t col_v = VNativeAtomicLoadRelaxed(&table[cs].key_ol);
                        if (((col_v >> 33u) & 0x3FULL) == ((ph >> 58u) & 0x3FULL)) {
                            const uint32_t exp_hlen = static_cast<uint32_t>(col_v >> 39u);
                            const uint32_t soff =
                                static_cast<uint32_t>((col_v & 0x1FFFFFFFFULL) - 1ULL);
                            const uint8_t *exp_key = key_arena + soff;
                            bool is_https = false, has_www = false;
                            uint32_t next_i = 0u, path_pos = 0u;
                            uint64_t path_pfx56 = 0ULL;
                            if (FsstVerifyHostNoTailDev<ComputeMin>(
                                    seg_bytes, co, cl, s_sym, s_slen, exp_key, exp_hlen,
                                    is_https, has_www, next_i, path_pos, path_pfx56)) {
                                slot_idx = cs;
                                if constexpr (ComputeMin) {
                                    bool has_ord = false;
                                    const uint64_t subrank_ord = ComputeHostMinOrdKeyDev(
                                        exp_key, exp_hlen, is_https, has_www, 0ULL, has_ord);
                                    const uint64_t cur_ord =
                                        VNativeAtomicLoadRelaxed(&table[slot_idx].min_ord);
                                    if (!has_ord || subrank_ord <= cur_ord) {
                                        if (path_pos == 0u || !has_ord ||
                                            (subrank_ord | path_pfx56) <= cur_ord) {
                                            if (path_pos >= 7u ||
                                                FsstFinishPathPfx56EarlyDev(
                                                    seg_bytes, co, cl, next_i, s_sym, s_slen,
                                                    path_pos, path_pfx56, has_ord, subrank_ord,
                                                    cur_ord)) {
                                                const uint64_t row_ord = subrank_ord | path_pfx56;
                                                if (!has_ord || row_ord <= cur_ord) {
                                                    const uint64_t row_pfx =
                                                        is_https
                                                            ? 0x68747470733A2F2FULL
                                                            : (0x687474703A2F2F00ULL |
                                                               static_cast<uint64_t>(
                                                                   has_www ? 'w' : exp_key[0]));
                                                    UpdateSlotMinRefDev(v, table[slot_idx],
                                                                        row_pfx, has_ord, row_ord,
                                                                        tile.seg_idx, r);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if (slot_idx == 0xFFFFFFFFu) {
                        slot_idx = FsstWarmHostSlowInsertDev<ComputeMin>(
                            v, tile.seg_idx, r, seg_bytes, co, cl, s_sym, s_slen, ph, slot_b,
                            s_slot, table, table_mask, key_arena, key_arena_cap, key_pos, retry);
                        if (slot_idx == 0xFFFFFFFFu) continue;
                    }
                } else if (raw_len < 0x7FFEu && ph != kVNativeHostOvfHash) {
                    // Case B: Verified regex non-match (st==0), exact byte len, full-string key!
                    rlen = static_cast<uint32_t>(raw_len);
                    const uint64_t cand_hi =
                        (static_cast<uint64_t>(rlen) << 6u) | ((ph >> 58u) & 0x3FULL);
                    const uint32_t cs = *static_cast<const volatile uint32_t *>(&s_slot[slot_b]);
                    if (cs != 0xFFFFFFFFu) {
                        const uint64_t col_v = VNativeAtomicLoadRelaxed(&table[cs].key_ol);
                        if ((col_v >> 33u) == cand_hi) {
                            const uint32_t soff =
                                static_cast<uint32_t>((col_v & 0x1FFFFFFFFULL) - 1ULL);
                            if (FsstEqualsFlat(seg_bytes, co, cl, s_sym, s_slen,
                                               key_arena + soff, rlen)) {
                                slot_idx = cs;
                            }
                        }
                    }
                    if (slot_idx == 0xFFFFFFFFu) {
                        slot_idx = FindOrInsertFsstFullKeyDev(
                            seg_bytes, co, cl, s_sym, s_slen, rlen, ph, table, table_mask,
                            key_arena, key_arena_cap, key_pos, retry);
                        if (slot_idx == 0xFFFFFFFFu) continue;
                        if (cs == 0xFFFFFFFFu) {
                            (void)atomicCAS(&s_slot[slot_b], 0xFFFFFFFFu, slot_idx);
                        }
                    }
                    if constexpr (ComputeMin) {
                        // All st==0 rows in slot_idx have identical bytes; update MIN at most once!
                        const uint32_t widx = slot_idx >> 5u;
                        const uint32_t wbit = 1u << (slot_idx & 31u);
                        if ((VNativeAtomicLoadRelaxed(&unmatched_seen[widx]) & wbit) == 0u &&
                            (atomicOr(&unmatched_seen[widx], wbit) & wbit) == 0u) {
                            const uint64_t row_pfx =
                                FsstPrefix64(seg_bytes, co, cl, s_sym, s_slen);
                            UpdateSlotMinRefDev(v, table[slot_idx], row_pfx, false, 0ULL,
                                                tile.seg_idx, r);
                        }
                    }
                } else {
                    // Case C: Rare >64B hostname or >=32KB string exact fallback.
                    slot_idx = FsstWarmOvfFallbackDev<ComputeMin>(
                        v, tile.seg_idx, r, seg_bytes, co, cl, s_sym, s_slen, s_has_nl,
                        seg_has_nl, ph, having_hot_bits, table, table_mask, key_arena,
                        key_arena_cap, key_pos, unmatched_seen, ovf_refs, max_ovf_refs, ovf_cnt,
                        retry, rlen, slot_b);
                    if (slot_idx == 0xFFFFFFFFu) continue;
                }

                if (slot_idx == reg_slot) {
                    reg_cnt += 1ULL;
                    reg_lsum += static_cast<uint64_t>(rlen);
                } else {
                    flush_reg();
                    reg_slot = slot_idx;
                    reg_b = slot_b;
                    reg_cnt = 1ULL;
                    reg_lsum = static_cast<uint64_t>(rlen);
                }
            }
        }
    }

    flush_reg();
    __syncthreads();
    const uint32_t fs = s_slot[tx];
    if (fs != 0xFFFFFFFFu && s_cnt[tx] > 0ULL) {
        atomicAdd(reinterpret_cast<U64 *>(&table[fs].count), static_cast<U64>(s_cnt[tx]));
        atomicAdd(reinterpret_cast<U64 *>(&table[fs].len_sum), static_cast<U64>(s_lsum[tx]));
    }
}

template <bool IsLocalDict, bool ComputeMin, bool UseCustomCapture = false>
__launch_bounds__(256)
__global__ void NativeKeyAggFlatOrDictKernel(VNativeDevView v,
                                             const VNativeSegTile *__restrict__ tiles,
                                             uint32_t num_tiles,
                                             int do_host_extract, int byte_length,
                                             const uint64_t *__restrict__ precomp_h,
                                             const uint16_t *__restrict__ precomp_len,
                                             const uint8_t *__restrict__ seg_has_nl,
                                             int has_host_len_flag,
                                             const uint32_t *__restrict__ having_hot_bits,
                                             NativeKeyAggSlot *__restrict__ table,
                                             uint32_t table_mask,
                                             uint8_t *__restrict__ key_arena,
                                             uint32_t key_arena_cap,
                                             uint32_t *__restrict__ key_pos,
                                             uint32_t *__restrict__ unmatched_seen,
                                             uint32_t *__restrict__ tile_cursor,
                                             uint32_t *__restrict__ retry,
                                             ::TqexDelimitedCaptureSpec cap_spec) {
    (void)cap_spec;
    __shared__ uint32_t s_slot[256];
    __shared__ uint64_t s_cnt[256];
    __shared__ uint64_t s_lsum[256];
    __shared__ uint32_t s_tbase;

    const uint32_t tx = threadIdx.x;
    s_slot[tx] = 0xFFFFFFFFu;
    s_cnt[tx] = 0ULL;
    s_lsum[tx] = 0ULL;
    __syncthreads();

    uint32_t reg_slot = 0xFFFFFFFFu;
    uint32_t reg_b = 0u;
    uint64_t reg_cnt = 0ULL;
    uint64_t reg_lsum = 0ULL;
    auto flush_reg = [&]() {
        if (reg_slot == 0xFFFFFFFFu || reg_cnt == 0ULL) return;
        const uint32_t cur_s = *static_cast<const volatile uint32_t *>(&s_slot[reg_b]);
        if (cur_s == reg_slot) {
            atomicAdd(reinterpret_cast<U64 *>(&s_cnt[reg_b]), static_cast<U64>(reg_cnt));
            atomicAdd(reinterpret_cast<U64 *>(&s_lsum[reg_b]), static_cast<U64>(reg_lsum));
        } else {
            atomicAdd(reinterpret_cast<U64 *>(&table[reg_slot].count), static_cast<U64>(reg_cnt));
            atomicAdd(reinterpret_cast<U64 *>(&table[reg_slot].len_sum),
                      static_cast<U64>(reg_lsum));
        }
        reg_slot = 0xFFFFFFFFu;
        reg_cnt = 0ULL;
        reg_lsum = 0ULL;
    };

    while (true) {
        __syncthreads();
        if (tx == 0u) s_tbase = atomicAdd(tile_cursor, 4u);
        __syncthreads();
        const uint32_t t_start = s_tbase;
        if (t_start >= num_tiles) break;
        const uint32_t t_end = (t_start + 4u < num_tiles) ? (t_start + 4u) : num_tiles;
        for (uint32_t t = t_start; t < t_end; ++t) {
        const VNativeSegTile tile = tiles[t];
        const VarcharNativeSegDesc seg = v.d_segs[tile.seg_idx];
        const uint32_t *idx_buf = v.d_idx + seg.idx_off;
        const uint8_t *seg_bytes = v.d_bytes + seg.bytes_off;
        const uint32_t *weights = IsLocalDict ? (v.d_local_weights + seg.weights_off) : nullptr;
        const uint64_t *vwords =
            (!IsLocalDict && seg.valid_kind == TQEX_VALID_BITMASK)
                ? (v.d_valid_bits + (seg.valid_off >> 3u))
                : nullptr;
        const bool seg_no_nl = (seg_has_nl != nullptr && seg_has_nl[tile.seg_idx] == 0u);

        const uint32_t end_i = tile.start + tile.count;
        for (uint32_t id = tile.start + tx; id < end_i; id += 256u) {
            uint64_t ph = 0ULL;
            uint16_t raw_len = 0u;
            uint64_t wt = 1ULL;
            if constexpr (IsLocalDict) {
                const uint32_t w32 = weights[id];
                if (w32 == 0u) continue;
                wt = static_cast<uint64_t>(w32);
            }
            if (precomp_h) {
                const uint64_t h_idx = IsLocalDict ? (seg.weights_off + static_cast<uint64_t>(id))
                                                   : (seg.row_start + static_cast<uint64_t>(id));
                ph = precomp_h[h_idx];
                if (ph == 0ULL) continue;
                if (having_hot_bits && ph != kVNativeHostOvfHash &&
                    !VNativeHavingIsHotDev(having_hot_bits, ph)) {
                    continue;
                }
                if (precomp_len) raw_len = precomp_len[h_idx];
            }
            VarcharNativeRowSpan sp{};
            if constexpr (IsLocalDict) {
                sp = VarcharNativeReadLocalDictEntry(id, seg.num_entries, seg.empty_code,
                                                     seg.bytes_len, idx_buf, seg_bytes);
            } else {
                sp = VarcharNativeReadBackwards(
                    seg.encoding, seg.bit_width, seg.has_symtable,
                    precomp_h ? TQEX_VALID_ALL_VALID : seg.valid_kind, seg.num_entries,
                    seg.empty_code, seg.bytes_len, nullptr, idx_buf, seg_bytes, nullptr, nullptr,
                    precomp_h ? nullptr : vwords, id);
            }
            if (sp.is_null || sp.len == 0u) continue;

            uint32_t k0 = 0u, k1 = sp.len;
            bool custom_matched = false;
            (void)custom_matched;
            if constexpr (UseCustomCapture) {
                const uint64_t hspan =
                    ExtractDelimitedCaptureSpanWithMatch(sp.ptr, 0u, sp.len, cap_spec, custom_matched);
                k0 = static_cast<uint32_t>(hspan >> 32u);
                k1 = static_cast<uint32_t>(hspan & 0xFFFFFFFFULL);
            } else if (do_host_extract) {
                const bool fast_no_nl =
                    seg_no_nl || (has_host_len_flag && (raw_len & 0x8000u) != 0u &&
                                  raw_len != 0xFFFFu);
                const uint64_t hspan = fast_no_nl ? ExtractHostSpanNoNlDev(sp.ptr, 0u, sp.len)
                                                  : ExtractHostSpanFastDev(sp.ptr, 0u, sp.len);
                k0 = static_cast<uint32_t>(hspan >> 32u);
                k1 = static_cast<uint32_t>(hspan & 0xFFFFFFFFULL);
            }
            const uint32_t klen = k1 - k0;
            const uint64_t h = (ph != 0ULL && ph != kVNativeHostOvfHash)
                                   ? ph
                                   : HashBytes64(sp.ptr, k0, k1);
            if (!precomp_h && having_hot_bits && !VNativeHavingIsHotDev(having_hot_bits, h)) {
                continue;
            }

            // Wait-free SM-local L1-safe key cache: skips ld.acquire.gpu L1 flush & volatile loads!
            const uint32_t b = static_cast<uint32_t>(h ^ (h >> 32u)) & 255u;
            const uint64_t cand_hi =
                (static_cast<uint64_t>(klen) << 6u) | ((h >> 58u) & 0x3FULL);
            uint32_t slot_idx = 0xFFFFFFFFu;
            const uint32_t cs = *static_cast<const volatile uint32_t *>(&s_slot[b]);
            if (cs != 0xFFFFFFFFu) {
                const uint64_t col_v = VNativeAtomicLoadRelaxed(&table[cs].key_ol);
                if ((col_v >> 33u) == cand_hi) {
                    const uint32_t soff = static_cast<uint32_t>((col_v & 0x1FFFFFFFFULL) - 1ULL);
                    if (klen == 0u || BytesEqUnaligned(sp.ptr + k0, key_arena + soff, klen)) {
                        slot_idx = cs;
                    }
                }
            }
            if (slot_idx == 0xFFFFFFFFu) {
                slot_idx = FindOrInsertFlatKeyDev(sp.ptr + k0, klen, h, table, table_mask,
                                                  key_arena, key_arena_cap, key_pos, retry);
                if (slot_idx == 0xFFFFFFFFu) continue;
                if (cs == 0xFFFFFFFFu) {
                    (void)atomicCAS(&s_slot[b], 0xFFFFFFFFu, slot_idx);
                }
            }

            const uint32_t rlen = byte_length ? sp.len : CountUtf8SwarDev(sp.ptr, sp.len);
            const uint64_t lsum_add = static_cast<uint64_t>(rlen) * wt;
            if (slot_idx == reg_slot) {
                reg_cnt += wt;
                reg_lsum += lsum_add;
            } else {
                flush_reg();
                reg_slot = slot_idx;
                reg_b = b;
                reg_cnt = wt;
                reg_lsum = lsum_add;
            }
            if constexpr (ComputeMin) {
                if constexpr (UseCustomCapture) {
                    if (custom_matched) {
                        // General delimited capture: matched rows with the same capture key can
                        // have distinct full strings (even when k0 < 7), so compare exact MIN.
                        const uint64_t row_pfx = LoadBigEndianPrefix64(sp.ptr, 0u, sp.len);
                        UpdateSlotMinRefDev(v, table[slot_idx], row_pfx, false, 0ULL,
                                            tile.seg_idx, id);
                    } else {
                        // Unmatched row uses full original string as group key -> identical across
                        // all unmatched rows in this slot.
                        const uint32_t widx = slot_idx >> 5u;
                        const uint32_t wbit = 1u << (slot_idx & 31u);
                        if ((VNativeAtomicLoadRelaxed(&unmatched_seen[widx]) & wbit) == 0u &&
                            (atomicOr(&unmatched_seen[widx], wbit) & wbit) == 0u) {
                            const uint64_t row_pfx = LoadBigEndianPrefix64(sp.ptr, 0u, sp.len);
                            UpdateSlotMinRefDev(v, table[slot_idx], row_pfx, false, 0ULL,
                                                tile.seg_idx, id);
                        }
                    }
                } else if (do_host_extract && k0 >= 7u && k1 < sp.len && sp.ptr[k1] == '/') {
                    const bool is_https = (sp.ptr[4] == 's');
                    const bool has_www = (k0 >= 11u);
                    bool has_ord = false;
                    const uint64_t subrank_ord = ComputeHostMinOrdKeyDev(
                        sp.ptr + k0, klen, is_https, has_www, 0ULL, has_ord);
                    const uint64_t cur_ord = VNativeAtomicLoadRelaxed(&table[slot_idx].min_ord);
                    if (has_ord && subrank_ord > cur_ord) {
                        continue;
                    }
                    const uint32_t pstart = k1 + 1u;
                    if (has_ord && pstart < sp.len &&
                        (subrank_ord | (static_cast<uint64_t>(sp.ptr[pstart]) << 48u)) > cur_ord) {
                        continue;
                    }
                    uint64_t path_pfx56 = 0ULL;
                    const uint32_t ptake = (sp.len - pstart < 7u) ? (sp.len - pstart) : 7u;
                    for (uint32_t pj = 0u; pj < ptake; ++pj) {
                        path_pfx56 |= static_cast<uint64_t>(sp.ptr[pstart + pj])
                                      << (48u - (pj << 3u));
                    }
                    const uint64_t row_ord = subrank_ord | path_pfx56;
                    if (has_ord && row_ord > cur_ord) {
                        continue;
                    }
                    const uint64_t row_pfx = LoadBigEndianPrefix64(sp.ptr, 0u, sp.len);
                    UpdateSlotMinRefDev(v, table[slot_idx], row_pfx, has_ord, row_ord,
                                        tile.seg_idx, id);
                } else {
                    // Full-string group key (st==0 or !do_host_extract): all such rows in this
                    // group have identical bytes, so UpdateSlotMinRefDev need run at most once!
                    const uint32_t widx = slot_idx >> 5u;
                    const uint32_t wbit = 1u << (slot_idx & 31u);
                    if ((VNativeAtomicLoadRelaxed(&unmatched_seen[widx]) & wbit) == 0u &&
                        (atomicOr(&unmatched_seen[widx], wbit) & wbit) == 0u) {
                        const uint64_t row_pfx = LoadBigEndianPrefix64(sp.ptr, 0u, sp.len);
                        UpdateSlotMinRefDev(v, table[slot_idx], row_pfx, false, 0ULL,
                                            tile.seg_idx, id);
                    }
                }
            }
        }
        }
    }

    flush_reg();
    __syncthreads();
    const uint32_t fs = s_slot[tx];
    if (fs != 0xFFFFFFFFu && s_cnt[tx] > 0ULL) {
        atomicAdd(reinterpret_cast<U64 *>(&table[fs].count), static_cast<U64>(s_cnt[tx]));
        atomicAdd(reinterpret_cast<U64 *>(&table[fs].len_sum), static_cast<U64>(s_lsum[tx]));
    }
}

template <bool DoHostExtract, bool ComputeMin, bool UseCustomCapture = false>
__launch_bounds__(256)
__global__ void NativeKeyAggFsstKernel(VNativeDevView v,
                                       const VNativeSegTile *__restrict__ tiles,
                                       uint32_t num_tiles,
                                       int byte_length,
                                       const uint64_t *__restrict__ precomp_h,
                                       const uint16_t *__restrict__ precomp_len,
                                       int has_host_len_flag,
                                       const uint32_t *__restrict__ having_hot_bits,
                                       NativeKeyAggSlot *__restrict__ table, uint32_t table_mask,
                                       uint8_t *__restrict__ key_arena, uint32_t key_arena_cap,
                                       uint32_t *__restrict__ key_pos,
                                       uint32_t *__restrict__ unmatched_seen,
                                       VNativeRefItem *__restrict__ ovf_refs,
                                       uint32_t max_ovf_refs,
                                       uint32_t *__restrict__ ovf_cnt,
                                       uint32_t *__restrict__ tile_cursor,
                                       uint32_t *__restrict__ retry,
                                       ::TqexDelimitedCaptureSpec cap_spec) {
    (void)cap_spec;
    __shared__ uint64_t s_sym[256];
    __shared__ uint8_t s_slen[256];
    __shared__ uint8_t s_len_lut[256];
    __shared__ uint64_t s_has_nl[4];
    __shared__ uint8_t s_hbuf[DoHostExtract ? (256u * kVNativeHostSmemStride) : 1u];
    __shared__ uint32_t s_slot[256];
    __shared__ uint64_t s_cnt[256];
    __shared__ uint64_t s_lsum[256];
    __shared__ uint32_t s_tbase;

    const uint32_t tx = threadIdx.x;
    s_slot[tx] = 0xFFFFFFFFu;
    s_cnt[tx] = 0ULL;
    s_lsum[tx] = 0ULL;
    __syncthreads();

    uint8_t *my_hbuf = DoHostExtract ? (s_hbuf + tx * kVNativeHostSmemStride) : nullptr;
    uint32_t cached_fsst_id = 0xFFFFFFFFu;
    bool seg_has_nl = true;
    uint32_t reg_slot = 0xFFFFFFFFu;
    uint32_t reg_b = 0u;
    uint64_t reg_cnt = 0ULL;
    uint64_t reg_lsum = 0ULL;

    auto flush_reg = [&]() {
        if (reg_slot == 0xFFFFFFFFu || reg_cnt == 0ULL) return;
        const uint32_t cur_s = *static_cast<const volatile uint32_t *>(&s_slot[reg_b]);
        if (cur_s == reg_slot) {
            atomicAdd(reinterpret_cast<U64 *>(&s_cnt[reg_b]), static_cast<U64>(reg_cnt));
            atomicAdd(reinterpret_cast<U64 *>(&s_lsum[reg_b]), static_cast<U64>(reg_lsum));
        } else {
            atomicAdd(reinterpret_cast<U64 *>(&table[reg_slot].count), static_cast<U64>(reg_cnt));
            atomicAdd(reinterpret_cast<U64 *>(&table[reg_slot].len_sum),
                      static_cast<U64>(reg_lsum));
        }
        reg_slot = 0xFFFFFFFFu;
        reg_cnt = 0ULL;
        reg_lsum = 0ULL;
    };

    while (true) {
        __syncthreads();
        if (tx == 0u) s_tbase = atomicAdd(tile_cursor, 4u);
        __syncthreads();
        const uint32_t t_start = s_tbase;
        if (t_start >= num_tiles) break;
        const uint32_t t_end = (t_start + 4u < num_tiles) ? (t_start + 4u) : num_tiles;
        for (uint32_t t = t_start; t < t_end; ++t) {
        const VNativeSegTile tile = tiles[t];
        const VarcharNativeSegDesc seg = v.d_segs[tile.seg_idx];
        if (!seg.has_symtable) continue;
        if (seg.fsst_seg_id != cached_fsst_id) {
            __syncthreads();
            const size_t fbase = static_cast<size_t>(seg.fsst_seg_id) * 256u;
            s_sym[tx] = v.d_fsst_syms[fbase + tx];
            s_slen[tx] = v.d_fsst_slens[fbase + tx];
            s_len_lut[tx] = byte_length ? s_slen[tx] : v.d_fsst_utf8_lens[fbase + tx];
            if (tx < 4u) {
                s_has_nl[tx] = v.d_fsst_has_nl[static_cast<size_t>(seg.fsst_seg_id) * 4u + tx];
            }
            cached_fsst_id = seg.fsst_seg_id;
            __syncthreads();
            seg_has_nl = ((s_has_nl[0] | s_has_nl[1] | s_has_nl[2] | s_has_nl[3]) != 0ULL);
        }

        const uint8_t *seg_bytes = v.d_bytes + seg.bytes_off;
        const uint32_t *coffs = v.d_fsst_coffs + seg.fsst_row_off;
        const uint32_t *clens = v.d_fsst_clens + seg.fsst_row_off;
        const uint64_t *vwords = (seg.valid_kind == TQEX_VALID_BITMASK)
                                     ? (v.d_valid_bits + (seg.valid_off >> 3u))
                                     : nullptr;

        const uint32_t r_end = tile.start + tile.count;
        for (uint32_t r = tile.start + tx; r < r_end; r += 256u) {
            const uint64_t abs_row = seg.row_start + static_cast<uint64_t>(r);
            uint64_t ph = 0ULL;
            if (precomp_h) {
                ph = precomp_h[abs_row];
                if (ph == 0ULL) continue;
                if (having_hot_bits && ph != kVNativeHostOvfHash &&
                    !VNativeHavingIsHotDev(having_hot_bits, ph)) {
                    continue;
                }
            }
            if (!precomp_h && !ValidityBitIsValid(seg.valid_kind, vwords, r)) continue;
            const uint32_t cl = clens[r];
            if (cl == 0u) continue;
            const uint32_t co = coffs[r];

            // Warm zero-tail-scan fast path: d_row_len bit 15 guarantees exact default URL match,
            // zero '\n', host_len <= 64, and exact byte length rlen. Stops decoding right at '/'!
            if constexpr (DoHostExtract && !UseCustomCapture) {
                if (precomp_h && precomp_len && has_host_len_flag && byte_length &&
                    ph != kVNativeHostOvfHash) {
                    const uint16_t raw_len = precomp_len[abs_row];
                    if ((raw_len & 0x8000u) != 0u && raw_len != 0xFFFFu) {
                        uint32_t hoff = 0u, hlen = 0u, next_i = 0u, path_pos = 0u;
                        uint64_t row_pfx = 0ULL, path_pfx56 = 0ULL;
                        bool is_https = false;
                        if (FsstExtractHostNoTailDev(seg_bytes, co, cl, s_sym, s_slen, my_hbuf,
                                                     kVNativeHostSmemCap, hoff, hlen, row_pfx,
                                                     is_https, next_i, path_pos, path_pfx56)) {
                            const uint32_t rlen = static_cast<uint32_t>(raw_len & 0x7FFFu);
                            const uint32_t slot_b = static_cast<uint32_t>(ph ^ (ph >> 32u)) & 255u;
                            const uint64_t cand_hi =
                                (static_cast<uint64_t>(hlen) << 6u) | ((ph >> 58u) & 0x3FULL);
                            uint32_t slot_idx = 0xFFFFFFFFu;
                            const uint32_t cs =
                                *static_cast<const volatile uint32_t *>(&s_slot[slot_b]);
                            if (cs != 0xFFFFFFFFu) {
                                const uint64_t col_v = VNativeAtomicLoadRelaxed(&table[cs].key_ol);
                                if ((col_v >> 33u) == cand_hi) {
                                    const uint32_t soff =
                                        static_cast<uint32_t>((col_v & 0x1FFFFFFFFULL) - 1ULL);
                                    if (hlen == 0u ||
                                        BytesEqUnaligned(my_hbuf + hoff, key_arena + soff, hlen)) {
                                        slot_idx = cs;
                                    }
                                }
                            }
                            if (slot_idx == 0xFFFFFFFFu) {
                                slot_idx = FindOrInsertFlatKeyDev(
                                    my_hbuf + hoff, hlen, ph, table, table_mask, key_arena,
                                    key_arena_cap, key_pos, retry);
                                if (slot_idx == 0xFFFFFFFFu) continue;
                                if (cs == 0xFFFFFFFFu) {
                                    (void)atomicCAS(&s_slot[slot_b], 0xFFFFFFFFu, slot_idx);
                                }
                            }
                            if (slot_idx == reg_slot) {
                                reg_cnt += 1ULL;
                                reg_lsum += static_cast<uint64_t>(rlen);
                            } else {
                                flush_reg();
                                reg_slot = slot_idx;
                                reg_b = slot_b;
                                reg_cnt = 1ULL;
                                reg_lsum = static_cast<uint64_t>(rlen);
                            }
                            if constexpr (ComputeMin) {
                                bool has_ord = false;
                                const uint64_t subrank_ord = ComputeHostMinOrdKeyDev(
                                    my_hbuf + hoff, hlen, is_https, hoff == 4u, 0ULL, has_ord);
                                const uint64_t cur_ord =
                                    VNativeAtomicLoadRelaxed(&table[slot_idx].min_ord);
                                if (!has_ord || subrank_ord <= cur_ord) {
                                    if (path_pos < 7u) {
                                        FsstFinishPathPfx56Dev(seg_bytes, co, cl, next_i, s_sym,
                                                               s_slen, path_pos, path_pfx56);
                                    }
                                    const uint64_t row_ord = subrank_ord | path_pfx56;
                                    if (!has_ord || row_ord <= cur_ord) {
                                        UpdateSlotMinRefDev(v, table[slot_idx], row_pfx, has_ord,
                                                            row_ord, tile.seg_idx, r);
                                    }
                                }
                            }
                            continue;
                        }
                    }
                }
            }

            uint32_t rlen = 0u;
            uint64_t row_pfx = 0ULL;
            bool has_ord = false;
            uint64_t row_ord = 0ULL;
            bool is_full_str_key = false;
            uint32_t slot_idx = 0xFFFFFFFFu;
            uint32_t slot_b = 0u;

            if constexpr (DoHostExtract) {
                uint32_t hoff = 0u, hlen = 0u;
                uint64_t path_pfx56 = 0ULL;
                bool is_https = false;
                (void)path_pfx56;
                (void)is_https;
                int st = 0;
                if constexpr (UseCustomCapture) {
                    st = FsstExtractDelimitedCaptureEarlyExit(
                        seg_bytes, co, cl, s_sym, s_slen, s_len_lut, s_has_nl, byte_length,
                        cap_spec, my_hbuf, kVNativeHostSmemCap, hoff, hlen, rlen, row_pfx);
                } else if constexpr (ComputeMin) {
                    st = FsstExtractHostAndPathPfxDev(seg_bytes, co, cl, s_sym, s_slen, s_len_lut,
                                                      s_has_nl, seg_has_nl, byte_length, my_hbuf,
                                                      kVNativeHostSmemCap, hoff, hlen, rlen,
                                                      row_pfx, path_pfx56, is_https);
                } else {
                    st = FsstExtractHostEarlyExit(seg_bytes, co, cl, s_sym, s_slen, s_len_lut,
                                                  s_has_nl, byte_length, my_hbuf,
                                                  kVNativeHostSmemCap, hoff, hlen, rlen, row_pfx);
                }
                if (st == 1) {
                    const uint64_t h = (ph != 0ULL && ph != kVNativeHostOvfHash)
                                           ? ph
                                           : HashBytes64(my_hbuf, hoff, hoff + hlen);
                    if (!precomp_h && having_hot_bits && !VNativeHavingIsHotDev(having_hot_bits, h)) {
                        continue;
                    }
                    // Wait-free SM-local L1-safe key cache: eliminates ld.acquire.gpu L1 flushes!
                    slot_b = static_cast<uint32_t>(h ^ (h >> 32u)) & 255u;
                    const uint64_t cand_hi =
                        (static_cast<uint64_t>(hlen) << 6u) | ((h >> 58u) & 0x3FULL);
                    const uint32_t cs = *static_cast<const volatile uint32_t *>(&s_slot[slot_b]);
                    if (cs != 0xFFFFFFFFu) {
                        const uint64_t col_v = VNativeAtomicLoadRelaxed(&table[cs].key_ol);
                        if ((col_v >> 33u) == cand_hi) {
                            const uint32_t soff =
                                static_cast<uint32_t>((col_v & 0x1FFFFFFFFULL) - 1ULL);
                            if (hlen == 0u ||
                                BytesEqUnaligned(my_hbuf + hoff, key_arena + soff, hlen)) {
                                slot_idx = cs;
                            }
                        }
                    }
                    if (slot_idx == 0xFFFFFFFFu) {
                        slot_idx = FindOrInsertFlatKeyDev(my_hbuf + hoff, hlen, h, table,
                                                          table_mask, key_arena, key_arena_cap,
                                                          key_pos, retry);
                        if (slot_idx != 0xFFFFFFFFu && cs == 0xFFFFFFFFu) {
                            (void)atomicCAS(&s_slot[slot_b], 0xFFFFFFFFu, slot_idx);
                        }
                    }
                    if constexpr (ComputeMin && !UseCustomCapture) {
                        if (slot_idx != 0xFFFFFFFFu) {
                            row_ord = ComputeHostMinOrdKeyDev(my_hbuf + hoff, hlen, is_https,
                                                              hoff == 4u, path_pfx56, has_ord);
                        }
                    }
                } else if (st == 0) {
                    is_full_str_key = true;
                    const uint32_t dec_bytes =
                        byte_length ? rlen : FsstMeasureLenFast8Dev(seg_bytes + co, cl, s_slen, 1);
                    const uint64_t h =
                        (ph != 0ULL && ph != kVNativeHostOvfHash)
                            ? ph
                            : FsstHashBytes64WithLen(seg_bytes, co, cl, s_sym, s_slen, dec_bytes);
                    if (!precomp_h && having_hot_bits && !VNativeHavingIsHotDev(having_hot_bits, h)) {
                        continue;
                    }
                    slot_b = static_cast<uint32_t>(h ^ (h >> 32u)) & 255u;
                    const uint64_t cand_hi =
                        (static_cast<uint64_t>(dec_bytes) << 6u) | ((h >> 58u) & 0x3FULL);
                    const uint32_t cs = *static_cast<const volatile uint32_t *>(&s_slot[slot_b]);
                    if (cs != 0xFFFFFFFFu) {
                        const uint64_t col_v = VNativeAtomicLoadRelaxed(&table[cs].key_ol);
                        if ((col_v >> 33u) == cand_hi) {
                            const uint32_t soff =
                                static_cast<uint32_t>((col_v & 0x1FFFFFFFFULL) - 1ULL);
                            if (dec_bytes == 0u ||
                                FsstEqualsFlat(seg_bytes, co, cl, s_sym, s_slen,
                                               key_arena + soff, dec_bytes)) {
                                slot_idx = cs;
                            }
                        }
                    }
                    if (slot_idx == 0xFFFFFFFFu) {
                        slot_idx = FindOrInsertFsstFullKeyDev(seg_bytes, co, cl, s_sym, s_slen,
                                                              dec_bytes, h, table, table_mask,
                                                              key_arena, key_arena_cap, key_pos,
                                                              retry);
                        if (slot_idx != 0xFFFFFFFFu && cs == 0xFFFFFFFFu) {
                            (void)atomicCAS(&s_slot[slot_b], 0xFFFFFFFFu, slot_idx);
                        }
                    }
                } else {
                    int st_m = 0;
                    uint32_t dec_bytes = 0u;
                    uint64_t sh = 0ULL;
                    if constexpr (UseCustomCapture) {
                        FsstHashDelimitedCaptureStreamingDev(
                            seg_bytes, co, cl, s_sym, s_slen, s_len_lut, s_has_nl, byte_length,
                            cap_spec, st_m, rlen, row_pfx, dec_bytes, sh);
                    } else {
                        FsstHashHostStreamingDev(seg_bytes, co, cl, s_sym, s_slen, s_len_lut,
                                                 s_has_nl, byte_length, st_m, rlen, row_pfx,
                                                 dec_bytes, sh);
                    }
                    if (having_hot_bits && !VNativeHavingIsHotDev(having_hot_bits, sh)) {
                        continue;
                    }
                    if (st_m == 0) {
                        is_full_str_key = true;
                        slot_b = static_cast<uint32_t>(sh ^ (sh >> 32u)) & 255u;
                        slot_idx = FindOrInsertFsstFullKeyDev(seg_bytes, co, cl, s_sym, s_slen,
                                                              dec_bytes, sh, table, table_mask,
                                                              key_arena, key_arena_cap, key_pos,
                                                              retry);
                    } else {
                        const uint32_t pos = atomicAdd(ovf_cnt, 1u);
                        if (pos < max_ovf_refs) {
                            ovf_refs[pos] = {tile.seg_idx, r};
                        } else {
                            atomicOr(retry, 4u);
                        }
                        continue;
                    }
                }
            } else {
                is_full_str_key = true;
                const uint32_t dec_bytes = FsstMeasureLenFast8Dev(seg_bytes + co, cl, s_slen, 1);
                const uint64_t h =
                    (ph != 0ULL)
                        ? ph
                        : FsstHashBytes64WithLen(seg_bytes, co, cl, s_sym, s_slen, dec_bytes);
                if (!precomp_h && having_hot_bits && !VNativeHavingIsHotDev(having_hot_bits, h)) {
                    continue;
                }
                rlen = byte_length ? dec_bytes
                                   : FsstMeasureLenFast8Dev(seg_bytes + co, cl, s_len_lut, 0);
                slot_b = static_cast<uint32_t>(h ^ (h >> 32u)) & 255u;
                const uint64_t cand_hi =
                    (static_cast<uint64_t>(dec_bytes) << 6u) | ((h >> 58u) & 0x3FULL);
                const uint32_t cs = *static_cast<const volatile uint32_t *>(&s_slot[slot_b]);
                if (cs != 0xFFFFFFFFu) {
                    const uint64_t col_v = VNativeAtomicLoadRelaxed(&table[cs].key_ol);
                    if ((col_v >> 33u) == cand_hi) {
                        const uint32_t soff =
                            static_cast<uint32_t>((col_v & 0x1FFFFFFFFULL) - 1ULL);
                        if (dec_bytes == 0u ||
                            FsstEqualsFlat(seg_bytes, co, cl, s_sym, s_slen, key_arena + soff,
                                           dec_bytes)) {
                            slot_idx = cs;
                        }
                    }
                }
                if (slot_idx == 0xFFFFFFFFu) {
                    slot_idx = FindOrInsertFsstFullKeyDev(seg_bytes, co, cl, s_sym, s_slen,
                                                          dec_bytes, h, table, table_mask,
                                                          key_arena, key_arena_cap, key_pos, retry);
                    if (slot_idx != 0xFFFFFFFFu && cs == 0xFFFFFFFFu) {
                        (void)atomicCAS(&s_slot[slot_b], 0xFFFFFFFFu, slot_idx);
                    }
                }
            }

            if (slot_idx == 0xFFFFFFFFu) continue;
            if (slot_idx == reg_slot) {
                reg_cnt += 1ULL;
                reg_lsum += static_cast<uint64_t>(rlen);
            } else {
                flush_reg();
                reg_slot = slot_idx;
                reg_b = slot_b;
                reg_cnt = 1ULL;
                reg_lsum = static_cast<uint64_t>(rlen);
            }
            if constexpr (ComputeMin) {
                if (is_full_str_key) {
                    const uint32_t widx = slot_idx >> 5u;
                    const uint32_t wbit = 1u << (slot_idx & 31u);
                    if ((VNativeAtomicLoadRelaxed(&unmatched_seen[widx]) & wbit) == 0u &&
                        (atomicOr(&unmatched_seen[widx], wbit) & wbit) == 0u) {
                        if constexpr (!DoHostExtract) {
                            row_pfx = FsstPrefix64(seg_bytes, co, cl, s_sym, s_slen);
                        }
                        UpdateSlotMinRefDev(v, table[slot_idx], row_pfx, false, 0ULL, tile.seg_idx,
                                            r);
                    }
                } else {
                    UpdateSlotMinRefDev(v, table[slot_idx], row_pfx, has_ord, row_ord, tile.seg_idx,
                                        r);
                }
            }
        }
        }
    }

    flush_reg();
    __syncthreads();
    const uint32_t fs = s_slot[tx];
    if (fs != 0xFFFFFFFFu && s_cnt[tx] > 0ULL) {
        atomicAdd(reinterpret_cast<U64 *>(&table[fs].count), static_cast<U64>(s_cnt[tx]));
        atomicAdd(reinterpret_cast<U64 *>(&table[fs].len_sum), static_cast<U64>(s_lsum[tx]));
    }
}

template <bool ComputeMin, bool UseCustomCapture = false>
__launch_bounds__(256)
__global__ void NativeKeyAggOvfDecodedKernel(VNativeDevView v,
                                             const VNativeRefItem *__restrict__ refs,
                                             const uint8_t *__restrict__ dec_bytes,
                                             const uint32_t *__restrict__ dec_offs,
                                             const uint32_t *__restrict__ dec_lens,
                                             uint32_t n, int byte_length,
                                             const uint32_t *__restrict__ having_hot_bits,
                                             NativeKeyAggSlot *__restrict__ table,
                                             uint32_t table_mask,
                                             uint8_t *__restrict__ key_arena,
                                             uint32_t key_arena_cap,
                                             uint32_t *__restrict__ key_pos,
                                             uint32_t *__restrict__ retry,
                                             ::TqexDelimitedCaptureSpec cap_spec) {
    (void)cap_spec;
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= n) return;
    const uint32_t len = dec_lens[i];
    if (len == 0u) return;
    const uint8_t *ptr = dec_bytes + dec_offs[i];
    const uint64_t hspan = UseCustomCapture ? ExtractDelimitedCaptureSpan(ptr, 0u, len, cap_spec)
                                            : ExtractHostSpan(ptr, 0u, len);
    const uint32_t k0 = static_cast<uint32_t>(hspan >> 32u);
    const uint32_t k1 = static_cast<uint32_t>(hspan & 0xFFFFFFFFULL);
    const uint64_t h = HashBytes64(ptr, k0, k1);
    if (having_hot_bits && !VNativeHavingIsHotDev(having_hot_bits, h)) {
        return;
    }
    const uint32_t rlen = byte_length ? len : CountUtf8SwarDev(ptr, len);
    const uint32_t slot_idx = FindOrInsertFlatKeyDev(ptr + k0, k1 - k0, h, table, table_mask,
                                                     key_arena, key_arena_cap, key_pos, retry);
    if (slot_idx == 0xFFFFFFFFu) return;
    atomicAdd(reinterpret_cast<U64 *>(&table[slot_idx].count), 1ULL);
    atomicAdd(reinterpret_cast<U64 *>(&table[slot_idx].len_sum), static_cast<U64>(rlen));
    if constexpr (ComputeMin) {
        const uint64_t row_pfx = LoadBigEndianPrefix64(ptr, 0u, len);
        UpdateSlotMinRefDev(v, table[slot_idx], row_pfx, false, 0ULL, refs[i].seg_idx,
                            refs[i].local_id);
    }
}

__launch_bounds__(256)
__global__ void CollectNativeKeyAggKernel(const NativeKeyAggSlot *__restrict__ table, uint32_t cap,
                                          uint64_t min_cnt_excl,
                                          NativeKeyAggCand *__restrict__ out,
                                          uint32_t *__restrict__ out_cnt) {
    const uint32_t stride = gridDim.x * 256u;
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < cap; i += stride) {
        const uint64_t ol = table[i].key_ol;
        if (ol == 0ULL || table[i].count <= min_cnt_excl) continue;
        const uint32_t pos = atomicAdd(out_cnt, 1u);
        if (pos < kVNativeKeyAggMaxCands) {
            const uint32_t koff = static_cast<uint32_t>((ol & 0x1FFFFFFFFULL) - 1ULL);
            const uint32_t klen = static_cast<uint32_t>(ol >> 39u);
            out[pos] = {koff, klen, table[i].count, table[i].len_sum, table[i].min_ref};
        }
    }
}

// ============================================================================
// 7. NativeVarcharCountTopN Kernels (2-Pass Exact Upper-Bound Heavy-Hitter Sketch)
// ============================================================================
struct NativeStrCntSlot {
    uint64_t packed_ref_tag; // 0 = empty; else PackVNativeRefTag(seg_idx, local_id, h)
    uint64_t count;
};
static_assert(sizeof(NativeStrCntSlot) == 16u, "NativeStrCntSlot must be 16B");

struct NativeStrCntCand {
    uint64_t packed_ref_tag;
    uint64_t count;
};

constexpr uint32_t kVNativeSketchBits = 22u;
constexpr uint32_t kVNativeSketchSize = 1u << kVNativeSketchBits; // 4M buckets = 16 MiB (L2-resident)
constexpr uint32_t kVNativeSketchMask = kVNativeSketchSize - 1u;
constexpr uint32_t kVNativeSketchHistBins = 128u;
constexpr uint32_t kVNativeScanTileRows = 4096u;

__device__ __forceinline__ uint32_t VNativeSketchBktDev(uint64_t h) {
    return static_cast<uint32_t>(h ^ (h >> 32u)) & kVNativeSketchMask;
}

__device__ __forceinline__ uint32_t VNativeQuarterLog2BinDev(uint32_t c) {
    if (c < 4u) return c;
    const uint32_t b = 31u - static_cast<uint32_t>(__clz(c));
    const uint32_t sub = (c >> (b - 2u)) & 3u;
    return (b << 2u) | sub;
}

static inline uint32_t VNativeQuarterLog2BinLoHost(int k) {
    if (k < 4) return static_cast<uint32_t>(k);
    const uint32_t b = static_cast<uint32_t>(k >> 2);
    const uint32_t sub = static_cast<uint32_t>(k & 3);
    return (4u + sub) << (b - 2u);
}

// Pass 1: Persistent-grid 16 MiB L2-resident upper-bound heavy-hitter sketch with
// 2-slot register combiner + 512-slot race-free packed atomic evicting LDS combiner.
template <int SegKind>
__launch_bounds__(256)
__global__ void NativeCountSketchBuildKernel(VNativeDevView v,
                                             const VNativeSegTile *__restrict__ tiles,
                                             uint32_t num_tiles,
                                             const uint64_t *__restrict__ precomp_full_h,
                                             uint32_t *__restrict__ sketch) {
    constexpr uint64_t kEmptyEnt = 0xFFFFFFFF00000000ULL;
    __shared__ uint64_t s_ent[512]; // 4 KB LDS combiner
    __shared__ uint64_t s_sym[SegKind == TQEX_VNATIVE_SEG_FSST ? 256 : 1];
    __shared__ uint8_t s_slen[SegKind == TQEX_VNATIVE_SEG_FSST ? 256 : 1];

    const uint32_t tx = threadIdx.x;
    s_ent[tx] = kEmptyEnt;
    s_ent[tx + 256u] = kEmptyEnt;
    __syncthreads();

    auto flush_lds = [&](uint32_t bkt, uint32_t add_n) {
        const uint32_t slot = bkt & 511u;
        uint64_t cur = *reinterpret_cast<const volatile uint64_t *>(&s_ent[slot]);
        uint32_t cur_b = static_cast<uint32_t>(cur >> 32u);
        uint32_t cur_c = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
        if (cur_b == bkt && cur_c >= 2u) {
            atomicAdd(reinterpret_cast<U64 *>(&s_ent[slot]), static_cast<U64>(add_n));
            return;
        }
        if (cur_b == 0xFFFFFFFFu) {
            const uint64_t desired =
                (static_cast<uint64_t>(bkt) << 32u) | static_cast<uint64_t>(add_n);
            const uint64_t prev =
                atomicCAS(reinterpret_cast<U64 *>(&s_ent[slot]), static_cast<U64>(cur),
                          static_cast<U64>(desired));
            if (prev == cur) return;
            cur = prev;
            cur_b = static_cast<uint32_t>(cur >> 32u);
            cur_c = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
        }
        if (cur_b == bkt) {
            if (cur_c >= 2u) {
                atomicAdd(reinterpret_cast<U64 *>(&s_ent[slot]), static_cast<U64>(add_n));
                return;
            }
            const uint64_t desired =
                (static_cast<uint64_t>(bkt) << 32u) | static_cast<uint64_t>(cur_c + add_n);
            const uint64_t prev =
                atomicCAS(reinterpret_cast<U64 *>(&s_ent[slot]), static_cast<U64>(cur),
                          static_cast<U64>(desired));
            if (prev == cur) return;
            if (static_cast<uint32_t>(prev >> 32u) == bkt &&
                static_cast<uint32_t>(prev & 0xFFFFFFFFULL) >= 2u) {
                atomicAdd(reinterpret_cast<U64 *>(&s_ent[slot]), static_cast<U64>(add_n));
                return;
            }
            atomicAdd(sketch + bkt, add_n);
            return;
        }
        if (cur_c == 1u) {
            const uint64_t desired =
                (static_cast<uint64_t>(bkt) << 32u) | static_cast<uint64_t>(add_n);
            const uint64_t prev =
                atomicCAS(reinterpret_cast<U64 *>(&s_ent[slot]), static_cast<U64>(cur),
                          static_cast<U64>(desired));
            if (prev == cur) {
                atomicAdd(sketch + cur_b, 1u);
                return;
            }
        }
        atomicAdd(sketch + bkt, add_n);
    };

    const uint32_t tiles_per_blk = (num_tiles + gridDim.x - 1u) / gridDim.x;
    const uint32_t t_start = blockIdx.x * tiles_per_blk;
    const uint32_t t_end = (t_start < num_tiles)
                               ? ((t_start + tiles_per_blk < num_tiles) ? (t_start + tiles_per_blk)
                                                                        : num_tiles)
                               : t_start;

    uint32_t rb0 = 0xFFFFFFFFu, rc0 = 0u;
    uint32_t rb1 = 0xFFFFFFFFu, rc1 = 0u;
    uint32_t rr = 0u;
    uint32_t cached_fsst_id = 0xFFFFFFFFu;

    auto emit_bkt = [&](uint32_t b, uint32_t wt) {
        if (b == rb0) {
            rc0 += wt;
        } else if (b == rb1) {
            rc1 += wt;
        } else if (rc0 == 0u) {
            rb0 = b;
            rc0 = wt;
        } else if (rc1 == 0u) {
            rb1 = b;
            rc1 = wt;
        } else if ((rc0 < rc1) | ((rc0 == rc1) & (((rr++) & 1u) == 0u))) {
            flush_lds(rb0, rc0);
            rb0 = b;
            rc0 = wt;
        } else {
            flush_lds(rb1, rc1);
            rb1 = b;
            rc1 = wt;
        }
    };

    for (uint32_t t = t_start; t < t_end; ++t) {
        const VNativeSegTile tile = tiles[t];
        const VarcharNativeSegDesc seg = v.d_segs[tile.seg_idx];

        if constexpr (SegKind == TQEX_VNATIVE_SEG_FSST) {
            if (!precomp_full_h) {
                if (!seg.has_symtable) continue;
                if (seg.fsst_seg_id != cached_fsst_id) {
                    __syncthreads();
                    const size_t fbase = static_cast<size_t>(seg.fsst_seg_id) * 256u;
                    s_sym[tx] = v.d_fsst_syms[fbase + tx];
                    s_slen[tx] = v.d_fsst_slens[fbase + tx];
                    cached_fsst_id = seg.fsst_seg_id;
                    __syncthreads();
                }
            }
        }

        const uint32_t *idx_buf = v.d_idx + seg.idx_off;
        const uint8_t *seg_bytes = v.d_bytes + seg.bytes_off;
        const uint32_t *weights = (SegKind == TQEX_VNATIVE_SEG_LOCAL_DICT)
                                      ? (v.d_local_weights + seg.weights_off)
                                      : nullptr;
        const uint32_t *coffs = (SegKind == TQEX_VNATIVE_SEG_FSST)
                                    ? (v.d_fsst_coffs + seg.fsst_row_off)
                                    : nullptr;
        const uint32_t *clens = (SegKind == TQEX_VNATIVE_SEG_FSST)
                                    ? (v.d_fsst_clens + seg.fsst_row_off)
                                    : nullptr;
        const uint64_t *vwords =
            (SegKind != TQEX_VNATIVE_SEG_LOCAL_DICT && seg.valid_kind == TQEX_VALID_BITMASK)
                ? (v.d_valid_bits + (seg.valid_off >> 3u))
                : nullptr;

        const uint32_t end_i = tile.start + tile.count;
        for (uint32_t id = tile.start + tx; id < end_i; id += 256u) {
            uint64_t h = 0ULL;
            uint32_t wt = 1u;
            if constexpr (SegKind == TQEX_VNATIVE_SEG_LOCAL_DICT) {
                wt = weights[id];
                if (wt == 0u) continue;
                if (precomp_full_h) {
                    h = precomp_full_h[seg.weights_off + static_cast<uint64_t>(id)];
                    if (h == 0ULL) continue;
                } else {
                    const VarcharNativeRowSpan sp = VarcharNativeReadLocalDictEntry(
                        id, seg.num_entries, seg.empty_code, seg.bytes_len, idx_buf, seg_bytes);
                    if (sp.is_null || sp.len == 0u) continue;
                    h = HashBytes64(sp.ptr, 0u, sp.len);
                }
            } else if constexpr (SegKind == TQEX_VNATIVE_SEG_FSST) {
                if (precomp_full_h) {
                    h = precomp_full_h[seg.row_start + static_cast<uint64_t>(id)];
                    if (h == 0ULL) continue;
                } else {
                    if (!ValidityBitIsValid(seg.valid_kind, vwords, id)) continue;
                    const uint32_t cl = clens[id];
                    if (cl == 0u) continue;
                    h = FsstHashBytes64(seg_bytes, coffs[id], cl, s_sym, s_slen);
                }
            } else {
                if (precomp_full_h) {
                    h = precomp_full_h[seg.row_start + static_cast<uint64_t>(id)];
                    if (h == 0ULL) continue;
                } else {
                    const VarcharNativeRowSpan sp = VarcharNativeReadBackwards(
                        seg.encoding, seg.bit_width, seg.has_symtable, seg.valid_kind,
                        seg.num_entries, seg.empty_code, seg.bytes_len, nullptr, idx_buf,
                        seg_bytes, nullptr, nullptr, vwords, id);
                    if (sp.is_null || sp.len == 0u) continue;
                    h = HashBytes64(sp.ptr, 0u, sp.len);
                }
            }
            emit_bkt(VNativeSketchBktDev(h), wt);
        }
    }

    if (rc0 > 0u) flush_lds(rb0, rc0);
    if (rc1 > 0u) flush_lds(rb1, rc1);
    __syncthreads();

    for (uint32_t k = tx; k < 512u; k += 256u) {
        const uint64_t ent = s_ent[k];
        const uint32_t fb = static_cast<uint32_t>(ent >> 32u);
        const uint32_t fc = static_cast<uint32_t>(ent & 0xFFFFFFFFULL);
        if (fb != 0xFFFFFFFFu && fc > 0u) {
            atomicAdd(sketch + fb, fc);
        }
    }
}

// Warm Pass 1: Single flat coalesced scan of d_precomp_full_h[0..total_rows)
// into 16 MiB L2 sketch (skips 100% of LocalDict & FSST string hashing!).
__launch_bounds__(256)
__global__ void NativeCountSketchBuildFlatHashKernel(const uint64_t *__restrict__ precomp_full_h,
                                                     uint64_t total_items,
                                                     uint32_t *__restrict__ sketch,
                                                     const uint32_t *__restrict__ weights = nullptr) {
    constexpr uint64_t kEmptyEnt = 0xFFFFFFFF00000000ULL;
    __shared__ uint64_t s_ent[512]; // 4 KB LDS combiner
    const uint32_t tx = threadIdx.x;
    s_ent[tx] = kEmptyEnt;
    s_ent[tx + 256u] = kEmptyEnt;
    __syncthreads();

    auto flush_lds = [&](uint32_t bkt, uint32_t add_n) {
        const uint32_t slot = bkt & 511u;
        uint64_t cur = *reinterpret_cast<const volatile uint64_t *>(&s_ent[slot]);
        uint32_t cur_b = static_cast<uint32_t>(cur >> 32u);
        uint32_t cur_c = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
        if (cur_b == bkt && cur_c >= 2u) {
            atomicAdd(reinterpret_cast<U64 *>(&s_ent[slot]), static_cast<U64>(add_n));
            return;
        }
        if (cur_b == 0xFFFFFFFFu) {
            const uint64_t des = (static_cast<uint64_t>(bkt) << 32u) | static_cast<uint64_t>(add_n);
            const uint64_t prev = atomicCAS(reinterpret_cast<U64 *>(&s_ent[slot]),
                                            static_cast<U64>(cur), static_cast<U64>(des));
            if (prev == cur) return;
            cur = prev;
            cur_b = static_cast<uint32_t>(cur >> 32u);
            cur_c = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
        }
        if (cur_b == bkt) {
            if (cur_c >= 2u) {
                atomicAdd(reinterpret_cast<U64 *>(&s_ent[slot]), static_cast<U64>(add_n));
                return;
            }
            const uint64_t des =
                (static_cast<uint64_t>(bkt) << 32u) | static_cast<uint64_t>(cur_c + add_n);
            const uint64_t prev = atomicCAS(reinterpret_cast<U64 *>(&s_ent[slot]),
                                            static_cast<U64>(cur), static_cast<U64>(des));
            if (prev == cur) return;
            if (static_cast<uint32_t>(prev >> 32u) == bkt &&
                static_cast<uint32_t>(prev & 0xFFFFFFFFULL) >= 2u) {
                atomicAdd(reinterpret_cast<U64 *>(&s_ent[slot]), static_cast<U64>(add_n));
                return;
            }
            atomicAdd(sketch + bkt, add_n);
            return;
        }
        if (cur_c == 1u) {
            const uint64_t des = (static_cast<uint64_t>(bkt) << 32u) | static_cast<uint64_t>(add_n);
            const uint64_t prev = atomicCAS(reinterpret_cast<U64 *>(&s_ent[slot]),
                                            static_cast<U64>(cur), static_cast<U64>(des));
            if (prev == cur) {
                atomicAdd(sketch + cur_b, 1u);
                return;
            }
        }
        atomicAdd(sketch + bkt, add_n);
    };

    const uint64_t nb = static_cast<uint64_t>(gridDim.x);
    const uint64_t raw_chunk = (total_items + nb - 1ULL) / nb;
    const uint64_t chunk = (raw_chunk + 255ULL) & ~255ULL;
    const uint64_t blk_start = static_cast<uint64_t>(blockIdx.x) * chunk;
    if (blk_start >= total_items) return;
    const uint64_t blk_end = (blk_start + chunk < total_items) ? (blk_start + chunk) : total_items;

    uint32_t rb0 = 0xFFFFFFFFu, rc0 = 0u;
    uint32_t rb1 = 0xFFFFFFFFu, rc1 = 0u;
    uint32_t rr = 0u;

    for (uint64_t i = blk_start + tx; i < blk_end; i += 256ULL) {
        const uint32_t wt = weights ? weights[i] : 1u;
        if (wt == 0u) continue;
        const uint64_t h = precomp_full_h[i];
        if (h == 0ULL) continue;
        const uint32_t b = VNativeSketchBktDev(h);
        if (b == rb0) {
            rc0 += wt;
        } else if (b == rb1) {
            rc1 += wt;
        } else if (rc0 == 0u) {
            rb0 = b;
            rc0 = wt;
        } else if (rc1 == 0u) {
            rb1 = b;
            rc1 = wt;
        } else if ((rc0 < rc1) | ((rc0 == rc1) & (((rr++) & 1u) == 0u))) {
            flush_lds(rb0, rc0);
            rb0 = b;
            rc0 = wt;
        } else {
            flush_lds(rb1, rc1);
            rb1 = b;
            rc1 = wt;
        }
    }

    if (rc0 > 0u) flush_lds(rb0, rc0);
    if (rc1 > 0u) flush_lds(rb1, rc1);
    __syncthreads();
    for (uint32_t k = tx; k < 512u; k += 256u) {
        const uint64_t ent = s_ent[k];
        const uint32_t fb = static_cast<uint32_t>(ent >> 32u);
        const uint32_t fc = static_cast<uint32_t>(ent & 0xFFFFFFFFULL);
        if (fb != 0xFFFFFFFFu && fc > 0u) atomicAdd(sketch + fb, fc);
    }
}

__launch_bounds__(256)
__global__ void NativeCountSketchHistKernel(const uint32_t *__restrict__ sketch,
                                            uint32_t sketch_size,
                                            uint32_t *__restrict__ bin_cnt,
                                            uint64_t *__restrict__ bin_rows) {
    __shared__ uint32_t s_cnt[kVNativeSketchHistBins];
    __shared__ uint64_t s_rows[kVNativeSketchHistBins];
    const uint32_t tx = threadIdx.x;
    if (tx < kVNativeSketchHistBins) {
        s_cnt[tx] = 0u;
        s_rows[tx] = 0ULL;
    }
    __syncthreads();

    const uint32_t stride = gridDim.x * 256u;
    for (uint32_t i = blockIdx.x * 256u + tx; i < sketch_size; i += stride) {
        const uint32_t c = sketch[i];
        if (c > 0u) {
            const uint32_t b = VNativeQuarterLog2BinDev(c);
            atomicAdd(s_cnt + b, 1u);
            atomicAdd(reinterpret_cast<U64 *>(s_rows + b), static_cast<U64>(c));
        }
    }
    __syncthreads();

    if (tx < kVNativeSketchHistBins && s_cnt[tx] > 0u) {
        atomicAdd(bin_cnt + tx, s_cnt[tx]);
        atomicAdd(reinterpret_cast<U64 *>(bin_rows + tx), static_cast<U64>(s_rows[tx]));
    }
}

__device__ __forceinline__ uint32_t InsertCountSlotExactDev(
    const VNativeDevView &v, uint32_t seg_idx, uint32_t local_id, uint64_t h,
    uint64_t packed_ref_tag, NativeStrCntSlot *table, uint32_t table_mask, uint32_t *retry) {
    // Decorrelate hash table bucket from sketch bucket bits.
    const uint64_t h_tab = MixHash64Dev(h ^ 0x9E3779B97F4A7C15ULL);
    const uint32_t base = static_cast<uint32_t>(h_tab ^ (h_tab >> 32u)) & table_mask;
    const uint64_t my_tag = packed_ref_tag >> 48u;

    for (uint32_t p = 0u; p < 1024u; ++p) {
        const uint32_t s = (base + p) & table_mask;
        uint64_t cur = VNativeAtomicLoadRelaxed(&table[s].packed_ref_tag);
        if (cur == 0ULL) {
            const uint64_t prev = atomicCAS(reinterpret_cast<U64 *>(&table[s].packed_ref_tag),
                                            static_cast<U64>(0ULL),
                                            static_cast<U64>(packed_ref_tag));
            if (prev == 0ULL) return s;
            cur = prev;
        }
        if ((cur >> 48u) == my_tag &&
            VNativeRefsEqualDev(v, seg_idx, local_id, UnpackRefSeg(cur), UnpackRefLocal(cur))) {
            return s;
        }
    }
    atomicOr(retry, 1u);
    return 0xFFFFFFFFu;
}

// Pass 2: Sketch-pruned exact byte-verified table insert with 512-slot SMEM slot combiner.
// Every item with sketch[bkt(h)] < thresh is mathematically guaranteed to have exact_count < thresh.
template <int SegKind>
__launch_bounds__(256)
__global__ void NativeSketchFilteredInsertKernel(VNativeDevView v,
                                                 const VNativeSegTile *__restrict__ tiles,
                                                 uint32_t num_tiles,
                                                 const uint64_t *__restrict__ precomp_full_h,
                                                 const uint32_t *__restrict__ sketch,
                                                 uint32_t thresh,
                                                 NativeStrCntSlot *__restrict__ table,
                                                 uint32_t table_mask,
                                                 uint32_t *__restrict__ retry) {
    __shared__ uint32_t s_slot[512];
    __shared__ uint64_t s_cnt[512];
    __shared__ uint64_t s_sym[SegKind == TQEX_VNATIVE_SEG_FSST ? 256 : 1];
    __shared__ uint8_t s_slen[SegKind == TQEX_VNATIVE_SEG_FSST ? 256 : 1];

    const uint32_t tx = threadIdx.x;
    s_slot[tx] = 0xFFFFFFFFu;
    s_slot[tx + 256u] = 0xFFFFFFFFu;
    s_cnt[tx] = 0ULL;
    s_cnt[tx + 256u] = 0ULL;
    __syncthreads();

    const uint32_t tiles_per_blk = (num_tiles + gridDim.x - 1u) / gridDim.x;
    const uint32_t t_start = blockIdx.x * tiles_per_blk;
    const uint32_t t_end = (t_start < num_tiles)
                               ? ((t_start + tiles_per_blk < num_tiles) ? (t_start + tiles_per_blk)
                                                                        : num_tiles)
                               : t_start;
    uint32_t cached_fsst_id = 0xFFFFFFFFu;

    for (uint32_t t = t_start; t < t_end; ++t) {
        const VNativeSegTile tile = tiles[t];
        const VarcharNativeSegDesc seg = v.d_segs[tile.seg_idx];

        if constexpr (SegKind == TQEX_VNATIVE_SEG_FSST) {
            if (!precomp_full_h) {
                if (!seg.has_symtable) continue;
                if (seg.fsst_seg_id != cached_fsst_id) {
                    __syncthreads();
                    const size_t fbase = static_cast<size_t>(seg.fsst_seg_id) * 256u;
                    s_sym[tx] = v.d_fsst_syms[fbase + tx];
                    s_slen[tx] = v.d_fsst_slens[fbase + tx];
                    cached_fsst_id = seg.fsst_seg_id;
                    __syncthreads();
                }
            }
        }

        const uint32_t *idx_buf = v.d_idx + seg.idx_off;
        const uint8_t *seg_bytes = v.d_bytes + seg.bytes_off;
        const uint32_t *weights = (SegKind == TQEX_VNATIVE_SEG_LOCAL_DICT)
                                      ? (v.d_local_weights + seg.weights_off)
                                      : nullptr;
        const uint32_t *coffs = (SegKind == TQEX_VNATIVE_SEG_FSST)
                                    ? (v.d_fsst_coffs + seg.fsst_row_off)
                                    : nullptr;
        const uint32_t *clens = (SegKind == TQEX_VNATIVE_SEG_FSST)
                                    ? (v.d_fsst_clens + seg.fsst_row_off)
                                    : nullptr;
        const uint64_t *vwords =
            (SegKind != TQEX_VNATIVE_SEG_LOCAL_DICT && seg.valid_kind == TQEX_VALID_BITMASK)
                ? (v.d_valid_bits + (seg.valid_off >> 3u))
                : nullptr;

        const uint32_t end_i = tile.start + tile.count;
        for (uint32_t id = tile.start + tx; id < end_i; id += 256u) {
            uint64_t h = 0ULL;
            uint32_t wt = 1u;
            if constexpr (SegKind == TQEX_VNATIVE_SEG_LOCAL_DICT) {
                wt = weights[id];
                if (wt == 0u) continue;
                if (precomp_full_h) {
                    h = precomp_full_h[seg.weights_off + static_cast<uint64_t>(id)];
                    if (h == 0ULL) continue;
                } else {
                    const VarcharNativeRowSpan sp = VarcharNativeReadLocalDictEntry(
                        id, seg.num_entries, seg.empty_code, seg.bytes_len, idx_buf, seg_bytes);
                    if (sp.is_null || sp.len == 0u) continue;
                    h = HashBytes64(sp.ptr, 0u, sp.len);
                }
            } else if constexpr (SegKind == TQEX_VNATIVE_SEG_FSST) {
                if (precomp_full_h) {
                    h = precomp_full_h[seg.row_start + static_cast<uint64_t>(id)];
                    if (h == 0ULL) continue;
                } else {
                    if (!ValidityBitIsValid(seg.valid_kind, vwords, id)) continue;
                    const uint32_t cl = clens[id];
                    if (cl == 0u) continue;
                    h = FsstHashBytes64(seg_bytes, coffs[id], cl, s_sym, s_slen);
                }
            } else {
                if (precomp_full_h) {
                    h = precomp_full_h[seg.row_start + static_cast<uint64_t>(id)];
                    if (h == 0ULL) continue;
                } else {
                    const VarcharNativeRowSpan sp = VarcharNativeReadBackwards(
                        seg.encoding, seg.bit_width, seg.has_symtable, seg.valid_kind,
                        seg.num_entries, seg.empty_code, seg.bytes_len, nullptr, idx_buf,
                        seg_bytes, nullptr, nullptr, vwords, id);
                    if (sp.is_null || sp.len == 0u) continue;
                    h = HashBytes64(sp.ptr, 0u, sp.len);
                }
            }

            if (sketch[VNativeSketchBktDev(h)] < thresh) continue;

            const uint64_t pref = PackVNativeRefTag(tile.seg_idx, id, h);
            const uint32_t slot_idx =
                InsertCountSlotExactDev(v, tile.seg_idx, id, h, pref, table, table_mask, retry);
            if (slot_idx == 0xFFFFFFFFu) continue;

            const uint32_t b = slot_idx & 511u;
            uint32_t cur_s = *static_cast<const volatile uint32_t *>(&s_slot[b]);
            if (cur_s == 0xFFFFFFFFu) {
                const uint32_t old = atomicCAS(&s_slot[b], 0xFFFFFFFFu, slot_idx);
                cur_s = (old == 0xFFFFFFFFu) ? slot_idx : old;
            }
            if (cur_s == slot_idx) {
                atomicAdd(reinterpret_cast<U64 *>(&s_cnt[b]), static_cast<U64>(wt));
            } else {
                atomicAdd(reinterpret_cast<U64 *>(&table[slot_idx].count), static_cast<U64>(wt));
            }
        }
    }

    __syncthreads();
    for (uint32_t k = tx; k < 512u; k += 256u) {
        const uint32_t fs = s_slot[k];
        if (fs != 0xFFFFFFFFu && s_cnt[k] > 0ULL) {
            atomicAdd(reinterpret_cast<U64 *>(&table[fs].count), static_cast<U64>(s_cnt[k]));
        }
    }
}

// Warm Pass 2: Single flat sequential scan of d_precomp_full_h[0..total_rows).
// Prunes 99.5%+ of all rows in 1 coalesced 8B load + 1 L2-hit sketch load!
// Survivors resolve exact (seg_idx, local_id) with register-cached segment bounds and insert
// with 100% exact byte-by-byte verification + 512-slot SMEM combiner.
__launch_bounds__(256)
__global__ void NativeSketchFilteredFlatHashKernel(
    VNativeDevView v, uint64_t total_rows,
    const uint64_t *__restrict__ precomp_full_h,
    const uint32_t *__restrict__ sketch, uint32_t thresh,
    NativeStrCntSlot *__restrict__ table, uint32_t table_mask,
    uint32_t *__restrict__ retry) {
    __shared__ uint32_t s_slot[512];
    __shared__ uint64_t s_cnt[512];
    const uint32_t tx = threadIdx.x;
    s_slot[tx] = 0xFFFFFFFFu;
    s_slot[tx + 256u] = 0xFFFFFFFFu;
    s_cnt[tx] = 0ULL;
    s_cnt[tx + 256u] = 0ULL;
    __syncthreads();

    const uint64_t nb = static_cast<uint64_t>(gridDim.x);
    const uint64_t raw_chunk = (total_rows + nb - 1ULL) / nb;
    const uint64_t chunk = (raw_chunk + 255ULL) & ~255ULL;
    const uint64_t blk_start = static_cast<uint64_t>(blockIdx.x) * chunk;
    if (blk_start >= total_rows) return;
    const uint64_t blk_end = (blk_start + chunk < total_rows) ? (blk_start + chunk) : total_rows;

    uint32_t c_seg = 0xFFFFFFFFu;
    uint64_t c_rs = 0ULL;
    uint64_t c_re = 0ULL;
    int32_t c_enc = -1;
    uint8_t c_bw = 0u;
    uint64_t c_poff = 0ULL;

    uint32_t reg_slot = 0xFFFFFFFFu;
    uint64_t reg_cnt = 0ULL;
    uint32_t reg_ld_seg = 0xFFFFFFFFu;
    uint32_t reg_ld_id = 0xFFFFFFFFu;

    auto flush_reg = [&]() {
        if (reg_slot == 0xFFFFFFFFu || reg_cnt == 0ULL) return;
        const uint32_t b = reg_slot & 511u;
        uint32_t cur_s = *static_cast<const volatile uint32_t *>(&s_slot[b]);
        if (cur_s == 0xFFFFFFFFu) {
            const uint32_t old = atomicCAS(&s_slot[b], 0xFFFFFFFFu, reg_slot);
            cur_s = (old == 0xFFFFFFFFu) ? reg_slot : old;
        }
        if (cur_s == reg_slot) {
            atomicAdd(reinterpret_cast<U64 *>(&s_cnt[b]), static_cast<U64>(reg_cnt));
        } else {
            atomicAdd(reinterpret_cast<U64 *>(&table[reg_slot].count), static_cast<U64>(reg_cnt));
        }
        reg_slot = 0xFFFFFFFFu;
        reg_cnt = 0ULL;
    };

    for (uint64_t i = blk_start + tx; i < blk_end; i += 256ULL) {
        const uint64_t h = precomp_full_h[i];
        if (h == 0ULL) continue;
        if (sketch[VNativeSketchBktDev(h)] < thresh) continue;

        uint32_t r_in_seg = 0u;
        if (c_seg == 0xFFFFFFFFu || i < c_rs || i >= c_re) {
            c_seg = ResolveSegForAbsRow(v.d_segs, v.num_segs, i, r_in_seg);
            if (c_seg == 0xFFFFFFFFu) continue;
            const VarcharNativeSegDesc seg = v.d_segs[c_seg];
            c_rs = seg.row_start;
            c_re = c_rs + static_cast<uint64_t>(seg.row_count);
            c_enc = seg.encoding;
            c_bw = seg.bit_width;
            c_poff = seg.packed_off;
        } else {
            r_in_seg = static_cast<uint32_t>(i - c_rs);
        }

        uint32_t local_id = r_in_seg;
        if (c_enc == TQEX_VNATIVE_SEG_LOCAL_DICT) {
            local_id = UnpackBitpackedU32(v.d_packed + c_poff, r_in_seg, c_bw);
            if (local_id == 0u) continue;
            if (c_seg == reg_ld_seg && local_id == reg_ld_id && reg_slot != 0xFFFFFFFFu) {
                ++reg_cnt;
                continue;
            }
        }

        const uint64_t pref = PackVNativeRefTag(c_seg, local_id, h);
        const uint32_t slot_idx =
            InsertCountSlotExactDev(v, c_seg, local_id, h, pref, table, table_mask, retry);
        if (slot_idx == 0xFFFFFFFFu) continue;

        if (slot_idx == reg_slot) {
            ++reg_cnt;
        } else {
            flush_reg();
            reg_slot = slot_idx;
            reg_cnt = 1ULL;
        }
        if (c_enc == TQEX_VNATIVE_SEG_LOCAL_DICT) {
            reg_ld_seg = c_seg;
            reg_ld_id = local_id;
        }
    }

    flush_reg();
    __syncthreads();
    for (uint32_t k = tx; k < 512u; k += 256u) {
        const uint32_t fs = s_slot[k];
        if (fs != 0xFFFFFFFFu && s_cnt[k] > 0ULL) {
            atomicAdd(reinterpret_cast<U64 *>(&table[fs].count), static_cast<U64>(s_cnt[k]));
        }
    }
}

template <int SegKind>
__launch_bounds__(256)
__global__ void NativeDirectCountInsertKernel(VNativeDevView v,
                                              const VNativeSegTile *__restrict__ tiles,
                                              const uint64_t *__restrict__ precomp_full_h,
                                              NativeStrCntSlot *__restrict__ table,
                                              uint32_t table_mask,
                                              uint32_t *__restrict__ retry) {
    __shared__ uint64_t s_sym[256];
    __shared__ uint8_t s_slen[256];
    __shared__ uint32_t s_slot[256];
    __shared__ uint64_t s_cnt[256];

    const uint32_t tx = threadIdx.x;
    const VNativeSegTile tile = tiles[blockIdx.x];
    const VarcharNativeSegDesc seg = v.d_segs[tile.seg_idx];
    s_slot[tx] = 0xFFFFFFFFu;
    s_cnt[tx] = 0ULL;
    if constexpr (SegKind == TQEX_VNATIVE_SEG_FSST) {
        if (!precomp_full_h && seg.has_symtable) {
            const size_t fbase = static_cast<size_t>(seg.fsst_seg_id) * 256u;
            s_sym[tx] = v.d_fsst_syms[fbase + tx];
            s_slen[tx] = v.d_fsst_slens[fbase + tx];
        }
    }
    __syncthreads();
    if constexpr (SegKind == TQEX_VNATIVE_SEG_FSST) {
        if (!precomp_full_h && !seg.has_symtable) return;
    }

    const uint32_t *idx_buf = v.d_idx + seg.idx_off;
    const uint8_t *seg_bytes = v.d_bytes + seg.bytes_off;
    const uint32_t *weights =
        (SegKind == TQEX_VNATIVE_SEG_LOCAL_DICT) ? (v.d_local_weights + seg.weights_off) : nullptr;
    const uint32_t *coffs =
        (SegKind == TQEX_VNATIVE_SEG_FSST) ? (v.d_fsst_coffs + seg.fsst_row_off) : nullptr;
    const uint32_t *clens =
        (SegKind == TQEX_VNATIVE_SEG_FSST) ? (v.d_fsst_clens + seg.fsst_row_off) : nullptr;
    const uint64_t *vwords =
        (SegKind != TQEX_VNATIVE_SEG_LOCAL_DICT && seg.valid_kind == TQEX_VALID_BITMASK)
            ? (v.d_valid_bits + (seg.valid_off >> 3u))
            : nullptr;

    const uint32_t end_i = tile.start + tile.count;
    for (uint32_t id = tile.start + tx; id < end_i; id += 256u) {
        uint64_t h = 0ULL;
        uint32_t wt = 1u;
        if constexpr (SegKind == TQEX_VNATIVE_SEG_LOCAL_DICT) {
            wt = weights[id];
            if (wt == 0u) continue;
            if (precomp_full_h) {
                h = precomp_full_h[seg.weights_off + static_cast<uint64_t>(id)];
                if (h == 0ULL) continue;
            } else {
                const VarcharNativeRowSpan sp = VarcharNativeReadLocalDictEntry(
                    id, seg.num_entries, seg.empty_code, seg.bytes_len, idx_buf, seg_bytes);
                if (sp.is_null || sp.len == 0u) continue;
                h = HashBytes64(sp.ptr, 0u, sp.len);
            }
        } else if constexpr (SegKind == TQEX_VNATIVE_SEG_FSST) {
            if (precomp_full_h) {
                h = precomp_full_h[seg.row_start + static_cast<uint64_t>(id)];
                if (h == 0ULL) continue;
            } else {
                if (!ValidityBitIsValid(seg.valid_kind, vwords, id)) continue;
                const uint32_t cl = clens[id];
                if (cl == 0u) continue;
                h = FsstHashBytes64(seg_bytes, coffs[id], cl, s_sym, s_slen);
            }
        } else {
            if (precomp_full_h) {
                h = precomp_full_h[seg.row_start + static_cast<uint64_t>(id)];
                if (h == 0ULL) continue;
            } else {
                const VarcharNativeRowSpan sp = VarcharNativeReadBackwards(
                    seg.encoding, seg.bit_width, seg.has_symtable, seg.valid_kind, seg.num_entries,
                    seg.empty_code, seg.bytes_len, nullptr, idx_buf, seg_bytes, nullptr, nullptr,
                    vwords, id);
                if (sp.is_null || sp.len == 0u) continue;
                h = HashBytes64(sp.ptr, 0u, sp.len);
            }
        }
        const uint64_t pref = PackVNativeRefTag(tile.seg_idx, id, h);
        const uint32_t slot_idx =
            InsertCountSlotExactDev(v, tile.seg_idx, id, h, pref, table, table_mask, retry);
        if (slot_idx == 0xFFFFFFFFu) continue;

        const uint32_t b = slot_idx & 255u;
        uint32_t cur_s = *static_cast<const volatile uint32_t *>(&s_slot[b]);
        if (cur_s == 0xFFFFFFFFu) {
            const uint32_t old = atomicCAS(&s_slot[b], 0xFFFFFFFFu, slot_idx);
            cur_s = (old == 0xFFFFFFFFu) ? slot_idx : old;
        }
        if (cur_s == slot_idx) {
            atomicAdd(reinterpret_cast<U64 *>(&s_cnt[b]), static_cast<U64>(wt));
        } else {
            atomicAdd(reinterpret_cast<U64 *>(&table[slot_idx].count), static_cast<U64>(wt));
        }
    }

    __syncthreads();
    if (s_slot[tx] != 0xFFFFFFFFu && s_cnt[tx] > 0ULL) {
        atomicAdd(reinterpret_cast<U64 *>(&table[s_slot[tx]].count), static_cast<U64>(s_cnt[tx]));
    }
}

__launch_bounds__(256)
__global__ void NativeStrCntHistKernel(const NativeStrCntSlot *__restrict__ table, uint32_t cap,
                                       uint64_t ge_thresh, uint32_t *__restrict__ hist,
                                       uint32_t *__restrict__ ge_cnt) {
    __shared__ uint32_t sh[64];
    const uint32_t tx = threadIdx.x;
    if (tx < 64u) sh[tx] = 0u;
    __syncthreads();
    uint64_t local_ge = 0ULL;
    const uint32_t stride = gridDim.x * 256u;
    for (uint32_t i = blockIdx.x * 256u + tx; i < cap; i += stride) {
        const uint64_t c = table[i].count;
        if (c > 0ULL && table[i].packed_ref_tag != 0ULL) {
            const uint32_t b = 63u - static_cast<uint32_t>(__clzll(static_cast<long long>(c)));
            atomicAdd(sh + b, 1u);
            if (c >= ge_thresh) ++local_ge;
        }
    }
    __syncthreads();
    if (tx < 64u && sh[tx] > 0u) atomicAdd(hist + tx, sh[tx]);
    const uint64_t blk_ge = VNativeBlockReduceSum256U64(local_ge);
    if (tx == 0u && blk_ge > 0ULL && ge_cnt) {
        atomicAdd(ge_cnt, static_cast<uint32_t>(blk_ge));
    }
}

__launch_bounds__(256)
__global__ void NativeStrCntCollectKernel(const NativeStrCntSlot *__restrict__ table, uint32_t cap,
                                          uint64_t min_cnt, NativeStrCntCand *__restrict__ out,
                                          uint32_t *__restrict__ out_cnt) {
    const uint32_t stride = gridDim.x * 256u;
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < cap; i += stride) {
        const uint64_t c = table[i].count;
        if (c >= min_cnt && table[i].packed_ref_tag != 0ULL) {
            const uint32_t pos = atomicAdd(out_cnt, 1u);
            if (pos < kVNativeMaxCands) {
                out[pos] = {table[i].packed_ref_tag, c};
            }
        }
    }
}

// ============================================================================
// 8. NativeVarcharDistinct Kernel (Spin-Free 8B-Slot Set with Exact Byte Verification)
// ============================================================================
template <int SegKind>
__launch_bounds__(256)
__global__ void NativeDistinctInsertKernel(VNativeDevView v,
                                           const VNativeSegTile *__restrict__ tiles,
                                           const uint64_t *__restrict__ precomp_full_h,
                                           uint64_t *__restrict__ table, uint32_t table_mask,
                                           uint64_t *__restrict__ out_cnt,
                                           uint32_t *__restrict__ retry) {
    __shared__ uint64_t s_sym[SegKind == TQEX_VNATIVE_SEG_FSST ? 256 : 1];
    __shared__ uint8_t s_slen[SegKind == TQEX_VNATIVE_SEG_FSST ? 256 : 1];

    const uint32_t tx = threadIdx.x;
    const unsigned lane = VNativeLaneId();
    const VNativeSegTile tile = tiles[blockIdx.x];
    const VarcharNativeSegDesc seg = v.d_segs[tile.seg_idx];
    if constexpr (SegKind == TQEX_VNATIVE_SEG_FSST) {
        if (!seg.has_symtable) return;
        const size_t fbase = static_cast<size_t>(seg.fsst_seg_id) * 256u;
        s_sym[tx] = v.d_fsst_syms[fbase + tx];
        s_slen[tx] = v.d_fsst_slens[fbase + tx];
        __syncthreads();
    }

    uint64_t loc_new = 0ULL;
    uint32_t last_seg = 0xFFFFFFFFu;
    uint64_t last_h = 0ULL;
    uint32_t last_co = 0u;
    uint32_t last_cl = 0u;
    {

        const uint32_t *idx_buf = v.d_idx + seg.idx_off;
        const uint8_t *seg_bytes = v.d_bytes + seg.bytes_off;
        const uint32_t *weights = (SegKind == TQEX_VNATIVE_SEG_LOCAL_DICT)
                                      ? (v.d_local_weights + seg.weights_off)
                                      : nullptr;
        const uint32_t *coffs =
            (SegKind == TQEX_VNATIVE_SEG_FSST) ? (v.d_fsst_coffs + seg.fsst_row_off) : nullptr;
        const uint32_t *clens =
            (SegKind == TQEX_VNATIVE_SEG_FSST) ? (v.d_fsst_clens + seg.fsst_row_off) : nullptr;
        const uint64_t *vwords =
            (SegKind != TQEX_VNATIVE_SEG_LOCAL_DICT && seg.valid_kind == TQEX_VALID_BITMASK)
                ? (v.d_valid_bits + (seg.valid_off >> 3u))
                : nullptr;

        const uint32_t end_i = tile.start + tile.count;
        for (uint32_t base_id = tile.start; base_id < end_i; base_id += 256u) {
            const uint32_t id = base_id + tx;
            uint64_t h = 0ULL;
            uint32_t my_co = 0u;
            uint32_t my_cl = 0u;
            if (id < end_i) {
                if constexpr (SegKind == TQEX_VNATIVE_SEG_LOCAL_DICT) {
                    if (weights[id] != 0u) {
                        if (precomp_full_h) {
                            h = precomp_full_h[seg.weights_off + static_cast<uint64_t>(id)];
                        } else {
                            const VarcharNativeRowSpan sp = VarcharNativeReadLocalDictEntry(
                                id, seg.num_entries, seg.empty_code, seg.bytes_len, idx_buf,
                                seg_bytes);
                            if (!sp.is_null && sp.len > 0u) {
                                h = HashBytes64(sp.ptr, 0u, sp.len);
                            }
                        }
                    }
                } else if constexpr (SegKind == TQEX_VNATIVE_SEG_FSST) {
                    if (precomp_full_h) {
                        h = precomp_full_h[seg.row_start + static_cast<uint64_t>(id)];
                        if (h != 0ULL) {
                            my_co = coffs[id];
                            my_cl = clens[id];
                        }
                    } else if (ValidityBitIsValid(seg.valid_kind, vwords, id)) {
                        const uint32_t cl = clens[id];
                        if (cl > 0u) {
                            my_co = coffs[id];
                            my_cl = cl;
                            h = FsstHashBytes64(seg_bytes, my_co, cl, s_sym, s_slen);
                        }
                    }
                } else {
                    if (precomp_full_h) {
                        h = precomp_full_h[seg.row_start + static_cast<uint64_t>(id)];
                    } else {
                        const VarcharNativeRowSpan sp = VarcharNativeReadBackwards(
                            seg.encoding, seg.bit_width, seg.has_symtable, seg.valid_kind,
                            seg.num_entries, seg.empty_code, seg.bytes_len, nullptr, idx_buf,
                            seg_bytes, nullptr, nullptr, vwords, id);
                        if (!sp.is_null && sp.len > 0u) {
                            h = HashBytes64(sp.ptr, 0u, sp.len);
                        }
                    }
                }
            }

            if constexpr (SegKind == TQEX_VNATIVE_SEG_FSST) {
                const uint64_t prev_h = VNativeSubgroupShflUp(h, 1u);
                const uint32_t prev_co = VNativeSubgroupShflUp(my_co, 1u);
                const uint32_t prev_cl = VNativeSubgroupShflUp(my_cl, 1u);
                if (h == 0ULL) continue;
                if (lane > 0u && h == prev_h && my_cl == prev_cl &&
                    BytesEqUnaligned(seg_bytes + my_co, seg_bytes + prev_co, my_cl)) {
                    continue;
                }
                if (tile.seg_idx == last_seg && h == last_h && my_cl == last_cl &&
                    BytesEqUnaligned(seg_bytes + my_co, seg_bytes + last_co, my_cl)) {
                    continue;
                }
                last_seg = tile.seg_idx;
                last_h = h;
                last_co = my_co;
                last_cl = my_cl;
            } else {
                if (h == 0ULL) continue;
            }

            const uint64_t pref = PackVNativeRefTag(tile.seg_idx, id, h);
            const uint64_t my_tag = pref >> 48u;
            const uint32_t base = static_cast<uint32_t>(h ^ (h >> 32u)) & table_mask;
            bool done = false;
            for (uint32_t p = 0u; p < 512u; ++p) {
                const uint32_t s = (base + p) & table_mask;
                uint64_t cur = VNativeAtomicLoadRelaxed(table + s);
                if (cur == 0ULL) {
                    const uint64_t prev = atomicCAS(reinterpret_cast<U64 *>(table + s),
                                                    static_cast<U64>(0ULL), static_cast<U64>(pref));
                    if (prev == 0ULL) {
                        ++loc_new;
                        done = true;
                        break;
                    }
                    cur = prev;
                }
                if ((cur >> 48u) == my_tag) {
                    bool eq = false;
                    if constexpr (SegKind == TQEX_VNATIVE_SEG_FSST) {
                        eq = VNativeFsstEqualsRefDev(v, seg_bytes, my_co, my_cl, s_sym, s_slen,
                                                     tile.seg_idx, id, UnpackRefSeg(cur),
                                                     UnpackRefLocal(cur));
                    } else {
                        eq = VNativeRefsEqualDev(v, tile.seg_idx, id, UnpackRefSeg(cur),
                                                 UnpackRefLocal(cur));
                    }
                    if (eq) {
                        done = true;
                        break;
                    }
                }
            }
            if (!done) atomicOr(retry, 1u);
        }
    }

    const uint64_t blk = VNativeBlockReduceSum256U64(loc_new);
    if (tx == 0u && blk > 0ULL) {
        atomicAdd(reinterpret_cast<U64 *>(out_cnt), static_cast<U64>(blk));
    }
}

// ============================================================================
// 9. NativeVarcharFilteredTopN Kernels (String ORDER BY via FsstPrefix64 Radix)
// ============================================================================
struct NativeTopNPredDev {
    const void *d_data = nullptr;
    const uint8_t *d_valid = nullptr;
    uint8_t width = 8u;
    uint8_t _pad[3]{};
    int32_t op = RP_EQ;
    int32_t in_count = 1;
    int32_t _pad2 = 0;
    int64_t vals[8]{};
};

struct NativeTopNFilterDev {
    uint32_t num_preds = 0u;
    NativeTopNPredDev preds[4]{};
    int32_t has_ne = 0;
    int32_t ne_same_as_ord = 0;
    VNativeDevView ne_col{};
    int32_t has_like = 0;
    int32_t like_negate = 0;
    int32_t like_pat_len = 0;
    VNativeDevView like_col{};
    const uint64_t *like_char_mask = nullptr;
};

__device__ __forceinline__ bool EvalNativeTopNFilterDev(const NativeTopNFilterDev &f,
                                                        uint64_t abs_row,
                                                        const uint64_t *s_like_mask) {
    for (uint32_t p = 0u; p < f.num_preds; ++p) {
        const auto &pr = f.preds[p];
        if (pr.d_valid && !pr.d_valid[abs_row]) return false;
        const int64_t v = ReadFixedValDev(pr.d_data, pr.width, abs_row);
        if (!EvalPredValDev(v, pr.op, pr.in_count, pr.vals)) return false;
    }
    if (f.has_ne && !f.ne_same_as_ord) {
        uint32_t r_in_s = 0u;
        const uint32_t si = ResolveSegForAbsRow(f.ne_col.d_segs, f.ne_col.num_segs, abs_row, r_in_s);
        if (si == 0xFFFFFFFFu) return false;
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        const VarcharNativeRowSpan sp = ReadVNativeRowDev(f.ne_col, si, r_in_s, sym, slen);
        if (sp.is_null || sp.len == 0u) return false;
    }
    if (f.has_like) {
        uint32_t r_in_s = 0u;
        const uint32_t si =
            ResolveSegForAbsRow(f.like_col.d_segs, f.like_col.num_segs, abs_row, r_in_s);
        if (si == 0xFFFFFFFFu) return false;
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        const VarcharNativeRowSpan sp = ReadVNativeRowDev(f.like_col, si, r_in_s, sym, slen);
        if (sp.is_null) return false;
        uint32_t hit = 0u;
        if (f.like_pat_len == 0) {
            hit = 1u;
        } else if (sp.len > 0u) {
            hit = sp.is_fsst ? FsstContainsRegOnly(sp.ptr, 0u, sp.len, sym, slen, s_like_mask,
                                                   f.like_pat_len)
                             : ContainsShiftAndSpan(sp.ptr, sp.len, s_like_mask, f.like_pat_len);
        }
        if (f.like_negate ? (hit != 0u) : (hit == 0u)) return false;
    }
    return true;
}

struct NativeStrOrdCand {
    uint64_t pfx_ord;
    uint32_t seg_idx;
    uint32_t local_id;
    uint32_t weight;
    uint32_t _pad;
};

// Unfiltered (or self-nonempty) 256-bin byte-0 histogram (LocalDict weighted, FSST FsstPrefix64).
template <int SegKind>
__global__ void NativeStrOrdByte0HistKernel(VNativeDevView v,
                                            const VNativeSegTile *__restrict__ tiles,
                                            int desc,
                                            uint64_t *__restrict__ hist_rows,
                                            uint32_t *__restrict__ hist_items) {
    __shared__ uint64_t s_sym[256];
    __shared__ uint8_t s_slen[256];
    __shared__ uint64_t sh_rows[256];
    __shared__ uint32_t sh_items[256];

    const uint32_t tx = threadIdx.x;
    sh_rows[tx] = 0ULL;
    sh_items[tx] = 0u;
    const VNativeSegTile tile = tiles[blockIdx.x];
    const VarcharNativeSegDesc seg = v.d_segs[tile.seg_idx];
    if constexpr (SegKind == TQEX_VNATIVE_SEG_FSST) {
        if (seg.has_symtable) {
            const size_t fbase = static_cast<size_t>(seg.fsst_seg_id) * 256u;
            s_sym[tx] = v.d_fsst_syms[fbase + tx];
            s_slen[tx] = v.d_fsst_slens[fbase + tx];
        }
    }
    __syncthreads();
    if constexpr (SegKind == TQEX_VNATIVE_SEG_FSST) {
        if (!seg.has_symtable) return;
    }

    const uint32_t *idx_buf = v.d_idx + seg.idx_off;
    const uint8_t *seg_bytes = v.d_bytes + seg.bytes_off;
    const uint32_t *weights =
        (SegKind == TQEX_VNATIVE_SEG_LOCAL_DICT) ? (v.d_local_weights + seg.weights_off) : nullptr;
    const uint32_t *coffs =
        (SegKind == TQEX_VNATIVE_SEG_FSST) ? (v.d_fsst_coffs + seg.fsst_row_off) : nullptr;
    const uint32_t *clens =
        (SegKind == TQEX_VNATIVE_SEG_FSST) ? (v.d_fsst_clens + seg.fsst_row_off) : nullptr;
    const uint64_t *vwords =
        (SegKind != TQEX_VNATIVE_SEG_LOCAL_DICT && seg.valid_kind == TQEX_VALID_BITMASK)
            ? (v.d_valid_bits + (seg.valid_off >> 3u))
            : nullptr;

    const uint32_t end_i = tile.start + tile.count;
    for (uint32_t id = tile.start + tx; id < end_i; id += 256u) {
        uint8_t b0 = 0u;
        uint64_t wt = 1ULL;
        if constexpr (SegKind == TQEX_VNATIVE_SEG_LOCAL_DICT) {
            const uint32_t w32 = weights[id];
            if (w32 == 0u) continue;
            wt = static_cast<uint64_t>(w32);
            const VarcharNativeRowSpan sp = VarcharNativeReadLocalDictEntry(
                id, seg.num_entries, seg.empty_code, seg.bytes_len, idx_buf, seg_bytes);
            if (sp.is_null || sp.len == 0u) continue;
            b0 = sp.ptr[0];
        } else if constexpr (SegKind == TQEX_VNATIVE_SEG_FSST) {
            if (!ValidityBitIsValid(seg.valid_kind, vwords, id)) continue;
            const uint32_t cl = clens[id];
            if (cl == 0u) continue;
            const uint64_t pfx = FsstPrefix64(seg_bytes, coffs[id], cl, s_sym, s_slen);
            b0 = static_cast<uint8_t>(pfx >> 56u);
        } else {
            const VarcharNativeRowSpan sp = VarcharNativeReadBackwards(
                seg.encoding, seg.bit_width, seg.has_symtable, seg.valid_kind, seg.num_entries,
                seg.empty_code, seg.bytes_len, nullptr, idx_buf, seg_bytes, nullptr, nullptr,
                vwords, id);
            if (sp.is_null || sp.len == 0u) continue;
            b0 = sp.ptr[0];
        }
        const uint32_t bin = desc ? (255u - static_cast<uint32_t>(b0)) : static_cast<uint32_t>(b0);
        atomicAdd(reinterpret_cast<U64 *>(sh_rows + bin), static_cast<U64>(wt));
        atomicAdd(sh_items + bin, 1u);
    }

    __syncthreads();
    if (sh_items[tx] > 0u) {
        atomicAdd(reinterpret_cast<U64 *>(hist_rows + tx), static_cast<U64>(sh_rows[tx]));
        atomicAdd(hist_items + tx, sh_items[tx]);
    }
}

template <int SegKind>
__global__ void NativeStrOrdHistPfxKernel(VNativeDevView v,
                                          const VNativeSegTile *__restrict__ tiles,
                                          int desc, uint32_t target_bin0, uint64_t lo, uint64_t hi,
                                          uint32_t shift, uint64_t base_hi,
                                          uint64_t *__restrict__ hist_rows,
                                          uint32_t *__restrict__ hist_items) {
    __shared__ uint64_t s_sym[256];
    __shared__ uint8_t s_slen[256];
    __shared__ uint64_t sh_rows[256];
    __shared__ uint32_t sh_items[256];

    const uint32_t tx = threadIdx.x;
    sh_rows[tx] = 0ULL;
    sh_items[tx] = 0u;
    const VNativeSegTile tile = tiles[blockIdx.x];
    const VarcharNativeSegDesc seg = v.d_segs[tile.seg_idx];
    if constexpr (SegKind == TQEX_VNATIVE_SEG_FSST) {
        if (seg.has_symtable) {
            const size_t fbase = static_cast<size_t>(seg.fsst_seg_id) * 256u;
            s_sym[tx] = v.d_fsst_syms[fbase + tx];
            s_slen[tx] = v.d_fsst_slens[fbase + tx];
        }
    }
    __syncthreads();
    if constexpr (SegKind == TQEX_VNATIVE_SEG_FSST) {
        if (!seg.has_symtable) return;
    }

    const uint32_t *idx_buf = v.d_idx + seg.idx_off;
    const uint8_t *seg_bytes = v.d_bytes + seg.bytes_off;
    const uint32_t *weights =
        (SegKind == TQEX_VNATIVE_SEG_LOCAL_DICT) ? (v.d_local_weights + seg.weights_off) : nullptr;
    const uint32_t *coffs =
        (SegKind == TQEX_VNATIVE_SEG_FSST) ? (v.d_fsst_coffs + seg.fsst_row_off) : nullptr;
    const uint32_t *clens =
        (SegKind == TQEX_VNATIVE_SEG_FSST) ? (v.d_fsst_clens + seg.fsst_row_off) : nullptr;
    const uint64_t *vwords =
        (SegKind != TQEX_VNATIVE_SEG_LOCAL_DICT && seg.valid_kind == TQEX_VALID_BITMASK)
            ? (v.d_valid_bits + (seg.valid_off >> 3u))
            : nullptr;

    const uint32_t end_i = tile.start + tile.count;
    for (uint32_t id = tile.start + tx; id < end_i; id += 256u) {
        uint64_t pfx = 0ULL;
        uint64_t wt = 1ULL;
        if constexpr (SegKind == TQEX_VNATIVE_SEG_LOCAL_DICT) {
            const uint32_t w32 = weights[id];
            if (w32 == 0u) continue;
            wt = static_cast<uint64_t>(w32);
            const VarcharNativeRowSpan sp = VarcharNativeReadLocalDictEntry(
                id, seg.num_entries, seg.empty_code, seg.bytes_len, idx_buf, seg_bytes);
            if (sp.is_null || sp.len == 0u) continue;
            const uint32_t bin0 =
                desc ? (255u - static_cast<uint32_t>(sp.ptr[0])) : static_cast<uint32_t>(sp.ptr[0]);
            if (bin0 != target_bin0) continue;
            pfx = LoadBigEndianPrefix64(sp.ptr, 0u, sp.len);
        } else if constexpr (SegKind == TQEX_VNATIVE_SEG_FSST) {
            if (!ValidityBitIsValid(seg.valid_kind, vwords, id)) continue;
            const uint32_t cl = clens[id];
            if (cl == 0u) continue;
            pfx = FsstPrefix64(seg_bytes, coffs[id], cl, s_sym, s_slen);
            const uint32_t b0 = static_cast<uint32_t>(pfx >> 56u);
            const uint32_t bin0 = desc ? (255u - b0) : b0;
            if (bin0 != target_bin0) continue;
        } else {
            const VarcharNativeRowSpan sp = VarcharNativeReadBackwards(
                seg.encoding, seg.bit_width, seg.has_symtable, seg.valid_kind, seg.num_entries,
                seg.empty_code, seg.bytes_len, nullptr, idx_buf, seg_bytes, nullptr, nullptr,
                vwords, id);
            if (sp.is_null || sp.len == 0u) continue;
            const uint32_t bin0 =
                desc ? (255u - static_cast<uint32_t>(sp.ptr[0])) : static_cast<uint32_t>(sp.ptr[0]);
            if (bin0 != target_bin0) continue;
            pfx = LoadBigEndianPrefix64(sp.ptr, 0u, sp.len);
        }
        const uint64_t k = desc ? ~pfx : pfx;
        if (k >= lo && k <= hi) {
            const uint32_t bin = static_cast<uint32_t>((k >> shift) - base_hi) & 255u;
            atomicAdd(reinterpret_cast<U64 *>(sh_rows + bin), static_cast<U64>(wt));
            atomicAdd(sh_items + bin, 1u);
        }
    }

    __syncthreads();
    if (sh_items[tx] > 0u) {
        atomicAdd(reinterpret_cast<U64 *>(hist_rows + tx), static_cast<U64>(sh_rows[tx]));
        atomicAdd(hist_items + tx, sh_items[tx]);
    }
}

template <int SegKind>
__global__ void NativeStrOrdCollectPfxKernel(VNativeDevView v,
                                             const VNativeSegTile *__restrict__ tiles,
                                             int desc, uint32_t max_bin0, uint64_t max_pfx_ord,
                                             uint32_t eq_cap,
                                             NativeStrOrdCand *__restrict__ out_cands,
                                             uint32_t *__restrict__ out_cnt,
                                             uint32_t *__restrict__ eq_taken) {
    __shared__ uint64_t s_sym[256];
    __shared__ uint8_t s_slen[256];

    const uint32_t tx = threadIdx.x;
    const VNativeSegTile tile = tiles[blockIdx.x];
    const VarcharNativeSegDesc seg = v.d_segs[tile.seg_idx];
    if constexpr (SegKind == TQEX_VNATIVE_SEG_FSST) {
        if (seg.has_symtable) {
            const size_t fbase = static_cast<size_t>(seg.fsst_seg_id) * 256u;
            s_sym[tx] = v.d_fsst_syms[fbase + tx];
            s_slen[tx] = v.d_fsst_slens[fbase + tx];
        }
        __syncthreads();
        if (!seg.has_symtable) return;
    }

    const uint32_t *idx_buf = v.d_idx + seg.idx_off;
    const uint8_t *seg_bytes = v.d_bytes + seg.bytes_off;
    const uint32_t *weights =
        (SegKind == TQEX_VNATIVE_SEG_LOCAL_DICT) ? (v.d_local_weights + seg.weights_off) : nullptr;
    const uint32_t *coffs =
        (SegKind == TQEX_VNATIVE_SEG_FSST) ? (v.d_fsst_coffs + seg.fsst_row_off) : nullptr;
    const uint32_t *clens =
        (SegKind == TQEX_VNATIVE_SEG_FSST) ? (v.d_fsst_clens + seg.fsst_row_off) : nullptr;
    const uint64_t *vwords =
        (SegKind != TQEX_VNATIVE_SEG_LOCAL_DICT && seg.valid_kind == TQEX_VALID_BITMASK)
            ? (v.d_valid_bits + (seg.valid_off >> 3u))
            : nullptr;

    const uint32_t end_i = tile.start + tile.count;
    for (uint32_t id = tile.start + tx; id < end_i; id += 256u) {
        uint64_t pfx = 0ULL;
        uint32_t wt = 1u;
        if constexpr (SegKind == TQEX_VNATIVE_SEG_LOCAL_DICT) {
            wt = weights[id];
            if (wt == 0u) continue;
            const VarcharNativeRowSpan sp = VarcharNativeReadLocalDictEntry(
                id, seg.num_entries, seg.empty_code, seg.bytes_len, idx_buf, seg_bytes);
            if (sp.is_null || sp.len == 0u) continue;
            const uint32_t bin0 =
                desc ? (255u - static_cast<uint32_t>(sp.ptr[0])) : static_cast<uint32_t>(sp.ptr[0]);
            if (bin0 > max_bin0) continue;
            pfx = LoadBigEndianPrefix64(sp.ptr, 0u, sp.len);
        } else if constexpr (SegKind == TQEX_VNATIVE_SEG_FSST) {
            if (!ValidityBitIsValid(seg.valid_kind, vwords, id)) continue;
            const uint32_t cl = clens[id];
            if (cl == 0u) continue;
            pfx = FsstPrefix64(seg_bytes, coffs[id], cl, s_sym, s_slen);
            const uint32_t b0 = static_cast<uint32_t>(pfx >> 56u);
            const uint32_t bin0 = desc ? (255u - b0) : b0;
            if (bin0 > max_bin0) continue;
        } else {
            const VarcharNativeRowSpan sp = VarcharNativeReadBackwards(
                seg.encoding, seg.bit_width, seg.has_symtable, seg.valid_kind, seg.num_entries,
                seg.empty_code, seg.bytes_len, nullptr, idx_buf, seg_bytes, nullptr, nullptr,
                vwords, id);
            if (sp.is_null || sp.len == 0u) continue;
            const uint32_t bin0 =
                desc ? (255u - static_cast<uint32_t>(sp.ptr[0])) : static_cast<uint32_t>(sp.ptr[0]);
            if (bin0 > max_bin0) continue;
            pfx = LoadBigEndianPrefix64(sp.ptr, 0u, sp.len);
        }
        const uint64_t k = desc ? ~pfx : pfx;
        if (k > max_pfx_ord) continue;
        if (k == max_pfx_ord && eq_cap != 0xFFFFFFFFu) {
            if (atomicAdd(eq_taken, 1u) >= eq_cap) continue;
        }
        const uint32_t pos = atomicAdd(out_cnt, 1u);
        if (pos < kVNativeMaxCands) {
            out_cands[pos] = {k, tile.seg_idx, id, wt, 0u};
        }
    }
}

// Filtered byte-0 histogram + empty/null counter over ALL passing rows.
__global__ void NativeFilteredStrOrdHistKernel(VNativeDevView ord_v,
                                               const VNativeSegTile *__restrict__ tiles,
                                               NativeTopNFilterDev filt, int desc,
                                               int has_range, uint32_t target_bin0,
                                               uint64_t lo, uint64_t hi, uint32_t shift,
                                               uint64_t base_hi,
                                               uint64_t *__restrict__ hist256,
                                               uint64_t *__restrict__ empty_null_cnt) {
    __shared__ uint64_t s_like_mask[256];
    __shared__ uint64_t s_sym[256];
    __shared__ uint8_t s_slen[256];
    __shared__ uint64_t sh[256];
    __shared__ uint64_t s_emp[256];
    __shared__ uint64_t s_nul[256];

    const uint32_t tx = threadIdx.x;
    sh[tx] = 0ULL;
    if (filt.has_like && filt.like_char_mask) s_like_mask[tx] = filt.like_char_mask[tx];
    const VNativeSegTile tile = tiles[blockIdx.x];
    const VarcharNativeSegDesc seg = ord_v.d_segs[tile.seg_idx];
    if (seg.encoding == TQEX_VNATIVE_SEG_FSST && seg.has_symtable) {
        const size_t fbase = static_cast<size_t>(seg.fsst_seg_id) * 256u;
        s_sym[tx] = ord_v.d_fsst_syms[fbase + tx];
        s_slen[tx] = ord_v.d_fsst_slens[fbase + tx];
    }
    __syncthreads();

    const uint64_t *vwords =
        (seg.valid_kind == TQEX_VALID_BITMASK) ? (ord_v.d_valid_bits + (seg.valid_off >> 3u))
                                               : nullptr;
    uint64_t loc_emp = 0ULL;
    uint64_t loc_nul = 0ULL;
    const uint32_t r_end = tile.start + tile.count;
    for (uint32_t r = tile.start + tx; r < r_end; r += 256u) {
        const uint64_t abs_row = seg.row_start + static_cast<uint64_t>(r);
        if (!EvalNativeTopNFilterDev(filt, abs_row, s_like_mask)) continue;
        const VarcharNativeRowSpan sp = VarcharNativeReadBackwards(
            seg.encoding, seg.bit_width, seg.has_symtable, seg.valid_kind, seg.num_entries,
            seg.empty_code, seg.bytes_len, ord_v.d_packed + seg.packed_off,
            ord_v.d_idx + seg.idx_off, ord_v.d_bytes + seg.bytes_off,
            (seg.encoding == TQEX_VNATIVE_SEG_FSST) ? (ord_v.d_fsst_coffs + seg.fsst_row_off)
                                                    : nullptr,
            (seg.encoding == TQEX_VNATIVE_SEG_FSST) ? (ord_v.d_fsst_clens + seg.fsst_row_off)
                                                    : nullptr,
            vwords, r);
        if (sp.is_null) {
            if (!filt.ne_same_as_ord) ++loc_nul;
            continue;
        }
        if (sp.len == 0u) {
            if (!filt.ne_same_as_ord) ++loc_emp;
            continue;
        }
        const uint64_t pfx =
            sp.is_fsst ? FsstPrefix64(sp.ptr, 0u, sp.len, s_sym, s_slen)
                       : LoadBigEndianPrefix64(sp.ptr, 0u, sp.len);
        const uint32_t b0 = static_cast<uint32_t>(pfx >> 56u);
        const uint32_t bin0 = desc ? (255u - b0) : b0;
        if (!has_range) {
            atomicAdd(reinterpret_cast<U64 *>(sh + bin0), 1ULL);
        } else if (bin0 == target_bin0) {
            const uint64_t k = desc ? ~pfx : pfx;
            if (k >= lo && k <= hi) {
                const uint32_t bin = static_cast<uint32_t>((k >> shift) - base_hi) & 255u;
                atomicAdd(reinterpret_cast<U64 *>(sh + bin), 1ULL);
            }
        }
    }

    __syncthreads();
    if (sh[tx] > 0ULL) atomicAdd(reinterpret_cast<U64 *>(hist256 + tx), static_cast<U64>(sh[tx]));
    if (!has_range && empty_null_cnt) {
        s_emp[tx] = loc_emp;
        s_nul[tx] = loc_nul;
        __syncthreads();
        for (uint32_t off = 128u; off > 0u; off >>= 1u) {
            if (tx < off) {
                s_emp[tx] += s_emp[tx + off];
                s_nul[tx] += s_nul[tx + off];
            }
            __syncthreads();
        }
        if (tx == 0u) {
            if (s_emp[0] > 0ULL) {
                atomicAdd(reinterpret_cast<U64 *>(&empty_null_cnt[0]), static_cast<U64>(s_emp[0]));
            }
            if (s_nul[0] > 0ULL) {
                atomicAdd(reinterpret_cast<U64 *>(&empty_null_cnt[1]), static_cast<U64>(s_nul[0]));
            }
        }
    }
}

struct NativeFilteredRowCand {
    uint64_t pfx_ord;
    uint32_t row_id;
    uint32_t seg_idx;
    uint32_t local_id;
    uint8_t kind; // 0 = non-empty, 1 = empty, 2 = null
    uint8_t _pad[3];
};

__global__ void NativeFilteredStrOrdCollectKernel(VNativeDevView ord_v,
                                                  const VNativeSegTile *__restrict__ tiles,
                                                  NativeTopNFilterDev filt, int desc,
                                                  int collect_ne, uint64_t max_pfx_ord,
                                                  uint32_t ne_eq_cap,
                                                  uint32_t emp_cap, uint32_t nul_cap,
                                                  NativeFilteredRowCand *__restrict__ out_cands,
                                                  uint32_t *__restrict__ out_cnt,
                                                  uint32_t *__restrict__ eq_taken,
                                                  uint32_t *__restrict__ emp_taken,
                                                  uint32_t *__restrict__ nul_taken) {
    __shared__ uint64_t s_like_mask[256];
    __shared__ uint64_t s_sym[256];
    __shared__ uint8_t s_slen[256];

    const uint32_t tx = threadIdx.x;
    if (filt.has_like && filt.like_char_mask) s_like_mask[tx] = filt.like_char_mask[tx];
    const VNativeSegTile tile = tiles[blockIdx.x];
    const VarcharNativeSegDesc seg = ord_v.d_segs[tile.seg_idx];
    if (seg.encoding == TQEX_VNATIVE_SEG_FSST && seg.has_symtable) {
        const size_t fbase = static_cast<size_t>(seg.fsst_seg_id) * 256u;
        s_sym[tx] = ord_v.d_fsst_syms[fbase + tx];
        s_slen[tx] = ord_v.d_fsst_slens[fbase + tx];
    }
    __syncthreads();

    const uint64_t *vwords =
        (seg.valid_kind == TQEX_VALID_BITMASK) ? (ord_v.d_valid_bits + (seg.valid_off >> 3u))
                                               : nullptr;
    const uint32_t r_end = tile.start + tile.count;
    for (uint32_t r = tile.start + tx; r < r_end; r += 256u) {
        const uint64_t abs_row = seg.row_start + static_cast<uint64_t>(r);
        if (!EvalNativeTopNFilterDev(filt, abs_row, s_like_mask)) continue;

        uint32_t local_id = r;
        VarcharNativeRowSpan sp{};
        if (seg.encoding == TQEX_VNATIVE_SEG_LOCAL_DICT) {
            if (!ValidityBitIsValid(seg.valid_kind, vwords, r)) {
                sp.is_null = 1u;
            } else {
                const uint32_t code =
                    UnpackBitpackedU32(ord_v.d_packed + seg.packed_off, r, seg.bit_width);
                local_id = code;
                sp = VarcharNativeReadLocalDictEntry(code, seg.num_entries, seg.empty_code,
                                                     seg.bytes_len, ord_v.d_idx + seg.idx_off,
                                                     ord_v.d_bytes + seg.bytes_off);
            }
        } else {
            sp = VarcharNativeReadBackwards(
                seg.encoding, seg.bit_width, seg.has_symtable, seg.valid_kind, seg.num_entries,
                seg.empty_code, seg.bytes_len, nullptr, ord_v.d_idx + seg.idx_off,
                ord_v.d_bytes + seg.bytes_off,
                (seg.encoding == TQEX_VNATIVE_SEG_FSST) ? (ord_v.d_fsst_coffs + seg.fsst_row_off)
                                                        : nullptr,
                (seg.encoding == TQEX_VNATIVE_SEG_FSST) ? (ord_v.d_fsst_clens + seg.fsst_row_off)
                                                        : nullptr,
                vwords, r);
        }

        uint8_t kind = 0u;
        uint64_t k_ord = 0ULL;
        if (sp.is_null) {
            if (filt.ne_same_as_ord || nul_cap == 0u) continue;
            if (nul_cap != 0xFFFFFFFFu && atomicAdd(nul_taken, 1u) >= nul_cap) continue;
            kind = 2u;
        } else if (sp.len == 0u) {
            if (filt.ne_same_as_ord || emp_cap == 0u) continue;
            if (emp_cap != 0xFFFFFFFFu && atomicAdd(emp_taken, 1u) >= emp_cap) continue;
            kind = 1u;
        } else {
            if (!collect_ne) continue;
            const uint64_t pfx =
                sp.is_fsst ? FsstPrefix64(sp.ptr, 0u, sp.len, s_sym, s_slen)
                           : LoadBigEndianPrefix64(sp.ptr, 0u, sp.len);
            k_ord = desc ? ~pfx : pfx;
            if (k_ord > max_pfx_ord) continue;
            if (k_ord == max_pfx_ord && ne_eq_cap != 0xFFFFFFFFu) {
                if (atomicAdd(eq_taken, 1u) >= ne_eq_cap) continue;
            }
            kind = 0u;
        }

        const uint32_t pos = atomicAdd(out_cnt, 1u);
        if (pos < kVNativeMaxCands) {
            out_cands[pos] = {k_ord, static_cast<uint32_t>(abs_row), tile.seg_idx, local_id, kind,
                              {0u, 0u, 0u}};
        }
    }
}

// Gathers exact row_ids from winning LOCAL_DICT segments matching a small list of target entries.
struct LocalDictWinTarget {
    uint32_t seg_idx;
    uint32_t entry_code; // 0 = NULL, empty_code = "", or 1..num_entries-1
    uint32_t rank;
    uint32_t need;
};

__global__ void GatherLocalDictWinRowIdsKernel(VNativeDevView v,
                                               const LocalDictWinTarget *__restrict__ targets,
                                               uint32_t num_targets,
                                               uint32_t *__restrict__ taken,
                                               uint32_t *__restrict__ out_row_ids,
                                               uint32_t *__restrict__ out_ranks,
                                               uint32_t max_out,
                                               uint32_t *__restrict__ out_cnt) {
    const uint32_t t = blockIdx.x;
    if (t >= num_targets) return;
    const LocalDictWinTarget tgt = targets[t];
    const VarcharNativeSegDesc seg = v.d_segs[tgt.seg_idx];
    const uint8_t *packed = v.d_packed + seg.packed_off;
    const uint64_t *vwords =
        (seg.valid_kind == TQEX_VALID_BITMASK) ? (v.d_valid_bits + (seg.valid_off >> 3u)) : nullptr;

    for (uint32_t r = threadIdx.x; r < seg.row_count; r += 256u) {
        if (tgt.need != 0xFFFFFFFFu &&
            __hip_atomic_load(taken + t, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) >= tgt.need) {
            break;
        }
        uint32_t code = 0u;
        if (ValidityBitIsValid(seg.valid_kind, vwords, r)) {
            code = UnpackBitpackedU32(packed, r, seg.bit_width);
            if (code >= seg.num_entries) code = 0u;
        }
        if (code == tgt.entry_code) {
            if (tgt.need != 0xFFFFFFFFu && atomicAdd(taken + t, 1u) >= tgt.need) break;
            const uint32_t pos = atomicAdd(out_cnt, 1u);
            if (pos < max_out) {
                out_row_ids[pos] = static_cast<uint32_t>(seg.row_start + static_cast<uint64_t>(r));
                out_ranks[pos] = tgt.rank;
            }
        }
    }
}

__global__ void GatherEmptyOrNullRowIdsKernel(VNativeDevView v,
                                              const VNativeSegTile *__restrict__ tiles,
                                              int want_null, uint32_t rank, uint32_t need,
                                              uint32_t *__restrict__ taken,
                                              uint32_t *__restrict__ out_row_ids,
                                              uint32_t *__restrict__ out_ranks,
                                              uint32_t max_out,
                                              uint32_t *__restrict__ out_cnt) {
    const VNativeSegTile tile = tiles[blockIdx.x];
    const VarcharNativeSegDesc seg = v.d_segs[tile.seg_idx];
    const uint64_t *vwords =
        (seg.valid_kind == TQEX_VALID_BITMASK) ? (v.d_valid_bits + (seg.valid_off >> 3u)) : nullptr;
    const uint32_t r_end = tile.start + tile.count;
    for (uint32_t r = tile.start + threadIdx.x; r < r_end; r += 256u) {
        if (need != 0xFFFFFFFFu &&
            __hip_atomic_load(taken, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) >= need) {
            break;
        }
        const VarcharNativeRowSpan sp = VarcharNativeReadBackwards(
            seg.encoding, seg.bit_width, seg.has_symtable, seg.valid_kind, seg.num_entries,
            seg.empty_code, seg.bytes_len, v.d_packed + seg.packed_off, v.d_idx + seg.idx_off,
            v.d_bytes + seg.bytes_off,
            (seg.encoding == TQEX_VNATIVE_SEG_FSST) ? (v.d_fsst_coffs + seg.fsst_row_off) : nullptr,
            (seg.encoding == TQEX_VNATIVE_SEG_FSST) ? (v.d_fsst_clens + seg.fsst_row_off) : nullptr,
            vwords, r);
        const bool match = want_null ? (sp.is_null != 0u) : (sp.is_null == 0u && sp.len == 0u);
        if (!match) continue;
        if (need != 0xFFFFFFFFu && atomicAdd(taken, 1u) >= need) break;
        const uint32_t pos = atomicAdd(out_cnt, 1u);
        if (pos < max_out) {
            out_row_ids[pos] = static_cast<uint32_t>(seg.row_start + static_cast<uint64_t>(r));
            out_ranks[pos] = rank;
        }
    }
}

__global__ void GatherFixedValsByRowIdsKernel(const void *__restrict__ data, uint8_t width,
                                              const uint8_t *__restrict__ valid,
                                              const uint32_t *__restrict__ row_ids, uint32_t n,
                                              int64_t *__restrict__ out_vals,
                                              uint8_t *__restrict__ out_valid) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= n) return;
    const uint64_t r = static_cast<uint64_t>(row_ids[i]);
    if (valid && !valid[r]) {
        out_valid[i] = 0u;
        out_vals[i] = 0LL;
    } else {
        out_valid[i] = 1u;
        out_vals[i] = ReadFixedValDev(data, width, r);
    }
}

__global__ void ResolveRowIdsToVNativeRefsKernel(VNativeDevView v,
                                                 const uint32_t *__restrict__ row_ids,
                                                 uint32_t n,
                                                 VNativeRefItem *__restrict__ out_refs) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= n) return;
    const uint64_t abs_row = static_cast<uint64_t>(row_ids[i]);
    uint32_t r_in_s = 0u;
    const uint32_t si = ResolveSegForAbsRow(v.d_segs, v.num_segs, abs_row, r_in_s);
    if (si == 0xFFFFFFFFu) {
        out_refs[i] = {0u, 0u};
        return;
    }
    const VarcharNativeSegDesc &seg = v.d_segs[si];
    if (seg.encoding == TQEX_VNATIVE_SEG_LOCAL_DICT) {
        const uint64_t *vwords =
            (seg.valid_kind == TQEX_VALID_BITMASK) ? (v.d_valid_bits + (seg.valid_off >> 3u))
                                                   : nullptr;
        uint32_t code = 0u;
        if (ValidityBitIsValid(seg.valid_kind, vwords, r_in_s)) {
            code = UnpackBitpackedU32(v.d_packed + seg.packed_off, r_in_s, seg.bit_width);
            if (code >= seg.num_entries) code = 0u;
        }
        out_refs[i] = {si, code};
    } else {
        out_refs[i] = {si, r_in_s};
    }
}

__global__ void SumTzdbVarcharNullEmptyKernel(const VarcharNativeSegDesc *__restrict__ d_segs,
                                              const uint8_t *__restrict__ d_is_raw,
                                              uint32_t num_segs,
                                              const uint32_t *__restrict__ d_idx,
                                              const uint32_t *__restrict__ d_local_weights,
                                              uint64_t *__restrict__ d_stats) {
    const uint32_t tx = threadIdx.x;
    uint64_t loc_empty = 0ULL;
    uint64_t loc_null = 0ULL;

    for (uint32_t s = blockIdx.x; s < num_segs; s += gridDim.x) {
        const VarcharNativeSegDesc seg = d_segs[s];
        if (seg.num_entries == 0u) continue;
        const uint32_t *w = d_local_weights + seg.weights_off;
        if (d_is_raw[s] != 0u) {
            const uint32_t *idx_buf = d_idx + seg.idx_off;
            if (tx == 0u) {
                loc_null += static_cast<uint64_t>(w[0]);
            }
            for (uint32_t e = 1u + tx; e < seg.num_entries; e += 256u) {
                if (idx_buf[e] == idx_buf[e - 1u]) {
                    loc_empty += static_cast<uint64_t>(w[e]);
                }
            }
        } else if (tx == 0u) {
            loc_null += static_cast<uint64_t>(w[0]);
            if (seg.empty_code != 0xFFFFFFFFu && seg.empty_code > 0u &&
                seg.empty_code < seg.num_entries) {
                loc_empty += static_cast<uint64_t>(w[seg.empty_code]);
            }
        }
    }

    const uint64_t b_empty = VNativeBlockReduceSum256U64(loc_empty);
    __syncthreads();
    const uint64_t b_null = VNativeBlockReduceSum256U64(loc_null);
    if (tx == 0u) {
        if (b_empty != 0ULL) {
            atomicAdd(reinterpret_cast<U64 *>(&d_stats[0]), static_cast<U64>(b_empty));
        }
        if (b_null != 0ULL) {
            atomicAdd(reinterpret_cast<U64 *>(&d_stats[1]), static_cast<U64>(b_null));
        }
    }
}

} // namespace

// ============================================================================
// Public Internal API 1: BuildVarcharNativeCompCol & StoreUploadVarcharNativeComp
// ============================================================================
std::shared_ptr<GpuVarcharNativeCompCol> BuildVarcharNativeCompCol(
    const TqexVarcharNativeSegInput *segs, uint32_t num_segs,
    uint64_t total_rows, int32_t has_null, uint64_t &compressed_segs_out) {
    compressed_segs_out = 0ULL;
    if (!total_rows || total_rows > (1ULL << 30) || !num_segs || !segs) return nullptr;

    int dev = -1;
    if (hipGetDevice(&dev) != hipSuccess || dev != 0) {
        if (hipSetDevice(0) != hipSuccess) return nullptr;
    }

    auto col = std::make_shared<GpuVarcharNativeCompCol>();
    col->total_rows = total_rows;
    col->has_null = (has_null != 0);
    col->num_segs = num_segs;
    col->h_segs.resize(num_segs);

    size_t total_packed = 0u;
    size_t total_idx = 0u;
    size_t total_bytes = 0u;
    size_t total_valid = 0u;
    uint64_t total_local_entries = 0ULL;
    uint64_t total_fsst_rows = 0ULL;
    uint32_t num_fsst_segs = 0u;
    uint64_t comp_segs = 0ULL;

    std::vector<VNativeSegTile> dict_upload_tiles;
    std::vector<uint32_t> small_fsst_segs;
    std::vector<uint32_t> giant_fsst_segs;
    std::vector<VNativeSegTile> uncomp_flat_tiles;

    bool has_dict_fsst = false;
    for (uint32_t s = 0u; s < num_segs; ++s) {
        if (segs[s].encoding == TQEX_VNATIVE_SEG_DICT_FSST) {
            has_dict_fsst = true;
            break;
        }
    }
    std::vector<DictFsstMode0Desc> df_mode0;
    std::vector<DictFsstMode1Desc> df_mode1;
    std::vector<DictFsstMode2Tile> df_mode2_tiles;
    std::vector<UploadSpan> df_raw_bytes_spans;
    std::vector<UploadSpan> df_raw_ends_spans;
    size_t df_raw_bytes_total = 0u;
    size_t df_raw_ends_total = 0u;
    uint32_t df_num_tmp_syms = 0u;

    for (uint32_t s = 0u; s < num_segs; ++s) {
        const TqexVarcharNativeSegInput &in = segs[s];
        if (in.row_start + static_cast<uint64_t>(in.row_count) > total_rows) return nullptr;
        if (in.encoding < TQEX_VNATIVE_SEG_LOCAL_DICT ||
            in.encoding > TQEX_VNATIVE_SEG_DICT_FSST) {
            return nullptr;
        }
        if (in.valid_kind > TQEX_VALID_BITMASK) return nullptr;
        if (in.valid_kind == TQEX_VALID_BITMASK) {
            const uint32_t min_vb = ((in.row_count + 63u) / 64u) * 8u;
            if (min_vb > 0u && (!in.valid_bits_ptr || in.valid_bytes < min_vb)) return nullptr;
        }

        VarcharNativeSegDesc &d = col->h_segs[s];
        d.row_start = in.row_start;
        d.row_count = in.row_count;
        d.encoding = in.encoding;
        d.bit_width = in.bit_width;
        d.has_symtable = in.has_symtable;
        d.seg_has_null = in.seg_has_null;
        d.valid_kind = in.valid_kind;
        d.num_entries = in.num_entries;
        d.empty_code = in.empty_code;
        d.fsst_seg_id = 0xFFFFFFFFu;

        if (in.encoding != TQEX_VNATIVE_SEG_FALLBACK_FLAT) ++comp_segs;

        if (in.valid_kind == TQEX_VALID_BITMASK && in.valid_bytes > 0u) {
            total_valid = (total_valid + 7u) & ~size_t(7u);
            d.valid_off = static_cast<uint64_t>(total_valid);
            d.valid_bytes = in.valid_bytes;
            total_valid += in.valid_bytes;
        }

        if (in.encoding == TQEX_VNATIVE_SEG_LOCAL_DICT) {
            if (in.bit_width > 32u || in.num_entries == 0u || in.idx_count != in.num_entries ||
                !in.idx_ptr) {
                return nullptr;
            }
            if (in.row_count > 0u && in.bit_width > 0u) {
                const uint64_t req_pb =
                    ((static_cast<uint64_t>(in.row_count) + 31ULL) / 32ULL) * 4ULL * in.bit_width;
                if (!in.packed_ptr || static_cast<uint64_t>(in.packed_bytes) < req_pb) {
                    return nullptr;
                }
            }
            if (in.bytes_len > 0u && !in.bytes_ptr) return nullptr;

            if (in.packed_bytes > 0u && in.packed_ptr) {
                total_packed = Align256(total_packed);
                d.packed_off = static_cast<uint64_t>(total_packed);
                d.packed_bytes = in.packed_bytes;
                total_packed += in.packed_bytes;
            }
            total_idx = (total_idx + 3u) & ~size_t(3u);
            d.idx_off = static_cast<uint64_t>(total_idx);
            d.idx_count = in.idx_count;
            total_idx += in.idx_count;

            if (in.bytes_len > 0u) {
                if (!has_dict_fsst) {
                    total_bytes = Align256(total_bytes);
                    d.bytes_off = static_cast<uint64_t>(total_bytes);
                    total_bytes += in.bytes_len;
                }
                d.bytes_len = in.bytes_len;
            }
            d.weights_off = total_local_entries;
            total_local_entries += static_cast<uint64_t>(in.num_entries);

            for (uint32_t off = 0u; off < in.row_count; off += kVNativeUploadTileRows) {
                const uint32_t cnt = std::min(kVNativeUploadTileRows, in.row_count - off);
                dict_upload_tiles.push_back({s, off, cnt, 0u});
            }
        } else if (in.encoding == TQEX_VNATIVE_SEG_FSST) {
            if (in.bit_width > 32u) return nullptr;
            if (in.has_symtable) {
                if (!in.fsst_sym_table || !in.fsst_sym_len || !in.fsst_sym_utf8_len ||
                    !in.fsst_sym_has_nl) {
                    return nullptr;
                }
                if (in.row_count > 0u && in.bit_width > 0u) {
                    const uint64_t req_pb =
                        ((static_cast<uint64_t>(in.row_count) + 31ULL) / 32ULL) * 4ULL *
                        in.bit_width;
                    if (!in.packed_ptr || static_cast<uint64_t>(in.packed_bytes) < req_pb) {
                        return nullptr;
                    }
                }
                if (in.bytes_len > 0u && !in.bytes_ptr) return nullptr;
            }

            d.fsst_seg_id = num_fsst_segs++;
            d.fsst_row_off = total_fsst_rows;
            total_fsst_rows += static_cast<uint64_t>(in.row_count);

            if (in.has_symtable && in.packed_bytes > 0u && in.packed_ptr) {
                total_packed = Align256(total_packed);
                d.packed_off = static_cast<uint64_t>(total_packed);
                d.packed_bytes = in.packed_bytes;
                total_packed += in.packed_bytes;
            }
            if (in.has_symtable && in.bytes_len > 0u) {
                if (!has_dict_fsst) {
                    total_bytes = Align256(total_bytes);
                    d.bytes_off = static_cast<uint64_t>(total_bytes);
                    total_bytes += in.bytes_len;
                }
                d.bytes_len = in.bytes_len;
            }

            if (in.row_count > 0u) {
                if (in.row_count <= 262144u) small_fsst_segs.push_back(s);
                else giant_fsst_segs.push_back(s);
            }
        } else if (in.encoding == TQEX_VNATIVE_SEG_DICT_FSST) {
            const uint8_t df_mode = in.has_symtable;
            if (df_mode > 2u || in.num_entries == 0u || in.idx_count != in.num_entries ||
                !in.idx_ptr) {
                return nullptr;
            }
            if (in.bytes_len > 0u && !in.bytes_ptr) return nullptr;

            if (df_mode == 0u || df_mode == 1u) {
                // Mode 0 (DICTIONARY) and Mode 1 (DICT_FSST) promote to TQEX_VNATIVE_SEG_LOCAL_DICT.
                if (in.bit_width > 32u) return nullptr;
                if (in.row_count > 0u && in.bit_width > 0u) {
                    const uint64_t req_pb =
                        ((static_cast<uint64_t>(in.row_count) + 31ULL) / 32ULL) * 4ULL *
                        in.bit_width;
                    if (!in.packed_ptr || static_cast<uint64_t>(in.packed_bytes) < req_pb) {
                        return nullptr;
                    }
                }
                if (df_mode == 1u && in.bytes_len > 0u && (!in.fsst_sym_table || !in.fsst_sym_len)) {
                    return nullptr;
                }

                d.encoding = TQEX_VNATIVE_SEG_LOCAL_DICT;
                d.has_symtable = 0u;

                if (in.packed_bytes > 0u && in.packed_ptr) {
                    total_packed = Align256(total_packed);
                    d.packed_off = static_cast<uint64_t>(total_packed);
                    d.packed_bytes = in.packed_bytes;
                    total_packed += in.packed_bytes;
                }
                total_idx = (total_idx + 3u) & ~size_t(3u);
                d.idx_off = static_cast<uint64_t>(total_idx);
                d.idx_count = in.idx_count;
                total_idx += in.idx_count;

                uint64_t raw_b_off = 0ULL;
                if (in.bytes_len > 0u) {
                    df_raw_bytes_total = Align256(df_raw_bytes_total);
                    raw_b_off = static_cast<uint64_t>(df_raw_bytes_total);
                    df_raw_bytes_spans.push_back(
                        {in.bytes_ptr, in.bytes_len, static_cast<size_t>(raw_b_off)});
                    df_raw_bytes_total += in.bytes_len;
                }

                if (df_mode == 0u) {
                    d.bytes_len = in.bytes_len;
                    if (in.bytes_len > 0u) {
                        df_mode0.push_back({s, in.bytes_len, raw_b_off});
                    }
                } else {
                    df_raw_ends_total = (df_raw_ends_total + 3u) & ~size_t(3u);
                    const uint64_t raw_e_off = static_cast<uint64_t>(df_raw_ends_total);
                    df_raw_ends_spans.push_back(
                        {in.idx_ptr, size_t(in.idx_count) * sizeof(uint32_t),
                         static_cast<size_t>(raw_e_off) * sizeof(uint32_t)});
                    df_raw_ends_total += in.idx_count;

                    const uint32_t tmp_sym =
                        (in.fsst_sym_table && in.fsst_sym_len) ? df_num_tmp_syms++ : 0xFFFFFFFFu;
                    df_mode1.push_back(
                        {s, in.num_entries, tmp_sym, in.bytes_len, raw_b_off, raw_e_off, d.idx_off});
                    d.bytes_len = 0u; // Populated by DictFsstMeasureAndScanKernel
                }

                d.weights_off = total_local_entries;
                total_local_entries += static_cast<uint64_t>(in.num_entries);
                for (uint32_t off = 0u; off < in.row_count; off += kVNativeUploadTileRows) {
                    const uint32_t cnt = std::min(kVNativeUploadTileRows, in.row_count - off);
                    dict_upload_tiles.push_back({s, off, cnt, 0u});
                }
            } else {
                // Mode 2 (FSST_ONLY) promotes to TQEX_VNATIVE_SEG_FSST.
                if (static_cast<uint64_t>(in.num_entries) !=
                    static_cast<uint64_t>(in.row_count) + 1ULL) {
                    return nullptr;
                }
                const bool has_sym = (in.fsst_sym_table && in.fsst_sym_len &&
                                      in.fsst_sym_utf8_len && in.fsst_sym_has_nl);
                if (in.bytes_len > 0u && !has_sym) return nullptr;

                d.encoding = TQEX_VNATIVE_SEG_FSST;
                d.bit_width = 0u;
                d.has_symtable = has_sym ? 1u : 0u;
                d.num_entries = 0u;
                d.empty_code = 0xFFFFFFFFu;
                d.fsst_seg_id = num_fsst_segs++;
                d.fsst_row_off = total_fsst_rows;
                total_fsst_rows += static_cast<uint64_t>(in.row_count);
                d.bytes_len = has_sym ? in.bytes_len : 0u;

                df_raw_ends_total = (df_raw_ends_total + 3u) & ~size_t(3u);
                const uint64_t raw_e_off = static_cast<uint64_t>(df_raw_ends_total);
                df_raw_ends_spans.push_back(
                    {in.idx_ptr, size_t(in.idx_count) * sizeof(uint32_t),
                     static_cast<size_t>(raw_e_off) * sizeof(uint32_t)});
                df_raw_ends_total += in.idx_count;

                for (uint32_t off = 0u; off < in.row_count; off += kVNativeUploadTileRows) {
                    const uint32_t cnt = std::min(kVNativeUploadTileRows, in.row_count - off);
                    df_mode2_tiles.push_back({s, off, cnt, 0u, raw_e_off});
                }
            }
        } else if (in.encoding == TQEX_VNATIVE_SEG_UNCOMPRESSED_INBLOCK) {
            if (in.idx_count != in.row_count || (in.row_count > 0u && !in.idx_ptr) ||
                (in.bytes_len > 0u && !in.bytes_ptr)) {
                return nullptr;
            }
            if (in.idx_count > 0u) {
                total_idx = (total_idx + 3u) & ~size_t(3u);
                d.idx_off = static_cast<uint64_t>(total_idx);
                d.idx_count = in.idx_count;
                total_idx += in.idx_count;
            }
            if (in.bytes_len > 0u) {
                if (!has_dict_fsst) {
                    total_bytes = Align256(total_bytes);
                    d.bytes_off = static_cast<uint64_t>(total_bytes);
                    total_bytes += in.bytes_len;
                }
                d.bytes_len = in.bytes_len;
            }
            for (uint32_t off = 0u; off < in.row_count; off += kVNativeUploadTileRows) {
                const uint32_t cnt = std::min(kVNativeUploadTileRows, in.row_count - off);
                uncomp_flat_tiles.push_back({s, off, cnt, 0u});
            }
        } else {
            // FALLBACK_FLAT
            if (in.idx_count != in.row_count + 1u || !in.idx_ptr ||
                (in.bytes_len > 0u && !in.bytes_ptr)) {
                return nullptr;
            }
            total_idx = (total_idx + 3u) & ~size_t(3u);
            d.idx_off = static_cast<uint64_t>(total_idx);
            d.idx_count = in.idx_count;
            total_idx += in.idx_count;
            if (in.bytes_len > 0u) {
                if (!has_dict_fsst) {
                    total_bytes = Align256(total_bytes);
                    d.bytes_off = static_cast<uint64_t>(total_bytes);
                    total_bytes += in.bytes_len;
                }
                d.bytes_len = in.bytes_len;
            }
            for (uint32_t off = 0u; off < in.row_count; off += kVNativeUploadTileRows) {
                const uint32_t cnt = std::min(kVNativeUploadTileRows, in.row_count - off);
                uncomp_flat_tiles.push_back({s, off, cnt, 0u});
            }
        }
    }

    col->num_fsst_segs = num_fsst_segs;
    col->total_local_entries = total_local_entries;
    col->total_fsst_rows = total_fsst_rows;
    col->packed_bytes = total_packed;
    col->idx_count = total_idx;
    col->bytes_len = total_bytes;
    col->valid_bytes = total_valid;

    const size_t b_segs = Align256(size_t(num_segs) * sizeof(VarcharNativeSegDesc));
    const size_t b_packed = std::max<size_t>(16u, Align256(total_packed));
    const size_t b_idx = std::max<size_t>(16u, Align256(total_idx * sizeof(uint32_t)));
    size_t b_bytes = has_dict_fsst ? 0u : std::max<size_t>(16u, Align256(total_bytes));
    const size_t b_weights =
        (total_local_entries > 0ULL) ? Align256(size_t(total_local_entries) * sizeof(uint32_t)) : 0u;
    const size_t b_fcoffs =
        (total_fsst_rows > 0ULL) ? Align256(size_t(total_fsst_rows) * sizeof(uint32_t)) : 0u;
    const size_t b_fclens = b_fcoffs;
    const size_t b_fsyms =
        (num_fsst_segs > 0u) ? Align256(size_t(num_fsst_segs) * 256u * sizeof(uint64_t)) : 0u;
    const size_t b_fslens = (num_fsst_segs > 0u) ? Align256(size_t(num_fsst_segs) * 256u) : 0u;
    const size_t b_futf8 = b_fslens;
    const size_t b_fnl =
        (num_fsst_segs > 0u) ? Align256(size_t(num_fsst_segs) * 4u * sizeof(uint64_t)) : 0u;
    const size_t b_valid = (total_valid > 0u) ? Align256(total_valid) : 0u;

    const size_t b_df_tmp_syms =
        (df_num_tmp_syms > 0u) ? Align256(size_t(df_num_tmp_syms) * 256u * sizeof(uint64_t)) : 0u;
    const size_t b_df_tmp_slens =
        (df_num_tmp_syms > 0u) ? Align256(size_t(df_num_tmp_syms) * 256u) : 0u;
    const size_t b_df_raw_bytes = (df_raw_bytes_total > 0u) ? Align256(df_raw_bytes_total) : 0u;
    const size_t b_df_raw_ends =
        (df_raw_ends_total > 0u) ? Align256(df_raw_ends_total * sizeof(uint32_t)) : 0u;

    col->vram_bytes = b_segs + b_packed + b_idx + b_bytes + b_weights + b_fcoffs + b_fclens +
                      b_fsyms + b_fslens + b_futf8 + b_fnl + b_valid;

    // Pre-evict strictly with garbage destroyed outside Store().mu.
    {
        const size_t evict_need =
            col->vram_bytes + b_df_raw_bytes + b_df_raw_ends + b_df_tmp_syms + b_df_tmp_slens;
        std::vector<std::shared_ptr<void>> garbage;
        {
            tqex_lock_order::ScopedLockLevel lock_guard(tqex_lock_order::kStoreMu);
            std::lock_guard<std::mutex> lk(Store().mu);
            Store().EvictForLocked(evict_need, garbage);
        }
    }

    if (!StoreAllocWithEvict(&col->d_segs, b_segs) ||
        !StoreAllocWithEvict(&col->d_packed, b_packed) ||
        !StoreAllocWithEvict(&col->d_idx, b_idx)) {
        return nullptr;
    }
    if (!has_dict_fsst && !StoreAllocWithEvict(&col->d_bytes, b_bytes)) {
        return nullptr;
    }
    if (b_weights > 0u && !StoreAllocWithEvict(&col->d_local_weights, b_weights)) return nullptr;
    if (b_fcoffs > 0u && (!StoreAllocWithEvict(&col->d_fsst_coffs, b_fcoffs) ||
                          !StoreAllocWithEvict(&col->d_fsst_clens, b_fclens))) {
        return nullptr;
    }
    if (num_fsst_segs > 0u && (!StoreAllocWithEvict(&col->d_fsst_syms, b_fsyms) ||
                               !StoreAllocWithEvict(&col->d_fsst_slens, b_fslens) ||
                               !StoreAllocWithEvict(&col->d_fsst_utf8_lens, b_futf8) ||
                               !StoreAllocWithEvict(&col->d_fsst_has_nl, b_fnl))) {
        return nullptr;
    }
    if (b_valid > 0u && !StoreAllocWithEvict(&col->d_valid_bits, b_valid)) return nullptr;

    // Acquire strictly ONE PinnedSlotLease (<= 32 MiB) strictly outside ExecContextSlot & Store().mu!
    const size_t total_h2d = b_segs + total_packed + total_idx * sizeof(uint32_t) + total_bytes +
                             b_fsyms + b_fslens + b_futf8 + b_fnl + total_valid + b_df_raw_bytes +
                             b_df_raw_ends + b_df_tmp_syms + b_df_tmp_slens;
    const size_t slot_req = std::min<size_t>(
        tqex_fast_pool::kPinnedSlotBytes, std::max<size_t>(65536u, Align256(total_h2d)));
    auto lease = tqex_fast_pool::AcquirePinnedSlot(slot_req, /*block_if_busy=*/true);
    if (!lease.valid) return nullptr;

    PinnedStreamUploader up(lease);

    // 1. Upload segment descriptors (deferred until after Pass 1 when has_dict_fsst is true)
    if (!has_dict_fsst) {
        if (!up.BeginTarget(col->d_segs) ||
            !up.Append(col->h_segs.data(), size_t(num_segs) * sizeof(VarcharNativeSegDesc), 0u) ||
            !up.Flush()) {
            return nullptr;
        }
    }

    std::vector<UploadSpan> spans;
    spans.reserve(num_segs);

    // 2. Upload packed bitpacked streams (LocalDict codes & FSST compressed lengths)
    if (total_packed > 0u) {
        spans.clear();
        for (uint32_t s = 0u; s < num_segs; ++s) {
            const auto &d = col->h_segs[s];
            if (d.packed_bytes > 0u) {
                spans.push_back(
                    {segs[s].packed_ptr, d.packed_bytes, static_cast<size_t>(d.packed_off)});
            }
        }
        if (!up.UploadSpans(col->d_packed, spans.data(), spans.size(), total_packed)) {
            return nullptr;
        }
    }

    // 3. Upload idx arrays (LocalDict idx_buf, DICT_FSST mode 0 ends, UNCOMPRESSED_INBLOCK, FALLBACK_FLAT)
    // DICT_FSST mode 1 writes expanded cumulative ends directly into col->d_idx on GPU.
    if (total_idx > 0u) {
        spans.clear();
        size_t idx_upload_bytes = 0u;
        for (uint32_t s = 0u; s < num_segs; ++s) {
            const auto &d = col->h_segs[s];
            if (d.idx_count > 0u &&
                !(segs[s].encoding == TQEX_VNATIVE_SEG_DICT_FSST && segs[s].has_symtable == 1u)) {
                const size_t nb = size_t(d.idx_count) * sizeof(uint32_t);
                spans.push_back(
                    {segs[s].idx_ptr, nb, static_cast<size_t>(d.idx_off) * sizeof(uint32_t)});
                idx_upload_bytes += nb;
            }
        }
        if (!spans.empty() &&
            !up.UploadSpans(col->d_idx, spans.data(), spans.size(), idx_upload_bytes)) {
            return nullptr;
        }
    }

    // 4. Upload byte pools for legacy columns (deferred when has_dict_fsst is true)
    if (!has_dict_fsst && total_bytes > 0u) {
        spans.clear();
        for (uint32_t s = 0u; s < num_segs; ++s) {
            const auto &d = col->h_segs[s];
            if (d.bytes_len > 0u) {
                spans.push_back({segs[s].bytes_ptr, d.bytes_len, static_cast<size_t>(d.bytes_off)});
            }
        }
        if (!up.UploadSpans(col->d_bytes, spans.data(), spans.size(), total_bytes)) {
            return nullptr;
        }
    }

    // 5. Upload FSST symbol tables (sym[256], slen[256], utf8_len[256], has_nl[4])
    if (num_fsst_segs > 0u) {
        static const uint64_t kZeroSym[256]{};
        static const uint8_t kZeroLen[256]{};
        static const uint64_t kZeroNl[4]{};

        if (!up.BeginTarget(col->d_fsst_syms)) return nullptr;
        for (uint32_t s = 0u; s < num_segs; ++s) {
            const auto &d = col->h_segs[s];
            if (d.encoding == TQEX_VNATIVE_SEG_FSST) {
                const uint64_t *src = d.has_symtable ? segs[s].fsst_sym_table : kZeroSym;
                if (!up.Append(src, 256u * sizeof(uint64_t),
                               size_t(d.fsst_seg_id) * 256u * sizeof(uint64_t))) {
                    return nullptr;
                }
            }
        }
        if (!up.Flush() || !up.BeginTarget(col->d_fsst_slens)) return nullptr;
        for (uint32_t s = 0u; s < num_segs; ++s) {
            const auto &d = col->h_segs[s];
            if (d.encoding == TQEX_VNATIVE_SEG_FSST) {
                const uint8_t *src = d.has_symtable ? segs[s].fsst_sym_len : kZeroLen;
                if (!up.Append(src, 256u, size_t(d.fsst_seg_id) * 256u)) return nullptr;
            }
        }
        if (!up.Flush() || !up.BeginTarget(col->d_fsst_utf8_lens)) return nullptr;
        for (uint32_t s = 0u; s < num_segs; ++s) {
            const auto &d = col->h_segs[s];
            if (d.encoding == TQEX_VNATIVE_SEG_FSST) {
                const uint8_t *src = d.has_symtable ? segs[s].fsst_sym_utf8_len : kZeroLen;
                if (!up.Append(src, 256u, size_t(d.fsst_seg_id) * 256u)) return nullptr;
            }
        }
        if (!up.Flush() || !up.BeginTarget(col->d_fsst_has_nl)) return nullptr;
        for (uint32_t s = 0u; s < num_segs; ++s) {
            const auto &d = col->h_segs[s];
            if (d.encoding == TQEX_VNATIVE_SEG_FSST) {
                const uint64_t *src = d.has_symtable ? segs[s].fsst_sym_has_nl : kZeroNl;
                if (!up.Append(src, 4u * sizeof(uint64_t),
                               size_t(d.fsst_seg_id) * 4u * sizeof(uint64_t))) {
                    return nullptr;
                }
            }
        }
        if (!up.Flush()) return nullptr;
    }

    // 6. Upload packed validity bitmasks
    if (total_valid > 0u) {
        if (!up.BeginTarget(col->d_valid_bits)) return nullptr;
        for (uint32_t s = 0u; s < num_segs; ++s) {
            const auto &d = col->h_segs[s];
            if (d.valid_kind == TQEX_VALID_BITMASK && d.valid_bytes > 0u) {
                if (!up.Append(segs[s].valid_bits_ptr, d.valid_bytes,
                               static_cast<size_t>(d.valid_off))) {
                    return nullptr;
                }
            }
        }
        if (!up.Flush()) return nullptr;
    }

    // 7. Launch GPU upload-stream preprocessing kernels (zero CPU unpack, zero ExecContextSlot!)
    const size_t aux_tiles = std::max<size_t>(dict_upload_tiles.size(), uncomp_flat_tiles.size());
    const size_t aux_bytes =
        1024u + Align256(aux_tiles * sizeof(VNativeSegTile)) +
        Align256(small_fsst_segs.size() * sizeof(uint32_t)) +
        (giant_fsst_segs.empty() ? 0u : Align256(196608u * sizeof(uint32_t))) +
        Align256(df_mode0.size() * sizeof(DictFsstMode0Desc)) +
        Align256(df_mode1.size() * sizeof(DictFsstMode1Desc)) +
        Align256(df_mode1.size() * sizeof(uint32_t)) +
        Align256(df_mode2_tiles.size() * sizeof(DictFsstMode2Tile));
    TempGpuBuf aux;
    aux.sync_stream = lease.stream;
    if (!aux.Alloc<uint8_t>(aux_bytes)) return nullptr;

    BumpAlloc aba(aux.As<uint8_t>(), aux.bytes);
    uint64_t *d_stats = aba.Alloc<uint64_t>(2u);
    uint32_t *d_err = aba.Alloc<uint32_t>(1u);
    VNativeSegTile *d_tiles = (aux_tiles > 0u) ? aba.Alloc<VNativeSegTile>(aux_tiles) : nullptr;
    uint32_t *d_small_fsst =
        (!small_fsst_segs.empty()) ? aba.Alloc<uint32_t>(small_fsst_segs.size()) : nullptr;
    uint32_t *d_scan_tmp = (!giant_fsst_segs.empty()) ? aba.Alloc<uint32_t>(196608u) : nullptr;
    DictFsstMode0Desc *d_df_mode0 =
        (!df_mode0.empty()) ? aba.Alloc<DictFsstMode0Desc>(df_mode0.size()) : nullptr;
    DictFsstMode1Desc *d_df_mode1 =
        (!df_mode1.empty()) ? aba.Alloc<DictFsstMode1Desc>(df_mode1.size()) : nullptr;
    uint32_t *d_df_mode1_lens =
        (!df_mode1.empty()) ? aba.Alloc<uint32_t>(df_mode1.size()) : nullptr;
    DictFsstMode2Tile *d_df_mode2 =
        (!df_mode2_tiles.empty()) ? aba.Alloc<DictFsstMode2Tile>(df_mode2_tiles.size()) : nullptr;
    if (!d_stats || !d_err || (aux_tiles > 0u && !d_tiles) ||
        (!small_fsst_segs.empty() && !d_small_fsst) || (!giant_fsst_segs.empty() && !d_scan_tmp) ||
        (!df_mode0.empty() && !d_df_mode0) ||
        (!df_mode1.empty() && (!d_df_mode1 || !d_df_mode1_lens)) ||
        (!df_mode2_tiles.empty() && !d_df_mode2)) {
        return nullptr;
    }

    if (hipMemsetAsync(d_stats, 0, 2u * sizeof(uint64_t), lease.stream) != hipSuccess ||
        hipMemsetAsync(d_err, 0, sizeof(uint32_t), lease.stream) != hipSuccess) {
        return nullptr;
    }

    // 7a. DuckDB 1.3.0 COMPRESSION_DICT_FSST GPU promotion (zero overhead when absent)
    TempGpuBuf df_raw_bytes_buf, df_raw_ends_buf, df_tmp_syms_buf, df_tmp_slens_buf;
    TempGpuBuf pre_hash_tiles_buf;
    df_raw_bytes_buf.sync_stream = lease.stream;
    df_raw_ends_buf.sync_stream = lease.stream;
    df_tmp_syms_buf.sync_stream = lease.stream;
    df_tmp_slens_buf.sync_stream = lease.stream;
    pre_hash_tiles_buf.sync_stream = lease.stream;

    if (has_dict_fsst) {
        if (b_df_raw_bytes > 0u) {
            if (!df_raw_bytes_buf.Alloc<uint8_t>(b_df_raw_bytes) ||
                !up.UploadSpans(df_raw_bytes_buf.As<uint8_t>(), df_raw_bytes_spans.data(),
                                df_raw_bytes_spans.size(), df_raw_bytes_total)) {
                return nullptr;
            }
        }
        if (b_df_raw_ends > 0u) {
            if (!df_raw_ends_buf.Alloc<uint32_t>(df_raw_ends_total) ||
                !up.UploadSpans(df_raw_ends_buf.As<uint32_t>(), df_raw_ends_spans.data(),
                                df_raw_ends_spans.size(), df_raw_ends_total * sizeof(uint32_t))) {
                return nullptr;
            }
        }
        if (df_num_tmp_syms > 0u) {
            if (!df_tmp_syms_buf.Alloc<uint64_t>(size_t(df_num_tmp_syms) * 256u) ||
                !df_tmp_slens_buf.Alloc<uint8_t>(size_t(df_num_tmp_syms) * 256u)) {
                return nullptr;
            }
            if (!up.BeginTarget(df_tmp_syms_buf.As<uint64_t>())) return nullptr;
            for (const auto &m : df_mode1) {
                if (m.tmp_sym_id != 0xFFFFFFFFu) {
                    if (!up.Append(segs[m.seg_idx].fsst_sym_table, 256u * sizeof(uint64_t),
                                   size_t(m.tmp_sym_id) * 256u * sizeof(uint64_t))) {
                        return nullptr;
                    }
                }
            }
            if (!up.Flush() || !up.BeginTarget(df_tmp_slens_buf.As<uint8_t>())) return nullptr;
            for (const auto &m : df_mode1) {
                if (m.tmp_sym_id != 0xFFFFFFFFu) {
                    if (!up.Append(segs[m.seg_idx].fsst_sym_len, 256u, size_t(m.tmp_sym_id) * 256u)) {
                        return nullptr;
                    }
                }
            }
            if (!up.Flush()) return nullptr;
        }

        std::vector<uint32_t> h_mode1_lens;
        if (!df_mode1.empty()) {
            if (!up.BeginTarget(d_df_mode1) ||
                !up.Append(df_mode1.data(), df_mode1.size() * sizeof(DictFsstMode1Desc), 0u) ||
                !up.Flush()) {
                return nullptr;
            }
            DictFsstMeasureAndScanKernel<<<static_cast<unsigned>(df_mode1.size()), 256, 0,
                                           lease.stream>>>(
                d_df_mode1, df_raw_bytes_buf.As<uint8_t>(), df_raw_ends_buf.As<uint32_t>(),
                df_tmp_slens_buf.As<uint8_t>(), col->d_idx, d_df_mode1_lens, d_err);

            h_mode1_lens.resize(df_mode1.size());
            uint32_t h_pass1_err = 0u;
            if (hipGetLastError() != hipSuccess ||
                hipMemcpyAsync(h_mode1_lens.data(), d_df_mode1_lens,
                               df_mode1.size() * sizeof(uint32_t), hipMemcpyDeviceToHost,
                               lease.stream) != hipSuccess ||
                hipMemcpyAsync(&h_pass1_err, d_err, sizeof(uint32_t), hipMemcpyDeviceToHost,
                               lease.stream) != hipSuccess ||
                hipStreamSynchronize(lease.stream) != hipSuccess) {
                return nullptr;
            }
            up.MarkStreamSynced();
            if (h_pass1_err != 0u) return nullptr;
            for (size_t k = 0u; k < df_mode1.size(); ++k) {
                col->h_segs[df_mode1[k].seg_idx].bytes_len = h_mode1_lens[k];
            }
        }

        // Compute exact final bytes_off across all segments and allocate col->d_bytes.
        total_bytes = 0u;
        for (uint32_t s = 0u; s < num_segs; ++s) {
            auto &d = col->h_segs[s];
            if (d.bytes_len > 0u) {
                total_bytes = Align256(total_bytes);
                d.bytes_off = static_cast<uint64_t>(total_bytes);
                total_bytes += d.bytes_len;
            } else {
                d.bytes_off = 0ULL;
            }
        }
        col->bytes_len = total_bytes;
        b_bytes = std::max<size_t>(16u, Align256(total_bytes));
        col->vram_bytes += b_bytes;
        {
            std::vector<std::shared_ptr<void>> garbage;
            {
                tqex_lock_order::ScopedLockLevel lock_guard(tqex_lock_order::kStoreMu);
                std::lock_guard<std::mutex> lk(Store().mu);
                Store().EvictForLocked(b_bytes, garbage);
            }
        }
        if (!StoreAllocWithEvict(&col->d_bytes, b_bytes)) return nullptr;

        // Upload finalized segment descriptors (all segments now have final encoding + bytes_off/len).
        if (!up.BeginTarget(col->d_segs) ||
            !up.Append(col->h_segs.data(), size_t(num_segs) * sizeof(VarcharNativeSegDesc), 0u) ||
            !up.Flush()) {
            return nullptr;
        }

        // Upload byte pools directly for non-(mode 0 / mode 1) segments (legacy + mode 2 FSST_ONLY).
        spans.clear();
        size_t direct_bytes_total = 0u;
        for (uint32_t s = 0u; s < num_segs; ++s) {
            const auto &d = col->h_segs[s];
            const bool is_gpu_written_dict =
                (segs[s].encoding == TQEX_VNATIVE_SEG_DICT_FSST &&
                 (segs[s].has_symtable == 0u || segs[s].has_symtable == 1u));
            if (d.bytes_len > 0u && !is_gpu_written_dict) {
                spans.push_back({segs[s].bytes_ptr, d.bytes_len, static_cast<size_t>(d.bytes_off)});
                direct_bytes_total += d.bytes_len;
            }
        }
        if (!spans.empty() &&
            !up.UploadSpans(col->d_bytes, spans.data(), spans.size(), direct_bytes_total)) {
            return nullptr;
        }

        if (!df_mode1.empty()) {
            DictFsstDecompressToLocalDictKernel<<<static_cast<unsigned>(df_mode1.size()), 256, 0,
                                                  lease.stream>>>(
                col->d_segs, d_df_mode1, df_raw_bytes_buf.As<uint8_t>(),
                df_raw_ends_buf.As<uint32_t>(), df_tmp_syms_buf.As<uint64_t>(),
                df_tmp_slens_buf.As<uint8_t>(), col->d_idx, col->d_bytes, d_err);
        }
        if (!df_mode0.empty()) {
            if (!up.BeginTarget(d_df_mode0) ||
                !up.Append(df_mode0.data(), df_mode0.size() * sizeof(DictFsstMode0Desc), 0u) ||
                !up.Flush()) {
                return nullptr;
            }
            ReverseForwardDictKernel<<<static_cast<unsigned>(df_mode0.size()), 256, 0,
                                       lease.stream>>>(
                col->d_segs, d_df_mode0, df_raw_bytes_buf.As<uint8_t>(), col->d_idx, col->d_bytes,
                d_err);
        }
        if (!df_mode2_tiles.empty()) {
            if (!up.BeginTarget(d_df_mode2) ||
                !up.Append(df_mode2_tiles.data(),
                           df_mode2_tiles.size() * sizeof(DictFsstMode2Tile), 0u) ||
                !up.Flush()) {
                return nullptr;
            }
            DictFsstOnlyOffsetsAndStatsKernel<<<static_cast<unsigned>(df_mode2_tiles.size()), 256,
                                                0, lease.stream>>>(
                col->d_segs, d_df_mode2, df_raw_ends_buf.As<uint32_t>(), col->d_valid_bits,
                col->d_fsst_coffs, col->d_fsst_clens, d_stats, d_err);
        }
    }

    if (total_local_entries > 0ULL) {
        if (hipMemsetAsync(col->d_local_weights, 0, size_t(total_local_entries) * sizeof(uint32_t),
                           lease.stream) != hipSuccess) {
            return nullptr;
        }
        if (!dict_upload_tiles.empty()) {
            if (!up.BeginTarget(d_tiles) ||
                !up.Append(dict_upload_tiles.data(),
                           dict_upload_tiles.size() * sizeof(VNativeSegTile), 0u) ||
                !up.Flush()) {
                return nullptr;
            }
            LocalDictWeightsAndStatsKernel<<<static_cast<unsigned>(dict_upload_tiles.size()), 256,
                                             0, lease.stream>>>(
                col->d_segs, d_tiles, static_cast<uint32_t>(dict_upload_tiles.size()),
                col->d_packed, col->d_idx, col->d_valid_bits, col->d_local_weights, d_stats, d_err);
        }

        // Precompute compact per-dict-entry full hash + byte length on pure-LOCAL_DICT columns
        // while dictionary bytes are hot in L2/HBM (eliminates first-hot-run r2 build spike!).
        if (total_local_entries <= 40000000ULL && total_fsst_rows == 0ULL &&
            uncomp_flat_tiles.empty() && total_rows >= 500000ULL) {
            const size_t b_dfull = Align256(size_t(total_local_entries) * sizeof(uint64_t));
            const size_t b_dlen = Align256(size_t(total_local_entries) * sizeof(uint16_t));
            const size_t pre_bytes = b_dfull + b_dlen;
            bool pre_budget_ok = false;
            {
                tqex_lock_order::ScopedLockLevel lock_guard(tqex_lock_order::kStoreMu);
                std::lock_guard<std::mutex> lk(Store().mu);
                const size_t limit = Store().Budget();
                pre_budget_ok =
                    (pre_bytes > 0u && pre_bytes <= limit / 6u && col->vram_bytes + pre_bytes <= limit / 2u);
            }
            if (pre_budget_ok) {
                std::vector<VNativeSegTile> pre_tiles;
                for (uint32_t s = 0u; s < num_segs; ++s) {
                    const auto &sg = col->h_segs[s];
                    if (sg.encoding == TQEX_VNATIVE_SEG_LOCAL_DICT && sg.num_entries > 0u) {
                        for (uint32_t off = 0u; off < sg.num_entries; off += kVNativeScanTileRows) {
                            const uint32_t cnt = std::min(kVNativeScanTileRows, sg.num_entries - off);
                            pre_tiles.push_back({s, off, cnt, 0u});
                        }
                    }
                }
                if (!pre_tiles.empty() && pre_hash_tiles_buf.Alloc<VNativeSegTile>(pre_tiles.size())) {
                    auto pre_idx = std::make_shared<GpuVarcharHashIndex>();
                    pre_idx->total_rows = total_rows;
                    pre_idx->total_local_entries = total_local_entries;
                    pre_idx->flags = kVarcharHashFlagFull | kVarcharHashFlagLen;
                    pre_idx->host_spec_fingerprint = 0ULL;
                    pre_idx->vram_bytes = pre_bytes;
                    if (StoreAllocWithEvict(&pre_idx->d_dict_full_hash, b_dfull) &&
                        StoreAllocWithEvict(&pre_idx->d_dict_entry_len, b_dlen) &&
                        up.BeginTarget(pre_hash_tiles_buf.As<VNativeSegTile>()) &&
                        up.Append(pre_tiles.data(), pre_tiles.size() * sizeof(VNativeSegTile), 0u) &&
                        up.Flush()) {
                        const VNativeDevView pre_view = MakeVNativeDevView(*col);
                        BuildLocalDictHashEntryKernel<<<static_cast<unsigned>(pre_tiles.size()),
                                                        256, 0, lease.stream>>>(
                            pre_view, pre_hash_tiles_buf.As<VNativeSegTile>(), pre_idx->flags,
                            pre_idx->d_dict_full_hash, nullptr, pre_idx->d_dict_entry_len, nullptr);
                        col->vram_bytes += pre_bytes;
                        col->lazy_hash_idx = std::move(pre_idx);
                    }
                }
            }
        }
    }

    if (!small_fsst_segs.empty()) {
        if (!up.BeginTarget(d_small_fsst) ||
            !up.Append(small_fsst_segs.data(), small_fsst_segs.size() * sizeof(uint32_t), 0u) ||
            !up.Flush()) {
            return nullptr;
        }
        FsstUnpackAndScanSegsKernel<<<static_cast<unsigned>(small_fsst_segs.size()), 256, 0,
                                      lease.stream>>>(
            col->d_segs, d_small_fsst, static_cast<uint32_t>(small_fsst_segs.size()), col->d_packed,
            col->d_valid_bits, col->d_fsst_coffs, col->d_fsst_clens, d_stats, d_err);
    }

    for (uint32_t s : giant_fsst_segs) {
        const auto &d = col->h_segs[s];
        if (d.row_count > 16777216u) return nullptr;
        uint32_t *clens = col->d_fsst_clens + d.fsst_row_off;
        uint32_t *coffs = col->d_fsst_coffs + d.fsst_row_off;
        const unsigned blks = std::min<unsigned>(2048u, (d.row_count + 255u) / 256u);
        FsstUnpackClensOnlyKernel<<<blks, 256, 0, lease.stream>>>(
            d, col->d_packed, col->d_valid_bits, clens, d_stats);
        if (d.has_symtable) {
            TempGpuBuf scan_ends;
            scan_ends.sync_stream = lease.stream;
            if (!scan_ends.Alloc<uint32_t>(size_t(d.row_count) + 1u)) return nullptr;
            LaunchExclusiveScanU32(clens, scan_ends.As<uint32_t>(), d_scan_tmp, d.row_count,
                                   lease.stream);
            if (hipMemcpyAsync(coffs, scan_ends.As<uint32_t>(),
                               size_t(d.row_count) * sizeof(uint32_t), hipMemcpyDeviceToDevice,
                               lease.stream) != hipSuccess) {
                return nullptr;
            }
            FsstConvertExclToBackwardsCoffsKernel<<<blks, 256, 0, lease.stream>>>(
                clens, coffs, d.row_count, d.bytes_len, d_err);
        } else {
            if (hipMemsetAsync(coffs, 0, size_t(d.row_count) * sizeof(uint32_t), lease.stream) !=
                hipSuccess) {
                return nullptr;
            }
        }
    }

    if (!uncomp_flat_tiles.empty()) {
        if (!up.BeginTarget(d_tiles) ||
            !up.Append(uncomp_flat_tiles.data(),
                       uncomp_flat_tiles.size() * sizeof(VNativeSegTile), 0u) ||
            !up.Flush()) {
            return nullptr;
        }
        UncompFlatStatsKernel<<<static_cast<unsigned>(uncomp_flat_tiles.size()), 256, 0,
                                lease.stream>>>(
            col->d_segs, d_tiles, col->d_idx, col->d_valid_bits, d_stats, d_err);
    }

    uint64_t *h_stats = reinterpret_cast<uint64_t *>(lease.pinned);
    uint32_t *h_err = reinterpret_cast<uint32_t *>(lease.pinned + 32u);
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_stats, d_stats, 2u * sizeof(uint64_t), hipMemcpyDeviceToHost,
                       lease.stream) != hipSuccess ||
        hipMemcpyAsync(h_err, d_err, sizeof(uint32_t), hipMemcpyDeviceToHost, lease.stream) !=
            hipSuccess ||
        hipStreamSynchronize(lease.stream) != hipSuccess) {
        return nullptr;
    }

    const uint32_t err_val = *h_err;
    col->empty_rows = h_stats[0];
    col->null_rows = h_stats[1];
    aux.sync_stream = nullptr; // stream already synchronized
    df_raw_bytes_buf.sync_stream = nullptr;
    df_raw_ends_buf.sync_stream = nullptr;
    df_tmp_syms_buf.sync_stream = nullptr;
    df_tmp_slens_buf.sync_stream = nullptr;
    pre_hash_tiles_buf.sync_stream = nullptr;
    up.MarkStreamSynced();
    lease.Release();
    if (err_val != 0u) return nullptr;

    compressed_segs_out = comp_segs;
    return col;
}

int StoreUploadVarcharNativeComp(ColKey key, const TqexVarcharNativeSegInput *segs,
                                 uint32_t num_segs, uint64_t total_rows, int32_t has_null) {
    if (!segs || num_segs == 0u || total_rows == 0ULL) return -1;
    ColUploadFlightGuard flight(key);
    if (flight.Begin() == UploadClaim::kCoalescedHit) return 0;

    uint64_t comp_segs = 0ULL;
    auto col = BuildVarcharNativeCompCol(segs, num_segs, total_rows, has_null, comp_segs);
    if (!col) return -1;

    auto entry = std::make_shared<GpuColEntry>();
    entry->layout = COL_VARCHAR_NATIVE_COMP;
    entry->vram_bytes = col->vram_bytes;
    entry->vnative = std::move(col);
    Store().Insert(key, std::move(entry), comp_segs);
    flight.MarkSuccess();
    return 0;
}

std::shared_ptr<GpuVarcharNativeCompCol> BuildTzdbVarcharNativeCompCol(
    const ::TzdbVarcharDecodeChunkDesc *chunks, uint32_t num_chunks, const uint8_t *src_buf,
    size_t src_total_bytes, uint64_t total_rows, int32_t has_null, bool attach_hash_idx,
    uint64_t &compressed_segs_out, uint64_t allowed_base_row) {
    (void)has_null;
    compressed_segs_out = 0ULL;
    if (!chunks || num_chunks == 0u || total_rows == 0ULL || total_rows > (1ULL << 30)) {
        return nullptr;
    }

    int dev = -1;
    if (hipGetDevice(&dev) != hipSuccess || dev != 0) {
        if (hipSetDevice(0) != hipSuccess) return nullptr;
    }

    std::vector<::TzdbVarcharDecodeChunkDesc> work_chunks;
    work_chunks.reserve(num_chunks);
    bool all_zero_row_start = true;
    for (uint32_t i = 0u; i < num_chunks; ++i) {
        if (chunks[i].row_count > 0u && chunks[i].row_start != 0ULL) {
            all_zero_row_start = false;
            break;
        }
    }

    uint64_t base_row = 0ULL;
    bool base_row_set = false;
    uint64_t accum_rows = 0ULL;
    uint64_t cap_bytes = 0ULL;
    uint64_t cap_entries = 0ULL;
    bool all_sizes_exact = true;

    for (uint32_t i = 0u; i < num_chunks; ++i) {
        const ::TzdbVarcharDecodeChunkDesc &c = chunks[i];
        if (c.row_count == 0u) continue;
        if (c.row_count >= kVNativeMaxLocalId) return nullptr;
        if (c.validity_mode > TZDB_VAL_BITMASK) return nullptr;
        if (!all_zero_row_start) {
            if (!base_row_set) {
                base_row = c.row_start;
                if (base_row != 0ULL && base_row != allowed_base_row) return nullptr;
                base_row_set = true;
            }
            if (c.row_start != base_row + accum_rows) return nullptr;
        }

        if (c.validity_mode == TZDB_VAL_ALL_NULL) {
            cap_entries += 1ULL;
        } else {
            if (c.src_offset > src_total_bytes ||
                static_cast<size_t>(c.compressed_bytes) > src_total_bytes - c.src_offset) {
                return nullptr;
            }
            if (c.compressed_bytes > 0u && !src_buf) return nullptr;

            if (c.inner_codec == TZDB_INNER_VARCHAR_CONSTANT) {
                cap_entries += 2ULL;
                if (c.dict_entries >= 2u) {
                    cap_bytes += static_cast<uint64_t>(c.total_dict_bytes);
                } else {
                    cap_bytes += static_cast<uint64_t>(c.uncompressed_bytes);
                    all_sizes_exact = false;
                }
            } else if (c.inner_codec == TZDB_INNER_VARCHAR_SORTED_FC_DICT ||
                       c.inner_codec == TZDB_INNER_VARCHAR_DICT_SUBSTREAM) {
                if (c.dict_entries > 0u) {
                    if (c.dict_entries >= kVNativeMaxLocalId) return nullptr;
                    cap_entries += static_cast<uint64_t>(c.dict_entries);
                    cap_bytes += static_cast<uint64_t>(c.total_dict_bytes);
                } else {
                    cap_entries += static_cast<uint64_t>(c.row_count) + 1ULL;
                    cap_bytes += static_cast<uint64_t>(c.uncompressed_bytes);
                    all_sizes_exact = false;
                }
            } else if (c.inner_codec == TZDB_INNER_VARCHAR_RAW) {
                if (static_cast<uint64_t>(c.row_count) + 1ULL >= kVNativeMaxLocalId) return nullptr;
                cap_entries += static_cast<uint64_t>(c.row_count) + 1ULL;
                if (c.dict_entries > 0u) {
                    cap_bytes += static_cast<uint64_t>(c.total_dict_bytes);
                } else {
                    cap_bytes += static_cast<uint64_t>(c.uncompressed_bytes);
                    all_sizes_exact = false;
                }
            } else {
                return nullptr;
            }
        }
        work_chunks.push_back(c);
        accum_rows += static_cast<uint64_t>(c.row_count);
    }

    if (work_chunks.empty() || accum_rows != total_rows || work_chunks.size() >= kVNativeMaxSegs) {
        return nullptr;
    }

    const uint32_t num_segs = static_cast<uint32_t>(work_chunks.size());
    cap_bytes += static_cast<uint64_t>(num_segs) * 16ULL;
    auto col = std::make_shared<GpuVarcharNativeCompCol>();
    col->total_rows = total_rows;
    col->num_segs = num_segs;
    col->num_fsst_segs = 0u;
    col->total_fsst_rows = 0ULL;
    col->h_segs.resize(num_segs);

    size_t b_segs = Align256(static_cast<size_t>(num_segs) * sizeof(VarcharNativeSegDesc));
    size_t b_packed = std::max<size_t>(16u, Align256(static_cast<size_t>(total_rows) * sizeof(uint32_t)));
    size_t b_idx = std::max<size_t>(16u, Align256(static_cast<size_t>(cap_entries) * sizeof(uint32_t)));
    size_t b_bytes = std::max<size_t>(16u, Align256(static_cast<size_t>(cap_bytes)));
    size_t b_weights = std::max<size_t>(16u, Align256(static_cast<size_t>(cap_entries) * sizeof(uint32_t)));
    const size_t base_vram = b_segs + b_packed + b_idx + b_bytes + b_weights;

    std::shared_ptr<GpuVarcharHashIndex> pre_idx;
    if (attach_hash_idx && cap_entries > 0ULL && cap_entries <= 500000000ULL) {
        const size_t b_dfull = Align256(static_cast<size_t>(cap_entries) * sizeof(uint64_t));
        const size_t b_dlen = Align256(static_cast<size_t>(cap_entries) * sizeof(uint16_t));
        const size_t pre_bytes = b_dfull + b_dlen;
        bool pre_budget_ok = false;
        {
            tqex_lock_order::ScopedLockLevel lock_guard(tqex_lock_order::kStoreMu);
            std::lock_guard<std::mutex> lk(Store().mu);
            const size_t limit = Store().Budget();
            pre_budget_ok =
                (pre_bytes > 0u && pre_bytes <= limit / 3u && base_vram + pre_bytes <= limit);
        }
        if (pre_budget_ok) {
            pre_idx = std::make_shared<GpuVarcharHashIndex>();
            pre_idx->total_rows = total_rows;
            pre_idx->total_local_entries = cap_entries;
            pre_idx->flags = kVarcharHashFlagFull | kVarcharHashFlagLen;
            pre_idx->host_spec_fingerprint = 0ULL;
            pre_idx->vram_bytes = pre_bytes;
        }
    }

    const size_t initial_vram = base_vram + (pre_idx ? pre_idx->vram_bytes : 0u);
    {
        std::vector<std::shared_ptr<void>> garbage;
        {
            tqex_lock_order::ScopedLockLevel lock_guard(tqex_lock_order::kStoreMu);
            std::lock_guard<std::mutex> lk(Store().mu);
            Store().EvictForLocked(initial_vram, garbage);
        }
        garbage.clear();
    }

    if (!StoreAllocWithEvict(&col->d_segs, b_segs) ||
        !StoreAllocWithEvict(&col->d_packed, b_packed) ||
        !StoreAllocWithEvict(&col->d_idx, b_idx) ||
        !StoreAllocWithEvict(&col->d_bytes, b_bytes) ||
        !StoreAllocWithEvict(&col->d_local_weights, b_weights)) {
        return nullptr;
    }

    if (pre_idx) {
        const size_t b_dfull = Align256(static_cast<size_t>(cap_entries) * sizeof(uint64_t));
        const size_t b_dlen = Align256(static_cast<size_t>(cap_entries) * sizeof(uint16_t));
        if (!StoreAllocWithEvict(&pre_idx->d_dict_full_hash, b_dfull) ||
            !StoreAllocWithEvict(&pre_idx->d_dict_entry_len, b_dlen)) {
            pre_idx.reset();
        }
    }

    size_t est_h2d = b_segs;
    for (const auto &c : work_chunks) {
        if (c.validity_mode != TZDB_VAL_ALL_NULL) {
            est_h2d += static_cast<size_t>(c.compressed_bytes);
        }
    }
    const size_t req_slot =
        (est_h2d >= (1ULL << 20))
            ? tqex_fast_pool::kPinnedSlotBytes
            : std::min<size_t>(std::max<size_t>(est_h2d * 2u, 65536u),
                               tqex_fast_pool::kPinnedSlotBytes);
    tqex_fast_pool::PinnedSlotLease lease = tqex_fast_pool::AcquirePinnedSlot(req_slot, true);
    if (!lease.valid) return nullptr;
    PinnedStreamUploader up(lease);

    std::vector<::TzdbVarcharDecodedRgMeta> h_rg_meta(num_segs);
    uint64_t batch_bytes_off = 0ULL;
    uint64_t batch_entries_off = 0ULL;
    uint64_t batch_rows_off = 0ULL;

    {
        TempGpuBuf d_src_buf;
        d_src_buf.sync_stream = lease.stream;
        size_t d_src_cap = 0u;

        constexpr uint64_t kMaxBatchUncompBytes = 128ULL << 20;
        std::vector<::TzdbVarcharDecodeChunkDesc> batch_descs;
        std::vector<UploadSpan> batch_spans;

        uint32_t c0 = 0u;
        while (c0 < num_segs) {
            batch_descs.clear();
            batch_spans.clear();
            uint64_t batch_uncomp = 0ULL;
            uint64_t batch_compacted = 0ULL;

            uint32_t c1 = c0;
            while (c1 < num_segs) {
                const auto &c = work_chunks[c1];
                const uint64_t add_u = (c.validity_mode == TZDB_VAL_ALL_NULL)
                                           ? 0ULL
                                           : static_cast<uint64_t>(c.uncompressed_bytes);
                if (!batch_descs.empty() && batch_uncomp + add_u > kMaxBatchUncompBytes) {
                    break;
                }
                ::TzdbVarcharDecodeChunkDesc bd = c;
                if (c.validity_mode == TZDB_VAL_ALL_NULL) {
                    bd.src_offset = 0ULL;
                    bd.compressed_bytes = 0u;
                } else {
                    batch_compacted = tzdb_align_up_u64(batch_compacted, 8u);
                    bd.src_offset = batch_compacted;
                    if (c.compressed_bytes > 0u) {
                        batch_spans.push_back(
                            {src_buf + c.src_offset, static_cast<size_t>(c.compressed_bytes),
                             static_cast<size_t>(batch_compacted)});
                        batch_compacted += static_cast<uint64_t>(c.compressed_bytes);
                    }
                }
                batch_descs.push_back(bd);
                batch_uncomp += add_u;
                ++c1;
            }

            const size_t need_src =
                std::max<size_t>(256u, Align256(static_cast<size_t>(batch_compacted)));
            if (need_src > d_src_cap) {
                if (d_src_buf.ptr) {
                    (void)hipStreamSynchronize(lease.stream);
                    (void)hipFree(d_src_buf.ptr);
                    d_src_buf.ptr = nullptr;
                    d_src_buf.bytes = 0u;
                    d_src_cap = 0u;
                }
                if (!d_src_buf.Alloc<uint8_t>(need_src)) return nullptr;
                d_src_cap = d_src_buf.bytes;
            }
            if (!batch_spans.empty() &&
                !up.UploadSpans(d_src_buf.As<uint8_t>(), batch_spans.data(), batch_spans.size(),
                                static_cast<size_t>(batch_compacted))) {
                return nullptr;
            }

            const uint32_t batch_n = c1 - c0;
            int32_t dec_rc = TQEX_CODEC_ERR_DEVICE;
            for (int attempt = 0; attempt < 64; ++attempt) {
                ::TzdbVarcharDecodedBatchOut bout{};
                bout.d_bytes = col->d_bytes + batch_bytes_off;
                bout.d_dict_ends = col->d_idx + batch_entries_off;
                bout.d_codes = reinterpret_cast<uint32_t *>(col->d_packed) + batch_rows_off;
                bout.d_dict_weights = col->d_local_weights + batch_entries_off;
                bout.d_dict_full_hash =
                    pre_idx ? (pre_idx->d_dict_full_hash + batch_entries_off) : nullptr;
                bout.d_dict_entry_len =
                    pre_idx ? (pre_idx->d_dict_entry_len + batch_entries_off) : nullptr;
                bout.out_rg_meta = h_rg_meta.data() + c0;
                bout.bytes_cap = static_cast<size_t>(cap_bytes - batch_bytes_off);
                bout.dict_ends_cap = static_cast<size_t>(cap_entries - batch_entries_off);
                bout.codes_cap = static_cast<size_t>(total_rows - batch_rows_off);

                dec_rc = tqex_gpu_tzdb_decode_varchar_batch_v1(
                    batch_descs.data(), batch_n, d_src_buf.As<uint8_t>(),
                    static_cast<size_t>(batch_compacted), &bout,
                    TQEX_CODEC_FLAG_SRC_DEVICE | TQEX_CODEC_FLAG_DST_DEVICE,
                    static_cast<void *>(lease.stream));
                if (dec_rc == TQEX_CODEC_OK) break;

                if (dec_rc == TQEX_CODEC_ERR_OUTPUT_OVERFLOW && !all_sizes_exact) {
                    // Synthetic caller omitted dict_entries / total_dict_bytes; grow buffers using
                    // exact per-RG metadata populated by tqex_gpu_tzdb_decode_varchar_batch_v1.
                    uint64_t wave_need_bytes = 0ULL;
                    uint64_t wave_need_entries = 0ULL;
                    for (uint32_t k = 0u; k < batch_n; ++k) {
                        wave_need_bytes +=
                            tzdb_align_up_u64(static_cast<uint64_t>(h_rg_meta[c0 + k].bytes_len), 16u);
                        wave_need_entries += static_cast<uint64_t>(h_rg_meta[c0 + k].dict_entries);
                    }
                    const uint64_t min_bytes = batch_bytes_off + wave_need_bytes;
                    const uint64_t min_entries = batch_entries_off + wave_need_entries;
                    if (min_bytes > cap_bytes) {
                        const uint64_t new_cap =
                            std::max<uint64_t>(min_bytes, cap_bytes + (cap_bytes >> 1u) + 4096ULL);
                        const size_t new_b = std::max<size_t>(16u, Align256(static_cast<size_t>(new_cap)));
                        uint8_t *new_ptr = nullptr;
                        if (!StoreAllocWithEvict(&new_ptr, new_b)) return nullptr;
                        if (batch_bytes_off > 0ULL &&
                            (hipMemcpyAsync(new_ptr, col->d_bytes, static_cast<size_t>(batch_bytes_off),
                                            hipMemcpyDeviceToDevice, lease.stream) != hipSuccess ||
                             hipStreamSynchronize(lease.stream) != hipSuccess)) {
                            (void)hipFree(new_ptr);
                            return nullptr;
                        }
                        (void)hipFree(col->d_bytes);
                        col->d_bytes = new_ptr;
                        b_bytes = new_b;
                        cap_bytes = new_cap;
                    }
                    if (min_entries > cap_entries) {
                        const uint64_t new_cap =
                            std::max<uint64_t>(min_entries, cap_entries + (cap_entries >> 1u) + 256ULL);
                        const size_t new_bi =
                            std::max<size_t>(16u, Align256(static_cast<size_t>(new_cap) * sizeof(uint32_t)));
                        uint32_t *new_idx = nullptr;
                        uint32_t *new_wt = nullptr;
                        if (!StoreAllocWithEvict(&new_idx, new_bi) ||
                            !StoreAllocWithEvict(&new_wt, new_bi)) {
                            if (new_idx) (void)hipFree(new_idx);
                            if (new_wt) (void)hipFree(new_wt);
                            return nullptr;
                        }
                        if (batch_entries_off > 0ULL &&
                            (hipMemcpyAsync(new_idx, col->d_idx,
                                            static_cast<size_t>(batch_entries_off) * sizeof(uint32_t),
                                            hipMemcpyDeviceToDevice, lease.stream) != hipSuccess ||
                             hipMemcpyAsync(new_wt, col->d_local_weights,
                                            static_cast<size_t>(batch_entries_off) * sizeof(uint32_t),
                                            hipMemcpyDeviceToDevice, lease.stream) != hipSuccess ||
                             hipStreamSynchronize(lease.stream) != hipSuccess)) {
                            (void)hipFree(new_idx);
                            (void)hipFree(new_wt);
                            return nullptr;
                        }
                        (void)hipFree(col->d_idx);
                        (void)hipFree(col->d_local_weights);
                        col->d_idx = new_idx;
                        col->d_local_weights = new_wt;
                        b_idx = new_bi;
                        b_weights = new_bi;
                        if (pre_idx) {
                            const size_t new_bf =
                                Align256(static_cast<size_t>(new_cap) * sizeof(uint64_t));
                            const size_t new_bl =
                                Align256(static_cast<size_t>(new_cap) * sizeof(uint16_t));
                            uint64_t *new_fh = nullptr;
                            uint16_t *new_el = nullptr;
                            if (new_cap <= 40000000ULL &&
                                StoreAllocWithEvict(&new_fh, new_bf) &&
                                StoreAllocWithEvict(&new_el, new_bl) &&
                                (batch_entries_off == 0ULL ||
                                 (hipMemcpyAsync(new_fh, pre_idx->d_dict_full_hash,
                                                 static_cast<size_t>(batch_entries_off) * sizeof(uint64_t),
                                                 hipMemcpyDeviceToDevice, lease.stream) == hipSuccess &&
                                  hipMemcpyAsync(new_el, pre_idx->d_dict_entry_len,
                                                 static_cast<size_t>(batch_entries_off) * sizeof(uint16_t),
                                                 hipMemcpyDeviceToDevice, lease.stream) == hipSuccess &&
                                  hipStreamSynchronize(lease.stream) == hipSuccess))) {
                                (void)hipFree(pre_idx->d_dict_full_hash);
                                (void)hipFree(pre_idx->d_dict_entry_len);
                                pre_idx->d_dict_full_hash = new_fh;
                                pre_idx->d_dict_entry_len = new_el;
                                pre_idx->vram_bytes = new_bf + new_bl;
                            } else {
                                if (new_fh) (void)hipFree(new_fh);
                                if (new_el) (void)hipFree(new_el);
                                pre_idx.reset();
                            }
                        }
                        cap_entries = new_cap;
                    }
                    up.MarkStreamSynced();
                    continue;
                }

                if (dec_rc == TQEX_CODEC_ERR_DEVICE) {
                    std::vector<std::shared_ptr<void>> garbage;
                    bool evicted = false;
                    {
                        tqex_lock_order::ScopedLockLevel lock_guard(tqex_lock_order::kStoreMu);
                        std::lock_guard<std::mutex> lk(Store().mu);
                        evicted = Store().EvictOneOldestLocked(garbage);
                    }
                    garbage.clear();
                    if (evicted) continue;
                }
                break;
            }
            if (dec_rc != TQEX_CODEC_OK) return nullptr;

            // tqex_gpu_tzdb_decode_varchar_batch_v1 synchronizes lease.stream before returning.
            up.MarkStreamSynced();

            uint64_t wave_bytes_end = 0ULL;
            uint64_t add_entries = 0ULL;
            uint64_t add_rows = 0ULL;
            for (uint32_t k = 0u; k < batch_n; ++k) {
                auto &m = h_rg_meta[c0 + k];
                const uint64_t local_end =
                    tzdb_align_up_u64(m.bytes_off + static_cast<uint64_t>(m.bytes_len), 16u);
                if (local_end > wave_bytes_end) wave_bytes_end = local_end;
                m.bytes_off += batch_bytes_off;
                m.dict_ends_off += batch_entries_off;
                m.codes_off += batch_rows_off;
                add_entries += static_cast<uint64_t>(m.dict_entries);
                add_rows += static_cast<uint64_t>(m.row_count);
            }
            batch_bytes_off = tzdb_align_up_u64(batch_bytes_off + wave_bytes_end, 16u);
            batch_entries_off += add_entries;
            batch_rows_off += add_rows;
            c0 = c1;
        }
        d_src_buf.sync_stream = nullptr;
    }

    if (batch_rows_off != total_rows) return nullptr;

    std::vector<uint8_t> h_is_raw(num_segs, 0u);
    uint64_t seg_row_cursor = 0ULL;
    for (uint32_t s = 0u; s < num_segs; ++s) {
        const auto &c = work_chunks[s];
        const auto &m = h_rg_meta[s];
        if (m.dict_entries == 0u || m.dict_entries >= kVNativeMaxLocalId) return nullptr;

        VarcharNativeSegDesc &d = col->h_segs[s];
        d = VarcharNativeSegDesc{};
        d.row_start = seg_row_cursor; // normalized 0-based within this GpuVarcharNativeCompCol
        d.row_count = m.row_count;
        d.encoding = TQEX_VNATIVE_SEG_LOCAL_DICT;
        d.bit_width = 32u;
        d.has_symtable = 0u;
        d.seg_has_null = (m.has_null != 0u || c.validity_mode == TZDB_VAL_ALL_NULL) ? 1u : 0u;
        d.valid_kind = (c.validity_mode == TZDB_VAL_ALL_NULL)
                           ? static_cast<uint8_t>(TQEX_VALID_ALL_NULL)
                           : static_cast<uint8_t>(TQEX_VALID_ALL_VALID);
        d.num_entries = m.dict_entries;
        d.empty_code = m.empty_code;
        d.fsst_seg_id = 0xFFFFFFFFu;
        d.packed_off = m.codes_off * sizeof(uint32_t);
        d.packed_bytes =
            static_cast<uint32_t>(static_cast<uint64_t>(m.row_count) * sizeof(uint32_t));
        d.idx_off = m.dict_ends_off;
        d.idx_count = m.dict_entries;
        d.bytes_off = m.bytes_off;
        d.bytes_len = m.bytes_len;
        d.weights_off = m.dict_ends_off;
        d.fsst_row_off = 0ULL;
        d.valid_off = 0ULL;
        d.valid_bytes = 0u;

        if (c.validity_mode != TZDB_VAL_ALL_NULL && c.inner_codec == TZDB_INNER_VARCHAR_RAW) {
            h_is_raw[s] = 1u;
        }
        seg_row_cursor += static_cast<uint64_t>(m.row_count);
    }

    if (!up.BeginTarget(col->d_segs) ||
        !up.Append(col->h_segs.data(), static_cast<size_t>(num_segs) * sizeof(VarcharNativeSegDesc),
                   0u) ||
        !up.Flush()) {
        return nullptr;
    }

    TempGpuBuf aux;
    aux.sync_stream = lease.stream;
    const size_t aux_bytes = 512u + Align256(static_cast<size_t>(num_segs));
    if (!aux.Alloc<uint8_t>(aux_bytes)) return nullptr;
    BumpAlloc aba(aux.As<uint8_t>(), aux.bytes);
    uint64_t *d_stats = aba.Alloc<uint64_t>(2u);
    uint8_t *d_is_raw = aba.Alloc<uint8_t>(num_segs);
    if (!d_stats || !d_is_raw) return nullptr;

    if (hipMemsetAsync(d_stats, 0, 2u * sizeof(uint64_t), lease.stream) != hipSuccess ||
        !up.BeginTarget(d_is_raw) || !up.Append(h_is_raw.data(), num_segs, 0u) || !up.Flush()) {
        return nullptr;
    }

    const uint32_t grid = std::min<uint32_t>(num_segs, 4096u);
    SumTzdbVarcharNullEmptyKernel<<<grid, 256, 0, lease.stream>>>(
        col->d_segs, d_is_raw, num_segs, col->d_idx, col->d_local_weights, d_stats);

    uint64_t *h_stats = reinterpret_cast<uint64_t *>(lease.pinned);
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_stats, d_stats, 2u * sizeof(uint64_t), hipMemcpyDeviceToHost,
                       lease.stream) != hipSuccess ||
        hipStreamSynchronize(lease.stream) != hipSuccess) {
        return nullptr;
    }

    col->empty_rows = h_stats[0];
    col->null_rows = h_stats[1];
    col->has_null = (col->null_rows > 0ULL);
    col->total_local_entries = batch_entries_off;
    col->packed_bytes = static_cast<size_t>(total_rows) * sizeof(uint32_t);
    col->idx_count = static_cast<size_t>(batch_entries_off);
    col->bytes_len = static_cast<size_t>(batch_bytes_off);
    col->valid_bytes = 0u;
    col->vram_bytes = b_segs + b_packed + b_idx + b_bytes + b_weights;

    if (pre_idx) {
        pre_idx->total_local_entries = col->total_local_entries;
        col->vram_bytes += pre_idx->vram_bytes;
        col->lazy_hash_idx = std::move(pre_idx);
    }

    aux.sync_stream = nullptr;
    up.MarkStreamSynced();
    lease.Release();
    compressed_segs_out = static_cast<uint64_t>(num_segs);
    return col;
}

int StoreUploadTzdbVarcharCol(ColKey key, const ::TzdbVarcharDecodeChunkDesc *chunks,
                              uint32_t num_chunks, const uint8_t *src_buf, size_t src_total_bytes,
                              uint64_t total_rows, int32_t has_null) {
    if (!chunks || num_chunks == 0u || total_rows == 0ULL) return -1;
    ColUploadFlightGuard flight(key);
    if (flight.Begin() == UploadClaim::kCoalescedHit) return 0;

    uint64_t comp_segs = 0ULL;
    auto col = BuildTzdbVarcharNativeCompCol(chunks, num_chunks, src_buf, src_total_bytes,
                                             total_rows, has_null, /*attach_hash_idx=*/true,
                                             comp_segs, 0ULL);
    if (!col) return -1;

    auto entry = std::make_shared<GpuColEntry>();
    entry->layout = COL_VARCHAR_NATIVE_COMP;
    entry->vram_bytes = col->vram_bytes;
    entry->vnative = std::move(col);
    Store().Insert(key, std::move(entry), comp_segs);
    flight.MarkSuccess();
    return 0;
}

using TzdbVarcharWaveReadFn = int (*)(void *ctx, uint32_t rg_begin, uint32_t rg_end,
                                      uint8_t *dst_pinned_4k, size_t dst_cap,
                                      ::TzdbVarcharDecodeChunkDesc *wave_descs,
                                      size_t *out_bytes_written);

static std::shared_ptr<GpuVarcharNativeCompCol> BuildTzdbVarcharNativeCompColStream(
    const ::TzdbVarcharDecodeChunkDesc *chunks, uint32_t num_chunks, uint64_t total_rows,
    int32_t has_null, bool attach_hash_idx, TzdbVarcharWaveReadFn wave_read_fn, void *wave_ctx,
    uint64_t &compressed_segs_out) {
    (void)has_null;
    compressed_segs_out = 0ULL;
    if (!chunks || num_chunks == 0u || total_rows == 0ULL || total_rows > (1ULL << 30) ||
        !wave_read_fn) {
        return nullptr;
    }

    int dev = -1;
    if (hipGetDevice(&dev) != hipSuccess || dev != 0) {
        if (hipSetDevice(0) != hipSuccess) return nullptr;
    }

    uint64_t accum_rows = 0ULL;
    uint64_t cap_bytes = 0ULL;
    uint64_t cap_entries = 0ULL;
    for (uint32_t i = 0u; i < num_chunks; ++i) {
        const auto &c = chunks[i];
        if (c.row_count == 0u || c.row_count >= kVNativeMaxLocalId ||
            c.validity_mode > TZDB_VAL_BITMASK) {
            return nullptr;
        }
        if (c.validity_mode == TZDB_VAL_ALL_NULL) {
            cap_entries += 1ULL;
        } else if (c.inner_codec == TZDB_INNER_VARCHAR_CONSTANT) {
            cap_entries += 2ULL;
            cap_bytes += (c.dict_entries >= 2u) ? static_cast<uint64_t>(c.total_dict_bytes)
                                                : static_cast<uint64_t>(c.uncompressed_bytes);
        } else if (c.inner_codec == TZDB_INNER_VARCHAR_SORTED_FC_DICT ||
                   c.inner_codec == TZDB_INNER_VARCHAR_DICT_SUBSTREAM) {
            if (c.dict_entries == 0u || c.dict_entries >= kVNativeMaxLocalId) return nullptr;
            cap_entries += static_cast<uint64_t>(c.dict_entries);
            cap_bytes += static_cast<uint64_t>(c.total_dict_bytes);
        } else if (c.inner_codec == TZDB_INNER_VARCHAR_RAW) {
            if (static_cast<uint64_t>(c.row_count) + 1ULL >= kVNativeMaxLocalId) return nullptr;
            cap_entries += static_cast<uint64_t>(c.row_count) + 1ULL;
            cap_bytes += (c.dict_entries > 0u) ? static_cast<uint64_t>(c.total_dict_bytes)
                                               : static_cast<uint64_t>(c.uncompressed_bytes);
        } else {
            return nullptr;
        }
        accum_rows += static_cast<uint64_t>(c.row_count);
    }
    if (accum_rows != total_rows || num_chunks >= kVNativeMaxSegs) return nullptr;

    const uint32_t num_segs = num_chunks;
    cap_bytes += static_cast<uint64_t>(num_segs) * 16ULL;
    auto col = std::make_shared<GpuVarcharNativeCompCol>();
    col->total_rows = total_rows;
    col->num_segs = num_segs;
    col->num_fsst_segs = 0u;
    col->total_fsst_rows = 0ULL;
    col->h_segs.resize(num_segs);

    size_t b_segs = Align256(static_cast<size_t>(num_segs) * sizeof(VarcharNativeSegDesc));
    size_t b_packed = std::max<size_t>(16u, Align256(static_cast<size_t>(total_rows) * sizeof(uint32_t)));
    size_t b_idx = std::max<size_t>(16u, Align256(static_cast<size_t>(cap_entries) * sizeof(uint32_t)));
    size_t b_bytes = std::max<size_t>(16u, Align256(static_cast<size_t>(cap_bytes)));
    size_t b_weights = std::max<size_t>(16u, Align256(static_cast<size_t>(cap_entries) * sizeof(uint32_t)));
    const size_t base_vram = b_segs + b_packed + b_idx + b_bytes + b_weights;

    std::shared_ptr<GpuVarcharHashIndex> pre_idx;
    if (attach_hash_idx && cap_entries > 0ULL && cap_entries <= 500000000ULL) {
        const size_t b_dfull = Align256(static_cast<size_t>(cap_entries) * sizeof(uint64_t));
        const size_t b_dlen = Align256(static_cast<size_t>(cap_entries) * sizeof(uint16_t));
        const size_t pre_bytes = b_dfull + b_dlen;
        bool pre_budget_ok = false;
        {
            tqex_lock_order::ScopedLockLevel lock_guard(tqex_lock_order::kStoreMu);
            std::lock_guard<std::mutex> lk(Store().mu);
            const size_t limit = Store().Budget();
            pre_budget_ok =
                (pre_bytes > 0u && pre_bytes <= limit / 3u && base_vram + pre_bytes <= limit);
        }
        if (pre_budget_ok) {
            pre_idx = std::make_shared<GpuVarcharHashIndex>();
            pre_idx->total_rows = total_rows;
            pre_idx->total_local_entries = cap_entries;
            pre_idx->flags = kVarcharHashFlagFull | kVarcharHashFlagLen;
            pre_idx->host_spec_fingerprint = 0ULL;
            pre_idx->vram_bytes = pre_bytes;
        }
    }

    const size_t initial_vram = base_vram + (pre_idx ? pre_idx->vram_bytes : 0u);
    {
        std::vector<std::shared_ptr<void>> garbage;
        {
            tqex_lock_order::ScopedLockLevel lock_guard(tqex_lock_order::kStoreMu);
            std::lock_guard<std::mutex> lk(Store().mu);
            Store().EvictForLocked(initial_vram, garbage);
        }
        garbage.clear();
    }

    if (!StoreAllocWithEvict(&col->d_segs, b_segs) ||
        !StoreAllocWithEvict(&col->d_packed, b_packed) ||
        !StoreAllocWithEvict(&col->d_idx, b_idx) ||
        !StoreAllocWithEvict(&col->d_bytes, b_bytes) ||
        !StoreAllocWithEvict(&col->d_local_weights, b_weights)) {
        return nullptr;
    }
    if (pre_idx) {
        const size_t b_dfull = Align256(static_cast<size_t>(cap_entries) * sizeof(uint64_t));
        const size_t b_dlen = Align256(static_cast<size_t>(cap_entries) * sizeof(uint16_t));
        if (!StoreAllocWithEvict(&pre_idx->d_dict_full_hash, b_dfull) ||
            !StoreAllocWithEvict(&pre_idx->d_dict_entry_len, b_dlen)) {
            pre_idx.reset();
        }
    }

    size_t est_uncomp_total = 0u;
    for (uint32_t i = 0u; i < num_segs; ++i) {
        if (chunks[i].validity_mode != TZDB_VAL_ALL_NULL) {
            est_uncomp_total += static_cast<size_t>(tzdb_align_up_u64(std::max<uint64_t>(chunks[i].uncompressed_bytes, chunks[i].compressed_bytes), 4096u));
        }
    }
    const size_t want_slot = std::min<size_t>(
        tqex_fast_pool::DefaultPinnedSlotBytes(),
        std::max<size_t>(8ULL << 20, est_uncomp_total * 2u + (2ULL << 20)));
    tqex_fast_pool::PinnedSlotLease lease = tqex_fast_pool::AcquirePinnedSlot(want_slot, true);
    if (!lease.valid) return nullptr;

    // Partition chunks into waves matching half of the acquired PinnedSlotLease.
    const size_t kMaxWaveBytes =
        (lease.bytes >= (128ULL << 20)) ? (60ULL << 20)
        : (lease.bytes >= (64ULL << 20)) ? (30ULL << 20)
        : (lease.bytes >= (32ULL << 20)) ? (15ULL << 20)
        : (lease.bytes >= (16ULL << 20)) ? (7ULL << 20)
                                         : (3ULL << 20);
    struct WaveRange {
        uint32_t c0;
        uint32_t c1;
        size_t need_buf;
    };
    std::vector<WaveRange> waves;
    size_t max_slot_bytes = 0u;
    for (uint32_t c0 = 0u; c0 < num_segs;) {
        uint32_t c1 = c0;
        size_t w_bytes = 0u;
        while (c1 < num_segs) {
            const auto &c = chunks[c1];
            const size_t u = (c.validity_mode == TZDB_VAL_ALL_NULL)
                                 ? 0u
                                 : static_cast<size_t>(tzdb_align_up_u64(c.uncompressed_bytes, 4096u));
            const size_t k = (c.validity_mode == TZDB_VAL_ALL_NULL)
                                 ? 0u
                                 : static_cast<size_t>(tzdb_align_up_u64(c.compressed_bytes, 4096u));
            const size_t add = std::max<size_t>(u, k) + 8192u;
            if (c1 > c0 && w_bytes + add > kMaxWaveBytes) break;
            w_bytes += add;
            ++c1;
        }
        const size_t need = tzdb_align_up_u64(std::max<size_t>(4096u, w_bytes + 65536u), 4096u);
        waves.push_back(WaveRange{c0, c1, need});
        if (need > max_slot_bytes) max_slot_bytes = need;
        c0 = c1;
    }

    struct PinnedRing2 {
        uint8_t *buf[2] = {nullptr, nullptr};
        size_t cap = 0u;
        bool owned = false;
        bool Init(size_t bytes, uint8_t *pool_pinned, size_t pool_bytes) {
            const size_t half_pool = (pool_bytes >> 1u) & ~static_cast<size_t>(4095u);
            if (pool_pinned != nullptr && bytes <= half_pool) {
                buf[0] = pool_pinned;
                buf[1] = pool_pinned + half_pool;
                cap = half_pool;
                owned = false;
                return true;
            }
            cap = bytes;
            owned = true;
            for (int s = 0; s < 2; ++s) {
                if (hipHostMalloc(&buf[s], bytes, hipHostMallocNonCoherent) != hipSuccess) {
                    (void)hipGetLastError();
                    Free();
                    return false;
                }
            }
            return true;
        }
        void Free() {
            if (owned) {
                for (int s = 0; s < 2; ++s) {
                    if (buf[s]) {
                        (void)hipHostFree(buf[s]);
                        buf[s] = nullptr;
                    }
                }
            } else {
                buf[0] = nullptr;
                buf[1] = nullptr;
            }
            cap = 0u;
            owned = false;
        }
        ~PinnedRing2() { Free(); }
    } ring;
    if (!ring.Init(max_slot_bytes, lease.pinned, lease.bytes)) return nullptr;

    struct RingState {
        std::mutex mu;
        std::condition_variable cv;
        bool ready[2] = {false, false};
        bool failed = false;
        bool abort = false;
        size_t wave_bytes[2] = {0u, 0u};
        std::vector<::TzdbVarcharDecodeChunkDesc> wave_descs[2];
    } rs;

    std::thread reader_thr([&]() {
        for (size_t wi = 0u; wi < waves.size(); ++wi) {
            const int s = static_cast<int>(wi & 1u);
            {
                std::unique_lock<std::mutex> lk(rs.mu);
                rs.cv.wait(lk, [&]() { return !rs.ready[s] || rs.abort; });
                if (rs.abort) return;
            }
            const WaveRange &wr = waves[wi];
            const uint32_t wn = wr.c1 - wr.c0;
            std::vector<::TzdbVarcharDecodeChunkDesc> descs(wn);
            for (uint32_t k = 0u; k < wn; ++k) {
                descs[k] = chunks[wr.c0 + k];
            }
            size_t got_bytes = 0u;
            const int rrc = wave_read_fn(wave_ctx, wr.c0, wr.c1, ring.buf[s], ring.cap,
                                         descs.data(), &got_bytes);
            {
                std::lock_guard<std::mutex> lk(rs.mu);
                if (rrc != 0 || got_bytes > ring.cap) {
                    rs.failed = true;
                    rs.ready[s] = true;
                    rs.cv.notify_all();
                    return;
                }
                rs.wave_descs[s] = std::move(descs);
                rs.wave_bytes[s] = got_bytes;
                rs.ready[s] = true;
                rs.cv.notify_all();
            }
        }
    });

    struct ThreadJoinGuard {
        std::thread &t;
        RingState &rs;
        ~ThreadJoinGuard() {
            {
                std::lock_guard<std::mutex> lk(rs.mu);
                rs.abort = true;
                rs.cv.notify_all();
            }
            if (t.joinable()) t.join();
        }
    } join_guard{reader_thr, rs};

    std::vector<::TzdbVarcharDecodedRgMeta> h_rg_meta(num_segs);
    uint64_t batch_bytes_off = 0ULL;
    uint64_t batch_entries_off = 0ULL;
    uint64_t batch_rows_off = 0ULL;

    {
        TempGpuBuf d_src_buf;
        d_src_buf.sync_stream = lease.stream;
        size_t d_src_cap = 0u;

        for (size_t wi = 0u; wi < waves.size(); ++wi) {
            const int s = static_cast<int>(wi & 1u);
            size_t got_bytes = 0u;
            std::vector<::TzdbVarcharDecodeChunkDesc> batch_descs;
            {
                std::unique_lock<std::mutex> lk(rs.mu);
                rs.cv.wait(lk, [&]() { return rs.ready[s]; });
                if (rs.failed) return nullptr;
                got_bytes = rs.wave_bytes[s];
                batch_descs = std::move(rs.wave_descs[s]);
            }

            const WaveRange &wr = waves[wi];
            const uint32_t batch_n = wr.c1 - wr.c0;
            const size_t need_src = std::max<size_t>(256u, Align256(got_bytes));
            uint8_t *d_src_use = nullptr;
            if (lease.device_staging != nullptr && need_src <= lease.device_staging_bytes) {
                d_src_use = lease.device_staging;
            } else {
                if (need_src > d_src_cap) {
                    if (d_src_buf.ptr) {
                        (void)hipStreamSynchronize(lease.stream);
                        (void)hipFree(d_src_buf.ptr);
                        d_src_buf.ptr = nullptr;
                        d_src_buf.bytes = 0u;
                        d_src_cap = 0u;
                    }
                    if (!d_src_buf.Alloc<uint8_t>(need_src)) return nullptr;
                    d_src_cap = d_src_buf.bytes;
                }
                d_src_use = d_src_buf.As<uint8_t>();
            }
            if (got_bytes > 0u) {
                if (hipMemcpyAsync(d_src_use, ring.buf[s], got_bytes,
                                   hipMemcpyHostToDevice, lease.stream) != hipSuccess) {
                    (void)hipGetLastError();
                    return nullptr;
                }
            }

            int32_t dec_rc = TQEX_CODEC_ERR_DEVICE;
            for (int attempt = 0; attempt < 32; ++attempt) {
                ::TzdbVarcharDecodedBatchOut bout{};
                bout.d_bytes = col->d_bytes + batch_bytes_off;
                bout.d_dict_ends = col->d_idx + batch_entries_off;
                bout.d_codes = reinterpret_cast<uint32_t *>(col->d_packed) + batch_rows_off;
                bout.d_dict_weights = col->d_local_weights + batch_entries_off;
                bout.d_dict_full_hash =
                    pre_idx ? (pre_idx->d_dict_full_hash + batch_entries_off) : nullptr;
                bout.d_dict_entry_len =
                    pre_idx ? (pre_idx->d_dict_entry_len + batch_entries_off) : nullptr;
                bout.out_rg_meta = h_rg_meta.data() + wr.c0;
                bout.bytes_cap = static_cast<size_t>(cap_bytes - batch_bytes_off);
                bout.dict_ends_cap = static_cast<size_t>(cap_entries - batch_entries_off);
                bout.codes_cap = static_cast<size_t>(total_rows - batch_rows_off);

                dec_rc = tqex_gpu_tzdb_decode_varchar_batch_v1(
                    batch_descs.data(), batch_n, d_src_use, got_bytes, &bout,
                    TQEX_CODEC_FLAG_SRC_DEVICE | TQEX_CODEC_FLAG_DST_DEVICE,
                    static_cast<void *>(lease.stream));
                if (dec_rc != TQEX_CODEC_ERR_DEVICE) break;
                std::vector<std::shared_ptr<void>> garbage;
                bool evicted = false;
                {
                    tqex_lock_order::ScopedLockLevel lock_guard(tqex_lock_order::kStoreMu);
                    std::lock_guard<std::mutex> lk(Store().mu);
                    evicted = Store().EvictOneOldestLocked(garbage);
                }
                garbage.clear();
                if (!evicted) break;
            }
            if (dec_rc != TQEX_CODEC_OK) return nullptr;

            // Release pinned slot back to producer (stream already synced by decode_varchar_batch_v1).
            {
                std::lock_guard<std::mutex> lk(rs.mu);
                rs.ready[s] = false;
                rs.cv.notify_all();
            }

            uint64_t wave_bytes_end = 0ULL;
            uint64_t add_entries = 0ULL;
            uint64_t add_rows = 0ULL;
            for (uint32_t k = 0u; k < batch_n; ++k) {
                auto &m = h_rg_meta[wr.c0 + k];
                const uint64_t local_end =
                    tzdb_align_up_u64(m.bytes_off + static_cast<uint64_t>(m.bytes_len), 16u);
                if (local_end > wave_bytes_end) wave_bytes_end = local_end;
                m.bytes_off += batch_bytes_off;
                m.dict_ends_off += batch_entries_off;
                m.codes_off += batch_rows_off;
                add_entries += static_cast<uint64_t>(m.dict_entries);
                add_rows += static_cast<uint64_t>(m.row_count);
            }
            batch_bytes_off = tzdb_align_up_u64(batch_bytes_off + wave_bytes_end, 16u);
            batch_entries_off += add_entries;
            batch_rows_off += add_rows;
        }
        d_src_buf.sync_stream = nullptr;
    }

    if (batch_rows_off != total_rows) return nullptr;

    std::vector<uint8_t> h_is_raw(num_segs, 0u);
    uint64_t seg_row_cursor = 0ULL;
    for (uint32_t s = 0u; s < num_segs; ++s) {
        const auto &c = chunks[s];
        const auto &m = h_rg_meta[s];
        if (m.dict_entries == 0u || m.dict_entries >= kVNativeMaxLocalId) return nullptr;

        VarcharNativeSegDesc &d = col->h_segs[s];
        d = VarcharNativeSegDesc{};
        d.row_start = seg_row_cursor;
        d.row_count = m.row_count;
        d.encoding = TQEX_VNATIVE_SEG_LOCAL_DICT;
        d.bit_width = 32u;
        d.has_symtable = 0u;
        d.seg_has_null = (m.has_null != 0u || c.validity_mode == TZDB_VAL_ALL_NULL) ? 1u : 0u;
        d.valid_kind = (c.validity_mode == TZDB_VAL_ALL_NULL)
                           ? static_cast<uint8_t>(TQEX_VALID_ALL_NULL)
                           : static_cast<uint8_t>(TQEX_VALID_ALL_VALID);
        d.num_entries = m.dict_entries;
        d.empty_code = m.empty_code;
        d.fsst_seg_id = 0xFFFFFFFFu;
        d.packed_off = m.codes_off * sizeof(uint32_t);
        d.packed_bytes =
            static_cast<uint32_t>(static_cast<uint64_t>(m.row_count) * sizeof(uint32_t));
        d.idx_off = m.dict_ends_off;
        d.idx_count = m.dict_entries;
        d.bytes_off = m.bytes_off;
        d.bytes_len = m.bytes_len;
        d.weights_off = m.dict_ends_off;
        d.fsst_row_off = 0ULL;
        d.valid_off = 0ULL;
        d.valid_bytes = 0u;
        if (c.validity_mode != TZDB_VAL_ALL_NULL && c.inner_codec == TZDB_INNER_VARCHAR_RAW) {
            h_is_raw[s] = 1u;
        }
        seg_row_cursor += static_cast<uint64_t>(m.row_count);
    }

    TempGpuBuf aux;
    aux.sync_stream = lease.stream;
    const size_t aux_bytes = 512u + Align256(static_cast<size_t>(num_segs));
    if (!aux.Alloc<uint8_t>(aux_bytes)) return nullptr;
    BumpAlloc aba(aux.As<uint8_t>(), aux.bytes);
    uint64_t *d_stats = aba.Alloc<uint64_t>(2u);
    uint8_t *d_is_raw = aba.Alloc<uint8_t>(num_segs);
    if (!d_stats || !d_is_raw) return nullptr;

    if (hipMemcpyAsync(col->d_segs, col->h_segs.data(),
                       static_cast<size_t>(num_segs) * sizeof(VarcharNativeSegDesc),
                       hipMemcpyHostToDevice, lease.stream) != hipSuccess ||
        hipMemsetAsync(d_stats, 0, 2u * sizeof(uint64_t), lease.stream) != hipSuccess ||
        hipMemcpyAsync(d_is_raw, h_is_raw.data(), num_segs, hipMemcpyHostToDevice, lease.stream) !=
            hipSuccess) {
        (void)hipGetLastError();
        return nullptr;
    }

    const uint32_t grid = std::min<uint32_t>(num_segs, 4096u);
    SumTzdbVarcharNullEmptyKernel<<<grid, 256, 0, lease.stream>>>(
        col->d_segs, d_is_raw, num_segs, col->d_idx, col->d_local_weights, d_stats);

    uint64_t *h_stats = reinterpret_cast<uint64_t *>(lease.pinned);
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_stats, d_stats, 2u * sizeof(uint64_t), hipMemcpyDeviceToHost,
                       lease.stream) != hipSuccess ||
        hipStreamSynchronize(lease.stream) != hipSuccess) {
        (void)hipGetLastError();
        return nullptr;
    }

    col->empty_rows = h_stats[0];
    col->null_rows = h_stats[1];
    col->has_null = (col->null_rows > 0ULL);
    col->total_local_entries = batch_entries_off;
    col->packed_bytes = static_cast<size_t>(total_rows) * sizeof(uint32_t);
    col->idx_count = static_cast<size_t>(batch_entries_off);
    col->bytes_len = static_cast<size_t>(batch_bytes_off);
    col->valid_bytes = 0u;
    col->vram_bytes = b_segs + b_packed + b_idx + b_bytes + b_weights;

    if (pre_idx) {
        pre_idx->total_local_entries = col->total_local_entries;
        col->vram_bytes += pre_idx->vram_bytes;
        col->lazy_hash_idx = std::move(pre_idx);
    }

    aux.sync_stream = nullptr;
    lease.Release();
    compressed_segs_out = static_cast<uint64_t>(num_segs);
    return col;
}

int StoreUploadTzdbVarcharStream(ColKey key, const ::TzdbVarcharDecodeChunkDesc *chunks,
                                 uint32_t num_chunks, uint64_t total_rows, int32_t has_null,
                                 TzdbVarcharWaveReadFn wave_read_fn, void *wave_ctx) {
    if (!chunks || num_chunks == 0u || total_rows == 0ULL || !wave_read_fn) return -1;
    ColUploadFlightGuard flight(key);
    if (flight.Begin() == UploadClaim::kCoalescedHit) return 0;

    uint64_t comp_segs = 0ULL;
    auto col = BuildTzdbVarcharNativeCompColStream(chunks, num_chunks, total_rows, has_null,
                                                   /*attach_hash_idx=*/true, wave_read_fn,
                                                   wave_ctx, comp_segs);
    if (!col) return -1;

    auto entry = std::make_shared<GpuColEntry>();
    entry->layout = COL_VARCHAR_NATIVE_COMP;
    entry->vram_bytes = col->vram_bytes;
    entry->vnative = std::move(col);
    Store().Insert(key, std::move(entry), comp_segs);
    flight.MarkSuccess();
    return 0;
}

// ============================================================================
// Public Internal API 2: EnsureVarcharHashIndex (Orphan-Free Lazy Side-Index)
// ============================================================================
std::shared_ptr<GpuVarcharHashIndex> EnsureVarcharHashIndex(
    ColKey key, const std::shared_ptr<GpuColEntry> &entry,
    uint32_t required_flags, hipStream_t stream) {
    if (!entry || entry->layout != COL_VARCHAR_NATIVE_COMP || !entry->vnative || !required_flags ||
        !stream) {
        return nullptr;
    }
    const uint64_t default_url_fp =
        CaptureSpecFingerprint64(MakeDefaultUrlCaptureSpec());
    auto existing = Store().GetLazyHashIndex(entry);
    uint32_t build_flags = required_flags;
    if (existing) {
        const bool flags_ok = (existing->flags & required_flags) == required_flags;
        const bool fp_ok = ((required_flags & kVarcharHashFlagHost) == 0u) ||
                           (existing->host_spec_fingerprint == default_url_fp);
        if (flags_ok && fp_ok) return existing;
        // Upgrade existing lazy side-index to the union of existing and requested flags
        // (e.g., upload-time Full|Len upgraded on-demand to Full|Host|Len without breaking readers).
        if ((existing->flags & kVarcharHashFlagHost) != 0u &&
            existing->host_spec_fingerprint != default_url_fp &&
            (required_flags & kVarcharHashFlagHost) == 0u) {
            build_flags = required_flags;
        } else {
            build_flags = existing->flags | required_flags;
        }
    }

    const GpuVarcharNativeCompCol &col = *entry->vnative;
    if (col.total_rows == 0ULL || col.total_rows > (1ULL << 30)) return nullptr;

    const bool want_full = (build_flags & kVarcharHashFlagFull) != 0u;
    const bool want_host = (build_flags & kVarcharHashFlagHost) != 0u;
    const bool want_len = (build_flags & kVarcharHashFlagLen) != 0u;

    std::vector<VNativeSegTile> dict_entry_tiles, dict_row_tiles, fsst_tiles, flat_tiles;
    BuildSegmentWorkTiles(col, kVNativeScanTileRows, dict_entry_tiles, fsst_tiles, flat_tiles);
    dict_entry_tiles.clear();
    for (uint32_t s = 0u; s < col.num_segs; ++s) {
        const auto &sg = col.h_segs[s];
        if (sg.encoding == TQEX_VNATIVE_SEG_LOCAL_DICT && sg.num_entries > 0u) {
            for (uint32_t off = 0u; off < sg.num_entries; off += kVNativeScanTileRows) {
                const uint32_t cnt = std::min(kVNativeScanTileRows, sg.num_entries - off);
                dict_entry_tiles.push_back({s, off, cnt, 0u});
            }
        }
    }
    const bool has_dict = (col.total_local_entries > 0ULL && !dict_entry_tiles.empty());
    const bool has_row_segs = (!fsst_tiles.empty() || !flat_tiles.empty());

    // Keep compact per-dict-entry arrays for LOCAL_DICT segments; allocate per-row arrays
    // (d_full_hash/d_host_hash/d_row_len) ONLY when non-dict row segments (FSST/FLAT) exist,
    // saving 800 MB VRAM and 100M-row scatter on pure-LOCAL_DICT columns.
    const bool alloc_row_full = want_full && has_row_segs;
    const bool alloc_row_host = want_host && has_row_segs;
    const bool alloc_row_len = want_len && has_row_segs;
    const bool alloc_dict_full = want_full && has_dict;
    const bool alloc_dict_host = want_host && has_dict;
    const bool alloc_dict_len = want_len && has_dict;

    const size_t b_full = alloc_row_full ? Align256(size_t(col.total_rows) * sizeof(uint64_t)) : 0u;
    const size_t b_host = alloc_row_host ? Align256(size_t(col.total_rows) * sizeof(uint64_t)) : 0u;
    const size_t b_len = alloc_row_len ? Align256(size_t(col.total_rows) * sizeof(uint16_t)) : 0u;
    const size_t b_dfull =
        alloc_dict_full ? Align256(size_t(col.total_local_entries) * sizeof(uint64_t)) : 0u;
    const size_t b_dhost =
        alloc_dict_host ? Align256(size_t(col.total_local_entries) * sizeof(uint64_t)) : 0u;
    const size_t b_dlen =
        alloc_dict_len ? Align256(size_t(col.total_local_entries) * sizeof(uint16_t)) : 0u;
    const size_t sub_bytes = b_full + b_host + b_len + b_dfull + b_dhost + b_dlen;
    if (sub_bytes == 0u) return nullptr;

    {
        tqex_lock_order::ScopedLockLevel lock_guard(tqex_lock_order::kStoreMu);
        std::lock_guard<std::mutex> lk(Store().mu);
        const size_t limit = Store().Budget();
        const size_t old_b = existing ? existing->vram_bytes : 0u;
        const size_t base_vram =
            (entry->vram_bytes >= old_b) ? (entry->vram_bytes - old_b) : 0u;
        if (sub_bytes > limit / 3u || base_vram + sub_bytes > limit) {
            return nullptr;
        }
    }

    auto idx = std::make_shared<GpuVarcharHashIndex>();
    idx->total_rows = col.total_rows;
    idx->total_local_entries = col.total_local_entries;
    idx->flags = build_flags;
    idx->host_spec_fingerprint = want_host ? default_url_fp : 0ULL;
    idx->vram_bytes = sub_bytes;

    if (b_full > 0u && !StoreAllocWithEvict(&idx->d_full_hash, b_full, entry.get())) return nullptr;
    if (b_host > 0u && !StoreAllocWithEvict(&idx->d_host_hash, b_host, entry.get())) return nullptr;
    if (b_len > 0u && !StoreAllocWithEvict(&idx->d_row_len, b_len, entry.get())) return nullptr;
    if (b_dfull > 0u && !StoreAllocWithEvict(&idx->d_dict_full_hash, b_dfull, entry.get())) {
        return nullptr;
    }
    if (b_dhost > 0u && !StoreAllocWithEvict(&idx->d_dict_host_hash, b_dhost, entry.get())) {
        return nullptr;
    }
    if (b_dlen > 0u && !StoreAllocWithEvict(&idx->d_dict_entry_len, b_dlen, entry.get())) {
        return nullptr;
    }

    const bool need_scatter = (has_dict && (idx->d_full_hash != nullptr ||
                                            idx->d_host_hash != nullptr ||
                                            idx->d_row_len != nullptr));
    if (need_scatter) {
        for (uint32_t s = 0u; s < col.num_segs; ++s) {
            if (col.h_segs[s].encoding == TQEX_VNATIVE_SEG_LOCAL_DICT) {
                for (uint32_t off = 0u; off < col.h_segs[s].row_count; off += kVNativeScanTileRows) {
                    const uint32_t cnt = std::min(kVNativeScanTileRows, col.h_segs[s].row_count - off);
                    dict_row_tiles.push_back({s, off, cnt, 0u});
                }
            }
        }
    }

    const size_t max_tiles = std::max(
        std::max(dict_entry_tiles.size(), dict_row_tiles.size()),
        std::max(fsst_tiles.size(), flat_tiles.size()));
    const size_t tmp_need = Align256(max_tiles * sizeof(VNativeSegTile)) + 512u;

    TempGpuBuf tmp;
    tmp.sync_stream = stream;
    if (!tmp.Alloc<uint8_t>(tmp_need, entry.get())) return nullptr;

    BumpAlloc ba(tmp.As<uint8_t>(), tmp.bytes);
    uint32_t *d_ovf = ba.Alloc<uint32_t>(1u);
    VNativeSegTile *d_tiles = (max_tiles > 0u) ? ba.Alloc<VNativeSegTile>(max_tiles) : nullptr;
    uint64_t *d_efull = idx->d_dict_full_hash;
    uint64_t *d_ehost = idx->d_dict_host_hash;
    uint16_t *d_erlen = idx->d_dict_entry_len;

    if (hipMemsetAsync(d_ovf, 0, sizeof(uint32_t), stream) != hipSuccess) return nullptr;
    const VNativeDevView view = MakeVNativeDevView(col);

    // Optional per-segment newline bitset for zero-tail-scan host extraction on clean LocalDict/Flat segs.
    std::shared_ptr<VNativeSegNlEntry> seg_nl_ent;
    uint8_t *d_seg_nl = nullptr;
    if (want_host && col.num_segs > 0u) {
        auto ent = std::make_shared<VNativeSegNlEntry>();
        ent->owner = entry->vnative;
        ent->num_segs = col.num_segs;
        if (hipMalloc(&ent->d_seg_has_nl, Align256(col.num_segs)) == hipSuccess) {
            if (hipMemsetAsync(ent->d_seg_has_nl, 0, col.num_segs, stream) == hipSuccess) {
                d_seg_nl = ent->d_seg_has_nl;
                seg_nl_ent = std::move(ent);
            }
        } else {
            (void)hipGetLastError();
        }
    }

    if (!dict_entry_tiles.empty()) {
        if (hipMemcpyAsync(d_tiles, dict_entry_tiles.data(),
                           dict_entry_tiles.size() * sizeof(VNativeSegTile),
                           hipMemcpyHostToDevice, stream) != hipSuccess) {
            return nullptr;
        }
        BuildLocalDictHashEntryKernel<<<static_cast<unsigned>(dict_entry_tiles.size()), 256, 0,
                                        stream>>>(
            view, d_tiles, build_flags, d_efull, d_ehost, d_erlen, d_seg_nl);
    }
    if (!dict_row_tiles.empty()) {
        if (hipMemcpyAsync(d_tiles, dict_row_tiles.data(),
                           dict_row_tiles.size() * sizeof(VNativeSegTile),
                           hipMemcpyHostToDevice, stream) != hipSuccess) {
            return nullptr;
        }
        ScatterLocalDictHashKernel<<<static_cast<unsigned>(dict_row_tiles.size()), 256, 0,
                                     stream>>>(
            view, d_tiles, d_efull, d_ehost, d_erlen, idx->d_full_hash, idx->d_host_hash,
            idx->d_row_len);
    }
    if (!fsst_tiles.empty()) {
        if (hipMemcpyAsync(d_tiles, fsst_tiles.data(),
                           fsst_tiles.size() * sizeof(VNativeSegTile),
                           hipMemcpyHostToDevice, stream) != hipSuccess) {
            return nullptr;
        }
        BuildFsstHashIndexKernel<<<static_cast<unsigned>(fsst_tiles.size()), 256, 0, stream>>>(
            view, d_tiles, build_flags, idx->d_full_hash, idx->d_host_hash, idx->d_row_len,
            d_ovf);
    }
    if (!flat_tiles.empty()) {
        if (hipMemcpyAsync(d_tiles, flat_tiles.data(),
                           flat_tiles.size() * sizeof(VNativeSegTile),
                           hipMemcpyHostToDevice, stream) != hipSuccess) {
            return nullptr;
        }
        BuildFlatHashIndexKernel<<<static_cast<unsigned>(flat_tiles.size()), 256, 0, stream>>>(
            view, d_tiles, build_flags, idx->d_full_hash, idx->d_host_hash, idx->d_row_len,
            d_seg_nl);
    }

    uint32_t h_ovf = 0u;
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(&h_ovf, d_ovf, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
            hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return nullptr;
    }
    tmp.sync_stream = nullptr;
    if (h_ovf != 0u) return nullptr; // > 64B host overflow: skip attaching side-index cleanly

    if (seg_nl_ent) {
        VNativeSegNlCache::Instance().Put(entry->vnative, std::move(seg_nl_ent));
    }
    if (!existing) {
        return Store().AttachLazyHashIndex(key, entry, std::move(idx));
    }
    // Atomic orphan-free upgrade of existing lazy_hash_idx (zero hipFree under Store().mu).
    const size_t new_bytes = idx->vram_bytes;
    std::vector<std::shared_ptr<void>> garbage;
    std::shared_ptr<GpuVarcharHashIndex> result;
    {
        tqex_lock_order::ScopedLockLevel lock_guard(tqex_lock_order::kStoreMu);
        std::lock_guard<std::mutex> lk(Store().mu);
        auto it = Store().cols.find(key);
        if (it == Store().cols.end() || it->second != entry) {
            return idx;
        }
        auto cur = entry->vnative->lazy_hash_idx;
        if (cur) {
            const bool cur_ok =
                ((cur->flags & required_flags) == required_flags) &&
                (((required_flags & kVarcharHashFlagHost) == 0u) ||
                 (cur->host_spec_fingerprint == default_url_fp));
            if (cur_ok) {
                result = cur;
                entry->last_use = ++Store().tick;
                garbage.push_back(std::move(idx));
            }
        }
        if (!result) {
            const size_t old_bytes = cur ? cur->vram_bytes : 0u;
            const size_t base_vram =
                (entry->vram_bytes >= old_bytes) ? (entry->vram_bytes - old_bytes) : 0u;
            const size_t delta = (new_bytes > old_bytes) ? (new_bytes - old_bytes) : 0u;
            const size_t limit = Store().Budget();
            if (new_bytes > limit / 3u || base_vram + new_bytes > limit) {
                return idx;
            }
            if (entry->pinned &&
                Store().PinnedBytesLocked() + static_cast<uint64_t>(delta) >
                    static_cast<uint64_t>(Store().PinBudgetLocked())) {
                return idx;
            }
            if (delta > 0u) {
                Store().EvictForLocked(delta, garbage, /*protect=*/entry.get());
                if (delta > limit || Store().used_bytes > limit - delta) {
                    return idx;
                }
            }
            Store().used_bytes = (Store().used_bytes >= old_bytes)
                                     ? (Store().used_bytes - old_bytes + new_bytes)
                                     : new_bytes;
            entry->vram_bytes = base_vram + new_bytes;
            entry->last_use = ++Store().tick;
            if (cur) garbage.push_back(std::move(entry->vnative->lazy_hash_idx));
            entry->vnative->lazy_hash_idx = std::move(idx);
            result = entry->vnative->lazy_hash_idx;
        }
    }
    garbage.clear();
    return result;
}

// ============================================================================
// Public Internal API 3: NativeVarcharContainsCount
// ============================================================================
int NativeVarcharContainsCount(uint64_t table_hash, uint64_t row_count, uint32_t col_idx,
                               const uint8_t *literal, uint32_t lit_len,
                               int32_t negate, int32_t case_insensitive,
                               uint64_t *count_out) {
    if (!count_out || !row_count) return -1;
    if (lit_len > kStrContainsMaxLiteral || (lit_len > 0u && !literal)) return -1;

    auto e = Store().Find({table_hash, row_count, col_idx, 0});
    if (!e || e->layout != COL_VARCHAR_NATIVE_COMP || !e->vnative) return 1;
    const GpuVarcharNativeCompCol &col = *e->vnative;

    if (lit_len == 0u) {
        // Empty literal matches every non-NULL row (including empty string "").
        *count_out = negate ? 0ULL : (col.total_rows - col.null_rows);
        return 0;
    }

    std::vector<VNativeSegTile> dict_tiles, fsst_tiles, flat_tiles;
    for (uint32_t s = 0u; s < col.num_segs; ++s) {
        const auto &seg = col.h_segs[s];
        if (seg.encoding == TQEX_VNATIVE_SEG_LOCAL_DICT) {
            if (seg.num_entries > 1u) {
                const uint32_t n_ent = seg.num_entries - 1u;
                for (uint32_t off = 0u; off < n_ent; off += kContainsSwarTileEntries) {
                    dict_tiles.push_back(
                        {s, 1u + off, std::min(kContainsSwarTileEntries, n_ent - off), 0u});
                }
            }
        } else if (seg.encoding == TQEX_VNATIVE_SEG_FSST) {
            for (uint32_t off = 0u; off < seg.row_count; off += 16384u) {
                fsst_tiles.push_back({s, off, std::min(16384u, seg.row_count - off), 0u});
            }
        } else {
            for (uint32_t off = 0u; off < seg.row_count; off += kContainsSwarTileEntries) {
                flat_tiles.push_back(
                    {s, off, std::min(kContainsSwarTileEntries, seg.row_count - off), 0u});
            }
        }
    }
    if (dict_tiles.empty() && fsst_tiles.empty() && flat_tiles.empty()) {
        *count_out = 0ULL;
        return 0;
    }

    const size_t total_tiles = dict_tiles.size() + fsst_tiles.size() + flat_tiles.size();
    const size_t need = 4096u + Align256(total_tiles * sizeof(VNativeSegTile));
    auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST, need);
    if (!sc) return 1;
    hipStream_t stream = sc.stream();

    uint8_t *h_pat = sc.h_meta();
    uint8_t *h_shift = sc.h_meta() + 64u;
    uint64_t *h_mask = reinterpret_cast<uint64_t *>(sc.h_meta() + 320u);
    PrepareHorspool256(literal, lit_len, h_pat, h_shift);
    BuildShiftAndMask64(literal, lit_len, case_insensitive != 0, h_mask);

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    uint8_t *d_pat = ba.Alloc<uint8_t>(64u);
    uint8_t *d_shift = ba.Alloc<uint8_t>(256u);
    uint64_t *d_mask = ba.Alloc<uint64_t>(256u);
    uint64_t *d_out = ba.Alloc<uint64_t>(1u);
    VNativeSegTile *d_dict_t =
        !dict_tiles.empty() ? ba.Alloc<VNativeSegTile>(dict_tiles.size()) : nullptr;
    VNativeSegTile *d_fsst_t =
        !fsst_tiles.empty() ? ba.Alloc<VNativeSegTile>(fsst_tiles.size()) : nullptr;
    VNativeSegTile *d_flat_t =
        !flat_tiles.empty() ? ba.Alloc<VNativeSegTile>(flat_tiles.size()) : nullptr;
    if (!d_pat || !d_shift || !d_mask || !d_out) return 1;

    if (hipMemcpyAsync(d_pat, h_pat, 64u, hipMemcpyHostToDevice, stream) != hipSuccess ||
        hipMemcpyAsync(d_shift, h_shift, 256u, hipMemcpyHostToDevice, stream) != hipSuccess ||
        hipMemcpyAsync(d_mask, h_mask, 256u * sizeof(uint64_t), hipMemcpyHostToDevice, stream) !=
            hipSuccess ||
        hipMemsetAsync(d_out, 0, sizeof(uint64_t), stream) != hipSuccess) {
        return -1;
    }

    const VNativeDevView view = MakeVNativeDevView(col);

    size_t pinned_tile_off = 4352u; // strictly past h_out at +4096
    auto copy_tiles_pinned = [&](VNativeSegTile *dst,
                                 const std::vector<VNativeSegTile> &src) -> bool {
        if (src.empty()) return true;
        const size_t nb = src.size() * sizeof(VNativeSegTile);
        if (sc.h_meta_cap() >= pinned_tile_off + nb) {
            std::memcpy(sc.h_meta() + pinned_tile_off, src.data(), nb);
            const hipError_t e = hipMemcpyAsync(dst, sc.h_meta() + pinned_tile_off, nb,
                                                hipMemcpyHostToDevice, stream);
            pinned_tile_off += Align256(nb);
            return e == hipSuccess;
        }
        return hipMemcpyAsync(dst, src.data(), nb, hipMemcpyHostToDevice, stream) == hipSuccess;
    };

    if (!dict_tiles.empty()) {
        if (!copy_tiles_pinned(d_dict_t, dict_tiles)) {
            return -1;
        }
        if (case_insensitive) {
            NativeDictContainsCountKernel<true>
                <<<static_cast<unsigned>(dict_tiles.size()), 256, 0, stream>>>(
                    view, d_dict_t, d_pat, d_shift, d_mask, static_cast<int>(lit_len),
                    negate ? 1 : 0, d_out);
        } else {
            NativeDictContainsCountKernel<false>
                <<<static_cast<unsigned>(dict_tiles.size()), 256, 0, stream>>>(
                    view, d_dict_t, d_pat, d_shift, d_mask, static_cast<int>(lit_len),
                    negate ? 1 : 0, d_out);
        }
    }
    if (!fsst_tiles.empty()) {
        if (!copy_tiles_pinned(d_fsst_t, fsst_tiles)) {
            return -1;
        }
        if (lit_len <= 16u) {
            NativeFsstContainsCountFast16Kernel<<<static_cast<unsigned>(fsst_tiles.size()), 256, 0,
                                                  stream>>>(
                view, d_fsst_t, d_mask, static_cast<int>(lit_len), negate ? 1 : 0, d_out);
        } else {
            NativeFsstContainsCountKernel<<<static_cast<unsigned>(fsst_tiles.size()), 256, 0,
                                            stream>>>(
                view, d_fsst_t, d_mask, static_cast<int>(lit_len), negate ? 1 : 0, d_out);
        }
    }
    if (!flat_tiles.empty()) {
        if (!copy_tiles_pinned(d_flat_t, flat_tiles)) {
            return -1;
        }
        if (case_insensitive) {
            NativeFlatContainsCountKernel<true>
                <<<static_cast<unsigned>(flat_tiles.size()), 256, 0, stream>>>(
                    view, d_flat_t, d_pat, d_shift, d_mask, static_cast<int>(lit_len),
                    negate ? 1 : 0, d_out);
        } else {
            NativeFlatContainsCountKernel<false>
                <<<static_cast<unsigned>(flat_tiles.size()), 256, 0, stream>>>(
                    view, d_flat_t, d_pat, d_shift, d_mask, static_cast<int>(lit_len),
                    negate ? 1 : 0, d_out);
        }
    }

    uint64_t *h_out = reinterpret_cast<uint64_t *>(sc.h_meta() + 4096u);
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_out, d_out, sizeof(uint64_t), hipMemcpyDeviceToHost, stream) !=
            hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return -1;
    }
    *count_out = *h_out;
    return 0;
}

// ============================================================================
// Public Internal API 4: NativeVarcharLenAvgTopN (+ Fixed-Col Overload)
// ============================================================================
int NativeVarcharLenAvgTopNWithFixed(const GpuFixedCol &ck, const GpuVarcharNativeCompCol &cs,
                                     int32_t byte_length, int32_t filter_nonempty,
                                     uint64_t min_count_excl, int32_t descending, unsigned window,
                                     FixedLenAvgRow *out, unsigned *written) {
    if (!out || !written || !window || !cs.total_rows || ck.rows != cs.total_rows) return -1;
    *written = 0u;

    std::vector<VNativeSegTile> dict_row_tiles, fsst_tiles, flat_tiles, dict_entry_tiles;
    BuildAllRowTiles(cs, kLenAvgTileRows, dict_row_tiles, fsst_tiles, flat_tiles);
    if (!byte_length && cs.total_local_entries > 0ULL) {
        std::vector<VNativeSegTile> dummy_f, dummy_fl;
        BuildSegmentWorkTiles(cs, kLenAvgTileRows, dict_entry_tiles, dummy_f, dummy_fl);
    }

    const uint64_t udiff = (ck.max_val >= ck.min_val)
                               ? (static_cast<uint64_t>(ck.max_val) -
                                  static_cast<uint64_t>(ck.min_val))
                               : UINT64_MAX;
    const uint64_t span = (ck.max_val >= ck.min_val && udiff < 524288ULL) ? (udiff + 1ULL) : 0ULL;
    const bool use_dense = (span > 0ULL && span <= 524288ULL);

    const size_t total_tiles =
        dict_row_tiles.size() + fsst_tiles.size() + flat_tiles.size() + dict_entry_tiles.size();
    const size_t dict_utf8_bytes =
        (!byte_length && cs.total_local_entries > 0ULL)
            ? Align256(size_t(cs.total_local_entries) * sizeof(uint32_t))
            : 0u;

    const auto len_avg_lane =
        (use_dense && span <= 262144ULL) ? tqex_arena_pool::ExecLane::FAST
                                         : tqex_arena_pool::ExecLane::HEAVY;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(len_avg_lane, 0u);
    if (!sc) return 1;

    const VNativeDevView view = MakeVNativeDevView(cs);

    if (use_dense) {
        const bool try_hot_having = (min_count_excl >= 1024ULL && cs.total_rows >= 1000000ULL);
        const size_t hot_need =
            try_hot_having
                ? (Align256(size_t(span) * sizeof(uint32_t)) +
                   Align256(size_t(span) * sizeof(int16_t)) +
                   Align256(size_t(kLenAvgMaxHotKeys) * sizeof(uint32_t)) +
                   2u * Align256(size_t(kLenAvgMaxHotKeys) * sizeof(uint64_t)) +
                   Align256(total_tiles * sizeof(VNativeSegTile)) + dict_utf8_bytes + 4096u)
                : 0u;
        const size_t full_need = 2u * Align256(size_t(span) * sizeof(uint64_t)) +
                                 Align256(total_tiles * sizeof(VNativeSegTile)) + dict_utf8_bytes +
                                 4096u;
        if (!sc.Ensure(std::max(hot_need, full_need))) return 1;
        hipStream_t stream = sc.stream();

        if (try_hot_having) {
            BumpAlloc hba(sc.d_base(), sc.d_cap());
            uint32_t *d_kcnt = hba.Alloc<uint32_t>(span);
            int16_t *d_hot_id = hba.Alloc<int16_t>(span);
            uint32_t *d_hot_slot = hba.Alloc<uint32_t>(kLenAvgMaxHotKeys);
            uint32_t *d_hot_cnt = hba.Alloc<uint32_t>(1u);
            uint32_t *d_tcur = hba.Alloc<uint32_t>(3u);
            uint64_t *d_hot_out_cnt = hba.Alloc<uint64_t>(kLenAvgMaxHotKeys);
            uint64_t *d_hot_out_lsum = hba.Alloc<uint64_t>(kLenAvgMaxHotKeys);
            uint64_t *d_null = hba.Alloc<uint64_t>(2u);
            uint32_t *d_dict_utf8 =
                (dict_utf8_bytes > 0u)
                    ? hba.Alloc<uint32_t>(static_cast<size_t>(cs.total_local_entries))
                    : nullptr;
            VNativeSegTile *d_de_t = !dict_entry_tiles.empty()
                                         ? hba.Alloc<VNativeSegTile>(dict_entry_tiles.size())
                                         : nullptr;
            VNativeSegTile *d_dr_t = !dict_row_tiles.empty()
                                         ? hba.Alloc<VNativeSegTile>(dict_row_tiles.size())
                                         : nullptr;
            VNativeSegTile *d_fs_t =
                !fsst_tiles.empty() ? hba.Alloc<VNativeSegTile>(fsst_tiles.size()) : nullptr;
            VNativeSegTile *d_fl_t =
                !flat_tiles.empty() ? hba.Alloc<VNativeSegTile>(flat_tiles.size()) : nullptr;

            if (d_kcnt && d_hot_id && d_hot_slot && d_hot_cnt && d_tcur && d_hot_out_cnt &&
                d_hot_out_lsum && d_null) {
                if (hipMemsetAsync(d_kcnt, 0, size_t(span) * sizeof(uint32_t), stream) !=
                        hipSuccess ||
                    hipMemsetAsync(d_hot_cnt, 0, sizeof(uint32_t), stream) != hipSuccess ||
                    hipMemsetAsync(d_tcur, 0, 3u * sizeof(uint32_t), stream) != hipSuccess) {
                    return -1;
                }
                const unsigned kg = static_cast<unsigned>(
                    std::min<uint64_t>(1024ULL, (cs.total_rows + 255ULL) / 256ULL));
                LenAvgDenseKeyCountKernel<<<kg, 256, 0, stream>>>(
                    ck.d_data, ck.width, ck.has_null ? ck.d_valid : nullptr, cs.total_rows,
                    ck.min_val, d_kcnt);
                const unsigned mg =
                    std::min<unsigned>(512u, static_cast<unsigned>((span + 255ULL) / 256ULL));
                LenAvgBuildHotMapKernel<<<mg, 256, 0, stream>>>(
                    d_kcnt, static_cast<uint32_t>(span), min_count_excl, d_hot_id, d_hot_slot,
                    d_hot_cnt);

                uint32_t *h_hot_p = reinterpret_cast<uint32_t *>(sc.h_meta());
                if (hipGetLastError() != hipSuccess ||
                    hipMemcpyAsync(h_hot_p, d_hot_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost,
                                   stream) != hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess) {
                    return -1;
                }
                const uint32_t h_hot = *h_hot_p;
                if (h_hot == 0u && !ck.has_null) {
                    *written = 0u;
                    return 0;
                }
                if (h_hot > 0u && h_hot <= kLenAvgMaxHotKeys) {
                    if (hipMemsetAsync(d_hot_out_cnt, 0, size_t(h_hot) * sizeof(uint64_t),
                                       stream) != hipSuccess ||
                        hipMemsetAsync(d_hot_out_lsum, 0, size_t(h_hot) * sizeof(uint64_t),
                                       stream) != hipSuccess ||
                        hipMemsetAsync(d_null, 0, 2u * sizeof(uint64_t), stream) != hipSuccess) {
                        return -1;
                    }
                    if (d_dict_utf8 && !dict_entry_tiles.empty()) {
                        if (hipMemsetAsync(d_dict_utf8, 0,
                                           size_t(cs.total_local_entries) * sizeof(uint32_t),
                                           stream) != hipSuccess ||
                            hipMemcpyAsync(d_de_t, dict_entry_tiles.data(),
                                           dict_entry_tiles.size() * sizeof(VNativeSegTile),
                                           hipMemcpyHostToDevice, stream) != hipSuccess) {
                            return -1;
                        }
                        PrecomputeDictEntryUtf8LenKernel<<<
                            static_cast<unsigned>(dict_entry_tiles.size()), 256, 0, stream>>>(
                            view, d_de_t, d_dict_utf8);
                    }
                    if (!dict_row_tiles.empty()) {
                        if (hipMemcpyAsync(d_dr_t, dict_row_tiles.data(),
                                           dict_row_tiles.size() * sizeof(VNativeSegTile),
                                           hipMemcpyHostToDevice, stream) != hipSuccess) {
                            return -1;
                        }
                        const unsigned g =
                            std::min<unsigned>(1024u, static_cast<unsigned>(dict_row_tiles.size()));
                        NativeLenAvgDenseHotKernel<TQEX_VNATIVE_SEG_LOCAL_DICT>
                            <<<g, 256, 0, stream>>>(
                                view, d_dr_t, static_cast<uint32_t>(dict_row_tiles.size()),
                                ck.d_data, ck.width, ck.has_null ? ck.d_valid : nullptr,
                                ck.min_val, d_hot_id, h_hot, d_dict_utf8, byte_length ? 1 : 0,
                                filter_nonempty ? 1 : 0, d_hot_out_cnt, d_hot_out_lsum, d_null,
                                d_null + 1, d_tcur + 0);
                    }
                    if (!fsst_tiles.empty()) {
                        if (hipMemcpyAsync(d_fs_t, fsst_tiles.data(),
                                           fsst_tiles.size() * sizeof(VNativeSegTile),
                                           hipMemcpyHostToDevice, stream) != hipSuccess) {
                            return -1;
                        }
                        const unsigned g =
                            std::min<unsigned>(1024u, static_cast<unsigned>(fsst_tiles.size()));
                        NativeLenAvgDenseHotKernel<TQEX_VNATIVE_SEG_FSST><<<g, 256, 0, stream>>>(
                            view, d_fs_t, static_cast<uint32_t>(fsst_tiles.size()), ck.d_data,
                            ck.width, ck.has_null ? ck.d_valid : nullptr, ck.min_val, d_hot_id,
                            h_hot, nullptr, byte_length ? 1 : 0, filter_nonempty ? 1 : 0,
                            d_hot_out_cnt, d_hot_out_lsum, d_null, d_null + 1, d_tcur + 1);
                    }
                    if (!flat_tiles.empty()) {
                        if (hipMemcpyAsync(d_fl_t, flat_tiles.data(),
                                           flat_tiles.size() * sizeof(VNativeSegTile),
                                           hipMemcpyHostToDevice, stream) != hipSuccess) {
                            return -1;
                        }
                        const unsigned g =
                            std::min<unsigned>(512u, static_cast<unsigned>(flat_tiles.size()));
                        NativeLenAvgDenseHotKernel<TQEX_VNATIVE_SEG_UNCOMPRESSED_INBLOCK>
                            <<<g, 256, 0, stream>>>(
                                view, d_fl_t, static_cast<uint32_t>(flat_tiles.size()), ck.d_data,
                                ck.width, ck.has_null ? ck.d_valid : nullptr, ck.min_val, d_hot_id,
                                h_hot, nullptr, byte_length ? 1 : 0, filter_nonempty ? 1 : 0,
                                d_hot_out_cnt, d_hot_out_lsum, d_null, d_null + 1, d_tcur + 2);
                    }

                    uint64_t *h_cnt = reinterpret_cast<uint64_t *>(sc.h_meta());
                    uint64_t *h_lsum = h_cnt + kLenAvgMaxHotKeys;
                    uint32_t *h_slot = reinterpret_cast<uint32_t *>(h_lsum + kLenAvgMaxHotKeys);
                    uint64_t *h_null = reinterpret_cast<uint64_t *>(h_slot + kLenAvgMaxHotKeys);
                    if (hipGetLastError() != hipSuccess ||
                        hipMemcpyAsync(h_cnt, d_hot_out_cnt, size_t(h_hot) * sizeof(uint64_t),
                                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
                        hipMemcpyAsync(h_lsum, d_hot_out_lsum, size_t(h_hot) * sizeof(uint64_t),
                                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
                        hipMemcpyAsync(h_slot, d_hot_slot, size_t(h_hot) * sizeof(uint32_t),
                                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
                        hipMemcpyAsync(h_null, d_null, 2u * sizeof(uint64_t),
                                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
                        hipStreamSynchronize(stream) != hipSuccess) {
                        return -1;
                    }

                    std::vector<FixedLenAvgRow> rows;
                    rows.reserve(h_hot + 1u);
                    for (uint32_t i = 0u; i < h_hot; ++i) {
                        if (h_cnt[i] > min_count_excl) {
                            rows.push_back({ck.min_val + static_cast<int64_t>(h_slot[i]), h_cnt[i],
                                            h_lsum[i], 0, 0});
                        }
                    }
                    if (h_null[0] > min_count_excl) {
                        rows.push_back({0, h_null[0], h_null[1], 1, 0});
                    }
                    std::sort(rows.begin(), rows.end(),
                              [&](const FixedLenAvgRow &a, const FixedLenAvgRow &b) {
                                  const double aa = double(a.len_sum) / double(a.count);
                                  const double bb = double(b.len_sum) / double(b.count);
                                  if (aa != bb) return descending ? (aa > bb) : (aa < bb);
                                  if (a.is_null != b.is_null) return !a.is_null;
                                  return a.key < b.key;
                              });
                    const unsigned take =
                        std::min<unsigned>(window, static_cast<unsigned>(rows.size()));
                    if (take > 0u) std::memcpy(out, rows.data(), size_t(take) * sizeof(FixedLenAvgRow));
                    *written = take;
                    return 0;
                }
            }
        }

        BumpAlloc ba(sc.d_base(), sc.d_cap());
        uint64_t *d_cnt = ba.Alloc<uint64_t>(span);
        uint64_t *d_lsum = ba.Alloc<uint64_t>(span);
        uint64_t *d_null = ba.Alloc<uint64_t>(2u);
        uint32_t *d_dict_utf8 =
            (dict_utf8_bytes > 0u)
                ? ba.Alloc<uint32_t>(static_cast<size_t>(cs.total_local_entries))
                : nullptr;
        VNativeSegTile *d_de_t =
            !dict_entry_tiles.empty() ? ba.Alloc<VNativeSegTile>(dict_entry_tiles.size()) : nullptr;
        VNativeSegTile *d_dr_t =
            !dict_row_tiles.empty() ? ba.Alloc<VNativeSegTile>(dict_row_tiles.size()) : nullptr;
        VNativeSegTile *d_fs_t =
            !fsst_tiles.empty() ? ba.Alloc<VNativeSegTile>(fsst_tiles.size()) : nullptr;
        VNativeSegTile *d_fl_t =
            !flat_tiles.empty() ? ba.Alloc<VNativeSegTile>(flat_tiles.size()) : nullptr;
        if (!d_cnt || !d_lsum || !d_null) return 1;

        if (hipMemsetAsync(d_cnt, 0, size_t(span) * sizeof(uint64_t), stream) != hipSuccess ||
            hipMemsetAsync(d_lsum, 0, size_t(span) * sizeof(uint64_t), stream) != hipSuccess ||
            hipMemsetAsync(d_null, 0, 2u * sizeof(uint64_t), stream) != hipSuccess) {
            return -1;
        }
        if (d_dict_utf8 && !dict_entry_tiles.empty()) {
            if (hipMemsetAsync(d_dict_utf8, 0, size_t(cs.total_local_entries) * sizeof(uint32_t),
                               stream) != hipSuccess ||
                hipMemcpyAsync(d_de_t, dict_entry_tiles.data(),
                               dict_entry_tiles.size() * sizeof(VNativeSegTile),
                               hipMemcpyHostToDevice, stream) != hipSuccess) {
                return -1;
            }
            PrecomputeDictEntryUtf8LenKernel<<<static_cast<unsigned>(dict_entry_tiles.size()), 256,
                                               0, stream>>>(view, d_de_t, d_dict_utf8);
        }

        if (!dict_row_tiles.empty()) {
            if (hipMemcpyAsync(d_dr_t, dict_row_tiles.data(),
                               dict_row_tiles.size() * sizeof(VNativeSegTile),
                               hipMemcpyHostToDevice, stream) != hipSuccess) {
                return -1;
            }
            const unsigned g =
                std::min<unsigned>(1024u, static_cast<unsigned>(dict_row_tiles.size()));
            NativeLenAvgDenseKernel<TQEX_VNATIVE_SEG_LOCAL_DICT><<<g, 256, 0, stream>>>(
                view, d_dr_t, static_cast<uint32_t>(dict_row_tiles.size()), ck.d_data, ck.width,
                ck.has_null ? ck.d_valid : nullptr, ck.min_val, d_dict_utf8, byte_length ? 1 : 0,
                filter_nonempty ? 1 : 0, d_cnt, d_lsum, d_null, d_null + 1);
        }
        if (!fsst_tiles.empty()) {
            if (hipMemcpyAsync(d_fs_t, fsst_tiles.data(),
                               fsst_tiles.size() * sizeof(VNativeSegTile),
                               hipMemcpyHostToDevice, stream) != hipSuccess) {
                return -1;
            }
            const unsigned g = std::min<unsigned>(1024u, static_cast<unsigned>(fsst_tiles.size()));
            NativeLenAvgDenseKernel<TQEX_VNATIVE_SEG_FSST><<<g, 256, 0, stream>>>(
                view, d_fs_t, static_cast<uint32_t>(fsst_tiles.size()), ck.d_data, ck.width,
                ck.has_null ? ck.d_valid : nullptr, ck.min_val, nullptr, byte_length ? 1 : 0,
                filter_nonempty ? 1 : 0, d_cnt, d_lsum, d_null, d_null + 1);
        }
        if (!flat_tiles.empty()) {
            if (hipMemcpyAsync(d_fl_t, flat_tiles.data(),
                               flat_tiles.size() * sizeof(VNativeSegTile),
                               hipMemcpyHostToDevice, stream) != hipSuccess) {
                return -1;
            }
            const unsigned g = std::min<unsigned>(1024u, static_cast<unsigned>(flat_tiles.size()));
            NativeLenAvgDenseKernel<TQEX_VNATIVE_SEG_UNCOMPRESSED_INBLOCK><<<g, 256, 0, stream>>>(
                view, d_fl_t, static_cast<uint32_t>(flat_tiles.size()), ck.d_data, ck.width,
                ck.has_null ? ck.d_valid : nullptr, ck.min_val, nullptr, byte_length ? 1 : 0,
                filter_nonempty ? 1 : 0, d_cnt, d_lsum, d_null, d_null + 1);
        }

        const size_t span_bytes = size_t(span) * sizeof(uint64_t);
        const bool use_pinned = (2u * span_bytes + 2u * sizeof(uint64_t) <= sc.h_meta_cap());
        std::vector<uint64_t> h_cnt_v, h_lsum_v;
        uint64_t h_null_stack[2]{};
        uint64_t *h_cnt = nullptr;
        uint64_t *h_lsum = nullptr;
        uint64_t *h_null = nullptr;
        if (use_pinned) {
            h_cnt = reinterpret_cast<uint64_t *>(sc.h_meta());
            h_lsum = h_cnt + span;
            h_null = h_lsum + span;
        } else {
            h_cnt_v.resize(span);
            h_lsum_v.resize(span);
            h_cnt = h_cnt_v.data();
            h_lsum = h_lsum_v.data();
            h_null = h_null_stack;
        }
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_cnt, d_cnt, span_bytes, hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipMemcpyAsync(h_lsum, d_lsum, span_bytes, hipMemcpyDeviceToHost, stream) !=
                hipSuccess ||
            hipMemcpyAsync(h_null, d_null, 2u * sizeof(uint64_t), hipMemcpyDeviceToHost, stream) !=
                hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return -1;
        }

        std::vector<FixedLenAvgRow> rows;
        for (uint64_t i = 0u; i < span; ++i) {
            if (h_cnt[i] > min_count_excl) {
                rows.push_back({ck.min_val + static_cast<int64_t>(i), h_cnt[i], h_lsum[i], 0, 0});
            }
        }
        if (h_null[0] > min_count_excl) {
            rows.push_back({0, h_null[0], h_null[1], 1, 0});
        }
        std::sort(rows.begin(), rows.end(), [&](const FixedLenAvgRow &a, const FixedLenAvgRow &b) {
            const double aa = double(a.len_sum) / double(a.count);
            const double bb = double(b.len_sum) / double(b.count);
            if (aa != bb) return descending ? (aa > bb) : (aa < bb);
            if (a.is_null != b.is_null) return !a.is_null;
            return a.key < b.key;
        });
        const unsigned take = std::min<unsigned>(window, static_cast<unsigned>(rows.size()));
        if (take > 0u) std::memcpy(out, rows.data(), size_t(take) * sizeof(FixedLenAvgRow));
        *written = take;
        return 0;
    }

    // General hash-grouped fallback for wide-span fixed keys
    const uint32_t cap = (cs.total_rows >= 4000000ULL) ? (1u << 22) : (1u << 20);
    const size_t need = Align256(size_t(cap + 1u) * sizeof(LenAvgHashSlot)) +
                        Align256(kVNativeMaxCands * sizeof(FixedLenAvgRow)) +
                        Align256(total_tiles * sizeof(VNativeSegTile)) + dict_utf8_bytes + 4096u;
    if (!sc.Ensure(need)) return 1;
    hipStream_t stream = sc.stream();

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    LenAvgHashSlot *d_table = ba.Alloc<LenAvgHashSlot>(cap + 1u);
    FixedLenAvgRow *d_cands = ba.Alloc<FixedLenAvgRow>(kVNativeMaxCands);
    uint64_t *d_null = ba.Alloc<uint64_t>(2u);
    uint32_t *d_retry = ba.Alloc<uint32_t>(1u);
    uint32_t *d_cand_cnt = ba.Alloc<uint32_t>(1u);
    uint32_t *d_dict_utf8 =
        (dict_utf8_bytes > 0u) ? ba.Alloc<uint32_t>(static_cast<size_t>(cs.total_local_entries))
                               : nullptr;
    VNativeSegTile *d_de_t =
        !dict_entry_tiles.empty() ? ba.Alloc<VNativeSegTile>(dict_entry_tiles.size()) : nullptr;
    VNativeSegTile *d_dr_t =
        !dict_row_tiles.empty() ? ba.Alloc<VNativeSegTile>(dict_row_tiles.size()) : nullptr;
    VNativeSegTile *d_fs_t =
        !fsst_tiles.empty() ? ba.Alloc<VNativeSegTile>(fsst_tiles.size()) : nullptr;
    VNativeSegTile *d_fl_t =
        !flat_tiles.empty() ? ba.Alloc<VNativeSegTile>(flat_tiles.size()) : nullptr;
    if (!d_table || !d_cands || !d_null || !d_retry || !d_cand_cnt) return 1;

    if (hipMemsetAsync(d_table, 0, size_t(cap + 1u) * sizeof(LenAvgHashSlot), stream) !=
            hipSuccess ||
        hipMemsetAsync(d_null, 0, 2u * sizeof(uint64_t), stream) != hipSuccess ||
        hipMemsetAsync(d_retry, 0, sizeof(uint32_t), stream) != hipSuccess ||
        hipMemsetAsync(d_cand_cnt, 0, sizeof(uint32_t), stream) != hipSuccess) {
        return -1;
    }
    if (d_dict_utf8 && !dict_entry_tiles.empty()) {
        if (hipMemsetAsync(d_dict_utf8, 0, size_t(cs.total_local_entries) * sizeof(uint32_t),
                           stream) != hipSuccess ||
            hipMemcpyAsync(d_de_t, dict_entry_tiles.data(),
                           dict_entry_tiles.size() * sizeof(VNativeSegTile),
                           hipMemcpyHostToDevice, stream) != hipSuccess) {
            return -1;
        }
        PrecomputeDictEntryUtf8LenKernel<<<static_cast<unsigned>(dict_entry_tiles.size()), 256, 0,
                                           stream>>>(view, d_de_t, d_dict_utf8);
    }

    if (!dict_row_tiles.empty()) {
        if (hipMemcpyAsync(d_dr_t, dict_row_tiles.data(),
                           dict_row_tiles.size() * sizeof(VNativeSegTile),
                           hipMemcpyHostToDevice, stream) != hipSuccess) {
            return -1;
        }
        const unsigned g = std::min<unsigned>(1024u, static_cast<unsigned>(dict_row_tiles.size()));
        NativeLenAvgHashKernel<TQEX_VNATIVE_SEG_LOCAL_DICT><<<g, 256, 0, stream>>>(
            view, d_dr_t, static_cast<uint32_t>(dict_row_tiles.size()), ck.d_data, ck.width,
            ck.has_null ? ck.d_valid : nullptr, d_dict_utf8, byte_length ? 1 : 0,
            filter_nonempty ? 1 : 0, d_table, cap - 1u, d_null, d_null + 1, d_retry);
    }
    if (!fsst_tiles.empty()) {
        if (hipMemcpyAsync(d_fs_t, fsst_tiles.data(), fsst_tiles.size() * sizeof(VNativeSegTile),
                           hipMemcpyHostToDevice, stream) != hipSuccess) {
            return -1;
        }
        const unsigned g = std::min<unsigned>(1024u, static_cast<unsigned>(fsst_tiles.size()));
        NativeLenAvgHashKernel<TQEX_VNATIVE_SEG_FSST><<<g, 256, 0, stream>>>(
            view, d_fs_t, static_cast<uint32_t>(fsst_tiles.size()), ck.d_data, ck.width,
            ck.has_null ? ck.d_valid : nullptr, nullptr, byte_length ? 1 : 0,
            filter_nonempty ? 1 : 0, d_table, cap - 1u, d_null, d_null + 1, d_retry);
    }
    if (!flat_tiles.empty()) {
        if (hipMemcpyAsync(d_fl_t, flat_tiles.data(), flat_tiles.size() * sizeof(VNativeSegTile),
                           hipMemcpyHostToDevice, stream) != hipSuccess) {
            return -1;
        }
        const unsigned g = std::min<unsigned>(1024u, static_cast<unsigned>(flat_tiles.size()));
        NativeLenAvgHashKernel<TQEX_VNATIVE_SEG_UNCOMPRESSED_INBLOCK><<<g, 256, 0, stream>>>(
            view, d_fl_t, static_cast<uint32_t>(flat_tiles.size()), ck.d_data, ck.width,
            ck.has_null ? ck.d_valid : nullptr, nullptr, byte_length ? 1 : 0,
            filter_nonempty ? 1 : 0, d_table, cap - 1u, d_null, d_null + 1, d_retry);
    }

    CollectLenAvgHashKernel<<<1024, 256, 0, stream>>>(d_table, cap, min_count_excl, d_cands,
                                                      d_cand_cnt);

    uint32_t h_retry = 0u, h_cc = 0u;
    uint64_t h_null[2]{};
    LenAvgHashSlot h_sent{};
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(&h_retry, d_retry, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
            hipSuccess ||
        hipMemcpyAsync(&h_cc, d_cand_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
            hipSuccess ||
        hipMemcpyAsync(h_null, d_null, 2u * sizeof(uint64_t), hipMemcpyDeviceToHost, stream) !=
            hipSuccess ||
        hipMemcpyAsync(&h_sent, &d_table[cap], sizeof(LenAvgHashSlot), hipMemcpyDeviceToHost,
                       stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return -1;
    }
    if (h_retry != 0u || h_cc > kVNativeMaxCands) return 1;

    std::vector<FixedLenAvgRow> rows(h_cc);
    if (h_cc > 0u) {
        if (hipMemcpyAsync(rows.data(), d_cands, size_t(h_cc) * sizeof(FixedLenAvgRow),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return -1;
        }
    }
    if (h_sent.count > min_count_excl) {
        rows.push_back(
            {static_cast<int64_t>(kLenAvgEmptyMask), h_sent.count, h_sent.len_sum, 0, 0});
    }
    if (h_null[0] > min_count_excl) {
        rows.push_back({0, h_null[0], h_null[1], 1, 0});
    }
    std::sort(rows.begin(), rows.end(), [&](const FixedLenAvgRow &a, const FixedLenAvgRow &b) {
        const double aa = double(a.len_sum) / double(a.count);
        const double bb = double(b.len_sum) / double(b.count);
        if (aa != bb) return descending ? (aa > bb) : (aa < bb);
        if (a.is_null != b.is_null) return !a.is_null;
        return a.key < b.key;
    });
    const unsigned take = std::min<unsigned>(window, static_cast<unsigned>(rows.size()));
    if (take > 0u) std::memcpy(out, rows.data(), size_t(take) * sizeof(FixedLenAvgRow));
    *written = take;
    return 0;
}

int NativeVarcharLenAvgTopN(uint64_t table_hash, uint64_t row_count, uint32_t key_col_idx,
                            uint32_t str_col_idx, int32_t byte_length, int32_t filter_nonempty,
                            uint64_t min_count_excl, int32_t descending, unsigned window,
                            FixedLenAvgRow *out, unsigned *written) {
    if (!out || !written || !window || !row_count) return -1;
    *written = 0u;
    const ColKey kkey{table_hash, row_count, key_col_idx, 0u};
    auto ek = Store().Find(kkey);
    auto es = Store().Find({table_hash, row_count, str_col_idx, 0});
    auto fk = ResolveFixedColOrLazy(kkey, ek);
    if (!fk || !es || es->layout != COL_VARCHAR_NATIVE_COMP || !es->vnative) return 1;
    return NativeVarcharLenAvgTopNWithFixed(*fk, *es->vnative, byte_length, filter_nonempty,
                                            min_count_excl, descending, window, out, written);
}

// ============================================================================
// Public Internal API 5: NativeVarcharKeyAggV2 (+ legacy NativeVarcharKeyAgg)
// ============================================================================
int NativeVarcharKeyAggV2(uint64_t table_hash, uint64_t row_count, uint32_t col_idx,
                          const ::TqexDelimitedCaptureSpec *capture_spec, int32_t byte_length,
                          int32_t compute_min, int32_t filter_nonempty, uint64_t min_count_excl,
                          int32_t descending, unsigned window, StringKeyAggEmitFn emit,
                          void *user_ctx) {
    if (!emit || !window || !row_count || !filter_nonempty) return 1;
    const bool do_host_extract = (capture_spec != nullptr);
    if (do_host_extract && !IsValidDelimitedCaptureSpec(*capture_spec)) return 1;
    const ::TqexDelimitedCaptureSpec eff_spec =
        do_host_extract ? *capture_spec : MakeDefaultUrlCaptureSpec();
    const uint64_t spec_fp = do_host_extract ? CaptureSpecFingerprint64(eff_spec) : 0ULL;
    const bool is_default_url = do_host_extract && IsDefaultUrlCaptureSpec(eff_spec);
    const bool use_custom_capture = do_host_extract && !is_default_url;

    const ColKey col_key{table_hash, row_count, col_idx, 0u};
    auto e = Store().Find(col_key);
    if (!e || e->layout != COL_VARCHAR_NATIVE_COMP || !e->vnative) return 1;
    const GpuVarcharNativeCompCol &col = *e->vnative;
    if (!CheckVNativeRefBounds(col)) return 1;
    if (col.total_rows == col.empty_rows + col.null_rows) return 0;

    std::vector<VNativeSegTile> dict_tiles, fsst_tiles, flat_tiles;
    BuildSegmentWorkTiles(col, 16384u, dict_tiles, fsst_tiles, flat_tiles);
    const size_t total_tiles = dict_tiles.size() + fsst_tiles.size() + flat_tiles.size();
    if (total_tiles == 0u) return 0;

    uint64_t flat_rows = 0ULL;
    for (const auto &t : flat_tiles) flat_rows += t.count;

    const uint32_t req_hflag = do_host_extract ? kVarcharHashFlagHost : kVarcharHashFlagFull;
    const bool can_use_hash_index = (!do_host_extract || is_default_url);
    auto hidx = can_use_hash_index ? Store().GetLazyHashIndex(e) : nullptr;
    const uint64_t *d_precomp_h = nullptr;
    const uint16_t *d_precomp_len = nullptr;
    const uint64_t *d_dict_precomp_h = nullptr;
    const uint16_t *d_dict_precomp_len = nullptr;
    int has_host_len_flag = 0;
    auto bind_keyagg_hidx = [&](const std::shared_ptr<GpuVarcharHashIndex> &hi) {
        if (!hi || (hi->flags & req_hflag) != req_hflag ||
            (do_host_extract && hi->host_spec_fingerprint != spec_fp)) {
            return;
        }
        d_precomp_h = do_host_extract ? hi->d_host_hash : hi->d_full_hash;
        d_dict_precomp_h = do_host_extract ? hi->d_dict_host_hash : hi->d_dict_full_hash;
        if ((hi->flags & kVarcharHashFlagLen) &&
            (!do_host_extract || hi->host_spec_fingerprint == spec_fp)) {
            d_precomp_len = hi->d_row_len;
            d_dict_precomp_len = hi->d_dict_entry_len;
            if (d_precomp_len || d_dict_precomp_len) {
                has_host_len_flag = (hi->flags & kVarcharHashFlagHost) ? 1 : 0;
            }
        }
    };
    bind_keyagg_hidx(hidx);

    auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::HEAVY, 4096u);
    if (!sc) return 1;

    // Lazy repeat-access hash+len index: 0 extra cost on cold r[0]; built once on r[1] for warm runs.
    // Gated by spec fingerprint (default URL / full string only) to prevent cross-pattern poisoning.
    if (can_use_hash_index) {
        const uint32_t prev_hits = BumpVNativeColAccessCount(col, req_hflag);
        const bool have_any_h = (d_precomp_h != nullptr || d_dict_precomp_h != nullptr);
        if (!have_any_h && prev_hits >= 1u && min_count_excl > 0ULL &&
            (col.total_fsst_rows + flat_rows + col.total_local_entries) >= 1000000ULL) {
            auto built =
                EnsureVarcharHashIndex(col_key, e, req_hflag | kVarcharHashFlagLen, sc.stream());
            if (!built) {
                built = EnsureVarcharHashIndex(col_key, e, req_hflag, sc.stream());
            }
            if (built) {
                hidx = std::move(built);
                bind_keyagg_hidx(hidx);
            }
        }
    }
    auto seg_nl_guard = is_default_url ? VNativeSegNlCache::Instance().Find(e->vnative) : nullptr;
    const uint8_t *d_seg_has_nl =
        (seg_nl_guard && seg_nl_guard->num_segs == col.num_segs) ? seg_nl_guard->d_seg_has_nl
                                                                 : nullptr;

    const VNativeDevView view = MakeVNativeDevView(col);
    constexpr uint32_t kMaxOvfRefs = 262144u;

    // Optional Pass 1: 1M-bucket (4 MiB L2) HAVING upper-bound sketch compressed into a 128 KiB
    // L1/L2-resident hot bitset pinned at sc.d_base() (Pass 2 reuses the 4 MiB sketch region!).
    constexpr uint32_t kHavingHotBitWords = kVNativeHavingSketchSize / 32u;
    bool use_having_sketch = false;
    uint32_t sk_hot_bkts = 0u;
    uint32_t *d_sk_hot_bits_pinned = nullptr;
    uint8_t *after_sk_ptr = nullptr;

    if (min_count_excl > 0ULL) {
        const size_t sk_plus_p2_need =
            Align256(size_t(kHavingHotBitWords) * sizeof(uint32_t)) +
            std::max<size_t>(Align256(size_t(kVNativeHavingSketchSize) * sizeof(uint32_t)) +
                                 Align256(total_tiles * sizeof(VNativeSegTile)) + (1ULL << 20),
                             Align256(size_t(1u << 18) * sizeof(NativeKeyAggSlot)) +
                                 Align256(total_tiles * sizeof(VNativeSegTile)) + (24ULL << 20));
        if (sc.Ensure(sk_plus_p2_need)) {
            hipStream_t stream = sc.stream();
            BumpAlloc sba(sc.d_base(), sc.d_cap());
            uint32_t *d_sk_hot_bits = sba.Alloc<uint32_t>(kHavingHotBitWords);
            after_sk_ptr = sba.cur;
            uint32_t *d_sk = sba.Alloc<uint32_t>(kVNativeHavingSketchSize);
            uint32_t *d_sk_ovf = sba.Alloc<uint32_t>(1u);
            uint32_t *d_hot_cnt = sba.Alloc<uint32_t>(1u);
            VNativeSegTile *d_dt =
                !dict_tiles.empty() ? sba.Alloc<VNativeSegTile>(dict_tiles.size()) : nullptr;
            VNativeSegTile *d_ft =
                !fsst_tiles.empty() ? sba.Alloc<VNativeSegTile>(fsst_tiles.size()) : nullptr;
            VNativeSegTile *d_lt =
                !flat_tiles.empty() ? sba.Alloc<VNativeSegTile>(flat_tiles.size()) : nullptr;

            if (d_sk_hot_bits && d_sk && d_sk_ovf && d_hot_cnt) {
                if (hipMemsetAsync(d_sk, 0, size_t(kVNativeHavingSketchSize) * sizeof(uint32_t),
                                   stream) != hipSuccess ||
                    hipMemsetAsync(d_sk_ovf, 0, sizeof(uint32_t), stream) != hipSuccess ||
                    hipMemsetAsync(d_hot_cnt, 0, sizeof(uint32_t), stream) != hipSuccess) {
                    return -1;
                }

                if (fsst_tiles.empty() && flat_tiles.empty() && d_dict_precomp_h &&
                    col.total_local_entries > 0ULL && col.d_local_weights) {
                    // Warm Pass 1 (Pure LocalDict): scan only unique dict entries weighted!
                    const unsigned fg = static_cast<unsigned>(std::min<uint64_t>(
                        1024ULL, (col.total_local_entries + 255ULL) / 256ULL));
                    NativeHavingSketchFlatHashKernel<<<fg, 256, 0, stream>>>(
                        d_dict_precomp_h, col.total_local_entries, d_sk, d_sk_ovf,
                        col.d_local_weights);
                } else if (d_precomp_h) {
                    // Warm Pass 1: single flat sequential scan of precomputed d_host_hash!
                    const unsigned fg = static_cast<unsigned>(
                        std::min<uint64_t>(1024ULL, (col.total_rows + 255ULL) / 256ULL));
                    NativeHavingSketchFlatHashKernel<<<fg, 256, 0, stream>>>(
                        d_precomp_h, col.total_rows, d_sk, d_sk_ovf, nullptr);
                } else {
                    if (!dict_tiles.empty() &&
                        hipMemcpyAsync(d_dt, dict_tiles.data(),
                                       dict_tiles.size() * sizeof(VNativeSegTile),
                                       hipMemcpyHostToDevice, stream) != hipSuccess) {
                        return -1;
                    }
                    if (!fsst_tiles.empty() &&
                        hipMemcpyAsync(d_ft, fsst_tiles.data(),
                                       fsst_tiles.size() * sizeof(VNativeSegTile),
                                       hipMemcpyHostToDevice, stream) != hipSuccess) {
                        return -1;
                    }
                    if (!flat_tiles.empty() &&
                        hipMemcpyAsync(d_lt, flat_tiles.data(),
                                       flat_tiles.size() * sizeof(VNativeSegTile),
                                       hipMemcpyHostToDevice, stream) != hipSuccess) {
                        return -1;
                    }
                    auto launch_sk = [&](auto host_tag, auto custom_tag) {
                        constexpr bool kHE = decltype(host_tag)::value;
                        constexpr bool kCU = decltype(custom_tag)::value;
                        if (!dict_tiles.empty()) {
                            const unsigned g =
                                std::min<unsigned>(1024u, static_cast<unsigned>(dict_tiles.size()));
                            NativeKeyAggHavingSketchKernel<TQEX_VNATIVE_SEG_LOCAL_DICT, kHE, kCU>
                                <<<g, 256, 0, stream>>>(view, d_dt,
                                                        static_cast<uint32_t>(dict_tiles.size()),
                                                        d_sk, d_sk_ovf, eff_spec);
                        }
                        if (!fsst_tiles.empty()) {
                            const unsigned g =
                                std::min<unsigned>(1024u, static_cast<unsigned>(fsst_tiles.size()));
                            NativeKeyAggHavingSketchKernel<TQEX_VNATIVE_SEG_FSST, kHE, kCU>
                                <<<g, 256, 0, stream>>>(view, d_ft,
                                                        static_cast<uint32_t>(fsst_tiles.size()),
                                                        d_sk, d_sk_ovf, eff_spec);
                        }
                        if (!flat_tiles.empty()) {
                            const unsigned g =
                                std::min<unsigned>(1024u, static_cast<unsigned>(flat_tiles.size()));
                            NativeKeyAggHavingSketchKernel<TQEX_VNATIVE_SEG_UNCOMPRESSED_INBLOCK,
                                                           kHE, kCU>
                                <<<g, 256, 0, stream>>>(view, d_lt,
                                                        static_cast<uint32_t>(flat_tiles.size()),
                                                        d_sk, d_sk_ovf, eff_spec);
                        }
                    };
                    if (use_custom_capture) launch_sk(std::true_type{}, std::true_type{});
                    else if (do_host_extract) launch_sk(std::true_type{}, std::false_type{});
                    else launch_sk(std::false_type{}, std::false_type{});
                }

                CountHavingSketchHotKernel<<<512, 256, 0, stream>>>(
                    d_sk, kVNativeHavingSketchSize, min_count_excl, d_sk_hot_bits, d_hot_cnt);

                uint32_t *h_hot_p = reinterpret_cast<uint32_t *>(sc.h_meta());
                uint32_t *h_ovf_p = reinterpret_cast<uint32_t *>(sc.h_meta() + 64u);
                if (hipGetLastError() != hipSuccess ||
                    hipMemcpyAsync(h_hot_p, d_hot_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost,
                                   stream) != hipSuccess ||
                    hipMemcpyAsync(h_ovf_p, d_sk_ovf, sizeof(uint32_t), hipMemcpyDeviceToHost,
                                   stream) != hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess) {
                    return -1;
                }
                const uint32_t h_hot = *h_hot_p;
                const uint32_t h_ovf_n = *h_ovf_p;
                if (static_cast<uint64_t>(h_ovf_n) <= min_count_excl) {
                    // Mathematically proven: NO >64B hostname can exceed min_count_excl!
                    if (h_hot == 0u) return 0;
                    if (h_hot <= 8192u) {
                        sk_hot_bkts = h_hot;
                        d_sk_hot_bits_pinned = d_sk_hot_bits;
                        use_having_sketch = true;
                    }
                }
            }
        }
    }

    uint32_t cap = (row_count >= 25000000ULL) ? (1u << 23) : (1u << 21);
    uint32_t key_cap =
        do_host_extract ? ((row_count >= 25000000ULL) ? (256u << 20) : (64u << 20))
                        : ((row_count >= 25000000ULL) ? (512u << 20) : (64u << 20));
    if (use_having_sketch) {
        uint32_t sk_cap = 1u << 12; // 4K slots * 48B = 192 KiB (L1/L2-resident!)
        while (sk_cap < (1u << 18) && uint64_t(sk_cap) < uint64_t(sk_hot_bkts) * 32ULL) {
            sk_cap <<= 1u;
        }
        cap = sk_cap;
        key_cap = 4u << 20;
    }

    auto run_key_agg = [&](uint32_t cur_cap, uint32_t cur_key_cap, bool use_sk,
                           uint8_t *&out_karena, std::vector<NativeKeyAggCand> &out_cands) -> int {
        const uint32_t unmatched_words = (cur_cap + 31u) / 32u;
        const size_t p2_need =
            Align256(size_t(cur_cap) * sizeof(NativeKeyAggSlot)) + Align256(cur_key_cap) +
            Align256(size_t(unmatched_words) * sizeof(uint32_t)) +
            Align256(total_tiles * sizeof(VNativeSegTile)) +
            Align256(kVNativeKeyAggMaxCands * sizeof(NativeKeyAggCand)) +
            Align256(size_t(kMaxOvfRefs) * sizeof(VNativeRefItem)) + (8ULL << 20);
        uint8_t *arena_start = sc.d_base();
        size_t arena_cap = sc.d_cap();
        uint32_t *d_sk_bits = nullptr;
        if (use_sk && d_sk_hot_bits_pinned && after_sk_ptr &&
            size_t((sc.d_base() + sc.d_cap()) - after_sk_ptr) >= p2_need) {
            arena_start = after_sk_ptr;
            arena_cap = static_cast<size_t>((sc.d_base() + sc.d_cap()) - after_sk_ptr);
            d_sk_bits = d_sk_hot_bits_pinned;
        } else {
            if (use_sk) return 2; // Should not happen; cleanly triggers full path
            if (!sc.Ensure(p2_need)) return 1;
            arena_start = sc.d_base();
            arena_cap = sc.d_cap();
        }
        hipStream_t stream = sc.stream();

        BumpAlloc ba(arena_start, arena_cap);
        NativeKeyAggSlot *d_table = ba.Alloc<NativeKeyAggSlot>(cur_cap);
        uint8_t *d_karena = ba.Alloc<uint8_t>(cur_key_cap);
        uint32_t *d_unmatched_seen = ba.Alloc<uint32_t>(unmatched_words);
        NativeKeyAggCand *d_cands = ba.Alloc<NativeKeyAggCand>(kVNativeKeyAggMaxCands);
        VNativeRefItem *d_ovf_refs = ba.Alloc<VNativeRefItem>(kMaxOvfRefs);
        uint32_t *d_key_pos = ba.Alloc<uint32_t>(1u);
        uint32_t *d_ovf_cnt = ba.Alloc<uint32_t>(1u);
        uint32_t *d_retry = ba.Alloc<uint32_t>(1u);
        uint32_t *d_cand_cnt = ba.Alloc<uint32_t>(1u);
        uint32_t *d_tcur = ba.Alloc<uint32_t>(3u);
        VNativeSegTile *d_dict_t =
            !dict_tiles.empty() ? ba.Alloc<VNativeSegTile>(dict_tiles.size()) : nullptr;
        VNativeSegTile *d_fsst_t =
            !fsst_tiles.empty() ? ba.Alloc<VNativeSegTile>(fsst_tiles.size()) : nullptr;
        VNativeSegTile *d_flat_t =
            !flat_tiles.empty() ? ba.Alloc<VNativeSegTile>(flat_tiles.size()) : nullptr;
        if (!d_table || !d_karena || !d_unmatched_seen || !d_cands || !d_ovf_refs || !d_key_pos ||
            !d_ovf_cnt || !d_retry || !d_cand_cnt || !d_tcur) {
            return 1;
        }

        if (hipMemsetAsync(d_unmatched_seen, 0, size_t(unmatched_words) * sizeof(uint32_t),
                           stream) != hipSuccess ||
            hipMemsetAsync(d_key_pos, 0, sizeof(uint32_t), stream) != hipSuccess ||
            hipMemsetAsync(d_ovf_cnt, 0, sizeof(uint32_t), stream) != hipSuccess ||
            hipMemsetAsync(d_retry, 0, sizeof(uint32_t), stream) != hipSuccess ||
            hipMemsetAsync(d_cand_cnt, 0, sizeof(uint32_t), stream) != hipSuccess ||
            hipMemsetAsync(d_tcur, 0, 3u * sizeof(uint32_t), stream) != hipSuccess) {
            return -1;
        }
        const unsigned init_blks = std::min<unsigned>(1024u, (cur_cap + 255u) / 256u);
        InitNativeKeyAggTableKernel<<<init_blks, 256, 0, stream>>>(d_table, cur_cap);

        size_t pinned_tile_off = 0u;
        auto copy_tiles_pinned = [&](VNativeSegTile *dst,
                                     const std::vector<VNativeSegTile> &src) -> bool {
            if (src.empty()) return true;
            const size_t nb = src.size() * sizeof(VNativeSegTile);
            if (sc.h_meta_cap() >= pinned_tile_off + nb) {
                std::memcpy(sc.h_meta() + pinned_tile_off, src.data(), nb);
                const hipError_t e = hipMemcpyAsync(dst, sc.h_meta() + pinned_tile_off, nb,
                                                    hipMemcpyHostToDevice, stream);
                pinned_tile_off += Align256(nb);
                return e == hipSuccess;
            }
            return hipMemcpyAsync(dst, src.data(), nb, hipMemcpyHostToDevice, stream) == hipSuccess;
        };

        if (!dict_tiles.empty()) {
            if (!copy_tiles_pinned(d_dict_t, dict_tiles)) return -1;
            const unsigned g =
                std::min<unsigned>(1024u, static_cast<unsigned>(dict_tiles.size()));
            if (use_custom_capture && compute_min) {
                NativeKeyAggFlatOrDictKernel<true, true, true><<<g, 256, 0, stream>>>(
                    view, d_dict_t, static_cast<uint32_t>(dict_tiles.size()), 1,
                    byte_length ? 1 : 0, nullptr, nullptr, nullptr, 0, d_sk_bits, d_table,
                    cur_cap - 1u, d_karena, cur_key_cap, d_key_pos, d_unmatched_seen, d_tcur + 0,
                    d_retry, eff_spec);
            } else if (use_custom_capture) {
                NativeKeyAggFlatOrDictKernel<true, false, true><<<g, 256, 0, stream>>>(
                    view, d_dict_t, static_cast<uint32_t>(dict_tiles.size()), 1,
                    byte_length ? 1 : 0, nullptr, nullptr, nullptr, 0, d_sk_bits, d_table,
                    cur_cap - 1u, d_karena, cur_key_cap, d_key_pos, d_unmatched_seen, d_tcur + 0,
                    d_retry, eff_spec);
            } else if (compute_min) {
                NativeKeyAggFlatOrDictKernel<true, true, false><<<g, 256, 0, stream>>>(
                    view, d_dict_t, static_cast<uint32_t>(dict_tiles.size()),
                    do_host_extract ? 1 : 0, byte_length ? 1 : 0, d_dict_precomp_h,
                    d_dict_precomp_len, d_seg_has_nl, has_host_len_flag, d_sk_bits, d_table,
                    cur_cap - 1u, d_karena, cur_key_cap, d_key_pos, d_unmatched_seen, d_tcur + 0,
                    d_retry, eff_spec);
            } else {
                NativeKeyAggFlatOrDictKernel<true, false, false><<<g, 256, 0, stream>>>(
                    view, d_dict_t, static_cast<uint32_t>(dict_tiles.size()),
                    do_host_extract ? 1 : 0, byte_length ? 1 : 0, d_dict_precomp_h,
                    d_dict_precomp_len, d_seg_has_nl, has_host_len_flag, d_sk_bits, d_table,
                    cur_cap - 1u, d_karena, cur_key_cap, d_key_pos, d_unmatched_seen, d_tcur + 0,
                    d_retry, eff_spec);
            }
        }
        if (!fsst_tiles.empty()) {
            if (!copy_tiles_pinned(d_fsst_t, fsst_tiles)) return -1;
            const bool use_warm_host_fsst =
                (is_default_url && d_precomp_h && d_precomp_len && has_host_len_flag &&
                 byte_length);
            if (use_warm_host_fsst) {
                const unsigned g =
                    std::min<unsigned>(1024u, static_cast<unsigned>(fsst_tiles.size()));
                if (compute_min) {
                    NativeKeyAggFsstWarmHostKernel<true><<<g, 256, 0, stream>>>(
                        view, d_fsst_t, static_cast<uint32_t>(fsst_tiles.size()), d_precomp_h,
                        d_precomp_len, d_sk_bits, d_table, cur_cap - 1u, d_karena, cur_key_cap,
                        d_key_pos, d_unmatched_seen, d_ovf_refs, kMaxOvfRefs, d_ovf_cnt, d_tcur + 1,
                        d_retry);
                } else {
                    NativeKeyAggFsstWarmHostKernel<false><<<g, 256, 0, stream>>>(
                        view, d_fsst_t, static_cast<uint32_t>(fsst_tiles.size()), d_precomp_h,
                        d_precomp_len, d_sk_bits, d_table, cur_cap - 1u, d_karena, cur_key_cap,
                        d_key_pos, d_unmatched_seen, d_ovf_refs, kMaxOvfRefs, d_ovf_cnt, d_tcur + 1,
                        d_retry);
                }
            } else {
                const unsigned g =
                    std::min<unsigned>(512u, static_cast<unsigned>(fsst_tiles.size()));
                if (use_custom_capture && compute_min) {
                    NativeKeyAggFsstKernel<true, true, true><<<g, 256, 0, stream>>>(
                        view, d_fsst_t, static_cast<uint32_t>(fsst_tiles.size()),
                        byte_length ? 1 : 0, nullptr, nullptr, 0, d_sk_bits, d_table, cur_cap - 1u,
                        d_karena, cur_key_cap, d_key_pos, d_unmatched_seen, d_ovf_refs, kMaxOvfRefs,
                        d_ovf_cnt, d_tcur + 1, d_retry, eff_spec);
                } else if (use_custom_capture) {
                    NativeKeyAggFsstKernel<true, false, true><<<g, 256, 0, stream>>>(
                        view, d_fsst_t, static_cast<uint32_t>(fsst_tiles.size()),
                        byte_length ? 1 : 0, nullptr, nullptr, 0, d_sk_bits, d_table, cur_cap - 1u,
                        d_karena, cur_key_cap, d_key_pos, d_unmatched_seen, d_ovf_refs, kMaxOvfRefs,
                        d_ovf_cnt, d_tcur + 1, d_retry, eff_spec);
                } else if (do_host_extract && compute_min) {
                    NativeKeyAggFsstKernel<true, true, false><<<g, 256, 0, stream>>>(
                        view, d_fsst_t, static_cast<uint32_t>(fsst_tiles.size()),
                        byte_length ? 1 : 0, d_precomp_h, d_precomp_len, has_host_len_flag,
                        d_sk_bits, d_table, cur_cap - 1u, d_karena, cur_key_cap, d_key_pos,
                        d_unmatched_seen, d_ovf_refs, kMaxOvfRefs, d_ovf_cnt, d_tcur + 1, d_retry,
                        eff_spec);
                } else if (do_host_extract) {
                    NativeKeyAggFsstKernel<true, false, false><<<g, 256, 0, stream>>>(
                        view, d_fsst_t, static_cast<uint32_t>(fsst_tiles.size()),
                        byte_length ? 1 : 0, d_precomp_h, d_precomp_len, has_host_len_flag,
                        d_sk_bits, d_table, cur_cap - 1u, d_karena, cur_key_cap, d_key_pos,
                        d_unmatched_seen, d_ovf_refs, kMaxOvfRefs, d_ovf_cnt, d_tcur + 1, d_retry,
                        eff_spec);
                } else if (compute_min) {
                    NativeKeyAggFsstKernel<false, true, false><<<g, 256, 0, stream>>>(
                        view, d_fsst_t, static_cast<uint32_t>(fsst_tiles.size()),
                        byte_length ? 1 : 0, d_precomp_h, d_precomp_len, has_host_len_flag,
                        d_sk_bits, d_table, cur_cap - 1u, d_karena, cur_key_cap, d_key_pos,
                        d_unmatched_seen, d_ovf_refs, kMaxOvfRefs, d_ovf_cnt, d_tcur + 1, d_retry,
                        eff_spec);
                } else {
                    NativeKeyAggFsstKernel<false, false, false><<<g, 256, 0, stream>>>(
                        view, d_fsst_t, static_cast<uint32_t>(fsst_tiles.size()),
                        byte_length ? 1 : 0, d_precomp_h, d_precomp_len, has_host_len_flag,
                        d_sk_bits, d_table, cur_cap - 1u, d_karena, cur_key_cap, d_key_pos,
                        d_unmatched_seen, d_ovf_refs, kMaxOvfRefs, d_ovf_cnt, d_tcur + 1, d_retry,
                        eff_spec);
                }
            }
        }
        if (!flat_tiles.empty()) {
            if (!copy_tiles_pinned(d_flat_t, flat_tiles)) return -1;
            const unsigned g =
                std::min<unsigned>(512u, static_cast<unsigned>(flat_tiles.size()));
            if (use_custom_capture && compute_min) {
                NativeKeyAggFlatOrDictKernel<false, true, true><<<g, 256, 0, stream>>>(
                    view, d_flat_t, static_cast<uint32_t>(flat_tiles.size()), 1,
                    byte_length ? 1 : 0, nullptr, nullptr, nullptr, 0, d_sk_bits, d_table,
                    cur_cap - 1u, d_karena, cur_key_cap, d_key_pos, d_unmatched_seen, d_tcur + 2,
                    d_retry, eff_spec);
            } else if (use_custom_capture) {
                NativeKeyAggFlatOrDictKernel<false, false, true><<<g, 256, 0, stream>>>(
                    view, d_flat_t, static_cast<uint32_t>(flat_tiles.size()), 1,
                    byte_length ? 1 : 0, nullptr, nullptr, nullptr, 0, d_sk_bits, d_table,
                    cur_cap - 1u, d_karena, cur_key_cap, d_key_pos, d_unmatched_seen, d_tcur + 2,
                    d_retry, eff_spec);
            } else if (compute_min) {
                NativeKeyAggFlatOrDictKernel<false, true, false><<<g, 256, 0, stream>>>(
                    view, d_flat_t, static_cast<uint32_t>(flat_tiles.size()),
                    do_host_extract ? 1 : 0, byte_length ? 1 : 0, d_precomp_h, d_precomp_len,
                    d_seg_has_nl, has_host_len_flag, d_sk_bits, d_table, cur_cap - 1u, d_karena,
                    cur_key_cap, d_key_pos, d_unmatched_seen, d_tcur + 2, d_retry, eff_spec);
            } else {
                NativeKeyAggFlatOrDictKernel<false, false, false><<<g, 256, 0, stream>>>(
                    view, d_flat_t, static_cast<uint32_t>(flat_tiles.size()),
                    do_host_extract ? 1 : 0, byte_length ? 1 : 0, d_precomp_h, d_precomp_len,
                    d_seg_has_nl, has_host_len_flag, d_sk_bits, d_table, cur_cap - 1u, d_karena,
                    cur_key_cap, d_key_pos, d_unmatched_seen, d_tcur + 2, d_retry, eff_spec);
            }
        }

        // Exact fallback pass for rare FSST hostnames > 64 bytes (zero data loss!).
        if (do_host_extract && !fsst_tiles.empty()) {
            uint32_t *h_ovf_p = reinterpret_cast<uint32_t *>(sc.h_meta());
            if (hipGetLastError() != hipSuccess ||
                hipMemcpyAsync(h_ovf_p, d_ovf_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost,
                               stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                return -1;
            }
            const uint32_t h_ovf = *h_ovf_p;
            if (h_ovf > kMaxOvfRefs) return 1;
            if (h_ovf > 0u) {
                const size_t rem = static_cast<size_t>((sc.d_base() + sc.d_cap()) - ba.cur);
                BumpAlloc oba(ba.cur, rem);
                uint32_t *d_olens = oba.Alloc<uint32_t>(h_ovf);
                uint8_t *d_onulls = oba.Alloc<uint8_t>(h_ovf);
                if (!d_olens || !d_onulls) return 1;

                const unsigned oblks = (h_ovf + 255u) / 256u;
                MeasureVNativeRefsKernel<<<oblks, 256, 0, stream>>>(view, d_ovf_refs, h_ovf,
                                                                    d_olens, d_onulls);
                std::vector<uint32_t> holens(h_ovf);
                if (hipGetLastError() != hipSuccess ||
                    hipMemcpyAsync(holens.data(), d_olens, size_t(h_ovf) * sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess) {
                    return -1;
                }
                const size_t dec_budget =
                    (size_t((sc.d_base() + sc.d_cap()) - oba.cur) > (1ULL << 20))
                        ? (size_t((sc.d_base() + sc.d_cap()) - oba.cur) - (512ULL << 10))
                        : 0u;
                if (dec_budget < 65536u) return 1;

                uint32_t pos = 0u;
                while (pos < h_ovf) {
                    uint32_t end = pos;
                    size_t batch_bytes = 0u;
                    while (end < h_ovf && (end - pos) < 32768u) {
                        const size_t need_b = batch_bytes + holens[end];
                        if (end > pos && need_b > dec_budget) break;
                        batch_bytes = need_b;
                        ++end;
                    }
                    const uint32_t m = end - pos;
                    if (batch_bytes > dec_budget) return 1;

                    std::vector<uint32_t> hoffs(m);
                    uint32_t off = 0u;
                    for (uint32_t i = 0u; i < m; ++i) {
                        hoffs[i] = off;
                        off += holens[pos + i];
                    }
                    BumpAlloc bba(oba.cur, static_cast<size_t>((sc.d_base() + sc.d_cap()) - oba.cur));
                    uint32_t *d_ooffs = bba.Alloc<uint32_t>(m);
                    uint8_t *d_odec = bba.Alloc<uint8_t>(std::max<size_t>(16u, batch_bytes));
                    if (!d_ooffs || !d_odec) return 1;
                    if (hipMemcpyAsync(d_ooffs, hoffs.data(), size_t(m) * sizeof(uint32_t),
                                       hipMemcpyHostToDevice, stream) != hipSuccess) {
                        return -1;
                    }
                    const unsigned mblks = (m + 255u) / 256u;
                    MaterializeVNativeRefsKernel<<<mblks, 256, 0, stream>>>(
                        view, d_ovf_refs + pos, d_ooffs, m, d_odec);
                    if (use_custom_capture && compute_min) {
                        NativeKeyAggOvfDecodedKernel<true, true><<<mblks, 256, 0, stream>>>(
                            view, d_ovf_refs + pos, d_odec, d_ooffs, d_olens + pos, m,
                            byte_length ? 1 : 0, d_sk_bits, d_table, cur_cap - 1u, d_karena,
                            cur_key_cap, d_key_pos, d_retry, eff_spec);
                    } else if (use_custom_capture) {
                        NativeKeyAggOvfDecodedKernel<false, true><<<mblks, 256, 0, stream>>>(
                            view, d_ovf_refs + pos, d_odec, d_ooffs, d_olens + pos, m,
                            byte_length ? 1 : 0, d_sk_bits, d_table, cur_cap - 1u, d_karena,
                            cur_key_cap, d_key_pos, d_retry, eff_spec);
                    } else if (compute_min) {
                        NativeKeyAggOvfDecodedKernel<true, false><<<mblks, 256, 0, stream>>>(
                            view, d_ovf_refs + pos, d_odec, d_ooffs, d_olens + pos, m,
                            byte_length ? 1 : 0, d_sk_bits, d_table, cur_cap - 1u, d_karena,
                            cur_key_cap, d_key_pos, d_retry, eff_spec);
                    } else {
                        NativeKeyAggOvfDecodedKernel<false, false><<<mblks, 256, 0, stream>>>(
                            view, d_ovf_refs + pos, d_odec, d_ooffs, d_olens + pos, m,
                            byte_length ? 1 : 0, d_sk_bits, d_table, cur_cap - 1u, d_karena,
                            cur_key_cap, d_key_pos, d_retry, eff_spec);
                    }
                    pos = end;
                }
            }
        }

        CollectNativeKeyAggKernel<<<init_blks, 256, 0, stream>>>(d_table, cur_cap, min_count_excl,
                                                                 d_cands, d_cand_cnt);

        uint32_t *h_retry = reinterpret_cast<uint32_t *>(sc.h_meta());
        uint32_t *h_cnt = reinterpret_cast<uint32_t *>(sc.h_meta() + 64u);
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_retry, d_retry, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
                hipSuccess ||
            hipMemcpyAsync(h_cnt, d_cand_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
                hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return -1;
        }
        if (*h_retry != 0u) return 2; // Signal caller to retry with larger table
        if (*h_cnt > kVNativeKeyAggMaxCands) return 1;
        const uint32_t cand_cnt = *h_cnt;
        out_karena = d_karena;
        out_cands.resize(cand_cnt);
        if (cand_cnt > 0u) {
            const size_t cbytes = size_t(cand_cnt) * sizeof(NativeKeyAggCand);
            if (cbytes <= sc.h_meta_cap()) {
                if (hipMemcpyAsync(sc.h_meta(), d_cands, cbytes, hipMemcpyDeviceToHost, stream) !=
                        hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess) {
                    return -1;
                }
                std::memcpy(out_cands.data(), sc.h_meta(), cbytes);
            } else if (hipMemcpyAsync(out_cands.data(), d_cands, cbytes, hipMemcpyDeviceToHost,
                                      stream) != hipSuccess ||
                       hipStreamSynchronize(stream) != hipSuccess) {
                return -1;
            }
        }
        return 0;
    };

    uint8_t *d_karena = nullptr;
    std::vector<NativeKeyAggCand> cands;
    int rc = run_key_agg(cap, key_cap, use_having_sketch, d_karena, cands);
    if (rc == 2 && use_having_sketch) {
        // Fallback to full table if sketch-sized table overflowed under heavy bucket collision.
        const uint32_t full_cap = (row_count >= 25000000ULL) ? (1u << 23) : (1u << 21);
        const uint32_t full_key_cap =
            do_host_extract ? ((row_count >= 25000000ULL) ? (256u << 20) : (64u << 20))
                            : ((row_count >= 25000000ULL) ? (512u << 20) : (64u << 20));
        rc = run_key_agg(full_cap, full_key_cap, false, d_karena, cands);
    }
    if (rc != 0) return rc < 0 ? -1 : 1;

    const uint32_t cand_cnt = static_cast<uint32_t>(cands.size());
    if (cand_cnt == 0u) return 0;

    std::sort(cands.begin(), cands.end(), [&](const NativeKeyAggCand &a, const NativeKeyAggCand &b) {
        const double aa = double(a.len_sum) / double(a.count);
        const double bb = double(b.len_sum) / double(b.count);
        return descending ? (aa > bb) : (aa < bb);
    });
    uint32_t fetch_n = std::min<uint32_t>(cand_cnt, window);
    if (cand_cnt > window) {
        const double cutoff =
            double(cands[window - 1u].len_sum) / double(cands[window - 1u].count);
        while (fetch_n < cand_cnt &&
               (double(cands[fetch_n].len_sum) / double(cands[fetch_n].count)) == cutoff) {
            ++fetch_n;
        }
    }

    hipStream_t stream = sc.stream();
    struct HostRow {
        std::vector<uint8_t> key;
        std::vector<uint8_t> min_val;
        uint64_t count = 0ULL;
        uint64_t len_sum = 0ULL;
        bool has_min = false;
    };
    std::vector<HostRow> rows(fetch_n);
    std::vector<VNativeRefItem> min_refs;
    std::vector<uint32_t> min_row_indices;
    size_t total_key_bytes = 0u;
    for (uint32_t i = 0u; i < fetch_n; ++i) total_key_bytes += cands[i].key_len;
    const bool stage_keys_pinned = (total_key_bytes > 0u && total_key_bytes <= sc.h_meta_cap());
    size_t key_stage_pos = 0u;
    for (uint32_t i = 0u; i < fetch_n; ++i) {
        rows[i].count = cands[i].count;
        rows[i].len_sum = cands[i].len_sum;
        if (cands[i].key_len > 0u) {
            if (stage_keys_pinned) {
                if (hipMemcpyAsync(sc.h_meta() + key_stage_pos, d_karena + cands[i].key_off,
                                   cands[i].key_len, hipMemcpyDeviceToHost, stream) != hipSuccess) {
                    return -1;
                }
                key_stage_pos += cands[i].key_len;
            } else {
                rows[i].key.resize(cands[i].key_len);
                if (hipMemcpyAsync(rows[i].key.data(), d_karena + cands[i].key_off,
                                   cands[i].key_len, hipMemcpyDeviceToHost, stream) != hipSuccess) {
                    return -1;
                }
            }
        }
        if (compute_min && cands[i].min_ref != 0ULL) {
            rows[i].has_min = true;
            min_refs.push_back({UnpackRefSeg(cands[i].min_ref), UnpackRefLocal(cands[i].min_ref)});
            min_row_indices.push_back(i);
        }
    }
    if (hipStreamSynchronize(stream) != hipSuccess) return -1;
    if (stage_keys_pinned) {
        size_t pos = 0u;
        for (uint32_t i = 0u; i < fetch_n; ++i) {
            if (cands[i].key_len > 0u) {
                rows[i].key.assign(sc.h_meta() + pos, sc.h_meta() + pos + cands[i].key_len);
                pos += cands[i].key_len;
            }
        }
    }

    if (!min_refs.empty()) {
        std::vector<std::vector<uint8_t>> min_strs;
        std::vector<uint8_t> min_nulls;
        // Reuse sc.d_base() after key copies are synced!
        if (!FetchVNativeRefsToHost(col, min_refs, stream, sc.d_base(), sc.d_cap(), min_strs,
                                    min_nulls)) {
            return -1;
        }
        for (size_t k = 0u; k < min_row_indices.size(); ++k) {
            if (!min_nulls[k]) {
                rows[min_row_indices[k]].min_val = std::move(min_strs[k]);
            } else {
                rows[min_row_indices[k]].has_min = false;
            }
        }
    }

    std::sort(rows.begin(), rows.end(), [&](const HostRow &a, const HostRow &b) {
        const double aa = double(a.len_sum) / double(a.count);
        const double bb = double(b.len_sum) / double(b.count);
        if (aa != bb) return descending ? (aa > bb) : (aa < bb);
        return a.key < b.key;
    });
    const unsigned take = std::min<unsigned>(window, static_cast<unsigned>(rows.size()));
    for (unsigned i = 0u; i < take; ++i) {
        const auto &r = rows[i];
        if (emit(user_ctx, r.key.empty() ? nullptr : r.key.data(),
                 static_cast<uint32_t>(r.key.size()), r.count, r.len_sum,
                 r.min_val.empty() ? nullptr : r.min_val.data(),
                 static_cast<uint32_t>(r.min_val.size()), r.has_min ? 0 : 1) != 0) {
            return -1;
        }
    }
    return 0;
}

int NativeVarcharKeyAgg(uint64_t table_hash, uint64_t row_count, uint32_t col_idx,
                        int32_t do_host_extract, int32_t byte_length, int32_t compute_min,
                        int32_t filter_nonempty, uint64_t min_count_excl, int32_t descending,
                        unsigned window, StringKeyAggEmitFn emit, void *user_ctx) {
    if (do_host_extract) {
        const ::TqexDelimitedCaptureSpec default_spec = MakeDefaultUrlCaptureSpec();
        return NativeVarcharKeyAggV2(table_hash, row_count, col_idx, &default_spec, byte_length,
                                     compute_min, filter_nonempty, min_count_excl, descending,
                                     window, emit, user_ctx);
    }
    return NativeVarcharKeyAggV2(table_hash, row_count, col_idx, nullptr, byte_length, compute_min,
                                 filter_nonempty, min_count_excl, descending, window, emit,
                                 user_ctx);
}

// ============================================================================
// Public Internal API 6: NativeVarcharCountTopN
// (LocalDict Weighted + 2-Pass Exact Upper-Bound Heavy-Hitter Sketch + Lazy Hash Index)
// ============================================================================
int NativeVarcharCountTopN(uint64_t table_hash, uint64_t row_count, uint32_t col_idx,
                           int32_t filter_nonempty, unsigned window,
                           StringCountEmitFn emit, void *user_ctx) {
    if (!emit || !window || !row_count) return -1;
    const ColKey col_key{table_hash, row_count, col_idx, 0u};
    auto e = Store().Find(col_key);
    if (!e || e->layout != COL_VARCHAR_NATIVE_COMP || !e->vnative) return 1;
    const GpuVarcharNativeCompCol &col = *e->vnative;
    if (!CheckVNativeRefBounds(col)) return 1;

    struct HostRow {
        std::vector<uint8_t> key;
        uint64_t count = 0ULL;
        bool is_null = false;
    };

    if (col.total_rows == col.empty_rows + col.null_rows) {
        std::vector<HostRow> rows;
        if (!filter_nonempty) {
            if (col.empty_rows > 0ULL) rows.push_back({{}, col.empty_rows, false});
            if (col.null_rows > 0ULL) rows.push_back({{}, col.null_rows, true});
        }
        std::sort(rows.begin(), rows.end(), [](const HostRow &a, const HostRow &b) {
            if (a.count != b.count) return a.count > b.count;
            if (a.is_null != b.is_null) return !a.is_null;
            return a.key < b.key;
        });
        const unsigned take = std::min<unsigned>(window, static_cast<unsigned>(rows.size()));
        for (unsigned i = 0u; i < take; ++i) {
            if (emit(user_ctx, nullptr, 0u, rows[i].is_null ? 1 : 0, rows[i].count) != 0) return -1;
        }
        return 0;
    }

    std::vector<VNativeSegTile> dict_tiles, fsst_tiles, flat_tiles;
    BuildSegmentWorkTiles(col, kVNativeScanTileRows, dict_tiles, fsst_tiles, flat_tiles);
    uint64_t n_items = 0ULL;
    uint64_t flat_rows = 0ULL;
    for (const auto &t : dict_tiles) n_items += t.count;
    for (const auto &t : fsst_tiles) n_items += t.count;
    for (const auto &t : flat_tiles) {
        n_items += t.count;
        flat_rows += t.count;
    }

    auto hidx = Store().GetLazyHashIndex(e);
    const uint64_t *d_precomp_full_h =
        (hidx && (hidx->flags & kVarcharHashFlagFull) && hidx->d_full_hash) ? hidx->d_full_hash
                                                                             : nullptr;
    const uint64_t *d_dict_full_h =
        (hidx && (hidx->flags & kVarcharHashFlagFull) && hidx->d_dict_full_hash)
            ? hidx->d_dict_full_hash
            : nullptr;

    auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::HEAVY, 4096u);
    if (!sc) return 1;

    // Lazy repeat-access hash index: 0 extra cost on cold r[0]; built once on r[1] for warm runs.
    const uint32_t prev_hits = BumpVNativeColAccessCount(col, kVarcharHashFlagFull);
    if (!d_precomp_full_h && !d_dict_full_h && prev_hits >= 1u &&
        (col.total_fsst_rows + flat_rows + col.total_local_entries) >= 1000000ULL) {
        auto built = EnsureVarcharHashIndex(col_key, e, kVarcharHashFlagFull, sc.stream());
        if (built && (built->flags & kVarcharHashFlagFull)) {
            hidx = std::move(built);
            d_precomp_full_h = hidx->d_full_hash;
            d_dict_full_h = hidx->d_dict_full_hash;
        }
    }
    const bool use_dict_warm = (fsst_tiles.empty() && flat_tiles.empty() &&
                                d_dict_full_h != nullptr && col.total_local_entries > 0ULL &&
                                col.d_local_weights != nullptr);

    const VNativeDevView view = MakeVNativeDevView(col);
    const size_t total_tiles = dict_tiles.size() + fsst_tiles.size() + flat_tiles.size();

    auto finalize_table = [&](NativeStrCntSlot *d_table, uint32_t cap, NativeStrCntCand *d_cands,
                              uint32_t *d_hist, uint32_t *d_ge_cnt, uint32_t *d_cand_cnt,
                              uint64_t min_valid_thresh, hipStream_t stream,
                              std::vector<HostRow> &out_rows) -> int {
        if (hipMemsetAsync(d_hist, 0, 64u * sizeof(uint32_t), stream) != hipSuccess ||
            hipMemsetAsync(d_ge_cnt, 0, sizeof(uint32_t), stream) != hipSuccess ||
            hipMemsetAsync(d_cand_cnt, 0, sizeof(uint32_t), stream) != hipSuccess) {
            return -1;
        }
        const unsigned hgrid = std::min<unsigned>(1024u, (cap + 255u) / 256u);
        NativeStrCntHistKernel<<<hgrid, 256, 0, stream>>>(d_table, cap, min_valid_thresh, d_hist,
                                                          d_ge_cnt);
        uint32_t *h_hist = reinterpret_cast<uint32_t *>(sc.h_meta());
        uint32_t *h_ge_p = reinterpret_cast<uint32_t *>(sc.h_meta() + 256u);
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_hist, d_hist, 64u * sizeof(uint32_t), hipMemcpyDeviceToHost,
                           stream) != hipSuccess ||
            hipMemcpyAsync(h_ge_p, d_ge_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost,
                           stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return -1;
        }

        uint64_t exact_ge = *h_ge_p;
        if (!filter_nonempty) {
            if (col.empty_rows >= min_valid_thresh) ++exact_ge;
            if (col.null_rows >= min_valid_thresh) ++exact_ge;
        }
        if (min_valid_thresh > 1ULL && exact_ge < window) {
            // Find exact lower bound of window-th group in table (if enough groups exist).
            uint64_t cum_all = 0ULL;
            for (int b = 63; b >= 0; --b) {
                cum_all += h_hist[b];
                const uint64_t lo_b = (b == 0) ? 1ULL : (1ULL << b);
                uint64_t extra = 0ULL;
                if (!filter_nonempty) {
                    if (col.empty_rows >= lo_b) ++extra;
                    if (col.null_rows >= lo_b) ++extra;
                }
                if (cum_all + extra >= window) {
                    return static_cast<int>(std::min<uint64_t>(lo_b, 0x3FFFFFFFULL)) + 1000;
                }
            }
            return 2; // Fewer than window groups exist in d_table
        }

        uint64_t cum = 0ULL;
        uint64_t min_thresh = min_valid_thresh;
        bool reached = false;
        const int min_bin =
            (min_valid_thresh <= 1ULL)
                ? 0
                : (63 - __builtin_clzll(min_valid_thresh));
        for (int b = 63; b >= min_bin; --b) {
            cum += h_hist[b];
            const uint64_t lo_b = std::max<uint64_t>(min_valid_thresh, (b == 0) ? 1ULL : (1ULL << b));
            uint64_t extra = 0ULL;
            if (!filter_nonempty) {
                if (col.empty_rows >= lo_b) ++extra;
                if (col.null_rows >= lo_b) ++extra;
            }
            if (!reached && cum + extra >= window) {
                min_thresh = lo_b;
                reached = true;
            }
        }

        uint32_t cand_cnt = 0u;
        if (cum > 0ULL) {
            NativeStrCntCollectKernel<<<hgrid, 256, 0, stream>>>(d_table, cap, min_thresh, d_cands,
                                                                 d_cand_cnt);
            uint32_t *h_cc_p = reinterpret_cast<uint32_t *>(sc.h_meta());
            if (hipGetLastError() != hipSuccess ||
                hipMemcpyAsync(h_cc_p, d_cand_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost,
                               stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                return -1;
            }
            cand_cnt = *h_cc_p;
            if (cand_cnt > kVNativeMaxCands) return 1;
        }

        std::vector<NativeStrCntCand> cands(cand_cnt);
        if (cand_cnt > 0u) {
            const size_t cbytes = size_t(cand_cnt) * sizeof(NativeStrCntCand);
            if (cbytes <= sc.h_meta_cap()) {
                if (hipMemcpyAsync(sc.h_meta(), d_cands, cbytes, hipMemcpyDeviceToHost, stream) !=
                        hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess) {
                    return -1;
                }
                std::memcpy(cands.data(), sc.h_meta(), cbytes);
            } else {
                if (hipMemcpyAsync(cands.data(), d_cands, cbytes, hipMemcpyDeviceToHost, stream) !=
                        hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess) {
                    return -1;
                }
            }
        }

        std::sort(cands.begin(), cands.end(), [](const NativeStrCntCand &a, const NativeStrCntCand &b) {
            return a.count > b.count;
        });

        uint32_t fetch_n = std::min<uint32_t>(cand_cnt, window);
        if (cand_cnt > window) {
            const uint64_t cutoff = cands[window - 1u].count;
            while (fetch_n < cand_cnt && cands[fetch_n].count == cutoff) ++fetch_n;
        }

        std::vector<VNativeRefItem> refs(fetch_n);
        for (uint32_t i = 0u; i < fetch_n; ++i) {
            refs[i] = {UnpackRefSeg(cands[i].packed_ref_tag), UnpackRefLocal(cands[i].packed_ref_tag)};
        }

        std::vector<std::vector<uint8_t>> strs;
        std::vector<uint8_t> nulls;
        if (fetch_n > 0u &&
            !FetchVNativeRefsToHost(col, refs, stream, sc.d_base(), sc.d_cap(), strs, nulls)) {
            return -1;
        }
        out_rows.clear();
        out_rows.reserve(fetch_n + 2u);
        for (uint32_t i = 0u; i < fetch_n; ++i) {
            out_rows.push_back({std::move(strs[i]), cands[i].count, nulls[i] != 0u});
        }
        return 0;
    };

    std::vector<HostRow> final_rows;
    bool solved = false;

    // Fast Path A: 2-Pass Exact Upper-Bound Heavy-Hitter Sketch (16 MiB L2-resident)
    if (n_items >= 262144ULL) {
        const uint32_t max_hcap = 1u << 23; // 8M slots ceiling (128 MiB); typical pass uses 64K-256K (1-4 MiB)
        const size_t sketch_need =
            Align256(size_t(kVNativeSketchSize) * sizeof(uint32_t)) +
            Align256(total_tiles * sizeof(VNativeSegTile)) +
            Align256(size_t(max_hcap) * sizeof(NativeStrCntSlot)) +
            Align256(kVNativeMaxCands * sizeof(NativeStrCntCand)) + 16384u;
        uint32_t eff_max_hcap = max_hcap;
        bool mem_ok = sc.Ensure(sketch_need);
        if (!mem_ok) {
            eff_max_hcap = 1u << 21;
            const size_t small_need =
                Align256(size_t(kVNativeSketchSize) * sizeof(uint32_t)) +
                Align256(total_tiles * sizeof(VNativeSegTile)) +
                Align256(size_t(eff_max_hcap) * sizeof(NativeStrCntSlot)) +
                Align256(kVNativeMaxCands * sizeof(NativeStrCntCand)) + 16384u;
            mem_ok = sc.Ensure(small_need);
        }

        if (mem_ok) {
            hipStream_t stream = sc.stream();
            BumpAlloc ba(sc.d_base(), sc.d_cap());
            uint32_t *d_sketch = ba.Alloc<uint32_t>(kVNativeSketchSize);
            VNativeSegTile *d_dict_t =
                !dict_tiles.empty() ? ba.Alloc<VNativeSegTile>(dict_tiles.size()) : nullptr;
            VNativeSegTile *d_fsst_t =
                !fsst_tiles.empty() ? ba.Alloc<VNativeSegTile>(fsst_tiles.size()) : nullptr;
            VNativeSegTile *d_flat_t =
                !flat_tiles.empty() ? ba.Alloc<VNativeSegTile>(flat_tiles.size()) : nullptr;
            uint32_t *d_bin_cnt = ba.Alloc<uint32_t>(kVNativeSketchHistBins);
            uint64_t *d_bin_rows = ba.Alloc<uint64_t>(kVNativeSketchHistBins);
            uint32_t *d_hist = ba.Alloc<uint32_t>(64u);
            uint32_t *d_ge_cnt = ba.Alloc<uint32_t>(1u);
            uint32_t *d_cand_cnt = ba.Alloc<uint32_t>(1u);
            uint32_t *d_retry = ba.Alloc<uint32_t>(1u);
            NativeStrCntCand *d_cands = ba.Alloc<NativeStrCntCand>(kVNativeMaxCands);
            NativeStrCntSlot *d_table = ba.Alloc<NativeStrCntSlot>(eff_max_hcap);

            if (d_sketch && d_bin_cnt && d_bin_rows && d_hist && d_ge_cnt && d_cand_cnt &&
                d_retry && d_cands && d_table) {
                if (hipMemsetAsync(d_sketch, 0, size_t(kVNativeSketchSize) * sizeof(uint32_t),
                                   stream) != hipSuccess ||
                    hipMemsetAsync(d_bin_cnt, 0, size_t(kVNativeSketchHistBins) * sizeof(uint32_t),
                                   stream) != hipSuccess ||
                    hipMemsetAsync(d_bin_rows, 0, size_t(kVNativeSketchHistBins) * sizeof(uint64_t),
                                   stream) != hipSuccess) {
                    return -1;
                }
                if (use_dict_warm || !d_precomp_full_h) {
                    if (!dict_tiles.empty() &&
                        hipMemcpyAsync(d_dict_t, dict_tiles.data(),
                                       dict_tiles.size() * sizeof(VNativeSegTile),
                                       hipMemcpyHostToDevice, stream) != hipSuccess) {
                        return -1;
                    }
                    if (!fsst_tiles.empty() &&
                        hipMemcpyAsync(d_fsst_t, fsst_tiles.data(),
                                       fsst_tiles.size() * sizeof(VNativeSegTile),
                                       hipMemcpyHostToDevice, stream) != hipSuccess) {
                        return -1;
                    }
                    if (!flat_tiles.empty() &&
                        hipMemcpyAsync(d_flat_t, flat_tiles.data(),
                                       flat_tiles.size() * sizeof(VNativeSegTile),
                                       hipMemcpyHostToDevice, stream) != hipSuccess) {
                        return -1;
                    }
                }

                // Pass 1: Build 16 MiB L2-resident upper-bound sketch
                if (use_dict_warm) {
                    const unsigned fg = static_cast<unsigned>(std::min<uint64_t>(
                        1024ULL, (col.total_local_entries + 255ULL) / 256ULL));
                    NativeCountSketchBuildFlatHashKernel<<<fg, 256, 0, stream>>>(
                        d_dict_full_h, col.total_local_entries, d_sketch, col.d_local_weights);
                } else if (d_precomp_full_h) {
                    const unsigned fg = static_cast<unsigned>(
                        std::min<uint64_t>(1024ULL, (col.total_rows + 255ULL) / 256ULL));
                    NativeCountSketchBuildFlatHashKernel<<<fg, 256, 0, stream>>>(
                        d_precomp_full_h, col.total_rows, d_sketch, nullptr);
                } else {
                    if (!dict_tiles.empty()) {
                        const unsigned g =
                            std::min<unsigned>(1024u, static_cast<unsigned>(dict_tiles.size()));
                        NativeCountSketchBuildKernel<TQEX_VNATIVE_SEG_LOCAL_DICT>
                            <<<g, 256, 0, stream>>>(view, d_dict_t,
                                                    static_cast<uint32_t>(dict_tiles.size()),
                                                    d_dict_full_h, d_sketch);
                    }
                    if (!fsst_tiles.empty()) {
                        const unsigned g =
                            std::min<unsigned>(1024u, static_cast<unsigned>(fsst_tiles.size()));
                        NativeCountSketchBuildKernel<TQEX_VNATIVE_SEG_FSST>
                            <<<g, 256, 0, stream>>>(view, d_fsst_t,
                                                    static_cast<uint32_t>(fsst_tiles.size()),
                                                    nullptr, d_sketch);
                    }
                    if (!flat_tiles.empty()) {
                        const unsigned g =
                            std::min<unsigned>(1024u, static_cast<unsigned>(flat_tiles.size()));
                        NativeCountSketchBuildKernel<TQEX_VNATIVE_SEG_UNCOMPRESSED_INBLOCK>
                            <<<g, 256, 0, stream>>>(view, d_flat_t,
                                                    static_cast<uint32_t>(flat_tiles.size()),
                                                    nullptr, d_sketch);
                    }
                }

                NativeCountSketchHistKernel<<<1024, 256, 0, stream>>>(
                    d_sketch, kVNativeSketchSize, d_bin_cnt, d_bin_rows);

                uint32_t *h_bc_p = reinterpret_cast<uint32_t *>(sc.h_meta());
                uint64_t *h_br_p = reinterpret_cast<uint64_t *>(sc.h_meta() + 1024u);
                if (hipGetLastError() != hipSuccess ||
                    hipMemcpyAsync(h_bc_p, d_bin_cnt,
                                   size_t(kVNativeSketchHistBins) * sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipMemcpyAsync(h_br_p, d_bin_rows,
                                   size_t(kVNativeSketchHistBins) * sizeof(uint64_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess) {
                    return -1;
                }
                uint32_t h_bc[kVNativeSketchHistBins];
                uint64_t h_br[kVNativeSketchHistBins];
                std::memcpy(h_bc, h_bc_p, sizeof(h_bc));
                std::memcpy(h_br, h_br_p, sizeof(h_br));

                const uint64_t target_bkts = std::max<uint64_t>(uint64_t(window) * 4ULL, 64ULL);
                uint64_t cum_bkts = 0ULL;
                uint64_t cum_rows = 0ULL;
                int chosen_bin = -1;
                uint64_t sel_bkts = 0ULL;
                for (int k = static_cast<int>(kVNativeSketchHistBins) - 1; k >= 2; --k) {
                    if (h_bc[k] == 0u) continue;
                    const uint64_t next_b = cum_bkts + h_bc[k];
                    const uint64_t next_r = cum_rows + h_br[k];
                    if (cum_bkts > 0ULL && (next_b > 262144ULL || next_r > 35000000ULL)) break;
                    cum_bkts = next_b;
                    cum_rows = next_r;
                    chosen_bin = k;
                    sel_bkts = cum_bkts;
                    if (cum_bkts >= target_bkts) break;
                }

                if (chosen_bin >= 2) {
                    uint32_t cur_thresh = std::max<uint32_t>(2u, VNativeQuarterLog2BinLoHost(chosen_bin));
                    uint32_t cur_hcap = 1u << 16; // 64K slots = 1 MiB (L2-resident!)
                    while (cur_hcap < eff_max_hcap && uint64_t(cur_hcap) < sel_bkts * 8ULL) {
                        cur_hcap <<= 1u;
                    }

                    for (int attempt = 0; attempt < 3; ++attempt) {
                        if (hipMemsetAsync(d_table, 0, size_t(cur_hcap) * sizeof(NativeStrCntSlot),
                                           stream) != hipSuccess ||
                            hipMemsetAsync(d_retry, 0, sizeof(uint32_t), stream) != hipSuccess) {
                            return -1;
                        }
                        if (use_dict_warm) {
                            const unsigned g =
                                std::min<unsigned>(1024u, static_cast<unsigned>(dict_tiles.size()));
                            NativeSketchFilteredInsertKernel<TQEX_VNATIVE_SEG_LOCAL_DICT>
                                <<<g, 256, 0, stream>>>(
                                    view, d_dict_t, static_cast<uint32_t>(dict_tiles.size()),
                                    d_dict_full_h, d_sketch, cur_thresh, d_table, cur_hcap - 1u,
                                    d_retry);
                        } else if (d_precomp_full_h) {
                            const unsigned fg = static_cast<unsigned>(
                                std::min<uint64_t>(1024ULL, (col.total_rows + 255ULL) / 256ULL));
                            NativeSketchFilteredFlatHashKernel<<<fg, 256, 0, stream>>>(
                                view, col.total_rows, d_precomp_full_h, d_sketch, cur_thresh,
                                d_table, cur_hcap - 1u, d_retry);
                        } else {
                            if (!dict_tiles.empty()) {
                                const unsigned g = std::min<unsigned>(
                                    1024u, static_cast<unsigned>(dict_tiles.size()));
                                NativeSketchFilteredInsertKernel<TQEX_VNATIVE_SEG_LOCAL_DICT>
                                    <<<g, 256, 0, stream>>>(
                                        view, d_dict_t, static_cast<uint32_t>(dict_tiles.size()),
                                        d_dict_full_h, d_sketch, cur_thresh, d_table, cur_hcap - 1u,
                                        d_retry);
                            }
                            if (!fsst_tiles.empty()) {
                                const unsigned g = std::min<unsigned>(
                                    1024u, static_cast<unsigned>(fsst_tiles.size()));
                                NativeSketchFilteredInsertKernel<TQEX_VNATIVE_SEG_FSST>
                                    <<<g, 256, 0, stream>>>(
                                        view, d_fsst_t, static_cast<uint32_t>(fsst_tiles.size()),
                                        nullptr, d_sketch, cur_thresh, d_table, cur_hcap - 1u,
                                        d_retry);
                            }
                            if (!flat_tiles.empty()) {
                                const unsigned g = std::min<unsigned>(
                                    1024u, static_cast<unsigned>(flat_tiles.size()));
                                NativeSketchFilteredInsertKernel<TQEX_VNATIVE_SEG_UNCOMPRESSED_INBLOCK>
                                    <<<g, 256, 0, stream>>>(
                                        view, d_flat_t, static_cast<uint32_t>(flat_tiles.size()),
                                        nullptr, d_sketch, cur_thresh, d_table, cur_hcap - 1u,
                                        d_retry);
                            }
                        }

                        uint32_t *h_ret_p = reinterpret_cast<uint32_t *>(sc.h_meta());
                        if (hipGetLastError() != hipSuccess ||
                            hipMemcpyAsync(h_ret_p, d_retry, sizeof(uint32_t),
                                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
                            hipStreamSynchronize(stream) != hipSuccess) {
                            return -1;
                        }
                        if (*h_ret_p != 0u) {
                            if (cur_hcap < eff_max_hcap) {
                                cur_hcap = std::min<uint32_t>(eff_max_hcap, cur_hcap << 2u);
                                continue;
                            }
                            break;
                        }

                        const int frc = finalize_table(d_table, cur_hcap, d_cands, d_hist, d_ge_cnt,
                                                       d_cand_cnt, cur_thresh, stream, final_rows);
                        if (frc < 0) return -1;
                        if (frc == 0) {
                            solved = true;
                            break;
                        }
                        if (cur_thresh <= 2u) break; // Top-N includes count == 1 singletons
                        uint32_t next_thresh = std::max<uint32_t>(2u, cur_thresh >> 2u);
                        if (frc >= 1000) {
                            const uint32_t exact_lo = static_cast<uint32_t>(frc - 1000);
                            if (exact_lo >= 2u && exact_lo < cur_thresh) {
                                next_thresh = exact_lo;
                            }
                        }
                        cur_thresh = next_thresh;
                        // Estimate buckets >= cur_thresh to size table generously for cleanup pass.
                        uint64_t est_b = 0ULL;
                        for (int k = static_cast<int>(kVNativeSketchHistBins) - 1; k >= 2; --k) {
                            if (h_bc[k] > 0u && VNativeQuarterLog2BinLoHost(k) >= (cur_thresh >> 1u)) {
                                est_b += h_bc[k];
                            }
                        }
                        while (cur_hcap < eff_max_hcap && uint64_t(cur_hcap) < est_b * 8ULL) {
                            cur_hcap <<= 1u;
                        }
                    }
                }
            }
        }
    }

    // Fast Path B: Direct Exact Byte-Verified Hash Table (exact even for count == 1)
    if (!solved) {
        if (n_items > 16000000ULL) return 1;
        uint32_t cap = 4096u;
        const uint64_t max_cap = 1ULL << 25;
        while (cap < n_items * 2ULL && cap < max_cap) cap <<= 1u;

        const size_t need = Align256(size_t(cap) * sizeof(NativeStrCntSlot)) +
                            Align256(kVNativeMaxCands * sizeof(NativeStrCntCand)) +
                            Align256(total_tiles * sizeof(VNativeSegTile)) + 4096u;
        if (!sc.Ensure(need)) return 1;
        hipStream_t stream = sc.stream();

        BumpAlloc ba(sc.d_base(), sc.d_cap());
        NativeStrCntSlot *d_table = ba.Alloc<NativeStrCntSlot>(cap);
        NativeStrCntCand *d_cands = ba.Alloc<NativeStrCntCand>(kVNativeMaxCands);
        uint32_t *d_hist = ba.Alloc<uint32_t>(64u);
        uint32_t *d_ge_cnt = ba.Alloc<uint32_t>(1u);
        uint32_t *d_cand_cnt = ba.Alloc<uint32_t>(1u);
        uint32_t *d_retry = ba.Alloc<uint32_t>(1u);
        VNativeSegTile *d_dict_t =
            !dict_tiles.empty() ? ba.Alloc<VNativeSegTile>(dict_tiles.size()) : nullptr;
        VNativeSegTile *d_fsst_t =
            !fsst_tiles.empty() ? ba.Alloc<VNativeSegTile>(fsst_tiles.size()) : nullptr;
        VNativeSegTile *d_flat_t =
            !flat_tiles.empty() ? ba.Alloc<VNativeSegTile>(flat_tiles.size()) : nullptr;
        if (!d_table || !d_cands || !d_hist || !d_ge_cnt || !d_cand_cnt || !d_retry) return 1;

        if (hipMemsetAsync(d_table, 0, size_t(cap) * sizeof(NativeStrCntSlot), stream) !=
                hipSuccess ||
            hipMemsetAsync(d_retry, 0, sizeof(uint32_t), stream) != hipSuccess) {
            return -1;
        }
        size_t pinned_tile_off = 0u;
        auto copy_tiles_pinned = [&](VNativeSegTile *dst,
                                     const std::vector<VNativeSegTile> &src) -> bool {
            if (src.empty()) return true;
            const size_t nb = src.size() * sizeof(VNativeSegTile);
            if (sc.h_meta_cap() >= pinned_tile_off + nb) {
                std::memcpy(sc.h_meta() + pinned_tile_off, src.data(), nb);
                const hipError_t e = hipMemcpyAsync(dst, sc.h_meta() + pinned_tile_off, nb,
                                                    hipMemcpyHostToDevice, stream);
                pinned_tile_off += Align256(nb);
                return e == hipSuccess;
            }
            return hipMemcpyAsync(dst, src.data(), nb, hipMemcpyHostToDevice, stream) == hipSuccess;
        };

        if (!dict_tiles.empty()) {
            if (!copy_tiles_pinned(d_dict_t, dict_tiles)) return -1;
            NativeDirectCountInsertKernel<TQEX_VNATIVE_SEG_LOCAL_DICT>
                <<<static_cast<unsigned>(dict_tiles.size()), 256, 0, stream>>>(
                    view, d_dict_t, d_dict_full_h, d_table, cap - 1u, d_retry);
        }
        if (!fsst_tiles.empty()) {
            if (!copy_tiles_pinned(d_fsst_t, fsst_tiles)) return -1;
            NativeDirectCountInsertKernel<TQEX_VNATIVE_SEG_FSST>
                <<<static_cast<unsigned>(fsst_tiles.size()), 256, 0, stream>>>(
                    view, d_fsst_t, d_precomp_full_h, d_table, cap - 1u, d_retry);
        }
        if (!flat_tiles.empty()) {
            if (!copy_tiles_pinned(d_flat_t, flat_tiles)) return -1;
            NativeDirectCountInsertKernel<TQEX_VNATIVE_SEG_UNCOMPRESSED_INBLOCK>
                <<<static_cast<unsigned>(flat_tiles.size()), 256, 0, stream>>>(
                    view, d_flat_t, d_precomp_full_h, d_table, cap - 1u, d_retry);
        }

        uint32_t *h_ret_p = reinterpret_cast<uint32_t *>(sc.h_meta());
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_ret_p, d_retry, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
                hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return -1;
        }
        if (*h_ret_p != 0u) return 1;
        const int frc = finalize_table(d_table, cap, d_cands, d_hist, d_ge_cnt, d_cand_cnt, 1ULL,
                                       stream, final_rows);
        if (frc != 0) return frc < 0 ? -1 : 1;
    }

    if (!filter_nonempty) {
        if (col.empty_rows > 0ULL) final_rows.push_back({{}, col.empty_rows, false});
        if (col.null_rows > 0ULL) final_rows.push_back({{}, col.null_rows, true});
    }
    std::sort(final_rows.begin(), final_rows.end(), [](const HostRow &a, const HostRow &b) {
        if (a.count != b.count) return a.count > b.count;
        if (a.is_null != b.is_null) return !a.is_null;
        return a.key < b.key;
    });
    const unsigned take = std::min<unsigned>(window, static_cast<unsigned>(final_rows.size()));
    for (unsigned i = 0u; i < take; ++i) {
        const auto &r = final_rows[i];
        if (emit(user_ctx, r.key.empty() ? nullptr : r.key.data(),
                 static_cast<uint32_t>(r.key.size()), r.is_null ? 1 : 0, r.count) != 0) {
            return -1;
        }
    }
    return 0;
}

// ============================================================================
// Public Internal API 7: NativeVarcharDistinct
// ============================================================================
int NativeVarcharDistinct(uint64_t table_hash, uint64_t row_count,
                          uint32_t col_idx, uint64_t *distinct_out) {
    if (!distinct_out || !row_count) return -1;
    const ColKey col_key{table_hash, row_count, col_idx, 0u};
    auto e = Store().Find(col_key);
    if (!e || e->layout != COL_VARCHAR_NATIVE_COMP || !e->vnative) return 1;
    const GpuVarcharNativeCompCol &col = *e->vnative;
    if (!CheckVNativeRefBounds(col)) return 1;

    if (col.total_rows == col.empty_rows + col.null_rows) {
        *distinct_out = (col.empty_rows > 0ULL) ? 1ULL : 0ULL;
        return 0;
    }

    std::vector<VNativeSegTile> dict_tiles, fsst_tiles, flat_tiles;
    BuildSegmentWorkTiles(col, kVNativeScanTileRows, dict_tiles, fsst_tiles, flat_tiles);
    uint64_t n_items = 0ULL;
    uint64_t flat_rows = 0ULL;
    for (const auto &t : dict_tiles) n_items += t.count;
    for (const auto &t : fsst_tiles) n_items += t.count;
    for (const auto &t : flat_tiles) {
        n_items += t.count;
        flat_rows += t.count;
    }
    if (n_items == 0ULL) {
        *distinct_out = (col.empty_rows > 0ULL) ? 1ULL : 0ULL;
        return 0;
    }

    auto hidx = Store().GetLazyHashIndex(e);
    const uint64_t *d_precomp_full_h =
        (hidx && (hidx->flags & kVarcharHashFlagFull) && hidx->d_full_hash) ? hidx->d_full_hash
                                                                             : nullptr;
    const uint64_t *d_dict_full_h =
        (hidx && (hidx->flags & kVarcharHashFlagFull) && hidx->d_dict_full_hash)
            ? hidx->d_dict_full_hash
            : nullptr;

    const size_t total_tiles = dict_tiles.size() + fsst_tiles.size() + flat_tiles.size();
    auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::HEAVY, 4096u);
    if (!sc) return 1;

    // Lazy repeat-access hash index for warm runs.
    const uint32_t prev_hits = BumpVNativeColAccessCount(col, kVarcharHashFlagFull);
    if (!d_precomp_full_h && !d_dict_full_h && prev_hits >= 1u &&
        (col.total_fsst_rows + flat_rows + col.total_local_entries) >= 1000000ULL) {
        auto built = EnsureVarcharHashIndex(col_key, e, kVarcharHashFlagFull, sc.stream());
        if (built && (built->flags & kVarcharHashFlagFull)) {
            hidx = std::move(built);
            d_precomp_full_h = hidx->d_full_hash;
            d_dict_full_h = hidx->d_dict_full_hash;
        }
    }

    // Start L2-resident (64 MiB cap on attempt 0) using non-empty row upper bound,
    // doubling cleanly on retry up to 512 MiB for ultra-high-cardinality columns.
    const uint64_t nonempty_rows = col.total_rows - col.empty_rows - col.null_rows;
    const uint64_t est_items = std::min(n_items, nonempty_rows);
    uint32_t cap = 4096u;
    constexpr uint32_t kInitMaxCap = 1u << 23; // 8M slots = 64 MiB (L2/LLC-resident, zero retry for <=4M distinct)
    while (cap < kInitMaxCap && static_cast<uint64_t>(cap) < est_items) cap <<= 1u;

    const VNativeDevView view = MakeVNativeDevView(col);
    for (int attempt = 0; attempt < 5; ++attempt) {
        const size_t need = Align256(size_t(cap) * sizeof(uint64_t)) +
                            Align256(total_tiles * sizeof(VNativeSegTile)) + 4096u;
        if (!sc.Ensure(need)) return 1;
        hipStream_t stream = sc.stream();

        BumpAlloc ba(sc.d_base(), sc.d_cap());
        uint64_t *d_table = ba.Alloc<uint64_t>(cap);
        uint64_t *d_cnt = ba.Alloc<uint64_t>(1u);
        uint32_t *d_retry = ba.Alloc<uint32_t>(1u);
        VNativeSegTile *d_dict_t =
            !dict_tiles.empty() ? ba.Alloc<VNativeSegTile>(dict_tiles.size()) : nullptr;
        VNativeSegTile *d_fsst_t =
            !fsst_tiles.empty() ? ba.Alloc<VNativeSegTile>(fsst_tiles.size()) : nullptr;
        VNativeSegTile *d_flat_t =
            !flat_tiles.empty() ? ba.Alloc<VNativeSegTile>(flat_tiles.size()) : nullptr;
        if (!d_table || !d_cnt || !d_retry) return 1;

        if (hipMemsetAsync(d_table, 0, size_t(cap) * sizeof(uint64_t), stream) != hipSuccess ||
            hipMemsetAsync(d_cnt, 0, sizeof(uint64_t), stream) != hipSuccess ||
            hipMemsetAsync(d_retry, 0, sizeof(uint32_t), stream) != hipSuccess) {
            return -1;
        }

        size_t pinned_tile_off = 0u;
        auto copy_tiles_pinned = [&](VNativeSegTile *dst,
                                     const std::vector<VNativeSegTile> &src) -> bool {
            if (src.empty()) return true;
            const size_t nb = src.size() * sizeof(VNativeSegTile);
            if (sc.h_meta_cap() >= pinned_tile_off + nb) {
                std::memcpy(sc.h_meta() + pinned_tile_off, src.data(), nb);
                const hipError_t e = hipMemcpyAsync(dst, sc.h_meta() + pinned_tile_off, nb,
                                                    hipMemcpyHostToDevice, stream);
                pinned_tile_off += Align256(nb);
                return e == hipSuccess;
            }
            return hipMemcpyAsync(dst, src.data(), nb, hipMemcpyHostToDevice, stream) == hipSuccess;
        };

        if (!dict_tiles.empty()) {
            if (!copy_tiles_pinned(d_dict_t, dict_tiles)) return -1;
            NativeDistinctInsertKernel<TQEX_VNATIVE_SEG_LOCAL_DICT>
                <<<static_cast<unsigned>(dict_tiles.size()), 256, 0, stream>>>(
                    view, d_dict_t, d_dict_full_h, d_table, cap - 1u, d_cnt, d_retry);
        }
        if (!fsst_tiles.empty()) {
            if (!copy_tiles_pinned(d_fsst_t, fsst_tiles)) return -1;
            NativeDistinctInsertKernel<TQEX_VNATIVE_SEG_FSST>
                <<<static_cast<unsigned>(fsst_tiles.size()), 256, 0, stream>>>(
                    view, d_fsst_t, d_precomp_full_h, d_table, cap - 1u, d_cnt, d_retry);
        }
        if (!flat_tiles.empty()) {
            if (!copy_tiles_pinned(d_flat_t, flat_tiles)) return -1;
            NativeDistinctInsertKernel<TQEX_VNATIVE_SEG_UNCOMPRESSED_INBLOCK>
                <<<static_cast<unsigned>(flat_tiles.size()), 256, 0, stream>>>(
                    view, d_flat_t, d_precomp_full_h, d_table, cap - 1u, d_cnt, d_retry);
        }

        uint64_t *h_cnt = reinterpret_cast<uint64_t *>(sc.h_meta());
        uint32_t *h_retry = reinterpret_cast<uint32_t *>(sc.h_meta() + 64u);
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_cnt, d_cnt, sizeof(uint64_t), hipMemcpyDeviceToHost, stream) !=
                hipSuccess ||
            hipMemcpyAsync(h_retry, d_retry, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
                hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return -1;
        }
        if (*h_retry == 0u) {
            *distinct_out = *h_cnt + ((col.empty_rows > 0ULL) ? 1ULL : 0ULL);
            return 0;
        }
        if (cap >= (1u << 26)) return 1;
        cap <<= 1u;
    }
    return 1;
}

// ============================================================================
// Public Internal API 8: NativeVarcharFilteredTopN (String ORDER BY Top-N)
// ============================================================================
int NativeVarcharFilteredTopN(const ResFilteredTopNSpec *spec, uint32_t *out_row_ids,
                              uint32_t *out_count, uint32_t emit_str_col_idx,
                              ResTopNStrEmitFn str_emit, void *str_ctx) {
    if (!spec || !out_count || !spec->row_count || spec->row_count > (1ULL << 30)) return -1;
    *out_count = 0u;
    if (spec->num_preds > 4u || spec->num_order_keys < 1u || spec->num_order_keys > 2u ||
        spec->window == 0u || spec->window > 1024u || !spec->order_is_str[0]) {
        return 1;
    }
    if (spec->like_col_idx != kNoCol && spec->like_len > kStrContainsMaxLiteral) return 1;
    if (spec->like_col_idx != kNoCol && spec->like_len > 0u && !spec->like_lit) return -1;

    auto e_ord0 = Store().Find({spec->table_hash, spec->row_count, spec->order_col_idx[0], 0});
    if (!e_ord0 || e_ord0->layout != COL_VARCHAR_NATIVE_COMP || !e_ord0->vnative) return 1;
    const GpuVarcharNativeCompCol &ord0 = *e_ord0->vnative;
    if (!CheckVNativeRefBounds(ord0)) return 1;

    std::shared_ptr<GpuColEntry> e_like, e_ne, e_ord1, e_emit;
    std::shared_ptr<GpuColEntry> e_pred[4];
    std::shared_ptr<GpuFixedCol> f_pred[4];
    std::shared_ptr<GpuFixedCol> f_ord1;

    if (spec->like_col_idx != kNoCol) {
        if (spec->like_len == 0u && spec->like_negate) return 0;
        e_like = Store().Find({spec->table_hash, spec->row_count, spec->like_col_idx, 0});
        if (!e_like || e_like->layout != COL_VARCHAR_NATIVE_COMP || !e_like->vnative) return 1;
    }
    if (spec->nonempty_str_col_idx != kNoCol) {
        e_ne = Store().Find({spec->table_hash, spec->row_count, spec->nonempty_str_col_idx, 0});
        if (!e_ne || e_ne->layout != COL_VARCHAR_NATIVE_COMP || !e_ne->vnative) return 1;
        if (e_ne->vnative->total_rows == e_ne->vnative->empty_rows + e_ne->vnative->null_rows) {
            return 0;
        }
    }
    for (uint32_t p = 0u; p < spec->num_preds; ++p) {
        const ColKey pkey{spec->table_hash, spec->row_count, spec->preds[p].col_idx, 0u};
        e_pred[p] = Store().Find(pkey);
        f_pred[p] = ResolveFixedColOrLazy(pkey, e_pred[p]);
        if (!f_pred[p]) return 1;
    }
    if (spec->num_order_keys == 2u) {
        const ColKey o1key{spec->table_hash, spec->row_count, spec->order_col_idx[1], 0u};
        e_ord1 = Store().Find(o1key);
        if (spec->order_is_str[1]) {
            if (!e_ord1 || e_ord1->layout != COL_VARCHAR_NATIVE_COMP || !e_ord1->vnative) return 1;
        } else {
            f_ord1 = ResolveFixedColOrLazy(o1key, e_ord1);
            if (!f_ord1) return 1;
        }
    }
    if (emit_str_col_idx != kNoCol && str_emit != nullptr) {
        if (emit_str_col_idx == spec->order_col_idx[0]) {
            e_emit = e_ord0;
        } else {
            e_emit = Store().Find({spec->table_hash, spec->row_count, emit_str_col_idx, 0});
            if (!e_emit || e_emit->layout != COL_VARCHAR_NATIVE_COMP || !e_emit->vnative) return 1;
        }
    }

    const int32_t desc0 = spec->order_desc[0];
    const bool fast_unfiltered =
        (spec->num_preds == 0u && e_like == nullptr &&
         (spec->nonempty_str_col_idx == kNoCol ||
          spec->nonempty_str_col_idx == spec->order_col_idx[0]));

    auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST, 4096u);
    if (!sc) return 1;
    const VNativeDevView view0 = MakeVNativeDevView(ord0);

    // Helper: emit strings by row_ids from e_emit (when emit_str_col_idx != kNoCol)
    auto emit_by_rowids = [&](const std::vector<uint32_t> &rids, hipStream_t stream) -> int {
        if (emit_str_col_idx == kNoCol || str_emit == nullptr || rids.empty()) return 0;
        const GpuVarcharNativeCompCol &ec = *e_emit->vnative;
        const uint32_t m = static_cast<uint32_t>(rids.size());
        const size_t need = Align256(size_t(m) * sizeof(uint32_t)) +
                            Align256(size_t(m) * sizeof(VNativeRefItem)) + (4ULL << 20);
        if (!sc.Ensure(need)) return 1;
        BumpAlloc ba(sc.d_base(), sc.d_cap());
        uint32_t *d_rids = ba.Alloc<uint32_t>(m);
        VNativeRefItem *d_refs = ba.Alloc<VNativeRefItem>(m);
        if (hipMemcpyAsync(d_rids, rids.data(), size_t(m) * sizeof(uint32_t),
                           hipMemcpyHostToDevice, stream) != hipSuccess) {
            return -1;
        }
        ResolveRowIdsToVNativeRefsKernel<<<(m + 255u) / 256u, 256, 0, stream>>>(
            MakeVNativeDevView(ec), d_rids, m, d_refs);
        std::vector<VNativeRefItem> h_refs(m);
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_refs.data(), d_refs, size_t(m) * sizeof(VNativeRefItem),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return -1;
        }
        std::vector<std::vector<uint8_t>> strs;
        std::vector<uint8_t> nulls;
        if (!FetchVNativeRefsToHost(ec, h_refs, stream, sc.d_base(), sc.d_cap(), strs, nulls)) {
            return -1;
        }
        for (uint32_t i = 0u; i < m; ++i) {
            const uint8_t *p = (!nulls[i] && !strs[i].empty()) ? strs[i].data() : nullptr;
            const uint32_t len = nulls[i] ? 0u : static_cast<uint32_t>(strs[i].size());
            if (str_emit(str_ctx, rids[i], p, len, nulls[i] ? 1 : 0) != 0) return -1;
        }
        return 0;
    };

    // Helper: tie-break & emit gathered candidate row_ids with rank0
    struct GatheredRow {
        uint32_t row_id;
        uint32_t rank0;
    };
    auto finish_gathered_rows = [&](std::vector<GatheredRow> &grows, hipStream_t stream) -> int {
        if (grows.empty()) {
            *out_count = 0u;
            return 0;
        }
        const uint32_t take = std::min<uint32_t>(spec->window, static_cast<uint32_t>(grows.size()));
        if (spec->num_order_keys == 1u) {
            std::partial_sort(grows.begin(), grows.begin() + take, grows.end(),
                              [](const GatheredRow &a, const GatheredRow &b) {
                                  if (a.rank0 != b.rank0) return a.rank0 < b.rank0;
                                  return a.row_id < b.row_id;
                              });
            std::vector<uint32_t> win_rids(take);
            for (uint32_t i = 0u; i < take; ++i) {
                win_rids[i] = grows[i].row_id;
                if (out_row_ids) out_row_ids[i] = grows[i].row_id;
            }
            *out_count = take;
            return emit_by_rowids(win_rids, stream);
        }

        // 2-key tie-break
        std::sort(grows.begin(), grows.end(), [](const GatheredRow &a, const GatheredRow &b) {
            if (a.rank0 != b.rank0) return a.rank0 < b.rank0;
            return a.row_id < b.row_id;
        });
        const uint32_t b_rank = grows[take - 1u].rank0;
        uint32_t eval_n = take;
        while (eval_n < grows.size() && grows[eval_n].rank0 == b_rank) ++eval_n;

        std::vector<uint32_t> eval_rids(eval_n);
        for (uint32_t i = 0u; i < eval_n; ++i) eval_rids[i] = grows[i].row_id;

        const int32_t desc1 = spec->order_desc[1];
        std::vector<uint32_t> idx_arr(eval_n);
        for (uint32_t i = 0u; i < eval_n; ++i) idx_arr[i] = i;

        if (!spec->order_is_str[1]) {
            const size_t need = Align256(size_t(eval_n) * sizeof(uint32_t)) +
                                Align256(size_t(eval_n) * sizeof(int64_t)) +
                                Align256(size_t(eval_n)) + 4096u;
            if (!sc.Ensure(need)) return 1;
            BumpAlloc ba(sc.d_base(), sc.d_cap());
            uint32_t *d_rids = ba.Alloc<uint32_t>(eval_n);
            int64_t *d_vals = ba.Alloc<int64_t>(eval_n);
            uint8_t *d_val = ba.Alloc<uint8_t>(eval_n);
            if (hipMemcpyAsync(d_rids, eval_rids.data(), size_t(eval_n) * sizeof(uint32_t),
                               hipMemcpyHostToDevice, stream) != hipSuccess) {
                return -1;
            }
            GatherFixedValsByRowIdsKernel<<<(eval_n + 255u) / 256u, 256, 0, stream>>>(
                f_ord1->d_data, f_ord1->width, f_ord1->has_null ? f_ord1->d_valid : nullptr, d_rids,
                eval_n, d_vals, d_val);
            std::vector<int64_t> h_vals(eval_n);
            std::vector<uint8_t> h_val(eval_n);
            if (hipGetLastError() != hipSuccess ||
                hipMemcpyAsync(h_vals.data(), d_vals, size_t(eval_n) * sizeof(int64_t),
                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipMemcpyAsync(h_val.data(), d_val, size_t(eval_n), hipMemcpyDeviceToHost,
                               stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                return -1;
            }
            std::partial_sort(idx_arr.begin(), idx_arr.begin() + take, idx_arr.end(),
                              [&](uint32_t ia, uint32_t ib) {
                                  if (grows[ia].rank0 != grows[ib].rank0) {
                                      return grows[ia].rank0 < grows[ib].rank0;
                                  }
                                  if (h_val[ia] != h_val[ib]) return h_val[ia] > h_val[ib];
                                  if (h_val[ia] && h_vals[ia] != h_vals[ib]) {
                                      return desc1 ? (h_vals[ia] > h_vals[ib])
                                                   : (h_vals[ia] < h_vals[ib]);
                                  }
                                  return grows[ia].row_id < grows[ib].row_id;
                              });
        } else {
            const GpuVarcharNativeCompCol &ord1 = *e_ord1->vnative;
            const size_t need = Align256(size_t(eval_n) * sizeof(uint32_t)) +
                                Align256(size_t(eval_n) * sizeof(VNativeRefItem)) + (4ULL << 20);
            if (!sc.Ensure(need)) return 1;
            BumpAlloc ba(sc.d_base(), sc.d_cap());
            uint32_t *d_rids = ba.Alloc<uint32_t>(eval_n);
            VNativeRefItem *d_refs = ba.Alloc<VNativeRefItem>(eval_n);
            if (hipMemcpyAsync(d_rids, eval_rids.data(), size_t(eval_n) * sizeof(uint32_t),
                               hipMemcpyHostToDevice, stream) != hipSuccess) {
                return -1;
            }
            ResolveRowIdsToVNativeRefsKernel<<<(eval_n + 255u) / 256u, 256, 0, stream>>>(
                MakeVNativeDevView(ord1), d_rids, eval_n, d_refs);
            std::vector<VNativeRefItem> h_refs(eval_n);
            if (hipGetLastError() != hipSuccess ||
                hipMemcpyAsync(h_refs.data(), d_refs, size_t(eval_n) * sizeof(VNativeRefItem),
                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                return -1;
            }
            std::vector<std::vector<uint8_t>> k1_strs;
            std::vector<uint8_t> k1_nulls;
            if (!FetchVNativeRefsToHost(ord1, h_refs, stream, sc.d_base(), sc.d_cap(), k1_strs,
                                        k1_nulls)) {
                return -1;
            }
            std::partial_sort(idx_arr.begin(), idx_arr.begin() + take, idx_arr.end(),
                              [&](uint32_t ia, uint32_t ib) {
                                  if (grows[ia].rank0 != grows[ib].rank0) {
                                      return grows[ia].rank0 < grows[ib].rank0;
                                  }
                                  if (k1_nulls[ia] != k1_nulls[ib]) {
                                      return k1_nulls[ia] < k1_nulls[ib];
                                  }
                                  if (!k1_nulls[ia] && k1_strs[ia] != k1_strs[ib]) {
                                      return desc1 ? (k1_strs[ia] > k1_strs[ib])
                                                   : (k1_strs[ia] < k1_strs[ib]);
                                  }
                                  return grows[ia].row_id < grows[ib].row_id;
                              });
        }

        std::vector<uint32_t> win_rids(take);
        for (uint32_t i = 0u; i < take; ++i) {
            win_rids[i] = grows[idx_arr[i]].row_id;
            if (out_row_ids) out_row_ids[i] = win_rids[i];
        }
        *out_count = take;
        return emit_by_rowids(win_rids, stream);
    };

    // ------------------------------------------------------------------------
    // Path A: Unfiltered / self-nonempty string ORDER BY (LocalDict weighted + FsstPrefix64!)
    // ------------------------------------------------------------------------
    if (fast_unfiltered) {
        const uint64_t empty_cnt = (spec->nonempty_str_col_idx == kNoCol) ? ord0.empty_rows : 0ULL;
        const uint64_t null_cnt = (spec->nonempty_str_col_idx == kNoCol) ? ord0.null_rows : 0ULL;

        // Instant O(1) emit when ASC empty strings alone fill window & no row_ids needed!
        if (!desc0 && empty_cnt >= spec->window && spec->num_order_keys == 1u &&
            out_row_ids == nullptr && emit_str_col_idx == spec->order_col_idx[0] &&
            str_emit != nullptr) {
            for (uint32_t i = 0u; i < spec->window; ++i) {
                if (str_emit(str_ctx, 0u, nullptr, 0u, 0) != 0) return -1;
            }
            *out_count = spec->window;
            return 0;
        }

        const uint64_t need_ne =
            (!desc0 && empty_cnt >= spec->window)
                ? 0ULL
                : (!desc0 ? (spec->window - empty_cnt) : static_cast<uint64_t>(spec->window));

        std::vector<VNativeSegTile> dict_tiles, fsst_tiles, flat_tiles;
        BuildSegmentWorkTiles(ord0, kVNativeTileRows, dict_tiles, fsst_tiles, flat_tiles);
        const size_t total_tiles = dict_tiles.size() + fsst_tiles.size() + flat_tiles.size();

        const size_t need = Align256(total_tiles * sizeof(VNativeSegTile)) +
                            Align256(kVNativeMaxCands * sizeof(NativeStrOrdCand)) + (4ULL << 20);
        if (!sc.Ensure(need)) return 1;
        hipStream_t stream = sc.stream();

        std::vector<NativeStrOrdCand> sel_cands;
        std::vector<std::vector<uint8_t>> sel_strs;
        std::vector<uint8_t> sel_nulls;
        std::vector<size_t> ne_order;

        if (need_ne > 0ULL && total_tiles > 0u) {
            BumpAlloc ba(sc.d_base(), sc.d_cap());
            uint64_t *d_hist_rows = ba.Alloc<uint64_t>(256u);
            uint32_t *d_hist_items = ba.Alloc<uint32_t>(256u);
            NativeStrOrdCand *d_cands = ba.Alloc<NativeStrOrdCand>(kVNativeMaxCands);
            uint32_t *d_cand_cnt = ba.Alloc<uint32_t>(1u);
            uint32_t *d_eq_taken = ba.Alloc<uint32_t>(1u);
            VNativeSegTile *d_dict_t =
                !dict_tiles.empty() ? ba.Alloc<VNativeSegTile>(dict_tiles.size()) : nullptr;
            VNativeSegTile *d_fsst_t =
                !fsst_tiles.empty() ? ba.Alloc<VNativeSegTile>(fsst_tiles.size()) : nullptr;
            VNativeSegTile *d_flat_t =
                !flat_tiles.empty() ? ba.Alloc<VNativeSegTile>(flat_tiles.size()) : nullptr;
            if (!d_hist_rows || !d_hist_items || !d_cands || !d_cand_cnt || !d_eq_taken) return 1;

            if (!dict_tiles.empty() &&
                hipMemcpyAsync(d_dict_t, dict_tiles.data(),
                               dict_tiles.size() * sizeof(VNativeSegTile),
                               hipMemcpyHostToDevice, stream) != hipSuccess) {
                return -1;
            }
            if (!fsst_tiles.empty() &&
                hipMemcpyAsync(d_fsst_t, fsst_tiles.data(),
                               fsst_tiles.size() * sizeof(VNativeSegTile),
                               hipMemcpyHostToDevice, stream) != hipSuccess) {
                return -1;
            }
            if (!flat_tiles.empty() &&
                hipMemcpyAsync(d_flat_t, flat_tiles.data(),
                               flat_tiles.size() * sizeof(VNativeSegTile),
                               hipMemcpyHostToDevice, stream) != hipSuccess) {
                return -1;
            }

            if (hipMemsetAsync(d_hist_rows, 0, 256u * sizeof(uint64_t), stream) != hipSuccess ||
                hipMemsetAsync(d_hist_items, 0, 256u * sizeof(uint32_t), stream) != hipSuccess) {
                return -1;
            }
            if (!dict_tiles.empty()) {
                NativeStrOrdByte0HistKernel<TQEX_VNATIVE_SEG_LOCAL_DICT>
                    <<<static_cast<unsigned>(dict_tiles.size()), 256, 0, stream>>>(
                        view0, d_dict_t, desc0, d_hist_rows, d_hist_items);
            }
            if (!fsst_tiles.empty()) {
                NativeStrOrdByte0HistKernel<TQEX_VNATIVE_SEG_FSST>
                    <<<static_cast<unsigned>(fsst_tiles.size()), 256, 0, stream>>>(
                        view0, d_fsst_t, desc0, d_hist_rows, d_hist_items);
            }
            if (!flat_tiles.empty()) {
                NativeStrOrdByte0HistKernel<TQEX_VNATIVE_SEG_UNCOMPRESSED_INBLOCK>
                    <<<static_cast<unsigned>(flat_tiles.size()), 256, 0, stream>>>(
                        view0, d_flat_t, desc0, d_hist_rows, d_hist_items);
            }

            uint64_t *h_hr = reinterpret_cast<uint64_t *>(sc.h_meta());
            uint32_t *h_hi = reinterpret_cast<uint32_t *>(sc.h_meta() + 4096u);
            if (hipGetLastError() != hipSuccess ||
                hipMemcpyAsync(h_hr, d_hist_rows, 256u * sizeof(uint64_t), hipMemcpyDeviceToHost,
                               stream) != hipSuccess ||
                hipMemcpyAsync(h_hi, d_hist_items, 256u * sizeof(uint32_t), hipMemcpyDeviceToHost,
                               stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                return -1;
            }

            uint64_t before_r = 0ULL, before_i = 0ULL;
            uint64_t cum_r = 0ULL, cum_i = 0ULL;
            uint32_t chosen_bin = 255u;
            for (uint32_t b = 0u; b < 256u; ++b) {
                cum_r += h_hr[b];
                cum_i += static_cast<uint64_t>(h_hi[b]);
                if (cum_r >= need_ne) {
                    chosen_bin = b;
                    break;
                }
                before_r = cum_r;
                before_i = cum_i;
            }

            if (cum_i > 0ULL) {
                uint64_t collect_hi =
                    (static_cast<uint64_t>(chosen_bin) << 56u) | 0x00FFFFFFFFFFFFFFULL;
                uint32_t eq_cap = 0xFFFFFFFFu;

                if (cum_i > kVNativeMaxCands) {
                    // Narrow inside chosen_bin via 256-bin radix passes on 8-byte prefix!
                    uint64_t lo = static_cast<uint64_t>(chosen_bin) << 56u;
                    uint64_t hi = collect_hi;
                    uint64_t cur_br = before_r;
                    uint64_t cur_bi = before_i;

                    while (lo < hi) {
                        const uint64_t diff = lo ^ hi;
                        const int msb = 63 - __builtin_clzll(diff);
                        const uint32_t shift = (msb >= 7) ? static_cast<uint32_t>(msb - 7) : 0u;
                        const uint64_t base_hi = lo >> shift;

                        if (hipMemsetAsync(d_hist_rows, 0, 256u * sizeof(uint64_t), stream) !=
                                hipSuccess ||
                            hipMemsetAsync(d_hist_items, 0, 256u * sizeof(uint32_t), stream) !=
                                hipSuccess) {
                            return -1;
                        }
                        if (!dict_tiles.empty()) {
                            NativeStrOrdHistPfxKernel<TQEX_VNATIVE_SEG_LOCAL_DICT>
                                <<<static_cast<unsigned>(dict_tiles.size()), 256, 0, stream>>>(
                                    view0, d_dict_t, desc0, chosen_bin, lo, hi, shift, base_hi,
                                    d_hist_rows, d_hist_items);
                        }
                        if (!fsst_tiles.empty()) {
                            NativeStrOrdHistPfxKernel<TQEX_VNATIVE_SEG_FSST>
                                <<<static_cast<unsigned>(fsst_tiles.size()), 256, 0, stream>>>(
                                    view0, d_fsst_t, desc0, chosen_bin, lo, hi, shift, base_hi,
                                    d_hist_rows, d_hist_items);
                        }
                        if (!flat_tiles.empty()) {
                            NativeStrOrdHistPfxKernel<TQEX_VNATIVE_SEG_UNCOMPRESSED_INBLOCK>
                                <<<static_cast<unsigned>(flat_tiles.size()), 256, 0, stream>>>(
                                    view0, d_flat_t, desc0, chosen_bin, lo, hi, shift, base_hi,
                                    d_hist_rows, d_hist_items);
                        }
                        if (hipGetLastError() != hipSuccess ||
                            hipMemcpyAsync(h_hr, d_hist_rows, 256u * sizeof(uint64_t),
                                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
                            hipMemcpyAsync(h_hi, d_hist_items, 256u * sizeof(uint32_t),
                                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
                            hipStreamSynchronize(stream) != hipSuccess) {
                            return -1;
                        }

                        uint64_t cr = cur_br;
                        uint64_t ci = cur_bi;
                        uint32_t cbin = 255u;
                        for (uint32_t b = 0u; b < 256u; ++b) {
                            cr += h_hr[b];
                            ci += static_cast<uint64_t>(h_hi[b]);
                            if (cr >= need_ne) {
                                cbin = b;
                                break;
                            }
                            cur_br = cr;
                            cur_bi = ci;
                        }
                        const uint64_t pfx_b = (base_hi + static_cast<uint64_t>(cbin)) << shift;
                        const uint64_t mlo = (shift == 0u) ? 0ULL : ((1ULL << shift) - 1ULL);
                        const uint64_t bend = pfx_b | mlo;
                        const uint64_t nlo = (pfx_b > lo) ? pfx_b : lo;
                        const uint64_t nhi = (bend < hi) ? bend : hi;
                        if (ci <= kVNativeMaxCands) {
                            collect_hi = nhi;
                            break;
                        }
                        lo = nlo;
                        hi = nhi;
                        collect_hi = hi;
                    }
                    if (lo == hi) {
                        // > kVNativeMaxCands items share identical 8-byte prefix: fail closed
                        // so we never drop a lexicographically smaller suffix.
                        return 1;
                    }
                }

                if (hipMemsetAsync(d_cand_cnt, 0, sizeof(uint32_t), stream) != hipSuccess ||
                    hipMemsetAsync(d_eq_taken, 0, sizeof(uint32_t), stream) != hipSuccess) {
                    return -1;
                }
                if (!dict_tiles.empty()) {
                    NativeStrOrdCollectPfxKernel<TQEX_VNATIVE_SEG_LOCAL_DICT>
                        <<<static_cast<unsigned>(dict_tiles.size()), 256, 0, stream>>>(
                            view0, d_dict_t, desc0, chosen_bin, collect_hi, eq_cap, d_cands,
                            d_cand_cnt, d_eq_taken);
                }
                if (!fsst_tiles.empty()) {
                    NativeStrOrdCollectPfxKernel<TQEX_VNATIVE_SEG_FSST>
                        <<<static_cast<unsigned>(fsst_tiles.size()), 256, 0, stream>>>(
                            view0, d_fsst_t, desc0, chosen_bin, collect_hi, eq_cap, d_cands,
                            d_cand_cnt, d_eq_taken);
                }
                if (!flat_tiles.empty()) {
                    NativeStrOrdCollectPfxKernel<TQEX_VNATIVE_SEG_UNCOMPRESSED_INBLOCK>
                        <<<static_cast<unsigned>(flat_tiles.size()), 256, 0, stream>>>(
                            view0, d_flat_t, desc0, chosen_bin, collect_hi, eq_cap, d_cands,
                            d_cand_cnt, d_eq_taken);
                }

                uint32_t scnt = 0u;
                if (hipGetLastError() != hipSuccess ||
                    hipMemcpyAsync(&scnt, d_cand_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost,
                                   stream) != hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess) {
                    return -1;
                }
                if (scnt > kVNativeMaxCands) return 1;
                if (scnt > 0u) {
                    sel_cands.resize(scnt);
                    if (hipMemcpyAsync(sel_cands.data(), d_cands,
                                       size_t(scnt) * sizeof(NativeStrOrdCand),
                                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
                        hipStreamSynchronize(stream) != hipSuccess) {
                        return -1;
                    }
                    std::sort(sel_cands.begin(), sel_cands.end(),
                              [](const NativeStrOrdCand &a, const NativeStrOrdCand &b) {
                                  if (a.pfx_ord != b.pfx_ord) return a.pfx_ord < b.pfx_ord;
                                  if (a.seg_idx != b.seg_idx) return a.seg_idx < b.seg_idx;
                                  return a.local_id < b.local_id;
                              });
                    size_t keep_n = 0u;
                    uint64_t acc_r = 0ULL;
                    while (keep_n < sel_cands.size() && acc_r < need_ne) {
                        acc_r += sel_cands[keep_n].weight;
                        ++keep_n;
                    }
                    while (keep_n > 0u && keep_n < sel_cands.size() &&
                           sel_cands[keep_n].pfx_ord == sel_cands[keep_n - 1u].pfx_ord) {
                        ++keep_n;
                    }
                    sel_cands.resize(keep_n);

                    std::vector<VNativeRefItem> refs(keep_n);
                    for (size_t i = 0u; i < keep_n; ++i) {
                        refs[i] = {sel_cands[i].seg_idx, sel_cands[i].local_id};
                    }
                    if (!FetchVNativeRefsToHost(ord0, refs, stream, sc.d_base(), sc.d_cap(), sel_strs,
                                                sel_nulls)) {
                        return -1;
                    }
                    ne_order.resize(keep_n);
                    for (size_t i = 0u; i < keep_n; ++i) ne_order[i] = i;
                    std::sort(ne_order.begin(), ne_order.end(), [&](size_t a, size_t b) {
                        if (sel_strs[a] != sel_strs[b]) {
                            return desc0 ? (sel_strs[a] > sel_strs[b]) : (sel_strs[a] < sel_strs[b]);
                        }
                        if (sel_cands[a].seg_idx != sel_cands[b].seg_idx) {
                            return sel_cands[a].seg_idx < sel_cands[b].seg_idx;
                        }
                        return sel_cands[a].local_id < sel_cands[b].local_id;
                    });
                }
            }
        }

        // Assemble exact ordered winning items (non-empty + empty "" + NULL)
        struct WinItem {
            uint8_t kind; // 0 = non-empty ref, 1 = empty "", 2 = NULL
            uint32_t seg_idx;
            uint32_t local_id;
            uint64_t count;
            const std::vector<uint8_t> *bytes;
        };
        std::vector<WinItem> ordered;
        ordered.reserve(ne_order.size() + 2u);
        if (!desc0 && empty_cnt > 0ULL) ordered.push_back({1u, 0u, 0u, empty_cnt, nullptr});
        for (size_t idx : ne_order) {
            ordered.push_back({0u, sel_cands[idx].seg_idx, sel_cands[idx].local_id,
                               sel_cands[idx].weight, &sel_strs[idx]});
        }
        if (desc0 && empty_cnt > 0ULL) ordered.push_back({1u, 0u, 0u, empty_cnt, nullptr});
        if (null_cnt > 0ULL) ordered.push_back({2u, 0u, 0u, null_cnt, nullptr});

        std::vector<WinItem> win_items;
        uint64_t cov = 0ULL;
        for (const auto &it : ordered) {
            win_items.push_back(it);
            cov += it.count;
            if (cov >= spec->window) break;
        }
        // Include any items equal in string value to the boundary item when 2-key ordering is active!
        if (spec->num_order_keys == 2u && !win_items.empty()) {
            const auto &last = win_items.back();
            for (size_t i = win_items.size(); i < ordered.size(); ++i) {
                const auto &nx = ordered[i];
                if (nx.kind != last.kind) break;
                if (nx.kind == 0u && (*nx.bytes != *last.bytes)) break;
                win_items.push_back(nx);
            }
        }
        if (win_items.empty()) return 0;
        const uint32_t take = static_cast<uint32_t>(std::min<uint64_t>(spec->window, cov));

        // Ultra-fast 1-key self-emit path (zero row_id scatter!)
        if (spec->num_order_keys == 1u && out_row_ids == nullptr &&
            emit_str_col_idx == spec->order_col_idx[0] && str_emit != nullptr) {
            uint32_t emitted = 0u;
            for (const auto &it : win_items) {
                const uint32_t rep =
                    static_cast<uint32_t>(std::min<uint64_t>(it.count, take - emitted));
                const uint8_t *p =
                    (it.kind == 0u && it.bytes && !it.bytes->empty()) ? it.bytes->data() : nullptr;
                const uint32_t len =
                    (it.kind == 0u && it.bytes) ? static_cast<uint32_t>(it.bytes->size()) : 0u;
                const int32_t is_null = (it.kind == 2u) ? 1 : 0;
                for (uint32_t r = 0u; r < rep; ++r) {
                    if (str_emit(str_ctx, 0u, p, len, is_null) != 0) return -1;
                }
                emitted += rep;
                if (emitted >= take) break;
            }
            *out_count = emitted;
            return 0;
        }

        // Gather exact row_ids for winning items (ranks match exact key0 equality!)
        std::vector<uint32_t> item_rank(win_items.size(), 0u);
        for (size_t i = 1u; i < win_items.size(); ++i) {
            const auto &a = win_items[i - 1u];
            const auto &b = win_items[i];
            const bool same =
                (a.kind == b.kind) && (a.kind != 0u || (*a.bytes == *b.bytes));
            item_rank[i] = same ? item_rank[i - 1u] : (item_rank[i - 1u] + 1u);
        }

        std::vector<GatheredRow> grows;
        std::vector<LocalDictWinTarget> ld_targets;
        bool need_empty_scan = false, need_null_scan = false;
        uint32_t emp_rank = 0u, nul_rank = 0u;
        uint32_t emp_need = 0u, nul_need = 0u;

        uint64_t rem = take;
        for (size_t i = 0u; i < win_items.size(); ++i) {
            const auto &it = win_items[i];
            const bool is_boundary = (spec->num_order_keys == 2u && rem <= it.count);
            const uint32_t need_this =
                is_boundary ? 0xFFFFFFFFu : static_cast<uint32_t>(std::min<uint64_t>(rem, it.count));
            if (it.kind == 1u) {
                need_empty_scan = true;
                emp_rank = item_rank[i];
                emp_need = need_this;
            } else if (it.kind == 2u) {
                need_null_scan = true;
                nul_rank = item_rank[i];
                nul_need = need_this;
            } else {
                const auto &seg = ord0.h_segs[it.seg_idx];
                if (seg.encoding == TQEX_VNATIVE_SEG_LOCAL_DICT) {
                    ld_targets.push_back({it.seg_idx, it.local_id, item_rank[i], need_this});
                } else {
                    grows.push_back(
                        {static_cast<uint32_t>(seg.row_start + it.local_id), item_rank[i]});
                }
            }
            if (rem > it.count) rem -= it.count;
            else rem = 0ULL;
        }

        if (!ld_targets.empty() || need_empty_scan || need_null_scan) {
            std::vector<VNativeSegTile> all_tiles, a_d, a_f, a_fl;
            if (need_empty_scan || need_null_scan) {
                BuildAllRowTiles(ord0, kVNativeTileRows, a_d, a_f, a_fl);
                all_tiles.reserve(a_d.size() + a_f.size() + a_fl.size());
                all_tiles.insert(all_tiles.end(), a_d.begin(), a_d.end());
                all_tiles.insert(all_tiles.end(), a_f.begin(), a_f.end());
                all_tiles.insert(all_tiles.end(), a_fl.begin(), a_fl.end());
            }
            const size_t gneed = Align256(ld_targets.size() * sizeof(LocalDictWinTarget)) +
                                 Align256(all_tiles.size() * sizeof(VNativeSegTile)) +
                                 Align256(kVNativeMaxCands * sizeof(uint32_t)) * 2u + 4096u;
            if (!sc.Ensure(gneed)) return 1;
            BumpAlloc gba(sc.d_base(), sc.d_cap());
            uint32_t *d_out_rids = gba.Alloc<uint32_t>(kVNativeMaxCands);
            uint32_t *d_out_ranks = gba.Alloc<uint32_t>(kVNativeMaxCands);
            uint32_t *d_ocnt = gba.Alloc<uint32_t>(1u);
            uint32_t *d_taken =
                gba.Alloc<uint32_t>(std::max<size_t>(ld_targets.size(), 2u));
            LocalDictWinTarget *d_tgts =
                !ld_targets.empty() ? gba.Alloc<LocalDictWinTarget>(ld_targets.size()) : nullptr;
            VNativeSegTile *d_all_t =
                !all_tiles.empty() ? gba.Alloc<VNativeSegTile>(all_tiles.size()) : nullptr;

            if (hipMemsetAsync(d_ocnt, 0, sizeof(uint32_t), stream) != hipSuccess) return -1;
            if (!ld_targets.empty()) {
                if (hipMemsetAsync(d_taken, 0, ld_targets.size() * sizeof(uint32_t), stream) !=
                        hipSuccess ||
                    hipMemcpyAsync(d_tgts, ld_targets.data(),
                                   ld_targets.size() * sizeof(LocalDictWinTarget),
                                   hipMemcpyHostToDevice, stream) != hipSuccess) {
                    return -1;
                }
                GatherLocalDictWinRowIdsKernel<<<static_cast<unsigned>(ld_targets.size()), 256, 0,
                                                 stream>>>(
                    view0, d_tgts, static_cast<uint32_t>(ld_targets.size()), d_taken, d_out_rids,
                    d_out_ranks, kVNativeMaxCands, d_ocnt);
            }
            if ((need_empty_scan || need_null_scan) && !all_tiles.empty()) {
                if (hipMemcpyAsync(d_all_t, all_tiles.data(),
                                   all_tiles.size() * sizeof(VNativeSegTile),
                                   hipMemcpyHostToDevice, stream) != hipSuccess) {
                    return -1;
                }
                if (need_empty_scan) {
                    if (hipMemsetAsync(d_taken, 0, sizeof(uint32_t), stream) != hipSuccess) {
                        return -1;
                    }
                    GatherEmptyOrNullRowIdsKernel<<<static_cast<unsigned>(all_tiles.size()), 256, 0,
                                                    stream>>>(
                        view0, d_all_t, 0, emp_rank, emp_need, d_taken, d_out_rids, d_out_ranks,
                        kVNativeMaxCands, d_ocnt);
                }
                if (need_null_scan) {
                    if (hipMemsetAsync(d_taken + 1, 0, sizeof(uint32_t), stream) != hipSuccess) {
                        return -1;
                    }
                    GatherEmptyOrNullRowIdsKernel<<<static_cast<unsigned>(all_tiles.size()), 256, 0,
                                                    stream>>>(
                        view0, d_all_t, 1, nul_rank, nul_need, d_taken + 1, d_out_rids, d_out_ranks,
                        kVNativeMaxCands, d_ocnt);
                }
            }
            uint32_t gcnt = 0u;
            if (hipGetLastError() != hipSuccess ||
                hipMemcpyAsync(&gcnt, d_ocnt, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
                    hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                return -1;
            }
            if (gcnt > kVNativeMaxCands) return 1;
            if (gcnt > 0u) {
                std::vector<uint32_t> hrids(gcnt), hranks(gcnt);
                if (hipMemcpyAsync(hrids.data(), d_out_rids, size_t(gcnt) * sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipMemcpyAsync(hranks.data(), d_out_ranks, size_t(gcnt) * sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess) {
                    return -1;
                }
                for (uint32_t i = 0u; i < gcnt; ++i) grows.push_back({hrids[i], hranks[i]});
            }
        }
        return finish_gathered_rows(grows, stream);
    }

    // ------------------------------------------------------------------------
    // Path B: General Filtered String ORDER BY Top-N
    // ------------------------------------------------------------------------
    std::vector<VNativeSegTile> all_tiles, a_d, a_f, a_fl;
    BuildAllRowTiles(ord0, kVNativeTileRows, a_d, a_f, a_fl);
    all_tiles.reserve(a_d.size() + a_f.size() + a_fl.size());
    all_tiles.insert(all_tiles.end(), a_d.begin(), a_d.end());
    all_tiles.insert(all_tiles.end(), a_f.begin(), a_f.end());
    all_tiles.insert(all_tiles.end(), a_fl.begin(), a_fl.end());
    if (all_tiles.empty()) return 0;

    const size_t need = Align256(all_tiles.size() * sizeof(VNativeSegTile)) +
                        Align256(kVNativeMaxCands * sizeof(NativeFilteredRowCand)) + (4ULL << 20);
    if (!sc.Ensure(need)) return 1;
    hipStream_t stream = sc.stream();

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    uint64_t *d_like_mask = ba.Alloc<uint64_t>(256u);
    uint64_t *d_hist256 = ba.Alloc<uint64_t>(256u);
    uint64_t *d_emp_nul = ba.Alloc<uint64_t>(2u);
    NativeFilteredRowCand *d_fcands = ba.Alloc<NativeFilteredRowCand>(kVNativeMaxCands);
    uint32_t *d_fcnt = ba.Alloc<uint32_t>(1u);
    uint32_t *d_eq_taken = ba.Alloc<uint32_t>(1u);
    uint32_t *d_emp_taken = ba.Alloc<uint32_t>(1u);
    uint32_t *d_nul_taken = ba.Alloc<uint32_t>(1u);
    VNativeSegTile *d_all_t = ba.Alloc<VNativeSegTile>(all_tiles.size());
    if (!d_like_mask || !d_hist256 || !d_emp_nul || !d_fcands || !d_fcnt || !d_eq_taken ||
        !d_emp_taken || !d_nul_taken || !d_all_t) {
        return 1;
    }

    NativeTopNFilterDev filt{};
    filt.num_preds = spec->num_preds;
    for (uint32_t p = 0u; p < spec->num_preds; ++p) {
        filt.preds[p].d_data = f_pred[p]->d_data;
        filt.preds[p].d_valid = f_pred[p]->has_null ? f_pred[p]->d_valid : nullptr;
        filt.preds[p].width = f_pred[p]->width;
        filt.preds[p].op = spec->preds[p].op;
        filt.preds[p].in_count = spec->preds[p].in_count;
        for (int k = 0; k < 8; ++k) filt.preds[p].vals[k] = spec->preds[p].vals[k];
    }
    if (e_ne) {
        filt.has_ne = 1;
        filt.ne_same_as_ord = (spec->nonempty_str_col_idx == spec->order_col_idx[0]) ? 1 : 0;
        filt.ne_col = MakeVNativeDevView(*e_ne->vnative);
    }
    if (e_like) {
        filt.has_like = 1;
        filt.like_negate = spec->like_negate ? 1 : 0;
        filt.like_pat_len = static_cast<int32_t>(spec->like_len);
        filt.like_col = MakeVNativeDevView(*e_like->vnative);
        filt.like_char_mask = d_like_mask;
        uint64_t *h_lm = reinterpret_cast<uint64_t *>(sc.h_meta());
        BuildShiftAndMask64(spec->like_lit, spec->like_len, false, h_lm);
        if (hipMemcpyAsync(d_like_mask, h_lm, 256u * sizeof(uint64_t), hipMemcpyHostToDevice,
                           stream) != hipSuccess) {
            return -1;
        }
    }

    if (hipMemcpyAsync(d_all_t, all_tiles.data(), all_tiles.size() * sizeof(VNativeSegTile),
                       hipMemcpyHostToDevice, stream) != hipSuccess ||
        hipMemsetAsync(d_hist256, 0, 256u * sizeof(uint64_t), stream) != hipSuccess ||
        hipMemsetAsync(d_emp_nul, 0, 2u * sizeof(uint64_t), stream) != hipSuccess) {
        return -1;
    }

    const unsigned ablks = static_cast<unsigned>(all_tiles.size());
    NativeFilteredStrOrdHistKernel<<<ablks, 256, 0, stream>>>(
        view0, d_all_t, filt, desc0, 0, 0u, 0ULL, UINT64_MAX, 0u, 0ULL, d_hist256, d_emp_nul);

    uint64_t *h_hist = reinterpret_cast<uint64_t *>(sc.h_meta() + 2048u);
    uint64_t *h_en = reinterpret_cast<uint64_t *>(sc.h_meta() + 4096u);
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_hist, d_hist256, 256u * sizeof(uint64_t), hipMemcpyDeviceToHost, stream) !=
            hipSuccess ||
        hipMemcpyAsync(h_en, d_emp_nul, 2u * sizeof(uint64_t), hipMemcpyDeviceToHost, stream) !=
            hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return -1;
    }

    const uint64_t f_emp = h_en[0];
    const uint64_t f_nul = h_en[1];
    uint64_t total_ne = 0ULL;
    for (uint32_t b = 0u; b < 256u; ++b) total_ne += h_hist[b];
    if (total_ne + f_emp + f_nul == 0ULL) return 0;

    const uint64_t need_ne =
        (!desc0 && f_emp >= spec->window)
            ? 0ULL
            : (!desc0 ? (spec->window - f_emp) : static_cast<uint64_t>(spec->window));

    uint64_t collect_hi = 0ULL;
    uint32_t ne_eq_cap = 0xFFFFFFFFu;
    if (need_ne > 0ULL && total_ne > 0ULL) {
        uint64_t before = 0ULL, cum = 0ULL;
        uint32_t chosen_bin = 255u;
        for (uint32_t b = 0u; b < 256u; ++b) {
            cum += h_hist[b];
            if (cum >= need_ne) {
                chosen_bin = b;
                break;
            }
            before = cum;
        }
        collect_hi = (static_cast<uint64_t>(chosen_bin) << 56u) | 0x00FFFFFFFFFFFFFFULL;
        if (cum > kVNativeMaxCands) {
            uint64_t lo = static_cast<uint64_t>(chosen_bin) << 56u;
            uint64_t hi = collect_hi;
            uint64_t cur_b = before;
            while (lo < hi) {
                const uint64_t diff = lo ^ hi;
                const int msb = 63 - __builtin_clzll(diff);
                const uint32_t shift = (msb >= 7) ? static_cast<uint32_t>(msb - 7) : 0u;
                const uint64_t base_hi = lo >> shift;
                if (hipMemsetAsync(d_hist256, 0, 256u * sizeof(uint64_t), stream) != hipSuccess) {
                    return -1;
                }
                NativeFilteredStrOrdHistKernel<<<ablks, 256, 0, stream>>>(
                    view0, d_all_t, filt, desc0, 1, chosen_bin, lo, hi, shift, base_hi, d_hist256,
                    nullptr);
                if (hipGetLastError() != hipSuccess ||
                    hipMemcpyAsync(h_hist, d_hist256, 256u * sizeof(uint64_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess) {
                    return -1;
                }
                uint64_t c = cur_b;
                uint32_t cb = 255u;
                for (uint32_t b = 0u; b < 256u; ++b) {
                    c += h_hist[b];
                    if (c >= need_ne) {
                        cb = b;
                        break;
                    }
                    cur_b = c;
                }
                const uint64_t pfx_b = (base_hi + static_cast<uint64_t>(cb)) << shift;
                const uint64_t mlo = (shift == 0u) ? 0ULL : ((1ULL << shift) - 1ULL);
                const uint64_t bend = pfx_b | mlo;
                const uint64_t nlo = (pfx_b > lo) ? pfx_b : lo;
                const uint64_t nhi = (bend < hi) ? bend : hi;
                if (c <= kVNativeMaxCands) {
                    collect_hi = nhi;
                    break;
                }
                lo = nlo;
                hi = nhi;
                collect_hi = hi;
            }
            if (lo == hi) return 1;
        }
    }

    uint32_t emp_cap = 0u;
    uint32_t nul_cap = 0u;
    if (!desc0) {
        if (f_emp > 0ULL) {
            emp_cap = (spec->num_order_keys == 2u && f_emp >= spec->window)
                          ? 0xFFFFFFFFu
                          : static_cast<uint32_t>(std::min<uint64_t>(f_emp, spec->window));
        }
    } else {
        if (total_ne < spec->window && f_emp > 0ULL) {
            const uint64_t rem_e = spec->window - total_ne;
            emp_cap = (spec->num_order_keys == 2u && f_emp >= rem_e)
                          ? 0xFFFFFFFFu
                          : static_cast<uint32_t>(std::min<uint64_t>(f_emp, rem_e));
        }
    }
    if (total_ne + f_emp < spec->window && f_nul > 0ULL) {
        const uint64_t rem_n = spec->window - (total_ne + f_emp);
        nul_cap = (spec->num_order_keys == 2u && f_nul >= rem_n)
                      ? 0xFFFFFFFFu
                      : static_cast<uint32_t>(std::min<uint64_t>(f_nul, rem_n));
    }

    if (hipMemsetAsync(d_fcnt, 0, sizeof(uint32_t), stream) != hipSuccess ||
        hipMemsetAsync(d_eq_taken, 0, sizeof(uint32_t), stream) != hipSuccess ||
        hipMemsetAsync(d_emp_taken, 0, sizeof(uint32_t), stream) != hipSuccess ||
        hipMemsetAsync(d_nul_taken, 0, sizeof(uint32_t), stream) != hipSuccess) {
        return -1;
    }
    const int collect_ne = (need_ne > 0ULL && total_ne > 0ULL) ? 1 : 0;
    NativeFilteredStrOrdCollectKernel<<<ablks, 256, 0, stream>>>(
        view0, d_all_t, filt, desc0, collect_ne, collect_ne ? collect_hi : 0ULL,
        collect_ne ? ne_eq_cap : 0u, emp_cap, nul_cap, d_fcands, d_fcnt,
        d_eq_taken, d_emp_taken, d_nul_taken);

    uint32_t fcnt = 0u;
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(&fcnt, d_fcnt, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
            hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return -1;
    }
    if (fcnt > kVNativeMaxCands) return 1;
    if (fcnt == 0u) return 0;

    std::vector<NativeFilteredRowCand> fcands(fcnt);
    if (hipMemcpyAsync(fcands.data(), d_fcands, size_t(fcnt) * sizeof(NativeFilteredRowCand),
                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return -1;
    }

    // Fetch exact strings for all non-empty filtered candidates and assign exact rank0.
    std::vector<uint32_t> ne_indices;
    std::vector<VNativeRefItem> ne_refs;
    for (uint32_t i = 0u; i < fcnt; ++i) {
        if (fcands[i].kind == 0u) {
            ne_indices.push_back(i);
            ne_refs.push_back({fcands[i].seg_idx, fcands[i].local_id});
        }
    }
    std::vector<std::vector<uint8_t>> ne_strs;
    std::vector<uint8_t> ne_nulls;
    if (!ne_refs.empty()) {
        if (!FetchVNativeRefsToHost(ord0, ne_refs, stream, sc.d_base(), sc.d_cap(), ne_strs,
                                    ne_nulls)) {
            return -1;
        }
    }

    std::vector<uint32_t> ne_pos_map(fcnt, UINT32_MAX);
    for (size_t k = 0u; k < ne_indices.size(); ++k) {
        ne_pos_map[ne_indices[k]] = static_cast<uint32_t>(k);
    }

    auto kind_order = [desc0](uint8_t k) -> int {
        if (k == 2u) return 3; // NULLS LAST
        if (k == 1u) return desc0 ? 2 : 0;
        return 1;
    };
    std::vector<uint32_t> order_idx(fcnt);
    for (uint32_t i = 0u; i < fcnt; ++i) order_idx[i] = i;
    std::sort(order_idx.begin(), order_idx.end(), [&](uint32_t ia, uint32_t ib) {
        const int ka = kind_order(fcands[ia].kind);
        const int kb = kind_order(fcands[ib].kind);
        if (ka != kb) return ka < kb;
        if (fcands[ia].kind == 0u) {
            const auto &sa = ne_strs[ne_pos_map[ia]];
            const auto &sb = ne_strs[ne_pos_map[ib]];
            if (sa != sb) return desc0 ? (sa > sb) : (sa < sb);
        }
        return fcands[ia].row_id < fcands[ib].row_id;
    });

    std::vector<GatheredRow> grows(fcnt);
    uint32_t cur_rank = 0u;
    for (uint32_t i = 0u; i < fcnt; ++i) {
        if (i > 0u) {
            const uint32_t pa = order_idx[i - 1u];
            const uint32_t pb = order_idx[i];
            const bool same =
                (fcands[pa].kind == fcands[pb].kind) &&
                (fcands[pa].kind != 0u || ne_strs[ne_pos_map[pa]] == ne_strs[ne_pos_map[pb]]);
            if (!same) ++cur_rank;
        }
        grows[i] = {fcands[order_idx[i]].row_id, cur_rank};
    }
    return finish_gathered_rows(grows, stream);
}

} // namespace tqex_gpu_store_internal

namespace tqex_gpu_store_internal {
namespace {
__global__ void WarmupVarcharNativeNoopKernel() {}
} // namespace
void WarmupVarcharNativeModule(hipStream_t stream) {
    WarmupVarcharNativeNoopKernel<<<1, 1, 0, stream>>>();
    (void)hipGetLastError();
}
} // namespace tqex_gpu_store_internal
