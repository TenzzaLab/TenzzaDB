// SPDX-License-Identifier: Apache-2.0
// Native compressed VARCHAR column store upload engine (DuckDB segments -> TENZZA_COL_VARCHAR_NATIVE_COMP):
//   - Async PinnedRingPool upload + GPU LocalDict weight histogram & FSST bitpack prefix scan
// Portable NVIDIA CUDA + AMD ROCm HIP (wave32/wave64 safe, zero external framework).
#include "storage/block_fsst_sym_cache.hpp"
#include "storage/varchar_native_internal.hpp"

#if !defined(_WIN32)
#include <dlfcn.h>
#endif

namespace tenzza::storage::internal {
namespace vnative_detail {

const VNativeOptionalDevicePoolOps &GetVNativeOptionalDevicePoolOps() {
    static const VNativeOptionalDevicePoolOps ops = []() -> VNativeOptionalDevicePoolOps {
        VNativeOptionalDevicePoolOps res{};
#if !defined(_WIN32)
        auto resolve = [](const char *sym_name) -> void * {
            void *sym = dlsym(RTLD_DEFAULT, sym_name);
            if (!sym) {
                Dl_info info{};
                if (dladdr(reinterpret_cast<const void *>(&GetVNativeOptionalDevicePoolOps), &info) !=
                        0 &&
                    info.dli_fname != nullptr) {
                    if (void *self_h = dlopen(info.dli_fname, RTLD_NOLOAD | RTLD_LAZY)) {
                        sym = dlsym(self_h, sym_name);
                        dlclose(self_h);
                    }
                }
            }
            return sym;
        };
        void *sa = resolve("tenzza_device_alloc");
        void *sf = resolve("tenzza_device_free");
        if (sa && sf) {
            std::memcpy(&res.alloc_fn, &sa, sizeof(res.alloc_fn));
            std::memcpy(&res.free_fn, &sf, sizeof(res.free_fn));
        }
#endif
        return res;
    }();
    return ops;
}

StagingCopyPool &StagingCopyPool::Instance() {
    static StagingCopyPool *inst = new StagingCopyPool();
    return *inst;
}

} // namespace vnative_detail

namespace {
using namespace vnative_detail;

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
        (seg.valid_kind == TENZZA_VALID_BITMASK) ? (d_valid_bits + (seg.valid_off >> 3u)) : nullptr;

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
        (seg.valid_kind == TENZZA_VALID_BITMASK) ? (d_valid_bits + (seg.valid_off >> 3u)) : nullptr;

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
        (seg.valid_kind == TENZZA_VALID_BITMASK) ? (d_valid_bits + (seg.valid_off >> 3u)) : nullptr;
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
        (seg.valid_kind == TENZZA_VALID_BITMASK) ? (d_valid_bits + (seg.valid_off >> 3u)) : nullptr;

    uint64_t loc_emp = 0ULL;
    uint64_t loc_nul = 0ULL;
    const uint32_t r_end = tile.start + tile.count;
    for (uint32_t r = tile.start + tx; r < r_end; r += 256u) {
        if (!ValidityBitIsValid(seg.valid_kind, vwords, r)) {
            ++loc_nul;
            continue;
        }
        uint32_t len = 0u;
        if (seg.encoding == TENZZA_VNATIVE_SEG_UNCOMPRESSED_INBLOCK) {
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
    __shared__ tenzza::storage::BlockFsstLenCache s_len;
    __shared__ uint64_t s_scan[256];

    const uint32_t tx = threadIdx.x;
    const DictFsstMode1Desc m = descs[blockIdx.x];
    if (m.tmp_sym_id != 0xFFFFFFFFu) {
        s_len.LoadSingleShot(d_tmp_slens, m.tmp_sym_id);
    } else {
        s_len.ZeroSingleShot();
    }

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
                    len = tenzza::tl::FsstMeasureLen(raw_bytes, c_start, c_end - c_start,
                                                     s_len.slen);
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
// Decompresses unique dict entries directly into backwards TENZZA_VNATIVE_SEG_LOCAL_DICT layout.
__global__ void DictFsstDecompressToLocalDictKernel(const VarcharNativeSegDesc *__restrict__ segs,
                                                    const DictFsstMode1Desc *__restrict__ descs,
                                                    const uint8_t *__restrict__ d_raw_bytes,
                                                    const uint32_t *__restrict__ d_raw_ends,
                                                    const uint64_t *__restrict__ d_tmp_syms,
                                                    const uint8_t *__restrict__ d_tmp_slens,
                                                    const uint32_t *__restrict__ d_idx,
                                                    uint8_t *__restrict__ d_bytes,
                                                    uint32_t *__restrict__ d_err) {
    __shared__ tenzza::storage::BlockFsstSymCache s_fsst;

    const uint32_t tx = threadIdx.x;
    const DictFsstMode1Desc m = descs[blockIdx.x];
    const VarcharNativeSegDesc seg = segs[m.seg_idx];
    if (seg.bytes_len == 0u || m.num_entries <= 1u) return;

    if (m.tmp_sym_id != 0xFFFFFFFFu) {
        s_fsst.LoadSingleShot(d_tmp_syms, d_tmp_slens, m.tmp_sym_id);
    } else {
        s_fsst.ZeroSingleShot();
    }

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
        const uint32_t wrote = tenzza::tl::FsstDecompressTo(
            raw_bytes, c_start, c_end - c_start, s_fsst.sym, s_fsst.slen, dst_bytes,
            seg.bytes_len - exp_end);
        if (wrote != exp_len) {
            atomicOr(d_err, 16u);
        }
    }
}

// Reverses forward plain dictionary entries (COMPRESSION_DICT_FSST mode 0) into backwards
// TENZZA_VNATIVE_SEG_LOCAL_DICT layout (d_bytes + seg.bytes_off + (seg.bytes_len - idx[i])).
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
        (seg.valid_kind == TENZZA_VALID_BITMASK) ? (d_valid_bits + (seg.valid_off >> 3u)) : nullptr;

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

__global__ void WarmupVarcharNativeUploadNoopKernel() {}

} // namespace

using namespace vnative_detail;

// ============================================================================
// Public Internal API 1: BuildVarcharNativeCompCol & StoreUploadVarcharNativeComp
// ============================================================================
std::shared_ptr<GpuVarcharNativeCompCol> BuildVarcharNativeCompCol(
    const TenzzaVarcharNativeSegInput *segs, uint32_t num_segs,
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
        if (segs[s].encoding == TENZZA_VNATIVE_SEG_DICT_FSST) {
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
        const TenzzaVarcharNativeSegInput &in = segs[s];
        if (in.row_start + static_cast<uint64_t>(in.row_count) > total_rows) return nullptr;
        if (in.encoding < TENZZA_VNATIVE_SEG_LOCAL_DICT ||
            in.encoding > TENZZA_VNATIVE_SEG_DICT_FSST) {
            return nullptr;
        }
        if (in.valid_kind > TENZZA_VALID_BITMASK) return nullptr;
        if (in.valid_kind == TENZZA_VALID_BITMASK) {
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

        if (in.encoding != TENZZA_VNATIVE_SEG_FALLBACK_FLAT) ++comp_segs;

        if (in.valid_kind == TENZZA_VALID_BITMASK && in.valid_bytes > 0u) {
            total_valid = (total_valid + 7u) & ~size_t(7u);
            d.valid_off = static_cast<uint64_t>(total_valid);
            d.valid_bytes = in.valid_bytes;
            total_valid += in.valid_bytes;
        }

        if (in.encoding == TENZZA_VNATIVE_SEG_LOCAL_DICT) {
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
        } else if (in.encoding == TENZZA_VNATIVE_SEG_FSST) {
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
        } else if (in.encoding == TENZZA_VNATIVE_SEG_DICT_FSST) {
            const uint8_t df_mode = in.has_symtable;
            if (df_mode > 2u || in.num_entries == 0u || in.idx_count != in.num_entries ||
                !in.idx_ptr) {
                return nullptr;
            }
            if (in.bytes_len > 0u && !in.bytes_ptr) return nullptr;

            if (df_mode == 0u || df_mode == 1u) {
                // Mode 0 (DICTIONARY) and Mode 1 (DICT_FSST) promote to TENZZA_VNATIVE_SEG_LOCAL_DICT.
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

                d.encoding = TENZZA_VNATIVE_SEG_LOCAL_DICT;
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
                // Mode 2 (FSST_ONLY) promotes to TENZZA_VNATIVE_SEG_FSST.
                if (static_cast<uint64_t>(in.num_entries) !=
                    static_cast<uint64_t>(in.row_count) + 1ULL) {
                    return nullptr;
                }
                const bool has_sym = (in.fsst_sym_table && in.fsst_sym_len &&
                                      in.fsst_sym_utf8_len && in.fsst_sym_has_nl);
                if (in.bytes_len > 0u && !has_sym) return nullptr;

                d.encoding = TENZZA_VNATIVE_SEG_FSST;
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
        } else if (in.encoding == TENZZA_VNATIVE_SEG_UNCOMPRESSED_INBLOCK) {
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

    // Pre-evict strictly with idle pool trim and garbage destroyed outside Store().mu.
    {
        const size_t evict_need =
            col->vram_bytes + b_df_raw_bytes + b_df_raw_ends + b_df_tmp_syms + b_df_tmp_slens;
        EvictStoreForBudgetOutsideLock(evict_need);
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
        tenzza::runtime::fast_pool::kPinnedSlotBytes, std::max<size_t>(65536u, Align256(total_h2d)));
    auto lease = tenzza::runtime::fast_pool::AcquirePinnedSlot(slot_req, /*block_if_busy=*/true);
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
                !(segs[s].encoding == TENZZA_VNATIVE_SEG_DICT_FSST && segs[s].has_symtable == 1u)) {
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
            if (d.encoding == TENZZA_VNATIVE_SEG_FSST) {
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
            if (d.encoding == TENZZA_VNATIVE_SEG_FSST) {
                const uint8_t *src = d.has_symtable ? segs[s].fsst_sym_len : kZeroLen;
                if (!up.Append(src, 256u, size_t(d.fsst_seg_id) * 256u)) return nullptr;
            }
        }
        if (!up.Flush() || !up.BeginTarget(col->d_fsst_utf8_lens)) return nullptr;
        for (uint32_t s = 0u; s < num_segs; ++s) {
            const auto &d = col->h_segs[s];
            if (d.encoding == TENZZA_VNATIVE_SEG_FSST) {
                const uint8_t *src = d.has_symtable ? segs[s].fsst_sym_utf8_len : kZeroLen;
                if (!up.Append(src, 256u, size_t(d.fsst_seg_id) * 256u)) return nullptr;
            }
        }
        if (!up.Flush() || !up.BeginTarget(col->d_fsst_has_nl)) return nullptr;
        for (uint32_t s = 0u; s < num_segs; ++s) {
            const auto &d = col->h_segs[s];
            if (d.encoding == TENZZA_VNATIVE_SEG_FSST) {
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
            if (d.valid_kind == TENZZA_VALID_BITMASK && d.valid_bytes > 0u) {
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
    df_raw_bytes_buf.sync_stream = lease.stream;
    df_raw_ends_buf.sync_stream = lease.stream;
    df_tmp_syms_buf.sync_stream = lease.stream;
    df_tmp_slens_buf.sync_stream = lease.stream;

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
        EvictStoreForBudgetOutsideLock(b_bytes);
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
                (segs[s].encoding == TENZZA_VNATIVE_SEG_DICT_FSST &&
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
    up.MarkStreamSynced();
    lease.Release();
    if (err_val != 0u) return nullptr;

    compressed_segs_out = comp_segs;
    return col;
}

int StoreUploadVarcharNativeComp(TenzzaColKey key, const TenzzaVarcharNativeSegInput *segs,
                                 uint32_t num_segs, uint64_t total_rows, int32_t has_null) {
    if (!segs || num_segs == 0u || total_rows == 0ULL) return -1;
    ColUploadFlightGuard flight(key);
    if (flight.Begin() == UploadClaim::kCoalescedHit) return 0;

    uint64_t comp_segs = 0ULL;
    auto col = BuildVarcharNativeCompCol(segs, num_segs, total_rows, has_null, comp_segs);
    if (!col) return -1;

    auto entry = std::make_shared<GpuColEntry>();
    entry->layout = TENZZA_COL_VARCHAR_NATIVE_COMP;
    entry->vram_bytes = col->vram_bytes;
    entry->vnative = std::move(col);
    TrimIdlePoolsIfStoreWouldEvict(entry->vram_bytes);
    Store().Insert(key, std::move(entry), comp_segs);
    flight.MarkSuccess();
    return 0;
}

void WarmupVarcharNativeUploadModule(hipStream_t stream) {
    WarmupVarcharNativeUploadNoopKernel<<<1, 1, 0, stream>>>();
    (void)hipGetLastError();
}

} // namespace tenzza::storage::internal
