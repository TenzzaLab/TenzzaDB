// SPDX-License-Identifier: Apache-2.0
// Portable in-tree RFC 8878 GPU-parallel Zstandard (Zstd) decompressor.
// Zero external dependencies (no libnvcomp, no libhipcomp, no libzstd on device).
// Portable across NVIDIA CUDA (sm_75-sm_90, warpSize 32) and AMD ROCm HIP (wave32/wave64).
// Uses block-level __syncthreads() only (blockDim.x = 64), zero warp-mask assumptions,
// <= 12 KiB shared memory per block for high CU/SM occupancy, strict fail-closed bounds checks.

#include "runtime/gpu_zstd.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <mutex>

namespace tenzza::runtime::gpu_zstd {
namespace {

constexpr uint32_t kZstdBlockThreads = 64u;
constexpr uint32_t kZstdMagic = 0xFD2FB528u;
constexpr uint32_t kZstdSkipMagicMask = 0xFFFFFFF0u;
constexpr uint32_t kZstdSkipMagicBase = 0x184D2A50u;
constexpr uint32_t kZstdMaxBlockSize = 131072u; // RFC 8878 max block size: 128 KiB
constexpr uint32_t kZstdMaxWindowLog = 27u;     // Up to 128 MiB window (>> 1 MiB / windowLog=20)
constexpr uint32_t kZstdHufMaxBits = 11u;       // RFC 8878 §4.2.1 max Huffman depth
constexpr uint32_t kZstdHufTableSize = 1u << kZstdHufMaxBits; // 2048 entries (4 KiB LDS)
constexpr uint32_t kZstdCoopThreshold = 192u;

constexpr uint32_t kZCmdDone = 0u;
constexpr uint32_t kZCmdCopy = 1u;
constexpr uint32_t kZCmdFill = 2u;
constexpr uint32_t kZCmdHufDecode = 3u;

constexpr uint32_t kZStateFrameHeader = 0u;
constexpr uint32_t kZStateBlockHeader = 1u;
constexpr uint32_t kZStateSeqHeader = 2u;
constexpr uint32_t kZStateSeqExec = 3u;
constexpr uint32_t kZStateFrameEnd = 4u;

constexpr uint32_t kScratchPoolSlots = 2u;

inline size_t AlignUp64Host(size_t n) { return (n + 63u) & ~static_cast<size_t>(63u); }

// ============================================================================
// RFC 8878 Constant Lookup Tables (Device Constant Memory)
// ============================================================================

__constant__ uint8_t kLlBits[36] = {
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    1, 1, 1, 1, 2, 2, 3, 3, 4, 6, 7, 8, 9, 10, 11, 12,
    13, 14, 15, 16
};

__constant__ uint32_t kLlBase[36] = {
    0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u, 11u, 12u, 13u, 14u, 15u,
    16u, 18u, 20u, 22u, 24u, 28u, 32u, 40u, 48u, 64u, 128u, 256u, 512u, 1024u, 2048u, 4096u,
    8192u, 16384u, 32768u, 65536u
};

__constant__ uint8_t kMlBits[53] = {
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    1, 1, 1, 1, 2, 2, 3, 3, 4, 4, 5, 7, 8, 9, 10, 11,
    12, 13, 14, 15, 16
};

__constant__ uint32_t kMlBase[53] = {
    3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u, 11u, 12u, 13u, 14u, 15u, 16u, 17u, 18u,
    19u, 20u, 21u, 22u, 23u, 24u, 25u, 26u, 27u, 28u, 29u, 30u, 31u, 32u, 33u, 34u,
    35u, 37u, 39u, 41u, 43u, 47u, 51u, 59u, 67u, 83u, 99u, 131u, 259u, 515u, 1027u, 2051u,
    4099u, 8195u, 16387u, 32771u, 65539u
};

// RFC 8878 §3.1.1.3.2.2.1 (accuracy log 6 -> 64 states)
__constant__ int16_t kLlDefaultNorm[36] = {
    4, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 2, 1, 1, 1, 1, 1,
    -1, -1, -1, -1
};

// RFC 8878 §3.1.1.3.2.2.2 (accuracy log 6 -> 64 states)
__constant__ int16_t kMlDefaultNorm[53] = {
    1, 4, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    -1, -1, -1, -1, -1, -1, -1
};

// RFC 8878 §3.1.1.3.2.2.3 (accuracy log 5 -> 32 states)
__constant__ int16_t kOfDefaultNorm[29] = {
    1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1,
    -1, -1, -1, -1, -1
};

// ============================================================================
// Device Data Structures (<= 11 KiB per block in shared memory)
// ============================================================================

struct alignas(4) FseEntry {
    uint16_t new_state_base;
    uint8_t symbol;
    uint8_t num_bits;
};

static_assert(sizeof(FseEntry) == 4u, "FseEntry must be 4 bytes");

struct HufStreamDesc {
    const uint8_t *src;
    uint8_t *dst;
    uint32_t src_len;
    uint32_t out_len;
};

struct SharedZstdState {
    uint16_t huf_table[kZstdHufTableSize]; // 4096 B
    FseEntry ll_table[512];                // 2048 B (max log 9)
    FseEntry of_table[256];                // 1024 B (max log 8)
    FseEntry ml_table[512];                // 2048 B (max log 9)
    union {
        FseEntry wt_table[64];             //  256 B (max log 6)
        struct {
            uint32_t rank_count[16];       //   64 B
            uint32_t rank_idx[16];         //   64 B
        } rank;
    } huf_tmp;
    uint8_t weights[256];                  //  256 B
    int16_t norm[64];                      //  128 B
    uint16_t sym_next[64];                 //  128 B
    HufStreamDesc huf_streams[4];          //   96 B
    int32_t huf_err[4];                    //   16 B
    const uint8_t *cmd_src;
    uint8_t *cmd_dst;
    uint32_t cmd;
    uint32_t cmd_len;
    uint32_t huf_max_bits;
    uint32_t huf_nstreams;
    uint8_t cmd_fill;
};

static_assert(sizeof(SharedZstdState) <= 12288u,
              "SharedZstdState must stay well below 24 KiB LDS budget");

// ============================================================================
// Device Little-Endian & Bitstream Helpers
// ============================================================================

__device__ __forceinline__ uint16_t DevReadU16Le(const uint8_t *p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8u);
}

__device__ __forceinline__ uint32_t DevReadU24Le(const uint8_t *p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u);
}

__device__ __forceinline__ uint32_t DevReadU32Le(const uint8_t *p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) | (static_cast<uint32_t>(p[3]) << 24u);
}

__device__ __forceinline__ uint64_t DevReadU64Le(const uint8_t *p) {
    return static_cast<uint64_t>(DevReadU32Le(p)) |
           (static_cast<uint64_t>(DevReadU32Le(p + 4u)) << 32u);
}

__device__ __forceinline__ uint32_t DevHighBit32(uint32_t v) {
    return 31u - static_cast<uint32_t>(__clz(v));
}

__device__ __forceinline__ void RecordZstdPageResult(uint32_t page_idx, int32_t status,
                                                     uint32_t actual_bytes, uint32_t *out_actual,
                                                     int32_t *out_status, int32_t *d_global_err) {
    out_actual[page_idx] = (status == TENZZA_CODEC_OK) ? actual_bytes : 0u;
    out_status[page_idx] = status;
    if (status != TENZZA_CODEC_OK) {
        (void)atomicCAS(d_global_err, 0, status);
    }
}

// LSB-first forward bitstream reader for FSE NCount table headers (RFC 8878 §4.1.1).
struct FwdBitReader {
    const uint8_t *src;
    uint32_t len;
    uint32_t byte_pos;
    uint64_t buf;
    uint32_t avail;
    uint64_t bits_consumed;

    __device__ __forceinline__ void Init(const uint8_t *p, uint32_t n) {
        src = p;
        len = n;
        byte_pos = 0u;
        buf = 0ULL;
        avail = 0u;
        bits_consumed = 0ULL;
        Refill();
    }

    __device__ __forceinline__ void Refill() {
        while (avail <= 56u && byte_pos < len) {
            buf |= static_cast<uint64_t>(src[byte_pos++]) << avail;
            avail += 8u;
        }
    }

    __device__ __forceinline__ uint32_t Peek(uint32_t n) {
        if (avail < n) {
            Refill();
        }
        return static_cast<uint32_t>(buf & ((1ULL << n) - 1ULL));
    }

    __device__ __forceinline__ void Consume(uint32_t n) {
        buf >>= n;
        avail = (avail >= n) ? (avail - n) : 0u;
        bits_consumed += static_cast<uint64_t>(n);
    }
};

// MSB-aligned reverse bitstream reader for RFC 8878 Huffman & FSE streams.
// Invariant: top `avail` bits of `buf` hold the next unread bits MSB-first;
// lower `64 - avail` bits are always 0. Once Init() aligns `(base + byte_pos)` to
// a 4-byte boundary, all 32-bit refills use single aligned loads.
struct RevBitReader {
    const uint8_t *base;
    uint32_t byte_pos;
    uint64_t buf;
    uint32_t avail;
    uint64_t bits_remaining;

    __device__ __forceinline__ bool Init(const uint8_t *p, uint32_t n) {
        if (n == 0u || p == nullptr) {
            return false;
        }
        const uint8_t last = p[n - 1u];
        if (last == 0u) {
            return false;
        }
        const uint32_t hb = DevHighBit32(static_cast<uint32_t>(last)); // 0..7
        const uint64_t top = static_cast<uint64_t>(last & ((1u << hb) - 1u));
        base = p;
        byte_pos = n - 1u;
        buf = (hb > 0u) ? (top << (64u - hb)) : 0ULL;
        avail = hb;
        bits_remaining = static_cast<uint64_t>(byte_pos) * 8ULL + static_cast<uint64_t>(hb);

        // Align `(base + byte_pos)` to 4-byte boundary so future 32-bit loads are aligned.
        while (avail <= 56u && byte_pos > 0u &&
               ((reinterpret_cast<uintptr_t>(base + byte_pos) & 3u) != 0u)) {
            --byte_pos;
            buf |= static_cast<uint64_t>(base[byte_pos]) << (56u - avail);
            avail += 8u;
        }
        Refill();
        return true;
    }

    __device__ __forceinline__ void Refill() {
        if (avail <= 32u) {
            if (byte_pos >= 4u) {
                byte_pos -= 4u;
                const uint32_t w = *reinterpret_cast<const uint32_t *>(base + byte_pos);
                buf |= static_cast<uint64_t>(w) << (32u - avail);
                avail += 32u;
                if (avail <= 32u && byte_pos >= 4u) {
                    byte_pos -= 4u;
                    const uint32_t w2 = *reinterpret_cast<const uint32_t *>(base + byte_pos);
                    buf |= static_cast<uint64_t>(w2) << (32u - avail);
                    avail += 32u;
                }
            }
            if (byte_pos < 4u) {
                while (avail <= 56u && byte_pos > 0u) {
                    --byte_pos;
                    buf |= static_cast<uint64_t>(base[byte_pos]) << (56u - avail);
                    avail += 8u;
                }
            }
        }
    }

    __device__ __forceinline__ bool ReadBits(uint32_t n, uint32_t &out) {
        if (n == 0u) {
            out = 0u;
            return true;
        }
        if (avail < n) {
            Refill();
        }
        if (static_cast<uint64_t>(n) > bits_remaining) {
            return false;
        }
        out = static_cast<uint32_t>(buf >> (64u - n));
        buf <<= n;
        avail -= n;
        bits_remaining -= static_cast<uint64_t>(n);
        return true;
    }
};

// ============================================================================
// RFC 8878 §4.1 FSE Table Decoding & Construction
// ============================================================================

__device__ bool ReadFseNCount(const uint8_t *src, uint32_t src_len, uint32_t max_sym,
                              uint32_t max_table_log, int16_t *norm, uint32_t &out_table_log,
                              uint32_t &out_consumed) {
    if (src_len < 2u || max_sym >= 64u) {
        return false;
    }
    FwdBitReader br;
    br.Init(src, src_len);

    const uint32_t tlog = br.Peek(4u) + 5u;
    br.Consume(4u);
    if (tlog > max_table_log) {
        return false;
    }

    int32_t remaining = static_cast<int32_t>(1u << tlog) + 1;
    int32_t threshold = static_cast<int32_t>(1u << tlog);
    uint32_t nb_bits = tlog + 1u;
    uint32_t sym = 0u;
    bool prev_is_zero = false;

    for (uint32_t i = 0u; i <= max_sym; ++i) {
        norm[i] = 0;
    }

    while (remaining > 1 && sym <= max_sym) {
        if (prev_is_zero) {
            uint32_t rep = 0u;
            do {
                rep = br.Peek(2u);
                br.Consume(2u);
                sym += rep;
                if (br.bits_consumed > static_cast<uint64_t>(src_len) * 8ULL) {
                    return false;
                }
                if (sym > max_sym + 1u) {
                    return false;
                }
            } while (rep == 3u);
            if (sym > max_sym) {
                return false;
            }
        }

        const uint32_t max_val = static_cast<uint32_t>(2 * threshold - 1 - remaining);
        uint32_t count = br.Peek(nb_bits - 1u);
        if (count < max_val) {
            br.Consume(nb_bits - 1u);
        } else {
            count = br.Peek(nb_bits);
            if (count >= static_cast<uint32_t>(threshold)) {
                count -= max_val;
            }
            br.Consume(nb_bits);
        }

        if (br.bits_consumed > static_cast<uint64_t>(src_len) * 8ULL) {
            return false;
        }

        const int32_t prob = static_cast<int32_t>(count) - 1;
        const int32_t abs_prob = (prob < 0) ? 1 : prob;
        if (abs_prob > remaining - 1) {
            return false;
        }
        remaining -= abs_prob;
        norm[sym++] = static_cast<int16_t>(prob);
        prev_is_zero = (prob == 0);

        while (remaining < threshold) {
            --nb_bits;
            threshold >>= 1;
        }
    }

    if (remaining != 1) {
        return false;
    }
    const uint64_t bytes_used = (br.bits_consumed + 7ULL) >> 3u;
    if (bytes_used > static_cast<uint64_t>(src_len)) {
        return false;
    }
    out_table_log = tlog;
    out_consumed = static_cast<uint32_t>(bytes_used);
    return true;
}

__device__ bool BuildFseTable(const int16_t *norm, uint32_t max_sym, uint32_t table_log,
                              uint16_t *sym_next, FseEntry *table) {
    const uint32_t table_size = 1u << table_log;
    const uint32_t table_mask = table_size - 1u;
    const uint32_t step = (table_size >> 1u) + (table_size >> 3u) + 3u;
    int32_t high_threshold = static_cast<int32_t>(table_size) - 1;

    uint32_t total_prob = 0u;
    for (uint32_t s = 0u; s <= max_sym; ++s) {
        const int16_t p = norm[s];
        if (p == -1) {
            if (high_threshold < 0) {
                return false;
            }
            table[high_threshold].symbol = static_cast<uint8_t>(s);
            --high_threshold;
            sym_next[s] = 1u;
            total_prob += 1u;
        } else if (p > 0) {
            sym_next[s] = static_cast<uint16_t>(p);
            total_prob += static_cast<uint32_t>(p);
        } else {
            sym_next[s] = 0u;
        }
    }
    if (total_prob != table_size) {
        return false;
    }

    uint32_t pos = 0u;
    for (uint32_t s = 0u; s <= max_sym; ++s) {
        const int32_t cnt = static_cast<int32_t>(norm[s]);
        for (int32_t i = 0; i < cnt; ++i) {
            table[pos].symbol = static_cast<uint8_t>(s);
            pos = (pos + step) & table_mask;
            while (static_cast<int32_t>(pos) > high_threshold) {
                pos = (pos + step) & table_mask;
            }
        }
    }
    if (pos != 0u) {
        return false;
    }

    for (uint32_t u = 0u; u < table_size; ++u) {
        const uint8_t sym = table[u].symbol;
        const uint32_t next_state = static_cast<uint32_t>(sym_next[sym]++);
        const uint32_t hb = DevHighBit32(next_state);
        const uint32_t nb = table_log - hb;
        table[u].num_bits = static_cast<uint8_t>(nb);
        table[u].new_state_base = static_cast<uint16_t>((next_state << nb) - table_size);
    }
    return true;
}

// ============================================================================
// RFC 8878 §4.2 Huffman Table Build & Fast Stream Decode
// ============================================================================

__device__ bool BuildHuffmanTableFromHeader(const uint8_t *huf_src, uint32_t comp_size,
                                            SharedZstdState &s, uint32_t &out_tree_bytes) {
    if (comp_size < 1u) {
        return false;
    }
    const uint8_t hdr = huf_src[0];
    uint32_t num_weights = 0u;

    if (hdr >= 128u) {
        // Direct 4-bit weights (RFC 8878 §4.2.1.2)
        num_weights = static_cast<uint32_t>(hdr) - 127u; // 1..128
        const uint32_t bytes_needed = (num_weights + 1u) >> 1u;
        if (1u + bytes_needed > comp_size) {
            return false;
        }
        for (uint32_t i = 0u; i < num_weights; ++i) {
            const uint8_t b = huf_src[1u + (i >> 1u)];
            s.weights[i] = ((i & 1u) == 0u) ? static_cast<uint8_t>(b >> 4u)
                                            : static_cast<uint8_t>(b & 0x0Fu);
        }
        out_tree_bytes = 1u + bytes_needed;
    } else {
        // FSE-compressed Huffman weights (2 interleaved states, RFC 8878 §4.2.1.1)
        const uint32_t fse_size = static_cast<uint32_t>(hdr);
        if (fse_size < 2u || 1u + fse_size > comp_size) {
            return false;
        }
        uint32_t wt_log = 0u;
        uint32_t hdr_used = 0u;
        if (!ReadFseNCount(huf_src + 1u, fse_size, 12u, 6u, s.norm, wt_log, hdr_used)) {
            return false;
        }
        if (hdr_used >= fse_size) {
            return false;
        }
        if (!BuildFseTable(s.norm, 12u, wt_log, s.sym_next, s.huf_tmp.wt_table)) {
            return false;
        }

        RevBitReader br;
        if (!br.Init(huf_src + 1u + hdr_used, fse_size - hdr_used)) {
            return false;
        }
        uint32_t state1 = 0u;
        uint32_t state2 = 0u;
        if (!br.ReadBits(wt_log, state1) || !br.ReadBits(wt_log, state2)) {
            return false;
        }

        for (;;) {
            if (num_weights >= 255u) {
                return false;
            }
            const FseEntry e1 = s.huf_tmp.wt_table[state1];
            s.weights[num_weights++] = e1.symbol;
            if (static_cast<uint64_t>(e1.num_bits) > br.bits_remaining) {
                if (num_weights >= 255u) {
                    return false;
                }
                s.weights[num_weights++] = s.huf_tmp.wt_table[state2].symbol;
                break;
            }
            uint32_t low1 = 0u;
            (void)br.ReadBits(e1.num_bits, low1);
            state1 = static_cast<uint32_t>(e1.new_state_base) + low1;

            if (num_weights >= 255u) {
                return false;
            }
            const FseEntry e2 = s.huf_tmp.wt_table[state2];
            s.weights[num_weights++] = e2.symbol;
            if (static_cast<uint64_t>(e2.num_bits) > br.bits_remaining) {
                if (num_weights >= 255u) {
                    return false;
                }
                s.weights[num_weights++] = s.huf_tmp.wt_table[state1].symbol;
                break;
            }
            uint32_t low2 = 0u;
            (void)br.ReadBits(e2.num_bits, low2);
            state2 = static_cast<uint32_t>(e2.new_state_base) + low2;
        }
        out_tree_bytes = 1u + fse_size;
    }

    if (num_weights == 0u || num_weights > 255u) {
        return false;
    }

    uint32_t weight_sum = 0u;
    for (uint32_t i = 0u; i < num_weights; ++i) {
        const uint32_t w = static_cast<uint32_t>(s.weights[i]);
        if (w > kZstdHufMaxBits) {
            return false;
        }
        if (w > 0u) {
            weight_sum += (1u << (w - 1u));
        }
    }
    if (weight_sum == 0u) {
        return false;
    }

    const uint32_t max_bits = DevHighBit32(weight_sum) + 1u;
    if (max_bits > kZstdHufMaxBits) {
        return false;
    }
    const uint32_t total_weight = 1u << max_bits;
    const uint32_t left_over = total_weight - weight_sum;
    if (left_over == 0u || (left_over & (left_over - 1u)) != 0u) {
        return false;
    }
    const uint32_t last_weight = DevHighBit32(left_over) + 1u;
    if (last_weight > kZstdHufMaxBits) {
        return false;
    }
    s.weights[num_weights] = static_cast<uint8_t>(last_weight);
    const uint32_t num_syms = num_weights + 1u;

    for (uint32_t w = 0u; w <= max_bits; ++w) {
        s.huf_tmp.rank.rank_count[w] = 0u;
    }
    for (uint32_t sym = 0u; sym < num_syms; ++sym) {
        const uint32_t w = static_cast<uint32_t>(s.weights[sym]);
        if (w > 0u) {
            s.huf_tmp.rank.rank_count[w] += 1u;
        }
    }

    uint32_t cur_idx = 0u;
    for (uint32_t w = 1u; w <= max_bits; ++w) {
        s.huf_tmp.rank.rank_idx[w] = cur_idx;
        cur_idx += s.huf_tmp.rank.rank_count[w] << (w - 1u);
    }
    if (cur_idx != total_weight) {
        return false;
    }

    for (uint32_t sym = 0u; sym < num_syms; ++sym) {
        const uint32_t w = static_cast<uint32_t>(s.weights[sym]);
        if (w == 0u) {
            continue;
        }
        const uint32_t nb = (max_bits + 1u) - w;
        const uint16_t entry = static_cast<uint16_t>(sym | (nb << 8u));
        const uint32_t span = 1u << (w - 1u);
        const uint32_t start = s.huf_tmp.rank.rank_idx[w];
        s.huf_tmp.rank.rank_idx[w] = start + span;
        for (uint32_t j = 0u; j < span; ++j) {
            s.huf_table[start + j] = entry;
        }
    }

    s.huf_max_bits = max_bits;
    return true;
}

__device__ int32_t DecodeHufStream(const uint8_t *src, uint32_t src_len, uint8_t *dst,
                                   uint32_t out_len, const uint16_t *huf_table,
                                   uint32_t max_bits) {
    if (out_len == 0u) {
        if (src_len == 0u || (src_len == 1u && src[0] == 1u)) {
            return TENZZA_CODEC_OK;
        }
        return TENZZA_CODEC_ERR_CORRUPT_INPUT;
    }

    RevBitReader br;
    if (!br.Init(src, src_len)) {
        return TENZZA_CODEC_ERR_CORRUPT_INPUT;
    }

    const uint32_t shift = 64u - max_bits;
    uint32_t k = 0u;

    // Align dst + k to 4 bytes for aligned 32-bit stores in the fast unrolled loop.
    while (k < out_len && ((reinterpret_cast<uintptr_t>(dst + k) & 3u) != 0u)) {
        if (br.avail < max_bits) {
            br.Refill();
        }
        const uint16_t entry = huf_table[br.buf >> shift];
        const uint32_t nb = static_cast<uint32_t>(entry >> 8u);
        if (nb == 0u || static_cast<uint64_t>(nb) > br.bits_remaining) {
            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
        br.buf <<= nb;
        br.avail -= nb;
        br.bits_remaining -= static_cast<uint64_t>(nb);
        dst[k++] = static_cast<uint8_t>(entry & 0xFFu);
    }

    // Fast 4-symbol unrolled loop: while br.byte_pos >= 8u, Refill() guarantees br.avail >= 33u
    // (enough for 3 symbols of up to 11 bits each before mid-loop refill).
    if (br.avail <= 32u) {
        br.Refill();
    }
    while (k + 4u <= out_len && br.byte_pos >= 8u) {
        const uint16_t e0 = huf_table[br.buf >> shift];
        const uint32_t nb0 = static_cast<uint32_t>(e0 >> 8u);
        br.buf <<= nb0;
        br.avail -= nb0;
        br.bits_remaining -= static_cast<uint64_t>(nb0);

        const uint16_t e1 = huf_table[br.buf >> shift];
        const uint32_t nb1 = static_cast<uint32_t>(e1 >> 8u);
        br.buf <<= nb1;
        br.avail -= nb1;
        br.bits_remaining -= static_cast<uint64_t>(nb1);

        const uint16_t e2 = huf_table[br.buf >> shift];
        const uint32_t nb2 = static_cast<uint32_t>(e2 >> 8u);
        br.buf <<= nb2;
        br.avail -= nb2;
        br.bits_remaining -= static_cast<uint64_t>(nb2);

        if (br.avail <= 32u) {
            br.Refill();
        }

        const uint16_t e3 = huf_table[br.buf >> shift];
        const uint32_t nb3 = static_cast<uint32_t>(e3 >> 8u);
        br.buf <<= nb3;
        br.avail -= nb3;
        br.bits_remaining -= static_cast<uint64_t>(nb3);

        if (br.avail <= 32u) {
            br.Refill();
        }

        const uint32_t packed = static_cast<uint32_t>(e0 & 0xFFu) |
                                (static_cast<uint32_t>(e1 & 0xFFu) << 8u) |
                                (static_cast<uint32_t>(e2 & 0xFFu) << 16u) |
                                (static_cast<uint32_t>(e3 & 0xFFu) << 24u);
        *reinterpret_cast<uint32_t *>(dst + k) = packed;
        k += 4u;
    }

    // Strict tail loop.
    while (k < out_len) {
        if (br.avail < max_bits) {
            br.Refill();
        }
        const uint16_t entry = huf_table[br.buf >> shift];
        const uint32_t nb = static_cast<uint32_t>(entry >> 8u);
        if (nb == 0u || static_cast<uint64_t>(nb) > br.bits_remaining) {
            return TENZZA_CODEC_ERR_CORRUPT_INPUT;
        }
        br.buf <<= nb;
        br.avail -= nb;
        br.bits_remaining -= static_cast<uint64_t>(nb);
        dst[k++] = static_cast<uint8_t>(entry & 0xFFu);
    }

    return (br.bits_remaining == 0ULL) ? TENZZA_CODEC_OK : TENZZA_CODEC_ERR_CORRUPT_INPUT;
}

// ============================================================================
// Sequence FSE Table Setup Helper
// ============================================================================

__device__ bool SetupSeqFseTable(uint32_t mode, const uint8_t *seq, uint32_t seq_len,
                                 uint32_t &seq_pos, const int16_t *def_norm, uint32_t def_max_sym,
                                 uint32_t def_log, uint32_t max_sym, uint32_t max_log,
                                 SharedZstdState &s, FseEntry *table, uint32_t &table_log,
                                 bool &has_table) {
    if (mode == 0u) {
        // Predefined_Mode
        if (!BuildFseTable(def_norm, def_max_sym, def_log, s.sym_next, table)) {
            return false;
        }
        table_log = def_log;
        has_table = true;
        return true;
    }
    if (mode == 1u) {
        // RLE_Mode: represented uniformly as a table_log=0 single-entry FSE table
        if (seq_pos >= seq_len) {
            return false;
        }
        const uint8_t sym = seq[seq_pos++];
        if (static_cast<uint32_t>(sym) > max_sym) {
            return false;
        }
        table[0].symbol = sym;
        table[0].num_bits = 0u;
        table[0].new_state_base = 0u;
        table_log = 0u;
        has_table = true;
        return true;
    }
    if (mode == 2u) {
        // FSE_Compressed_Mode
        if (seq_pos >= seq_len) {
            return false;
        }
        uint32_t tlog = 0u;
        uint32_t consumed = 0u;
        if (!ReadFseNCount(seq + seq_pos, seq_len - seq_pos, max_sym, max_log, s.norm, tlog,
                           consumed)) {
            return false;
        }
        seq_pos += consumed;
        if (!BuildFseTable(s.norm, max_sym, tlog, s.sym_next, table)) {
            return false;
        }
        table_log = tlog;
        has_table = true;
        return true;
    }
    // mode == 3u: Repeat_Mode
    return has_table;
}

// ============================================================================
// Block-Parallel Cooperative Memory Primitives (Wave32/Wave64 Safe)
// ============================================================================

__device__ __forceinline__ void CoopCopyNonOverlap(uint32_t tid, const uint8_t *src, uint8_t *dst,
                                                   uint32_t len) {
    const uintptr_t s_addr = reinterpret_cast<uintptr_t>(src);
    const uintptr_t d_addr = reinterpret_cast<uintptr_t>(dst);
    if (len >= 32u && ((s_addr | d_addr) & 7u) == 0u) {
        const uint32_t qwords = len >> 3u;
        const uint64_t *s64 = reinterpret_cast<const uint64_t *>(src);
        uint64_t *d64 = reinterpret_cast<uint64_t *>(dst);
        for (uint32_t i = tid; i < qwords; i += kZstdBlockThreads) {
            d64[i] = s64[i];
        }
        const uint32_t tail = qwords << 3u;
        for (uint32_t i = tail + tid; i < len; i += kZstdBlockThreads) {
            dst[i] = src[i];
        }
    } else if (len >= 16u && ((s_addr | d_addr) & 3u) == 0u) {
        const uint32_t words = len >> 2u;
        const uint32_t *s32 = reinterpret_cast<const uint32_t *>(src);
        uint32_t *d32 = reinterpret_cast<uint32_t *>(dst);
        for (uint32_t i = tid; i < words; i += kZstdBlockThreads) {
            d32[i] = s32[i];
        }
        const uint32_t tail = words << 2u;
        for (uint32_t i = tail + tid; i < len; i += kZstdBlockThreads) {
            dst[i] = src[i];
        }
    } else {
        for (uint32_t i = tid; i < len; i += kZstdBlockThreads) {
            dst[i] = src[i];
        }
    }
}

__device__ __forceinline__ void CoopFillByte(uint32_t tid, uint8_t *dst, uint8_t val,
                                             uint32_t len) {
    if (len >= 16u) {
        const uintptr_t addr = reinterpret_cast<uintptr_t>(dst);
        const uint32_t pre = static_cast<uint32_t>((4u - (addr & 3u)) & 3u);
        if (tid < pre) {
            dst[tid] = val;
        }
        const uint32_t rem = len - pre;
        const uint32_t words = rem >> 2u;
        const uint32_t v32 = static_cast<uint32_t>(val) * 0x01010101u;
        uint32_t *d32 = reinterpret_cast<uint32_t *>(dst + pre);
        for (uint32_t i = tid; i < words; i += kZstdBlockThreads) {
            d32[i] = v32;
        }
        const uint32_t tail = pre + (words << 2u);
        for (uint32_t i = tail + tid; i < len; i += kZstdBlockThreads) {
            dst[i] = val;
        }
    } else {
        for (uint32_t i = tid; i < len; i += kZstdBlockThreads) {
            dst[i] = val;
        }
    }
}

__device__ __forceinline__ void InlineCopySmall(const uint8_t *__restrict__ src,
                                                uint8_t *__restrict__ dst, uint32_t len) {
    uint32_t i = 0u;
    if (len >= 8u &&
        (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 3u) == 0u)) {
        const uint32_t words = len >> 2u;
        const uint32_t *__restrict__ s32 = reinterpret_cast<const uint32_t *>(src);
        uint32_t *__restrict__ d32 = reinterpret_cast<uint32_t *>(dst);
        for (uint32_t w = 0u; w < words; ++w) {
            d32[w] = s32[w];
        }
        i = words << 2u;
    } else {
        while (i + 4u <= len) {
            const uint8_t b0 = src[i];
            const uint8_t b1 = src[i + 1u];
            const uint8_t b2 = src[i + 2u];
            const uint8_t b3 = src[i + 3u];
            dst[i] = b0;
            dst[i + 1u] = b1;
            dst[i + 2u] = b2;
            dst[i + 3u] = b3;
            i += 4u;
        }
    }
    while (i < len) {
        dst[i] = src[i];
        ++i;
    }
}

__device__ __forceinline__ void InlineCopyOverlapSmall(const uint8_t *src, uint8_t *dst,
                                                       uint32_t off, uint32_t len) {
    if (off == 1u) {
        const uint8_t v = src[0];
        for (uint32_t k = 0u; k < len; ++k) {
            dst[k] = v;
        }
    } else if (off >= 4u) {
        uint32_t k = 0u;
        while (k + 4u <= len) {
            const uint8_t b0 = src[k];
            const uint8_t b1 = src[k + 1u];
            const uint8_t b2 = src[k + 2u];
            const uint8_t b3 = src[k + 3u];
            dst[k] = b0;
            dst[k + 1u] = b1;
            dst[k + 2u] = b2;
            dst[k + 3u] = b3;
            k += 4u;
        }
        while (k < len) {
            dst[k] = src[k];
            ++k;
        }
    } else {
        for (uint32_t k = 0u; k < len; ++k) {
            dst[k] = src[k];
        }
    }
}

// ============================================================================
// Single-Page RFC 8878 Zstd Cooperative Decoder
// ============================================================================

__device__ void DecodeZstdPage(uint32_t page_idx, uint32_t tid, const uint8_t *src,
                               uint32_t comp_len, uint8_t *dst, uint32_t exp_len,
                               uint8_t *lit_scratch, uint32_t lit_scratch_cap,
                               SharedZstdState &s, uint32_t *out_actual, int32_t *out_status,
                               int32_t *d_global_err) {
    // Persistent state owned exclusively by tid == 0 across uniform barrier iterations.
    uint32_t state = kZStateFrameHeader;
    int32_t status = TENZZA_CODEC_OK;

    uint32_t src_pos = 0u;
    uint32_t dst_pos = 0u;

    // Per-frame state (reset at each Zstd frame header).
    uint64_t window_size = 0ULL;
    uint32_t block_max_size = 0u;
    uint64_t fcs = 0ULL;
    uint64_t frame_out = 0ULL;
    bool has_fcs = false;
    bool has_checksum = false;
    bool has_huf_table = false;
    bool has_ll_table = false;
    bool has_of_table = false;
    bool has_ml_table = false;
    uint32_t ll_log = 0u;
    uint32_t of_log = 0u;
    uint32_t ml_log = 0u;
    uint32_t rep0 = 1u;
    uint32_t rep1 = 4u;
    uint32_t rep2 = 8u;

    // Per-block state.
    bool last_block = false;
    bool waiting_huf = false;
    const uint8_t *blk_ptr = nullptr;
    uint32_t blk_len = 0u;
    const uint8_t *lit_ptr = nullptr;
    uint32_t lit_regen_size = 0u;
    uint32_t seq_offset = 0u;
    uint32_t blk_out = 0u;

    // Per-sequence-section state.
    RevBitReader seq_br{};
    uint32_t num_seq = 0u;
    uint32_t seq_idx = 0u;
    uint32_t lit_pos = 0u;
    uint32_t ll_state = 0u;
    uint32_t of_state = 0u;
    uint32_t ml_state = 0u;
    uint32_t seq_sub = 0u;
    uint32_t cur_ml = 0u;
    uint32_t cur_off = 0u;
    uint32_t ov_base = 0u;
    uint32_t ov_copied = 0u;
    uint32_t ov_rem = 0u;

    if (tid == 0u && comp_len == 0u) {
        status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
    }

    for (;;) {
        if (tid == 0u) {
            bool yielded = false;
            s.cmd = kZCmdDone;

            while (status == TENZZA_CODEC_OK && !yielded) {
                if (state == kZStateFrameHeader) {
                    // Skip any optional skippable frames (0x184D2A50..0x184D2A5F).
                    while (src_pos < comp_len) {
                        if (comp_len - src_pos < 4u) {
                            status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                            break;
                        }
                        const uint32_t magic = DevReadU32Le(src + src_pos);
                        if ((magic & kZstdSkipMagicMask) == kZstdSkipMagicBase) {
                            if (comp_len - src_pos < 8u) {
                                status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                                break;
                            }
                            const uint32_t skip_len = DevReadU32Le(src + src_pos + 4u);
                            src_pos += 8u;
                            if (skip_len > comp_len - src_pos) {
                                status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                                break;
                            }
                            src_pos += skip_len;
                        } else {
                            break;
                        }
                    }
                    if (status != TENZZA_CODEC_OK) {
                        break;
                    }
                    if (src_pos == comp_len) {
                        if (dst_pos < exp_len) {
                            status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                        } else if (dst_pos > exp_len) {
                            status = TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
                        }
                        break; // Complete!
                    }
                    if (comp_len - src_pos < 5u) {
                        status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                        break;
                    }
                    const uint32_t magic = DevReadU32Le(src + src_pos);
                    if (magic != kZstdMagic) {
                        status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                        break;
                    }
                    src_pos += 4u;

                    const uint8_t fhd = src[src_pos++];
                    const uint32_t fcs_flag = static_cast<uint32_t>((fhd >> 6u) & 3u);
                    const uint32_t single_seg = static_cast<uint32_t>((fhd >> 5u) & 1u);
                    const uint32_t unused_bit = static_cast<uint32_t>((fhd >> 4u) & 1u);
                    const uint32_t reserved_bit = static_cast<uint32_t>((fhd >> 3u) & 1u);
                    has_checksum = (((fhd >> 2u) & 1u) != 0u);
                    const uint32_t did_flag = static_cast<uint32_t>(fhd & 3u);

                    if (unused_bit != 0u || reserved_bit != 0u) {
                        status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                        break;
                    }

                    window_size = 0ULL;
                    if (single_seg == 0u) {
                        if (src_pos >= comp_len) {
                            status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                            break;
                        }
                        const uint8_t wd = src[src_pos++];
                        const uint32_t exponent = static_cast<uint32_t>(wd >> 3u);
                        const uint32_t mantissa = static_cast<uint32_t>(wd & 7u);
                        const uint32_t window_log = 10u + exponent;
                        if (window_log > kZstdMaxWindowLog) {
                            status = TENZZA_CODEC_ERR_UNSUPPORTED;
                            break;
                        }
                        const uint64_t wbase = 1ULL << window_log;
                        window_size = wbase + ((wbase >> 3u) * static_cast<uint64_t>(mantissa));
                    }

                    // Dictionary_ID
                    uint32_t dict_id = 0u;
                    if (did_flag == 1u) {
                        if (comp_len - src_pos < 1u) {
                            status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                            break;
                        }
                        dict_id = static_cast<uint32_t>(src[src_pos++]);
                    } else if (did_flag == 2u) {
                        if (comp_len - src_pos < 2u) {
                            status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                            break;
                        }
                        dict_id = static_cast<uint32_t>(DevReadU16Le(src + src_pos));
                        src_pos += 2u;
                    } else if (did_flag == 3u) {
                        if (comp_len - src_pos < 4u) {
                            status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                            break;
                        }
                        dict_id = DevReadU32Le(src + src_pos);
                        src_pos += 4u;
                    }
                    if (dict_id != 0u) {
                        status = TENZZA_CODEC_ERR_UNSUPPORTED;
                        break;
                    }

                    // Frame_Content_Size
                    has_fcs = false;
                    fcs = 0ULL;
                    if (fcs_flag == 0u) {
                        if (single_seg != 0u) {
                            if (comp_len - src_pos < 1u) {
                                status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                                break;
                            }
                            fcs = static_cast<uint64_t>(src[src_pos++]);
                            has_fcs = true;
                        }
                    } else if (fcs_flag == 1u) {
                        if (comp_len - src_pos < 2u) {
                            status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                            break;
                        }
                        fcs = static_cast<uint64_t>(DevReadU16Le(src + src_pos)) + 256ULL;
                        src_pos += 2u;
                        has_fcs = true;
                    } else if (fcs_flag == 2u) {
                        if (comp_len - src_pos < 4u) {
                            status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                            break;
                        }
                        fcs = static_cast<uint64_t>(DevReadU32Le(src + src_pos));
                        src_pos += 4u;
                        has_fcs = true;
                    } else {
                        if (comp_len - src_pos < 8u) {
                            status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                            break;
                        }
                        fcs = DevReadU64Le(src + src_pos);
                        src_pos += 8u;
                        has_fcs = true;
                    }

                    if (has_fcs && fcs > static_cast<uint64_t>(exp_len - dst_pos)) {
                        status = TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
                        break;
                    }
                    if (single_seg != 0u) {
                        window_size = fcs;
                    }
                    block_max_size = (window_size < static_cast<uint64_t>(kZstdMaxBlockSize))
                                         ? static_cast<uint32_t>(window_size)
                                         : kZstdMaxBlockSize;

                    frame_out = 0ULL;
                    has_huf_table = false;
                    has_ll_table = false;
                    has_of_table = false;
                    has_ml_table = false;
                    rep0 = 1u;
                    rep1 = 4u;
                    rep2 = 8u;
                    state = kZStateBlockHeader;

                } else if (state == kZStateBlockHeader) {
                    if (comp_len - src_pos < 3u) {
                        status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                        break;
                    }
                    const uint32_t bh = DevReadU24Le(src + src_pos);
                    src_pos += 3u;
                    last_block = ((bh & 1u) != 0u);
                    const uint32_t block_type = (bh >> 1u) & 3u;
                    const uint32_t block_size = bh >> 3u;

                    if (block_type == 3u) {
                        status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                        break;
                    }

                    if (block_type == 0u) {
                        // Raw_Block
                        if (block_size > block_max_size || block_size > comp_len - src_pos) {
                            status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                            break;
                        }
                        if (block_size > exp_len - dst_pos) {
                            status = TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
                            break;
                        }
                        if (has_fcs && static_cast<uint64_t>(block_size) > fcs - frame_out) {
                            status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                            break;
                        }
                        const uint8_t *raw_src = src + src_pos;
                        uint8_t *raw_dst = dst + dst_pos;
                        src_pos += block_size;
                        dst_pos += block_size;
                        frame_out += static_cast<uint64_t>(block_size);
                        state = last_block ? kZStateFrameEnd : kZStateBlockHeader;
                        if (block_size >= kZstdCoopThreshold) {
                            s.cmd = kZCmdCopy;
                            s.cmd_src = raw_src;
                            s.cmd_dst = raw_dst;
                            s.cmd_len = block_size;
                            yielded = true;
                        } else if (block_size > 0u) {
                            InlineCopySmall(raw_src, raw_dst, block_size);
                        }
                    } else if (block_type == 1u) {
                        // RLE_Block
                        if (block_size > block_max_size || comp_len - src_pos < 1u) {
                            status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                            break;
                        }
                        if (block_size > exp_len - dst_pos) {
                            status = TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
                            break;
                        }
                        if (has_fcs && static_cast<uint64_t>(block_size) > fcs - frame_out) {
                            status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                            break;
                        }
                        const uint8_t val = src[src_pos++];
                        uint8_t *rle_dst = dst + dst_pos;
                        dst_pos += block_size;
                        frame_out += static_cast<uint64_t>(block_size);
                        state = last_block ? kZStateFrameEnd : kZStateBlockHeader;
                        if (block_size >= kZstdCoopThreshold) {
                            s.cmd = kZCmdFill;
                            s.cmd_dst = rle_dst;
                            s.cmd_fill = val;
                            s.cmd_len = block_size;
                            yielded = true;
                        } else {
                            for (uint32_t i = 0u; i < block_size; ++i) {
                                rle_dst[i] = val;
                            }
                        }
                    } else {
                        // Compressed_Block (block_type == 2u)
                        if (block_size < 2u || block_size > block_max_size ||
                            block_size > comp_len - src_pos) {
                            status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                            break;
                        }
                        blk_ptr = src + src_pos;
                        blk_len = block_size;
                        src_pos += block_size;
                        blk_out = 0u;
                        waiting_huf = false;

                        // Parse Literals Section Header (RFC 8878 §3.1.1.3.1)
                        const uint8_t lh0 = blk_ptr[0];
                        const uint32_t lit_type = static_cast<uint32_t>(lh0 & 3u);
                        const uint32_t size_fmt = static_cast<uint32_t>((lh0 >> 2u) & 3u);

                        if (lit_type == 0u || lit_type == 1u) {
                            // Raw_Literals_Block or RLE_Literals_Block
                            uint32_t hdr_size = 1u;
                            uint32_t regen = 0u;
                            if ((size_fmt & 1u) == 0u) {
                                regen = static_cast<uint32_t>(lh0 >> 3u);
                                hdr_size = 1u;
                            } else if (size_fmt == 1u) {
                                if (blk_len < 2u) {
                                    status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                                    break;
                                }
                                regen = static_cast<uint32_t>(lh0 >> 4u) |
                                        (static_cast<uint32_t>(blk_ptr[1]) << 4u);
                                hdr_size = 2u;
                            } else {
                                if (blk_len < 3u) {
                                    status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                                    break;
                                }
                                regen = static_cast<uint32_t>(lh0 >> 4u) |
                                        (static_cast<uint32_t>(blk_ptr[1]) << 4u) |
                                        (static_cast<uint32_t>(blk_ptr[2]) << 12u);
                                hdr_size = 3u;
                            }

                            if (regen > block_max_size) {
                                status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                                break;
                            }
                            if (regen > exp_len - dst_pos) {
                                status = TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
                                break;
                            }
                            if (has_fcs && static_cast<uint64_t>(regen) > fcs - frame_out) {
                                status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                                break;
                            }

                            lit_regen_size = regen;
                            if (lit_type == 0u) {
                                // Raw literals: zero-copy directly from blk_ptr!
                                if (regen > blk_len - hdr_size) {
                                    status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                                    break;
                                }
                                lit_ptr = blk_ptr + hdr_size;
                                seq_offset = hdr_size + regen;
                                state = kZStateSeqHeader;
                            } else {
                                // RLE literals: fill lit_scratch
                                if (hdr_size + 1u > blk_len || regen > lit_scratch_cap) {
                                    status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                                    break;
                                }
                                const uint8_t val = blk_ptr[hdr_size];
                                lit_ptr = lit_scratch;
                                seq_offset = hdr_size + 1u;
                                state = kZStateSeqHeader;
                                if (regen >= kZstdCoopThreshold) {
                                    s.cmd = kZCmdFill;
                                    s.cmd_dst = lit_scratch;
                                    s.cmd_fill = val;
                                    s.cmd_len = regen;
                                    yielded = true;
                                } else {
                                    for (uint32_t i = 0u; i < regen; ++i) {
                                        lit_scratch[i] = val;
                                    }
                                }
                            }
                        } else {
                            // Compressed_Literals_Block (2) or Treeless_Literals_Block (3)
                            uint32_t hdr_size = 0u;
                            uint32_t regen = 0u;
                            uint32_t lcomp = 0u;
                            uint32_t nstreams = 4u;

                            if (size_fmt == 0u || size_fmt == 1u) {
                                if (blk_len < 3u) {
                                    status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                                    break;
                                }
                                const uint32_t v = DevReadU24Le(blk_ptr);
                                regen = (v >> 4u) & 0x3FFu;
                                lcomp = (v >> 14u) & 0x3FFu;
                                hdr_size = 3u;
                                nstreams = (size_fmt == 0u) ? 1u : 4u;
                            } else if (size_fmt == 2u) {
                                if (blk_len < 4u) {
                                    status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                                    break;
                                }
                                const uint32_t v = DevReadU32Le(blk_ptr);
                                regen = (v >> 4u) & 0x3FFFu;
                                lcomp = (v >> 18u) & 0x3FFFu;
                                hdr_size = 4u;
                                nstreams = 4u;
                            } else {
                                if (blk_len < 5u) {
                                    status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                                    break;
                                }
                                const uint32_t vlo = DevReadU32Le(blk_ptr);
                                const uint32_t vhi = static_cast<uint32_t>(blk_ptr[4]);
                                regen = (vlo >> 4u) & 0x3FFFFu;
                                lcomp = ((vlo >> 22u) | (vhi << 10u)) & 0x3FFFFu;
                                hdr_size = 5u;
                                nstreams = 4u;
                            }

                            if (lcomp > blk_len - hdr_size || regen > block_max_size ||
                                regen > lit_scratch_cap) {
                                status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                                break;
                            }
                            if (regen > exp_len - dst_pos) {
                                status = TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
                                break;
                            }
                            if (has_fcs && static_cast<uint64_t>(regen) > fcs - frame_out) {
                                status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                                break;
                            }

                            const uint8_t *huf_src = blk_ptr + hdr_size;
                            uint32_t tree_bytes = 0u;
                            if (lit_type == 2u) {
                                if (!BuildHuffmanTableFromHeader(huf_src, lcomp, s, tree_bytes)) {
                                    status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                                    break;
                                }
                                has_huf_table = true;
                            } else {
                                if (!has_huf_table) {
                                    status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                                    break;
                                }
                                tree_bytes = 0u;
                            }

                            const uint8_t *sdata = huf_src + tree_bytes;
                            const uint32_t sdata_len = lcomp - tree_bytes;

                            if (nstreams == 1u) {
                                s.huf_streams[0] = HufStreamDesc{sdata, lit_scratch, sdata_len, regen};
                                s.huf_nstreams = 1u;
                            } else {
                                if (regen < 6u || sdata_len < 6u) {
                                    status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                                    break;
                                }
                                const uint32_t c0 = static_cast<uint32_t>(DevReadU16Le(sdata));
                                const uint32_t c1 = static_cast<uint32_t>(DevReadU16Le(sdata + 2u));
                                const uint32_t c2 = static_cast<uint32_t>(DevReadU16Le(sdata + 4u));
                                const uint32_t c012 = c0 + c1 + c2;
                                if (6u + c012 > sdata_len) {
                                    status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                                    break;
                                }
                                const uint32_t c3 = sdata_len - 6u - c012;
                                const uint32_t seg = (regen + 3u) >> 2u;
                                if (3u * seg > regen) {
                                    status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                                    break;
                                }
                                const uint32_t seg3 = regen - 3u * seg;
                                const uint8_t *p0 = sdata + 6u;
                                const uint8_t *p1 = p0 + c0;
                                const uint8_t *p2 = p1 + c1;
                                const uint8_t *p3 = p2 + c2;
                                s.huf_streams[0] = HufStreamDesc{p0, lit_scratch, c0, seg};
                                s.huf_streams[1] = HufStreamDesc{p1, lit_scratch + seg, c1, seg};
                                s.huf_streams[2] =
                                    HufStreamDesc{p2, lit_scratch + 2u * seg, c2, seg};
                                s.huf_streams[3] =
                                    HufStreamDesc{p3, lit_scratch + 3u * seg, c3, seg3};
                                s.huf_nstreams = 4u;
                            }

                            lit_regen_size = regen;
                            lit_ptr = lit_scratch;
                            seq_offset = hdr_size + lcomp;
                            waiting_huf = true;
                            state = kZStateSeqHeader;
                            s.cmd = kZCmdHufDecode;
                            yielded = true;
                        }
                    }

                } else if (state == kZStateSeqHeader) {
                    if (waiting_huf) {
                        waiting_huf = false;
                        for (uint32_t i = 0u; i < s.huf_nstreams; ++i) {
                            if (s.huf_err[i] != TENZZA_CODEC_OK) {
                                status = s.huf_err[i];
                                break;
                            }
                        }
                        if (status != TENZZA_CODEC_OK) {
                            break;
                        }
                    }

                    if (seq_offset >= blk_len) {
                        status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                        break;
                    }
                    const uint8_t *seq = blk_ptr + seq_offset;
                    const uint32_t seq_len = blk_len - seq_offset;
                    uint32_t seq_pos = 0u;

                    const uint8_t sb0 = seq[seq_pos++];
                    if (sb0 == 0u) {
                        num_seq = 0u;
                    } else if (sb0 < 128u) {
                        num_seq = static_cast<uint32_t>(sb0);
                    } else if (sb0 < 255u) {
                        if (seq_len < 2u) {
                            status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                            break;
                        }
                        num_seq = ((static_cast<uint32_t>(sb0) - 128u) << 8u) +
                                  static_cast<uint32_t>(seq[seq_pos++]);
                    } else {
                        if (seq_len < 3u) {
                            status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                            break;
                        }
                        num_seq = static_cast<uint32_t>(DevReadU16Le(seq + seq_pos)) + 0x7F00u;
                        seq_pos += 2u;
                    }

                    if (num_seq == 0u) {
                        if (seq_pos != seq_len) {
                            status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                            break;
                        }
                        if (lit_regen_size > block_max_size) {
                            status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                            break;
                        }
                        if (lit_regen_size > exp_len - dst_pos) {
                            status = TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
                            break;
                        }
                        if (has_fcs && static_cast<uint64_t>(lit_regen_size) > fcs - frame_out) {
                            status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                            break;
                        }
                        uint8_t *out_p = dst + dst_pos;
                        dst_pos += lit_regen_size;
                        frame_out += static_cast<uint64_t>(lit_regen_size);
                        state = last_block ? kZStateFrameEnd : kZStateBlockHeader;
                        if (lit_regen_size >= kZstdCoopThreshold) {
                            s.cmd = kZCmdCopy;
                            s.cmd_src = lit_ptr;
                            s.cmd_dst = out_p;
                            s.cmd_len = lit_regen_size;
                            yielded = true;
                        } else if (lit_regen_size > 0u) {
                            InlineCopySmall(lit_ptr, out_p, lit_regen_size);
                        }
                    } else {
                        if (seq_pos >= seq_len) {
                            status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                            break;
                        }
                        const uint8_t modes = seq[seq_pos++];
                        if ((modes & 3u) != 0u) {
                            status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                            break;
                        }
                        const uint32_t ll_mode = static_cast<uint32_t>((modes >> 6u) & 3u);
                        const uint32_t of_mode = static_cast<uint32_t>((modes >> 4u) & 3u);
                        const uint32_t ml_mode = static_cast<uint32_t>((modes >> 2u) & 3u);

                        if (!SetupSeqFseTable(ll_mode, seq, seq_len, seq_pos, kLlDefaultNorm, 35u,
                                              6u, 35u, 9u, s, s.ll_table, ll_log, has_ll_table) ||
                            !SetupSeqFseTable(of_mode, seq, seq_len, seq_pos, kOfDefaultNorm, 28u,
                                              5u, 31u, 8u, s, s.of_table, of_log, has_of_table) ||
                            !SetupSeqFseTable(ml_mode, seq, seq_len, seq_pos, kMlDefaultNorm, 52u,
                                              6u, 52u, 9u, s, s.ml_table, ml_log, has_ml_table)) {
                            status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                            break;
                        }

                        if (seq_pos >= seq_len ||
                            !seq_br.Init(seq + seq_pos, seq_len - seq_pos)) {
                            status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                            break;
                        }
                        // Initial FSE states in RFC 8878 §3.1.1.3.2.1.1 order: LL, OF, ML.
                        if (!seq_br.ReadBits(ll_log, ll_state) ||
                            !seq_br.ReadBits(of_log, of_state) ||
                            !seq_br.ReadBits(ml_log, ml_state)) {
                            status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                            break;
                        }

                        seq_idx = 0u;
                        lit_pos = 0u;
                        seq_sub = 0u;
                        state = kZStateSeqExec;
                    }

                } else if (state == kZStateSeqExec) {
                    if (seq_sub == 0u) {
                        if (seq_idx == num_seq) {
                            if (seq_br.bits_remaining != 0ULL) {
                                status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                                break;
                            }
                            const uint32_t rem_lit = lit_regen_size - lit_pos;
                            if (rem_lit > exp_len - dst_pos) {
                                status = TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
                                break;
                            }
                            if (rem_lit > block_max_size - blk_out ||
                                (has_fcs && static_cast<uint64_t>(rem_lit) > fcs - frame_out)) {
                                status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                                break;
                            }
                            const uint8_t *t_src = lit_ptr + lit_pos;
                            uint8_t *t_dst = dst + dst_pos;
                            lit_pos += rem_lit;
                            dst_pos += rem_lit;
                            blk_out += rem_lit;
                            frame_out += static_cast<uint64_t>(rem_lit);
                            state = last_block ? kZStateFrameEnd : kZStateBlockHeader;
                            if (rem_lit >= kZstdCoopThreshold) {
                                s.cmd = kZCmdCopy;
                                s.cmd_src = t_src;
                                s.cmd_dst = t_dst;
                                s.cmd_len = rem_lit;
                                yielded = true;
                            } else if (rem_lit > 0u) {
                                InlineCopySmall(t_src, t_dst, rem_lit);
                            }
                            continue;
                        }

                        const FseEntry ll_e = s.ll_table[ll_state];
                        const FseEntry of_e = s.of_table[of_state];
                        const FseEntry ml_e = s.ml_table[ml_state];

                        const uint32_t ll_code = static_cast<uint32_t>(ll_e.symbol);
                        const uint32_t of_code = static_cast<uint32_t>(of_e.symbol);
                        const uint32_t ml_code = static_cast<uint32_t>(ml_e.symbol);

                        // Extra bits in exact RFC 8878 §3.1.1.3.2.1.2 order: OF, ML, LL.
                        uint32_t of_extra = 0u;
                        uint32_t ml_extra = 0u;
                        uint32_t ll_extra = 0u;
                        if (!seq_br.ReadBits(of_code, of_extra) ||
                            !seq_br.ReadBits(static_cast<uint32_t>(kMlBits[ml_code]), ml_extra) ||
                            !seq_br.ReadBits(static_cast<uint32_t>(kLlBits[ll_code]), ll_extra)) {
                            status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                            break;
                        }

                        const uint32_t offset_val = (1u << of_code) + of_extra;
                        const uint32_t ml = kMlBase[ml_code] + ml_extra;
                        const uint32_t ll = kLlBase[ll_code] + ll_extra;

                        // Update FSE states (if not last sequence) in exact order: LL, ML, OF.
                        ++seq_idx;
                        if (seq_idx < num_seq) {
                            uint32_t b_ll = 0u;
                            uint32_t b_ml = 0u;
                            uint32_t b_of = 0u;
                            if (!seq_br.ReadBits(static_cast<uint32_t>(ll_e.num_bits), b_ll) ||
                                !seq_br.ReadBits(static_cast<uint32_t>(ml_e.num_bits), b_ml) ||
                                !seq_br.ReadBits(static_cast<uint32_t>(of_e.num_bits), b_of)) {
                                status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                                break;
                            }
                            ll_state = static_cast<uint32_t>(ll_e.new_state_base) + b_ll;
                            ml_state = static_cast<uint32_t>(ml_e.new_state_base) + b_ml;
                            of_state = static_cast<uint32_t>(of_e.new_state_base) + b_of;
                        }

                        // Resolve repeat offsets (RFC 8878 §3.1.1.5).
                        uint32_t offset = 0u;
                        if (offset_val > 3u) {
                            offset = offset_val - 3u;
                            rep2 = rep1;
                            rep1 = rep0;
                            rep0 = offset;
                        } else if (ll > 0u) {
                            if (offset_val == 1u) {
                                offset = rep0;
                            } else if (offset_val == 2u) {
                                offset = rep1;
                                rep1 = rep0;
                                rep0 = offset;
                            } else {
                                offset = rep2;
                                rep2 = rep1;
                                rep1 = rep0;
                                rep0 = offset;
                            }
                        } else {
                            // Special ll == 0 repeat offset adjustment.
                            if (offset_val == 1u) {
                                offset = rep1;
                                rep1 = rep0;
                                rep0 = offset;
                            } else if (offset_val == 2u) {
                                offset = rep2;
                                rep2 = rep1;
                                rep1 = rep0;
                                rep0 = offset;
                            } else {
                                if (rep0 <= 1u) {
                                    status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                                    break;
                                }
                                offset = rep0 - 1u;
                                rep2 = rep1;
                                rep1 = rep0;
                                rep0 = offset;
                            }
                        }

                        // Validate & copy literals for this sequence.
                        if (ll > lit_regen_size - lit_pos) {
                            status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                            break;
                        }
                        if (ll > exp_len - dst_pos) {
                            status = TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
                            break;
                        }
                        if (ll > block_max_size - blk_out ||
                            (has_fcs && static_cast<uint64_t>(ll) > fcs - frame_out)) {
                            status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                            break;
                        }

                        cur_ml = ml;
                        cur_off = offset;
                        seq_sub = 1u;

                        const uint8_t *l_src = lit_ptr + lit_pos;
                        uint8_t *l_dst = dst + dst_pos;
                        lit_pos += ll;
                        dst_pos += ll;
                        blk_out += ll;
                        frame_out += static_cast<uint64_t>(ll);
                        if (ll >= kZstdCoopThreshold) {
                            s.cmd = kZCmdCopy;
                            s.cmd_src = l_src;
                            s.cmd_dst = l_dst;
                            s.cmd_len = ll;
                            yielded = true;
                            continue;
                        } else if (ll > 0u) {
                            InlineCopySmall(l_src, l_dst, ll);
                        }
                    }

                    if (seq_sub == 1u) {
                        if (cur_off == 0u || static_cast<uint64_t>(cur_off) > frame_out ||
                            static_cast<uint64_t>(cur_off) > window_size) {
                            status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                            break;
                        }
                        if (cur_ml > exp_len - dst_pos) {
                            status = TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
                            break;
                        }
                        if (cur_ml > block_max_size - blk_out ||
                            (has_fcs && static_cast<uint64_t>(cur_ml) > fcs - frame_out)) {
                            status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                            break;
                        }

                        uint8_t *m_dst = dst + dst_pos;
                        const uint8_t *m_src = m_dst - cur_off;

                        if (cur_ml < kZstdCoopThreshold) {
                            if (cur_off >= cur_ml) {
                                InlineCopySmall(m_src, m_dst, cur_ml);
                            } else {
                                InlineCopyOverlapSmall(m_src, m_dst, cur_off, cur_ml);
                            }
                            dst_pos += cur_ml;
                            blk_out += cur_ml;
                            frame_out += static_cast<uint64_t>(cur_ml);
                            seq_sub = 0u;
                        } else if (cur_off >= cur_ml) {
                            dst_pos += cur_ml;
                            blk_out += cur_ml;
                            frame_out += static_cast<uint64_t>(cur_ml);
                            seq_sub = 0u;
                            s.cmd = kZCmdCopy;
                            s.cmd_src = m_src;
                            s.cmd_dst = m_dst;
                            s.cmd_len = cur_ml;
                            yielded = true;
                        } else if (cur_off == 1u) {
                            const uint8_t fill_v = m_src[0];
                            dst_pos += cur_ml;
                            blk_out += cur_ml;
                            frame_out += static_cast<uint64_t>(cur_ml);
                            seq_sub = 0u;
                            s.cmd = kZCmdFill;
                            s.cmd_dst = m_dst;
                            s.cmd_fill = fill_v;
                            s.cmd_len = cur_ml;
                            yielded = true;
                        } else {
                            // Overlapping periodic match (1 < cur_off < cur_ml): seed + doubling.
                            ov_base = dst_pos;
                            ov_copied = cur_off;
                            ov_rem = cur_ml - cur_off;
                            dst_pos += cur_ml;
                            blk_out += cur_ml;
                            frame_out += static_cast<uint64_t>(cur_ml);
                            seq_sub = 2u;
                            if (cur_off >= kZstdCoopThreshold) {
                                s.cmd = kZCmdCopy;
                                s.cmd_src = m_src;
                                s.cmd_dst = m_dst;
                                s.cmd_len = cur_off;
                                yielded = true;
                                continue;
                            } else {
                                InlineCopySmall(m_src, m_dst, cur_off);
                            }
                        }
                    }

                    if (seq_sub == 2u) {
                        while (ov_rem > 0u) {
                            const uint32_t step = (ov_copied < ov_rem) ? ov_copied : ov_rem;
                            const uint8_t *d_src = dst + ov_base;
                            uint8_t *d_dst = dst + ov_base + ov_copied;
                            ov_copied += step;
                            ov_rem -= step;
                            if (step >= kZstdCoopThreshold) {
                                if (ov_rem == 0u) {
                                    seq_sub = 0u;
                                }
                                s.cmd = kZCmdCopy;
                                s.cmd_src = d_src;
                                s.cmd_dst = d_dst;
                                s.cmd_len = step;
                                yielded = true;
                                break;
                            }
                            InlineCopySmall(d_src, d_dst, step);
                        }
                        if (!yielded && ov_rem == 0u) {
                            seq_sub = 0u;
                        }
                    }

                } else {
                    // kZStateFrameEnd
                    if (has_checksum) {
                        if (comp_len - src_pos < 4u) {
                            status = TENZZA_CODEC_ERR_CORRUPT_INPUT;
                            break;
                        }
                        src_pos += 4u;
                    }
                    if (has_fcs && frame_out != fcs) {
                        status = (frame_out > fcs) ? TENZZA_CODEC_ERR_OUTPUT_OVERFLOW
                                                   : TENZZA_CODEC_ERR_CORRUPT_INPUT;
                        break;
                    }
                    state = kZStateFrameHeader;
                }
            }
        }

        __syncthreads();
        const uint32_t cmd = s.cmd;
        if (cmd == kZCmdDone) {
            break;
        }
        if (cmd == kZCmdCopy) {
            CoopCopyNonOverlap(tid, s.cmd_src, s.cmd_dst, s.cmd_len);
        } else if (cmd == kZCmdFill) {
            CoopFillByte(tid, s.cmd_dst, s.cmd_fill, s.cmd_len);
        } else if (cmd == kZCmdHufDecode) {
            if (tid < s.huf_nstreams) {
                const HufStreamDesc hs = s.huf_streams[tid];
                s.huf_err[tid] = DecodeHufStream(hs.src, hs.src_len, hs.dst, hs.out_len,
                                                 s.huf_table, s.huf_max_bits);
            }
        }
        __syncthreads();
    }

    if (tid == 0u) {
        RecordZstdPageResult(page_idx, status, dst_pos, out_actual, out_status, d_global_err);
    }
}

// ============================================================================
// Persistent-Block Batched GPU Zstd Decompression Kernel
// ============================================================================

__global__ __launch_bounds__(kZstdBlockThreads, 4) void DecompressBatchZstdPortableKernel(
    const ZstdDevicePageDesc *d_pages, const uint32_t *d_zstd_indices, uint32_t num_zstd_items,
    const uint8_t *d_src_base, uint8_t *d_dst_base, uint8_t *d_lit_scratch, uint32_t lit_stride,
    uint32_t *out_actual, int32_t *out_status, int32_t *d_global_err) {
    __shared__ SharedZstdState s_state;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    uint8_t *block_lit_scratch =
        (d_lit_scratch != nullptr && lit_stride > 0u)
            ? (d_lit_scratch + static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(lit_stride))
            : nullptr;

    for (uint32_t item = static_cast<uint32_t>(blockIdx.x); item < num_zstd_items;
         item += static_cast<uint32_t>(gridDim.x)) {
        const uint32_t page_idx = (d_zstd_indices != nullptr) ? d_zstd_indices[item] : item;
        const ZstdDevicePageDesc desc = d_pages[page_idx];
        if (desc.codec != TENZZA_CODEC_ZSTD) {
            __syncthreads();
            continue;
        }
        const uint8_t *src =
            (desc.compressed_bytes > 0u) ? (d_src_base + desc.src_offset) : nullptr;
        uint8_t *dst =
            (desc.expected_uncompressed_bytes > 0u) ? (d_dst_base + desc.dst_offset) : nullptr;

        DecodeZstdPage(page_idx, tid, src, desc.compressed_bytes, dst,
                       desc.expected_uncompressed_bytes, block_lit_scratch, lit_stride, s_state,
                       out_actual, out_status, d_global_err);
        __syncthreads();
    }
}

__global__ void WarmupGpuZstdNoopKernel() {}

// ============================================================================
// Reusable Bounded Device Scratch Pool for Persistent-Block Literal Buffers
// ============================================================================

struct ZstdScratchPoolSlot {
    int device_id = -1;
    uint8_t *d_buf = nullptr;
    size_t cap = 0u;
};

struct ZstdScratchPool {
    std::mutex mu;
    uint32_t busy_mask = 0u;
    ZstdScratchPoolSlot slots[kScratchPoolSlots]{};

    static ZstdScratchPool &Instance() {
        static ZstdScratchPool *inst = new ZstdScratchPool();
        return *inst;
    }
};

} // namespace

bool ZstdScratchLease::Acquire(int device_id, uint32_t zstd_page_count, uint32_t max_expected_bytes,
                               hipStream_t stream) {
    Release();
    stream_ = stream;
    if (zstd_page_count == 0u) {
        return true;
    }

    size_t free_vram = 0u;
    size_t total_vram = 0u;
    uint32_t max_persistent_blocks = 1024u;
    size_t pool_cap_bytes = 64ULL << 20; // 64 MiB cap on <= 32 GiB GPUs (e.g., RTX 4090)
    if (hipMemGetInfo(&free_vram, &total_vram) == hipSuccess && total_vram >= (60ULL << 30)) {
        max_persistent_blocks = 2048u;
        pool_cap_bytes = 256ULL << 20; // 256 MiB cap on >= 64 GiB GPUs (e.g., MI325X / H100)
    } else {
        (void)hipGetLastError();
    }

    if (max_expected_bytes == 0u) {
        grid_blocks_ = std::min<uint32_t>(zstd_page_count, max_persistent_blocks);
        lit_stride_ = 0u;
        d_lit_scratch_ = nullptr;
        return true;
    }

    const uint32_t raw_stride =
        std::min<uint32_t>(kZstdMaxBlockSize, std::max<uint32_t>(4096u, max_expected_bytes));
    lit_stride_ = static_cast<uint32_t>(AlignUp64Host(static_cast<size_t>(raw_stride)));
    const uint32_t cap_blocks =
        std::max<uint32_t>(1u, static_cast<uint32_t>(pool_cap_bytes / static_cast<size_t>(lit_stride_)));
    grid_blocks_ = std::min<uint32_t>(zstd_page_count, std::min<uint32_t>(max_persistent_blocks, cap_blocks));

    // Try acquiring a reusable pool slot first.
    auto &pool = ZstdScratchPool::Instance();
    int picked = -1;
    {
        std::lock_guard<std::mutex> lk(pool.mu);
        for (uint32_t i = 0u; i < kScratchPoolSlots; ++i) {
            if ((pool.busy_mask & (1u << i)) == 0u && pool.slots[i].device_id == device_id) {
                pool.busy_mask |= (1u << i);
                picked = static_cast<int>(i);
                break;
            }
        }
        if (picked < 0) {
            for (uint32_t i = 0u; i < kScratchPoolSlots; ++i) {
                if ((pool.busy_mask & (1u << i)) == 0u && pool.slots[i].device_id < 0) {
                    pool.busy_mask |= (1u << i);
                    picked = static_cast<int>(i);
                    break;
                }
            }
        }
    }

    // Dynamically shrink persistent grid width if VRAM is tight so Zstd never OOMs.
    while (grid_blocks_ >= 1u) {
        const size_t need_bytes =
            static_cast<size_t>(grid_blocks_) * static_cast<size_t>(lit_stride_);
        if (picked >= 0 && need_bytes <= pool_cap_bytes) {
            ZstdScratchPoolSlot &sl = pool.slots[picked];
            if (sl.cap >= need_bytes) {
                sl.device_id = device_id;
                slot_idx_ = picked;
                d_lit_scratch_ = sl.d_buf;
                return true;
            }
            const size_t alloc_bytes =
                std::min<size_t>(pool_cap_bytes, std::max<size_t>(need_bytes, sl.cap * 2u));
            uint8_t *d_new = nullptr;
            if (hipMalloc(&d_new, alloc_bytes) == hipSuccess) {
                if (sl.d_buf != nullptr) {
                    (void)hipFree(sl.d_buf);
                }
                sl.d_buf = d_new;
                sl.cap = alloc_bytes;
                sl.device_id = device_id;
                slot_idx_ = picked;
                d_lit_scratch_ = sl.d_buf;
                return true;
            }
            (void)hipGetLastError();
            if (sl.d_buf != nullptr && sl.cap >= static_cast<size_t>(lit_stride_)) {
                // Fit within already-resident buffer by capping grid width.
                grid_blocks_ = std::min<uint32_t>(
                    grid_blocks_, static_cast<uint32_t>(sl.cap / static_cast<size_t>(lit_stride_)));
                slot_idx_ = picked;
                d_lit_scratch_ = sl.d_buf;
                return true;
            }
        } else {
            uint8_t *d_tmp = nullptr;
            if (hipMalloc(&d_tmp, need_bytes) == hipSuccess) {
                if (picked >= 0) {
                    std::lock_guard<std::mutex> lk(pool.mu);
                    pool.busy_mask &= ~(1u << static_cast<uint32_t>(picked));
                    picked = -1;
                }
                temp_d_scratch_ = d_tmp;
                d_lit_scratch_ = d_tmp;
                return true;
            }
            (void)hipGetLastError();
        }
        if (grid_blocks_ == 1u) {
            break;
        }
        grid_blocks_ = std::max<uint32_t>(1u, grid_blocks_ >> 1u);
    }

    if (picked >= 0) {
        std::lock_guard<std::mutex> lk(pool.mu);
        pool.busy_mask &= ~(1u << static_cast<uint32_t>(picked));
    }
    grid_blocks_ = 0u;
    lit_stride_ = 0u;
    d_lit_scratch_ = nullptr;
    return false;
}

void ZstdScratchLease::Release() {
    if (stream_dirty_ && stream_ != nullptr) {
        (void)hipStreamSynchronize(stream_);
        (void)hipGetLastError();
        stream_dirty_ = false;
    }
    if (temp_d_scratch_ != nullptr) {
        (void)hipFree(temp_d_scratch_);
        temp_d_scratch_ = nullptr;
    }
    if (slot_idx_ >= 0) {
        auto &pool = ZstdScratchPool::Instance();
        std::lock_guard<std::mutex> lk(pool.mu);
        pool.busy_mask &= ~(1u << static_cast<uint32_t>(slot_idx_));
        slot_idx_ = -1;
    }
    d_lit_scratch_ = nullptr;
    lit_stride_ = 0u;
    grid_blocks_ = 0u;
    stream_ = nullptr;
}

hipError_t LaunchPortableZstdDecompressBatch(const ZstdDevicePageDesc *d_pages,
                                             const uint32_t *d_zstd_indices,
                                             uint32_t num_zstd_items, const uint8_t *d_src_base,
                                             uint8_t *d_dst_base,
                                             const ZstdScratchLease &scratch_lease,
                                             uint32_t *d_actual_bytes, int32_t *d_page_status,
                                             int32_t *d_global_err, hipStream_t stream) {
    if (num_zstd_items == 0u) {
        return hipSuccess;
    }
    const uint32_t grid = scratch_lease.grid_blocks();
    if (grid == 0u) {
        return hipErrorOutOfMemory;
    }
    DecompressBatchZstdPortableKernel<<<grid, kZstdBlockThreads, 0, stream>>>(
        d_pages, d_zstd_indices, num_zstd_items, d_src_base, d_dst_base,
        scratch_lease.d_lit_scratch(), scratch_lease.lit_stride(), d_actual_bytes, d_page_status,
        d_global_err);
    return hipGetLastError();
}

void WarmupGpuZstdModule(hipStream_t stream) {
    WarmupGpuZstdNoopKernel<<<1, 1, 0, stream>>>();
    (void)hipGetLastError();
}

} // namespace tenzza::runtime::gpu_zstd
