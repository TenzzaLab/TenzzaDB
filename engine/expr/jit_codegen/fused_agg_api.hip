// SPDX-License-Identifier: Apache-2.0
// GPU runtime orchestration, variable-length descriptor staging, direct compressed & dict-code
// column resolution, host-level chunked agg batching, and hardware-parameterized execution for
// Whole-Stage E5 Fused Aggregation & Bitmask Filter JIT (Mode A0/B1-B3/F0).
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).

#include "fused_agg_jit.hpp"
#include "fused_agg_finalize.hpp"
#include "fused_agg_nkey.hpp"
#include "rtc_loader.hpp"

#include "expr/expr_bytecode_vm.hpp"
#include "expr/expr_compressed_reader.hpp"
#include "runtime/cancellation.hpp"
#include "runtime/gpu_compat.hpp"
#include "runtime/gpu_device_profile.hpp"
#include "runtime/prim_compat.hpp"
#include "runtime/runtime_policy.hpp"
#include "runtime/scratch_arena_pool.hpp"
#include "storage/column_store_internal.hpp"
#include "tenzza_primitives_api.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace tenzza::jit {
uint64_t EstimateExprStaticDomainBoundWithLiterals(const FusedExprIR &expr,
                                                   const std::vector<FusedColDesc> &cols,
                                                   const std::vector<FusedColBounds> &bounds,
                                                   const FusedAggLiteralPack *literals);

namespace {

using StoreSegDesc = tenzza::storage::internal::FixedCompSegDesc;
static_assert(sizeof(StoreSegDesc) == 88u, "FixedCompSegDesc size mismatch with JIT struct");
static_assert(offsetof(StoreSegDesc, row_start) == 0u, "FixedCompSegDesc::row_start offset");
static_assert(offsetof(StoreSegDesc, row_count) == 8u, "FixedCompSegDesc::row_count offset");
static_assert(offsetof(StoreSegDesc, encoding) == 12u, "FixedCompSegDesc::encoding offset");
static_assert(offsetof(StoreSegDesc, src_width) == 16u, "FixedCompSegDesc::src_width offset");
static_assert(offsetof(StoreSegDesc, is_signed) == 17u, "FixedCompSegDesc::is_signed offset");
static_assert(offsetof(StoreSegDesc, seg_has_null) == 18u, "FixedCompSegDesc::seg_has_null offset");
static_assert(offsetof(StoreSegDesc, valid_kind) == 19u, "FixedCompSegDesc::valid_kind offset");
static_assert(offsetof(StoreSegDesc, const_val) == 24u, "FixedCompSegDesc::const_val offset");
static_assert(offsetof(StoreSegDesc, payload_off) == 48u, "FixedCompSegDesc::payload_off offset");
static_assert(offsetof(StoreSegDesc, aux_off) == 60u, "FixedCompSegDesc::aux_off offset");
static_assert(offsetof(StoreSegDesc, entry_count) == 64u, "FixedCompSegDesc::entry_count offset");
static_assert(offsetof(StoreSegDesc, rle_prefix_off) == 68u, "FixedCompSegDesc::rle_prefix_off offset");
static_assert(offsetof(StoreSegDesc, valid_off) == 72u, "FixedCompSegDesc::valid_off offset");

constexpr size_t kAlign = 256u;

inline size_t AlignUp(size_t n, size_t a = kAlign) { return (n + a - 1u) & ~(a - 1u); }

inline bool HipFail(hipError_t e) {
    if (e == hipSuccess) return false;
    (void)hipGetLastError();
    return true;
}

inline uint64_t NextPow2(uint64_t v) {
    if (v <= 1ULL) return 1ULL;
    --v;
    v |= v >> 1u; v |= v >> 2u; v |= v >> 4u; v |= v >> 8u; v |= v >> 16u; v |= v >> 32u;
    return v + 1ULL;
}

inline uint64_t PrevPow2(uint64_t v) {
    if (v <= 1ULL) return 1ULL;
    const uint64_t np = NextPow2(v);
    return (np == v) ? v : (np >> 1u);
}

inline uint32_t GridFor(uint64_t n, uint32_t max_blocks = 65535u) {
    if (n == 0ULL) return 1u;
    const uint64_t b = (n + kFusedBlockThreads - 1ULL) / kFusedBlockThreads;
    return static_cast<uint32_t>(b > max_blocks ? max_blocks : b);
}

inline uint32_t HardwareGridCap(const tenzza::runtime::hw::GpuDeviceProfile &prof) {
    return std::max<uint32_t>(256u, prof.multiprocessor_count * 8u);
}

inline bool IsScalarColDType(int32_t dt) {
    return (dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_BOOL) || dt == TENZZA_DTYPE_I128;
}

inline bool IsKeyFixedDType(int32_t dt) {
    return dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_BOOL;
}

// ---------------------------------------------------------------------------
// Immortal Event Fence Pool & RAII Guards
// ---------------------------------------------------------------------------

struct FusedFenceEventPool {
    std::mutex mu;
    std::unordered_map<int, std::vector<hipEvent_t>> free_events;

    hipEvent_t Acquire(int dev) {
        {
            std::lock_guard<std::mutex> lk(mu);
            auto &v = free_events[dev];
            if (!v.empty()) {
                hipEvent_t ev = v.back();
                v.pop_back();
                return ev;
            }
        }
        hipEvent_t ev = nullptr;
        if (HipFail(hipEventCreateWithFlags(&ev, hipEventDisableTiming))) return nullptr;
        return ev;
    }

    void Release(int dev, hipEvent_t ev) {
        if (!ev) return;
        std::lock_guard<std::mutex> lk(mu);
        auto &v = free_events[dev];
        if (v.size() < 32u) v.push_back(ev);
        else (void)hipEventDestroy(ev);
    }
};

FusedFenceEventPool &FencePool() {
    static FusedFenceEventPool *const pool = new FusedFenceEventPool();
    return *pool;
}

struct StreamFenceGuard {
    int dev = -1;
    hipEvent_t ev_def = nullptr;
    hipEvent_t ev_caller = nullptr;

    bool Wait(hipStream_t stream, hipStream_t caller_stream, int device_id) {
        dev = device_id;
        ev_def = FencePool().Acquire(dev);
        if (!ev_def || HipFail(hipEventRecord(ev_def, nullptr)) ||
            HipFail(hipStreamWaitEvent(stream, ev_def, 0u))) {
            return false;
        }
        if (caller_stream != nullptr && caller_stream != stream) {
            ev_caller = FencePool().Acquire(dev);
            if (!ev_caller || HipFail(hipEventRecord(ev_caller, caller_stream)) ||
                HipFail(hipStreamWaitEvent(stream, ev_caller, 0u))) {
                return false;
            }
        }
        return true;
    }

    ~StreamFenceGuard() {
        if (ev_caller) FencePool().Release(dev, ev_caller);
        if (ev_def) FencePool().Release(dev, ev_def);
    }
};

struct DeviceRestoreGuard {
    int prev = -1;
    bool restore = false;
    ~DeviceRestoreGuard() {
        if (restore) (void)hipSetDevice(prev);
    }
};

struct StreamSyncGuard {
    hipStream_t stream = nullptr;
    bool active = false;
    void Arm(hipStream_t s) { stream = s; active = true; }
    void Disarm() { active = false; }
    ~StreamSyncGuard() {
        if (active && stream != nullptr) (void)hipStreamSynchronize(stream);
    }
};

struct FusedDeviceBuf {
    void *ptr = nullptr;
    size_t bytes = 0u;
    int32_t dev = 0;

    FusedDeviceBuf() = default;
    FusedDeviceBuf(const FusedDeviceBuf &) = delete;
    FusedDeviceBuf &operator=(const FusedDeviceBuf &) = delete;
    ~FusedDeviceBuf() { Reset(); }

    bool Alloc(size_t nbytes, int32_t device_id) {
        Reset();
        const size_t req = (nbytes == 0u) ? kAlign : AlignUp(nbytes);
        void *p = nullptr;
        if (tenzza_device_alloc(static_cast<uint64_t>(req), &p, device_id) != TENZZA_PRIM_OK || !p) {
            return false;
        }
        ptr = p;
        bytes = req;
        dev = device_id;
        return true;
    }

    void Reset() {
        if (ptr) {
            (void)tenzza_device_free(ptr, dev);
            ptr = nullptr;
        }
        bytes = 0u;
    }

    template <typename T>
    T *As() const { return static_cast<T *>(ptr); }
};

struct BumpAlloc {
    uint8_t *base = nullptr;
    size_t cap = 0u;
    size_t off = 0u;
    BumpAlloc(uint8_t *b, size_t c) : base(b), cap(c), off(0u) {}

    template <typename T>
    T *Alloc(size_t count) {
        const size_t need = AlignUp(count * sizeof(T));
        if (need > cap - off) return nullptr;
        T *p = reinterpret_cast<T *>(base + off);
        off += need;
        return p;
    }

    void *AllocBytes(size_t nbytes) {
        const size_t need = AlignUp(nbytes);
        if (need > cap - off) return nullptr;
        void *p = base + off;
        off += need;
        return p;
    }
};

struct FusedFilterStatusDev {
    uint64_t popcount;
    uint32_t flags[2]; // [0]=ovf, [1]=fb
};

// ---------------------------------------------------------------------------
// Variable-Length KernelCols Staging Helper (Zero 32-Col / 12-Comp Ceiling!)
// ---------------------------------------------------------------------------

size_t KernelColsStageBytes(const FusedKernelColsHost &h) {
    const size_t flat_n = std::max<size_t>(1u, h.flat.size());
    const size_t comp_n = std::max<size_t>(1u, h.comp.size());
    const size_t af_n = std::max<size_t>(1u, h.agg_filter.size());
    return AlignUp(sizeof(FusedKernelCols)) + AlignUp(flat_n * sizeof(FusedFlatColArg)) +
           AlignUp(comp_n * sizeof(FusedCompColArg)) + AlignUp(af_n * sizeof(const uint64_t *));
}

bool StageKernelColsToDevice(const FusedKernelColsHost &h, BumpAlloc &ba, uint8_t *h_stage,
                             size_t &h_off, hipStream_t stream, FusedKernelCols *&d_kcols_out) {
    const size_t flat_n = std::max<size_t>(1u, h.flat.size());
    const size_t comp_n = std::max<size_t>(1u, h.comp.size());
    const size_t af_n = std::max<size_t>(1u, h.agg_filter.size());
    const size_t flat_bytes = flat_n * sizeof(FusedFlatColArg);
    const size_t comp_bytes = comp_n * sizeof(FusedCompColArg);
    const size_t af_bytes = af_n * sizeof(const uint64_t *);

    auto *d_flat = ba.Alloc<FusedFlatColArg>(flat_n);
    auto *d_comp = ba.Alloc<FusedCompColArg>(comp_n);
    auto *d_af = ba.Alloc<const uint64_t *>(af_n);
    auto *d_hdr = ba.Alloc<FusedKernelCols>(1u);
    if (!d_flat || !d_comp || !d_af || !d_hdr) return false;

    const size_t off_flat = h_off;
    const size_t off_comp = off_flat + AlignUp(flat_bytes);
    const size_t off_af = off_comp + AlignUp(comp_bytes);
    const size_t off_hdr = off_af + AlignUp(af_bytes);
    h_off = off_hdr + AlignUp(sizeof(FusedKernelCols));

    if (!h.flat.empty()) std::memcpy(h_stage + off_flat, h.flat.data(), h.flat.size() * sizeof(FusedFlatColArg));
    else std::memset(h_stage + off_flat, 0, sizeof(FusedFlatColArg));
    if (!h.comp.empty()) std::memcpy(h_stage + off_comp, h.comp.data(), h.comp.size() * sizeof(FusedCompColArg));
    else std::memset(h_stage + off_comp, 0, sizeof(FusedCompColArg));
    if (!h.agg_filter.empty()) std::memcpy(h_stage + off_af, h.agg_filter.data(), h.agg_filter.size() * sizeof(const uint64_t *));
    else std::memset(h_stage + off_af, 0, sizeof(const uint64_t *));

    FusedKernelCols hdr{};
    hdr.d_flat = d_flat;
    hdr.d_comp = d_comp;
    hdr.d_agg_filter = d_af;
    hdr.d_sip_bloom_words = h.d_sip_bloom_words;
    hdr.sip_bloom_num_blocks = h.sip_bloom_num_blocks;
    hdr.sip_min_i64 = h.sip_min_i64;
    hdr.sip_max_i64 = h.sip_max_i64;
    hdr.num_flat = static_cast<uint32_t>(h.flat.size());
    hdr.num_comp = static_cast<uint32_t>(h.comp.size());
    hdr.num_agg_filters = static_cast<uint32_t>(h.agg_filter.size());
    hdr.sip_has_zonemap = h.sip_has_zonemap;
    std::memcpy(h_stage + off_hdr, &hdr, sizeof(FusedKernelCols));

    if (HipFail(hipMemcpyAsync(d_flat, h_stage + off_flat, flat_bytes, hipMemcpyHostToDevice, stream)) ||
        HipFail(hipMemcpyAsync(d_comp, h_stage + off_comp, comp_bytes, hipMemcpyHostToDevice, stream)) ||
        HipFail(hipMemcpyAsync(d_af, h_stage + off_af, af_bytes, hipMemcpyHostToDevice, stream)) ||
        HipFail(hipMemcpyAsync(d_hdr, h_stage + off_hdr, sizeof(FusedKernelCols), hipMemcpyHostToDevice, stream))) {
        return false;
    }
    d_kcols_out = d_hdr;
    return true;
}

// ---------------------------------------------------------------------------
// Host Unified Column Resolver & CSE Deduplicator (FLAT, FIXED_COMP, DictCodeU32, I128)
// ---------------------------------------------------------------------------

struct ResolvedColBuilder {
    uint64_t row_count = 0ULL;
    int32_t device_id = 0;
    FusedAggStructuralIR &ir;
    FusedKernelColsHost &kcols;
    std::vector<FusedColBounds> &bounds;
    std::vector<std::shared_ptr<void>> &pins;

    bool ResolveView(const TenzzaColumnView &v, uint8_t want_dtype, bool is_filter,
                     bool is_payload, uint16_t &unified_out) {
        if (v.d_indexed_row_ids != nullptr || v.row_count != row_count ||
            v.dtype != static_cast<int32_t>(want_dtype) || !IsScalarColDType(v.dtype)) {
            return false;
        }
        if (v.storage_kind != TENZZA_STORAGE_FLAT && v.storage_kind != TENZZA_STORAGE_FIXED_COMP_REF) {
            return false;
        }
        if (v.dtype == TENZZA_DTYPE_I128 && v.storage_kind != TENZZA_STORAGE_FLAT) return false;

        FusedColDesc cd{};
        cd.dtype = want_dtype;
        FusedFlatColArg flat_arg{nullptr, nullptr};
        FusedCompColArg comp_arg{nullptr, nullptr, nullptr, nullptr, 0u, 0u};
        FusedColBounds bnd{};

        if (v.storage_kind == TENZZA_STORAGE_FLAT) {
            if (row_count > 0ULL && v.d_data == nullptr) return false;
            cd.storage_kind = FusedColStorageKind::FlatBitmask;
            cd.has_nulls = (v.has_nulls != 0u && v.d_valid_bits != nullptr) ? 1u : 0u;
            cd.fixed_width = 0u;
            flat_arg.data = v.d_data;
            flat_arg.valid = cd.has_nulls ? static_cast<const void *>(v.d_valid_bits) : nullptr;
        } else {
            if (row_count > 0ULL && device_id != 0) return false;
            if (row_count == 0ULL) {
                cd.storage_kind = FusedColStorageKind::FlatBitmask;
                cd.has_nulls = (v.has_nulls != 0u) ? 1u : 0u;
            } else {
                const uint64_t ref_rows = (v.store_table_rows != 0ULL) ? v.store_table_rows : row_count;
                TenzzaColKey ck{v.store_table_hash, ref_rows, v.store_col_idx, 0u};
                auto entry = tenzza::storage::internal::Store().Find(ck);
                if (!entry) return false;
                auto lazy_flat =
                    (entry->layout == TENZZA_COL_FIXED_COMP)
                        ? tenzza::storage::internal::Store().GetLazyFlat(entry)
                        : nullptr;
                if (entry->layout == TENZZA_COL_FIXED_COMP && entry->fixed_comp && !lazy_flat) {
                    const auto &fc = *entry->fixed_comp;
                    const uint8_t want_w = tenzza::expr::FixedDTypeByteWidth(want_dtype);
                    const bool want_sgn = tenzza::expr::IsSignedIntDType(want_dtype);
                    const bool fc_w_ok =
                        (want_dtype == TENZZA_DTYPE_BOOL)
                            ? (fc.src_width == 1u)
                            : (fc.src_width > 0u && fc.src_width <= want_w &&
                               (fc.is_signed == want_sgn ||
                                (!fc.is_signed && want_sgn && fc.src_width < want_w)));
                    if (fc.total_rows < row_count || fc.num_segs == 0u || !fc.d_segs ||
                        tenzza::expr::IsFloatDType(want_dtype) || !fc_w_ok ||
                        fc.h_segs.size() != fc.num_segs) {
                        return false;
                    }
                    uint8_t enc_mask = 0u;
                    bool any_seg_null = false;
                    uint64_t rle_rows = 0ULL, rle_runs = 0ULL;
                    for (uint32_t s = 0u; s < fc.num_segs; ++s) {
                        const auto &hs = fc.h_segs[s];
                        const uint8_t enc = static_cast<uint8_t>(hs.encoding);
                        if (enc == TENZZA_FIXED_SEG_CONST_ALL_NULL ||
                            hs.valid_kind != TENZZA_VALID_ALL_VALID) {
                            any_seg_null = true;
                        }
                        const bool sw_ok =
                            (enc == TENZZA_FIXED_SEG_CONST_ALL_NULL) ||
                            (want_dtype == TENZZA_DTYPE_BOOL
                                 ? (hs.src_width == 1u || enc == TENZZA_FIXED_SEG_CONST_VAL)
                                 : (hs.src_width > 0u && hs.src_width <= want_w &&
                                    ((hs.is_signed != 0u) == want_sgn ||
                                     (hs.is_signed == 0u && want_sgn && hs.src_width < want_w))));
                        if (!sw_ok) return false;
                        if (enc == TENZZA_FIXED_SEG_RLE) {
                            if (!fc.d_rle_prefix) return false;
                            enc_mask |= kFusedCompEncRle;
                            rle_rows += hs.row_count;
                            rle_runs += hs.entry_count;
                        } else if (enc == TENZZA_FIXED_SEG_CONST_VAL ||
                                   enc == TENZZA_FIXED_SEG_CONST_ALL_NULL) {
                            enc_mask |= kFusedCompEncConst;
                        } else if (enc == TENZZA_FIXED_SEG_UNCOMPRESSED) {
                            enc_mask |= kFusedCompEncUncomp;
                        } else if (enc == TENZZA_FIXED_SEG_BITPACKING) {
                            enc_mask |= kFusedCompEncBp;
                        } else {
                            return false;
                        }
                    }
                    if (rle_runs > 0ULL && rle_runs * 8ULL > rle_rows) return false;
                    cd.storage_kind = FusedColStorageKind::CompressedFixed;
                    cd.has_nulls = (fc.has_null || any_seg_null) ? 1u : 0u;
                    cd.has_delta_for = fc.has_delta_for ? 1u : 0u;
                    cd.comp_enc_mask = enc_mask;
                    comp_arg.d_segs = fc.d_segs;
                    comp_arg.d_payload = fc.d_payload;
                    comp_arg.d_valid = fc.d_valid_bits;
                    comp_arg.d_rle_prefix = fc.d_rle_prefix;
                    comp_arg.num_segs = fc.num_segs;
                    if (fc.has_minmax) {
                        bnd.has_bounds = true;
                        bnd.min_val = fc.min_val;
                        bnd.max_val = fc.max_val;
                    }
                    pins.push_back(std::move(entry));
                } else if (entry->layout == TENZZA_COL_FIXED ||
                           (entry->layout == TENZZA_COL_FIXED_COMP && entry->fixed_comp &&
                            lazy_flat)) {
                    auto ff = (entry->layout == TENZZA_COL_FIXED) ? entry->fixed : std::move(lazy_flat);
                    if (!ff || !ff->d_data || ff->rows < row_count) return false;
                    if (ff->width != 1u && ff->width != 2u && ff->width != 4u && ff->width != 8u) return false;
                    if ((want_dtype == TENZZA_DTYPE_F32 && ff->width != 4u) ||
                        (want_dtype == TENZZA_DTYPE_F64 && ff->width != 8u)) {
                        return false;
                    }
                    const bool hn = (ff->has_null && ff->d_valid != nullptr);
                    cd.storage_kind = hn ? FusedColStorageKind::FlatByteValid
                                         : FusedColStorageKind::FlatBitmask;
                    cd.has_nulls = hn ? 1u : 0u;
                    cd.fixed_width = ff->width;
                    flat_arg.data = ff->d_data;
                    flat_arg.valid = hn ? static_cast<const void *>(ff->d_valid) : nullptr;
                    if (ff->num_blocks > 0u && ff->min_val <= ff->max_val) {
                        bnd.has_bounds = true;
                        bnd.min_val = ff->min_val;
                        bnd.max_val = ff->max_val;
                    }
                    pins.push_back(std::move(entry));
                    pins.push_back(std::move(ff));
                } else {
                    return false;
                }
            }
        }
        return RegisterColumn(cd, flat_arg, comp_arg, bnd, is_filter, is_payload, unified_out);
    }

    bool ResolveDictKeyView(const TenzzaColumnView &v, uint16_t &unified_out,
                            detail::FusedDictKeyMeta &dmeta_out) {
        dmeta_out = detail::FusedDictKeyMeta{};
        if (v.d_indexed_row_ids != nullptr || v.row_count != row_count ||
            v.dtype != TENZZA_DTYPE_VARCHAR) {
            return false;
        }
        FusedColDesc cd{};
        cd.storage_kind = FusedColStorageKind::DictCodeU32;
        cd.dtype = TENZZA_DTYPE_U32;
        FusedFlatColArg flat_arg{nullptr, nullptr};
        FusedCompColArg comp_arg{};
        FusedColBounds bnd{};

        if (v.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF) {
            if (row_count > 0ULL && device_id != 0) return false;
            if (row_count > 0ULL) {
                const uint64_t ref_rows = (v.store_table_rows != 0ULL) ? v.store_table_rows : row_count;
                TenzzaColKey ck{v.store_table_hash, ref_rows, v.store_col_idx, 0u};
                auto entry = tenzza::storage::internal::Store().Find(ck);
                if (!entry || entry->layout != TENZZA_COL_VARCHAR_DICT || !entry->vdict ||
                    entry->vdict->total_rows < row_count || !entry->vdict->d_row_codes) {
                    return false;
                }
                const auto &vd = *entry->vdict;
                cd.has_nulls = (vd.null_rows > 0ULL || v.has_nulls != 0u) ? 1u : 0u;
                flat_arg.data = vd.d_row_codes;
                flat_arg.valid = nullptr;
                bnd.is_dict_card = true;
                bnd.dict_max_code = vd.num_unique;
                dmeta_out.d_dict_bytes = vd.d_dict_bytes;
                dmeta_out.d_dict_off = vd.d_dict_off;
                dmeta_out.d_dict_len = vd.d_dict_len;
                dmeta_out.dict_cardinality = vd.num_unique;
                dmeta_out.code_zero_is_empty = 1u;
                dmeta_out.active = 1u;
                pins.push_back(std::move(entry));
            }
        } else if (v.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) {
            if (v.dict_is_canonical == 0u || v.d_dict_valid_bits != nullptr) return false;
            if (row_count > 0ULL && !v.d_dict_codes) return false;
            cd.has_nulls = (v.has_nulls != 0u || v.d_valid_bits != nullptr) ? 1u : 0u;
            flat_arg.data = v.d_dict_codes;
            flat_arg.valid = v.d_valid_bits;
            bnd.is_dict_card = (v.dict_cardinality > 0u);
            bnd.dict_max_code = (v.dict_cardinality > 0u) ? (v.dict_cardinality - 1u) : 0u;
            dmeta_out.d_dict_bytes = static_cast<const uint8_t *>(v.d_data);
            dmeta_out.d_dict_off = v.d_offs;
            dmeta_out.d_dict_len = v.d_lens;
            dmeta_out.dict_cardinality = v.dict_cardinality;
            dmeta_out.code_zero_is_empty = 0u;
            dmeta_out.active = 1u;
        } else {
            return false;
        }
        return RegisterColumn(cd, flat_arg, comp_arg, bnd, false, true, unified_out);
    }

private:
    bool RegisterColumn(FusedColDesc &cd, const FusedFlatColArg &flat_arg,
                        const FusedCompColArg &comp_arg, const FusedColBounds &bnd,
                        bool is_filter, bool is_payload, uint16_t &unified_out) {
        // Deduplicate against already registered unified columns (cross-stage CSE).
        for (uint32_t i = 0u; i < ir.cols.size(); ++i) {
            auto &ex = ir.cols[i];
            if (ex.storage_kind != cd.storage_kind || ex.dtype != cd.dtype ||
                ex.has_nulls != cd.has_nulls || ex.fixed_width != cd.fixed_width) {
                continue;
            }
            bool same = false;
            if (cd.storage_kind == FusedColStorageKind::CompressedFixed) {
                const auto &ec = kcols.comp[ex.comp_slot];
                same = (ec.d_segs == comp_arg.d_segs && ec.d_payload == comp_arg.d_payload &&
                        ec.d_valid == comp_arg.d_valid && ec.num_segs == comp_arg.num_segs);
            } else {
                same = (kcols.flat[i].data == flat_arg.data && kcols.flat[i].valid == flat_arg.valid);
            }
            if (same) {
                if (is_filter) ex.is_filter_col = 1u;
                if (is_payload) ex.is_payload_col = 1u;
                unified_out = static_cast<uint16_t>(i);
                return true;
            }
        }

        if (ir.cols.size() >= 65534u) return false;
        if (cd.storage_kind == FusedColStorageKind::CompressedFixed) {
            const uint16_t cslot = static_cast<uint16_t>(kcols.comp.size());
            if (cd.has_delta_for != 0u && cslot < kFusedSmemCompCap) {
                if (ir.num_dfor_slots < kFusedMaxDeltaForSlots) {
                    ++ir.num_dfor_slots;
                }
            }
            cd.comp_slot = cslot;
            kcols.comp.push_back(comp_arg);
            ir.num_comp_cols = static_cast<uint16_t>(kcols.comp.size());
        }
        const uint16_t uidx = static_cast<uint16_t>(ir.cols.size());
        cd.is_filter_col = is_filter ? 1u : 0u;
        cd.is_payload_col = is_payload ? 1u : 0u;
        ir.cols.push_back(cd);
        bounds.push_back(bnd);
        kcols.flat.push_back(flat_arg); // Keep 1:1 indexed by unified col idx
        ir.num_cols = static_cast<uint16_t>(ir.cols.size());
        unified_out = uidx;
        return true;
    }
};

struct StageColResolveCtx {
    ResolvedColBuilder *builder = nullptr;
    const TenzzaColumnView *views = nullptr;
    uint32_t num_views = 0u;
    bool is_filter = false;
    bool is_payload = false;
};

bool StageColResolveThunk(void *raw_ctx, uint32_t orig_col_idx, uint8_t want_dtype,
                          uint16_t &unified_out) {
    auto *ctx = static_cast<StageColResolveCtx *>(raw_ctx);
    if (!ctx || !ctx->builder || !ctx->views || orig_col_idx >= ctx->num_views) return false;
    return ctx->builder->ResolveView(ctx->views[orig_col_idx], want_dtype, ctx->is_filter,
                                     ctx->is_payload, unified_out);
}

bool ValidateAggOutputDType(int32_t agg_op, uint8_t input_dtype, int32_t dst_dtype) {
    switch (agg_op) {
    case TENZZA_AGG_OP_COUNT_STAR:
    case TENZZA_AGG_OP_COUNT:
        return tenzza::expr::IsIntegerDType(static_cast<uint8_t>(dst_dtype));
    case TENZZA_AGG_OP_SUM_I128:
    case TENZZA_AGG_OP_SUM_CHECKED_I128:
        return dst_dtype == TENZZA_DTYPE_I128 || dst_dtype == TENZZA_DTYPE_I64 ||
               dst_dtype == TENZZA_DTYPE_F64;
    case TENZZA_AGG_OP_SUM_F64:
    case TENZZA_AGG_OP_AVG:
    case TENZZA_AGG_OP_AVG_CHECKED_I128:
        return dst_dtype == TENZZA_DTYPE_F64 || dst_dtype == TENZZA_DTYPE_F32;
    case TENZZA_AGG_OP_MIN:
    case TENZZA_AGG_OP_MAX:
        return dst_dtype == static_cast<int32_t>(input_dtype) && IsScalarColDType(dst_dtype);
    default:
        return false;
    }
}

void PropagateExternalOverflow(hipStream_t stream, uint32_t *d_ext_ovf) {
    if (!d_ext_ovf) return;
    const uint32_t one = 1u;
    (void)hipMemcpyAsync(d_ext_ovf, &one, sizeof(uint32_t), hipMemcpyHostToDevice, stream);
    (void)hipStreamSynchronize(stream);
}

uint64_t EstimateModeBSoaBytesPerSlot(const FusedAggStructuralIR &ir) {
    uint64_t bps = 0ULL;
    for (uint32_t a = 0u; a < ir.num_aggs; ++a) {
        const auto &ag = ir.aggs[a];
        if (ag.agg_op == TENZZA_AGG_OP_COUNT_STAR || ag.agg_op == TENZZA_AGG_OP_COUNT) {
            bps += 8ULL;
        } else if (ag.agg_op == TENZZA_AGG_OP_SUM_I128 ||
                   (ag.agg_op == TENZZA_AGG_OP_AVG && ag.is_int_avg != 0u) ||
                   ((ag.agg_op == TENZZA_AGG_OP_MIN || ag.agg_op == TENZZA_AGG_OP_MAX) &&
                    ag.input_dtype == TENZZA_DTYPE_I128)) {
            bps += 32ULL;
        } else {
            bps += 16ULL;
        }
    }
    return bps;
}

size_t EstimateModeBSoaBytes(const FusedAggStructuralIR &ir, uint64_t total_slots) {
    const size_t s = static_cast<size_t>(total_slots);
    size_t tot = 0u;
    for (uint32_t a = 0u; a < ir.num_aggs; ++a) {
        const auto &ag = ir.aggs[a];
        if (ag.agg_op == TENZZA_AGG_OP_COUNT_STAR || ag.agg_op == TENZZA_AGG_OP_COUNT) {
            tot += AlignUp(s * sizeof(uint64_t));
        } else if (ag.agg_op == TENZZA_AGG_OP_SUM_I128 ||
                   (ag.agg_op == TENZZA_AGG_OP_AVG && ag.is_int_avg != 0u) ||
                   ((ag.agg_op == TENZZA_AGG_OP_MIN || ag.agg_op == TENZZA_AGG_OP_MAX) &&
                    ag.input_dtype == TENZZA_DTYPE_I128)) {
            tot += 4u * AlignUp(s * sizeof(uint64_t));
        } else {
            tot += 2u * AlignUp(s * sizeof(uint64_t));
        }
    }
    return tot + kAlign;
}

bool AllocInitModeBSoa(const FusedAggStructuralIR &ir, uint64_t total_slots, BumpAlloc &ba,
                       hipStream_t stream, FusedAggSoaDev &soa_out) {
    soa_out = FusedAggSoaDev{};
    const size_t s = static_cast<size_t>(total_slots);
    const size_t z_start = ba.off;
    for (uint32_t a = 0u; a < ir.num_aggs; ++a) {
        const auto &ag = ir.aggs[a];
        auto &p = soa_out.ptrs[a];
        if (ag.agg_op == TENZZA_AGG_OP_COUNT_STAR || ag.agg_op == TENZZA_AGG_OP_COUNT) {
            p.u64_a = ba.Alloc<uint64_t>(s);
            if (!p.u64_a) return false;
        } else if (ag.agg_op == TENZZA_AGG_OP_SUM_I128 ||
                   (ag.agg_op == TENZZA_AGG_OP_AVG && ag.is_int_avg != 0u) ||
                   ((ag.agg_op == TENZZA_AGG_OP_MIN || ag.agg_op == TENZZA_AGG_OP_MAX) &&
                    ag.input_dtype == TENZZA_DTYPE_I128)) {
            p.u64_a = ba.Alloc<uint64_t>(s);
            p.u64_b = ba.Alloc<uint64_t>(s);
            p.u64_c = ba.Alloc<uint64_t>(s);
            p.u64_d = ba.Alloc<uint64_t>(s);
            if (!p.u64_a || !p.u64_b || !p.u64_c || !p.u64_d) return false;
        } else if (ag.agg_op == TENZZA_AGG_OP_SUM_F64 || ag.agg_op == TENZZA_AGG_OP_AVG) {
            p.f64_a = ba.Alloc<double>(s);
            p.u64_b = ba.Alloc<uint64_t>(s);
            if (!p.f64_a || !p.u64_b) return false;
        } else {
            if (ag.agg_op == TENZZA_AGG_OP_MAX) {
                p.u64_a = ba.Alloc<uint64_t>(s);
                if (!p.u64_a) return false;
            }
            p.u64_b = ba.Alloc<uint64_t>(s);
            if (!p.u64_b) return false;
        }
    }
    const size_t z_end = ba.off;
    if (z_end > z_start && HipFail(hipMemsetAsync(ba.base + z_start, 0x00, z_end - z_start, stream))) {
        return false;
    }
    const size_t ff_start = ba.off;
    for (uint32_t a = 0u; a < ir.num_aggs; ++a) {
        if (ir.aggs[a].agg_op == TENZZA_AGG_OP_MIN && ir.aggs[a].input_dtype != TENZZA_DTYPE_I128) {
            soa_out.ptrs[a].u64_a = ba.Alloc<uint64_t>(s);
            if (!soa_out.ptrs[a].u64_a) return false;
        }
    }
    const size_t ff_end = ba.off;
    if (ff_end > ff_start && HipFail(hipMemsetAsync(ba.base + ff_start, 0xFF, ff_end - ff_start, stream))) {
        return false;
    }
    return true;
}

detail::FusedSampleNdvOutcome SamplePlainKeysNdv(const FusedAggStructuralIR &ir,
                                                 const FusedKernelColsHost &h_kcols,
                                                 const uint64_t *d_global_filter, uint64_t rows,
                                                 hipStream_t caller_stream, int32_t device_id) {
    detail::FusedSampleNdvOutcome out{};
    detail::FusedSamplePlan h_plan{};
    h_plan.num_keys = ir.num_keys;
    for (uint32_t k = 0u; k < ir.num_keys; ++k) {
        const uint16_t ucol = ir.keys[k].unified_col_idx;
        if (ucol >= ir.cols.size()) return out;
        const FusedColDesc &cd = ir.cols[ucol];
        auto &ka = h_plan.keys[k];
        ka.storage_kind = cd.storage_kind;
        ka.dtype = cd.dtype;
        ka.has_nulls = cd.has_nulls;
        ka.fixed_width = cd.fixed_width;
        if (cd.storage_kind == FusedColStorageKind::CompressedFixed) {
            ka.comp = h_kcols.comp[cd.comp_slot];
        } else {
            ka.flat = h_kcols.flat[ucol];
        }
    }

    constexpr size_t kScratchU32 = static_cast<size_t>(detail::kFusedSampleHtSlots) + 64u;
    const size_t scratch_bytes = AlignUp(kScratchU32 * sizeof(uint32_t));
    const size_t stage_bytes = AlignUp(sizeof(detail::FusedSamplePlan)) + scratch_bytes + kAlign;
    const size_t host_bytes = std::max<size_t>(4096u, AlignUp(sizeof(detail::FusedSamplePlan)) + kAlign);
    auto lease = tenzza::runtime::arena_pool::ArenaPool().Acquire(
        tenzza::runtime::arena_pool::ExecLane::FAST, stage_bytes, device_id);
    if (!lease || !lease.Ensure(stage_bytes, host_bytes, device_id)) return out;
    hipStream_t stream = lease.stream();
    StreamFenceGuard fence;
    if (!fence.Wait(stream, caller_stream, device_id)) return out;

    BumpAlloc ba(lease.d_base(), lease.d_cap());
    auto *d_plan = ba.Alloc<detail::FusedSamplePlan>(1u);
    auto *d_scratch = ba.Alloc<uint32_t>(kScratchU32);
    if (!d_plan || !d_scratch) return out;
    uint32_t *d_ht = d_scratch;
    uint32_t *d_out = d_scratch + detail::kFusedSampleHtSlots;

    uint8_t *h_stage = lease.h_meta();
    const size_t off_out = AlignUp(sizeof(detail::FusedSamplePlan));
    std::memcpy(h_stage, &h_plan, sizeof(detail::FusedSamplePlan));
    if (HipFail(hipMemcpyAsync(d_plan, h_stage, sizeof(detail::FusedSamplePlan), hipMemcpyHostToDevice, stream)) ||
        HipFail(hipMemsetAsync(d_scratch, 0, (detail::kFusedSampleHtSlots + 6u) * sizeof(uint32_t), stream))) {
        return out;
    }
    detail::LaunchFusedSampleKeysNdv(stream, d_plan, d_global_filter, rows, d_ht, d_out);
    uint32_t h_res[6]{};
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(h_stage + off_out, d_out, sizeof(h_res), hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return out;
    }
    std::memcpy(h_res, h_stage + off_out, sizeof(h_res));
    return detail::EvaluateSampleNdvCounters(h_res);
}

// Materializes a dictionary-coded key column's G group strings from unpacked uint32_t codes.
TenzzaAggStatus MaterializeDictKeyVarchar(hipStream_t stream, uint8_t *h_stage,
                                          const uint32_t *d_codes, uint64_t out_groups,
                                          const detail::FusedDictKeyMeta &dm,
                                          TenzzaColumnView &dst, int32_t device_id,
                                          uint64_t vram_budget, size_t &peak_bytes) {
    if (!dst.d_offs) return TENZZA_AGG_ERR_INVALID_ARG;
    const size_t scan_count = static_cast<size_t>(out_groups) + 1u;
    size_t temp_bytes = 0u;
    if (HipFail(tenzza::runtime::prim::ExclusiveSum(
            nullptr, temp_bytes, static_cast<const uint32_t *>(nullptr),
            static_cast<uint32_t *>(nullptr), scan_count, nullptr))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    const size_t need = AlignUp(sizeof(detail::FusedDictKeyStatusDev)) +
                        AlignUp(scan_count * sizeof(uint32_t)) +
                        AlignUp(temp_bytes == 0u ? kAlign : temp_bytes) + kAlign;
    if (vram_budget > 0ULL && static_cast<uint64_t>(need) > vram_budget) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    FusedDeviceBuf scratch;
    if (!scratch.Alloc(need, device_id)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    peak_bytes += scratch.bytes;

    BumpAlloc ba(scratch.As<uint8_t>(), scratch.bytes);
    auto *d_st = ba.Alloc<detail::FusedDictKeyStatusDev>(1u);
    auto *d_lens = ba.Alloc<uint32_t>(scan_count);
    void *d_temp = ba.AllocBytes(temp_bytes == 0u ? kAlign : temp_bytes);
    if (!d_st || !d_lens || !d_temp) return TENZZA_AGG_ERR_DEVICE_ALLOC;

    StreamSyncGuard sg;
    sg.Arm(stream);
    if (HipFail(hipMemsetAsync(d_st, 0, sizeof(detail::FusedDictKeyStatusDev), stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    const uint32_t grid = GridFor(out_groups + 1ULL);
    detail::LaunchFusedDictKeyLens(stream, grid, d_codes, out_groups, dm.d_dict_off, dm.d_dict_len,
                                   dm.dict_cardinality, dm.code_zero_is_empty, d_lens, dst.d_lens, d_st);
    size_t exec_temp = temp_bytes;
    if (HipFail(hipGetLastError()) ||
        HipFail(tenzza::runtime::prim::ExclusiveSum(d_temp, exec_temp, d_lens, dst.d_offs,
                                                    scan_count, stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    detail::FusedDictKeyStatusDev h_st{};
    if (HipFail(hipMemcpyAsync(h_stage, d_st, sizeof(h_st), hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    sg.Disarm();
    std::memcpy(&h_st, h_stage, sizeof(h_st));
    const uint64_t total_bytes = static_cast<uint64_t>(h_st.total_bytes);
    if (dst.byte_count > 0ULL && total_bytes > dst.byte_count) {
        return TENZZA_AGG_ERR_BUFFER_TOO_SMALL;
    }
    if (total_bytes > 0ULL) {
        if (!dst.d_data) return TENZZA_AGG_ERR_INVALID_ARG;
        sg.Arm(stream);
        detail::LaunchFusedDictKeyCopy(stream, GridFor(out_groups), d_codes, out_groups,
                                       dm.d_dict_bytes, dm.d_dict_off, d_lens, dst.d_offs,
                                       dm.dict_cardinality, dm.code_zero_is_empty,
                                       static_cast<uint8_t *>(dst.d_data));
        if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        sg.Disarm();
    }
    dst.row_count = out_groups;
    dst.byte_count = total_bytes;
    dst.has_nulls = (h_st.any_null != 0u) ? 1u : 0u;
    return TENZZA_AGG_OK;
}

// Persistent grouped HT state shared across host-level 8-agg chunks (> 8 grouped aggs) so all
// chunks probe identical group slots and write outputs in 100% deterministic aligned group order!
struct SharedGroupedHtState {
    bool initialized = false;
    bool is_128 = false;
    uint32_t extra_slots = 0u;
    uint64_t ht_cap = 0ULL;
    uint32_t out_groups = 0u;
    FusedDeviceBuf key_ht_buf;
    FusedDeviceBuf occ_buf;
    uint64_t *d_ht_k0 = nullptr;
    uint64_t *d_ht_k1 = nullptr;
    uint64_t *d_ht_k2 = nullptr;
    uint32_t *d_ht_rep = nullptr;
};

// Executes one single-kernel batch (<=16 ungrouped or <=8 grouped aggs).
// When `shared_ht != nullptr && shared_ht->initialized`, reuses the pre-populated global HT &
// `d_occ_slots` for grouped chunks 1..B-1 (zero key re-hashing, guaranteed identical group order).
TenzzaAggStatus RunSingleBatchE5FusedAgg(
    const FusedAggPlan &fplan,
    TenzzaAggResultDesc *result_inout,
    int32_t device_id,
    SharedGroupedHtState *shared_ht_or_null,
    bool emit_keys_and_rep,
    bool *out_handled) {
    *out_handled = false;
    const TenzzaTableDesc *input_table = fplan.input_table;
    const TenzzaAggPlanDesc *plan = fplan.plan;
    const TenzzaAggFusedExprInput *fused_expr_or_null = fplan.fused_expr_or_null;

    if (!input_table || !plan || !result_inout || !plan->aggs || !result_inout->out_agg_cols) {
        return TENZZA_AGG_OK;
    }
    if (fused_expr_or_null != nullptr && fused_expr_or_null->flags != 0u) return TENZZA_AGG_OK;
    if (plan->has_limit != 0u || plan->num_keys > kFusedMaxGroupedKeys || plan->num_aggs == 0u) {
        return TENZZA_AGG_OK;
    }
    if (plan->num_keys == 0u) {
        if (plan->num_aggs > kFusedMaxUngroupedAggs) return TENZZA_AGG_OK;
        if (plan->variant_hint != TENZZA_AGG_VARIANT_AUTO &&
            plan->variant_hint != TENZZA_AGG_VARIANT_A0_TREE_RLE) {
            return TENZZA_AGG_OK;
        }
        if (result_inout->capacity_groups < 1ULL) return TENZZA_AGG_OK;
    } else {
        if (plan->num_aggs > kFusedMaxGroupedAggs || !plan->keys) return TENZZA_AGG_OK;
        if (plan->variant_hint != TENZZA_AGG_VARIANT_AUTO) return TENZZA_AGG_OK;
        if (emit_keys_and_rep && result_inout->d_rep_row_ids_out != nullptr &&
            result_inout->out_key_cols == nullptr) {
            return TENZZA_AGG_OK;
        }
    }

    const uint64_t rows = input_table->row_count;
    if (rows < FusedAggMinRowsThreshold() || rows >= static_cast<uint64_t>(detail::kFusedEmptyRow)) {
        return TENZZA_AGG_OK;
    }
    if (input_table->num_cols > 0u && !input_table->cols) return TENZZA_AGG_OK;

    if (tenzza::runtime::IsActiveThreadCancelled()) {
        *out_handled = true;
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    // Extract effective filter / key / aggregate expression programs.
    const TenzzaExprProgramDesc *fprog =
        fused_expr_or_null ? fused_expr_or_null->filter_prog_or_null : nullptr;
    const TenzzaColumnView *fcols =
        (fused_expr_or_null && fused_expr_or_null->filter_cols_or_null)
            ? fused_expr_or_null->filter_cols_or_null
            : input_table->cols;
    const uint32_t fnum_cols =
        (fused_expr_or_null && fused_expr_or_null->filter_cols_or_null)
            ? fused_expr_or_null->num_filter_cols
            : input_table->num_cols;
    if (fprog != nullptr && (fprog->collation_is_non_binary != 0u || fprog->output_dtype != TENZZA_DTYPE_BOOL)) {
        return TENZZA_AGG_OK;
    }

    const TenzzaExprProgramDesc *kprogs[kFusedMaxGroupedKeys]{};
    const TenzzaColumnView *kcols_v[kFusedMaxGroupedKeys]{};
    uint32_t knum_cols[kFusedMaxGroupedKeys]{};
    for (uint32_t k = 0u; k < plan->num_keys; ++k) {
        if (plan->keys[k].collation_is_non_binary != 0u) return TENZZA_AGG_OK;
        if (fused_expr_or_null && fused_expr_or_null->key_progs_or_null &&
            fused_expr_or_null->key_progs_or_null[k] != nullptr) {
            kprogs[k] = fused_expr_or_null->key_progs_or_null[k];
            const bool cust = fused_expr_or_null->key_prog_cols_or_null &&
                              fused_expr_or_null->key_prog_cols_or_null[k] != nullptr;
            kcols_v[k] = cust ? fused_expr_or_null->key_prog_cols_or_null[k] : input_table->cols;
            knum_cols[k] = (cust && fused_expr_or_null->key_prog_num_cols_or_null)
                               ? fused_expr_or_null->key_prog_num_cols_or_null[k]
                               : input_table->num_cols;
        } else if (plan->keys[k].is_expr != 0u) {
            kprogs[k] = plan->keys[k].expr_program_or_null;
            kcols_v[k] = input_table->cols;
            knum_cols[k] = input_table->num_cols;
        }
        if (kprogs[k] != nullptr && kprogs[k]->collation_is_non_binary != 0u) return TENZZA_AGG_OK;
    }

    const TenzzaExprProgramDesc *aprogs[kFusedMaxUngroupedAggs]{};
    const TenzzaColumnView *acols_v[kFusedMaxUngroupedAggs]{};
    uint32_t anum_cols[kFusedMaxUngroupedAggs]{};
    for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
        const TenzzaAggSpec &as = plan->aggs[a];
        if (as.collation_is_non_binary != 0u || as.val_transform != TENZZA_AGG_VAL_IDENTITY) {
            return TENZZA_AGG_OK;
        }
        if (as.agg_op != TENZZA_AGG_OP_COUNT_STAR && as.agg_op != TENZZA_AGG_OP_COUNT &&
            as.agg_op != TENZZA_AGG_OP_SUM_I128 && as.agg_op != TENZZA_AGG_OP_SUM_F64 &&
            as.agg_op != TENZZA_AGG_OP_AVG && as.agg_op != TENZZA_AGG_OP_MIN &&
            as.agg_op != TENZZA_AGG_OP_MAX && as.agg_op != TENZZA_AGG_OP_SUM_CHECKED_I128 &&
            as.agg_op != TENZZA_AGG_OP_AVG_CHECKED_I128) {
            return TENZZA_AGG_OK;
        }
        if (as.has_filter_mask != 0u && as.d_filter_bitmask_or_null == nullptr && rows > 0ULL) {
            return TENZZA_AGG_OK;
        }
        if (as.agg_op != TENZZA_AGG_OP_COUNT_STAR) {
            if (fused_expr_or_null && fused_expr_or_null->agg_progs_or_null &&
                fused_expr_or_null->agg_progs_or_null[a] != nullptr) {
                aprogs[a] = fused_expr_or_null->agg_progs_or_null[a];
                const bool cust = fused_expr_or_null->agg_prog_cols_or_null &&
                                  fused_expr_or_null->agg_prog_cols_or_null[a] != nullptr;
                acols_v[a] = cust ? fused_expr_or_null->agg_prog_cols_or_null[a] : input_table->cols;
                anum_cols[a] = (cust && fused_expr_or_null->agg_prog_num_cols_or_null)
                                   ? fused_expr_or_null->agg_prog_num_cols_or_null[a]
                                   : input_table->num_cols;
            } else if (as.has_expr_input != 0u) {
                aprogs[a] = as.expr_input_or_null;
                acols_v[a] = input_table->cols;
                anum_cols[a] = input_table->num_cols;
            }
            if (aprogs[a] != nullptr && aprogs[a]->collation_is_non_binary != 0u) return TENZZA_AGG_OK;
        }
    }

    // Build unified structural IR + CSE columns + literal constant pool.
    FusedAggStructuralIR ir{};
    ir.has_global_filter_bits = (plan->d_global_filter_bitmask_or_null != nullptr) ? 1u : 0u;
    ir.num_keys = static_cast<uint8_t>(plan->num_keys);
    ir.num_aggs = static_cast<uint8_t>(plan->num_aggs);

    FusedKernelColsHost h_kcols{};
    h_kcols.agg_filter.assign(plan->num_aggs, nullptr);
    FusedAggLiteralPack literals{};
    std::vector<FusedColBounds> col_bounds;
    std::vector<std::shared_ptr<void>> pins;
    ResolvedColBuilder resolver{rows, device_id, ir, h_kcols, col_bounds, pins};

    // Optional SIP Blocked Bloom + ZoneMap pushdown resolution (fuses inside scan+filter pass).
    // Never accept VARCHAR / DictCodeU32 here because join_bloom_build hashes UTF-8 bytes.
    if (fplan.d_sip_bloom_words_or_null != nullptr && fplan.sip_bloom_num_blocks > 0ULL) {
        if (fplan.sip_key_col_idx >= input_table->num_cols) return TENZZA_AGG_OK;
        const TenzzaColumnView &sv = input_table->cols[fplan.sip_key_col_idx];
        if (!IsScalarColDType(sv.dtype)) return TENZZA_AGG_OK;
        uint16_t sip_ucol = kFusedInvalidColIdx;
        if (!resolver.ResolveView(sv, static_cast<uint8_t>(sv.dtype), true, false, sip_ucol)) {
            return TENZZA_AGG_OK;
        }
        ir.has_sip_bloom = 1u;
        ir.sip_unified_col_idx = sip_ucol;
        h_kcols.d_sip_bloom_words = fplan.d_sip_bloom_words_or_null;
        h_kcols.sip_bloom_num_blocks = fplan.sip_bloom_num_blocks;
        h_kcols.sip_has_zonemap =
            (fplan.sip_has_zonemap != 0u &&
             tenzza::expr::IsSignedIntDType(static_cast<uint8_t>(sv.dtype)))
                ? 1u
                : 0u;
        h_kcols.sip_min_i64 = fplan.sip_min_i64;
        h_kcols.sip_max_i64 = fplan.sip_max_i64;
    }

    if (fprog != nullptr) {
        StageColResolveCtx rctx{&resolver, fcols, fnum_cols, true, false};
        if (!LowerExprToFusedIR(*fprog, fnum_cols, true, &StageColResolveThunk, &rctx,
                                literals, ir.filter_expr)) {
            return TENZZA_AGG_OK;
        }
        ir.has_filter_prog = 1u;
    }

    uint64_t key_static_ndv[kFusedMaxGroupedKeys]{};
    detail::FusedDictKeyMeta dict_key_meta[kFusedMaxGroupedKeys]{};
    bool dict_key_out_varchar[kFusedMaxGroupedKeys]{};
    for (uint32_t k = 0u; k < plan->num_keys; ++k) {
        auto &ki = ir.keys[k];
        if (kprogs[k] != nullptr) {
            StageColResolveCtx rctx{&resolver, kcols_v[k], knum_cols[k], false, true};
            if (!LowerExprToFusedIR(*kprogs[k], knum_cols[k], false, &StageColResolveThunk, &rctx,
                                    literals, ki.expr)) {
                return TENZZA_AGG_OK;
            }
            if (!IsKeyFixedDType(ki.expr.output_dtype)) return TENZZA_AGG_OK;
            ki.is_expr = 1u;
            ki.dtype = ki.expr.output_dtype;
            ki.nullable = 1u;
            key_static_ndv[k] = EstimateExprStaticDomainBoundWithLiterals(ki.expr, ir.cols, col_bounds, &literals);
        } else {
            if (plan->keys[k].col_idx >= input_table->num_cols) return TENZZA_AGG_OK;
            const TenzzaColumnView &cv = input_table->cols[plan->keys[k].col_idx];
            if (cv.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF ||
                cv.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) {
                uint16_t ucol = kFusedInvalidColIdx;
                if (!resolver.ResolveDictKeyView(cv, ucol, dict_key_meta[k])) return TENZZA_AGG_OK;
                ki.is_expr = 0u;
                ki.is_dict_code = 1u;
                ki.dtype = TENZZA_DTYPE_U32;
                ki.nullable = ir.cols[ucol].has_nulls;
                ki.unified_col_idx = ucol;
                if (col_bounds[ucol].is_dict_card) {
                    const uint64_t card = static_cast<uint64_t>(col_bounds[ucol].dict_max_code) + 2ULL;
                    if (card <= 262144ULL) key_static_ndv[k] = card;
                }
            } else {
                if (!IsKeyFixedDType(cv.dtype)) return TENZZA_AGG_OK;
                uint16_t ucol = kFusedInvalidColIdx;
                if (!resolver.ResolveView(cv, static_cast<uint8_t>(cv.dtype), false, true, ucol)) {
                    return TENZZA_AGG_OK;
                }
                ki.is_expr = 0u;
                ki.dtype = static_cast<uint8_t>(cv.dtype);
                ki.nullable = ir.cols[ucol].has_nulls;
                ki.unified_col_idx = ucol;
                if (col_bounds[ucol].has_bounds && col_bounds[ucol].max_val >= col_bounds[ucol].min_val) {
                    const uint64_t sp = static_cast<uint64_t>(col_bounds[ucol].max_val) -
                                        static_cast<uint64_t>(col_bounds[ucol].min_val) + 1ULL;
                    if (sp <= 262144ULL) key_static_ndv[k] = sp;
                } else if (ki.dtype == TENZZA_DTYPE_BOOL) {
                    key_static_ndv[k] = 2ULL;
                } else if (ki.dtype == TENZZA_DTYPE_I8 || ki.dtype == TENZZA_DTYPE_U8) {
                    key_static_ndv[k] = 256ULL;
                }
            }
        }
        if (emit_keys_and_rep && result_inout->out_key_cols != nullptr) {
            const TenzzaColumnView &okv = result_inout->out_key_cols[k];
            if (ki.is_dict_code != 0u) {
                if (okv.storage_kind != TENZZA_STORAGE_FLAT) return TENZZA_AGG_OK;
                if (okv.dtype == TENZZA_DTYPE_VARCHAR) {
                    if (result_inout->capacity_groups > 0ULL && okv.d_offs == nullptr) return TENZZA_AGG_OK;
                    dict_key_out_varchar[k] = true;
                } else if (okv.dtype == TENZZA_DTYPE_U32) {
                    if (result_inout->capacity_groups > 0ULL && okv.d_data == nullptr) return TENZZA_AGG_OK;
                } else {
                    return TENZZA_AGG_OK;
                }
            } else {
                if (okv.storage_kind != TENZZA_STORAGE_FLAT || okv.dtype != static_cast<int32_t>(ki.dtype) ||
                    (result_inout->capacity_groups > 0ULL && okv.d_data == nullptr)) {
                    return TENZZA_AGG_OK;
                }
            }
        }
    }

    uint64_t key_bias_u64[kFusedMaxGroupedKeys]{};
    if (plan->num_keys > 0u) {
        if (!PlanFusedKeyPacking(ir, col_bounds, literals, key_bias_u64)) return TENZZA_AGG_OK;
    }

    for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
        const TenzzaAggSpec &as = plan->aggs[a];
        auto &ag = ir.aggs[a];
        const bool is_checked_sum = (as.agg_op == TENZZA_AGG_OP_SUM_CHECKED_I128);
        const bool is_checked_avg = (as.agg_op == TENZZA_AGG_OP_AVG_CHECKED_I128);
        ag.agg_op = is_checked_sum
                        ? static_cast<uint8_t>(TENZZA_AGG_OP_SUM_I128)
                        : (is_checked_avg ? static_cast<uint8_t>(TENZZA_AGG_OP_AVG)
                                          : static_cast<uint8_t>(as.agg_op));
        ag.checked_i128 = (is_checked_sum || is_checked_avg) ? 1u : 0u;
        if (as.has_filter_mask != 0u && as.d_filter_bitmask_or_null != nullptr) {
            ag.has_agg_filter = 1u;
            h_kcols.agg_filter[a] = as.d_filter_bitmask_or_null;
        }
        if (as.agg_op != TENZZA_AGG_OP_COUNT_STAR) {
            if (aprogs[a] != nullptr) {
                StageColResolveCtx rctx{&resolver, acols_v[a], anum_cols[a], false, true};
                if (!LowerExprToFusedIR(*aprogs[a], anum_cols[a], false, &StageColResolveThunk, &rctx,
                                        literals, ag.expr)) {
                    return TENZZA_AGG_OK;
                }
                ag.is_expr = 1u;
                ag.input_dtype = ag.expr.output_dtype;
                ag.input_nullable = 1u;
            } else {
                if (as.value_col_idx >= input_table->num_cols) return TENZZA_AGG_OK;
                const TenzzaColumnView &cv = input_table->cols[as.value_col_idx];
                if (!IsScalarColDType(cv.dtype)) return TENZZA_AGG_OK;
                uint16_t ucol = kFusedInvalidColIdx;
                if (!resolver.ResolveView(cv, static_cast<uint8_t>(cv.dtype), false, true, ucol)) {
                    return TENZZA_AGG_OK;
                }
                ag.is_expr = 0u;
                ag.input_dtype = static_cast<uint8_t>(cv.dtype);
                ag.input_nullable = ir.cols[ucol].has_nulls;
                ag.unified_col_idx = ucol;
            }
            if (ag.checked_i128 != 0u && ag.input_dtype != TENZZA_DTYPE_I128) {
                return TENZZA_AGG_OK;
            }
            if ((as.agg_op == TENZZA_AGG_OP_AVG || is_checked_avg) &&
                (tenzza::expr::IsIntegerDType(ag.input_dtype) || ag.input_dtype == TENZZA_DTYPE_BOOL ||
                 ag.input_dtype == TENZZA_DTYPE_I128)) {
                ag.is_int_avg = 1u;
            }
        }
        const TenzzaColumnView &oav = result_inout->out_agg_cols[a];
        if (oav.storage_kind != TENZZA_STORAGE_FLAT ||
            !ValidateAggOutputDType(as.agg_op, ag.input_dtype, oav.dtype) ||
            (result_inout->capacity_groups > 0ULL && oav.d_data == nullptr)) {
            return TENZZA_AGG_OK;
        }
    }

    const auto &prof = tenzza::runtime::hw::GetGpuDeviceProfile(device_id);
    const uint32_t hw_max_grid = HardwareGridCap(prof);

    hipStream_t caller_stream =
        fused_expr_or_null ? static_cast<hipStream_t>(fused_expr_or_null->stream_or_null) : nullptr;
    uint32_t *d_ext_ovf =
        fused_expr_or_null ? fused_expr_or_null->d_overflow_flag_or_null : nullptr;

    // Hardware-parameterized L2/VRAM target HT cap: 75% of device L2 cache (up to 524,288 slots).
    const bool is_128 = (ir.key_is_128 != 0u);
    const uint64_t l2_target = (prof.l2_cache_bytes * 3ULL) / 4ULL;
    const uint64_t bps = (is_128 ? 24ULL : 12ULL) + EstimateModeBSoaBytesPerSlot(ir);
    uint64_t max_ht_cap = PrevPow2(std::max<uint64_t>(65536ULL, l2_target / std::max<uint64_t>(16ULL, bps)));
    max_ht_cap = std::clamp<uint64_t>(max_ht_cap, 65536ULL, 524288ULL);
    if (plan->vram_budget_bytes > 0ULL) {
        const uint64_t budget_slots = plan->vram_budget_bytes / std::max<uint64_t>(16ULL, bps);
        if (budget_slots < max_ht_cap) {
            max_ht_cap = (budget_slots >= 65536ULL) ? PrevPow2(budget_slots) : 65536ULL;
        }
    }
    const uint64_t max_b3_ndv = std::max<uint64_t>(65536ULL, max_ht_cap / 2ULL);

    // Route Mode A0 vs Mode B1/B2/B3 + Lane Refill decision + structural signature.
    uint64_t est_ndv = 0ULL;
    if (plan->num_keys == 0u) {
        ir.mode = FusedAggMode::UngroupedA0;
        ir.use_lane_refill = ShouldEnableLaneRefill(ir) ? 1u : 0u;
    } else {
        if (shared_ht_or_null != nullptr && shared_ht_or_null->initialized) {
            est_ndv = std::max<uint64_t>(1ULL, static_cast<uint64_t>(shared_ht_or_null->out_groups));
        } else {
            uint64_t static_ndv = 1ULL;
            bool static_ok = true;
            for (uint32_t k = 0u; k < plan->num_keys; ++k) {
                if (key_static_ndv[k] == 0ULL || key_static_ndv[k] > max_b3_ndv ||
                    static_ndv > max_b3_ndv / key_static_ndv[k]) {
                    static_ok = false;
                    break;
                }
                static_ndv *= key_static_ndv[k];
            }
            if (!static_ok) static_ndv = 0ULL;

            bool all_plain_keys = true;
            for (uint32_t k = 0u; k < plan->num_keys; ++k) {
                if (ir.keys[k].is_expr != 0u) all_plain_keys = false;
            }
            if (static_ndv > 0ULL && static_ndv <= max_b3_ndv) {
                est_ndv = (plan->ndv_hint > 0ULL) ? std::min<uint64_t>(static_ndv, plan->ndv_hint) : static_ndv;
                est_ndv = std::min<uint64_t>(est_ndv, std::max<uint64_t>(1ULL, rows));
            } else if (plan->ndv_hint > 0ULL && plan->ndv_hint <= max_b3_ndv) {
                est_ndv = std::min<uint64_t>(plan->ndv_hint, std::max<uint64_t>(1ULL, rows));
            } else if (all_plain_keys && rows > 0ULL) {
                const auto samp = SamplePlainKeysNdv(
                    ir, h_kcols, plan->d_global_filter_bitmask_or_null, rows, caller_stream, device_id);
                if (!samp.ok || samp.high_card) return TENZZA_AGG_OK;
                est_ndv = std::min<uint64_t>(samp.est_ndv, std::max<uint64_t>(1ULL, rows));
            } else if (!all_plain_keys) {
                if (plan->ndv_hint > 524288ULL) return TENZZA_AGG_OK;
                est_ndv = (plan->ndv_hint > max_b3_ndv) ? max_b3_ndv : 0ULL;
            } else {
                est_ndv = 1ULL;
            }
            if (est_ndv > max_b3_ndv) return TENZZA_AGG_OK;
        }
        // Check preliminary layout & lane refill jointly so SMEM cap accounts for LaneRefillSmem.
        ir.use_lane_refill = 0u;
        if (!PlanFusedGroupedLayout(ir, est_ndv, prof.max_shared_mem_per_block, prof.warp_size)) {
            return TENZZA_AGG_OK;
        }
        if (ShouldEnableLaneRefill(ir)) {
            ir.use_lane_refill = 1u;
            if (!PlanFusedGroupedLayout(ir, est_ndv, prof.max_shared_mem_per_block, prof.warp_size)) {
                return TENZZA_AGG_OK;
            }
        }
    }
    ir.num_const_slots = static_cast<uint16_t>(literals.words.size());
    FinalizeFusedAggIRSignature(ir);

    std::string arch;
#ifdef TENZZA_GPU_BACKEND_ROCM
    hipDeviceProp_t prop{};
    if (HipFail(hipGetDeviceProperties(&prop, device_id))) return TENZZA_AGG_OK;
    arch = prop.gcnArchName;
#endif

    auto module = AcquireFusedAggModuleSync(ir, device_id, arch);
    if (!module) return TENZZA_AGG_OK;

    const uint32_t *d_abort_flag =
        const_cast<const uint32_t *>(tenzza::runtime::GetActiveThreadCancelFlag());
    const size_t const_bytes = std::max<size_t>(1u, literals.words.size()) * sizeof(uint64_t);
    const size_t kcols_bytes = KernelColsStageBytes(h_kcols);

    // -----------------------------------------------------------------------
    // Execution Mode A0: Ungrouped Multi-Aggregate (1..16 Aggs per batch)
    // -----------------------------------------------------------------------
    if (ir.mode == FusedAggMode::UngroupedA0) {
        const uint32_t nblocks = (rows > 0ULL) ? std::min<uint32_t>(hw_max_grid, GridFor(rows)) : 0u;
        const size_t part_bytes =
            (nblocks > 0u) ? AlignUp(static_cast<size_t>(nblocks) * ir.num_aggs * sizeof(FusedA0Partial))
                           : kAlign;
        const size_t stage_bytes = kcols_bytes + AlignUp(const_bytes) +
                                   AlignUp(sizeof(detail::FusedA0FinalPlan)) + part_bytes + kAlign * 2u;
        if (plan->vram_budget_bytes > 0ULL && static_cast<uint64_t>(stage_bytes) > plan->vram_budget_bytes) {
            return TENZZA_AGG_OK;
        }
        const size_t host_meta_bytes = std::max<size_t>(
            4096u, kcols_bytes + AlignUp(const_bytes) + AlignUp(sizeof(detail::FusedA0FinalPlan)) + kAlign);
        auto lease = tenzza::runtime::arena_pool::ArenaPool().Acquire(
            tenzza::runtime::arena_pool::ExecLane::FAST, stage_bytes, device_id);
        if (!lease || !lease.Ensure(stage_bytes, host_meta_bytes, device_id)) {
            return TENZZA_AGG_OK;
        }
        hipStream_t stream = lease.stream();
        StreamFenceGuard fence;
        if (!fence.Wait(stream, caller_stream, device_id)) return TENZZA_AGG_OK;

        BumpAlloc ba(lease.d_base(), lease.d_cap());
        uint8_t *h_stage = lease.h_meta();
        size_t h_off = 0u;
        FusedKernelCols *d_kcols = nullptr;
        if (!StageKernelColsToDevice(h_kcols, ba, h_stage, h_off, stream, d_kcols)) return TENZZA_AGG_OK;

        auto *d_consts = ba.Alloc<uint64_t>(std::max<size_t>(1u, literals.words.size()));
        auto *d_fplan = ba.Alloc<detail::FusedA0FinalPlan>(1u);
        auto *d_partials = ba.Alloc<FusedA0Partial>(std::max<size_t>(1u, static_cast<size_t>(nblocks) * ir.num_aggs));
        auto *d_flags = ba.Alloc<uint32_t>(kFusedMaxUngroupedAggs + 4u);
        if (!d_consts || !d_fplan || !d_partials || !d_flags) return TENZZA_AGG_OK;

        detail::FusedA0FinalPlan h_fplan{};
        h_fplan.num_aggs = ir.num_aggs;
        for (uint32_t a = 0u; a < ir.num_aggs; ++a) {
            h_fplan.aggs[a] = detail::FusedFinalAggDesc{
                ir.aggs[a].agg_op, ir.aggs[a].input_dtype,
                static_cast<uint8_t>(result_inout->out_agg_cols[a].dtype), ir.aggs[a].is_int_avg,
                result_inout->out_agg_cols[a].d_data, result_inout->out_agg_cols[a].d_valid_bits};
        }

        const size_t off_consts = h_off;
        const size_t off_fplan = off_consts + AlignUp(const_bytes);
        const size_t off_flags_out = off_fplan + AlignUp(sizeof(detail::FusedA0FinalPlan));
        if (!literals.words.empty()) {
            std::memcpy(h_stage + off_consts, literals.words.data(), literals.words.size() * sizeof(uint64_t));
        } else {
            std::memset(h_stage + off_consts, 0, sizeof(uint64_t));
        }
        std::memcpy(h_stage + off_fplan, &h_fplan, sizeof(detail::FusedA0FinalPlan));

        if (HipFail(hipMemcpyAsync(d_consts, h_stage + off_consts, const_bytes, hipMemcpyHostToDevice, stream)) ||
            HipFail(hipMemcpyAsync(d_fplan, h_stage + off_fplan, sizeof(detail::FusedA0FinalPlan), hipMemcpyHostToDevice, stream)) ||
            HipFail(hipMemsetAsync(d_flags, 0, (kFusedMaxUngroupedAggs + 4u) * sizeof(uint32_t), stream))) {
            return TENZZA_AGG_OK;
        }

        if (nblocks > 0u) {
            const uint64_t *d_gfilt = plan->d_global_filter_bitmask_or_null;
            uint64_t num_rows_arg = rows;
            void *kargs[] = {&d_kcols, &d_consts, &d_gfilt, &num_rows_arg,
                             &d_partials, &d_flags, &d_abort_flag};
            if (!module->Launch(nblocks, kFusedBlockThreads, stream, kargs)) {
                (void)hipStreamSynchronize(stream);
                return TENZZA_AGG_OK;
            }
        }

        detail::LaunchFusedA0Finalize(stream, d_fplan, d_partials, nblocks, &d_flags[2], &d_flags[0]);
        uint32_t h_flags[kFusedMaxUngroupedAggs + 4u]{};
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(h_stage + off_flags_out, d_flags, sizeof(h_flags), hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_AGG_OK;
        }
        std::memcpy(h_flags, h_stage + off_flags_out, sizeof(h_flags));
        if (h_flags[1] != 0u) return TENZZA_AGG_OK;
        if (tenzza::runtime::IsActiveThreadCancelled()) {
            *out_handled = true;
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        if (h_flags[0] != 0u) {
            PropagateExternalOverflow(stream, d_ext_ovf);
            *out_handled = true;
            return TENZZA_AGG_ERR_OVERFLOW;
        }

        result_inout->out_num_groups = 1ULL;
        result_inout->executed_variant = TENZZA_AGG_VARIANT_A0_TREE_RLE;
        result_inout->spill_triggered = 0u;
        result_inout->partitions_processed = 0u;
        result_inout->peak_scratch_bytes = std::max<uint64_t>(result_inout->peak_scratch_bytes, stage_bytes);
        for (uint32_t a = 0u; a < ir.num_aggs; ++a) {
            result_inout->out_agg_cols[a].row_count = 1ULL;
            result_inout->out_agg_cols[a].has_nulls = (h_flags[2u + a] != 0u) ? 1u : 0u;
        }
        *out_handled = true;
        return TENZZA_AGG_OK;
    }

    // -----------------------------------------------------------------------
    // Execution Mode B1/B2/B3: Grouped Low/Medium-Card Multi-Aggregate
    // -----------------------------------------------------------------------
    const size_t meta_stage_bytes = kcols_bytes + AlignUp(const_bytes) +
                                    AlignUp(sizeof(FusedAggSoaDev)) +
                                    AlignUp(sizeof(detail::FusedBFinalPlan)) + kAlign * 2u;
    const size_t host_meta_bytes = std::max<size_t>(4096u, meta_stage_bytes);
    auto lease = tenzza::runtime::arena_pool::ArenaPool().Acquire(
        tenzza::runtime::arena_pool::ExecLane::FAST, meta_stage_bytes, device_id);
    if (!lease || !lease.Ensure(meta_stage_bytes, host_meta_bytes, device_id)) {
        return TENZZA_AGG_OK;
    }
    hipStream_t stream = lease.stream();
    StreamFenceGuard fence;
    if (!fence.Wait(stream, caller_stream, device_id)) return TENZZA_AGG_OK;

    if (rows == 0ULL) {
        result_inout->out_num_groups = 0ULL;
        result_inout->executed_variant = TENZZA_AGG_VARIANT_A4_GLOBAL_HASH;
        result_inout->spill_triggered = 0u;
        result_inout->partitions_processed = 0u;
        if (emit_keys_and_rep && result_inout->out_key_cols) {
            for (uint32_t k = 0u; k < ir.num_keys; ++k) {
                result_inout->out_key_cols[k].row_count = 0ULL;
                result_inout->out_key_cols[k].has_nulls = 0u;
            }
        }
        for (uint32_t a = 0u; a < ir.num_aggs; ++a) {
            result_inout->out_agg_cols[a].row_count = 0ULL;
            result_inout->out_agg_cols[a].has_nulls = 0u;
        }
        *out_handled = true;
        return TENZZA_AGG_OK;
    }

    BumpAlloc mba(lease.d_base(), lease.d_cap());
    uint8_t *h_stage = lease.h_meta();
    size_t h_off = 0u;
    FusedKernelCols *d_kcols = nullptr;
    if (!StageKernelColsToDevice(h_kcols, mba, h_stage, h_off, stream, d_kcols)) return TENZZA_AGG_OK;

    auto *d_consts = mba.Alloc<uint64_t>(std::max<size_t>(1u, literals.words.size()));
    auto *d_soa_dev = mba.Alloc<FusedAggSoaDev>(1u);
    auto *d_fplan = mba.Alloc<detail::FusedBFinalPlan>(1u);
    // flags (24 u32): [0]=grow,[1]=ovf,[2]=fb,[3]=cnt,[4]=cursor,[5..12]=key_null,[13..20]=agg_null
    constexpr uint32_t kModeBFlagsCount = 24u;
    auto *d_flags = mba.Alloc<uint32_t>(kModeBFlagsCount);
    if (!d_consts || !d_soa_dev || !d_fplan || !d_flags) return TENZZA_AGG_OK;

    const size_t off_consts = h_off;
    const size_t off_soa = off_consts + AlignUp(const_bytes);
    const size_t off_fplan = off_soa + AlignUp(sizeof(FusedAggSoaDev));
    const size_t off_flags_out = off_fplan + AlignUp(sizeof(detail::FusedBFinalPlan));
    if (!literals.words.empty()) {
        std::memcpy(h_stage + off_consts, literals.words.data(), literals.words.size() * sizeof(uint64_t));
    } else {
        std::memset(h_stage + off_consts, 0, sizeof(uint64_t));
    }
    if (HipFail(hipMemcpyAsync(d_consts, h_stage + off_consts, const_bytes, hipMemcpyHostToDevice, stream))) {
        return TENZZA_AGG_OK;
    }

    const bool need_null_sent = (ir.key_pack.single_direct != 0u && ir.key_has_nulls != 0u);
    const uint32_t extra_slots = is_128 ? 0u : (need_null_sent ? 2u : 1u);

    const bool reuse_shared_ht = (shared_ht_or_null != nullptr && shared_ht_or_null->initialized);
    uint64_t ht_cap = reuse_shared_ht ? shared_ht_or_null->ht_cap : 32768ULL;
    if (!reuse_shared_ht) {
        if (ir.mode == FusedAggMode::GroupedB2SmemBlock) {
            ht_cap = (est_ndv > 0ULL) ? std::max<uint64_t>(32768ULL, NextPow2(est_ndv * 4ULL)) : 65536ULL;
        } else if (ir.mode == FusedAggMode::GroupedB3Coalesced) {
            ht_cap = std::max<uint64_t>(65536ULL, NextPow2(est_ndv * 4ULL));
        }
        if (ht_cap > max_ht_cap) ht_cap = max_ht_cap;
    }

    FusedDeviceBuf local_key_buf;
    FusedDeviceBuf d_soa_buf;
    FusedDeviceBuf local_occ_buf;
    StreamSyncGuard sync_guard;
    uint64_t *d_ht_k0 = nullptr;
    uint64_t *d_ht_k1 = nullptr;
    uint64_t *d_ht_k2 = nullptr;
    uint32_t *d_ht_rep = nullptr;
    FusedAggSoaDev h_soa{};
    uint32_t out_groups = reuse_shared_ht ? shared_ht_or_null->out_groups : 0u;
    size_t peak_bytes = meta_stage_bytes;

    const int max_attempts = reuse_shared_ht ? 1 : 2;
    for (int attempt = 0; attempt < max_attempts; ++attempt) {
        const uint64_t total_slots = ht_cap + static_cast<uint64_t>(extra_slots);
        const size_t key_bytes = is_128
                                     ? (3u * AlignUp(static_cast<size_t>(ht_cap) * sizeof(uint64_t)))
                                     : (AlignUp(static_cast<size_t>(ht_cap) * sizeof(uint64_t)) +
                                        AlignUp(static_cast<size_t>(total_slots) * sizeof(uint32_t)));
        const size_t soa_bytes = EstimateModeBSoaBytes(ir, total_slots);
        const size_t need_total = (reuse_shared_ht ? shared_ht_or_null->key_ht_buf.bytes : key_bytes) +
                                  soa_bytes + kAlign * 2u;
        if (plan->vram_budget_bytes > 0ULL && static_cast<uint64_t>(need_total) > plan->vram_budget_bytes) {
            return TENZZA_AGG_OK; // Fail closed cleanly to spill-capable AOT L2-Radix
        }

        if (reuse_shared_ht) {
            d_ht_k0 = shared_ht_or_null->d_ht_k0;
            d_ht_k1 = shared_ht_or_null->d_ht_k1;
            d_ht_k2 = shared_ht_or_null->d_ht_k2;
            d_ht_rep = shared_ht_or_null->d_ht_rep;
        } else {
            FusedDeviceBuf &kbuf = shared_ht_or_null ? shared_ht_or_null->key_ht_buf : local_key_buf;
            if (!kbuf.Alloc(key_bytes + kAlign, device_id)) return TENZZA_AGG_OK;
            BumpAlloc kba(kbuf.As<uint8_t>(), kbuf.bytes);
            d_ht_k0 = kba.Alloc<uint64_t>(static_cast<size_t>(ht_cap));
            if (is_128) {
                d_ht_k1 = kba.Alloc<uint64_t>(static_cast<size_t>(ht_cap));
                d_ht_k2 = kba.Alloc<uint64_t>(static_cast<size_t>(ht_cap));
                d_ht_rep = nullptr;
            } else {
                d_ht_k1 = nullptr;
                d_ht_k2 = nullptr;
                d_ht_rep = kba.Alloc<uint32_t>(static_cast<size_t>(total_slots));
            }
            if (!d_ht_k0 || (is_128 && (!d_ht_k1 || !d_ht_k2)) || (!is_128 && !d_ht_rep)) {
                return TENZZA_AGG_OK;
            }
        }

        if (!d_soa_buf.Alloc(soa_bytes + kAlign, device_id)) return TENZZA_AGG_OK;
        peak_bytes = std::max(peak_bytes, meta_stage_bytes + need_total);

        BumpAlloc sba(d_soa_buf.As<uint8_t>(), d_soa_buf.bytes);
        sync_guard.Arm(stream);
        if (!AllocInitModeBSoa(ir, total_slots, sba, stream, h_soa)) return TENZZA_AGG_OK;
        if (!reuse_shared_ht) {
            if (HipFail(hipMemsetAsync(d_ht_k0, 0xFF, static_cast<size_t>(ht_cap) * sizeof(uint64_t), stream)) ||
                (!is_128 && HipFail(hipMemsetAsync(d_ht_rep + ht_cap, 0xFF,
                                                   static_cast<size_t>(extra_slots) * sizeof(uint32_t), stream)))) {
                return TENZZA_AGG_OK;
            }
        }
        if (HipFail(hipMemsetAsync(d_flags, 0, kModeBFlagsCount * sizeof(uint32_t), stream))) {
            return TENZZA_AGG_OK;
        }
        std::memcpy(h_stage + off_soa, &h_soa, sizeof(FusedAggSoaDev));
        if (HipFail(hipMemcpyAsync(d_soa_dev, h_stage + off_soa, sizeof(FusedAggSoaDev), hipMemcpyHostToDevice, stream))) {
            return TENZZA_AGG_OK;
        }

        const uint32_t grid = std::min<uint32_t>(hw_max_grid, GridFor(rows));
        const uint64_t *d_gfilt = plan->d_global_filter_bitmask_or_null;
        uint64_t num_rows_arg = rows;
        uint64_t ht_cap_arg = ht_cap;
        void *kargs[] = {&d_kcols, &d_consts, &d_gfilt, &num_rows_arg,
                         &d_ht_k0, &d_ht_k1, &d_ht_k2, &d_ht_rep,
                         &d_soa_dev, &ht_cap_arg, &d_flags, &d_abort_flag};
        if (!module->Launch(grid, kFusedBlockThreads, stream, kargs)) return TENZZA_AGG_OK;
        if (!reuse_shared_ht) {
            detail::LaunchFusedBCountOccupied(stream, GridFor(total_slots), d_ht_k0, d_ht_rep,
                                              ht_cap, extra_slots, is_128 ? 1u : 0u, &d_flags[3]);
        }

        uint32_t h_f[4]{};
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(h_stage + off_flags_out, d_flags, sizeof(h_f), hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_AGG_OK;
        }
        sync_guard.Disarm();
        std::memcpy(h_f, h_stage + off_flags_out, sizeof(h_f));
        if (h_f[2] != 0u) return TENZZA_AGG_OK;
        if (tenzza::runtime::IsActiveThreadCancelled()) {
            *out_handled = true;
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        if (h_f[1] != 0u) {
            PropagateExternalOverflow(stream, d_ext_ovf);
            *out_handled = true;
            return TENZZA_AGG_ERR_OVERFLOW;
        }
        if (h_f[0] != 0u) {
            if (!reuse_shared_ht && ht_cap < max_ht_cap) {
                ht_cap = max_ht_cap;
                continue;
            }
            return TENZZA_AGG_OK;
        }
        if (!reuse_shared_ht) out_groups = h_f[3];
        break;
    }

    if (out_groups == 0u) {
        result_inout->out_num_groups = 0ULL;
        result_inout->executed_variant = TENZZA_AGG_VARIANT_A4_GLOBAL_HASH;
        result_inout->spill_triggered = 0u;
        result_inout->partitions_processed = 0u;
        result_inout->peak_scratch_bytes = std::max<uint64_t>(result_inout->peak_scratch_bytes, peak_bytes);
        if (emit_keys_and_rep && result_inout->out_key_cols) {
            for (uint32_t k = 0u; k < ir.num_keys; ++k) {
                result_inout->out_key_cols[k].row_count = 0ULL;
                result_inout->out_key_cols[k].has_nulls = 0u;
            }
        }
        for (uint32_t a = 0u; a < ir.num_aggs; ++a) {
            result_inout->out_agg_cols[a].row_count = 0ULL;
            result_inout->out_agg_cols[a].has_nulls = 0u;
        }
        *out_handled = true;
        return TENZZA_AGG_OK;
    }

    if (static_cast<uint64_t>(out_groups) > result_inout->capacity_groups) {
        result_inout->out_num_groups = static_cast<uint64_t>(out_groups);
        result_inout->executed_variant = TENZZA_AGG_VARIANT_A4_GLOBAL_HASH;
        result_inout->spill_triggered = 0u;
        result_inout->partitions_processed = 0u;
        result_inout->peak_scratch_bytes = std::max<uint64_t>(result_inout->peak_scratch_bytes, peak_bytes);
        *out_handled = true;
        return TENZZA_AGG_ERR_BUFFER_TOO_SMALL;
    }

    FusedDeviceBuf &occ_buf = shared_ht_or_null ? shared_ht_or_null->occ_buf : local_occ_buf;
    if (!reuse_shared_ht) {
        if (!occ_buf.Alloc(static_cast<size_t>(out_groups) * sizeof(uint32_t), device_id)) {
            return TENZZA_AGG_OK;
        }
        peak_bytes += occ_buf.bytes;
    }

    // Allocate temporary uint32_t code arrays for any dict-coded VARCHAR output key columns.
    FusedDeviceBuf dict_codes_buf[kFusedMaxGroupedKeys];
    if (emit_keys_and_rep && result_inout->out_key_cols != nullptr) {
        for (uint32_t k = 0u; k < ir.num_keys; ++k) {
            if (dict_key_out_varchar[k]) {
                if (!dict_codes_buf[k].Alloc(static_cast<size_t>(out_groups) * sizeof(uint32_t), device_id)) {
                    return TENZZA_AGG_OK;
                }
                peak_bytes += dict_codes_buf[k].bytes;
            }
        }
    }

    detail::FusedBFinalPlan h_fplan{};
    h_fplan.soa = h_soa;
    h_fplan.num_keys = ir.num_keys;
    h_fplan.num_aggs = ir.num_aggs;
    h_fplan.has_out_keys = (emit_keys_and_rep && result_inout->out_key_cols != nullptr) ? 1u : 0u;
    h_fplan.key_is_128 = is_128 ? 1u : 0u;
    if (h_fplan.has_out_keys != 0u) {
        for (uint32_t k = 0u; k < ir.num_keys; ++k) {
            const auto &fp = ir.key_pack.fields[k];
            void *kdst = dict_key_out_varchar[k] ? dict_codes_buf[k].ptr : result_inout->out_key_cols[k].d_data;
            h_fplan.keys[k] = detail::FusedFinalKeyDesc{
                ir.keys[k].dtype, fp.val_bits, fp.bit_offset, fp.has_null_bit, fp.null_bit_pos,
                fp.has_bias, fp.is_dict_code, ir.key_pack.single_direct, key_bias_u64[k], kdst,
                result_inout->out_key_cols[k].d_valid_bits};
        }
    }
    for (uint32_t a = 0u; a < ir.num_aggs; ++a) {
        h_fplan.aggs[a] = detail::FusedFinalAggDesc{
            ir.aggs[a].agg_op, ir.aggs[a].input_dtype,
            static_cast<uint8_t>(result_inout->out_agg_cols[a].dtype), ir.aggs[a].is_int_avg,
            result_inout->out_agg_cols[a].d_data, result_inout->out_agg_cols[a].d_valid_bits};
    }

    std::memcpy(h_stage + off_fplan, &h_fplan, sizeof(detail::FusedBFinalPlan));
    sync_guard.Arm(stream);
    if (HipFail(hipMemcpyAsync(d_fplan, h_stage + off_fplan, sizeof(detail::FusedBFinalPlan), hipMemcpyHostToDevice, stream)) ||
        HipFail(hipMemsetAsync(&d_flags[4], 0, (kModeBFlagsCount - 4u) * sizeof(uint32_t), stream))) {
        return TENZZA_AGG_OK;
    }

    const uint64_t total_slots = ht_cap + static_cast<uint64_t>(extra_slots);
    if (!reuse_shared_ht) {
        detail::LaunchFusedBCompactSlots(stream, GridFor(total_slots), d_ht_k0, d_ht_rep,
                                         ht_cap, extra_slots, is_128 ? 1u : 0u,
                                         occ_buf.As<uint32_t>(), &d_flags[4]);
    }
    detail::LaunchFusedBFinalizeFromSlots(
        stream, GridFor(out_groups), d_fplan, occ_buf.As<uint32_t>(), d_ht_k0, d_ht_k1, d_ht_k2,
        d_ht_rep, ht_cap, out_groups, emit_keys_and_rep ? result_inout->d_rep_row_ids_out : nullptr,
        &d_flags[5], &d_flags[13], &d_flags[1]);

    uint32_t h_fin[kModeBFlagsCount]{};
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(h_stage + off_flags_out, d_flags, sizeof(h_fin), hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_AGG_OK;
    }
    sync_guard.Disarm();
    std::memcpy(h_fin, h_stage + off_flags_out, sizeof(h_fin));

    if (h_fin[1] != 0u) {
        PropagateExternalOverflow(stream, d_ext_ovf);
        *out_handled = true;
        return TENZZA_AGG_ERR_OVERFLOW;
    }

    if (h_fplan.has_out_keys != 0u) {
        for (uint32_t k = 0u; k < ir.num_keys; ++k) {
            if (dict_key_out_varchar[k]) {
                const TenzzaAggStatus drc = MaterializeDictKeyVarchar(
                    stream, h_stage, dict_codes_buf[k].As<uint32_t>(), out_groups,
                    dict_key_meta[k], result_inout->out_key_cols[k], device_id,
                    plan->vram_budget_bytes, peak_bytes);
                if (drc != TENZZA_AGG_OK) {
                    if (drc == TENZZA_AGG_ERR_BUFFER_TOO_SMALL) {
                        result_inout->out_num_groups = out_groups;
                        *out_handled = true;
                        return drc;
                    }
                    return TENZZA_AGG_OK;
                }
            } else {
                result_inout->out_key_cols[k].row_count = out_groups;
                result_inout->out_key_cols[k].has_nulls = (h_fin[5u + k] != 0u) ? 1u : 0u;
            }
        }
    }

    if (shared_ht_or_null != nullptr && !reuse_shared_ht) {
        shared_ht_or_null->initialized = true;
        shared_ht_or_null->is_128 = is_128;
        shared_ht_or_null->extra_slots = extra_slots;
        shared_ht_or_null->ht_cap = ht_cap;
        shared_ht_or_null->out_groups = out_groups;
        shared_ht_or_null->d_ht_k0 = d_ht_k0;
        shared_ht_or_null->d_ht_k1 = d_ht_k1;
        shared_ht_or_null->d_ht_k2 = d_ht_k2;
        shared_ht_or_null->d_ht_rep = d_ht_rep;
    }

    result_inout->out_num_groups = out_groups;
    result_inout->executed_variant = TENZZA_AGG_VARIANT_A4_GLOBAL_HASH;
    result_inout->spill_triggered = 0u;
    result_inout->partitions_processed = 0u;
    result_inout->peak_scratch_bytes = std::max<uint64_t>(result_inout->peak_scratch_bytes, peak_bytes);
    for (uint32_t a = 0u; a < ir.num_aggs; ++a) {
        result_inout->out_agg_cols[a].row_count = out_groups;
        result_inout->out_agg_cols[a].has_nulls = (h_fin[13u + a] != 0u) ? 1u : 0u;
    }
    *out_handled = true;
    return TENZZA_AGG_OK;
}

} // namespace

// ---------------------------------------------------------------------------
// Public C++ Internal Entrypoints (100% Backward-Compatible + Chunked Batching)
// ---------------------------------------------------------------------------

TenzzaAggStatus TryRunE5FusedAgg(
    const FusedAggPlan *fused_plan,
    TenzzaAggResultDesc *result_inout,
    int32_t device_id,
    bool *out_handled) {
    if (!out_handled) return TENZZA_AGG_ERR_INVALID_ARG;
    *out_handled = false;

    if (!fused_plan || tenzza::runtime::IsSpecializationsDisabledEffective(nullptr) || !RtcAvailable()) {
        return TENZZA_AGG_OK;
    }
    const TenzzaTableDesc *input_table = fused_plan->input_table;
    const TenzzaAggPlanDesc *plan = fused_plan->plan;
    const TenzzaAggFusedExprInput *fused_expr = fused_plan->fused_expr_or_null;
    if (!input_table || !plan || !result_inout || !plan->aggs || !result_inout->out_agg_cols) {
        return TENZZA_AGG_OK;
    }
    if (plan->has_limit != 0u || plan->num_keys > kFusedMaxGroupedKeys || plan->num_aggs == 0u ||
        (plan->num_keys > 0u && !plan->keys)) {
        return TENZZA_AGG_OK;
    }
    if (fused_expr != nullptr && fused_expr->flags != 0u) return TENZZA_AGG_OK;
    if (fused_expr != nullptr && fused_expr->filter_prog_or_null != nullptr &&
        tenzza::runtime::IsSpecializationsDisabledEffective(fused_expr->filter_prog_or_null)) {
        return TENZZA_AGG_OK;
    }
    for (uint32_t k = 0u; k < plan->num_keys; ++k) {
        const TenzzaExprProgramDesc *kp =
            (fused_expr != nullptr && fused_expr->key_progs_or_null != nullptr &&
             fused_expr->key_progs_or_null[k] != nullptr)
                ? fused_expr->key_progs_or_null[k]
                : (plan->keys[k].is_expr != 0u ? plan->keys[k].expr_program_or_null : nullptr);
        if (kp != nullptr && tenzza::runtime::IsSpecializationsDisabledEffective(kp)) {
            return TENZZA_AGG_OK;
        }
    }
    for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
        const TenzzaExprProgramDesc *ap =
            (fused_expr != nullptr && fused_expr->agg_progs_or_null != nullptr &&
             fused_expr->agg_progs_or_null[a] != nullptr)
                ? fused_expr->agg_progs_or_null[a]
                : (plan->aggs[a].has_expr_input != 0u ? plan->aggs[a].expr_input_or_null : nullptr);
        if (ap != nullptr && tenzza::runtime::IsSpecializationsDisabledEffective(ap)) {
            return TENZZA_AGG_OK;
        }
    }

    const uint64_t rows = input_table->row_count;
    if (rows < FusedAggMinRowsThreshold() || rows >= static_cast<uint64_t>(detail::kFusedEmptyRow)) {
        return TENZZA_AGG_OK;
    }

    int dev_count = 0;
    if (HipFail(hipGetDeviceCount(&dev_count)) || device_id < 0 || device_id >= dev_count) {
        return TENZZA_AGG_OK;
    }
    if (tenzza::runtime::IsActiveThreadCancelled()) {
        *out_handled = true;
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    int prev_dev = -1;
    (void)hipGetDevice(&prev_dev);
    if (HipFail(hipSetDevice(device_id))) return TENZZA_AGG_OK;
    DeviceRestoreGuard restore_dev{prev_dev, prev_dev >= 0 && prev_dev != device_id};

    const uint32_t single_limit = (plan->num_keys == 0u) ? kFusedMaxUngroupedAggs : kFusedMaxGroupedAggs;
    if (plan->num_aggs <= single_limit) {
        return RunSingleBatchE5FusedAgg(*fused_plan, result_inout, device_id, nullptr, true, out_handled);
    }

    // Transparent host-level 8-agg chunked batching (zero hard agg-count ceiling, <=64 regs/kernel!).
    // Pre-evaluate filter expression ONCE into a shared bitmask if present (and no SIP bloom).
    FusedDeviceBuf shared_filt_buf;
    const uint64_t *shared_gfilt = plan->d_global_filter_bitmask_or_null;
    bool filt_pre_materialized = false;
    if (fused_expr != nullptr && fused_expr->filter_prog_or_null != nullptr &&
        fused_plan->d_sip_bloom_words_or_null == nullptr && rows > 0ULL) {
        const size_t nwords = static_cast<size_t>((rows + 63ULL) >> 6u);
        const size_t filt_bytes = nwords * sizeof(uint64_t);
        if (plan->vram_budget_bytes == 0ULL || static_cast<uint64_t>(filt_bytes) <= plan->vram_budget_bytes) {
            if (shared_filt_buf.Alloc(filt_bytes, device_id)) {
                const TenzzaColumnView *fcols =
                    fused_expr->filter_cols_or_null ? fused_expr->filter_cols_or_null : input_table->cols;
                const uint32_t fnum =
                    fused_expr->filter_cols_or_null ? fused_expr->num_filter_cols : input_table->num_cols;
                bool fhandled = false;
                const TenzzaExprStatus fst = TryRunE5BitmaskFilter(
                    fused_expr->filter_prog_or_null, fcols, fnum, rows, shared_gfilt,
                    shared_filt_buf.As<uint64_t>(), device_id, nullptr, &fhandled);
                if (fhandled) {
                    if (fst == TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE) {
                        *out_handled = true;
                        return TENZZA_AGG_ERR_OVERFLOW;
                    }
                    if (fst != TENZZA_EXPR_OK) {
                        *out_handled = true;
                        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                    }
                    shared_gfilt = shared_filt_buf.As<uint64_t>();
                    filt_pre_materialized = true;
                } else {
                    shared_filt_buf.Reset();
                }
            }
        }
    }

    constexpr uint32_t kBatchChunkAggs = 8u;
    SharedGroupedHtState shared_ht{};
    uint64_t max_peak = shared_filt_buf.bytes;

    for (uint32_t base = 0u; base < plan->num_aggs; base += kBatchChunkAggs) {
        const uint32_t chunk = std::min<uint32_t>(kBatchChunkAggs, plan->num_aggs - base);
        const bool is_first = (base == 0u);

        TenzzaAggPlanDesc sub_plan = *plan;
        sub_plan.num_aggs = chunk;
        sub_plan.aggs = plan->aggs + base;
        sub_plan.d_global_filter_bitmask_or_null = shared_gfilt;

        TenzzaAggFusedExprInput sub_fe{};
        const TenzzaAggFusedExprInput *sub_fe_ptr = nullptr;
        if (fused_expr != nullptr) {
            sub_fe = *fused_expr;
            if (filt_pre_materialized) {
                sub_fe.filter_prog_or_null = nullptr;
                sub_fe.filter_cols_or_null = nullptr;
                sub_fe.num_filter_cols = 0u;
            }
            if (fused_expr->agg_progs_or_null) sub_fe.agg_progs_or_null = fused_expr->agg_progs_or_null + base;
            if (fused_expr->agg_prog_cols_or_null) sub_fe.agg_prog_cols_or_null = fused_expr->agg_prog_cols_or_null + base;
            if (fused_expr->agg_prog_num_cols_or_null) sub_fe.agg_prog_num_cols_or_null = fused_expr->agg_prog_num_cols_or_null + base;
            sub_fe_ptr = &sub_fe;
        }

        FusedAggPlan sub_fplan = *fused_plan;
        sub_fplan.plan = &sub_plan;
        sub_fplan.fused_expr_or_null = sub_fe_ptr;

        TenzzaAggResultDesc sub_res = *result_inout;
        sub_res.out_agg_cols = result_inout->out_agg_cols + base;
        sub_res.peak_scratch_bytes = 0ULL;
        if (!is_first) {
            sub_res.out_key_cols = nullptr;
            sub_res.d_rep_row_ids_out = nullptr;
        }

        bool chunk_handled = false;
        const TenzzaAggStatus st = RunSingleBatchE5FusedAgg(
            sub_fplan, &sub_res, device_id,
            (plan->num_keys > 0u) ? &shared_ht : nullptr,
            is_first, &chunk_handled);
        if (!chunk_handled) {
            // Chunk declined -> cleanly return unhandled so caller falls back to AOT.
            *out_handled = false;
            return TENZZA_AGG_OK;
        }
        max_peak = std::max<uint64_t>(max_peak, shared_filt_buf.bytes + sub_res.peak_scratch_bytes);
        if (st != TENZZA_AGG_OK) {
            result_inout->out_num_groups = sub_res.out_num_groups;
            result_inout->executed_variant = sub_res.executed_variant;
            result_inout->peak_scratch_bytes = max_peak;
            *out_handled = true;
            return st;
        }
        if (is_first) {
            result_inout->out_num_groups = sub_res.out_num_groups;
            result_inout->executed_variant = sub_res.executed_variant;
            result_inout->spill_triggered = sub_res.spill_triggered;
            result_inout->partitions_processed = sub_res.partitions_processed;
            // If grouped and 0 groups found in chunk 0, zero remaining agg views & finish early!
            if (plan->num_keys > 0u && sub_res.out_num_groups == 0ULL) {
                for (uint32_t rem = chunk; rem < plan->num_aggs; ++rem) {
                    result_inout->out_agg_cols[rem].row_count = 0ULL;
                    result_inout->out_agg_cols[rem].has_nulls = 0u;
                }
                break;
            }
        }
    }

    result_inout->peak_scratch_bytes = max_peak;
    *out_handled = true;
    return TENZZA_AGG_OK;
}

TenzzaAggStatus TryRunE5FusedAgg(
    const TenzzaTableDesc *input_table,
    const TenzzaAggPlanDesc *plan,
    const TenzzaAggFusedExprInput *fused_expr_or_null,
    TenzzaAggResultDesc *result_inout,
    int32_t device_id,
    bool *out_handled) {
    FusedAggPlan fp{};
    fp.input_table = input_table;
    fp.plan = plan;
    fp.fused_expr_or_null = fused_expr_or_null;
    return TryRunE5FusedAgg(&fp, result_inout, device_id, out_handled);
}

TenzzaExprStatus TryRunE5BitmaskFilter(
    const TenzzaExprProgramDesc *prog,
    const TenzzaColumnView *cols,
    uint32_t num_cols,
    uint64_t row_count,
    const uint64_t *in_filter_bits_or_null,
    uint64_t *dst_bits,
    int32_t device_id,
    uint64_t *out_popcount_or_null,
    bool *out_handled,
    const FusedSipBloomDesc *sip_bloom_or_null) {
    if (!out_handled) return TENZZA_EXPR_ERR_INVALID_ARG;
    *out_handled = false;

    if (tenzza::runtime::IsSpecializationsDisabledEffective(prog) || !RtcAvailable()) {
        return TENZZA_EXPR_OK;
    }
    if (!prog || !dst_bits) return TENZZA_EXPR_OK;
    if (num_cols > 0u && !cols) return TENZZA_EXPR_OK;
    if (prog->collation_is_non_binary != 0u || prog->output_dtype != TENZZA_DTYPE_BOOL) {
        return TENZZA_EXPR_OK;
    }
    if (row_count < FusedAggMinRowsThreshold() || row_count >= static_cast<uint64_t>(detail::kFusedEmptyRow)) {
        return TENZZA_EXPR_OK;
    }

    int dev_count = 0;
    if (HipFail(hipGetDeviceCount(&dev_count)) || device_id < 0 || device_id >= dev_count) {
        return TENZZA_EXPR_OK;
    }
    if (tenzza::runtime::IsActiveThreadCancelled()) {
        *out_handled = true;
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }
    if (row_count == 0ULL) {
        if (out_popcount_or_null != nullptr) *out_popcount_or_null = 0ULL;
        *out_handled = true;
        return TENZZA_EXPR_OK;
    }

    FusedAggStructuralIR ir{};
    ir.mode = FusedAggMode::BitmaskFilterF0;
    ir.has_global_filter_bits = (in_filter_bits_or_null != nullptr) ? 1u : 0u;
    ir.has_filter_prog = 1u;

    FusedKernelColsHost h_kcols{};
    FusedAggLiteralPack literals{};
    std::vector<FusedColBounds> col_bounds;
    std::vector<std::shared_ptr<void>> pins;
    ResolvedColBuilder resolver{row_count, device_id, ir, h_kcols, col_bounds, pins};
    if (sip_bloom_or_null != nullptr && sip_bloom_or_null->d_bloom_words != nullptr &&
        sip_bloom_or_null->num_blocks > 0ULL) {
        if (sip_bloom_or_null->key_col_idx >= num_cols) return TENZZA_EXPR_OK;
        const TenzzaColumnView &sv = cols[sip_bloom_or_null->key_col_idx];
        // Never accept VARCHAR / DictCodeU32 for SIP Bloom (join_bloom_build hashes UTF-8 bytes).
        if (!IsScalarColDType(sv.dtype)) return TENZZA_EXPR_OK;
        uint16_t sip_ucol = kFusedInvalidColIdx;
        if (!resolver.ResolveView(sv, static_cast<uint8_t>(sv.dtype), true, false, sip_ucol)) {
            return TENZZA_EXPR_OK;
        }
        ir.has_sip_bloom = 1u;
        ir.sip_unified_col_idx = sip_ucol;
        h_kcols.d_sip_bloom_words = sip_bloom_or_null->d_bloom_words;
        h_kcols.sip_bloom_num_blocks = sip_bloom_or_null->num_blocks;
        h_kcols.sip_has_zonemap =
            (sip_bloom_or_null->has_zonemap != 0u &&
             tenzza::expr::IsSignedIntDType(static_cast<uint8_t>(sv.dtype)))
                ? 1u
                : 0u;
        h_kcols.sip_min_i64 = sip_bloom_or_null->min_i64;
        h_kcols.sip_max_i64 = sip_bloom_or_null->max_i64;
    }
    StageColResolveCtx rctx{&resolver, cols, num_cols, true, false};
    if (!LowerExprToFusedIR(*prog, num_cols, true, &StageColResolveThunk, &rctx,
                            literals, ir.filter_expr)) {
        return TENZZA_EXPR_OK;
    }
    ir.num_const_slots = static_cast<uint16_t>(literals.words.size());
    FinalizeFusedAggIRSignature(ir);

    int prev_dev = -1;
    (void)hipGetDevice(&prev_dev);
    if (HipFail(hipSetDevice(device_id))) return TENZZA_EXPR_OK;
    DeviceRestoreGuard restore_dev{prev_dev, prev_dev >= 0 && prev_dev != device_id};

    std::string arch;
#ifdef TENZZA_GPU_BACKEND_ROCM
    hipDeviceProp_t prop{};
    if (HipFail(hipGetDeviceProperties(&prop, device_id))) return TENZZA_EXPR_OK;
    arch = prop.gcnArchName;
#endif

    auto module = AcquireFusedAggModuleSync(ir, device_id, arch);
    if (!module) return TENZZA_EXPR_OK;

    const auto &prof = tenzza::runtime::hw::GetGpuDeviceProfile(device_id);
    const uint32_t hw_max_grid = HardwareGridCap(prof);

    const size_t kcols_bytes = KernelColsStageBytes(h_kcols);
    const size_t const_bytes = std::max<size_t>(1u, literals.words.size()) * sizeof(uint64_t);
    const size_t stage_bytes = kcols_bytes + AlignUp(const_bytes) + kAlign;
    const size_t host_meta_bytes = std::max<size_t>(4096u, stage_bytes + kAlign);
    auto lease = tenzza::runtime::arena_pool::ArenaPool().Acquire(
        tenzza::runtime::arena_pool::ExecLane::FAST, stage_bytes, device_id);
    if (!lease || !lease.Ensure(stage_bytes, host_meta_bytes, device_id)) {
        return TENZZA_EXPR_OK;
    }
    hipStream_t stream = lease.stream();
    StreamFenceGuard fence;
    if (!fence.Wait(stream, nullptr, device_id)) return TENZZA_EXPR_OK;

    BumpAlloc ba(lease.d_base(), lease.d_cap());
    uint8_t *h_stage = lease.h_meta();
    size_t h_off = 0u;
    FusedKernelCols *d_kcols = nullptr;
    if (!StageKernelColsToDevice(h_kcols, ba, h_stage, h_off, stream, d_kcols)) return TENZZA_EXPR_OK;

    auto *d_consts = ba.Alloc<uint64_t>(std::max<size_t>(1u, literals.words.size()));
    auto *d_status = ba.Alloc<FusedFilterStatusDev>(1u);
    if (!d_consts || !d_status) return TENZZA_EXPR_OK;

    const size_t off_consts = h_off;
    const size_t off_status = off_consts + AlignUp(const_bytes);
    if (!literals.words.empty()) {
        std::memcpy(h_stage + off_consts, literals.words.data(), literals.words.size() * sizeof(uint64_t));
    } else {
        std::memset(h_stage + off_consts, 0, sizeof(uint64_t));
    }
    if (HipFail(hipMemcpyAsync(d_consts, h_stage + off_consts, const_bytes, hipMemcpyHostToDevice, stream)) ||
        HipFail(hipMemsetAsync(d_status, 0, sizeof(FusedFilterStatusDev), stream))) {
        return TENZZA_EXPR_OK;
    }

    const uint32_t grid = std::min<uint32_t>(hw_max_grid, GridFor(row_count));
    const uint64_t *d_in_filt = in_filter_bits_or_null;
    uint64_t num_rows_arg = row_count;
    uint64_t *d_dst_arg = dst_bits;
    uint64_t *d_pop_ptr = &d_status->popcount;
    uint32_t *d_flags_ptr = d_status->flags;
    const uint32_t *d_abort_flag =
        const_cast<const uint32_t *>(tenzza::runtime::GetActiveThreadCancelFlag());
    void *kargs[] = {&d_kcols, &d_consts, &d_in_filt, &num_rows_arg,
                     &d_dst_arg, &d_pop_ptr, &d_flags_ptr, &d_abort_flag};
    if (!module->Launch(grid, kFusedBlockThreads, stream, kargs)) {
        (void)hipStreamSynchronize(stream);
        return TENZZA_EXPR_OK;
    }

    FusedFilterStatusDev h_status{};
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(h_stage + off_status, d_status, sizeof(FusedFilterStatusDev),
                               hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_EXPR_OK;
    }
    std::memcpy(&h_status, h_stage + off_status, sizeof(FusedFilterStatusDev));
    if (h_status.flags[1] != 0u) return TENZZA_EXPR_OK;
    if (tenzza::runtime::IsActiveThreadCancelled()) {
        *out_handled = true;
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }
    if (h_status.flags[0] != 0u) {
        *out_handled = true;
        return TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE;
    }
    if (out_popcount_or_null != nullptr) *out_popcount_or_null = h_status.popcount;
    *out_handled = true;
    return TENZZA_EXPR_OK;
}

} // namespace tenzza::jit
