// SPDX-License-Identifier: Apache-2.0
// Zero-LibTorch GPU VRAM column bridge between DuckDB ColumnDataCollection / Vector
// and native TqexTcrColumnView / TqexTcrTableDesc managed via libtqex_rocm_fast.so.
// Strict -std=c++11.

#include "runtime/tcr_column_bridge.hpp"

#include "planner/expr_program_lowerer.hpp"
#include "tqex_expr_engine_c_api.h"

#include "duckdb/common/allocator.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/types/date.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/common/types/string_type.hpp"
#include "duckdb/common/types/timestamp.hpp"
#include "duckdb/common/types/vector.hpp"
#include "duckdb/main/client_context.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <mutex>

#if !defined(_WIN32)
#include <dlfcn.h>
#endif

namespace duckdb {
namespace tqex {

namespace {

const TcrPrimitivesApiTable &RequireTcrPrimitivesApi() {
    const TcrPrimitivesApiTable &api = GetTcrPrimitivesApi();
    if (!api.HasCorePrimitives()) {
        throw NotImplementedException(
            "Zero-LibTorch TCR primitives library (libtqex_rocm_fast.so) is unavailable");
    }
    return api;
}

typedef int32_t (*TqexTcrCompressStringFn)(const TqexTcrColumnView *, TqexTcrColumnView *, int32_t);
typedef int32_t (*TqexTcrScatterBoolFn)(const TqexTcrColumnView *, const uint32_t *, uint64_t,
                                        uint64_t, TqexTcrColumnView *, int32_t);

struct ExtendedTcrPrimitivesLoader {
    std::mutex mu;
    std::string cached_path;
    void *handle;
    TqexTcrCompressStringFn compress_string;
    TqexTcrScatterBoolFn scatter_bool;

    ExtendedTcrPrimitivesLoader()
        : handle(nullptr), compress_string(nullptr), scatter_bool(nullptr) {}
};

#if !defined(_WIN32)
template <typename FnPtr>
FnPtr ResolveBridgeSym(void *handle, const char *name) {
    if (handle == nullptr || name == nullptr) {
        return nullptr;
    }
    void *raw = dlsym(handle, name);
    FnPtr out = nullptr;
    if (raw != nullptr) {
        std::memcpy(&out, &raw, sizeof(out));
    }
    return out;
}
#endif

void ResolveExtendedTcrPrimitives(TqexTcrCompressStringFn &compress_out,
                                  TqexTcrScatterBoolFn &scatter_out) {
    compress_out = nullptr;
    scatter_out = nullptr;
    const TcrPrimitivesApiTable &api = GetTcrPrimitivesApi();
    if (!api.library_loaded || api.library_path.empty()) {
        return;
    }
#if !defined(_WIN32)
    static ExtendedTcrPrimitivesLoader loader;
    std::lock_guard<std::mutex> guard(loader.mu);
    if (loader.cached_path != api.library_path) {
        loader.cached_path = api.library_path;
        loader.compress_string = nullptr;
        loader.scatter_bool = nullptr;
        void *h = dlopen(api.library_path.c_str(), RTLD_LAZY | RTLD_LOCAL);
        if (h != nullptr) {
            loader.handle = h;
            loader.compress_string =
                ResolveBridgeSym<TqexTcrCompressStringFn>(h, "tqex_tcr_compress_string_v1");
            loader.scatter_bool =
                ResolveBridgeSym<TqexTcrScatterBoolFn>(h, "tqex_tcr_scatter_bool_v1");
        }
    }
    compress_out = loader.compress_string;
    scatter_out = loader.scatter_bool;
#endif
}

uint64_t TailMaskForRows(uint64_t row_count) {
    const uint64_t rem = row_count & 63ULL;
    if (rem == 0ULL) {
        return ~0ULL;
    }
    return (1ULL << rem) - 1ULL;
}

void InitInstr(TqexExprInstr &ins, uint8_t opcode, uint8_t dst, uint8_t s0, uint8_t s1, uint8_t s2,
               uint8_t res_type) {
    std::memset(&ins, 0, sizeof(ins));
    ins.opcode = opcode;
    ins.dst_reg = dst;
    ins.src0_reg = s0;
    ins.src1_reg = s1;
    ins.src2_reg = s2;
    ins.result_type = res_type;
}

void RunInternalExprVm(const TqexExprProgramDesc &prog, const TqexTcrColumnView *inputs,
                       uint32_t num_inputs, TqexTcrColumnView &dst, int32_t device_id) {
    const StringExprEngineApiTable &api = GetStringExprEngineApi();
    if (!api.library_loaded || api.expr_eval_vm == nullptr) {
        throw NotImplementedException("GPU expr VM symbol is unavailable in libtqex_rocm_fast.so");
    }
    const int32_t rc =
        api.expr_eval_vm(&prog, inputs, num_inputs, nullptr, 0u, &dst, device_id);
    if (rc != TQEX_EXPR_OK) {
        MapExprEngineStatusToDuckDBException(rc, "tcr_column_bridge");
    }
}

void ExtractConstantBits(const Value &val, const LogicalType &target_type, TqexTcrDType dtype,
                         int64_t &out_a, int64_t &out_b) {
    out_a = 0;
    out_b = 0;
    Value converted = val;
    if (converted.type() != target_type) {
        converted = converted.DefaultCastAs(target_type);
    }

    switch (dtype) {
    case TQEX_TCR_BOOL:
        out_a = BooleanValue::Get(converted) ? 1 : 0;
        return;
    case TQEX_TCR_I8:
        out_a = static_cast<int64_t>(TinyIntValue::Get(converted));
        return;
    case TQEX_TCR_I16:
        out_a = static_cast<int64_t>(SmallIntValue::Get(converted));
        return;
    case TQEX_TCR_I32:
        if (target_type.id() == LogicalTypeId::DATE) {
            out_a = static_cast<int64_t>(DateValue::Get(converted).days);
        } else {
            out_a = static_cast<int64_t>(IntegerValue::Get(converted));
        }
        return;
    case TQEX_TCR_I64:
        if (target_type.id() == LogicalTypeId::DECIMAL) {
            switch (target_type.InternalType()) {
            case PhysicalType::INT16:
                out_a = static_cast<int64_t>(SmallIntValue::Get(converted));
                return;
            case PhysicalType::INT32:
                out_a = static_cast<int64_t>(IntegerValue::Get(converted));
                return;
            case PhysicalType::INT64:
                out_a = BigIntValue::Get(converted);
                return;
            default:
                break;
            }
        } else if (target_type.id() == LogicalTypeId::TIMESTAMP ||
                   target_type.id() == LogicalTypeId::TIMESTAMP_TZ ||
                   target_type.id() == LogicalTypeId::TIMESTAMP_SEC ||
                   target_type.id() == LogicalTypeId::TIMESTAMP_MS ||
                   target_type.id() == LogicalTypeId::TIMESTAMP_NS) {
            out_a = TimestampValue::Get(converted).value;
            return;
        } else if (target_type.id() == LogicalTypeId::TIME) {
            out_a = TimeValue::Get(converted).micros;
            return;
        }
        out_a = BigIntValue::Get(converted);
        return;
    case TQEX_TCR_U8:
        out_a = static_cast<int64_t>(UTinyIntValue::Get(converted));
        return;
    case TQEX_TCR_U16:
        out_a = static_cast<int64_t>(USmallIntValue::Get(converted));
        return;
    case TQEX_TCR_U32:
        out_a = static_cast<int64_t>(UIntegerValue::Get(converted));
        return;
    case TQEX_TCR_U64: {
        const uint64_t u = UBigIntValue::Get(converted);
        std::memcpy(&out_a, &u, sizeof(u));
        return;
    }
    case TQEX_TCR_F32: {
        const float f = FloatValue::Get(converted);
        uint32_t bits = 0u;
        std::memcpy(&bits, &f, sizeof(bits));
        out_a = static_cast<int64_t>(bits);
        return;
    }
    case TQEX_TCR_F64: {
        const double d = DoubleValue::Get(converted);
        std::memcpy(&out_a, &d, sizeof(d));
        return;
    }
    case TQEX_TCR_I128: {
        const hugeint_t h = HugeIntValue::Get(converted);
        std::memcpy(&out_a, &h.lower, sizeof(h.lower));
        out_b = h.upper;
        return;
    }
    default:
        throw NotImplementedException("Unsupported constant dtype in MakeConstantColumnOnGpu");
    }
}

void UploadSingleFixedChunk(Vector &vec, uint64_t count, uint64_t row_offset,
                            const LogicalType &logical_type, TqexTcrDType dtype,
                            std::vector<uint8_t> &host_bytes, std::vector<uint64_t> &host_valid,
                            bool &has_nulls) {
    UnifiedVectorFormat vdata;
    vec.ToUnifiedFormat(static_cast<idx_t>(count), vdata);

    if (logical_type.id() == LogicalTypeId::SQLNULL) {
        if (count > 0) {
            has_nulls = true;
        }
        return;
    }

    if (logical_type.id() == LogicalTypeId::DECIMAL && dtype == TQEX_TCR_I64) {
        int64_t *dst = reinterpret_cast<int64_t *>(host_bytes.data());
        switch (logical_type.InternalType()) {
        case PhysicalType::INT16: {
            const int16_t *src = UnifiedVectorFormat::GetData<int16_t>(vdata);
            for (uint64_t i = 0; i < count; ++i) {
                const idx_t s = vdata.sel->get_index(static_cast<idx_t>(i));
                const uint64_t r = row_offset + i;
                if (vdata.validity.RowIsValid(s)) {
                    dst[r] = static_cast<int64_t>(src[s]);
                    host_valid[r >> 6] |= (1ULL << (r & 63ULL));
                } else {
                    dst[r] = 0;
                    has_nulls = true;
                }
            }
            return;
        }
        case PhysicalType::INT32: {
            const int32_t *src = UnifiedVectorFormat::GetData<int32_t>(vdata);
            for (uint64_t i = 0; i < count; ++i) {
                const idx_t s = vdata.sel->get_index(static_cast<idx_t>(i));
                const uint64_t r = row_offset + i;
                if (vdata.validity.RowIsValid(s)) {
                    dst[r] = static_cast<int64_t>(src[s]);
                    host_valid[r >> 6] |= (1ULL << (r & 63ULL));
                } else {
                    dst[r] = 0;
                    has_nulls = true;
                }
            }
            return;
        }
        case PhysicalType::INT64: {
            const int64_t *src = UnifiedVectorFormat::GetData<int64_t>(vdata);
            for (uint64_t i = 0; i < count; ++i) {
                const idx_t s = vdata.sel->get_index(static_cast<idx_t>(i));
                const uint64_t r = row_offset + i;
                if (vdata.validity.RowIsValid(s)) {
                    dst[r] = src[s];
                    host_valid[r >> 6] |= (1ULL << (r & 63ULL));
                } else {
                    dst[r] = 0;
                    has_nulls = true;
                }
            }
            return;
        }
        default:
            break;
        }
    }

    switch (dtype) {
    case TQEX_TCR_BOOL: {
        const bool *src = UnifiedVectorFormat::GetData<bool>(vdata);
        uint8_t *dst = host_bytes.data();
        for (uint64_t i = 0; i < count; ++i) {
            const idx_t s = vdata.sel->get_index(static_cast<idx_t>(i));
            const uint64_t r = row_offset + i;
            if (vdata.validity.RowIsValid(s)) {
                dst[r] = src[s] ? 1u : 0u;
                host_valid[r >> 6] |= (1ULL << (r & 63ULL));
            } else {
                dst[r] = 0u;
                has_nulls = true;
            }
        }
        return;
    }
    case TQEX_TCR_I8: {
        const int8_t *src = UnifiedVectorFormat::GetData<int8_t>(vdata);
        int8_t *dst = reinterpret_cast<int8_t *>(host_bytes.data());
        for (uint64_t i = 0; i < count; ++i) {
            const idx_t s = vdata.sel->get_index(static_cast<idx_t>(i));
            const uint64_t r = row_offset + i;
            if (vdata.validity.RowIsValid(s)) {
                dst[r] = src[s];
                host_valid[r >> 6] |= (1ULL << (r & 63ULL));
            } else {
                dst[r] = 0;
                has_nulls = true;
            }
        }
        return;
    }
    case TQEX_TCR_I16: {
        const int16_t *src = UnifiedVectorFormat::GetData<int16_t>(vdata);
        int16_t *dst = reinterpret_cast<int16_t *>(host_bytes.data());
        for (uint64_t i = 0; i < count; ++i) {
            const idx_t s = vdata.sel->get_index(static_cast<idx_t>(i));
            const uint64_t r = row_offset + i;
            if (vdata.validity.RowIsValid(s)) {
                dst[r] = src[s];
                host_valid[r >> 6] |= (1ULL << (r & 63ULL));
            } else {
                dst[r] = 0;
                has_nulls = true;
            }
        }
        return;
    }
    case TQEX_TCR_I32: {
        const int32_t *src = UnifiedVectorFormat::GetData<int32_t>(vdata);
        int32_t *dst = reinterpret_cast<int32_t *>(host_bytes.data());
        for (uint64_t i = 0; i < count; ++i) {
            const idx_t s = vdata.sel->get_index(static_cast<idx_t>(i));
            const uint64_t r = row_offset + i;
            if (vdata.validity.RowIsValid(s)) {
                dst[r] = src[s];
                host_valid[r >> 6] |= (1ULL << (r & 63ULL));
            } else {
                dst[r] = 0;
                has_nulls = true;
            }
        }
        return;
    }
    case TQEX_TCR_I64: {
        const int64_t *src = UnifiedVectorFormat::GetData<int64_t>(vdata);
        int64_t *dst = reinterpret_cast<int64_t *>(host_bytes.data());
        for (uint64_t i = 0; i < count; ++i) {
            const idx_t s = vdata.sel->get_index(static_cast<idx_t>(i));
            const uint64_t r = row_offset + i;
            if (vdata.validity.RowIsValid(s)) {
                dst[r] = src[s];
                host_valid[r >> 6] |= (1ULL << (r & 63ULL));
            } else {
                dst[r] = 0;
                has_nulls = true;
            }
        }
        return;
    }
    case TQEX_TCR_U8: {
        const uint8_t *src = UnifiedVectorFormat::GetData<uint8_t>(vdata);
        uint8_t *dst = host_bytes.data();
        for (uint64_t i = 0; i < count; ++i) {
            const idx_t s = vdata.sel->get_index(static_cast<idx_t>(i));
            const uint64_t r = row_offset + i;
            if (vdata.validity.RowIsValid(s)) {
                dst[r] = src[s];
                host_valid[r >> 6] |= (1ULL << (r & 63ULL));
            } else {
                dst[r] = 0u;
                has_nulls = true;
            }
        }
        return;
    }
    case TQEX_TCR_U16: {
        const uint16_t *src = UnifiedVectorFormat::GetData<uint16_t>(vdata);
        uint16_t *dst = reinterpret_cast<uint16_t *>(host_bytes.data());
        for (uint64_t i = 0; i < count; ++i) {
            const idx_t s = vdata.sel->get_index(static_cast<idx_t>(i));
            const uint64_t r = row_offset + i;
            if (vdata.validity.RowIsValid(s)) {
                dst[r] = src[s];
                host_valid[r >> 6] |= (1ULL << (r & 63ULL));
            } else {
                dst[r] = 0u;
                has_nulls = true;
            }
        }
        return;
    }
    case TQEX_TCR_U32: {
        const uint32_t *src = UnifiedVectorFormat::GetData<uint32_t>(vdata);
        uint32_t *dst = reinterpret_cast<uint32_t *>(host_bytes.data());
        for (uint64_t i = 0; i < count; ++i) {
            const idx_t s = vdata.sel->get_index(static_cast<idx_t>(i));
            const uint64_t r = row_offset + i;
            if (vdata.validity.RowIsValid(s)) {
                dst[r] = src[s];
                host_valid[r >> 6] |= (1ULL << (r & 63ULL));
            } else {
                dst[r] = 0u;
                has_nulls = true;
            }
        }
        return;
    }
    case TQEX_TCR_U64: {
        const uint64_t *src = UnifiedVectorFormat::GetData<uint64_t>(vdata);
        uint64_t *dst = reinterpret_cast<uint64_t *>(host_bytes.data());
        for (uint64_t i = 0; i < count; ++i) {
            const idx_t s = vdata.sel->get_index(static_cast<idx_t>(i));
            const uint64_t r = row_offset + i;
            if (vdata.validity.RowIsValid(s)) {
                dst[r] = src[s];
                host_valid[r >> 6] |= (1ULL << (r & 63ULL));
            } else {
                dst[r] = 0ULL;
                has_nulls = true;
            }
        }
        return;
    }
    case TQEX_TCR_F32: {
        const float *src = UnifiedVectorFormat::GetData<float>(vdata);
        float *dst = reinterpret_cast<float *>(host_bytes.data());
        for (uint64_t i = 0; i < count; ++i) {
            const idx_t s = vdata.sel->get_index(static_cast<idx_t>(i));
            const uint64_t r = row_offset + i;
            if (vdata.validity.RowIsValid(s)) {
                dst[r] = src[s];
                host_valid[r >> 6] |= (1ULL << (r & 63ULL));
            } else {
                dst[r] = 0.0f;
                has_nulls = true;
            }
        }
        return;
    }
    case TQEX_TCR_F64: {
        const double *src = UnifiedVectorFormat::GetData<double>(vdata);
        double *dst = reinterpret_cast<double *>(host_bytes.data());
        for (uint64_t i = 0; i < count; ++i) {
            const idx_t s = vdata.sel->get_index(static_cast<idx_t>(i));
            const uint64_t r = row_offset + i;
            if (vdata.validity.RowIsValid(s)) {
                dst[r] = src[s];
                host_valid[r >> 6] |= (1ULL << (r & 63ULL));
            } else {
                dst[r] = 0.0;
                has_nulls = true;
            }
        }
        return;
    }
    case TQEX_TCR_I128: {
        const hugeint_t *src = UnifiedVectorFormat::GetData<hugeint_t>(vdata);
        TqexTcrI128 *dst = reinterpret_cast<TqexTcrI128 *>(host_bytes.data());
        for (uint64_t i = 0; i < count; ++i) {
            const idx_t s = vdata.sel->get_index(static_cast<idx_t>(i));
            const uint64_t r = row_offset + i;
            if (vdata.validity.RowIsValid(s)) {
                dst[r].lo = src[s].lower;
                dst[r].hi = src[s].upper;
                host_valid[r >> 6] |= (1ULL << (r & 63ULL));
            } else {
                dst[r].lo = 0ULL;
                dst[r].hi = 0LL;
                has_nulls = true;
            }
        }
        return;
    }
    default:
        throw NotImplementedException("Unsupported fixed-width dtype in UploadSingleFixedChunk");
    }
}

void UploadSingleVarcharChunk(Vector &vec, uint64_t count, uint64_t row_offset,
                              std::vector<uint32_t> &host_offsets,
                              std::vector<uint32_t> &host_lengths,
                              std::vector<uint8_t> &host_chars,
                              std::vector<uint64_t> &host_valid, bool &has_nulls) {
    UnifiedVectorFormat vdata;
    vec.ToUnifiedFormat(static_cast<idx_t>(count), vdata);
    const string_t *src = UnifiedVectorFormat::GetData<string_t>(vdata);
    for (uint64_t i = 0; i < count; ++i) {
        const idx_t s = vdata.sel->get_index(static_cast<idx_t>(i));
        const uint64_t r = row_offset + i;
        const uint32_t cur_off = static_cast<uint32_t>(host_chars.size());
        host_offsets[r] = cur_off;
        if (vdata.validity.RowIsValid(s)) {
            const uint32_t len = static_cast<uint32_t>(src[s].GetSize());
            if (host_chars.size() + len >
                static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
                throw OutOfRangeException("VARCHAR column exceeds 4 GiB flat buffer limit");
            }
            if (len > 0u) {
                const uint8_t *raw = reinterpret_cast<const uint8_t *>(src[s].GetData());
                host_chars.insert(host_chars.end(), raw, raw + len);
            }
            host_lengths[r] = len;
            host_valid[r >> 6] |= (1ULL << (r & 63ULL));
        } else {
            host_lengths[r] = 0u;
            has_nulls = true;
        }
    }
}

} // namespace

// ============================================================================
// TcrDeviceBuffer (Ref-Counted Zero-Copy Device Allocation)
// ============================================================================

struct TcrDeviceBuffer::Block {
    void *ptr;
    uint64_t bytes;
    int32_t device_id;

    Block(void *p, uint64_t b, int32_t d) : ptr(p), bytes(b), device_id(d) {}
    ~Block() {
        if (ptr != nullptr) {
            const TcrPrimitivesApiTable &api = GetTcrPrimitivesApi();
            if (api.device_free != nullptr) {
                (void)api.device_free(ptr, device_id);
            }
            ptr = nullptr;
            bytes = 0;
        }
    }

    Block(const Block &) = delete;
    Block &operator=(const Block &) = delete;
};

TcrDeviceBuffer::TcrDeviceBuffer() : block_(), device_id_(0) {}

TcrDeviceBuffer::TcrDeviceBuffer(std::shared_ptr<Block> block)
    : block_(std::move(block)), device_id_(block_ ? block_->device_id : 0) {}

TcrDeviceBuffer::TcrDeviceBuffer(uint64_t bytes, int32_t device_id)
    : block_(), device_id_(device_id) {
    Allocate(bytes, device_id);
}

TcrDeviceBuffer::~TcrDeviceBuffer() {
    Reset();
}

TcrDeviceBuffer::TcrDeviceBuffer(TcrDeviceBuffer &&other) noexcept
    : block_(std::move(other.block_)), device_id_(other.device_id_) {}

TcrDeviceBuffer &TcrDeviceBuffer::operator=(TcrDeviceBuffer &&other) noexcept {
    if (this != &other) {
        block_ = std::move(other.block_);
        device_id_ = other.device_id_;
    }
    return *this;
}

TcrDeviceBuffer TcrDeviceBuffer::Share() const {
    return TcrDeviceBuffer(block_);
}

TcrDeviceBuffer TcrDeviceBuffer::Adopt(void *raw_ptr, uint64_t bytes, int32_t device_id) {
    TcrDeviceBuffer out;
    out.device_id_ = device_id;
    if (raw_ptr != nullptr) {
        out.block_ = std::make_shared<Block>(raw_ptr, bytes, device_id);
    }
    return out;
}

void TcrDeviceBuffer::Allocate(uint64_t bytes, int32_t device_id) {
    Reset();
    device_id_ = device_id;
    if (bytes == 0ULL) {
        return;
    }
    const TcrPrimitivesApiTable &api = RequireTcrPrimitivesApi();
    void *raw = nullptr;
    const int32_t rc = api.device_alloc(bytes, &raw, device_id);
    CheckTcrStatus(rc, "tqex_tcr_device_alloc_v1");
    block_ = std::make_shared<Block>(raw, bytes, device_id);
}

void TcrDeviceBuffer::Reset() {
    block_.reset();
}

void *TcrDeviceBuffer::Data() const {
    return block_ ? block_->ptr : nullptr;
}

uint64_t TcrDeviceBuffer::SizeBytes() const {
    return block_ ? block_->bytes : 0ULL;
}

int32_t TcrDeviceBuffer::DeviceId() const {
    return block_ ? block_->device_id : device_id_;
}

bool TcrDeviceBuffer::Empty() const {
    return !block_ || block_->ptr == nullptr || block_->bytes == 0ULL;
}

void TcrDeviceBuffer::CopyFromHost(const void *host_src, uint64_t copy_bytes) const {
    if (copy_bytes == 0ULL) {
        return;
    }
    if (!block_ || block_->ptr == nullptr || host_src == nullptr || copy_bytes > block_->bytes) {
        throw InternalException("TcrDeviceBuffer::CopyFromHost out-of-bounds copy");
    }
    const TcrPrimitivesApiTable &api = RequireTcrPrimitivesApi();
    CheckTcrStatus(api.memcpy_h2d(block_->ptr, host_src, copy_bytes, block_->device_id),
                   "tqex_tcr_memcpy_h2d_v1");
}

void TcrDeviceBuffer::CopyToHost(void *host_dst, uint64_t copy_bytes) const {
    if (copy_bytes == 0ULL) {
        return;
    }
    if (!block_ || block_->ptr == nullptr || host_dst == nullptr || copy_bytes > block_->bytes) {
        throw InternalException("TcrDeviceBuffer::CopyToHost out-of-bounds copy");
    }
    const TcrPrimitivesApiTable &api = RequireTcrPrimitivesApi();
    CheckTcrStatus(api.memcpy_d2h(host_dst, block_->ptr, copy_bytes, block_->device_id),
                   "tqex_tcr_memcpy_d2h_v1");
}

void TcrDeviceBuffer::Memset(int32_t byte_value, uint64_t set_bytes) const {
    if (set_bytes == 0ULL) {
        return;
    }
    if (!block_ || block_->ptr == nullptr || set_bytes > block_->bytes) {
        throw InternalException("TcrDeviceBuffer::Memset out-of-bounds memset");
    }
    const TcrPrimitivesApiTable &api = RequireTcrPrimitivesApi();
    CheckTcrStatus(api.device_memset(block_->ptr, byte_value, set_bytes, block_->device_id),
                   "tqex_tcr_device_memset_v1");
}

// ============================================================================
// TcrDeviceColumn & TcrDeviceTable
// ============================================================================

TcrDeviceColumn::TcrDeviceColumn()
    : logical_type(LogicalType::INVALID),
      dtype(TQEX_TCR_I64),
      row_count(0),
      byte_count(0),
      has_nulls(false),
      device_id(0),
      storage_kind(TQEX_TCR_STORAGE_FLAT),
      ref_table_hash(0),
      ref_table_rows(0),
      ref_col_idx(0) {}

TcrDeviceColumn::TcrDeviceColumn(TcrDeviceColumn &&other) noexcept
    : logical_type(std::move(other.logical_type)),
      dtype(other.dtype),
      row_count(other.row_count),
      byte_count(other.byte_count),
      has_nulls(other.has_nulls),
      device_id(other.device_id),
      storage_kind(other.storage_kind),
      ref_table_hash(other.ref_table_hash),
      ref_table_rows(other.ref_table_rows),
      ref_col_idx(other.ref_col_idx),
      data(std::move(other.data)),
      offsets(std::move(other.offsets)),
      lengths(std::move(other.lengths)),
      valid_bits(std::move(other.valid_bits)) {
    other.row_count = 0;
    other.byte_count = 0;
    other.has_nulls = false;
    other.storage_kind = TQEX_TCR_STORAGE_FLAT;
    other.ref_table_hash = 0;
    other.ref_table_rows = 0;
    other.ref_col_idx = 0;
}

TcrDeviceColumn &TcrDeviceColumn::operator=(TcrDeviceColumn &&other) noexcept {
    if (this != &other) {
        logical_type = std::move(other.logical_type);
        dtype = other.dtype;
        row_count = other.row_count;
        byte_count = other.byte_count;
        has_nulls = other.has_nulls;
        device_id = other.device_id;
        storage_kind = other.storage_kind;
        ref_table_hash = other.ref_table_hash;
        ref_table_rows = other.ref_table_rows;
        ref_col_idx = other.ref_col_idx;
        data = std::move(other.data);
        offsets = std::move(other.offsets);
        lengths = std::move(other.lengths);
        valid_bits = std::move(other.valid_bits);
        other.row_count = 0;
        other.byte_count = 0;
        other.has_nulls = false;
        other.storage_kind = TQEX_TCR_STORAGE_FLAT;
        other.ref_table_hash = 0;
        other.ref_table_rows = 0;
        other.ref_col_idx = 0;
    }
    return *this;
}

TqexTcrColumnView TcrDeviceColumn::MakeView() const {
    TqexTcrColumnView v;
    std::memset(&v, 0, sizeof(v));
    v.data = data.Data();
    v.offsets = offsets.As<uint32_t>();
    v.lengths = lengths.As<uint32_t>();
    v.valid_bits = valid_bits.As<uint64_t>();
    v.row_count = row_count;
    v.byte_count = byte_count;
    v.dtype = static_cast<int32_t>(dtype);
    v.storage_kind = static_cast<int32_t>(storage_kind);
    v.has_nulls = has_nulls ? 1u : 0u;
    v.ref_table_hash = ref_table_hash;
    v.ref_table_rows = ref_table_rows;
    v.ref_col_idx = ref_col_idx;
    return v;
}

TqexTcrColumnView TcrDeviceColumn::MakeMutableView() {
    return MakeView();
}

TcrDeviceTable::TcrDeviceTable()
    : row_count(0),
      device_id(0),
      has_filter_bitmask(false),
      has_filter_surviving_count(false),
      filter_surviving_count(0ULL) {}

TcrDeviceTable::TcrDeviceTable(TcrDeviceTable &&other) noexcept
    : row_count(other.row_count),
      device_id(other.device_id),
      columns(std::move(other.columns)),
      bindings(std::move(other.bindings)),
      has_filter_bitmask(other.has_filter_bitmask),
      filter_bitmask(std::move(other.filter_bitmask)),
      has_filter_surviving_count(other.has_filter_surviving_count),
      filter_surviving_count(other.filter_surviving_count),
      filter_surviving_row_ids(std::move(other.filter_surviving_row_ids)) {
    other.row_count = 0;
    other.has_filter_bitmask = false;
    other.has_filter_surviving_count = false;
    other.filter_surviving_count = 0ULL;
}

TcrDeviceTable &TcrDeviceTable::operator=(TcrDeviceTable &&other) noexcept {
    if (this != &other) {
        row_count = other.row_count;
        device_id = other.device_id;
        columns = std::move(other.columns);
        bindings = std::move(other.bindings);
        has_filter_bitmask = other.has_filter_bitmask;
        filter_bitmask = std::move(other.filter_bitmask);
        has_filter_surviving_count = other.has_filter_surviving_count;
        filter_surviving_count = other.filter_surviving_count;
        filter_surviving_row_ids = std::move(other.filter_surviving_row_ids);
        other.row_count = 0;
        other.has_filter_bitmask = false;
        other.has_filter_surviving_count = false;
        other.filter_surviving_count = 0ULL;
    }
    return *this;
}

bool TcrDeviceTable::FindColumnByBinding(const ColumnBinding &binding, idx_t &out_idx) const {
    for (idx_t i = 0; i < bindings.size(); ++i) {
        if (bindings[i] == binding) {
            out_idx = i;
            return true;
        }
    }
    return false;
}

TqexTcrTableDesc TcrDeviceTable::BuildTableDesc(std::vector<TqexTcrColumnView> &views_out) const {
    views_out.clear();
    views_out.reserve(columns.size());
    for (size_t i = 0; i < columns.size(); ++i) {
        views_out.push_back(columns[i].MakeView());
    }
    TqexTcrTableDesc desc;
    std::memset(&desc, 0, sizeof(desc));
    desc.num_cols = static_cast<uint32_t>(views_out.size());
    desc.row_count = row_count;
    desc.cols = views_out.empty() ? nullptr : &views_out[0];
    return desc;
}

// ============================================================================
// Status, DType & Allocation Helpers
// ============================================================================

void CheckTcrStatus(int32_t status, const char *op_name) {
    if (status == TQEX_TCR_OK) {
        return;
    }
    const std::string tag = op_name ? std::string(op_name) : std::string("tcr_primitive");
    switch (status) {
    case TQEX_TCR_ERR_OVERFLOW:
        throw OutOfRangeException("Overflow in GPU primitive " + tag);
    case TQEX_TCR_ERR_UNSUPPORTED_DTYPE:
        throw NotImplementedException("Unsupported dtype in GPU primitive " + tag);
    case TQEX_TCR_ERR_DEVICE_ALLOC:
        throw OutOfMemoryException("GPU_VRAM_OOM: GPU VRAM allocation failed in " + tag);
    default:
        throw InternalException("GPU primitive " + tag + " failed with status " +
                                std::to_string(status));
    }
}

void CheckQueryCancelled(const ClientContext &client) {
    if (client.interrupted) {
        throw InterruptException();
    }
}

bool TryMapLogicalTypeToBridgeDType(const LogicalType &type, TqexTcrDType &out_dtype) {
    uint8_t dec_w = 0;
    uint8_t dec_s = 0;
    if (ExprProgramLowerer::TryMapLogicalTypeToTcrDType(type, out_dtype, dec_w, dec_s)) {
        return true;
    }
    switch (type.id()) {
    case LogicalTypeId::TIME:
    case LogicalTypeId::TIMESTAMP_SEC:
    case LogicalTypeId::TIMESTAMP_MS:
    case LogicalTypeId::TIMESTAMP_NS:
    case LogicalTypeId::TIMESTAMP_TZ:
        out_dtype = TQEX_TCR_I64;
        return true;
    case LogicalTypeId::SQLNULL:
        out_dtype = TQEX_TCR_I32;
        return true;
    default:
        return false;
    }
}

uint64_t TcrDTypeElementBytes(TqexTcrDType dtype) {
    switch (dtype) {
    case TQEX_TCR_BOOL:
    case TQEX_TCR_I8:
    case TQEX_TCR_U8:
        return 1ULL;
    case TQEX_TCR_I16:
    case TQEX_TCR_U16:
        return 2ULL;
    case TQEX_TCR_I32:
    case TQEX_TCR_U32:
    case TQEX_TCR_F32:
        return 4ULL;
    case TQEX_TCR_I64:
    case TQEX_TCR_U64:
    case TQEX_TCR_F64:
        return 8ULL;
    case TQEX_TCR_I128:
        return 16ULL;
    case TQEX_TCR_VARCHAR:
        return 0ULL;
    default:
        return 0ULL;
    }
}

uint64_t BitmaskWordCount(uint64_t row_count) {
    return (row_count + 63ULL) / 64ULL;
}

TcrDeviceColumn AllocateDeviceColumn(const LogicalType &logical_type, TqexTcrDType dtype,
                                     uint64_t row_count, uint64_t varchar_bytes,
                                     bool alloc_valid_bits, int32_t device_id) {
    TcrDeviceColumn col;
    col.logical_type = logical_type;
    col.dtype = dtype;
    col.row_count = row_count;
    col.byte_count = (dtype == TQEX_TCR_VARCHAR) ? varchar_bytes : 0ULL;
    col.has_nulls = false;
    col.device_id = device_id;

    if (dtype == TQEX_TCR_VARCHAR) {
        const uint64_t alloc_chars = (varchar_bytes > 0ULL) ? varchar_bytes : 16ULL;
        col.data.Allocate(alloc_chars, device_id);
        col.offsets.Allocate((row_count + 1ULL) * sizeof(uint32_t), device_id);
        if (row_count == 0ULL) {
            col.offsets.Memset(0, sizeof(uint32_t));
        } else {
            col.lengths.Allocate(row_count * sizeof(uint32_t), device_id);
        }
    } else if (row_count > 0ULL) {
        const uint64_t elem_sz = TcrDTypeElementBytes(dtype);
        col.data.Allocate(row_count * elem_sz, device_id);
    }

    // Output buffers are overwritten by upload/gather/compute kernels; avoid default-stream
    // zero-fills here (MakeAllNullColumnOnGpu zeroes explicitly).
    if (alloc_valid_bits && row_count > 0ULL) {
        const uint64_t words = BitmaskWordCount(row_count);
        col.valid_bits.Allocate(words * sizeof(uint64_t), device_id);
    }
    return col;
}

void FillAllValidBitmaskOnGpu(TcrDeviceColumn &col, int32_t device_id) {
    if (col.row_count == 0ULL) {
        col.has_nulls = false;
        return;
    }
    const uint64_t words = BitmaskWordCount(col.row_count);
    if (!col.valid_bits.IsUnique() || col.valid_bits.SizeBytes() < words * sizeof(uint64_t)) {
        col.valid_bits.Allocate(words * sizeof(uint64_t), device_id);
    }
    col.valid_bits.Memset(0xFF, words * sizeof(uint64_t));
    const uint64_t tail_mask = TailMaskForRows(col.row_count);
    if (tail_mask != ~0ULL) {
        const TcrPrimitivesApiTable &api = RequireTcrPrimitivesApi();
        uint64_t *d_last = col.valid_bits.As<uint64_t>() + (words - 1ULL);
        CheckTcrStatus(api.memcpy_h2d(d_last, &tail_mask, sizeof(uint64_t), device_id),
                       "FillAllValidBitmaskOnGpu:tail");
    }
    col.has_nulls = false;
}

void EnsureVarcharLengthsOnGpu(TcrDeviceColumn &col, int32_t device_id) {
    if (col.dtype != TQEX_TCR_VARCHAR || col.row_count == 0ULL) {
        return;
    }
    if (col.IsStoreRef()) {
        EnsureFlatOnGpu(col, device_id);
    }
    if (!col.lengths.Empty() && col.lengths.SizeBytes() >= col.row_count * sizeof(uint32_t)) {
        return;
    }
    if (col.offsets.Empty()) {
        throw InternalException("VARCHAR device column missing both offsets and lengths");
    }
    col.lengths.Allocate(col.row_count * sizeof(uint32_t), device_id);

    // Compute lengths[i] = offsets[i + 1] - offsets[i] purely on GPU via E3 VM.
    TqexTcrColumnView in_views[2];
    std::memset(in_views, 0, sizeof(in_views));
    in_views[0].data = col.offsets.As<uint32_t>() + 1;
    in_views[0].row_count = col.row_count;
    in_views[0].dtype = TQEX_TCR_U32;
    in_views[0].storage_kind = TQEX_TCR_STORAGE_FLAT;

    in_views[1].data = col.offsets.As<uint32_t>();
    in_views[1].row_count = col.row_count;
    in_views[1].dtype = TQEX_TCR_U32;
    in_views[1].storage_kind = TQEX_TCR_STORAGE_FLAT;

    TqexTcrColumnView out_view;
    std::memset(&out_view, 0, sizeof(out_view));
    out_view.data = col.lengths.Data();
    out_view.row_count = col.row_count;
    out_view.dtype = TQEX_TCR_U32;
    out_view.storage_kind = TQEX_TCR_STORAGE_FLAT;

    TqexExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.num_instructions = 3;
    prog.output_reg = 2;
    prog.output_dtype = TQEX_TCR_U32;
    prog.num_inputs = 2;
    prog.max_live_regs = 3;
    InitInstr(prog.instructions[0], TQEX_EOP_COLUMN, 0, 0, 0, 0, TQEX_TCR_U32);
    InitInstr(prog.instructions[1], TQEX_EOP_COLUMN, 1, 1, 0, 0, TQEX_TCR_U32);
    InitInstr(prog.instructions[2], TQEX_EOP_SUBTRACT, 2, 0, 1, 0, TQEX_TCR_U32);

    RunInternalExprVm(prog, in_views, 2u, out_view, device_id);
}

TcrDeviceColumn MakeAllNullColumnOnGpu(const LogicalType &logical_type, uint64_t row_count,
                                       int32_t device_id) {
    TqexTcrDType dtype = TQEX_TCR_I32;
    if (!TryMapLogicalTypeToBridgeDType(logical_type, dtype)) {
        throw NotImplementedException("Unsupported type for all-NULL GPU column: " +
                                      logical_type.ToString());
    }
    TcrDeviceColumn col = AllocateDeviceColumn(logical_type, dtype, row_count, 0ULL, true,
                                               device_id);
    if (row_count > 0ULL) {
        const uint64_t words = BitmaskWordCount(row_count);
        col.valid_bits.Memset(0, words * sizeof(uint64_t));
        if (dtype == TQEX_TCR_VARCHAR) {
            col.offsets.Memset(0, (row_count + 1ULL) * sizeof(uint32_t));
            col.lengths.Memset(0, row_count * sizeof(uint32_t));
        } else {
            col.data.Memset(0, row_count * TcrDTypeElementBytes(dtype));
        }
    }
    col.has_nulls = (row_count > 0ULL);
    return col;
}

TcrDeviceColumn MakeConstantColumnOnGpu(const Value &val, const LogicalType &target_type,
                                        uint64_t row_count, int32_t device_id) {
    if (val.IsNull() || target_type.id() == LogicalTypeId::SQLNULL) {
        return MakeAllNullColumnOnGpu(target_type, row_count, device_id);
    }
    TqexTcrDType dtype = TQEX_TCR_I64;
    if (!TryMapLogicalTypeToBridgeDType(target_type, dtype)) {
        throw NotImplementedException("Unsupported constant type on GPU: " +
                                      target_type.ToString());
    }
    if (row_count == 0ULL) {
        return AllocateDeviceColumn(target_type, dtype, 0ULL, 0ULL, true, device_id);
    }

    if (dtype == TQEX_TCR_VARCHAR) {
        Value str_val = (val.type() == LogicalType::VARCHAR)
                            ? val
                            : val.DefaultCastAs(LogicalType::VARCHAR);
        const std::string s = StringValue::Get(str_val);
        TcrDeviceColumn one =
            AllocateDeviceColumn(target_type, TQEX_TCR_VARCHAR, 1ULL, s.size(), true, device_id);
        const uint32_t offs[2] = {0u, static_cast<uint32_t>(s.size())};
        const uint32_t len = static_cast<uint32_t>(s.size());
        one.offsets.CopyFromHost(offs, sizeof(offs));
        one.lengths.CopyFromHost(&len, sizeof(len));
        if (!s.empty()) {
            one.data.CopyFromHost(s.data(), s.size());
        }
        FillAllValidBitmaskOnGpu(one, device_id);
        if (row_count == 1ULL) {
            return one;
        }
        TcrDeviceBuffer zeros(row_count * sizeof(int32_t), device_id);
        zeros.Memset(0, row_count * sizeof(int32_t));
        return GatherTcrColumn(one, zeros.As<int32_t>(), row_count, false, device_id);
    }

    int64_t scalar_a = 0;
    int64_t scalar_b = 0;
    ExtractConstantBits(val, target_type, dtype, scalar_a, scalar_b);
    TcrDeviceColumn col =
        AllocateDeviceColumn(target_type, dtype, row_count, 0ULL, true, device_id);
    TqexTcrColumnView view = col.MakeMutableView();
    const TcrPrimitivesApiTable &api = RequireTcrPrimitivesApi();
    CheckTcrStatus(api.elementwise_where(TQEX_TCR_EW_FILL, nullptr, nullptr, nullptr, scalar_a,
                                         scalar_b, &view, device_id),
                   "tqex_tcr_elementwise_where_v1(FILL)");
    col.has_nulls = (view.has_nulls != 0u);
    return col;
}

TcrDeviceBuffer MakeArangeI32OnGpu(int64_t start, uint64_t count, int32_t device_id) {
    TcrDeviceBuffer buf(count * sizeof(int32_t), device_id);
    if (count == 0ULL) {
        return buf;
    }
    TqexTcrColumnView view;
    std::memset(&view, 0, sizeof(view));
    view.data = buf.Data();
    view.row_count = count;
    view.dtype = TQEX_TCR_I32;
    view.storage_kind = TQEX_TCR_STORAGE_FLAT;
    const TcrPrimitivesApiTable &api = RequireTcrPrimitivesApi();
    CheckTcrStatus(api.elementwise_where(TQEX_TCR_EW_ARANGE, nullptr, nullptr, nullptr, start, 1LL,
                                         &view, device_id),
                   "tqex_tcr_elementwise_where_v1(ARANGE)");
    return buf;
}

// ============================================================================
// Bidirectional DuckDB <-> GPU VRAM Transfer
// ============================================================================

TcrDeviceColumn UploadVectorToTcrColumn(Vector &src_vec, uint64_t count,
                                        const LogicalType &logical_type, int32_t device_id) {
    TqexTcrDType dtype = TQEX_TCR_I64;
    if (!TryMapLogicalTypeToBridgeDType(logical_type, dtype)) {
        throw NotImplementedException("Unsupported column type for GPU upload: " +
                                      logical_type.ToString());
    }
    if (count == 0ULL) {
        return AllocateDeviceColumn(logical_type, dtype, 0ULL, 0ULL, true, device_id);
    }

    const uint64_t words = BitmaskWordCount(count);
    std::vector<uint64_t> host_valid(static_cast<size_t>(words), 0ULL);
    bool has_nulls = false;

    if (dtype == TQEX_TCR_VARCHAR) {
        std::vector<uint32_t> host_offsets(static_cast<size_t>(count + 1ULL), 0u);
        std::vector<uint32_t> host_lengths(static_cast<size_t>(count), 0u);
        std::vector<uint8_t> host_chars;
        UploadSingleVarcharChunk(src_vec, count, 0ULL, host_offsets, host_lengths, host_chars,
                                 host_valid, has_nulls);
        host_offsets[static_cast<size_t>(count)] = static_cast<uint32_t>(host_chars.size());

        TcrDeviceColumn col = AllocateDeviceColumn(logical_type, TQEX_TCR_VARCHAR, count,
                                                   host_chars.size(), true, device_id);
        if (!host_chars.empty()) {
            col.data.CopyFromHost(host_chars.data(), host_chars.size());
        }
        col.offsets.CopyFromHost(host_offsets.data(), (count + 1ULL) * sizeof(uint32_t));
        col.lengths.CopyFromHost(host_lengths.data(), count * sizeof(uint32_t));
        col.valid_bits.CopyFromHost(host_valid.data(), words * sizeof(uint64_t));
        col.byte_count = host_chars.size();
        col.has_nulls = has_nulls;
        return col;
    }

    const uint64_t elem_sz = TcrDTypeElementBytes(dtype);
    std::vector<uint8_t> host_bytes(static_cast<size_t>(count * elem_sz), 0u);
    UploadSingleFixedChunk(src_vec, count, 0ULL, logical_type, dtype, host_bytes, host_valid,
                           has_nulls);

    TcrDeviceColumn col = AllocateDeviceColumn(logical_type, dtype, count, 0ULL, true, device_id);
    col.data.CopyFromHost(host_bytes.data(), count * elem_sz);
    col.valid_bits.CopyFromHost(host_valid.data(), words * sizeof(uint64_t));
    col.has_nulls = has_nulls;
    return col;
}

TcrDeviceTable UploadCollectionToTcrTable(const ColumnDataCollection &src,
                                          const vector<ColumnBinding> &bindings,
                                          int32_t device_id) {
    const vector<LogicalType> &types = src.Types();
    const uint64_t total_rows = static_cast<uint64_t>(src.Count());
    const size_t ncols = types.size();

    TcrDeviceTable table;
    table.row_count = total_rows;
    table.device_id = device_id;
    table.bindings = bindings;
    if (table.bindings.size() != ncols) {
        table.bindings.resize(ncols);
        for (size_t c = 0; c < ncols; ++c) {
            table.bindings[c] = ColumnBinding(0, c);
        }
    }

    std::vector<TqexTcrDType> dtypes(ncols, TQEX_TCR_I64);
    for (size_t c = 0; c < ncols; ++c) {
        if (!TryMapLogicalTypeToBridgeDType(types[c], dtypes[c])) {
            throw NotImplementedException("Unsupported column type in GPU table upload: " +
                                          types[c].ToString());
        }
    }

    if (total_rows == 0ULL) {
        table.columns.reserve(ncols);
        for (size_t c = 0; c < ncols; ++c) {
            table.columns.push_back(
                AllocateDeviceColumn(types[c], dtypes[c], 0ULL, 0ULL, true, device_id));
        }
        return table;
    }

    const uint64_t words = BitmaskWordCount(total_rows);
    std::vector<std::vector<uint8_t>> fixed_bufs(ncols);
    std::vector<std::vector<uint32_t>> str_offsets(ncols);
    std::vector<std::vector<uint32_t>> str_lengths(ncols);
    std::vector<std::vector<uint8_t>> str_chars(ncols);
    std::vector<std::vector<uint64_t>> valid_bufs(ncols);
    std::vector<uint8_t> has_nulls(ncols, 0u);

    for (size_t c = 0; c < ncols; ++c) {
        valid_bufs[c].assign(static_cast<size_t>(words), 0ULL);
        if (dtypes[c] == TQEX_TCR_VARCHAR) {
            str_offsets[c].assign(static_cast<size_t>(total_rows + 1ULL), 0u);
            str_lengths[c].assign(static_cast<size_t>(total_rows), 0u);
            str_chars[c].reserve(static_cast<size_t>(total_rows * 16ULL));
        } else {
            fixed_bufs[c].assign(static_cast<size_t>(total_rows * TcrDTypeElementBytes(dtypes[c])),
                                 0u);
        }
    }

    ColumnDataScanState scan_state;
    src.InitializeScan(scan_state);
    DataChunk chunk;
    src.InitializeScanChunk(chunk);
    uint64_t row_offset = 0ULL;
    while (src.Scan(scan_state, chunk)) {
        const uint64_t cnt = static_cast<uint64_t>(chunk.size());
        if (cnt == 0ULL) {
            continue;
        }
        for (size_t c = 0; c < ncols; ++c) {
            bool col_null = (has_nulls[c] != 0u);
            if (dtypes[c] == TQEX_TCR_VARCHAR) {
                UploadSingleVarcharChunk(chunk.data[c], cnt, row_offset, str_offsets[c],
                                         str_lengths[c], str_chars[c], valid_bufs[c], col_null);
            } else {
                UploadSingleFixedChunk(chunk.data[c], cnt, row_offset, types[c], dtypes[c],
                                       fixed_bufs[c], valid_bufs[c], col_null);
            }
            has_nulls[c] = col_null ? 1u : 0u;
        }
        row_offset += cnt;
    }

    table.columns.reserve(ncols);
    for (size_t c = 0; c < ncols; ++c) {
        if (dtypes[c] == TQEX_TCR_VARCHAR) {
            str_offsets[c][static_cast<size_t>(total_rows)] =
                static_cast<uint32_t>(str_chars[c].size());
            TcrDeviceColumn col = AllocateDeviceColumn(types[c], TQEX_TCR_VARCHAR, total_rows,
                                                       str_chars[c].size(), true, device_id);
            if (!str_chars[c].empty()) {
                col.data.CopyFromHost(str_chars[c].data(), str_chars[c].size());
            }
            col.offsets.CopyFromHost(str_offsets[c].data(),
                                     (total_rows + 1ULL) * sizeof(uint32_t));
            col.lengths.CopyFromHost(str_lengths[c].data(), total_rows * sizeof(uint32_t));
            col.valid_bits.CopyFromHost(valid_bufs[c].data(), words * sizeof(uint64_t));
            col.byte_count = str_chars[c].size();
            col.has_nulls = (has_nulls[c] != 0u);
            table.columns.push_back(std::move(col));
        } else {
            const uint64_t elem_sz = TcrDTypeElementBytes(dtypes[c]);
            TcrDeviceColumn col =
                AllocateDeviceColumn(types[c], dtypes[c], total_rows, 0ULL, true, device_id);
            col.data.CopyFromHost(fixed_bufs[c].data(), total_rows * elem_sz);
            col.valid_bits.CopyFromHost(valid_bufs[c].data(), words * sizeof(uint64_t));
            col.has_nulls = (has_nulls[c] != 0u);
            table.columns.push_back(std::move(col));
        }
    }
    return table;
}

void DownloadTcrColumnSlabToHost(const TcrDeviceColumn &col, uint64_t row_offset, uint64_t count,
                                 int32_t device_id, TcrHostColumnSlab &out_slab) {
    out_slab.logical_type = col.logical_type;
    out_slab.dtype = col.dtype;
    out_slab.row_count = count;
    out_slab.slab_base_row = row_offset;
    out_slab.first_valid_word = 0ULL;
    out_slab.check_valid = false;
    out_slab.is_sqlnull = (col.logical_type.id() == LogicalTypeId::SQLNULL);
    out_slab.is_varchar = (col.dtype == TQEX_TCR_VARCHAR);
    out_slab.varchar_base_off = 0u;
    out_slab.valid_bits.clear();
    out_slab.raw_bytes.clear();
    out_slab.varchar_offsets.clear();
    out_slab.varchar_chars.clear();
    if (count == 0ULL) {
        return;
    }
    if (row_offset + count > col.row_count) {
        throw InternalException("DownloadTcrColumnSlabToHost out-of-bounds range");
    }
    if (col.IsStoreRef()) {
        TcrDeviceBuffer batch_ids =
            MakeArangeI32OnGpu(static_cast<int64_t>(row_offset), count, device_id);
        TcrDeviceColumn flat_slice =
            GatherTcrColumn(col, batch_ids.As<int32_t>(), count, false, device_id);
        DownloadTcrColumnSlabToHost(flat_slice, 0ULL, count, device_id, out_slab);
        return;
    }
    if (out_slab.is_sqlnull) {
        return;
    }
    const TcrPrimitivesApiTable &api = RequireTcrPrimitivesApi();
    out_slab.check_valid = col.has_nulls && !col.valid_bits.Empty();
    if (out_slab.check_valid) {
        out_slab.first_valid_word = row_offset >> 6;
        const uint64_t last_word = (row_offset + count - 1ULL) >> 6;
        const uint64_t num_words = (last_word - out_slab.first_valid_word) + 1ULL;
        out_slab.valid_bits.assign(static_cast<size_t>(num_words), 0ULL);
        const uint64_t *d_valid_ptr = col.valid_bits.As<uint64_t>() + out_slab.first_valid_word;
        CheckTcrStatus(api.memcpy_d2h(out_slab.valid_bits.data(), d_valid_ptr,
                                      num_words * sizeof(uint64_t), device_id),
                       "DownloadTcrColumnSlabToHost:valid_bits");
    }
    if (out_slab.is_varchar) {
        if (col.byte_count == 0ULL) {
            return;
        }
        out_slab.varchar_offsets.assign(static_cast<size_t>(count + 1ULL), 0u);
        const uint32_t *d_off_ptr = col.offsets.As<uint32_t>() + row_offset;
        CheckTcrStatus(api.memcpy_d2h(out_slab.varchar_offsets.data(), d_off_ptr,
                                      (count + 1ULL) * sizeof(uint32_t), device_id),
                       "DownloadTcrColumnSlabToHost:varchar_offsets");
        out_slab.varchar_base_off = out_slab.varchar_offsets[0];
        const uint32_t end_off = out_slab.varchar_offsets[static_cast<size_t>(count)];
        const uint32_t span =
            (end_off >= out_slab.varchar_base_off) ? (end_off - out_slab.varchar_base_off) : 0u;
        out_slab.varchar_chars.resize(static_cast<size_t>(span));
        if (span > 0u) {
            const uint8_t *d_char_ptr = col.data.As<uint8_t>() + out_slab.varchar_base_off;
            CheckTcrStatus(api.memcpy_d2h(out_slab.varchar_chars.data(), d_char_ptr, span,
                                          device_id),
                           "DownloadTcrColumnSlabToHost:varchar_data");
        }
        return;
    }
    const uint64_t elem_sz = TcrDTypeElementBytes(col.dtype);
    out_slab.raw_bytes.resize(static_cast<size_t>(count * elem_sz));
    const uint8_t *d_src_ptr = col.data.As<uint8_t>() + (row_offset * elem_sz);
    CheckTcrStatus(api.memcpy_d2h(out_slab.raw_bytes.data(), d_src_ptr, count * elem_sz, device_id),
                   "DownloadTcrColumnSlabToHost:data");
}

void CopyHostSlabToVector(const TcrHostColumnSlab &slab, uint64_t local_offset, uint64_t count,
                          Vector &dst_vec) {
    if (count == 0ULL) {
        return;
    }
    if (local_offset + count > slab.row_count) {
        throw InternalException("CopyHostSlabToVector out-of-bounds range");
    }
    ValidityMask &dst_valid = FlatVector::Validity(dst_vec);
    dst_valid.SetAllValid(static_cast<idx_t>(count));
    if (slab.is_sqlnull) {
        for (uint64_t i = 0; i < count; ++i) {
            dst_valid.SetInvalid(static_cast<idx_t>(i));
        }
        return;
    }
    auto is_row_valid = [&](uint64_t i) -> bool {
        if (!slab.check_valid) {
            return true;
        }
        const uint64_t global_r = slab.slab_base_row + local_offset + i;
        const uint64_t w = (global_r >> 6) - slab.first_valid_word;
        return ((slab.valid_bits[static_cast<size_t>(w)] >> (global_r & 63ULL)) & 1ULL) != 0ULL;
    };
    if (slab.is_varchar) {
        string_t *dst_strs = FlatVector::GetData<string_t>(dst_vec);
        if (slab.varchar_offsets.empty()) {
            for (uint64_t i = 0; i < count; ++i) {
                if (!is_row_valid(i)) {
                    dst_valid.SetInvalid(static_cast<idx_t>(i));
                    continue;
                }
                dst_strs[i] = StringVector::AddString(dst_vec, "", 0u);
            }
            return;
        }
        for (uint64_t i = 0; i < count; ++i) {
            if (!is_row_valid(i)) {
                dst_valid.SetInvalid(static_cast<idx_t>(i));
                continue;
            }
            const uint32_t o0 =
                slab.varchar_offsets[static_cast<size_t>(local_offset + i)] - slab.varchar_base_off;
            const uint32_t o1 = slab.varchar_offsets[static_cast<size_t>(local_offset + i + 1ULL)] -
                                slab.varchar_base_off;
            const uint32_t len = (o1 >= o0) ? (o1 - o0) : 0u;
            const char *ptr = (len > 0u) ? (slab.varchar_chars.data() + o0) : "";
            dst_strs[i] = StringVector::AddString(dst_vec, ptr, len);
        }
        return;
    }
    const uint64_t elem_sz = TcrDTypeElementBytes(slab.dtype);
    const uint8_t *base_ptr = slab.raw_bytes.data() + static_cast<size_t>(local_offset * elem_sz);
    if (slab.logical_type.id() == LogicalTypeId::DECIMAL && slab.dtype == TQEX_TCR_I64) {
        const int64_t *src = reinterpret_cast<const int64_t *>(base_ptr);
        switch (slab.logical_type.InternalType()) {
        case PhysicalType::INT16: {
            int16_t *dst = FlatVector::GetData<int16_t>(dst_vec);
            for (uint64_t i = 0; i < count; ++i) {
                if (is_row_valid(i)) {
                    dst[i] = static_cast<int16_t>(src[i]);
                } else {
                    dst_valid.SetInvalid(static_cast<idx_t>(i));
                }
            }
            return;
        }
        case PhysicalType::INT32: {
            int32_t *dst = FlatVector::GetData<int32_t>(dst_vec);
            for (uint64_t i = 0; i < count; ++i) {
                if (is_row_valid(i)) {
                    dst[i] = static_cast<int32_t>(src[i]);
                } else {
                    dst_valid.SetInvalid(static_cast<idx_t>(i));
                }
            }
            return;
        }
        case PhysicalType::INT64: {
            int64_t *dst = FlatVector::GetData<int64_t>(dst_vec);
            std::memcpy(dst, src, static_cast<size_t>(count * sizeof(int64_t)));
            if (slab.check_valid) {
                for (uint64_t i = 0; i < count; ++i) {
                    if (!is_row_valid(i)) dst_valid.SetInvalid(static_cast<idx_t>(i));
                }
            }
            return;
        }
        default:
            break;
        }
    }
    if (slab.dtype == TQEX_TCR_BOOL) {
        bool *dst = FlatVector::GetData<bool>(dst_vec);
        for (uint64_t i = 0; i < count; ++i) {
            if (is_row_valid(i)) {
                dst[i] = (base_ptr[i] != 0u);
            } else {
                dst[i] = false;
                dst_valid.SetInvalid(static_cast<idx_t>(i));
            }
        }
        return;
    }
    if (slab.dtype == TQEX_TCR_I128) {
        const TqexTcrI128 *src = reinterpret_cast<const TqexTcrI128 *>(base_ptr);
        hugeint_t *dst = FlatVector::GetData<hugeint_t>(dst_vec);
        for (uint64_t i = 0; i < count; ++i) {
            if (is_row_valid(i)) {
                dst[i].lower = src[i].lo;
                dst[i].upper = src[i].hi;
            } else {
                dst[i] = hugeint_t(0);
                dst_valid.SetInvalid(static_cast<idx_t>(i));
            }
        }
        return;
    }
    std::memcpy(FlatVector::GetData<uint8_t>(dst_vec), base_ptr,
                static_cast<size_t>(count * elem_sz));
    if (slab.check_valid) {
        for (uint64_t i = 0; i < count; ++i) {
            if (!is_row_valid(i)) dst_valid.SetInvalid(static_cast<idx_t>(i));
        }
    }
}

void DownloadTcrColumnToVector(const TcrDeviceColumn &col, uint64_t row_offset, uint64_t count,
                               int32_t device_id, Vector &dst_vec) {
    if (count == 0ULL) {
        return;
    }
    TcrHostColumnSlab slab;
    DownloadTcrColumnSlabToHost(col, row_offset, count, device_id, slab);
    CopyHostSlabToVector(slab, 0ULL, count, dst_vec);
}

void DownloadTcrTableToCollection(ClientContext &ctx, const TcrDeviceTable &src,
                                  int32_t device_id, ColumnDataCollection &dst) {
    if (src.row_count == 0ULL) {
        return;
    }
    const size_t ncols = src.columns.size();
    if (dst.ColumnCount() != ncols) {
        throw InternalException("DownloadTcrTableToCollection column count mismatch");
    }

    ColumnDataAppendState append_state;
    dst.InitializeAppend(append_state);
    DataChunk chunk;
    chunk.Initialize(Allocator::Get(ctx), dst.Types());

    const uint64_t batch_cap = static_cast<uint64_t>(STANDARD_VECTOR_SIZE);
    if (src.has_filter_bitmask) {
        if (src.has_filter_surviving_count && src.filter_surviving_count == 0ULL) {
            return;
        }
        TcrDeviceBuffer d_ids_storage;
        const int32_t *d_ids_ptr = nullptr;
        uint64_t surviving = 0ULL;
        const bool reuse_cached_ids =
            src.device_id == device_id && src.has_filter_surviving_count &&
            !src.filter_surviving_row_ids.Empty() && src.filter_surviving_count <= src.row_count &&
            src.filter_surviving_count * sizeof(uint32_t) <=
                src.filter_surviving_row_ids.SizeBytes();
        if (reuse_cached_ids) {
            d_ids_ptr = src.filter_surviving_row_ids.As<int32_t>();
            surviving = src.filter_surviving_count;
        } else {
            const TcrPrimitivesApiTable &api = RequireTcrPrimitivesApi();
            const uint64_t ids_cap =
                (src.has_filter_surviving_count && src.filter_surviving_count <= src.row_count)
                    ? std::max<uint64_t>(1ULL, src.filter_surviving_count)
                    : src.row_count;
            d_ids_storage.Allocate(ids_cap * sizeof(uint32_t), device_id);
            CheckTcrStatus(api.select_nonzero(nullptr, src.filter_bitmask.As<uint64_t>(),
                                              src.row_count, d_ids_storage.As<uint32_t>(),
                                              &surviving, device_id),
                           "DownloadTcrTableToCollection:select_nonzero");
            d_ids_ptr = d_ids_storage.As<int32_t>();
        }
        const uint64_t slab_cap = batch_cap * 64ULL;
        std::vector<TcrHostColumnSlab> slabs(ncols);
        for (uint64_t slab_off = 0ULL; slab_off < surviving; slab_off += slab_cap) {
            CheckQueryCancelled(ctx);
            const uint64_t slab_rows = std::min<uint64_t>(slab_cap, surviving - slab_off);
            const int32_t *slab_ids = d_ids_ptr + slab_off;
            for (size_t c = 0; c < ncols; ++c) {
                TcrDeviceColumn gathered =
                    GatherTcrColumn(src.columns[c], slab_ids, slab_rows, false, device_id);
                DownloadTcrColumnSlabToHost(gathered, 0ULL, slab_rows, device_id, slabs[c]);
            }
            for (uint64_t local_off = 0ULL; local_off < slab_rows; local_off += batch_cap) {
                const uint64_t batch = std::min<uint64_t>(batch_cap, slab_rows - local_off);
                chunk.Reset();
                for (size_t c = 0; c < ncols; ++c) {
                    CopyHostSlabToVector(slabs[c], local_off, batch, chunk.data[c]);
                }
                chunk.SetCardinality(static_cast<idx_t>(batch));
                dst.Append(append_state, chunk);
            }
        }
        return;
    }

    const uint64_t slab_cap = batch_cap * 64ULL;
    std::vector<TcrHostColumnSlab> slabs(ncols);
    for (uint64_t slab_off = 0ULL; slab_off < src.row_count; slab_off += slab_cap) {
        CheckQueryCancelled(ctx);
        const uint64_t slab_rows = std::min<uint64_t>(slab_cap, src.row_count - slab_off);
        for (size_t c = 0; c < ncols; ++c) {
            DownloadTcrColumnSlabToHost(src.columns[c], slab_off, slab_rows, device_id, slabs[c]);
        }
        for (uint64_t local_off = 0ULL; local_off < slab_rows; local_off += batch_cap) {
            const uint64_t batch = std::min<uint64_t>(batch_cap, slab_rows - local_off);
            chunk.Reset();
            for (size_t c = 0; c < ncols; ++c) {
                CopyHostSlabToVector(slabs[c], local_off, batch, chunk.data[c]);
            }
            chunk.SetCardinality(static_cast<idx_t>(batch));
            dst.Append(append_state, chunk);
        }
    }
}

// ============================================================================
// Resident GpuColumnStore Refs, GPU Unpack, Gather, Zero-Copy Share & Slice
// ============================================================================

TcrDeviceColumn MakeStoreRefColumn(const LogicalType &logical_type, TqexTcrDType dtype,
                                   TqexTcrStorageKind storage_kind, uint64_t ref_table_hash,
                                   uint64_t ref_table_rows, uint32_t ref_col_idx,
                                   bool has_nulls, int32_t device_id) {
    TcrDeviceColumn col;
    col.logical_type = logical_type;
    col.dtype = dtype;
    col.row_count = ref_table_rows;
    col.byte_count = 0ULL;
    col.has_nulls = has_nulls;
    col.device_id = device_id;
    col.storage_kind = storage_kind;
    col.ref_table_hash = ref_table_hash;
    col.ref_table_rows = ref_table_rows;
    col.ref_col_idx = ref_col_idx;
    return col;
}

namespace {

TcrDeviceColumn GatherOrUnpackStoreRefVarcharOnGpu(const TcrDeviceColumn &src,
                                                   const int32_t *d_row_ids_or_null,
                                                   uint64_t out_rows, bool allow_null_sentinel,
                                                   int32_t device_id) {
    const TcrPrimitivesApiTable &api = RequireTcrPrimitivesApi();
    TcrDeviceColumn dst;
    dst.logical_type = src.logical_type;
    dst.dtype = TQEX_TCR_VARCHAR;
    dst.row_count = out_rows;
    dst.byte_count = 0ULL;
    dst.has_nulls = false;
    dst.device_id = device_id;
    dst.storage_kind = TQEX_TCR_STORAGE_FLAT;

    dst.offsets.Allocate((out_rows + 1ULL) * sizeof(uint32_t), device_id);
    dst.lengths.Allocate(out_rows * sizeof(uint32_t), device_id);
    const uint64_t words = BitmaskWordCount(out_rows);
    dst.valid_bits.Allocate(words * sizeof(uint64_t), device_id);

    const TqexTcrColumnView src_view = src.MakeView();
    // Mode A probe: data == nullptr computes exact total_bytes (and fills offsets/lengths/valid_bits).
    TqexTcrColumnView probe_view = dst.MakeMutableView();
    probe_view.data = nullptr;
    probe_view.byte_count = 0ULL;
    const int32_t probe_rc = api.gather(&src_view, d_row_ids_or_null, out_rows,
                                        allow_null_sentinel ? 1u : 0u, &probe_view, device_id);
    if (probe_rc == TQEX_TCR_ERR_OVERFLOW) {
        throw TcrFlatVarcharOverflowException(
            "NATIVE_PLAN_UNAVAILABLE: GatherStoreRef(VARCHAR):probe: materialized flat VARCHAR output exceeds 32-bit offset limit");
    }
    CheckTcrStatus(probe_rc, "GatherStoreRef(VARCHAR):probe");

    const uint64_t total_bytes = probe_view.byte_count;
    if (total_bytes == 0ULL) {
        dst.data.Allocate(16ULL, device_id);
        dst.byte_count = 0ULL;
        dst.row_count = probe_view.row_count;
        dst.has_nulls = (probe_view.has_nulls != 0u);
        return dst;
    }

    dst.data.Allocate(total_bytes, device_id);
    dst.byte_count = total_bytes;
    TqexTcrColumnView copy_view = dst.MakeMutableView();
    CheckTcrStatus(api.gather(&src_view, d_row_ids_or_null, out_rows,
                              allow_null_sentinel ? 1u : 0u, &copy_view, device_id),
                   "GatherStoreRef(VARCHAR):copy");
    dst.row_count = copy_view.row_count;
    dst.byte_count = copy_view.byte_count;
    dst.has_nulls = (copy_view.has_nulls != 0u);
    return dst;
}

} // namespace

TcrDeviceColumn MaterializeStoreRefToFlatOnGpu(const TcrDeviceColumn &src, int32_t device_id) {
    if (src.IsFlat()) {
        return ShareTcrColumn(src);
    }
    if (src.row_count == 0ULL) {
        return AllocateDeviceColumn(src.logical_type, src.dtype, 0ULL, 0ULL, true, device_id);
    }
    if (src.dtype == TQEX_TCR_VARCHAR) {
        return GatherOrUnpackStoreRefVarcharOnGpu(src, nullptr, src.row_count, false, device_id);
    }
    const TcrPrimitivesApiTable &api = RequireTcrPrimitivesApi();
    TcrDeviceColumn dst =
        AllocateDeviceColumn(src.logical_type, src.dtype, src.row_count, 0ULL, true, device_id);
    const TqexTcrColumnView src_view = src.MakeView();
    TqexTcrColumnView dst_view = dst.MakeMutableView();
    CheckTcrStatus(api.gather(&src_view, nullptr, src.row_count, 0u, &dst_view, device_id),
                   "MaterializeStoreRefToFlatOnGpu:fixed");
    dst.row_count = dst_view.row_count;
    dst.has_nulls = (dst_view.has_nulls != 0u);
    return dst;
}

void EnsureFlatOnGpu(TcrDeviceColumn &col, int32_t device_id) {
    if (col.IsStoreRef()) {
        col = MaterializeStoreRefToFlatOnGpu(col, device_id);
    }
}

void EnsureTableFlatOnGpu(TcrDeviceTable &tbl, int32_t device_id) {
    for (size_t c = 0; c < tbl.columns.size(); ++c) {
        if (tbl.columns[c].IsStoreRef()) {
            tbl.columns[c] = MaterializeStoreRefToFlatOnGpu(tbl.columns[c], device_id);
        }
    }
}

TcrDeviceColumn GatherTcrColumn(const TcrDeviceColumn &src, const int32_t *d_row_ids,
                                uint64_t out_rows, bool allow_null_sentinel, int32_t device_id) {
    if (out_rows == 0ULL) {
        return AllocateDeviceColumn(src.logical_type, src.dtype, 0ULL, 0ULL, true, device_id);
    }
    if (src.row_count == 0ULL) {
        if (allow_null_sentinel) {
            return MakeAllNullColumnOnGpu(src.logical_type, out_rows, device_id);
        }
        throw InternalException("GatherTcrColumn: cannot gather non-empty output from empty source");
    }

    const TcrPrimitivesApiTable &api = RequireTcrPrimitivesApi();

    if (src.IsStoreRef() && src.dtype == TQEX_TCR_VARCHAR) {
        return GatherOrUnpackStoreRefVarcharOnGpu(src, d_row_ids, out_rows, allow_null_sentinel,
                                                  device_id);
    }

    if (src.dtype == TQEX_TCR_I128) {
        if (src.IsStoreRef()) {
            TcrDeviceColumn flat = MaterializeStoreRefToFlatOnGpu(src, device_id);
            return GatherTcrColumn(flat, d_row_ids, out_rows, allow_null_sentinel, device_id);
        }
        TcrDeviceColumn dst =
            AllocateDeviceColumn(src.logical_type, TQEX_TCR_I128, out_rows, 0ULL, true, device_id);
        const uint64_t out_u64_count = out_rows * 2ULL;

        // 1. Repeat each i32 index twice: rep[2*i] = idx[i], rep[2*i+1] = idx[i].
        TcrDeviceBuffer d_repeats(out_rows * sizeof(uint32_t), device_id);
        TqexTcrColumnView rep_fill_view;
        std::memset(&rep_fill_view, 0, sizeof(rep_fill_view));
        rep_fill_view.data = d_repeats.Data();
        rep_fill_view.row_count = out_rows;
        rep_fill_view.dtype = TQEX_TCR_U32;
        rep_fill_view.storage_kind = TQEX_TCR_STORAGE_FLAT;
        CheckTcrStatus(api.elementwise_where(TQEX_TCR_EW_FILL, nullptr, nullptr, nullptr, 2LL, 0LL,
                                             &rep_fill_view, device_id),
                       "GatherTcrColumn(I128):fill_repeats");

        TqexTcrColumnView idx_in_view;
        std::memset(&idx_in_view, 0, sizeof(idx_in_view));
        idx_in_view.data = const_cast<int32_t *>(d_row_ids);
        idx_in_view.row_count = out_rows;
        idx_in_view.dtype = TQEX_TCR_I32;
        idx_in_view.storage_kind = TQEX_TCR_STORAGE_FLAT;

        TcrDeviceBuffer d_rep_idx(out_u64_count * sizeof(int32_t), device_id);
        TqexTcrColumnView rep_idx_view;
        std::memset(&rep_idx_view, 0, sizeof(rep_idx_view));
        rep_idx_view.data = d_rep_idx.Data();
        rep_idx_view.row_count = out_u64_count;
        rep_idx_view.dtype = TQEX_TCR_I32;
        rep_idx_view.storage_kind = TQEX_TCR_STORAGE_FLAT;
        CheckTcrStatus(api.repeat_interleave(&idx_in_view, d_repeats.As<uint32_t>(), out_u64_count,
                                             &rep_idx_view, device_id),
                       "GatherTcrColumn(I128):repeat_interleave");

        // 2. Compute u64_idx[j] = (rep[j] < 0 || rep[j] >= src_rows) ? -1 : (2 * rep[j] + (j % 2)).
        TcrDeviceBuffer d_arange = MakeArangeI32OnGpu(0LL, out_u64_count, device_id);
        TcrDeviceBuffer d_u64_idx(out_u64_count * sizeof(int32_t), device_id);

        TqexTcrColumnView vm_in[2];
        std::memset(vm_in, 0, sizeof(vm_in));
        vm_in[0].data = d_rep_idx.Data();
        vm_in[0].row_count = out_u64_count;
        vm_in[0].dtype = TQEX_TCR_I32;
        vm_in[0].storage_kind = TQEX_TCR_STORAGE_FLAT;
        vm_in[1].data = d_arange.Data();
        vm_in[1].row_count = out_u64_count;
        vm_in[1].dtype = TQEX_TCR_I32;
        vm_in[1].storage_kind = TQEX_TCR_STORAGE_FLAT;

        TqexTcrColumnView vm_out;
        std::memset(&vm_out, 0, sizeof(vm_out));
        vm_out.data = d_u64_idx.Data();
        vm_out.row_count = out_u64_count;
        vm_out.dtype = TQEX_TCR_I32;
        vm_out.storage_kind = TQEX_TCR_STORAGE_FLAT;

        TqexExprProgramDesc prog;
        std::memset(&prog, 0, sizeof(prog));
        prog.num_instructions = 13;
        prog.output_reg = 12;
        prog.output_dtype = TQEX_TCR_I32;
        prog.num_inputs = 2;
        prog.max_live_regs = 13;
        InitInstr(prog.instructions[0], TQEX_EOP_COLUMN, 0, 0, 0, 0, TQEX_TCR_I32);
        InitInstr(prog.instructions[1], TQEX_EOP_COLUMN, 1, 1, 0, 0, TQEX_TCR_I32);
        InitInstr(prog.instructions[2], TQEX_EOP_CONSTANT, 2, 0, 0, 0, TQEX_TCR_I32);
        prog.instructions[2].imm_i64 = 2;
        InitInstr(prog.instructions[3], TQEX_EOP_CONSTANT, 3, 0, 0, 0, TQEX_TCR_I32);
        prog.instructions[3].imm_i64 = 0;
        InitInstr(prog.instructions[4], TQEX_EOP_CONSTANT, 4, 0, 0, 0, TQEX_TCR_I32);
        prog.instructions[4].imm_i64 = -1;
        InitInstr(prog.instructions[5], TQEX_EOP_CONSTANT, 5, 0, 0, 0, TQEX_TCR_I32);
        prog.instructions[5].imm_i64 = static_cast<int64_t>(src.row_count);
        InitInstr(prog.instructions[6], TQEX_EOP_MOD, 6, 1, 2, 0, TQEX_TCR_I32);
        InitInstr(prog.instructions[7], TQEX_EOP_MULTIPLY, 7, 0, 2, 0, TQEX_TCR_I32);
        InitInstr(prog.instructions[8], TQEX_EOP_ADD, 8, 7, 6, 0, TQEX_TCR_I32);
        InitInstr(prog.instructions[9], TQEX_EOP_LESS_THAN, 9, 0, 3, 0, TQEX_TCR_BOOL);
        InitInstr(prog.instructions[10], TQEX_EOP_GREATER_THAN_OR_EQUAL, 10, 0, 5, 0,
                  TQEX_TCR_BOOL);
        InitInstr(prog.instructions[11], TQEX_EOP_OR, 11, 9, 10, 0, TQEX_TCR_BOOL);
        InitInstr(prog.instructions[12], TQEX_EOP_CASE_WHEN, 12, 11, 4, 8, TQEX_TCR_I32);
        RunInternalExprVm(prog, vm_in, 2u, vm_out, device_id);

        // 3. Gather raw 16-byte payloads as 2 * out_rows U64 values.
        TqexTcrColumnView src_u64;
        std::memset(&src_u64, 0, sizeof(src_u64));
        src_u64.data = src.data.Data();
        src_u64.row_count = src.row_count * 2ULL;
        src_u64.dtype = TQEX_TCR_U64;
        src_u64.storage_kind = TQEX_TCR_STORAGE_FLAT;

        TqexTcrColumnView dst_u64;
        std::memset(&dst_u64, 0, sizeof(dst_u64));
        dst_u64.data = dst.data.Data();
        dst_u64.row_count = out_u64_count;
        dst_u64.dtype = TQEX_TCR_U64;
        dst_u64.storage_kind = TQEX_TCR_STORAGE_FLAT;

        CheckTcrStatus(api.gather(&src_u64, d_u64_idx.As<int32_t>(), out_u64_count, 1u, &dst_u64,
                                  device_id),
                       "GatherTcrColumn(I128):payload_u64");

        // 4. Gather validity bitmask via a U8 view sharing src.data (which has >= src.row_count bytes).
        TcrDeviceBuffer d_tmp_u8(out_rows, device_id);
        TqexTcrColumnView src_val_u8;
        std::memset(&src_val_u8, 0, sizeof(src_val_u8));
        src_val_u8.data = src.data.Data();
        src_val_u8.valid_bits = src.valid_bits.As<uint64_t>();
        src_val_u8.row_count = src.row_count;
        src_val_u8.dtype = TQEX_TCR_U8;
        src_val_u8.storage_kind = TQEX_TCR_STORAGE_FLAT;
        src_val_u8.has_nulls = src.has_nulls ? 1u : 0u;

        TqexTcrColumnView dst_val_u8;
        std::memset(&dst_val_u8, 0, sizeof(dst_val_u8));
        dst_val_u8.data = d_tmp_u8.Data();
        dst_val_u8.valid_bits = dst.valid_bits.As<uint64_t>();
        dst_val_u8.row_count = out_rows;
        dst_val_u8.dtype = TQEX_TCR_U8;
        dst_val_u8.storage_kind = TQEX_TCR_STORAGE_FLAT;

        CheckTcrStatus(api.gather(&src_val_u8, d_row_ids, out_rows,
                                  allow_null_sentinel ? 1u : 0u, &dst_val_u8, device_id),
                       "GatherTcrColumn(I128):validity");
        dst.has_nulls = (dst_val_u8.has_nulls != 0u);
        return dst;
    }

    if (src.dtype == TQEX_TCR_VARCHAR) {
        if (src.byte_count == 0ULL) {
            TcrDeviceColumn dst = AllocateDeviceColumn(src.logical_type, TQEX_TCR_VARCHAR, out_rows,
                                                       0ULL, true, device_id);
            TqexTcrColumnView src_view = src.MakeView();
            TqexTcrColumnView dst_view = dst.MakeMutableView();
            CheckTcrStatus(api.gather(&src_view, d_row_ids, out_rows,
                                      allow_null_sentinel ? 1u : 0u, &dst_view, device_id),
                           "GatherTcrColumn(VARCHAR:empty):gather");
            dst.row_count = dst_view.row_count;
            dst.byte_count = dst_view.byte_count;
            dst.has_nulls = (dst_view.has_nulls != 0u);
            return dst;
        }
        // Ensure source has lengths populated (const_cast safe only on local copy if needed).
        const TcrDeviceColumn *src_ptr = &src;
        TcrDeviceColumn tmp_with_lengths;
        if (src.lengths.Empty() && src.row_count > 0ULL) {
            tmp_with_lengths.logical_type = src.logical_type;
            tmp_with_lengths.dtype = TQEX_TCR_VARCHAR;
            tmp_with_lengths.row_count = src.row_count;
            tmp_with_lengths.byte_count = src.byte_count;
            tmp_with_lengths.has_nulls = src.has_nulls;
            tmp_with_lengths.device_id = device_id;
            // Compute lengths directly into a temporary device buffer.
            TcrDeviceBuffer computed_lens(src.row_count * sizeof(uint32_t), device_id);
            TqexTcrColumnView in_views[2];
            std::memset(in_views, 0, sizeof(in_views));
            in_views[0].data = src.offsets.As<uint32_t>() + 1;
            in_views[0].row_count = src.row_count;
            in_views[0].dtype = TQEX_TCR_U32;
            in_views[0].storage_kind = TQEX_TCR_STORAGE_FLAT;
            in_views[1].data = src.offsets.As<uint32_t>();
            in_views[1].row_count = src.row_count;
            in_views[1].dtype = TQEX_TCR_U32;
            in_views[1].storage_kind = TQEX_TCR_STORAGE_FLAT;

            TqexTcrColumnView out_v;
            std::memset(&out_v, 0, sizeof(out_v));
            out_v.data = computed_lens.Data();
            out_v.row_count = src.row_count;
            out_v.dtype = TQEX_TCR_U32;
            out_v.storage_kind = TQEX_TCR_STORAGE_FLAT;

            TqexExprProgramDesc prog;
            std::memset(&prog, 0, sizeof(prog));
            prog.num_instructions = 3;
            prog.output_reg = 2;
            prog.output_dtype = TQEX_TCR_U32;
            prog.num_inputs = 2;
            prog.max_live_regs = 3;
            InitInstr(prog.instructions[0], TQEX_EOP_COLUMN, 0, 0, 0, 0, TQEX_TCR_U32);
            InitInstr(prog.instructions[1], TQEX_EOP_COLUMN, 1, 1, 0, 0, TQEX_TCR_U32);
            InitInstr(prog.instructions[2], TQEX_EOP_SUBTRACT, 2, 0, 1, 0, TQEX_TCR_U32);
            RunInternalExprVm(prog, in_views, 2u, out_v, device_id);
            tmp_with_lengths.lengths = std::move(computed_lens);
        }

        // 1. Gather lengths with validity & sentinel handling -> invalid rows get length 0.
        TcrDeviceBuffer dst_lengths(out_rows * sizeof(uint32_t), device_id);
        TqexTcrColumnView src_len_v;
        std::memset(&src_len_v, 0, sizeof(src_len_v));
        src_len_v.data =
            src.lengths.Empty() ? tmp_with_lengths.lengths.Data() : src.lengths.Data();
        src_len_v.valid_bits = src.valid_bits.As<uint64_t>();
        src_len_v.row_count = src.row_count;
        src_len_v.dtype = TQEX_TCR_U32;
        src_len_v.storage_kind = TQEX_TCR_STORAGE_FLAT;
        src_len_v.has_nulls = src.has_nulls ? 1u : 0u;

        TqexTcrColumnView dst_len_v;
        std::memset(&dst_len_v, 0, sizeof(dst_len_v));
        dst_len_v.data = dst_lengths.Data();
        dst_len_v.row_count = out_rows;
        dst_len_v.dtype = TQEX_TCR_U32;
        dst_len_v.storage_kind = TQEX_TCR_STORAGE_FLAT;
        CheckTcrStatus(api.gather(&src_len_v, d_row_ids, out_rows,
                                  allow_null_sentinel ? 1u : 0u, &dst_len_v, device_id),
                       "GatherTcrColumn(VARCHAR):lengths");

        // 2. Prefix sum gathered lengths on GPU and read back only the final 4-byte total.
        TcrDeviceBuffer d_prefix(out_rows * sizeof(uint32_t), device_id);
        TqexTcrColumnView psum_in = dst_len_v;
        psum_in.valid_bits = nullptr;
        TqexTcrColumnView psum_out;
        std::memset(&psum_out, 0, sizeof(psum_out));
        psum_out.data = d_prefix.Data();
        psum_out.row_count = out_rows;
        psum_out.dtype = TQEX_TCR_U32;
        psum_out.storage_kind = TQEX_TCR_STORAGE_FLAT;
        CheckTcrStatus(api.prefix_sum(&psum_in, nullptr, 0u, &psum_out, device_id),
                       "GatherTcrColumn(VARCHAR):prefix_sum");

        uint32_t total_bytes = 0u;
        CheckTcrStatus(api.memcpy_d2h(&total_bytes, d_prefix.As<uint32_t>() + (out_rows - 1ULL),
                                      sizeof(uint32_t), device_id),
                       "GatherTcrColumn(VARCHAR):total_bytes");

        // 3. Allocate exact output VARCHAR buffer and run GPU VARCHAR gather.
        TcrDeviceColumn dst = AllocateDeviceColumn(src.logical_type, TQEX_TCR_VARCHAR, out_rows,
                                                   total_bytes, true, device_id);
        dst.lengths = std::move(dst_lengths);
        TqexTcrColumnView src_view = src_ptr->MakeView();
        if (src_view.lengths == nullptr) {
            src_view.lengths = tmp_with_lengths.lengths.As<uint32_t>();
        }
        TqexTcrColumnView dst_view = dst.MakeMutableView();
        CheckTcrStatus(api.gather(&src_view, d_row_ids, out_rows, allow_null_sentinel ? 1u : 0u,
                                  &dst_view, device_id),
                       "GatherTcrColumn(VARCHAR):gather");
        dst.row_count = dst_view.row_count;
        dst.byte_count = dst_view.byte_count;
        dst.has_nulls = (dst_view.has_nulls != 0u);
        return dst;
    }

    // Standard fixed-width types (1..8 bytes) directly via tqex_tcr_gather_v1.
    TcrDeviceColumn dst =
        AllocateDeviceColumn(src.logical_type, src.dtype, out_rows, 0ULL, true, device_id);
    const TqexTcrColumnView src_view = src.MakeView();
    TqexTcrColumnView dst_view = dst.MakeMutableView();
    CheckTcrStatus(api.gather(&src_view, d_row_ids, out_rows, allow_null_sentinel ? 1u : 0u,
                              &dst_view, device_id),
                   "GatherTcrColumn:fixed");
    dst.row_count = dst_view.row_count;
    dst.has_nulls = (dst_view.has_nulls != 0u);
    return dst;
}

TcrDeviceTable GatherTcrTable(const TcrDeviceTable &src, const int32_t *d_row_ids,
                              uint64_t out_rows, bool allow_null_sentinel, int32_t device_id) {
    TcrDeviceTable dst;
    dst.row_count = out_rows;
    dst.device_id = device_id;
    dst.bindings = src.bindings;
    dst.columns.reserve(src.columns.size());
    for (size_t c = 0; c < src.columns.size(); ++c) {
        dst.columns.push_back(
            GatherTcrColumn(src.columns[c], d_row_ids, out_rows, allow_null_sentinel, device_id));
    }
    return dst;
}

TcrDeviceColumn ShareTcrColumn(const TcrDeviceColumn &src) {
    TcrDeviceColumn dst;
    dst.logical_type = src.logical_type;
    dst.dtype = src.dtype;
    dst.row_count = src.row_count;
    dst.byte_count = src.byte_count;
    dst.has_nulls = src.has_nulls;
    dst.device_id = src.device_id;
    dst.storage_kind = src.storage_kind;
    dst.ref_table_hash = src.ref_table_hash;
    dst.ref_table_rows = src.ref_table_rows;
    dst.ref_col_idx = src.ref_col_idx;
    dst.data = src.data.Share();
    dst.offsets = src.offsets.Share();
    dst.lengths = src.lengths.Share();
    dst.valid_bits = src.valid_bits.Share();
    return dst;
}

TcrDeviceTable ShareTcrTable(const TcrDeviceTable &src) {
    TcrDeviceTable dst;
    dst.row_count = src.row_count;
    dst.device_id = src.device_id;
    dst.bindings = src.bindings;
    dst.has_filter_bitmask = src.has_filter_bitmask;
    if (src.has_filter_bitmask) {
        dst.filter_bitmask = src.filter_bitmask.Share();
        dst.has_filter_surviving_count = src.has_filter_surviving_count;
        dst.filter_surviving_count = src.filter_surviving_count;
        if (!src.filter_surviving_row_ids.Empty()) {
            dst.filter_surviving_row_ids = src.filter_surviving_row_ids.Share();
        }
    }
    dst.columns.reserve(src.columns.size());
    for (size_t c = 0; c < src.columns.size(); ++c) {
        dst.columns.push_back(ShareTcrColumn(src.columns[c]));
    }
    return dst;
}

TcrDeviceColumn CloneTcrColumn(const TcrDeviceColumn &src, int32_t device_id) {
    if (src.device_id == device_id || src.IsStoreRef()) {
        return ShareTcrColumn(src);
    }
    if (src.row_count == 0ULL) {
        return AllocateDeviceColumn(src.logical_type, src.dtype, 0ULL, 0ULL, true, device_id);
    }
    TcrDeviceBuffer arange = MakeArangeI32OnGpu(0LL, src.row_count, device_id);
    return GatherTcrColumn(src, arange.As<int32_t>(), src.row_count, false, device_id);
}

TcrDeviceTable CloneTcrTable(const TcrDeviceTable &src, int32_t device_id) {
    if (src.device_id == device_id) {
        return ShareTcrTable(src);
    }
    if (src.has_filter_bitmask) {
        TcrDeviceTable compacted = CompactFilteredTableOnGpu(src, src.device_id);
        return CloneTcrTable(compacted, device_id);
    }
    if (src.row_count == 0ULL) {
        TcrDeviceTable dst;
        dst.row_count = 0ULL;
        dst.device_id = device_id;
        dst.bindings = src.bindings;
        dst.columns.reserve(src.columns.size());
        for (size_t c = 0; c < src.columns.size(); ++c) {
            dst.columns.push_back(AllocateDeviceColumn(
                src.columns[c].logical_type, src.columns[c].dtype, 0ULL, 0ULL, true, device_id));
        }
        return dst;
    }
    TcrDeviceBuffer arange = MakeArangeI32OnGpu(0LL, src.row_count, device_id);
    return GatherTcrTable(src, arange.As<int32_t>(), src.row_count, false, device_id);
}

TcrDeviceTable SliceTcrTable(const TcrDeviceTable &src, uint64_t offset, uint64_t count,
                             int32_t device_id) {
    auto make_empty = [&]() -> TcrDeviceTable {
        TcrDeviceTable empty;
        empty.row_count = 0ULL;
        empty.device_id = device_id;
        empty.bindings = src.bindings;
        empty.columns.reserve(src.columns.size());
        for (size_t c = 0; c < src.columns.size(); ++c) {
            empty.columns.push_back(AllocateDeviceColumn(
                src.columns[c].logical_type, src.columns[c].dtype, 0ULL, 0ULL, true, device_id));
        }
        return empty;
    };
    if (src.row_count == 0ULL || count == 0ULL) {
        return make_empty();
    }
    if (src.has_filter_bitmask) {
        if (src.has_filter_surviving_count && src.filter_surviving_count == 0ULL) {
            return make_empty();
        }
        TcrDeviceBuffer d_ids_storage;
        const int32_t *d_ids_ptr = nullptr;
        uint64_t surviving = 0ULL;
        const bool reuse_cached_ids =
            src.device_id == device_id && src.has_filter_surviving_count &&
            !src.filter_surviving_row_ids.Empty() && src.filter_surviving_count <= src.row_count &&
            src.filter_surviving_count * sizeof(uint32_t) <=
                src.filter_surviving_row_ids.SizeBytes();
        if (reuse_cached_ids) {
            d_ids_ptr = src.filter_surviving_row_ids.As<int32_t>();
            surviving = src.filter_surviving_count;
        } else {
            const TcrPrimitivesApiTable &api = RequireTcrPrimitivesApi();
            const uint64_t ids_cap =
                (src.has_filter_surviving_count && src.filter_surviving_count <= src.row_count)
                    ? std::max<uint64_t>(1ULL, src.filter_surviving_count)
                    : src.row_count;
            d_ids_storage.Allocate(ids_cap * sizeof(uint32_t), device_id);
            CheckTcrStatus(api.select_nonzero(nullptr, src.filter_bitmask.As<uint64_t>(),
                                              src.row_count, d_ids_storage.As<uint32_t>(),
                                              &surviving, device_id),
                           "SliceTcrTable:select_nonzero");
            d_ids_ptr = d_ids_storage.As<int32_t>();
        }
        if (offset >= surviving) {
            return make_empty();
        }
        const uint64_t clamped = std::min<uint64_t>(count, surviving - offset);
        return GatherTcrTable(src, d_ids_ptr + offset, clamped, false, device_id);
    }
    if (offset >= src.row_count) {
        return make_empty();
    }
    const uint64_t clamped = std::min<uint64_t>(count, src.row_count - offset);
    TcrDeviceBuffer arange =
        MakeArangeI32OnGpu(static_cast<int64_t>(offset), clamped, device_id);
    return GatherTcrTable(src, arange.As<int32_t>(), clamped, false, device_id);
}

TcrDeviceBuffer PackBoolColumnToBitmaskOnGpu(const TcrDeviceColumn &bool_col, int32_t device_id) {
    if (bool_col.dtype != TQEX_TCR_BOOL) {
        throw InternalException("PackBoolColumnToBitmaskOnGpu requires BOOL column");
    }
    if (bool_col.IsStoreRef()) {
        TcrDeviceColumn flat = MaterializeStoreRefToFlatOnGpu(bool_col, device_id);
        return PackBoolColumnToBitmaskOnGpu(flat, device_id);
    }
    const uint64_t n = bool_col.row_count;
    const uint64_t words = BitmaskWordCount(n);
    TcrDeviceBuffer out_bits(words * sizeof(uint64_t), device_id);
    if (n == 0ULL) {
        return out_bits;
    }

    // Direct GPU bitmask packing via TQEX_TCR_EW_WHERE (WhereValidKernel):
    //   out_bit[i] = (data[i] != 0) ? valid[i] : 0
    // Eliminates the slow E3 bytecode VM (EvalVmFixedKernel) and avoids allocating
    // a 1-byte/row temporary buffer whenever `bool_col.data` is uniquely owned.
    out_bits.Memset(0, words * sizeof(uint64_t));
    if (bool_col.data.Empty()) {
        return out_bits;
    }

    TcrDeviceBuffer tmp_u8;
    void *scratch_data = nullptr;
    if (bool_col.data.IsUnique()) {
        // WhereDataKernel writes `d[i] = (d[i] != 0) ? d[i] : d[i]`, a bit-exact identity
        // on uniquely owned predicate buffers, avoiding a full-column temporary allocation.
        scratch_data = bool_col.data.Data();
    } else {
        tmp_u8.Allocate(n, device_id);
        scratch_data = tmp_u8.Data();
    }

    TqexTcrColumnView lhs_v;
    std::memset(&lhs_v, 0, sizeof(lhs_v));
    lhs_v.data = bool_col.data.Data();
    lhs_v.valid_bits = bool_col.has_nulls ? bool_col.valid_bits.As<uint64_t>() : nullptr;
    lhs_v.row_count = n;
    lhs_v.dtype = TQEX_TCR_U8;
    lhs_v.storage_kind = TQEX_TCR_STORAGE_FLAT;
    lhs_v.has_nulls = bool_col.has_nulls ? 1u : 0u;

    TqexTcrColumnView rhs_v;
    std::memset(&rhs_v, 0, sizeof(rhs_v));
    rhs_v.data = bool_col.data.Data();
    rhs_v.valid_bits = out_bits.As<uint64_t>(); // Pre-zeroed: false rows map to 0 bit.
    rhs_v.row_count = n;
    rhs_v.dtype = TQEX_TCR_U8;
    rhs_v.storage_kind = TQEX_TCR_STORAGE_FLAT;
    rhs_v.has_nulls = 1u;

    TqexTcrColumnView dst_v;
    std::memset(&dst_v, 0, sizeof(dst_v));
    dst_v.data = scratch_data;
    dst_v.valid_bits = out_bits.As<uint64_t>();
    dst_v.row_count = n;
    dst_v.dtype = TQEX_TCR_U8;
    dst_v.storage_kind = TQEX_TCR_STORAGE_FLAT;
    dst_v.has_nulls = 1u;

    const TcrPrimitivesApiTable &api = RequireTcrPrimitivesApi();
    CheckTcrStatus(api.elementwise_where(TQEX_TCR_EW_WHERE, bool_col.data.As<uint8_t>(), &lhs_v,
                                         &rhs_v, 0LL, 0LL, &dst_v, device_id),
                   "PackBoolColumnToBitmaskOnGpu:WHERE");
    return out_bits;
}

TcrDeviceBuffer IntersectBitmasksOnGpu(const TcrDeviceBuffer &lhs, const TcrDeviceBuffer &rhs,
                                       uint64_t row_count, int32_t device_id) {
    const uint64_t words = BitmaskWordCount(row_count);
    TcrDeviceBuffer out_bits(words * sizeof(uint64_t), device_id);
    if (row_count == 0ULL) {
        return out_bits;
    }
    TqexTcrColumnView va;
    std::memset(&va, 0, sizeof(va));
    va.valid_bits = lhs.As<uint64_t>();
    va.row_count = row_count;
    va.dtype = TQEX_TCR_U8;
    va.storage_kind = TQEX_TCR_STORAGE_FLAT;
    va.has_nulls = 1u;

    TqexTcrColumnView vb;
    std::memset(&vb, 0, sizeof(vb));
    vb.valid_bits = rhs.As<uint64_t>();
    vb.row_count = row_count;
    vb.dtype = TQEX_TCR_U8;
    vb.storage_kind = TQEX_TCR_STORAGE_FLAT;
    vb.has_nulls = 1u;

    TqexTcrColumnView vdst;
    std::memset(&vdst, 0, sizeof(vdst));
    vdst.valid_bits = out_bits.As<uint64_t>();
    vdst.row_count = row_count;
    vdst.dtype = TQEX_TCR_U8;
    vdst.storage_kind = TQEX_TCR_STORAGE_FLAT;
    vdst.has_nulls = 1u;

    const TcrPrimitivesApiTable &api = RequireTcrPrimitivesApi();
    CheckTcrStatus(api.elementwise_where(TQEX_TCR_EW_VALIDITY_AND, nullptr, &va, &vb, 0LL, 0LL,
                                         &vdst, device_id),
                   "IntersectBitmasksOnGpu:VALIDITY_AND");
    return out_bits;
}

TcrDeviceTable CompactFilteredTableOnGpu(const TcrDeviceTable &src, int32_t device_id) {
    if (!src.has_filter_bitmask) {
        return ShareTcrTable(src);
    }
    if (src.row_count == 0ULL ||
        (src.has_filter_surviving_count && src.filter_surviving_count == 0ULL)) {
        TcrDeviceTable empty;
        empty.row_count = 0ULL;
        empty.device_id = device_id;
        empty.bindings = src.bindings;
        empty.columns.reserve(src.columns.size());
        for (size_t c = 0; c < src.columns.size(); ++c) {
            empty.columns.push_back(AllocateDeviceColumn(
                src.columns[c].logical_type, src.columns[c].dtype, 0ULL, 0ULL, true, device_id));
        }
        return empty;
    }
    const bool reuse_cached_ids =
        src.device_id == device_id && src.has_filter_surviving_count &&
        !src.filter_surviving_row_ids.Empty() && src.filter_surviving_count <= src.row_count &&
        src.filter_surviving_count * sizeof(uint32_t) <= src.filter_surviving_row_ids.SizeBytes();
    if (reuse_cached_ids) {
        if (src.filter_surviving_count == src.row_count) {
            TcrDeviceTable res = ShareTcrTable(src);
            res.has_filter_bitmask = false;
            res.filter_bitmask.Reset();
            res.has_filter_surviving_count = false;
            res.filter_surviving_count = 0ULL;
            res.filter_surviving_row_ids.Reset();
            return res;
        }
        return GatherTcrTable(src, src.filter_surviving_row_ids.As<int32_t>(),
                              src.filter_surviving_count, false, device_id);
    }
    const TcrPrimitivesApiTable &api = RequireTcrPrimitivesApi();
    const uint64_t ids_cap =
        (src.has_filter_surviving_count && src.filter_surviving_count <= src.row_count)
            ? std::max<uint64_t>(1ULL, src.filter_surviving_count)
            : src.row_count;
    TcrDeviceBuffer d_ids(ids_cap * sizeof(uint32_t), device_id);
    uint64_t surviving = 0ULL;
    CheckTcrStatus(api.select_nonzero(nullptr, src.filter_bitmask.As<uint64_t>(), src.row_count,
                                      d_ids.As<uint32_t>(), &surviving, device_id),
                   "CompactFilteredTableOnGpu:select_nonzero");
    if (surviving == src.row_count) {
        TcrDeviceTable res = ShareTcrTable(src);
        res.has_filter_bitmask = false;
        res.filter_bitmask.Reset();
        res.has_filter_surviving_count = false;
        res.filter_surviving_count = 0ULL;
        res.filter_surviving_row_ids.Reset();
        return res;
    }
    return GatherTcrTable(src, d_ids.As<int32_t>(), surviving, false, device_id);
}

void EnsureCompactedOnGpu(TcrDeviceTable &tbl, int32_t device_id) {
    if (tbl.has_filter_bitmask) {
        tbl = CompactFilteredTableOnGpu(tbl, device_id);
    }
}

bool TryCompressStringColumnOnGpu(const TcrDeviceColumn &src, const LogicalType &target_type,
                                  TqexTcrDType target_dtype, int32_t device_id,
                                  TcrDeviceColumn &dst_out) {
    if (src.dtype != TQEX_TCR_VARCHAR) {
        return false;
    }
    if (target_dtype != TQEX_TCR_U8 && target_dtype != TQEX_TCR_U16 &&
        target_dtype != TQEX_TCR_U32 && target_dtype != TQEX_TCR_U64) {
        return false;
    }
    if (src.row_count == 0ULL) {
        dst_out = AllocateDeviceColumn(target_type, target_dtype, 0ULL, 0ULL, true, device_id);
        return true;
    }
    TqexTcrCompressStringFn compress_fn = nullptr;
    TqexTcrScatterBoolFn scatter_fn = nullptr;
    ResolveExtendedTcrPrimitives(compress_fn, scatter_fn);
    (void)scatter_fn;
    if (compress_fn == nullptr) {
        return false;
    }

    TcrDeviceColumn dst =
        AllocateDeviceColumn(target_type, target_dtype, src.row_count, 0ULL, true, device_id);
    const TqexTcrColumnView src_view = src.MakeView();
    TqexTcrColumnView dst_view = dst.MakeMutableView();
    const int32_t rc = compress_fn(&src_view, &dst_view, device_id);
    if (rc == TQEX_TCR_ERR_OVERFLOW || rc == TQEX_TCR_ERR_UNSUPPORTED_DTYPE) {
        return false;
    }
    CheckTcrStatus(rc, "TryCompressStringColumnOnGpu");
    dst.row_count = dst_view.row_count;
    dst.has_nulls = (dst_view.has_nulls != 0u);
    dst_out = std::move(dst);
    return true;
}

bool TryScatterBoolMaskOnGpu(const TcrDeviceColumn &src_bool, const uint32_t *d_row_ids,
                             uint64_t src_count, uint64_t dst_rows, int32_t device_id,
                             TcrDeviceColumn &dst_out) {
    if (src_bool.dtype != TQEX_TCR_BOOL) {
        return false;
    }
    if (src_bool.IsStoreRef()) {
        TcrDeviceColumn flat = MaterializeStoreRefToFlatOnGpu(src_bool, device_id);
        return TryScatterBoolMaskOnGpu(flat, d_row_ids, src_count, dst_rows, device_id, dst_out);
    }
    if (dst_rows == 0ULL) {
        if (src_count > 0ULL) {
            return false;
        }
        dst_out = AllocateDeviceColumn(LogicalType::BOOLEAN, TQEX_TCR_BOOL, 0ULL, 0ULL, true,
                                       device_id);
        return true;
    }
    TqexTcrCompressStringFn compress_fn = nullptr;
    TqexTcrScatterBoolFn scatter_fn = nullptr;
    ResolveExtendedTcrPrimitives(compress_fn, scatter_fn);
    (void)compress_fn;
    if (scatter_fn == nullptr) {
        return false;
    }

    TcrDeviceColumn dst =
        AllocateDeviceColumn(LogicalType::BOOLEAN, TQEX_TCR_BOOL, dst_rows, 0ULL, true, device_id);
    const TqexTcrColumnView src_view = src_bool.MakeView();
    TqexTcrColumnView dst_view = dst.MakeMutableView();
    const int32_t rc =
        scatter_fn(&src_view, d_row_ids, src_count, dst_rows, &dst_view, device_id);
    CheckTcrStatus(rc, "TryScatterBoolMaskOnGpu");
    dst.row_count = dst_view.row_count;
    dst.has_nulls = (dst_view.has_nulls != 0u);
    dst_out = std::move(dst);
    return true;
}

bool TryEvalVNativeEmptyPredToBitmaskOnGpu(const TcrDeviceColumn &col, bool want_non_empty,
                                           int32_t device_id, TcrDeviceBuffer &bitmask_out) {
    if (col.dtype != TQEX_TCR_VARCHAR ||
        col.storage_kind != TQEX_TCR_STORAGE_VARCHAR_NATIVE_REF) {
        return false;
    }
    if (col.logical_type.id() == LogicalTypeId::VARCHAR) {
        const std::string raw_coll = StringType::GetCollation(col.logical_type);
        std::string low_coll = raw_coll;
        for (size_t i = 0; i < low_coll.size(); ++i) {
            if (low_coll[i] >= 'A' && low_coll[i] <= 'Z') {
                low_coll[i] = static_cast<char>(low_coll[i] - 'A' + 'a');
            }
        }
        if (!low_coll.empty() && low_coll != "binary" && low_coll != "posix" &&
            low_coll != "c") {
            throw NotImplementedException("NON_BINARY_COLLATION: " + raw_coll);
        }
    }
    const StringExprEngineApiTable &api = GetStringExprEngineApi();
    if (!api.library_loaded ||
        (api.string_eval_compressed_v2 == nullptr && api.string_eval_compressed == nullptr)) {
        return false;
    }
    if (col.row_count == 0ULL) {
        bitmask_out.Reset();
        return true;
    }

    const uint64_t words = BitmaskWordCount(col.row_count);
    TcrDeviceBuffer bits(words * sizeof(uint64_t), device_id);

    TqexLikePatternDesc pat;
    std::memset(&pat, 0, sizeof(pat));
    pat.total_pattern_bytes = 0u;
    pat.num_segments = 1u;
    pat.collation_is_non_binary = 0u;

    const TqexTcrColumnView src_view = col.MakeView();
    TqexTcrColumnView dst_view;
    std::memset(&dst_view, 0, sizeof(dst_view));
    dst_view.data = nullptr; // Activates S1 Mode A direct bitmask output (zero BOOL alloc).
    dst_view.valid_bits = bits.As<uint64_t>();
    dst_view.row_count = col.row_count;
    dst_view.dtype = TQEX_TCR_BOOL;
    dst_view.storage_kind = TQEX_TCR_STORAGE_FLAT;
    dst_view.has_nulls = 0u;

    const int32_t op_kind =
        want_non_empty ? static_cast<int32_t>(TQEX_STR_OP_NEQ)
                       : static_cast<int32_t>(TQEX_STR_OP_EQ);
    const int32_t rc = (api.string_eval_compressed_v2 != nullptr)
                           ? api.string_eval_compressed_v2(&src_view, op_kind, &pat, nullptr,
                                                           nullptr, &dst_view, device_id)
                           : api.string_eval_compressed(&src_view, op_kind, &pat, nullptr,
                                                        &dst_view, device_id);
    if (rc == TQEX_STRING_ERR_NON_BINARY_COLLATION) {
        MapStringEngineStatusToDuckDBException(rc, "TryEvalVNativeEmptyPredToBitmaskOnGpu");
    }
    if (rc != TQEX_STRING_OK) {
        return false;
    }
    bitmask_out = std::move(bits);
    return true;
}

} // namespace tqex
} // namespace duckdb
