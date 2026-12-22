// SPDX-License-Identifier: Apache-2.0
// Native GPU VRAM column bridge between DuckDB ColumnDataCollection / Vector
// and native TenzzaColumnView / TenzzaTableDesc managed via libtenzza_engine.so.
// Strict -std=c++11.

#include "abi/column_bridge.hpp"
#include "abi/nested_column_bridge.hpp"
#include "executor/dict_propagation.hpp"

#include "planner/expr_program_lowerer.hpp"
#include "planner/scalar_value.hpp"
#include "tenzza_expr_api.h"

#include "duckdb/common/allocator.hpp"
#include "duckdb/common/bit_utils.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/types/date.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/common/types/string_type.hpp"
#include "duckdb/common/types/timestamp.hpp"
#include "duckdb/common/types/vector.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/function/create_sort_key.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <limits>
#include <mutex>

#if !defined(_WIN32)
#include <dlfcn.h>
#endif

namespace duckdb {
namespace tenzza {

namespace {

const PrimitivesApiTable &RequirePrimitivesApi() {
    const PrimitivesApiTable &api = GetPrimitivesApi();
    if (!api.HasCorePrimitives()) {
        throw NotImplementedException(
            "Native GPU primitives library (libtenzza_engine.so) is unavailable");
    }
    return api;
}

typedef int32_t (*TenzzaPrimCompressStringFn)(const TenzzaColumnView *, TenzzaColumnView *, int32_t);
typedef int32_t (*TenzzaPrimScatterBoolFn)(const TenzzaColumnView *, const uint32_t *, uint64_t,
                                        uint64_t, TenzzaColumnView *, int32_t);

struct ExtendedPrimitivesLoader {
    std::mutex mu;
    std::string cached_path;
    void *handle;
    TenzzaPrimCompressStringFn compress_string;
    TenzzaPrimScatterBoolFn scatter_bool;

    ExtendedPrimitivesLoader()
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

void ResolveExtendedPrimitives(TenzzaPrimCompressStringFn &compress_out,
                                  TenzzaPrimScatterBoolFn &scatter_out) {
    compress_out = nullptr;
    scatter_out = nullptr;
    const PrimitivesApiTable &api = GetPrimitivesApi();
    if (!api.library_loaded || api.library_path.empty()) {
        return;
    }
#if !defined(_WIN32)
    static ExtendedPrimitivesLoader loader;
    std::lock_guard<std::mutex> guard(loader.mu);
    if (loader.cached_path != api.library_path) {
        loader.cached_path = api.library_path;
        loader.compress_string = nullptr;
        loader.scatter_bool = nullptr;
        void *h = dlopen(api.library_path.c_str(), RTLD_LAZY | RTLD_LOCAL);
        if (h != nullptr) {
            loader.handle = h;
            loader.compress_string =
                ResolveBridgeSym<TenzzaPrimCompressStringFn>(h, "tenzza_prim_compress_string");
            loader.scatter_bool =
                ResolveBridgeSym<TenzzaPrimScatterBoolFn>(h, "tenzza_prim_scatter_bool");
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

void InitInstr(TenzzaExprInstr &ins, uint8_t opcode, uint8_t dst, uint8_t s0, uint8_t s1, uint8_t s2,
               uint8_t res_type) {
    std::memset(&ins, 0, sizeof(ins));
    ins.opcode = opcode;
    ins.dst_reg = dst;
    ins.src0_reg = s0;
    ins.src1_reg = s1;
    ins.src2_reg = s2;
    ins.result_type = res_type;
}

void RunInternalExprVm(const TenzzaExprProgramDesc &prog, const TenzzaColumnView *inputs,
                       uint32_t num_inputs, TenzzaColumnView &dst, int32_t device_id) {
    const StringExprEngineApiTable &api = GetStringExprEngineApi();
    if (!api.library_loaded || api.expr_eval_vm == nullptr) {
        throw NotImplementedException("GPU expr VM symbol is unavailable in libtenzza_engine.so");
    }
    const int32_t rc =
        api.expr_eval_vm(&prog, inputs, num_inputs, nullptr, 0u, &dst, device_id);
    if (rc != TENZZA_EXPR_OK) {
        MapExprEngineStatusToDuckDBException(rc, "column_bridge");
    }
}

OrderModifiers NestedKeyOrder() {
    return OrderModifiers(OrderType::ASCENDING, OrderByNullType::NULLS_LAST);
}

// DuckDB validity and the native mask use the same least-significant-bit-first
// layout. The fast path owns aligned, contiguous chunks in zeroed buffers.
template <size_t WIDTH>
inline void ClearFixedNulls(uint8_t *dst, uint64_t invalid) {
    while (invalid) {
#if defined(__GNUC__) || defined(__clang__)
        const unsigned bit = static_cast<unsigned>(__builtin_ctzll(invalid));
#else
        const auto bit = CountZeros<uint64_t>::Trailing(invalid);
#endif
        std::memset(dst + bit * WIDTH, 0, WIDTH);
        invalid &= invalid - 1u;
    }
}

inline void CopyFlatValidity(const ValidityMask &src, uint64_t rows,
                             uint64_t *dst, uint8_t *bytes, size_t width, bool &has_nulls) {
    if (src.AllValid()) {
        std::memset(dst, 0xff, (rows >> 6) * sizeof(uint64_t));
        if (rows & 63u) dst[rows >> 6] |= ValidityMask::EntryWithValidBits(rows & 63u);
        return;
    }
    for (uint64_t base = 0; base < rows; base += 64u) {
        const uint64_t n = std::min<uint64_t>(64u, rows - base);
        const uint64_t mask = ValidityMask::EntryWithValidBits(n);
        const uint64_t word = src.GetValidityEntryUnsafe(base >> 6) & mask;
        dst[base >> 6] |= word;
        if (word == mask) continue;
        has_nulls = true;
        // Preserve the zero payload used by scalar upload for invalid lanes.
        uint8_t *p = bytes + base * width;
        if (!word) {
            std::memset(p, 0, n * width);
            continue;
        }
        const uint64_t invalid = mask ^ word;
        switch (width) {
        case 1u: ClearFixedNulls<1u>(p, invalid); break;
        case 2u: ClearFixedNulls<2u>(p, invalid); break;
        case 4u: ClearFixedNulls<4u>(p, invalid); break;
        case 8u: ClearFixedNulls<8u>(p, invalid); break;
        case 16u: ClearFixedNulls<16u>(p, invalid); break;
        default: throw InternalException("Unexpected fixed-width upload");
        }
    }
}

void UploadSingleFixedChunk(Vector &vec, uint64_t count, uint64_t row_offset,
                            const LogicalType &logical_type, TenzzaDType dtype,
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

    const ColumnTypeInfo info = ResolveColumnType(logical_type);
    const size_t width = DTypeElementBytes(dtype);
    if (!info.Supported() || info.dtype != dtype || !width)
        throw InternalException("Invalid fixed column representation for " + logical_type.ToString());

    // Most physical layouts match the device exactly. Narrow decimals are
    // sign-extended once. Wide keys are encoded by the same rules as constants.
    const size_t src_width = GetTypeIdSize(logical_type.InternalType());
    const auto *src = static_cast<const uint8_t *>(vdata.data);
    const bool widen = info.encoding == ColumnValueEncoding::DECIMAL && src_width < width;
    if (!widen && src_width != width)
        throw InternalException("Mismatched physical width for " + logical_type.ToString());

    if (count && !(row_offset & 63u) && !vdata.sel->IsSet() && !widen &&
        info.encoding != ColumnValueEncoding::BIASED_U128 &&
        info.encoding != ColumnValueEncoding::INTERVAL_FIELDS) {
        uint8_t *dst = host_bytes.data() + row_offset * width;
        std::memcpy(dst, src, count * width);
        CopyFlatValidity(vdata.validity, count, host_valid.data() + (row_offset >> 6),
                         dst, width, has_nulls);
        return;
    }
    for (uint64_t i = 0; i < count; ++i) {
        const idx_t idx = vdata.sel->get_index(static_cast<idx_t>(i));
        const uint64_t r = row_offset + i;
        if (!vdata.validity.RowIsValid(idx)) {
            has_nulls = true;
            continue;
        }
        host_valid[r >> 6] |= 1ULL << (r & 63u);
        uint8_t *dst = host_bytes.data() + r * width;
        if (widen) {
            const int64_t value = src_width == 2u ? UnifiedVectorFormat::GetData<int16_t>(vdata)[idx]
                                                   : UnifiedVectorFormat::GetData<int32_t>(vdata)[idx];
            std::memcpy(dst, &value, sizeof(value));
        } else if (info.encoding == ColumnValueEncoding::BIASED_U128) {
            const auto bits = PackUnsigned128(UnifiedVectorFormat::GetData<uhugeint_t>(vdata)[idx]);
            std::memcpy(dst, &bits, sizeof(bits));
        } else if (info.encoding == ColumnValueEncoding::INTERVAL_FIELDS) {
            const auto bits = PackTenzzaInterval(UnifiedVectorFormat::GetData<interval_t>(vdata)[idx]);
            std::memcpy(dst, &bits, sizeof(bits));
        } else {
            std::memcpy(dst, src + idx * width, width);
        }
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
// DeviceBuffer (Ref-Counted Zero-Copy Device Allocation)
// ============================================================================

inline uint64_t NextDeviceBufferAllocId() {
    static std::atomic<uint64_t> counter(1ULL);
    return counter.fetch_add(1ULL, std::memory_order_relaxed);
}

struct DeviceBuffer::Block {
    void *ptr;
    uint64_t bytes;
    uint64_t allocation_id;
    int32_t device_id;
    std::shared_ptr<void> read_lease;

    Block(void *p, uint64_t b, int32_t d)
        : ptr(p), bytes(b), allocation_id(NextDeviceBufferAllocId()), device_id(d) {}
    ~Block() {
        if (ptr != nullptr && !read_lease) {
            const PrimitivesApiTable &api = GetPrimitivesApi();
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

DeviceBuffer::DeviceBuffer() : block_(), device_id_(0) {}

DeviceBuffer::DeviceBuffer(std::shared_ptr<Block> block)
    : block_(std::move(block)), device_id_(block_ ? block_->device_id : 0) {}

DeviceBuffer::DeviceBuffer(uint64_t bytes, int32_t device_id)
    : block_(), device_id_(device_id) {
    Allocate(bytes, device_id);
}

DeviceBuffer::~DeviceBuffer() {
    Reset();
}

DeviceBuffer::DeviceBuffer(DeviceBuffer &&other) noexcept
    : block_(std::move(other.block_)), device_id_(other.device_id_) {}

DeviceBuffer &DeviceBuffer::operator=(DeviceBuffer &&other) noexcept {
    if (this != &other) {
        block_ = std::move(other.block_);
        device_id_ = other.device_id_;
    }
    return *this;
}

DeviceBuffer DeviceBuffer::Share() const {
    return DeviceBuffer(block_);
}

bool DeviceBuffer::IsReadOnly() const {
    return block_ && block_->read_lease;
}

DeviceBuffer DeviceBuffer::Borrow(const void *ptr, uint64_t bytes, int32_t device_id,
                                        const std::shared_ptr<void> &owner) {
    if (!ptr || !bytes || !owner) throw InternalException("Invalid read-only column lease");
    auto block = std::make_shared<Block>(const_cast<void *>(ptr), bytes, device_id);
    block->read_lease = owner;
    return DeviceBuffer(std::move(block));
}

DeviceBuffer DeviceBuffer::Adopt(void *raw_ptr, uint64_t bytes, int32_t device_id) {
    DeviceBuffer out;
    out.device_id_ = device_id;
    if (raw_ptr != nullptr) {
        out.block_ = std::make_shared<Block>(raw_ptr, bytes, device_id);
    }
    return out;
}

void DeviceBuffer::Allocate(uint64_t bytes, int32_t device_id) {
    Reset();
    device_id_ = device_id;
    if (bytes == 0ULL) {
        return;
    }
    const PrimitivesApiTable &api = RequirePrimitivesApi();
    void *raw = nullptr;
    const int32_t rc = api.device_alloc(bytes, &raw, device_id);
    CheckPrimStatus(rc, "tenzza_device_alloc");
    block_ = std::make_shared<Block>(raw, bytes, device_id);
}

void DeviceBuffer::Reset() {
    block_.reset();
}

void *DeviceBuffer::Data() const {
    return block_ ? block_->ptr : nullptr;
}

uint64_t DeviceBuffer::SizeBytes() const {
    return block_ ? block_->bytes : 0ULL;
}

uint64_t DeviceBuffer::AllocId() const {
    return block_ ? block_->allocation_id : 0ULL;
}

int32_t DeviceBuffer::DeviceId() const {
    return block_ ? block_->device_id : device_id_;
}

bool DeviceBuffer::Empty() const {
    return !block_ || block_->ptr == nullptr || block_->bytes == 0ULL;
}

void DeviceBuffer::CopyFromHost(const void *host_src, uint64_t copy_bytes) const {
    if (IsReadOnly()) throw InternalException("Cannot overwrite a leased base column");
    if (copy_bytes == 0ULL) {
        return;
    }
    if (!block_ || block_->ptr == nullptr || host_src == nullptr || copy_bytes > block_->bytes) {
        throw InternalException("DeviceBuffer::CopyFromHost out-of-bounds copy");
    }
    const PrimitivesApiTable &api = RequirePrimitivesApi();
    CheckPrimStatus(api.memcpy_h2d(block_->ptr, host_src, copy_bytes, block_->device_id),
                   "tenzza_memcpy_h2d");
}

void DeviceBuffer::CopyToHost(void *host_dst, uint64_t copy_bytes) const {
    if (copy_bytes == 0ULL) {
        return;
    }
    if (!block_ || block_->ptr == nullptr || host_dst == nullptr || copy_bytes > block_->bytes) {
        throw InternalException("DeviceBuffer::CopyToHost out-of-bounds copy");
    }
    const PrimitivesApiTable &api = RequirePrimitivesApi();
    CheckPrimStatus(api.memcpy_d2h(host_dst, block_->ptr, copy_bytes, block_->device_id),
                   "tenzza_memcpy_d2h");
}

void DeviceBuffer::Memset(int32_t byte_value, uint64_t set_bytes) const {
    if (IsReadOnly()) throw InternalException("Cannot clear a leased base column");
    if (set_bytes == 0ULL) {
        return;
    }
    if (!block_ || block_->ptr == nullptr || set_bytes > block_->bytes) {
        throw InternalException("DeviceBuffer::Memset out-of-bounds memset");
    }
    const PrimitivesApiTable &api = RequirePrimitivesApi();
    CheckPrimStatus(api.device_memset(block_->ptr, byte_value, set_bytes, block_->device_id),
                   "tenzza_device_memset");
}

// ============================================================================
// DeviceColumn & DeviceTable
// ============================================================================

static void ResetMovedFromDeviceColumn(DeviceColumn &other) noexcept {
    other.row_count = 0;
    other.byte_count = 0;
    other.has_nulls = false;
    other.storage_kind = TENZZA_STORAGE_FLAT;
    other.ref_table_hash = 0;
    other.ref_table_rows = 0;
    other.ref_col_idx = 0;
    other.indexed_allow_null_sentinel = false;
    other.borrowed_dict_codes = nullptr;
    other.borrowed_valid_bits = nullptr;
    other.dict_cardinality = 0u;
    other.dict_is_canonical = false;
    other.dict_is_sorted_lex = false;
    other.fixed_vec_dim = 0u;
    other.fixed_vec_elem_dtype = TENZZA_DTYPE_I64;
    other.nested_schema_hash = 0ULL;
    other.nested_child_views_cache.clear();
}

DeviceColumn::DeviceColumn()
    : logical_type(LogicalType::INVALID), dtype(TENZZA_DTYPE_I64), row_count(0), byte_count(0),
      has_nulls(false), device_id(0), storage_kind(TENZZA_STORAGE_FLAT), ref_table_hash(0),
      ref_table_rows(0), ref_col_idx(0), indexed_allow_null_sentinel(false),
      borrowed_dict_codes(nullptr), borrowed_valid_bits(nullptr), dict_cardinality(0u),
      dict_is_canonical(false), dict_is_sorted_lex(false), fixed_vec_dim(0u),
      fixed_vec_elem_dtype(TENZZA_DTYPE_I64), nested_schema_hash(0ULL) {}

DeviceColumn::DeviceColumn(DeviceColumn &&other) noexcept
    : logical_type(std::move(other.logical_type)), dtype(other.dtype), row_count(other.row_count),
      byte_count(other.byte_count), has_nulls(other.has_nulls), device_id(other.device_id),
      storage_kind(other.storage_kind), ref_table_hash(other.ref_table_hash),
      ref_table_rows(other.ref_table_rows), ref_col_idx(other.ref_col_idx),
      host_source(std::move(other.host_source)), data(std::move(other.data)),
      offsets(std::move(other.offsets)), lengths(std::move(other.lengths)),
      valid_bits(std::move(other.valid_bits)), indexed_row_ids(std::move(other.indexed_row_ids)),
      indexed_allow_null_sentinel(other.indexed_allow_null_sentinel),
      dict_codes(std::move(other.dict_codes)), borrowed_dict_codes(other.borrowed_dict_codes),
      borrowed_valid_bits(other.borrowed_valid_bits),
      dict_valid_bits(std::move(other.dict_valid_bits)), dict_cardinality(other.dict_cardinality),
      dict_is_canonical(other.dict_is_canonical), dict_is_sorted_lex(other.dict_is_sorted_lex),
      nested_children(std::move(other.nested_children)), nested_child_views_cache(),
      fixed_vec_dim(other.fixed_vec_dim), fixed_vec_elem_dtype(other.fixed_vec_elem_dtype),
      nested_schema_hash(other.nested_schema_hash),
      native_nested_owner(std::move(other.native_nested_owner)) {
    ResetMovedFromDeviceColumn(other);
}

DeviceColumn &DeviceColumn::operator=(DeviceColumn &&other) noexcept {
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
        host_source = std::move(other.host_source);
        data = std::move(other.data);
        offsets = std::move(other.offsets);
        lengths = std::move(other.lengths);
        valid_bits = std::move(other.valid_bits);
        indexed_row_ids = std::move(other.indexed_row_ids);
        indexed_allow_null_sentinel = other.indexed_allow_null_sentinel;
        dict_codes = std::move(other.dict_codes);
        borrowed_dict_codes = other.borrowed_dict_codes;
        borrowed_valid_bits = other.borrowed_valid_bits;
        dict_valid_bits = std::move(other.dict_valid_bits);
        dict_cardinality = other.dict_cardinality;
        dict_is_canonical = other.dict_is_canonical;
        dict_is_sorted_lex = other.dict_is_sorted_lex;
        nested_children = std::move(other.nested_children);
        nested_child_views_cache.clear();
        fixed_vec_dim = other.fixed_vec_dim;
        fixed_vec_elem_dtype = other.fixed_vec_elem_dtype;
        nested_schema_hash = other.nested_schema_hash;
        native_nested_owner = std::move(other.native_nested_owner);
        ResetMovedFromDeviceColumn(other);
    }
    return *this;
}

TenzzaColumnView DeviceColumn::MakeBaseStoreView() const {
    if (host_source) throw InternalException("Host column must be materialized before GPU dispatch");
    if (!IsGpuColumnStoreRef()) {
        throw InternalException("MakeBaseStoreView called on non-GpuColumnStoreRef column");
    }
    TenzzaColumnView v;
    std::memset(&v, 0, sizeof(v));
    v.row_count = ref_table_rows;
    v.byte_count = 0ULL;
    v.dtype = static_cast<int32_t>(dtype);
    v.storage_kind = static_cast<int32_t>(storage_kind);
    v.has_nulls = has_nulls ? 1u : 0u;
    v.store_table_hash = ref_table_hash;
    v.store_table_rows = ref_table_rows;
    v.store_col_idx = ref_col_idx;
    v.d_indexed_row_ids = nullptr;
    v.indexed_allow_null_sentinel = 0u;
    return v;
}

TenzzaColumnView DeviceColumn::MakeViewAllowIndexed() const {
    if (host_source) throw InternalException("Host column must be materialized before GPU dispatch");
    TenzzaColumnView v;
    std::memset(&v, 0, sizeof(v));
    v.d_data = data.Data();
    v.d_offs = offsets.As<uint32_t>();
    v.d_lens = lengths.As<uint32_t>();
    v.d_valid_bits = const_cast<uint64_t *>(ValidBitsPtr());
    v.row_count = row_count;
    v.byte_count = byte_count;
    v.dtype = static_cast<int32_t>(dtype);
    v.storage_kind = static_cast<int32_t>(storage_kind);
    v.has_nulls = has_nulls ? 1u : 0u;
    v.store_table_hash = ref_table_hash;
    v.store_table_rows = ref_table_rows;
    v.store_col_idx = ref_col_idx;
    if (IsIndexedStoreRef()) {
        v.d_indexed_row_ids = indexed_row_ids.As<int32_t>();
        v.indexed_allow_null_sentinel = indexed_allow_null_sentinel ? 1u : 0u;
    }
    if (IsTransientDict()) {
        v.d_dict_codes = DictCodesPtr();
        v.dict_cardinality = dict_cardinality;
        v.dict_is_canonical = dict_is_canonical ? 1u : 0u;
        v.dict_is_sorted_lex = dict_is_sorted_lex ? 1u : 0u;
        v.d_dict_valid_bits = dict_valid_bits.As<uint64_t>();
    } else if (IsNativeNested()) {
        v.fixed_vec_dim = fixed_vec_dim;
        v.fixed_vec_elem_dtype = static_cast<int32_t>(fixed_vec_elem_dtype);
        v.nested_schema_hash = nested_schema_hash;
        nested_child_views_cache.clear();
        nested_child_views_cache.reserve(nested_children.size());
        for (size_t i = 0u; i < nested_children.size(); ++i) {
            nested_child_views_cache.push_back(nested_children[i].MakeViewAllowIndexed());
        }
        v.nested_num_children = static_cast<uint16_t>(nested_child_views_cache.size());
        v.nested_children =
            nested_child_views_cache.empty() ? nullptr : nested_child_views_cache.data();
    }
    return v;
}

TenzzaColumnView DeviceColumn::MakeView() const {
    if (IsIndexedStoreRef()) {
        throw InternalException("MakeView called on unmaterialized IndexedStoreRef");
    }
    return MakeViewAllowIndexed();
}

TenzzaColumnView DeviceColumn::MakeMutableView() {
    if (IsIndexedStoreRef()) {
        throw InternalException("MakeView called on unmaterialized IndexedStoreRef");
    }
    if (data.IsReadOnly() || valid_bits.IsReadOnly())
        throw InternalException("A leased base column cannot be an output");
    return MakeView();
}

DeviceTable::DeviceTable()
    : row_count(0),
      device_id(0),
      has_filter_bitmask(false),
      has_filter_surviving_count(false),
      filter_surviving_count(0ULL) {}

DeviceTable::DeviceTable(DeviceTable &&other) noexcept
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

DeviceTable &DeviceTable::operator=(DeviceTable &&other) noexcept {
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

bool DeviceTable::FindColumnByBinding(const ColumnBinding &binding, idx_t &out_idx) const {
    for (idx_t i = 0; i < bindings.size(); ++i) {
        if (bindings[i] == binding) {
            out_idx = i;
            return true;
        }
    }
    return false;
}

TenzzaTableDesc DeviceTable::BuildTableDesc(std::vector<TenzzaColumnView> &views_out) const {
    views_out.clear();
    views_out.reserve(columns.size());
    for (size_t i = 0; i < columns.size(); ++i) {
        views_out.push_back(columns[i].MakeView());
    }
    TenzzaTableDesc desc;
    std::memset(&desc, 0, sizeof(desc));
    desc.num_cols = static_cast<uint32_t>(views_out.size());
    desc.row_count = row_count;
    desc.cols = views_out.empty() ? nullptr : &views_out[0];
    return desc;
}

// ============================================================================
// Status, DType & Allocation Helpers
// ============================================================================

void CheckPrimStatus(int32_t status, const char *op_name) {
    if (status == TENZZA_PRIM_OK) {
        return;
    }
    const std::string tag = op_name ? std::string(op_name) : std::string("tenzza_primitive");
    switch (status) {
    case TENZZA_PRIM_ERR_OVERFLOW:
        throw OutOfRangeException("Overflow in GPU primitive " + tag);
    case TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE:
        throw NotImplementedException("Unsupported dtype in GPU primitive " + tag);
    case TENZZA_PRIM_ERR_CANCELLED:
    case TENZZA_ERR_CANCELLED:
        throw InterruptException();
    case TENZZA_PRIM_ERR_DEVICE_ALLOC:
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

bool TryMapLogicalTypeToBridgeDType(const LogicalType &type, TenzzaDType &out_dtype) {
    const auto info = ResolveColumnType(type);
    if (!info.Supported()) return false;
    out_dtype = info.dtype;
    return true;
}

uint64_t DTypeElementBytes(TenzzaDType dtype) {
    switch (dtype) {
    case TENZZA_DTYPE_BOOL:
    case TENZZA_DTYPE_I8:
    case TENZZA_DTYPE_U8:
        return 1ULL;
    case TENZZA_DTYPE_I16:
    case TENZZA_DTYPE_U16:
        return 2ULL;
    case TENZZA_DTYPE_I32:
    case TENZZA_DTYPE_U32:
    case TENZZA_DTYPE_F32:
        return 4ULL;
    case TENZZA_DTYPE_I64:
    case TENZZA_DTYPE_U64:
    case TENZZA_DTYPE_F64:
        return 8ULL;
    case TENZZA_DTYPE_I128:
        return 16ULL;
    case TENZZA_DTYPE_VARCHAR:
        return 0ULL;
    default:
        return 0ULL;
    }
}

uint64_t BitmaskWordCount(uint64_t row_count) {
    return (row_count + 63ULL) / 64ULL;
}

DeviceColumn AllocateDeviceColumn(const LogicalType &logical_type, TenzzaDType dtype,
                                     uint64_t row_count, uint64_t varchar_bytes,
                                     bool alloc_valid_bits, int32_t device_id) {
    if (IsNativeNestedDType(dtype)) {
        return AllocateEmptyNativeNestedColumn(logical_type, dtype, row_count, alloc_valid_bits,
                                               device_id);
    }
    DeviceColumn col;
    col.logical_type = logical_type;
    col.dtype = dtype;
    col.row_count = row_count;
    col.byte_count = (dtype == TENZZA_DTYPE_VARCHAR) ? varchar_bytes : 0ULL;
    col.has_nulls = false;
    col.device_id = device_id;

    if (dtype == TENZZA_DTYPE_VARCHAR) {
        const uint64_t alloc_chars = (varchar_bytes > 0ULL) ? varchar_bytes : 16ULL;
        col.data.Allocate(alloc_chars, device_id);
        col.offsets.Allocate((row_count + 1ULL) * sizeof(uint32_t), device_id);
        if (row_count == 0ULL) {
            col.offsets.Memset(0, sizeof(uint32_t));
        } else {
            col.lengths.Allocate(row_count * sizeof(uint32_t), device_id);
        }
    } else if (row_count > 0ULL) {
        const uint64_t elem_sz = DTypeElementBytes(dtype);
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

void FillAllValidBitmaskOnGpu(DeviceColumn &col, int32_t device_id) {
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
        const PrimitivesApiTable &api = RequirePrimitivesApi();
        uint64_t *d_last = col.valid_bits.As<uint64_t>() + (words - 1ULL);
        CheckPrimStatus(api.memcpy_h2d(d_last, &tail_mask, sizeof(uint64_t), device_id),
                       "FillAllValidBitmaskOnGpu:tail");
    }
    col.has_nulls = false;
}

void EnsureVarcharLengthsOnGpu(DeviceColumn &col, int32_t device_id) {
    if (col.dtype != TENZZA_DTYPE_VARCHAR || col.row_count == 0ULL) {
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
    TenzzaColumnView in_views[2];
    std::memset(in_views, 0, sizeof(in_views));
    in_views[0].d_data = col.offsets.As<uint32_t>() + 1;
    in_views[0].row_count = col.row_count;
    in_views[0].dtype = TENZZA_DTYPE_U32;
    in_views[0].storage_kind = TENZZA_STORAGE_FLAT;

    in_views[1].d_data = col.offsets.As<uint32_t>();
    in_views[1].row_count = col.row_count;
    in_views[1].dtype = TENZZA_DTYPE_U32;
    in_views[1].storage_kind = TENZZA_STORAGE_FLAT;

    TenzzaColumnView out_view;
    std::memset(&out_view, 0, sizeof(out_view));
    out_view.d_data = col.lengths.Data();
    out_view.row_count = col.row_count;
    out_view.dtype = TENZZA_DTYPE_U32;
    out_view.storage_kind = TENZZA_STORAGE_FLAT;

    TenzzaExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.num_instructions = 3;
    prog.output_reg = 2;
    prog.output_dtype = TENZZA_DTYPE_U32;
    prog.num_inputs = 2;
    prog.max_live_regs = 3;
    InitInstr(prog.instructions[0], TENZZA_EOP_COLUMN, 0, 0, 0, 0, TENZZA_DTYPE_U32);
    InitInstr(prog.instructions[1], TENZZA_EOP_COLUMN, 1, 1, 0, 0, TENZZA_DTYPE_U32);
    InitInstr(prog.instructions[2], TENZZA_EOP_SUBTRACT, 2, 0, 1, 0, TENZZA_DTYPE_U32);

    RunInternalExprVm(prog, in_views, 2u, out_view, device_id);
}

DeviceColumn MakeAllNullColumnOnGpu(const LogicalType &logical_type, uint64_t row_count,
                                       int32_t device_id) {
    if (logical_type.IsNested()) {
        return MakeAllNullNativeNestedColumnOnGpu(logical_type, row_count, device_id);
    }
    TenzzaDType dtype = TENZZA_DTYPE_I32;
    if (!TryMapLogicalTypeToBridgeDType(logical_type, dtype)) {
        throw NotImplementedException("Unsupported type for all-NULL GPU column: " +
                                      logical_type.ToString());
    }
    DeviceColumn col = AllocateDeviceColumn(logical_type, dtype, row_count, 0ULL, true,
                                               device_id);
    if (row_count > 0ULL) {
        const uint64_t words = BitmaskWordCount(row_count);
        col.valid_bits.Memset(0, words * sizeof(uint64_t));
        if (dtype == TENZZA_DTYPE_VARCHAR) {
            col.offsets.Memset(0, (row_count + 1ULL) * sizeof(uint32_t));
            col.lengths.Memset(0, row_count * sizeof(uint32_t));
        } else {
            col.data.Memset(0, row_count * DTypeElementBytes(dtype));
        }
    }
    col.has_nulls = (row_count > 0ULL);
    return col;
}

DeviceColumn MakeConstantColumnOnGpu(const Value &val, const LogicalType &target_type,
                                        uint64_t row_count, int32_t device_id) {
    if (val.IsNull() || target_type.id() == LogicalTypeId::SQLNULL) {
        return MakeAllNullColumnOnGpu(target_type, row_count, device_id);
    }
    TenzzaDType dtype = TENZZA_DTYPE_I64;
    if (!TryMapLogicalTypeToBridgeDType(target_type, dtype)) {
        throw NotImplementedException("Unsupported constant type on GPU: " +
                                      target_type.ToString());
    }
    if (row_count == 0ULL) {
        return AllocateDeviceColumn(target_type, dtype, 0ULL, 0ULL, true, device_id);
    }
    if (target_type.IsNested()) {
        const Value converted = val.type() == target_type ? val : val.DefaultCastAs(target_type);
        Vector single(converted);
        DeviceColumn one =
            UploadNativeNestedVectorToDeviceColumn(single, 1ULL, target_type, device_id);
        if (row_count == 1ULL) {
            return one;
        }
        DeviceBuffer zeros(row_count * sizeof(int32_t), device_id);
        zeros.Memset(0, row_count * sizeof(int32_t));
        return GatherNativeNestedColumnOnGpu(one, zeros.As<int32_t>(), row_count, false, device_id);
    }

    if (dtype == TENZZA_DTYPE_VARCHAR) {
        const Value str_val = val.type() == target_type ? val : val.DefaultCastAs(target_type);
        const std::string s = StringValue::Get(str_val);
        DeviceColumn one =
            AllocateDeviceColumn(target_type, TENZZA_DTYPE_VARCHAR, 1ULL, s.size(), true, device_id);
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
        DeviceBuffer zeros(row_count * sizeof(int32_t), device_id);
        zeros.Memset(0, row_count * sizeof(int32_t));
        return GatherColumn(one, zeros.As<int32_t>(), row_count, false, device_id);
    }

    int64_t scalar_a = 0;
    uint64_t hi = 0;
    const Value converted = val.type() == target_type ? val : val.DefaultCastAs(target_type);
    if (!ExtractFixedConstant(converted, scalar_a, hi))
        throw NotImplementedException("Unsupported fixed constant: " + target_type.ToString());
    const int64_t scalar_b = SignedBits64(hi);
    DeviceColumn col =
        AllocateDeviceColumn(target_type, dtype, row_count, 0ULL, true, device_id);
    TenzzaColumnView view = col.MakeMutableView();
    const PrimitivesApiTable &api = RequirePrimitivesApi();
    CheckPrimStatus(api.elementwise_where(TENZZA_EW_FILL, nullptr, nullptr, nullptr, scalar_a,
                                         scalar_b, &view, device_id),
                   "tenzza_prim_elementwise_where(FILL)");
    col.has_nulls = (view.has_nulls != 0u);
    return col;
}

DeviceBuffer MakeArangeI32OnGpu(int64_t start, uint64_t count, int32_t device_id) {
    DeviceBuffer buf(count * sizeof(int32_t), device_id);
    if (count == 0ULL) {
        return buf;
    }
    TenzzaColumnView view;
    std::memset(&view, 0, sizeof(view));
    view.d_data = buf.Data();
    view.row_count = count;
    view.dtype = TENZZA_DTYPE_I32;
    view.storage_kind = TENZZA_STORAGE_FLAT;
    const PrimitivesApiTable &api = RequirePrimitivesApi();
    CheckPrimStatus(api.elementwise_where(TENZZA_EW_ARANGE, nullptr, nullptr, nullptr, start, 1LL,
                                         &view, device_id),
                   "tenzza_prim_elementwise_where(ARANGE)");
    return buf;
}

// ============================================================================
// Bidirectional DuckDB <-> GPU VRAM Transfer
// ============================================================================

shared_ptr<ColumnDataCollection> TryProjectHostCollectionByMap(
    ClientContext &client, const shared_ptr<ColumnDataCollection> &in_coll,
    const vector<idx_t> &proj_map, const vector<LogicalType> &expected_types) {
    if (!in_coll) {
        return shared_ptr<ColumnDataCollection>();
    }
    const vector<LogicalType> &src_types = in_coll->Types();
    if (proj_map.empty()) {
        if (src_types.size() != expected_types.size()) {
            return shared_ptr<ColumnDataCollection>();
        }
        for (size_t c = 0u; c < expected_types.size(); ++c) {
            if (src_types[c] != expected_types[c]) {
                return shared_ptr<ColumnDataCollection>();
            }
        }
        return in_coll;
    }
    if (proj_map.size() != expected_types.size()) {
        return shared_ptr<ColumnDataCollection>();
    }
    for (size_t i = 0u; i < proj_map.size(); ++i) {
        if (proj_map[i] >= src_types.size() || src_types[proj_map[i]] != expected_types[i]) {
            return shared_ptr<ColumnDataCollection>();
        }
    }
    shared_ptr<ColumnDataCollection> out_coll =
        make_shared_ptr<ColumnDataCollection>(client, expected_types);
    if (in_coll->Count() == 0u) {
        return out_coll;
    }
    ColumnDataScanState scan_state;
    in_coll->InitializeScan(scan_state);
    DataChunk src_chunk;
    in_coll->InitializeScanChunk(src_chunk);
    DataChunk out_chunk;
    out_chunk.InitializeEmpty(expected_types);
    ColumnDataAppendState append_state;
    out_coll->InitializeAppend(append_state);
    while (in_coll->Scan(scan_state, src_chunk)) {
        for (size_t i = 0u; i < proj_map.size(); ++i) {
            out_chunk.data[i].Reference(src_chunk.data[proj_map[i]]);
        }
        out_chunk.SetCardinality(src_chunk.size());
        out_coll->Append(append_state, out_chunk);
    }
    return out_coll;
}

DeviceColumn UploadVectorToDeviceColumn(Vector &src_vec, uint64_t count,
                                        const LogicalType &logical_type, int32_t device_id) {
    if (logical_type.IsNested()) {
        return UploadNativeNestedVectorToDeviceColumn(src_vec, count, logical_type, device_id);
    }
    TenzzaDType dtype = TENZZA_DTYPE_I64;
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

    if (dtype == TENZZA_DTYPE_VARCHAR) {
        std::vector<uint32_t> host_offsets(static_cast<size_t>(count + 1ULL), 0u);
        std::vector<uint32_t> host_lengths(static_cast<size_t>(count), 0u);
        std::vector<uint8_t> host_chars;
        UploadSingleVarcharChunk(src_vec, count, 0ULL, host_offsets, host_lengths, host_chars,
                                 host_valid, has_nulls);
        host_offsets[static_cast<size_t>(count)] = static_cast<uint32_t>(host_chars.size());

        DeviceColumn col = AllocateDeviceColumn(logical_type, TENZZA_DTYPE_VARCHAR, count,
                                                   host_chars.size(), has_nulls, device_id);
        if (!host_chars.empty()) {
            col.data.CopyFromHost(host_chars.data(), host_chars.size());
        }
        col.offsets.CopyFromHost(host_offsets.data(), (count + 1ULL) * sizeof(uint32_t));
        col.lengths.CopyFromHost(host_lengths.data(), count * sizeof(uint32_t));
        if (has_nulls) col.valid_bits.CopyFromHost(host_valid.data(), words * sizeof(uint64_t));
        col.byte_count = host_chars.size();
        col.has_nulls = has_nulls;
        return col;
    }

    const uint64_t elem_sz = DTypeElementBytes(dtype);
    std::vector<uint8_t> host_bytes(static_cast<size_t>(count * elem_sz), 0u);
    UploadSingleFixedChunk(src_vec, count, 0ULL, logical_type, dtype, host_bytes, host_valid,
                           has_nulls);

    DeviceColumn col = AllocateDeviceColumn(logical_type, dtype, count, 0ULL, has_nulls, device_id);
    col.data.CopyFromHost(host_bytes.data(), count * elem_sz);
    if (has_nulls) col.valid_bits.CopyFromHost(host_valid.data(), words * sizeof(uint64_t));
    col.has_nulls = has_nulls;
    return col;
}

DeviceTable UploadCollectionToTable(const ColumnDataCollection &src,
                                          const vector<ColumnBinding> &bindings,
                                          int32_t device_id) {
    const vector<LogicalType> &types = src.Types();
    const uint64_t total_rows = static_cast<uint64_t>(src.Count());
    const size_t ncols = types.size();

    DeviceTable table;
    table.row_count = total_rows;
    table.device_id = device_id;
    table.bindings = bindings;
    if (!table.bindings.empty() && table.bindings.size() != ncols)
        throw InternalException("GPU upload requires one binding per projected column");
    if (table.bindings.empty()) {
        table.bindings.resize(ncols);
        for (size_t c = 0; c < ncols; ++c) {
            table.bindings[c] = ColumnBinding(0, c);
        }
    }

    std::vector<TenzzaDType> dtypes(ncols, TENZZA_DTYPE_I64);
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

    bool has_scalar_cols = false;
    for (size_t c = 0; c < ncols; ++c) {
        if (IsNativeNestedDType(dtypes[c])) {
            continue;
        }
        has_scalar_cols = true;
        valid_bufs[c].assign(static_cast<size_t>(words), 0ULL);
        if (dtypes[c] == TENZZA_DTYPE_VARCHAR) {
            str_offsets[c].assign(static_cast<size_t>(total_rows + 1ULL), 0u);
            str_lengths[c].assign(static_cast<size_t>(total_rows), 0u);
            str_chars[c].reserve(static_cast<size_t>(total_rows * 16ULL));
        } else {
            fixed_bufs[c].assign(static_cast<size_t>(total_rows * DTypeElementBytes(dtypes[c])),
                                 0u);
        }
    }

    if (has_scalar_cols) {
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
                if (IsNativeNestedDType(dtypes[c])) {
                    continue;
                }
                bool col_null = (has_nulls[c] != 0u);
                if (dtypes[c] == TENZZA_DTYPE_VARCHAR) {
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
    }

    table.columns.reserve(ncols);
    for (size_t c = 0; c < ncols; ++c) {
        if (IsNativeNestedDType(dtypes[c])) {
            table.columns.push_back(
                UploadNativeNestedColumnFromCollection(src, static_cast<idx_t>(c), types[c], device_id));
        } else if (dtypes[c] == TENZZA_DTYPE_VARCHAR) {
            str_offsets[c][static_cast<size_t>(total_rows)] =
                static_cast<uint32_t>(str_chars[c].size());
            DeviceColumn col = AllocateDeviceColumn(types[c], TENZZA_DTYPE_VARCHAR, total_rows,
                                                       str_chars[c].size(), has_nulls[c] != 0u, device_id);
            if (!str_chars[c].empty()) {
                col.data.CopyFromHost(str_chars[c].data(), str_chars[c].size());
            }
            col.offsets.CopyFromHost(str_offsets[c].data(),
                                     (total_rows + 1ULL) * sizeof(uint32_t));
            col.lengths.CopyFromHost(str_lengths[c].data(), total_rows * sizeof(uint32_t));
            if (has_nulls[c]) col.valid_bits.CopyFromHost(valid_bufs[c].data(), words * sizeof(uint64_t));
            col.byte_count = str_chars[c].size();
            col.has_nulls = (has_nulls[c] != 0u);
            table.columns.push_back(std::move(col));
        } else {
            const uint64_t elem_sz = DTypeElementBytes(dtypes[c]);
            DeviceColumn col =
                AllocateDeviceColumn(types[c], dtypes[c], total_rows, 0ULL, has_nulls[c] != 0u, device_id);
            col.data.CopyFromHost(fixed_bufs[c].data(), total_rows * elem_sz);
            if (has_nulls[c]) col.valid_bits.CopyFromHost(valid_bufs[c].data(), words * sizeof(uint64_t));
            col.has_nulls = (has_nulls[c] != 0u);
            table.columns.push_back(std::move(col));
        }
    }
    return table;
}

namespace {

// Only reference flat, immutable source columns owned by the input table.
// Enqueueing is host-only. The native call synchronizes before returning.
struct FixedSlabReadback {
    TenzzaD2HSpan pending[128];
    uint32_t count = 0;
    const PrimitivesApiTable &api;
    int32_t device;

    FixedSlabReadback(const PrimitivesApiTable &api_p, int32_t device_p)
        : api(api_p), device(device_p) {}

    void Flush() {
        if (!count) return;
        const auto &first = pending[0];
        const int32_t rc = count == 1u
            ? api.memcpy_d2h(first.host_dst, first.device_src, first.bytes, device)
            : api.memcpy_d2h_batch(pending, count, device);
        count = 0;
        CheckPrimStatus(rc, "DownloadTableToCollection:fixed_readback");
    }

    void Add(void *host, const void *device_ptr, uint64_t bytes) {
        if (count == sizeof(pending) / sizeof(pending[0])) Flush();
        pending[count++] = TenzzaD2HSpan{host, device_ptr, bytes};
    }
};

DeviceColumn GatherOrUnpackStoreRefVarcharOnGpu(const LogicalType &logical_type,
                                                   const TenzzaColumnView &src_view,
                                                   const int32_t *d_row_ids_or_null,
                                                   uint64_t out_rows, bool allow_null_sentinel,
                                                   int32_t device_id);

void ReadColumnSlab(const DeviceColumn &col, uint64_t row_offset, uint64_t count,
                    int32_t device_id, HostColumnSlab &out_slab, FixedSlabReadback *batch) {
    out_slab.logical_type = col.logical_type;
    out_slab.dtype = col.dtype;
    out_slab.row_count = count;
    out_slab.slab_base_row = row_offset;
    out_slab.first_valid_word = 0ULL;
    out_slab.check_valid = false;
    out_slab.is_sqlnull = (col.logical_type.id() == LogicalTypeId::SQLNULL);
    out_slab.is_varchar = (col.dtype == TENZZA_DTYPE_VARCHAR);
    out_slab.is_native_nested = false;
    out_slab.storage_kind = col.storage_kind;
    out_slab.fixed_vec_dim = 0u;
    out_slab.varchar_base_off = 0u;
    out_slab.nested_base_off = 0u;
    // Reuse fully overwritten storage across successive slabs. Clearing a
    // fixed-width vector before resize would zero the entire buffer again.
    if (out_slab.is_varchar || out_slab.is_sqlnull || col.IsNativeNested() || !count)
        out_slab.raw_bytes.clear();
    if (!col.has_nulls || col.ValidBitsPtr() == nullptr || out_slab.is_sqlnull || !count)
        out_slab.valid_bits.clear();
    out_slab.varchar_offsets.clear();
    out_slab.varchar_chars.clear();
    out_slab.nested_offsets.clear();
    out_slab.nested_children.clear();
    if (count == 0ULL) {
        return;
    }
    if (row_offset + count > col.row_count) {
        throw InternalException("DownloadColumnSlabToHost out-of-bounds range");
    }
    // A gathered store reference has temporary ownership. Variable-width
    // transfers first need the returned offsets to determine the data span.
    if (batch && (col.IsStoreRef() || col.IsNativeNested() || out_slab.is_varchar)) {
        batch->Flush();
        batch = nullptr;
    }
    if (col.IsNativeNested()) {
        DownloadNativeNestedSlabToHost(col, row_offset, count, device_id, out_slab);
        return;
    }
    if (col.IsTransientDict()) {
        if (row_offset == 0ULL && count == col.row_count) {
            DeviceColumn flat = MaterializeTransientDictToFlatOnGpu(col, device_id);
            DownloadColumnSlabToHost(flat, 0ULL, count, device_id, out_slab);
        } else {
            DeviceBuffer ids = MakeArangeI32OnGpu(static_cast<int64_t>(row_offset), count, device_id);
            DeviceColumn sliced =
                GatherTransientDictColumnOnGpu(col, ids.As<int32_t>(), count, false, device_id);
            DeviceColumn flat = MaterializeTransientDictToFlatOnGpu(sliced, device_id);
            DownloadColumnSlabToHost(flat, 0ULL, count, device_id, out_slab);
        }
        return;
    }
    if (col.IsIndexedStoreRef()) {
        DeviceColumn flat_slice = GatherOrUnpackStoreRefVarcharOnGpu(
            col.logical_type, col.MakeBaseStoreView(),
            col.indexed_row_ids.As<int32_t>() + row_offset, count,
            col.indexed_allow_null_sentinel, device_id);
        DownloadColumnSlabToHost(flat_slice, 0ULL, count, device_id, out_slab);
        return;
    }
    if (col.IsDirectStoreRef()) {
        DeviceBuffer batch_ids =
            MakeArangeI32OnGpu(static_cast<int64_t>(row_offset), count, device_id);
        DeviceColumn flat_slice =
            (col.dtype == TENZZA_DTYPE_VARCHAR)
                ? GatherOrUnpackStoreRefVarcharOnGpu(col.logical_type, col.MakeBaseStoreView(),
                                                     batch_ids.As<int32_t>(), count, false,
                                                     device_id)
                : GatherColumn(col, batch_ids.As<int32_t>(), count, false, device_id);
        DownloadColumnSlabToHost(flat_slice, 0ULL, count, device_id, out_slab);
        return;
    }
    if (out_slab.is_sqlnull) {
        return;
    }
    const PrimitivesApiTable &api = batch ? batch->api : RequirePrimitivesApi();
    auto read = [&](void *dst, const void *src, uint64_t bytes, const char *name) {
        if (batch) batch->Add(dst, src, bytes);
        else CheckPrimStatus(api.memcpy_d2h(dst, src, bytes, device_id), name);
    };
    out_slab.check_valid = col.has_nulls && !col.valid_bits.Empty();
    if (out_slab.check_valid) {
        out_slab.first_valid_word = row_offset >> 6;
        const uint64_t last_word = (row_offset + count - 1ULL) >> 6;
        const uint64_t num_words = (last_word - out_slab.first_valid_word) + 1ULL;
        out_slab.valid_bits.resize(static_cast<size_t>(num_words));
        const uint64_t *d_valid_ptr = col.valid_bits.As<uint64_t>() + out_slab.first_valid_word;
        read(out_slab.valid_bits.data(), d_valid_ptr, num_words * sizeof(uint64_t),
             "DownloadColumnSlabToHost:valid_bits");
    }
    if (out_slab.is_varchar) {
        if (col.byte_count == 0ULL) {
            return;
        }
        out_slab.varchar_offsets.assign(static_cast<size_t>(count + 1ULL), 0u);
        const uint32_t *d_off_ptr = col.offsets.As<uint32_t>() + row_offset;
        CheckPrimStatus(api.memcpy_d2h(out_slab.varchar_offsets.data(), d_off_ptr,
                                      (count + 1ULL) * sizeof(uint32_t), device_id),
                       "DownloadColumnSlabToHost:varchar_offsets");
        out_slab.varchar_base_off = out_slab.varchar_offsets[0];
        const uint32_t end_off = out_slab.varchar_offsets[static_cast<size_t>(count)];
        const uint32_t span =
            (end_off >= out_slab.varchar_base_off) ? (end_off - out_slab.varchar_base_off) : 0u;
        out_slab.varchar_chars.resize(static_cast<size_t>(span));
        if (span > 0u) {
            const uint8_t *d_char_ptr = col.data.As<uint8_t>() + out_slab.varchar_base_off;
            CheckPrimStatus(api.memcpy_d2h(out_slab.varchar_chars.data(), d_char_ptr, span,
                                          device_id),
                           "DownloadColumnSlabToHost:varchar_data");
        }
        return;
    }
    const uint64_t elem_sz = DTypeElementBytes(col.dtype);
    out_slab.raw_bytes.resize(static_cast<size_t>(count * elem_sz));
    const uint8_t *d_src_ptr = col.data.As<uint8_t>() + (row_offset * elem_sz);
    read(out_slab.raw_bytes.data(), d_src_ptr, count * elem_sz, "DownloadColumnSlabToHost:data");
}

} // namespace

void DownloadColumnSlabToHost(const DeviceColumn &col, uint64_t row_offset, uint64_t count,
                                 int32_t device_id, HostColumnSlab &out_slab) {
    ReadColumnSlab(col, row_offset, count, device_id, out_slab, nullptr);
}

// Copy the active validity bits only. Reads may start between words for
// sliced tables; avoid reading a second word when the tail fits in the first.
static void CopyFixedValidity(const HostColumnSlab &slab, uint64_t offset,
                              uint64_t count, ValidityMask &mask) {
    if (!slab.check_valid) return;
    const uint64_t row = slab.slab_base_row + offset;
    const auto *src = slab.valid_bits.data() + ((row >> 6u) - slab.first_valid_word);
    const uint64_t full = count >> 6u, rem = count & 63u, shift = row & 63u;
    mask.EnsureWritable();
    auto *dst = mask.GetData();
    if (!shift) {
        std::memcpy(dst, src, full * sizeof(uint64_t));
    } else {
        for (uint64_t i = 0; i < full; ++i)
            dst[i] = (src[i] >> shift) | (src[i + 1] << (64u - shift));
    }
    if (rem) {
        uint64_t bits = src[full] >> shift;
        if (shift + rem > 64u) bits |= src[full + 1] << (64u - shift);
        const uint64_t tail = ValidityMask::EntryWithValidBits(rem);
        dst[full] = (dst[full] & ~tail) | (bits & tail);
    }
}

void CopyHostSlabToVector(const HostColumnSlab &slab, uint64_t local_offset, uint64_t count,
                          Vector &dst_vec) {
    if (count == 0ULL) {
        return;
    }
    if (local_offset + count > slab.row_count) {
        throw InternalException("CopyHostSlabToVector out-of-bounds range");
    }
    if (slab.is_native_nested) {
        CopyNativeNestedSlabToVector(slab, local_offset, count, dst_vec);
        return;
    }
    ValidityMask &dst_valid = FlatVector::Validity(dst_vec);
    if (slab.is_sqlnull) {
        dst_valid.SetAllInvalid(static_cast<idx_t>(count));
        return;
    }
    if (!dst_valid.AllValid() && (!slab.check_valid || slab.is_varchar))
        dst_valid.SetAllValid(static_cast<idx_t>(count));
    auto is_row_valid = [&](uint64_t i) -> bool {
        if (!slab.check_valid) {
            return true;
        }
        const uint64_t global_r = slab.slab_base_row + local_offset + i;
        const uint64_t w = (global_r >> 6) - slab.first_valid_word;
        return ((slab.valid_bits[static_cast<size_t>(w)] >> (global_r & 63ULL)) & 1ULL) != 0ULL;
    };
    const ColumnTypeInfo info = ResolveColumnType(slab.logical_type);
    if (!info.Supported() || info.dtype != slab.dtype || dst_vec.GetType() != slab.logical_type)
        throw InternalException("Wrong physical or logical result type for " + slab.logical_type.ToString());
    if (slab.is_varchar) {
        const bool nested = info.encoding == ColumnValueEncoding::NESTED;
        auto *dst = nested ? nullptr : FlatVector::GetData<string_t>(dst_vec);
        for (uint64_t i = 0; i < count; ++i) {
            if (!is_row_valid(i)) {
                FlatVector::SetNull(dst_vec, i, true);
                continue;
            }
            const auto &off = slab.varchar_offsets;
            const uint32_t start = off.empty() ? 0u : off[local_offset + i] - slab.varchar_base_off;
            const uint32_t end = off.empty() ? 0u : off[local_offset + i + 1u] - slab.varchar_base_off;
            if (start > end || end > slab.varchar_chars.size() || (nested && start == end))
                throw InternalException("Invalid variable-width GPU result offsets");
            const char *ptr = start == end ? "" : slab.varchar_chars.data() + start;
            if (nested) {
                CreateSortKeyHelpers::DecodeSortKey(string_t(ptr, end - start), dst_vec, i, NestedKeyOrder());
            } else {
                dst[i] = StringVector::AddStringOrBlob(dst_vec, ptr, end - start);
            }
        }
        return;
    }
    const uint64_t elem_sz = DTypeElementBytes(slab.dtype);
    const uint8_t *base_ptr = slab.raw_bytes.data() + static_cast<size_t>(local_offset * elem_sz);
    CopyFixedValidity(slab, local_offset, count, dst_valid);
    const auto physical = slab.logical_type.InternalType();
    // Both structs store the unsigned low word first, then the signed high word.
    static_assert(sizeof(hugeint_t) == sizeof(TenzzaI128) &&
                  offsetof(hugeint_t, lower) == offsetof(TenzzaI128, lo) &&
                  offsetof(hugeint_t, upper) == offsetof(TenzzaI128, hi),
                  "Incompatible native HUGEINT layout");
    if (info.encoding == ColumnValueEncoding::DECIMAL &&
        (physical == PhysicalType::INT16 || physical == PhysicalType::INT32)) {
        const auto *src = reinterpret_cast<const int64_t *>(base_ptr);
        if (physical == PhysicalType::INT16) {
            auto *dst = FlatVector::GetData<int16_t>(dst_vec);
            for (uint64_t i = 0; i < count; ++i) dst[i] = static_cast<int16_t>(src[i]);
        } else {
            auto *dst = FlatVector::GetData<int32_t>(dst_vec);
            for (uint64_t i = 0; i < count; ++i) dst[i] = static_cast<int32_t>(src[i]);
        }
        return;
    }
    if (slab.dtype == TENZZA_DTYPE_BOOL) {
        auto *dst = FlatVector::GetData<bool>(dst_vec);
        for (uint64_t i = 0; i < count; ++i) dst[i] = base_ptr[i] != 0u;
        if (slab.check_valid) {
            for (uint64_t i = 0; i < count; i += 64u) {
                const uint64_t tail = ValidityMask::EntryWithValidBits(std::min<uint64_t>(64u, count - i));
                ClearFixedNulls<1u>(reinterpret_cast<uint8_t *>(dst + i),
                                    tail & ~dst_valid.GetValidityEntryUnsafe(i >> 6));
            }
        }
        return;
    }
    const auto *src = reinterpret_cast<const TenzzaI128 *>(base_ptr);
    if (info.encoding == ColumnValueEncoding::BIASED_U128) {
        auto *dst = FlatVector::GetData<uhugeint_t>(dst_vec);
        for (uint64_t i = 0; i < count; ++i) dst[i] = UnpackUnsigned128(src[i]);
        return;
    }
    if (info.encoding == ColumnValueEncoding::INTERVAL_FIELDS) {
        auto *dst = FlatVector::GetData<interval_t>(dst_vec);
        for (uint64_t i = 0; i < count; ++i) dst[i] = UnpackTenzzaInterval(src[i]);
        return;
    }
    if (GetTypeIdSize(physical) != elem_sz)
        throw InternalException("Invalid result element size for " + slab.logical_type.ToString());
    std::memcpy(FlatVector::GetData<uint8_t>(dst_vec), base_ptr, static_cast<size_t>(count * elem_sz));
}

void DownloadColumnToVector(const DeviceColumn &col, uint64_t row_offset, uint64_t count,
                               int32_t device_id, Vector &dst_vec) {
    if (count == 0ULL) {
        return;
    }
    HostColumnSlab slab;
    DownloadColumnSlabToHost(col, row_offset, count, device_id, slab);
    CopyHostSlabToVector(slab, 0ULL, count, dst_vec);
}

void DownloadTableToCollection(ClientContext &ctx, const DeviceTable &src,
                                  int32_t device_id, ColumnDataCollection &dst) {
    if (src.row_count == 0ULL) {
        return;
    }
    const size_t ncols = src.columns.size();
    if (dst.ColumnCount() != ncols) {
        throw InternalException("DownloadTableToCollection column count mismatch");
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
        DeviceBuffer d_ids_storage;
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
            const PrimitivesApiTable &api = RequirePrimitivesApi();
            const uint64_t ids_cap =
                (src.has_filter_surviving_count && src.filter_surviving_count <= src.row_count)
                    ? std::max<uint64_t>(1ULL, src.filter_surviving_count)
                    : src.row_count;
            d_ids_storage.Allocate(ids_cap * sizeof(uint32_t), device_id);
            CheckPrimStatus(api.select_nonzero(nullptr, src.filter_bitmask.As<uint64_t>(),
                                              src.row_count, d_ids_storage.As<uint32_t>(),
                                              &surviving, device_id),
                           "DownloadTableToCollection:select_nonzero");
            d_ids_ptr = d_ids_storage.As<int32_t>();
        }
        const uint64_t slab_cap = batch_cap * 64ULL;
        std::vector<HostColumnSlab> slabs(ncols);
        for (uint64_t slab_off = 0ULL; slab_off < surviving; slab_off += slab_cap) {
            CheckQueryCancelled(ctx);
            const uint64_t slab_rows = std::min<uint64_t>(slab_cap, surviving - slab_off);
            const int32_t *slab_ids = d_ids_ptr + slab_off;
            for (size_t c = 0; c < ncols; ++c) {
                DeviceColumn gathered =
                    GatherColumn(src.columns[c], slab_ids, slab_rows, false, device_id);
                DownloadColumnSlabToHost(gathered, 0ULL, slab_rows, device_id, slabs[c]);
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
    std::vector<HostColumnSlab> slabs(ncols);
    for (uint64_t slab_off = 0ULL; slab_off < src.row_count; slab_off += slab_cap) {
        CheckQueryCancelled(ctx);
        const uint64_t slab_rows = std::min<uint64_t>(slab_cap, src.row_count - slab_off);
        if (ncols) {
            const auto &api = RequirePrimitivesApi();
            FixedSlabReadback queue(api, device_id);
            auto *batch = device_id == 0 && api.memcpy_d2h_batch && ncols > 1u ? &queue : nullptr;
            for (size_t c = 0; c < ncols; ++c)
                ReadColumnSlab(src.columns[c], slab_off, slab_rows, device_id, slabs[c], batch);
            queue.Flush();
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

DeviceColumn MakeStoreRefColumn(const LogicalType &logical_type, TenzzaDType dtype,
                                   TenzzaColumnStorageKind storage_kind, uint64_t ref_table_hash,
                                   uint64_t ref_table_rows, uint32_t ref_col_idx,
                                   bool has_nulls, int32_t device_id) {
    DeviceColumn col;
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

DeviceColumn GatherOrUnpackStoreRefVarcharOnGpu(const LogicalType &logical_type,
                                                   const TenzzaColumnView &src_view,
                                                   const int32_t *d_row_ids_or_null,
                                                   uint64_t out_rows, bool allow_null_sentinel,
                                                   int32_t device_id) {
    const PrimitivesApiTable &api = RequirePrimitivesApi();
    DeviceColumn dst;
    dst.logical_type = logical_type;
    dst.dtype = TENZZA_DTYPE_VARCHAR;
    dst.row_count = out_rows;
    dst.byte_count = 0ULL;
    dst.has_nulls = false;
    dst.device_id = device_id;
    dst.storage_kind = TENZZA_STORAGE_FLAT;

    dst.offsets.Allocate((out_rows + 1ULL) * sizeof(uint32_t), device_id);
    dst.lengths.Allocate(out_rows * sizeof(uint32_t), device_id);
    const uint64_t words = BitmaskWordCount(out_rows);
    dst.valid_bits.Allocate(words * sizeof(uint64_t), device_id);
    // Mode A probe: data == nullptr computes exact total_bytes (and fills offsets/lengths/valid_bits).
    TenzzaColumnView probe_view = dst.MakeMutableView();
    probe_view.d_data = nullptr;
    probe_view.byte_count = 0ULL;
    const int32_t probe_rc = api.gather(&src_view, d_row_ids_or_null, out_rows,
                                        allow_null_sentinel ? 1u : 0u, &probe_view, device_id);
    if (probe_rc == TENZZA_PRIM_ERR_OVERFLOW) {
        throw FlatVarcharOverflowException(
            "NATIVE_PLAN_UNAVAILABLE: GatherStoreRef(VARCHAR):probe: materialized flat VARCHAR output exceeds 32-bit offset limit");
    }
    CheckPrimStatus(probe_rc, "GatherStoreRef(VARCHAR):probe");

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
    TenzzaColumnView copy_view = dst.MakeMutableView();
    CheckPrimStatus(api.gather(&src_view, d_row_ids_or_null, out_rows,
                              allow_null_sentinel ? 1u : 0u, &copy_view, device_id),
                   "GatherStoreRef(VARCHAR):copy");
    dst.row_count = copy_view.row_count;
    dst.byte_count = copy_view.byte_count;
    dst.has_nulls = (copy_view.has_nulls != 0u);
    return dst;
}

} // namespace

DeviceColumn MaterializeStoreRefToFlatOnGpu(const DeviceColumn &src, int32_t device_id) {
    if (src.IsFlat() || src.IsNativeNested()) {
        return ShareColumn(src);
    }
    if (src.IsTransientDict()) {
        return MaterializeTransientDictToFlatOnGpu(src, device_id);
    }
    if (src.row_count == 0ULL) {
        return AllocateDeviceColumn(src.logical_type, src.dtype, 0ULL, 0ULL, true, device_id);
    }
    if (src.IsIndexedStoreRef()) {
        return GatherOrUnpackStoreRefVarcharOnGpu(src.logical_type, src.MakeBaseStoreView(),
                                                  src.indexed_row_ids.As<int32_t>(),
                                                  src.row_count, src.indexed_allow_null_sentinel,
                                                  device_id);
    }
    if (src.dtype == TENZZA_DTYPE_VARCHAR) {
        return GatherOrUnpackStoreRefVarcharOnGpu(src.logical_type, src.MakeBaseStoreView(),
                                                  nullptr, src.row_count, false, device_id);
    }
    const PrimitivesApiTable &api = RequirePrimitivesApi();
    DeviceColumn dst =
        AllocateDeviceColumn(src.logical_type, src.dtype, src.row_count, 0ULL, true, device_id);
    const TenzzaColumnView src_view = src.MakeView();
    TenzzaColumnView dst_view = dst.MakeMutableView();
    CheckPrimStatus(api.gather(&src_view, nullptr, src.row_count, 0u, &dst_view, device_id),
                   "MaterializeStoreRefToFlatOnGpu:fixed");
    dst.row_count = dst_view.row_count;
    dst.has_nulls = (dst_view.has_nulls != 0u);
    return dst;
}

void EnsureFlatOnGpu(DeviceColumn &col, int32_t device_id) {
    if (col.IsStoreRef()) {
        col = MaterializeStoreRefToFlatOnGpu(col, device_id);
    }
}

void EnsureTableFlatOnGpu(DeviceTable &tbl, int32_t device_id) {
    for (size_t c = 0; c < tbl.columns.size(); ++c) {
        if (tbl.columns[c].IsStoreRef()) {
            tbl.columns[c] = MaterializeStoreRefToFlatOnGpu(tbl.columns[c], device_id);
        }
    }
}

DeviceColumn GatherColumn(const DeviceColumn &src, const int32_t *d_row_ids,
                                uint64_t out_rows, bool allow_null_sentinel, int32_t device_id) {
    if (out_rows == 0ULL) {
        return AllocateDeviceColumn(src.logical_type, src.dtype, 0ULL, 0ULL, true, device_id);
    }
    if (src.row_count == 0ULL) {
        if (allow_null_sentinel) {
            return MakeAllNullColumnOnGpu(src.logical_type, out_rows, device_id);
        }
        throw InternalException("GatherColumn: cannot gather non-empty output from empty source");
    }

    if (src.IsNativeNested()) {
        return GatherNativeNestedColumnOnGpu(src, d_row_ids, out_rows, allow_null_sentinel,
                                             device_id);
    }
    if (src.IsTransientDict()) {
        return GatherTransientDictColumnOnGpu(src, d_row_ids, out_rows, allow_null_sentinel,
                                              device_id);
    }

    const PrimitivesApiTable &api = RequirePrimitivesApi();

    if (src.IsGpuColumnStoreRef() && src.dtype == TENZZA_DTYPE_VARCHAR) {
        if (src.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF && d_row_ids != nullptr &&
            src.device_id == device_id) {
            DeviceColumn dict_out;
            if (TryGatherVarcharDictRefToTransientDictOnGpu(src, d_row_ids, out_rows,
                                                            allow_null_sentinel, device_id,
                                                            dict_out)) {
                return dict_out;
            }
        }
        if (d_row_ids != nullptr && src.device_id == device_id &&
            api.compose_row_ids != nullptr) {
            DeviceColumn out;
            out.logical_type = src.logical_type;
            out.dtype = src.dtype;
            out.row_count = out_rows;
            out.byte_count = 0ULL;
            out.has_nulls = src.has_nulls || allow_null_sentinel;
            out.device_id = device_id;
            out.storage_kind = src.storage_kind;
            out.ref_table_hash = src.ref_table_hash;
            out.ref_table_rows = src.ref_table_rows;
            out.ref_col_idx = src.ref_col_idx;
            out.indexed_row_ids.Allocate(out_rows * sizeof(int32_t), device_id);
            if (src.IsDirectStoreRef()) {
                out.indexed_allow_null_sentinel = allow_null_sentinel;
                CheckPrimStatus(api.compose_row_ids(nullptr, src.ref_table_rows, d_row_ids,
                                                      out_rows, allow_null_sentinel ? 1u : 0u,
                                                      out.indexed_row_ids.As<int32_t>(),
                                                      device_id),
                               "GatherColumn(IndexedStoreRef:direct)");
            } else {
                out.indexed_allow_null_sentinel =
                    src.indexed_allow_null_sentinel || allow_null_sentinel;
                CheckPrimStatus(
                    api.compose_row_ids(src.indexed_row_ids.As<int32_t>(), src.row_count,
                                           d_row_ids, out_rows, allow_null_sentinel ? 1u : 0u,
                                           out.indexed_row_ids.As<int32_t>(), device_id),
                    "GatherColumn(IndexedStoreRef:compose)");
            }
            return out;
        }
        if (src.IsIndexedStoreRef()) {
            DeviceColumn flat = MaterializeStoreRefToFlatOnGpu(src, device_id);
            return GatherColumn(flat, d_row_ids, out_rows, allow_null_sentinel, device_id);
        }
        return GatherOrUnpackStoreRefVarcharOnGpu(src.logical_type, src.MakeBaseStoreView(),
                                                  d_row_ids, out_rows, allow_null_sentinel,
                                                  device_id);
    }

    if (src.dtype == TENZZA_DTYPE_VARCHAR) {
        if (src.byte_count == 0ULL) {
            DeviceColumn dst = AllocateDeviceColumn(src.logical_type, TENZZA_DTYPE_VARCHAR, out_rows,
                                                       0ULL, true, device_id);
            TenzzaColumnView src_view = src.MakeView();
            TenzzaColumnView dst_view = dst.MakeMutableView();
            CheckPrimStatus(api.gather(&src_view, d_row_ids, out_rows,
                                      allow_null_sentinel ? 1u : 0u, &dst_view, device_id),
                           "GatherColumn(VARCHAR:empty):gather");
            dst.row_count = dst_view.row_count;
            dst.byte_count = dst_view.byte_count;
            dst.has_nulls = (dst_view.has_nulls != 0u);
            return dst;
        }
        // Ensure source has lengths populated (const_cast safe only on local copy if needed).
        const DeviceColumn *src_ptr = &src;
        DeviceColumn tmp_with_lengths;
        if (src.lengths.Empty() && src.row_count > 0ULL) {
            tmp_with_lengths.logical_type = src.logical_type;
            tmp_with_lengths.dtype = TENZZA_DTYPE_VARCHAR;
            tmp_with_lengths.row_count = src.row_count;
            tmp_with_lengths.byte_count = src.byte_count;
            tmp_with_lengths.has_nulls = src.has_nulls;
            tmp_with_lengths.device_id = device_id;
            // Compute lengths directly into a temporary device buffer.
            DeviceBuffer computed_lens(src.row_count * sizeof(uint32_t), device_id);
            TenzzaColumnView in_views[2];
            std::memset(in_views, 0, sizeof(in_views));
            in_views[0].d_data = src.offsets.As<uint32_t>() + 1;
            in_views[0].row_count = src.row_count;
            in_views[0].dtype = TENZZA_DTYPE_U32;
            in_views[0].storage_kind = TENZZA_STORAGE_FLAT;
            in_views[1].d_data = src.offsets.As<uint32_t>();
            in_views[1].row_count = src.row_count;
            in_views[1].dtype = TENZZA_DTYPE_U32;
            in_views[1].storage_kind = TENZZA_STORAGE_FLAT;

            TenzzaColumnView out_v;
            std::memset(&out_v, 0, sizeof(out_v));
            out_v.d_data = computed_lens.Data();
            out_v.row_count = src.row_count;
            out_v.dtype = TENZZA_DTYPE_U32;
            out_v.storage_kind = TENZZA_STORAGE_FLAT;

            TenzzaExprProgramDesc prog;
            std::memset(&prog, 0, sizeof(prog));
            prog.num_instructions = 3;
            prog.output_reg = 2;
            prog.output_dtype = TENZZA_DTYPE_U32;
            prog.num_inputs = 2;
            prog.max_live_regs = 3;
            InitInstr(prog.instructions[0], TENZZA_EOP_COLUMN, 0, 0, 0, 0, TENZZA_DTYPE_U32);
            InitInstr(prog.instructions[1], TENZZA_EOP_COLUMN, 1, 1, 0, 0, TENZZA_DTYPE_U32);
            InitInstr(prog.instructions[2], TENZZA_EOP_SUBTRACT, 2, 0, 1, 0, TENZZA_DTYPE_U32);
            RunInternalExprVm(prog, in_views, 2u, out_v, device_id);
            tmp_with_lengths.lengths = std::move(computed_lens);
        }

        // 1. Gather lengths with validity & sentinel handling -> invalid rows get length 0.
        DeviceBuffer dst_lengths(out_rows * sizeof(uint32_t), device_id);
        TenzzaColumnView src_len_v;
        std::memset(&src_len_v, 0, sizeof(src_len_v));
        src_len_v.d_data =
            src.lengths.Empty() ? tmp_with_lengths.lengths.Data() : src.lengths.Data();
        src_len_v.d_valid_bits = src.valid_bits.As<uint64_t>();
        src_len_v.row_count = src.row_count;
        src_len_v.dtype = TENZZA_DTYPE_U32;
        src_len_v.storage_kind = TENZZA_STORAGE_FLAT;
        src_len_v.has_nulls = src.has_nulls ? 1u : 0u;

        TenzzaColumnView dst_len_v;
        std::memset(&dst_len_v, 0, sizeof(dst_len_v));
        dst_len_v.d_data = dst_lengths.Data();
        dst_len_v.row_count = out_rows;
        dst_len_v.dtype = TENZZA_DTYPE_U32;
        dst_len_v.storage_kind = TENZZA_STORAGE_FLAT;
        CheckPrimStatus(api.gather(&src_len_v, d_row_ids, out_rows,
                                  allow_null_sentinel ? 1u : 0u, &dst_len_v, device_id),
                       "GatherColumn(VARCHAR):lengths");

        // 2. Prefix sum gathered lengths on GPU and read back only the final 4-byte total.
        DeviceBuffer d_prefix(out_rows * sizeof(uint32_t), device_id);
        TenzzaColumnView psum_in = dst_len_v;
        psum_in.d_valid_bits = nullptr;
        TenzzaColumnView psum_out;
        std::memset(&psum_out, 0, sizeof(psum_out));
        psum_out.d_data = d_prefix.Data();
        psum_out.row_count = out_rows;
        psum_out.dtype = TENZZA_DTYPE_U32;
        psum_out.storage_kind = TENZZA_STORAGE_FLAT;
        CheckPrimStatus(api.prefix_sum(&psum_in, nullptr, 0u, &psum_out, device_id),
                       "GatherColumn(VARCHAR):prefix_sum");

        uint32_t total_bytes = 0u;
        CheckPrimStatus(api.memcpy_d2h(&total_bytes, d_prefix.As<uint32_t>() + (out_rows - 1ULL),
                                      sizeof(uint32_t), device_id),
                       "GatherColumn(VARCHAR):total_bytes");

        // 3. Allocate exact output VARCHAR buffer and run GPU VARCHAR gather.
        DeviceColumn dst = AllocateDeviceColumn(src.logical_type, TENZZA_DTYPE_VARCHAR, out_rows,
                                                   total_bytes, true, device_id);
        dst.lengths = std::move(dst_lengths);
        TenzzaColumnView src_view = src_ptr->MakeView();
        if (src_view.d_lens == nullptr) {
            src_view.d_lens = tmp_with_lengths.lengths.As<uint32_t>();
        }
        TenzzaColumnView dst_view = dst.MakeMutableView();
        CheckPrimStatus(api.gather(&src_view, d_row_ids, out_rows, allow_null_sentinel ? 1u : 0u,
                                  &dst_view, device_id),
                       "GatherColumn(VARCHAR):gather");
        dst.row_count = dst_view.row_count;
        dst.byte_count = dst_view.byte_count;
        dst.has_nulls = (dst_view.has_nulls != 0u);
        return dst;
    }

    // Fixed-width types (1..16 bytes) directly via tenzza_prim_gather.
    DeviceColumn dst =
        AllocateDeviceColumn(src.logical_type, src.dtype, out_rows, 0ULL, true, device_id);
    const TenzzaColumnView src_view = src.MakeView();
    TenzzaColumnView dst_view = dst.MakeMutableView();
    CheckPrimStatus(api.gather(&src_view, d_row_ids, out_rows, allow_null_sentinel ? 1u : 0u,
                              &dst_view, device_id),
                   "GatherColumn:fixed");
    dst.row_count = dst_view.row_count;
    dst.has_nulls = (dst_view.has_nulls != 0u);
    return dst;
}

DeviceTable GatherTable(const DeviceTable &src, const int32_t *d_row_ids,
                              uint64_t out_rows, bool allow_null_sentinel, int32_t device_id) {
    DeviceTable dst;
    dst.row_count = out_rows;
    dst.device_id = device_id;
    dst.bindings = src.bindings;
    dst.columns.reserve(src.columns.size());
    for (size_t c = 0; c < src.columns.size(); ++c) {
        dst.columns.push_back(
            GatherColumn(src.columns[c], d_row_ids, out_rows, allow_null_sentinel, device_id));
    }
    return dst;
}

DeviceColumn ShareColumn(const DeviceColumn &src) {
    DeviceColumn dst;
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
    dst.host_source = src.host_source;
    dst.data = src.data.Share();
    dst.offsets = src.offsets.Share();
    dst.lengths = src.lengths.Share();
    dst.valid_bits = src.valid_bits.Share();
    dst.indexed_row_ids = src.indexed_row_ids.Share();
    dst.indexed_allow_null_sentinel = src.indexed_allow_null_sentinel;
    dst.dict_codes = src.dict_codes.Share();
    dst.borrowed_dict_codes = src.borrowed_dict_codes;
    dst.borrowed_valid_bits = src.borrowed_valid_bits;
    dst.dict_valid_bits = src.dict_valid_bits.Share();
    dst.dict_cardinality = src.dict_cardinality;
    dst.dict_is_canonical = src.dict_is_canonical;
    dst.dict_is_sorted_lex = src.dict_is_sorted_lex;
    dst.fixed_vec_dim = src.fixed_vec_dim;
    dst.fixed_vec_elem_dtype = src.fixed_vec_elem_dtype;
    dst.nested_schema_hash = src.nested_schema_hash;
    dst.native_nested_owner = src.native_nested_owner;
    dst.nested_children.reserve(src.nested_children.size());
    for (size_t i = 0u; i < src.nested_children.size(); ++i) {
        dst.nested_children.push_back(ShareColumn(src.nested_children[i]));
    }
    return dst;
}

DeviceTable ShareTable(const DeviceTable &src) {
    DeviceTable dst;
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
        dst.columns.push_back(ShareColumn(src.columns[c]));
    }
    return dst;
}

DeviceColumn CloneDeviceColumn(const DeviceColumn &src, int32_t device_id) {
    if (src.IsIndexedStoreRef()) {
        DeviceColumn dst;
        dst.logical_type = src.logical_type;
        dst.dtype = src.dtype;
        dst.row_count = src.row_count;
        dst.byte_count = 0ULL;
        dst.has_nulls = src.has_nulls;
        dst.device_id = device_id;
        dst.storage_kind = src.storage_kind;
        dst.ref_table_hash = src.ref_table_hash;
        dst.ref_table_rows = src.ref_table_rows;
        dst.ref_col_idx = src.ref_col_idx;
        dst.indexed_allow_null_sentinel = src.indexed_allow_null_sentinel;
        const uint64_t nbytes = src.row_count * sizeof(int32_t);
        dst.indexed_row_ids.Allocate(nbytes, device_id);
        const PrimitivesApiTable &api = RequirePrimitivesApi();
        if (src.device_id == device_id && api.compose_row_ids != nullptr) {
            CheckPrimStatus(api.compose_row_ids(
                               nullptr, src.ref_table_rows, src.indexed_row_ids.As<int32_t>(),
                               src.row_count, src.indexed_allow_null_sentinel ? 1u : 0u,
                               dst.indexed_row_ids.As<int32_t>(), device_id),
                           "CloneDeviceColumn(IndexedStoreRef)");
        } else if (nbytes > 0ULL) {
            std::vector<int32_t> host_ids(static_cast<size_t>(src.row_count));
            src.indexed_row_ids.CopyToHost(host_ids.data(), nbytes);
            dst.indexed_row_ids.CopyFromHost(host_ids.data(), nbytes);
        }
        return dst;
    }
    if (src.device_id == device_id || src.IsGpuColumnStoreRef()) {
        return ShareColumn(src);
    }
    if (src.row_count == 0ULL) {
        return AllocateDeviceColumn(src.logical_type, src.dtype, 0ULL, 0ULL, true, device_id);
    }
    DeviceBuffer arange = MakeArangeI32OnGpu(0LL, src.row_count, device_id);
    return GatherColumn(src, arange.As<int32_t>(), src.row_count, false, device_id);
}

DeviceTable CloneDeviceTable(const DeviceTable &src, int32_t device_id) {
    if (src.device_id == device_id) {
        return ShareTable(src);
    }
    if (src.has_filter_bitmask) {
        DeviceTable compacted = CompactFilteredTableOnGpu(src, src.device_id);
        return CloneDeviceTable(compacted, device_id);
    }
    if (src.row_count == 0ULL) {
        DeviceTable dst;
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
    DeviceBuffer arange = MakeArangeI32OnGpu(0LL, src.row_count, device_id);
    return GatherTable(src, arange.As<int32_t>(), src.row_count, false, device_id);
}

DeviceTable SliceTable(const DeviceTable &src, uint64_t offset, uint64_t count,
                             int32_t device_id) {
    auto make_empty = [&]() -> DeviceTable {
        DeviceTable empty;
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
        DeviceBuffer d_ids_storage;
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
            const PrimitivesApiTable &api = RequirePrimitivesApi();
            const uint64_t ids_cap =
                (src.has_filter_surviving_count && src.filter_surviving_count <= src.row_count)
                    ? std::max<uint64_t>(1ULL, src.filter_surviving_count)
                    : src.row_count;
            d_ids_storage.Allocate(ids_cap * sizeof(uint32_t), device_id);
            CheckPrimStatus(api.select_nonzero(nullptr, src.filter_bitmask.As<uint64_t>(),
                                              src.row_count, d_ids_storage.As<uint32_t>(),
                                              &surviving, device_id),
                           "SliceTable:select_nonzero");
            d_ids_ptr = d_ids_storage.As<int32_t>();
        }
        if (offset >= surviving) {
            return make_empty();
        }
        const uint64_t clamped = std::min<uint64_t>(count, surviving - offset);
        return GatherTable(src, d_ids_ptr + offset, clamped, false, device_id);
    }
    if (offset >= src.row_count) {
        return make_empty();
    }
    const uint64_t clamped = std::min<uint64_t>(count, src.row_count - offset);
    const PrimitivesApiTable &api = RequirePrimitivesApi();
    DeviceTable dst;
    dst.row_count = clamped;
    dst.device_id = device_id;
    dst.bindings = src.bindings;
    dst.columns.reserve(src.columns.size());
    DeviceBuffer arange;
    bool have_arange = false;
    for (size_t c = 0; c < src.columns.size(); ++c) {
        const DeviceColumn &scol = src.columns[c];
        if (scol.IsIndexedStoreRef() && scol.device_id == device_id &&
            api.compose_row_ids != nullptr) {
            DeviceColumn out;
            out.logical_type = scol.logical_type;
            out.dtype = scol.dtype;
            out.row_count = clamped;
            out.byte_count = 0ULL;
            out.has_nulls = scol.has_nulls;
            out.device_id = device_id;
            out.storage_kind = scol.storage_kind;
            out.ref_table_hash = scol.ref_table_hash;
            out.ref_table_rows = scol.ref_table_rows;
            out.ref_col_idx = scol.ref_col_idx;
            out.indexed_allow_null_sentinel = scol.indexed_allow_null_sentinel;
            out.indexed_row_ids.Allocate(clamped * sizeof(int32_t), device_id);
            CheckPrimStatus(api.compose_row_ids(
                               nullptr, scol.ref_table_rows,
                               scol.indexed_row_ids.As<int32_t>() + offset, clamped,
                               scol.indexed_allow_null_sentinel ? 1u : 0u,
                               out.indexed_row_ids.As<int32_t>(), device_id),
                           "SliceTable(IndexedStoreRef)");
            dst.columns.push_back(std::move(out));
            continue;
        }
        if (!have_arange) {
            arange = MakeArangeI32OnGpu(static_cast<int64_t>(offset), clamped, device_id);
            have_arange = true;
        }
        dst.columns.push_back(
            GatherColumn(scol, arange.As<int32_t>(), clamped, false, device_id));
    }
    return dst;
}

DeviceBuffer PackBoolColumnToBitmaskOnGpu(const DeviceColumn &bool_col, int32_t device_id) {
    if (bool_col.dtype != TENZZA_DTYPE_BOOL) {
        throw InternalException("PackBoolColumnToBitmaskOnGpu requires BOOL column");
    }
    if (bool_col.IsStoreRef()) {
        DeviceColumn flat = MaterializeStoreRefToFlatOnGpu(bool_col, device_id);
        return PackBoolColumnToBitmaskOnGpu(flat, device_id);
    }
    const uint64_t n = bool_col.row_count;
    const uint64_t words = BitmaskWordCount(n);
    DeviceBuffer out_bits(words * sizeof(uint64_t), device_id);
    if (n == 0ULL) {
        return out_bits;
    }

    if (bool_col.data.Empty()) {
        out_bits.Memset(0, words * sizeof(uint64_t));
        return out_bits;
    }

    const PrimitivesApiTable &api = RequirePrimitivesApi();
    if (api.pack_bool_to_bitmask != nullptr) {
        const uint64_t *vbits =
            bool_col.has_nulls ? bool_col.valid_bits.As<uint64_t>() : nullptr;
        CheckPrimStatus(api.pack_bool_to_bitmask(bool_col.data.As<uint8_t>(), vbits, nullptr, n,
                                                out_bits.As<uint64_t>(), 0u, device_id),
                       "PackBoolColumnToBitmaskOnGpu:pack_bool_to_bitmask");
        return out_bits;
    }

    // Legacy fallback if native library lacks `tenzza_prim_pack_bool_to_bitmask`.
    out_bits.Memset(0, words * sizeof(uint64_t));
    DeviceBuffer tmp_u8;
    void *scratch_data = nullptr;
    if (bool_col.data.IsUnique()) {
        scratch_data = bool_col.data.Data();
    } else {
        tmp_u8.Allocate(n, device_id);
        scratch_data = tmp_u8.Data();
    }

    TenzzaColumnView lhs_v;
    std::memset(&lhs_v, 0, sizeof(lhs_v));
    lhs_v.d_data = bool_col.data.Data();
    lhs_v.d_valid_bits = bool_col.has_nulls ? bool_col.valid_bits.As<uint64_t>() : nullptr;
    lhs_v.row_count = n;
    lhs_v.dtype = TENZZA_DTYPE_U8;
    lhs_v.storage_kind = TENZZA_STORAGE_FLAT;
    lhs_v.has_nulls = bool_col.has_nulls ? 1u : 0u;

    TenzzaColumnView rhs_v;
    std::memset(&rhs_v, 0, sizeof(rhs_v));
    rhs_v.d_data = bool_col.data.Data();
    rhs_v.d_valid_bits = out_bits.As<uint64_t>();
    rhs_v.row_count = n;
    rhs_v.dtype = TENZZA_DTYPE_U8;
    rhs_v.storage_kind = TENZZA_STORAGE_FLAT;
    rhs_v.has_nulls = 1u;

    TenzzaColumnView dst_v;
    std::memset(&dst_v, 0, sizeof(dst_v));
    dst_v.d_data = scratch_data;
    dst_v.d_valid_bits = out_bits.As<uint64_t>();
    dst_v.row_count = n;
    dst_v.dtype = TENZZA_DTYPE_U8;
    dst_v.storage_kind = TENZZA_STORAGE_FLAT;
    dst_v.has_nulls = 1u;

    CheckPrimStatus(api.elementwise_where(TENZZA_EW_WHERE, bool_col.data.As<uint8_t>(), &lhs_v,
                                         &rhs_v, 0LL, 0LL, &dst_v, device_id),
                   "PackBoolColumnToBitmaskOnGpu:WHERE");
    return out_bits;
}

DeviceBuffer IntersectBitmasksOnGpu(const DeviceBuffer &lhs, const DeviceBuffer &rhs,
                                       uint64_t row_count, int32_t device_id) {
    const uint64_t words = BitmaskWordCount(row_count);
    DeviceBuffer out_bits(words * sizeof(uint64_t), device_id);
    if (row_count == 0ULL) {
        return out_bits;
    }
    TenzzaColumnView va;
    std::memset(&va, 0, sizeof(va));
    va.d_valid_bits = lhs.As<uint64_t>();
    va.row_count = row_count;
    va.dtype = TENZZA_DTYPE_U8;
    va.storage_kind = TENZZA_STORAGE_FLAT;
    va.has_nulls = 1u;

    TenzzaColumnView vb;
    std::memset(&vb, 0, sizeof(vb));
    vb.d_valid_bits = rhs.As<uint64_t>();
    vb.row_count = row_count;
    vb.dtype = TENZZA_DTYPE_U8;
    vb.storage_kind = TENZZA_STORAGE_FLAT;
    vb.has_nulls = 1u;

    TenzzaColumnView vdst;
    std::memset(&vdst, 0, sizeof(vdst));
    vdst.d_valid_bits = out_bits.As<uint64_t>();
    vdst.row_count = row_count;
    vdst.dtype = TENZZA_DTYPE_U8;
    vdst.storage_kind = TENZZA_STORAGE_FLAT;
    vdst.has_nulls = 1u;

    const PrimitivesApiTable &api = RequirePrimitivesApi();
    CheckPrimStatus(api.elementwise_where(TENZZA_EW_VALIDITY_AND, nullptr, &va, &vb, 0LL, 0LL,
                                         &vdst, device_id),
                   "IntersectBitmasksOnGpu:VALIDITY_AND");
    return out_bits;
}

DeviceTable CompactFilteredTableOnGpu(const DeviceTable &src, int32_t device_id) {
    if (!src.has_filter_bitmask) {
        return ShareTable(src);
    }
    if (src.row_count == 0ULL ||
        (src.has_filter_surviving_count && src.filter_surviving_count == 0ULL)) {
        DeviceTable empty;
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
            DeviceTable res = ShareTable(src);
            res.has_filter_bitmask = false;
            res.filter_bitmask.Reset();
            res.has_filter_surviving_count = false;
            res.filter_surviving_count = 0ULL;
            res.filter_surviving_row_ids.Reset();
            return res;
        }
        return GatherTable(src, src.filter_surviving_row_ids.As<int32_t>(),
                              src.filter_surviving_count, false, device_id);
    }
    const PrimitivesApiTable &api = RequirePrimitivesApi();
    const uint64_t ids_cap =
        (src.has_filter_surviving_count && src.filter_surviving_count <= src.row_count)
            ? std::max<uint64_t>(1ULL, src.filter_surviving_count)
            : src.row_count;
    DeviceBuffer d_ids(ids_cap * sizeof(uint32_t), device_id);
    uint64_t surviving = 0ULL;
    CheckPrimStatus(api.select_nonzero(nullptr, src.filter_bitmask.As<uint64_t>(), src.row_count,
                                      d_ids.As<uint32_t>(), &surviving, device_id),
                   "CompactFilteredTableOnGpu:select_nonzero");
    if (surviving == src.row_count) {
        DeviceTable res = ShareTable(src);
        res.has_filter_bitmask = false;
        res.filter_bitmask.Reset();
        res.has_filter_surviving_count = false;
        res.filter_surviving_count = 0ULL;
        res.filter_surviving_row_ids.Reset();
        return res;
    }
    return GatherTable(src, d_ids.As<int32_t>(), surviving, false, device_id);
}

void EnsureCompactedOnGpu(DeviceTable &tbl, int32_t device_id) {
    if (tbl.has_filter_bitmask) {
        tbl = CompactFilteredTableOnGpu(tbl, device_id);
    }
}

bool TryCompressStringColumnOnGpu(const DeviceColumn &src, const LogicalType &target_type,
                                  TenzzaDType target_dtype, int32_t device_id,
                                  DeviceColumn &dst_out) {
    if (src.dtype != TENZZA_DTYPE_VARCHAR) {
        return false;
    }
    if (target_dtype != TENZZA_DTYPE_U8 && target_dtype != TENZZA_DTYPE_U16 &&
        target_dtype != TENZZA_DTYPE_U32 && target_dtype != TENZZA_DTYPE_U64) {
        return false;
    }
    if (src.row_count == 0ULL) {
        dst_out = AllocateDeviceColumn(target_type, target_dtype, 0ULL, 0ULL, true, device_id);
        return true;
    }
    TenzzaPrimCompressStringFn compress_fn = nullptr;
    TenzzaPrimScatterBoolFn scatter_fn = nullptr;
    ResolveExtendedPrimitives(compress_fn, scatter_fn);
    (void)scatter_fn;
    if (compress_fn == nullptr) {
        return false;
    }

    if (src.IsIndexedStoreRef() || src.IsTransientDict()) {
        DeviceColumn flat = MaterializeStoreRefToFlatOnGpu(src, device_id);
        return TryCompressStringColumnOnGpu(flat, target_type, target_dtype, device_id, dst_out);
    }
    DeviceColumn dst =
        AllocateDeviceColumn(target_type, target_dtype, src.row_count, 0ULL, true, device_id);
    const TenzzaColumnView src_view = src.MakeView();
    TenzzaColumnView dst_view = dst.MakeMutableView();
    const int32_t rc = compress_fn(&src_view, &dst_view, device_id);
    if (rc == TENZZA_PRIM_ERR_OVERFLOW || rc == TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE) {
        return false;
    }
    CheckPrimStatus(rc, "TryCompressStringColumnOnGpu");
    dst.row_count = dst_view.row_count;
    dst.has_nulls = (dst_view.has_nulls != 0u);
    dst_out = std::move(dst);
    return true;
}

bool TryScatterBoolMaskOnGpu(const DeviceColumn &src_bool, const uint32_t *d_row_ids,
                             uint64_t src_count, uint64_t dst_rows, int32_t device_id,
                             DeviceColumn &dst_out) {
    if (src_bool.dtype != TENZZA_DTYPE_BOOL) {
        return false;
    }
    if (src_bool.IsStoreRef()) {
        DeviceColumn flat = MaterializeStoreRefToFlatOnGpu(src_bool, device_id);
        return TryScatterBoolMaskOnGpu(flat, d_row_ids, src_count, dst_rows, device_id, dst_out);
    }
    if (dst_rows == 0ULL) {
        if (src_count > 0ULL) {
            return false;
        }
        dst_out = AllocateDeviceColumn(LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL, 0ULL, 0ULL, true,
                                       device_id);
        return true;
    }
    TenzzaPrimCompressStringFn compress_fn = nullptr;
    TenzzaPrimScatterBoolFn scatter_fn = nullptr;
    ResolveExtendedPrimitives(compress_fn, scatter_fn);
    (void)compress_fn;
    if (scatter_fn == nullptr) {
        return false;
    }

    DeviceColumn dst =
        AllocateDeviceColumn(LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL, dst_rows, 0ULL, true, device_id);
    const TenzzaColumnView src_view = src_bool.MakeView();
    TenzzaColumnView dst_view = dst.MakeMutableView();
    const int32_t rc =
        scatter_fn(&src_view, d_row_ids, src_count, dst_rows, &dst_view, device_id);
    CheckPrimStatus(rc, "TryScatterBoolMaskOnGpu");
    dst.row_count = dst_view.row_count;
    dst.has_nulls = (dst_view.has_nulls != 0u);
    dst_out = std::move(dst);
    return true;
}

bool TryEvalVNativeEmptyPredToBitmaskOnGpu(const DeviceColumn &col, bool want_non_empty,
                                           int32_t device_id, DeviceBuffer &bitmask_out) {
    if (col.dtype != TENZZA_DTYPE_VARCHAR || !col.IsDirectStoreRef() ||
        col.storage_kind != TENZZA_STORAGE_VARCHAR_NATIVE_REF) {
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
        (api.string_eval_compressed_capture == nullptr && api.string_eval_compressed == nullptr)) {
        return false;
    }
    if (col.row_count == 0ULL) {
        bitmask_out.Reset();
        return true;
    }

    const uint64_t words = BitmaskWordCount(col.row_count);
    DeviceBuffer bits(words * sizeof(uint64_t), device_id);

    TenzzaLikePatternDesc pat;
    std::memset(&pat, 0, sizeof(pat));
    pat.total_pattern_bytes = 0u;
    pat.num_segments = 1u;
    pat.collation_is_non_binary = 0u;

    const TenzzaColumnView src_view = col.MakeView();
    TenzzaColumnView dst_view;
    std::memset(&dst_view, 0, sizeof(dst_view));
    dst_view.d_data = nullptr; // Activates S1 Mode A direct bitmask output (zero BOOL alloc).
    dst_view.d_valid_bits = bits.As<uint64_t>();
    dst_view.row_count = col.row_count;
    dst_view.dtype = TENZZA_DTYPE_BOOL;
    dst_view.storage_kind = TENZZA_STORAGE_FLAT;
    dst_view.has_nulls = 0u;

    const int32_t op_kind =
        want_non_empty ? static_cast<int32_t>(TENZZA_STR_OP_NEQ)
                       : static_cast<int32_t>(TENZZA_STR_OP_EQ);
    const int32_t rc = (api.string_eval_compressed_capture != nullptr)
                           ? api.string_eval_compressed_capture(&src_view, op_kind, &pat, nullptr,
                                                           nullptr, &dst_view, device_id)
                           : api.string_eval_compressed(&src_view, op_kind, &pat, nullptr,
                                                        &dst_view, device_id);
    if (rc == TENZZA_STRING_ERR_NON_BINARY_COLLATION) {
        MapStringEngineStatusToDuckDBException(rc, "TryEvalVNativeEmptyPredToBitmaskOnGpu");
    }
    if (rc != TENZZA_STRING_OK) {
        return false;
    }
    bitmask_out = std::move(bits);
    return true;
}

} // namespace tenzza
} // namespace duckdb

#include "executor/wide_base.hpp"
