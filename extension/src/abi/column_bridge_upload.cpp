// SPDX-License-Identifier: Apache-2.0
// Native GPU VRAM column bridge: DeviceBuffer, DeviceColumn, DeviceTable, allocation,
// constants, DuckDB -> GPU upload, zero-copy store refs & shares, and wide base loader.
// Strict -std=c++11; SC-12 invariant: zero dependencies on executor headers.

#include "abi/column_bridge.hpp"
#include "abi/column_bridge_internal.hpp"
#include "abi/nested_column_bridge.hpp"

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

#include <algorithm>
#include <atomic>
#include <cstring>
#include <limits>

namespace duckdb {
namespace tenzza {

namespace {

uint64_t TailMaskForRows(uint64_t row_count) {
    const uint64_t rem = row_count & 63ULL;
    if (rem == 0ULL) {
        return ~0ULL;
    }
    return (1ULL << rem) - 1ULL;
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
    other.deferred_source.reset();
    other.deferred_col_idx = 0u;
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
      deferred_source(), deferred_col_idx(0u),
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
      deferred_source(std::move(other.deferred_source)), deferred_col_idx(other.deferred_col_idx),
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
        deferred_source = std::move(other.deferred_source);
        deferred_col_idx = other.deferred_col_idx;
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
    if (IsDeferredLineage()) {
        throw InternalException("MakeViewAllowIndexed called on unmaterialized DeferredLineage");
    }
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
      filter_surviving_row_ids(std::move(other.filter_surviving_row_ids)),
      lineage(std::move(other.lineage)) {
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
        lineage = std::move(other.lineage);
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

shared_ptr<ColumnDataCollection> ProjectHostCollectionByMap(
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

// ============================================================================
// Resident GpuColumnStore Refs & Zero-Copy Share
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
    dst.deferred_source = src.deferred_source;
    dst.deferred_col_idx = src.deferred_col_idx;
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
    dst.lineage = src.lineage;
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

} // namespace tenzza
} // namespace duckdb

#include "abi/wide_base.hpp"
