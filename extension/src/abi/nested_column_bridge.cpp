// SPDX-License-Identifier: Apache-2.0
// M2 Unified IR Column Bridge implementation:
//   - Native Arrow-style NESTED_{LIST,STRUCT,MAP} & FIXED_VECTOR H2D / D2H / Gather / SortKey
//   - TransientDict (VARCHAR_DICT_TRANSIENT) Gather / Canonicalize / Flat Materialization
// Strict -std=c++11.

#include "abi/nested_column_bridge.hpp"

#include "abi/primitives_loader.hpp"
#include "planner/column_type.hpp"
#include "planner/expr_program_lowerer.hpp"
#include "planner/scalar_value.hpp"
#include "tenzza_expr_api.h"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/types/selection_vector.hpp"
#include "duckdb/common/types/string_type.hpp"
#include "duckdb/common/types/vector.hpp"
#include "duckdb/common/vector_operations/vector_operations.hpp"
#include "duckdb/function/create_sort_key.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace {

const PrimitivesApiTable &RequirePrimApi() {
    const PrimitivesApiTable &api = GetPrimitivesApi();
    if (!api.HasCorePrimitives()) {
        throw NotImplementedException(
            "Native GPU primitives library (libtenzza_engine.so) is unavailable");
    }
    return api;
}

void HashMix64(uint64_t &h, uint64_t v) {
    h ^= v;
    h *= 1099511628211ULL;
}

void HashTypeRecursive(const LogicalType &type, uint64_t &h) {
    HashMix64(h, static_cast<uint64_t>(type.id()));
    switch (type.id()) {
    case LogicalTypeId::DECIMAL:
        HashMix64(h, static_cast<uint64_t>(DecimalType::GetWidth(type)));
        HashMix64(h, static_cast<uint64_t>(DecimalType::GetScale(type)));
        break;
    case LogicalTypeId::LIST:
        HashTypeRecursive(ListType::GetChildType(type), h);
        break;
    case LogicalTypeId::MAP:
        HashTypeRecursive(MapType::KeyType(type), h);
        HashTypeRecursive(MapType::ValueType(type), h);
        break;
    case LogicalTypeId::ARRAY:
        HashMix64(h, static_cast<uint64_t>(ArrayType::GetSize(type)));
        HashTypeRecursive(ArrayType::GetChildType(type), h);
        break;
    case LogicalTypeId::STRUCT: {
        const auto &fields = StructType::GetChildTypes(type);
        HashMix64(h, static_cast<uint64_t>(fields.size()));
        for (size_t i = 0u; i < fields.size(); ++i) {
            HashTypeRecursive(fields[i].second, h);
        }
        break;
    }
    default:
        break;
    }
}

OrderModifiers CanonicalNestedSortOrder() {
    return OrderModifiers(OrderType::ASCENDING, OrderByNullType::NULLS_LAST);
}

void AppendBit(std::vector<uint64_t> &bits, uint64_t row_idx, bool is_valid) {
    const size_t w = static_cast<size_t>(row_idx >> 6u);
    if (w >= bits.size()) {
        bits.resize(w + 1u, 0ULL);
    }
    if (is_valid) {
        bits[w] |= (1ULL << (row_idx & 63ULL));
    }
}

bool ReadSlabRowValid(const HostColumnSlab &slab, uint64_t local_idx) {
    if (!slab.check_valid) {
        return true;
    }
    const uint64_t global_r = slab.slab_base_row + local_idx;
    const uint64_t w = (global_r >> 6u) - slab.first_valid_word;
    if (static_cast<size_t>(w) >= slab.valid_bits.size()) {
        return false;
    }
    return ((slab.valid_bits[static_cast<size_t>(w)] >> (global_r & 63ULL)) & 1ULL) != 0ULL;
}

// Recursive host staging builder turning arbitrary DuckDB nested/array/scalar vector
// streams into compacted Arrow-style GPU DeviceColumns (exact IEEE-754 bit preservation).
struct NestedUploadBuilder {
    LogicalType logical_type;
    ColumnTypeInfo type_info;
    uint64_t row_count;
    bool has_nulls;
    std::vector<uint64_t> valid_bits;

    // Fixed scalar staging
    std::vector<uint8_t> fixed_bytes;
    // VARCHAR / BLOB staging
    std::vector<uint32_t> str_offs;
    std::vector<uint32_t> str_lens;
    std::vector<uint8_t> str_chars;
    // LIST / MAP offsets staging
    std::vector<uint32_t> list_offs;
    uint32_t list_cursor;
    // Recursive children
    std::vector<std::unique_ptr<NestedUploadBuilder>> children;

    explicit NestedUploadBuilder(const LogicalType &lt)
        : logical_type(lt),
          type_info(ResolveColumnType(lt)),
          row_count(0ULL),
          has_nulls(false),
          list_cursor(0u) {
        if (!type_info.Supported()) {
            throw NotImplementedException("Unsupported nested element type for GPU upload: " +
                                          lt.ToString());
        }
        switch (lt.id()) {
        case LogicalTypeId::LIST:
            children.push_back(std::unique_ptr<NestedUploadBuilder>(
                new NestedUploadBuilder(ListType::GetChildType(lt))));
            break;
        case LogicalTypeId::MAP:
            children.push_back(std::unique_ptr<NestedUploadBuilder>(
                new NestedUploadBuilder(MapType::KeyType(lt))));
            children.push_back(std::unique_ptr<NestedUploadBuilder>(
                new NestedUploadBuilder(MapType::ValueType(lt))));
            break;
        case LogicalTypeId::STRUCT: {
            const auto &fields = StructType::GetChildTypes(lt);
            children.reserve(fields.size());
            for (size_t f = 0u; f < fields.size(); ++f) {
                children.push_back(std::unique_ptr<NestedUploadBuilder>(
                    new NestedUploadBuilder(fields[f].second)));
            }
            break;
        }
        case LogicalTypeId::ARRAY:
            children.push_back(std::unique_ptr<NestedUploadBuilder>(
                new NestedUploadBuilder(ArrayType::GetChildType(lt))));
            break;
        default:
            break;
        }
    }

    void AppendVector(Vector &vec, uint64_t count) {
        if (count == 0ULL) {
            return;
        }
        if (logical_type.id() == LogicalTypeId::SQLNULL) {
            has_nulls = true;
            row_count += count;
            valid_bits.resize(static_cast<size_t>(BitmaskWordCount(row_count)), 0ULL);
            return;
        }

        if (!logical_type.IsNested()) {
            UnifiedVectorFormat vdata;
            vec.ToUnifiedFormat(static_cast<idx_t>(count), vdata);

            if (type_info.dtype == TENZZA_DTYPE_VARCHAR) {
                const string_t *src = UnifiedVectorFormat::GetData<string_t>(vdata);
                for (uint64_t i = 0ULL; i < count; ++i) {
                    const idx_t s = vdata.sel->get_index(static_cast<idx_t>(i));
                    const uint64_t r = row_count + i;
                    const uint32_t cur_off = static_cast<uint32_t>(str_chars.size());
                    str_offs.push_back(cur_off);
                    if (vdata.validity.RowIsValid(s)) {
                        const uint32_t len = static_cast<uint32_t>(src[s].GetSize());
                        if (str_chars.size() + len >
                            static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
                            throw OutOfRangeException("VARCHAR nested child exceeds 4 GiB limit");
                        }
                        if (len > 0u) {
                            const uint8_t *raw = reinterpret_cast<const uint8_t *>(src[s].GetData());
                            str_chars.insert(str_chars.end(), raw, raw + len);
                        }
                        str_lens.push_back(len);
                        AppendBit(valid_bits, r, true);
                    } else {
                        str_lens.push_back(0u);
                        AppendBit(valid_bits, r, false);
                        has_nulls = true;
                    }
                }
                row_count += count;
                return;
            }

            const size_t width = static_cast<size_t>(DTypeElementBytes(type_info.dtype));
            const size_t src_width = GetTypeIdSize(logical_type.InternalType());
            const bool widen =
                (type_info.encoding == ColumnValueEncoding::DECIMAL) && (src_width < width);
            const uint8_t *src = static_cast<const uint8_t *>(vdata.data);
            const size_t base_byte = fixed_bytes.size();
            fixed_bytes.resize(base_byte + static_cast<size_t>(count) * width, 0u);

            for (uint64_t i = 0ULL; i < count; ++i) {
                const idx_t idx = vdata.sel->get_index(static_cast<idx_t>(i));
                const uint64_t r = row_count + i;
                if (!vdata.validity.RowIsValid(idx)) {
                    AppendBit(valid_bits, r, false);
                    has_nulls = true;
                    continue;
                }
                AppendBit(valid_bits, r, true);
                uint8_t *dst = fixed_bytes.data() + base_byte + static_cast<size_t>(i) * width;
                if (widen) {
                    const int64_t val =
                        (src_width == 2u)
                            ? static_cast<int64_t>(UnifiedVectorFormat::GetData<int16_t>(vdata)[idx])
                            : static_cast<int64_t>(UnifiedVectorFormat::GetData<int32_t>(vdata)[idx]);
                    std::memcpy(dst, &val, sizeof(val));
                } else if (type_info.encoding == ColumnValueEncoding::BIASED_U128) {
                    const TenzzaI128 bits =
                        PackUnsigned128(UnifiedVectorFormat::GetData<uhugeint_t>(vdata)[idx]);
                    std::memcpy(dst, &bits, sizeof(bits));
                } else if (type_info.encoding == ColumnValueEncoding::INTERVAL_FIELDS) {
                    const TenzzaI128 bits =
                        PackTenzzaInterval(UnifiedVectorFormat::GetData<interval_t>(vdata)[idx]);
                    std::memcpy(dst, &bits, sizeof(bits));
                } else {
                    std::memcpy(dst, src + static_cast<size_t>(idx) * width, width);
                }
            }
            row_count += count;
            return;
        }

        // Normalize non-flat nested vectors cleanly via VectorOperations::Copy in STANDARD_VECTOR_SIZE batches.
        if (vec.GetVectorType() != VectorType::FLAT_VECTOR) {
            const uint64_t batch_cap = static_cast<uint64_t>(STANDARD_VECTOR_SIZE);
            for (uint64_t off = 0ULL; off < count; off += batch_cap) {
                const uint64_t n = std::min<uint64_t>(batch_cap, count - off);
                Vector flat_copy(logical_type, static_cast<idx_t>(n));
                VectorOperations::Copy(vec, flat_copy, static_cast<idx_t>(off + n),
                                       static_cast<idx_t>(off), 0);
                AppendVector(flat_copy, n);
            }
            return;
        }

        const ValidityMask &vmask = FlatVector::Validity(vec);
        if (logical_type.id() == LogicalTypeId::LIST || logical_type.id() == LogicalTypeId::MAP) {
            const list_entry_t *entries = FlatVector::GetData<list_entry_t>(vec);
            std::vector<idx_t> child_indices;
            for (uint64_t i = 0ULL; i < count; ++i) {
                const uint64_t r = row_count + i;
                list_offs.push_back(list_cursor);
                if (!vmask.RowIsValid(static_cast<idx_t>(i))) {
                    AppendBit(valid_bits, r, false);
                    has_nulls = true;
                    continue;
                }
                AppendBit(valid_bits, r, true);
                const uint64_t len = static_cast<uint64_t>(entries[i].length);
                const uint64_t off = static_cast<uint64_t>(entries[i].offset);
                if (static_cast<uint64_t>(list_cursor) + len >
                    static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
                    throw OutOfRangeException("Nested LIST/MAP exceeds 32-bit Arrow offset limit");
                }
                for (uint64_t e = 0ULL; e < len; ++e) {
                    child_indices.push_back(static_cast<idx_t>(off + e));
                }
                list_cursor += static_cast<uint32_t>(len);
            }
            row_count += count;

            const size_t total_elems = child_indices.size();
            const size_t batch_cap = static_cast<size_t>(STANDARD_VECTOR_SIZE);
            for (size_t base = 0u; base < total_elems; base += batch_cap) {
                const size_t n = std::min<size_t>(batch_cap, total_elems - base);
                SelectionVector sel(static_cast<idx_t>(n));
                for (size_t j = 0u; j < n; ++j) {
                    sel.set_index(static_cast<idx_t>(j), static_cast<sel_t>(child_indices[base + j]));
                }
                if (logical_type.id() == LogicalTypeId::LIST) {
                    Vector batch_child(ListType::GetChildType(logical_type), static_cast<idx_t>(n));
                    VectorOperations::Copy(ListVector::GetEntry(vec), batch_child, sel,
                                           static_cast<idx_t>(n), 0, 0);
                    children[0]->AppendVector(batch_child, static_cast<uint64_t>(n));
                } else {
                    Vector batch_keys(MapType::KeyType(logical_type), static_cast<idx_t>(n));
                    Vector batch_vals(MapType::ValueType(logical_type), static_cast<idx_t>(n));
                    VectorOperations::Copy(MapVector::GetKeys(vec), batch_keys, sel,
                                           static_cast<idx_t>(n), 0, 0);
                    VectorOperations::Copy(MapVector::GetValues(vec), batch_vals, sel,
                                           static_cast<idx_t>(n), 0, 0);
                    children[0]->AppendVector(batch_keys, static_cast<uint64_t>(n));
                    children[1]->AppendVector(batch_vals, static_cast<uint64_t>(n));
                }
            }
            return;
        }

        if (logical_type.id() == LogicalTypeId::STRUCT) {
            for (uint64_t i = 0ULL; i < count; ++i) {
                const bool valid = vmask.RowIsValid(static_cast<idx_t>(i));
                AppendBit(valid_bits, row_count + i, valid);
                if (!valid) {
                    has_nulls = true;
                }
            }
            row_count += count;
            auto &entries = StructVector::GetEntries(vec);
            for (size_t f = 0u; f < entries.size() && f < children.size(); ++f) {
                children[f]->AppendVector(*entries[f], count);
            }
            return;
        }

        if (logical_type.id() == LogicalTypeId::ARRAY) {
            const uint32_t dim = static_cast<uint32_t>(ArrayType::GetSize(logical_type));
            for (uint64_t i = 0ULL; i < count; ++i) {
                const bool valid = vmask.RowIsValid(static_cast<idx_t>(i));
                AppendBit(valid_bits, row_count + i, valid);
                if (!valid) {
                    has_nulls = true;
                }
            }
            row_count += count;
            Vector &elem_vec = ArrayVector::GetEntry(vec);
            const uint64_t total_elems = count * static_cast<uint64_t>(dim);
            const uint64_t batch_cap = static_cast<uint64_t>(STANDARD_VECTOR_SIZE);
            for (uint64_t base = 0ULL; base < total_elems; base += batch_cap) {
                const uint64_t n = std::min<uint64_t>(batch_cap, total_elems - base);
                SelectionVector sel(static_cast<idx_t>(n));
                for (uint64_t j = 0ULL; j < n; ++j) {
                    sel.set_index(static_cast<idx_t>(j), static_cast<sel_t>(base + j));
                }
                Vector batch_elem(ArrayType::GetChildType(logical_type), static_cast<idx_t>(n));
                VectorOperations::Copy(elem_vec, batch_elem, sel, static_cast<idx_t>(n), 0, 0);
                children[0]->AppendVector(batch_elem, n);
            }
            return;
        }
    }

    DeviceColumn Finalize(int32_t device_id) {
        if (!logical_type.IsNested()) {
            if (row_count == 0ULL) {
                return AllocateDeviceColumn(logical_type, type_info.dtype, 0ULL, 0ULL, true,
                                            device_id);
            }
            if (logical_type.id() == LogicalTypeId::SQLNULL) {
                return MakeAllNullColumnOnGpu(logical_type, row_count, device_id);
            }
            const uint64_t words = BitmaskWordCount(row_count);
            valid_bits.resize(static_cast<size_t>(words), 0ULL);
            if (type_info.dtype == TENZZA_DTYPE_VARCHAR) {
                str_offs.push_back(static_cast<uint32_t>(str_chars.size()));
                DeviceColumn col = AllocateDeviceColumn(logical_type, TENZZA_DTYPE_VARCHAR,
                                                        row_count, str_chars.size(), has_nulls,
                                                        device_id);
                if (!str_chars.empty()) {
                    col.data.CopyFromHost(str_chars.data(), str_chars.size());
                }
                col.offsets.CopyFromHost(str_offs.data(), (row_count + 1ULL) * sizeof(uint32_t));
                col.lengths.CopyFromHost(str_lens.data(), row_count * sizeof(uint32_t));
                if (has_nulls) {
                    col.valid_bits.CopyFromHost(valid_bits.data(), words * sizeof(uint64_t));
                }
                col.byte_count = str_chars.size();
                col.has_nulls = has_nulls;
                return col;
            }
            const uint64_t elem_sz = DTypeElementBytes(type_info.dtype);
            DeviceColumn col = AllocateDeviceColumn(logical_type, type_info.dtype, row_count, 0ULL,
                                                    has_nulls, device_id);
            if (!fixed_bytes.empty()) {
                col.data.CopyFromHost(fixed_bytes.data(), row_count * elem_sz);
            }
            if (has_nulls) {
                col.valid_bits.CopyFromHost(valid_bits.data(), words * sizeof(uint64_t));
            }
            col.has_nulls = has_nulls;
            return col;
        }

        DeviceColumn col;
        col.logical_type = logical_type;
        col.dtype = type_info.dtype;
        col.row_count = row_count;
        col.has_nulls = has_nulls;
        col.device_id = device_id;
        col.nested_schema_hash = ComputeNestedSchemaHash(logical_type);

        if (has_nulls && row_count > 0ULL) {
            const uint64_t words = BitmaskWordCount(row_count);
            valid_bits.resize(static_cast<size_t>(words), 0ULL);
            col.valid_bits.Allocate(words * sizeof(uint64_t), device_id);
            col.valid_bits.CopyFromHost(valid_bits.data(), words * sizeof(uint64_t));
        }

        if (logical_type.id() == LogicalTypeId::LIST || logical_type.id() == LogicalTypeId::MAP) {
            col.storage_kind = (logical_type.id() == LogicalTypeId::LIST)
                                   ? TENZZA_STORAGE_NESTED_LIST
                                   : TENZZA_STORAGE_NESTED_MAP;
            list_offs.push_back(list_cursor);
            col.offsets.Allocate((row_count + 1ULL) * sizeof(uint32_t), device_id);
            col.offsets.CopyFromHost(list_offs.data(), (row_count + 1ULL) * sizeof(uint32_t));
            col.nested_children.reserve(children.size());
            for (size_t c = 0u; c < children.size(); ++c) {
                col.nested_children.push_back(children[c]->Finalize(device_id));
            }
            return col;
        }

        if (logical_type.id() == LogicalTypeId::STRUCT) {
            col.storage_kind = TENZZA_STORAGE_NESTED_STRUCT;
            col.nested_children.reserve(children.size());
            for (size_t f = 0u; f < children.size(); ++f) {
                col.nested_children.push_back(children[f]->Finalize(device_id));
            }
            return col;
        }

        if (logical_type.id() == LogicalTypeId::ARRAY) {
            const uint32_t dim = static_cast<uint32_t>(ArrayType::GetSize(logical_type));
            DeviceColumn child_col = children[0]->Finalize(device_id);
            if (type_info.dtype == TENZZA_DTYPE_FIXED_VECTOR) {
                col.storage_kind = TENZZA_STORAGE_FIXED_VECTOR;
                col.fixed_vec_dim = dim;
                col.fixed_vec_elem_dtype = child_col.dtype;
                col.data = std::move(child_col.data);
                if (child_col.has_nulls && !child_col.valid_bits.Empty()) {
                    // Retain element-level validity bitmask in optional nested_children[0].
                    DeviceColumn elem_val_holder;
                    elem_val_holder.logical_type = child_col.logical_type;
                    elem_val_holder.dtype = child_col.dtype;
                    elem_val_holder.row_count = child_col.row_count;
                    elem_val_holder.has_nulls = true;
                    elem_val_holder.device_id = device_id;
                    elem_val_holder.storage_kind = TENZZA_STORAGE_FLAT;
                    elem_val_holder.valid_bits = std::move(child_col.valid_bits);
                    col.nested_children.push_back(std::move(elem_val_holder));
                }
            } else {
                col.storage_kind = TENZZA_STORAGE_NESTED_LIST;
                std::vector<uint32_t> stride_offs(static_cast<size_t>(row_count + 1ULL), 0u);
                for (uint64_t i = 0ULL; i <= row_count; ++i) {
                    stride_offs[static_cast<size_t>(i)] = static_cast<uint32_t>(i * dim);
                }
                col.offsets.Allocate((row_count + 1ULL) * sizeof(uint32_t), device_id);
                col.offsets.CopyFromHost(stride_offs.data(), (row_count + 1ULL) * sizeof(uint32_t));
                col.nested_children.push_back(std::move(child_col));
            }
            return col;
        }

        throw InternalException("Unexpected nested type in NestedUploadBuilder::Finalize");
    }
};

struct NativeNestedViewOwner {
    TenzzaColumnView raw_view;
    int32_t device_id;
    decltype(&tenzza_prim_free_nested_column) free_fn;

    NativeNestedViewOwner(const TenzzaColumnView &v, int32_t dev,
                          decltype(&tenzza_prim_free_nested_column) fn)
        : raw_view(v), device_id(dev), free_fn(fn) {}

    ~NativeNestedViewOwner() {
        if (free_fn != nullptr) {
            free_fn(&raw_view, device_id);
        }
    }
};

DeviceColumn BorrowNestedViewTree(const TenzzaColumnView &v, const LogicalType &logical_type,
                                  int32_t device_id, const std::shared_ptr<void> &owner) {
    DeviceColumn col;
    col.logical_type = logical_type;
    col.dtype = static_cast<TenzzaDType>(v.dtype);
    col.row_count = v.row_count;
    col.byte_count = v.byte_count;
    col.has_nulls = (v.has_nulls != 0u);
    col.device_id = device_id;
    col.storage_kind = static_cast<TenzzaColumnStorageKind>(v.storage_kind);
    col.fixed_vec_dim = v.fixed_vec_dim;
    col.fixed_vec_elem_dtype = static_cast<TenzzaDType>(v.fixed_vec_elem_dtype);
    col.nested_schema_hash =
        (v.nested_schema_hash != 0ULL) ? v.nested_schema_hash : ComputeNestedSchemaHash(logical_type);
    col.native_nested_owner = owner;

    if (v.d_valid_bits != nullptr && v.row_count > 0ULL) {
        const uint64_t vbytes = BitmaskWordCount(v.row_count) * sizeof(uint64_t);
        col.valid_bits = DeviceBuffer::Borrow(v.d_valid_bits, vbytes, device_id, owner);
    }

    if (col.storage_kind == TENZZA_STORAGE_FIXED_VECTOR) {
        const uint64_t elem_sz = DTypeElementBytes(col.fixed_vec_elem_dtype);
        const uint64_t dbytes = v.row_count * static_cast<uint64_t>(v.fixed_vec_dim) * elem_sz;
        if (v.d_data != nullptr && dbytes > 0ULL) {
            col.data = DeviceBuffer::Borrow(v.d_data, dbytes, device_id, owner);
        }
        if (v.nested_num_children >= 1u && v.nested_children != nullptr &&
            v.nested_children[0].d_valid_bits != nullptr) {
            const uint64_t ev_rows = v.nested_children[0].row_count;
            DeviceColumn elem_val_holder;
            elem_val_holder.logical_type =
                (logical_type.id() == LogicalTypeId::ARRAY) ? ArrayType::GetChildType(logical_type)
                                                            : LogicalType::SQLNULL;
            elem_val_holder.dtype = col.fixed_vec_elem_dtype;
            elem_val_holder.row_count = ev_rows;
            elem_val_holder.has_nulls = true;
            elem_val_holder.device_id = device_id;
            elem_val_holder.storage_kind = TENZZA_STORAGE_FLAT;
            elem_val_holder.native_nested_owner = owner;
            elem_val_holder.valid_bits = DeviceBuffer::Borrow(
                v.nested_children[0].d_valid_bits, BitmaskWordCount(ev_rows) * sizeof(uint64_t),
                device_id, owner);
            col.nested_children.push_back(std::move(elem_val_holder));
        }
        return col;
    }

    if (col.storage_kind == TENZZA_STORAGE_NESTED_LIST ||
        col.storage_kind == TENZZA_STORAGE_NESTED_MAP) {
        if (v.d_offs != nullptr) {
            const uint64_t obytes = (v.row_count + 1ULL) * sizeof(uint32_t);
            col.offsets = DeviceBuffer::Borrow(v.d_offs, obytes, device_id, owner);
        }
        if (logical_type.id() == LogicalTypeId::LIST && v.nested_num_children >= 1u &&
            v.nested_children != nullptr) {
            col.nested_children.push_back(BorrowNestedViewTree(
                v.nested_children[0], ListType::GetChildType(logical_type), device_id, owner));
        } else if (logical_type.id() == LogicalTypeId::ARRAY && v.nested_num_children >= 1u &&
                   v.nested_children != nullptr) {
            col.nested_children.push_back(BorrowNestedViewTree(
                v.nested_children[0], ArrayType::GetChildType(logical_type), device_id, owner));
        } else if (logical_type.id() == LogicalTypeId::MAP && v.nested_children != nullptr) {
            if (v.nested_num_children == 2u) {
                col.nested_children.push_back(BorrowNestedViewTree(
                    v.nested_children[0], MapType::KeyType(logical_type), device_id, owner));
                col.nested_children.push_back(BorrowNestedViewTree(
                    v.nested_children[1], MapType::ValueType(logical_type), device_id, owner));
            } else if (v.nested_num_children == 1u) {
                const TenzzaColumnView &entry_v = v.nested_children[0];
                if (entry_v.nested_num_children == 2u && entry_v.nested_children != nullptr) {
                    col.nested_children.push_back(BorrowNestedViewTree(
                        entry_v.nested_children[0], MapType::KeyType(logical_type), device_id,
                        owner));
                    col.nested_children.push_back(BorrowNestedViewTree(
                        entry_v.nested_children[1], MapType::ValueType(logical_type), device_id,
                        owner));
                } else {
                    col.nested_children.push_back(BorrowNestedViewTree(
                        entry_v, ListType::GetChildType(logical_type), device_id, owner));
                }
            }
        }
        return col;
    }

    if (col.storage_kind == TENZZA_STORAGE_NESTED_STRUCT) {
        const auto &fields = StructType::GetChildTypes(logical_type);
        if (v.nested_children != nullptr) {
            const size_t nf = std::min<size_t>(fields.size(), v.nested_num_children);
            col.nested_children.reserve(nf);
            for (size_t f = 0u; f < nf; ++f) {
                col.nested_children.push_back(
                    BorrowNestedViewTree(v.nested_children[f], fields[f].second, device_id, owner));
            }
        }
        return col;
    }

    // Flat leaf child (scalar or VARCHAR)
    if (col.dtype == TENZZA_DTYPE_VARCHAR) {
        if (v.d_data != nullptr) {
            col.data = DeviceBuffer::Borrow(v.d_data, std::max<uint64_t>(1ULL, v.byte_count),
                                            device_id, owner);
        }
        if (v.d_offs != nullptr) {
            col.offsets = DeviceBuffer::Borrow(v.d_offs, (v.row_count + 1ULL) * sizeof(uint32_t),
                                               device_id, owner);
        }
        if (v.d_lens != nullptr && v.row_count > 0ULL) {
            col.lengths =
                DeviceBuffer::Borrow(v.d_lens, v.row_count * sizeof(uint32_t), device_id, owner);
        }
    } else if (v.d_data != nullptr && v.row_count > 0ULL) {
        const uint64_t elem_sz = DTypeElementBytes(col.dtype);
        if (elem_sz > 0ULL) {
            col.data = DeviceBuffer::Borrow(v.d_data, v.row_count * elem_sz, device_id, owner);
        }
    }
    return col;
}

// Wraps a 2-child NESTED_MAP view into an equivalent 1-child STRUCT(key, value) view
// in case the engine expects Apache Arrow's 1-child Map layout.
bool BuildArrowOneChildMapView(const TenzzaColumnView &src_map,
                               TenzzaColumnView &struct_entry_storage,
                               TenzzaColumnView &wrapped_map_out) {
    if (src_map.storage_kind != TENZZA_STORAGE_NESTED_MAP || src_map.nested_num_children != 2u ||
        src_map.nested_children == nullptr) {
        return false;
    }
    std::memset(&struct_entry_storage, 0, sizeof(struct_entry_storage));
    struct_entry_storage.row_count = src_map.nested_children[0].row_count;
    struct_entry_storage.dtype = TENZZA_DTYPE_STRUCT;
    struct_entry_storage.storage_kind = TENZZA_STORAGE_NESTED_STRUCT;
    struct_entry_storage.nested_num_children = 2u;
    struct_entry_storage.nested_children = src_map.nested_children;

    wrapped_map_out = src_map;
    wrapped_map_out.nested_num_children = 1u;
    wrapped_map_out.nested_children = &struct_entry_storage;
    return true;
}

// Fallback gather on host via Arrow D2H -> Selection -> Arrow H2D (preserves exact IEEE-754 bits).
DeviceColumn GatherNativeNestedFallbackHost(const DeviceColumn &src, const int32_t *d_row_ids,
                                            uint64_t out_rows, bool allow_null_sentinel,
                                            int32_t device_id) {
    const PrimitivesApiTable &api = RequirePrimApi();
    std::vector<int32_t> h_ids(static_cast<size_t>(out_rows), 0);
    if (d_row_ids != nullptr) {
        CheckPrimStatus(
            api.memcpy_d2h(h_ids.data(), d_row_ids, out_rows * sizeof(int32_t), device_id),
            "GatherNativeNestedFallback:ids_d2h");
    } else {
        for (uint64_t i = 0ULL; i < out_rows; ++i) {
            h_ids[static_cast<size_t>(i)] = static_cast<int32_t>(i);
        }
    }

    HostColumnSlab src_slab;
    DownloadNativeNestedSlabToHost(src, 0ULL, src.row_count, device_id, src_slab);

    Vector src_vec(src.logical_type, static_cast<idx_t>(std::max<uint64_t>(1ULL, src.row_count)));
    if (src.row_count > 0ULL) {
        CopyNativeNestedSlabToVector(src_slab, 0ULL, src.row_count, src_vec);
    }

    NestedUploadBuilder builder(src.logical_type);
    const uint64_t batch_cap = static_cast<uint64_t>(STANDARD_VECTOR_SIZE);
    for (uint64_t base = 0ULL; base < out_rows; base += batch_cap) {
        const uint64_t n = std::min<uint64_t>(batch_cap, out_rows - base);
        Vector dst_chunk(src.logical_type, static_cast<idx_t>(n));
        SelectionVector sel(static_cast<idx_t>(n));
        bool any_sentinel = false;
        for (uint64_t j = 0ULL; j < n; ++j) {
            const int32_t rid = h_ids[static_cast<size_t>(base + j)];
            if (allow_null_sentinel && rid < 0) {
                sel.set_index(static_cast<idx_t>(j), 0u);
                any_sentinel = true;
            } else {
                if (rid < 0 || static_cast<uint64_t>(rid) >= src.row_count) {
                    throw InternalException("GatherNativeNested: row id out of bounds");
                }
                sel.set_index(static_cast<idx_t>(j), static_cast<sel_t>(rid));
            }
        }
        if (src.row_count > 0ULL) {
            VectorOperations::Copy(src_vec, dst_chunk, sel, static_cast<idx_t>(n), 0, 0);
        }
        if (any_sentinel) {
            for (uint64_t j = 0ULL; j < n; ++j) {
                if (h_ids[static_cast<size_t>(base + j)] < 0) {
                    FlatVector::SetNull(dst_chunk, static_cast<idx_t>(j), true);
                }
            }
        }
        builder.AppendVector(dst_chunk, n);
    }
    return builder.Finalize(device_id);
}

// Host fallback for sort-key encoding when GPU `nested_encode_sort_key` returns UNSUPPORTED
// (e.g., exotic nested DECIMAL/INTERVAL). Preserves untouched native nested payload in VRAM.
DeviceColumn EncodeNativeNestedSortKeyFallbackHost(const DeviceColumn &src, int32_t device_id) {
    if (src.row_count == 0ULL) {
        return AllocateDeviceColumn(LogicalType::BLOB, TENZZA_DTYPE_VARCHAR, 0ULL, 0ULL, true,
                                    device_id);
    }
    HostColumnSlab slab;
    DownloadNativeNestedSlabToHost(src, 0ULL, src.row_count, device_id, slab);

    const uint64_t batch_cap = static_cast<uint64_t>(STANDARD_VECTOR_SIZE);
    std::vector<uint32_t> host_offs(static_cast<size_t>(src.row_count + 1ULL), 0u);
    std::vector<uint32_t> host_lens(static_cast<size_t>(src.row_count), 0u);
    std::vector<uint8_t> host_chars;
    std::vector<uint64_t> host_valid(static_cast<size_t>(BitmaskWordCount(src.row_count)), 0ULL);
    bool has_nulls = false;

    for (uint64_t base = 0ULL; base < src.row_count; base += batch_cap) {
        const uint64_t n = std::min<uint64_t>(batch_cap, src.row_count - base);
        Vector nested_vec(src.logical_type, static_cast<idx_t>(n));
        CopyNativeNestedSlabToVector(slab, base, n, nested_vec);

        Vector keys_vec(LogicalType::BLOB, static_cast<idx_t>(n));
        CreateSortKeyHelpers::CreateSortKeyWithValidity(nested_vec, keys_vec,
                                                        CanonicalNestedSortOrder(),
                                                        static_cast<idx_t>(n));
        UnifiedVectorFormat vdata;
        keys_vec.ToUnifiedFormat(static_cast<idx_t>(n), vdata);
        const string_t *sptr = UnifiedVectorFormat::GetData<string_t>(vdata);
        for (uint64_t i = 0ULL; i < n; ++i) {
            const idx_t s = vdata.sel->get_index(static_cast<idx_t>(i));
            const uint64_t r = base + i;
            host_offs[static_cast<size_t>(r)] = static_cast<uint32_t>(host_chars.size());
            if (vdata.validity.RowIsValid(s)) {
                const uint32_t len = static_cast<uint32_t>(sptr[s].GetSize());
                if (len > 0u) {
                    const uint8_t *raw = reinterpret_cast<const uint8_t *>(sptr[s].GetData());
                    host_chars.insert(host_chars.end(), raw, raw + len);
                }
                host_lens[static_cast<size_t>(r)] = len;
                host_valid[static_cast<size_t>(r >> 6u)] |= (1ULL << (r & 63ULL));
            } else {
                host_lens[static_cast<size_t>(r)] = 0u;
                has_nulls = true;
            }
        }
    }
    host_offs[static_cast<size_t>(src.row_count)] = static_cast<uint32_t>(host_chars.size());

    DeviceColumn out = AllocateDeviceColumn(LogicalType::BLOB, TENZZA_DTYPE_VARCHAR, src.row_count,
                                            host_chars.size(), has_nulls, device_id);
    if (!host_chars.empty()) {
        out.data.CopyFromHost(host_chars.data(), host_chars.size());
    }
    out.offsets.CopyFromHost(host_offs.data(), (src.row_count + 1ULL) * sizeof(uint32_t));
    out.lengths.CopyFromHost(host_lens.data(), src.row_count * sizeof(uint32_t));
    if (has_nulls) {
        out.valid_bits.CopyFromHost(host_valid.data(), host_valid.size() * sizeof(uint64_t));
    }
    out.byte_count = host_chars.size();
    out.has_nulls = has_nulls;
    return out;
}

DeviceColumn AdoptEngineAllocatedFlatVarchar(const TenzzaColumnView &view,
                                             const LogicalType &logical_type, int32_t device_id) {
    DeviceColumn dst;
    dst.logical_type = logical_type;
    dst.dtype = TENZZA_DTYPE_VARCHAR;
    dst.row_count = view.row_count;
    dst.byte_count = view.byte_count;
    dst.has_nulls = (view.has_nulls != 0u);
    dst.device_id = device_id;
    dst.storage_kind = TENZZA_STORAGE_FLAT;

    if (view.d_data != nullptr) {
        dst.data = DeviceBuffer::Adopt(view.d_data, std::max<uint64_t>(16ULL, view.byte_count),
                                       device_id);
    } else if (view.row_count > 0ULL) {
        dst.data.Allocate(16ULL, device_id);
    }
    if (view.d_offs != nullptr) {
        dst.offsets = DeviceBuffer::Adopt(view.d_offs, (view.row_count + 1ULL) * sizeof(uint32_t),
                                          device_id);
    }
    if (view.d_lens != nullptr && view.row_count > 0ULL) {
        dst.lengths =
            DeviceBuffer::Adopt(view.d_lens, view.row_count * sizeof(uint32_t), device_id);
    }
    if (view.d_valid_bits != nullptr && view.row_count > 0ULL) {
        dst.valid_bits = DeviceBuffer::Adopt(
            view.d_valid_bits, BitmaskWordCount(view.row_count) * sizeof(uint64_t), device_id);
    }
    if (dst.row_count > 0ULL && dst.lengths.Empty() && !dst.offsets.Empty()) {
        EnsureVarcharLengthsOnGpu(dst, device_id);
    }
    return dst;
}

} // namespace

uint64_t ComputeNestedSchemaHash(const LogicalType &type) {
    uint64_t h = 14695981039346656037ULL;
    HashTypeRecursive(type, h);
    return h;
}

DeviceColumn AllocateEmptyNativeNestedColumn(const LogicalType &logical_type, TenzzaDType dtype,
                                             uint64_t row_count, bool alloc_valid_bits,
                                             int32_t device_id) {
    DeviceColumn col;
    col.logical_type = logical_type;
    col.dtype = dtype;
    col.row_count = row_count;
    col.has_nulls = false;
    col.device_id = device_id;
    col.nested_schema_hash = ComputeNestedSchemaHash(logical_type);

    if (alloc_valid_bits && row_count > 0ULL) {
        col.valid_bits.Allocate(BitmaskWordCount(row_count) * sizeof(uint64_t), device_id);
    }

    if (logical_type.id() == LogicalTypeId::LIST) {
        col.storage_kind = TENZZA_STORAGE_NESTED_LIST;
        col.offsets.Allocate((row_count + 1ULL) * sizeof(uint32_t), device_id);
        col.offsets.Memset(0, (row_count + 1ULL) * sizeof(uint32_t));
        const LogicalType &ct = ListType::GetChildType(logical_type);
        TenzzaDType cdt = TENZZA_DTYPE_I64;
        TryMapLogicalTypeToBridgeDType(ct, cdt);
        col.nested_children.push_back(AllocateDeviceColumn(ct, cdt, 0ULL, 0ULL, true, device_id));
        return col;
    }
    if (logical_type.id() == LogicalTypeId::MAP) {
        col.storage_kind = TENZZA_STORAGE_NESTED_MAP;
        col.offsets.Allocate((row_count + 1ULL) * sizeof(uint32_t), device_id);
        col.offsets.Memset(0, (row_count + 1ULL) * sizeof(uint32_t));
        const LogicalType &kt = MapType::KeyType(logical_type);
        const LogicalType &vt = MapType::ValueType(logical_type);
        TenzzaDType kdt = TENZZA_DTYPE_I64, vdt = TENZZA_DTYPE_I64;
        TryMapLogicalTypeToBridgeDType(kt, kdt);
        TryMapLogicalTypeToBridgeDType(vt, vdt);
        col.nested_children.push_back(AllocateDeviceColumn(kt, kdt, 0ULL, 0ULL, true, device_id));
        col.nested_children.push_back(AllocateDeviceColumn(vt, vdt, 0ULL, 0ULL, true, device_id));
        return col;
    }
    if (logical_type.id() == LogicalTypeId::STRUCT) {
        col.storage_kind = TENZZA_STORAGE_NESTED_STRUCT;
        const auto &fields = StructType::GetChildTypes(logical_type);
        col.nested_children.reserve(fields.size());
        for (size_t f = 0u; f < fields.size(); ++f) {
            TenzzaDType fdt = TENZZA_DTYPE_I64;
            TryMapLogicalTypeToBridgeDType(fields[f].second, fdt);
            col.nested_children.push_back(
                AllocateDeviceColumn(fields[f].second, fdt, row_count, 0ULL, true, device_id));
        }
        return col;
    }
    if (logical_type.id() == LogicalTypeId::ARRAY) {
        const uint32_t dim = static_cast<uint32_t>(ArrayType::GetSize(logical_type));
        const LogicalType &et = ArrayType::GetChildType(logical_type);
        TenzzaDType edt = TENZZA_DTYPE_I64;
        TryMapLogicalTypeToBridgeDType(et, edt);
        if (dtype == TENZZA_DTYPE_FIXED_VECTOR) {
            col.storage_kind = TENZZA_STORAGE_FIXED_VECTOR;
            col.fixed_vec_dim = dim;
            col.fixed_vec_elem_dtype = edt;
            if (row_count > 0ULL) {
                const uint64_t bytes =
                    row_count * static_cast<uint64_t>(dim) * DTypeElementBytes(edt);
                col.data.Allocate(bytes, device_id);
            }
        } else {
            col.storage_kind = TENZZA_STORAGE_NESTED_LIST;
            col.offsets.Allocate((row_count + 1ULL) * sizeof(uint32_t), device_id);
            col.offsets.Memset(0, (row_count + 1ULL) * sizeof(uint32_t));
            col.nested_children.push_back(
                AllocateDeviceColumn(et, edt, row_count * dim, 0ULL, true, device_id));
        }
        return col;
    }
    throw InternalException("AllocateEmptyNativeNestedColumn called on non-nested type: " +
                            logical_type.ToString());
}

DeviceColumn MakeAllNullNativeNestedColumnOnGpu(const LogicalType &logical_type, uint64_t row_count,
                                                int32_t device_id) {
    TenzzaDType dt = TENZZA_DTYPE_LIST;
    if (!TryMapLogicalTypeToBridgeDType(logical_type, dt)) {
        throw NotImplementedException("Unsupported nested type for all-NULL column: " +
                                      logical_type.ToString());
    }
    DeviceColumn col =
        AllocateEmptyNativeNestedColumn(logical_type, dt, row_count, true, device_id);
    if (row_count > 0ULL) {
        col.valid_bits.Memset(0, BitmaskWordCount(row_count) * sizeof(uint64_t));
        col.has_nulls = true;
        if (col.storage_kind == TENZZA_STORAGE_FIXED_VECTOR && !col.data.Empty()) {
            col.data.Memset(0, col.data.SizeBytes());
        } else if (col.storage_kind == TENZZA_STORAGE_NESTED_STRUCT) {
            const auto &fields = StructType::GetChildTypes(logical_type);
            col.nested_children.clear();
            col.nested_children.reserve(fields.size());
            for (size_t f = 0u; f < fields.size(); ++f) {
                col.nested_children.push_back(
                    MakeAllNullColumnOnGpu(fields[f].second, row_count, device_id));
            }
        }
    }
    return col;
}

DeviceColumn UploadNativeNestedVectorToDeviceColumn(Vector &src_vec, uint64_t count,
                                                    const LogicalType &logical_type,
                                                    int32_t device_id) {
    if (count == 0ULL) {
        TenzzaDType dt = TENZZA_DTYPE_LIST;
        TryMapLogicalTypeToBridgeDType(logical_type, dt);
        return AllocateEmptyNativeNestedColumn(logical_type, dt, 0ULL, true, device_id);
    }
    NestedUploadBuilder builder(logical_type);
    builder.AppendVector(src_vec, count);
    return builder.Finalize(device_id);
}

DeviceColumn UploadNativeNestedColumnFromCollection(const ColumnDataCollection &src, idx_t col_idx,
                                                    const LogicalType &logical_type,
                                                    int32_t device_id) {
    const uint64_t total_rows = static_cast<uint64_t>(src.Count());
    if (total_rows == 0ULL) {
        TenzzaDType dt = TENZZA_DTYPE_LIST;
        TryMapLogicalTypeToBridgeDType(logical_type, dt);
        return AllocateEmptyNativeNestedColumn(logical_type, dt, 0ULL, true, device_id);
    }
    NestedUploadBuilder builder(logical_type);
    ColumnDataScanState scan_state;
    src.InitializeScan(scan_state);
    DataChunk chunk;
    src.InitializeScanChunk(chunk);
    while (src.Scan(scan_state, chunk)) {
        const uint64_t cnt = static_cast<uint64_t>(chunk.size());
        if (cnt > 0ULL) {
            builder.AppendVector(chunk.data[col_idx], cnt);
        }
    }
    return builder.Finalize(device_id);
}

void DownloadNativeNestedSlabToHost(const DeviceColumn &col, uint64_t row_offset, uint64_t count,
                                    int32_t device_id, HostColumnSlab &out_slab) {
    out_slab = HostColumnSlab();
    out_slab.logical_type = col.logical_type;
    out_slab.dtype = col.dtype;
    out_slab.row_count = count;
    out_slab.slab_base_row = row_offset;
    out_slab.is_native_nested = true;
    out_slab.storage_kind = col.storage_kind;
    out_slab.fixed_vec_dim = col.fixed_vec_dim;
    out_slab.fixed_vec_elem_dtype = col.fixed_vec_elem_dtype;

    if (count == 0ULL) {
        return;
    }
    if (row_offset + count > col.row_count) {
        throw InternalException("DownloadNativeNestedSlabToHost out-of-bounds range");
    }

    const PrimitivesApiTable &api = RequirePrimApi();
    const uint64_t *vptr = col.ValidBitsPtr();
    out_slab.check_valid = col.has_nulls && (vptr != nullptr);
    if (out_slab.check_valid) {
        out_slab.first_valid_word = row_offset >> 6u;
        const uint64_t last_word = (row_offset + count - 1ULL) >> 6u;
        const uint64_t num_words = (last_word - out_slab.first_valid_word) + 1ULL;
        out_slab.valid_bits.resize(static_cast<size_t>(num_words));
        CheckPrimStatus(
            api.memcpy_d2h(out_slab.valid_bits.data(), vptr + out_slab.first_valid_word,
                           num_words * sizeof(uint64_t), device_id),
            "DownloadNativeNestedSlabToHost:valid_bits");
    }

    if (col.storage_kind == TENZZA_STORAGE_NESTED_LIST ||
        col.storage_kind == TENZZA_STORAGE_NESTED_MAP) {
        out_slab.nested_offsets.assign(static_cast<size_t>(count + 1ULL), 0u);
        if (!col.offsets.Empty()) {
            CheckPrimStatus(
                api.memcpy_d2h(out_slab.nested_offsets.data(),
                               col.offsets.As<uint32_t>() + row_offset,
                               (count + 1ULL) * sizeof(uint32_t), device_id),
                "DownloadNativeNestedSlabToHost:offsets");
        }
        out_slab.nested_base_off = out_slab.nested_offsets[0];
        const uint32_t end_off = out_slab.nested_offsets[static_cast<size_t>(count)];
        const uint64_t child_cnt =
            (end_off >= out_slab.nested_base_off) ? (end_off - out_slab.nested_base_off) : 0ULL;
        out_slab.nested_children.resize(col.nested_children.size());
        for (size_t c = 0u; c < col.nested_children.size(); ++c) {
            DownloadColumnSlabToHost(col.nested_children[c], out_slab.nested_base_off, child_cnt,
                                     device_id, out_slab.nested_children[c]);
        }
        return;
    }

    if (col.storage_kind == TENZZA_STORAGE_NESTED_STRUCT) {
        out_slab.nested_children.resize(col.nested_children.size());
        for (size_t f = 0u; f < col.nested_children.size(); ++f) {
            DownloadColumnSlabToHost(col.nested_children[f], row_offset, count, device_id,
                                     out_slab.nested_children[f]);
        }
        return;
    }

    if (col.storage_kind == TENZZA_STORAGE_FIXED_VECTOR) {
        const uint64_t elem_sz = DTypeElementBytes(col.fixed_vec_elem_dtype);
        const uint64_t total_elems = count * static_cast<uint64_t>(col.fixed_vec_dim);
        const uint64_t total_bytes = total_elems * elem_sz;
        out_slab.raw_bytes.resize(static_cast<size_t>(total_bytes), 0u);
        if (total_bytes > 0ULL && !col.data.Empty()) {
            const uint8_t *d_src = col.data.As<uint8_t>() +
                                   row_offset * static_cast<uint64_t>(col.fixed_vec_dim) * elem_sz;
            CheckPrimStatus(api.memcpy_d2h(out_slab.raw_bytes.data(), d_src, total_bytes, device_id),
                            "DownloadNativeNestedSlabToHost:fixed_vec_data");
        }
        if (!col.nested_children.empty() && col.nested_children[0].has_nulls &&
            col.nested_children[0].ValidBitsPtr() != nullptr && total_elems > 0ULL) {
            out_slab.nested_children.resize(1u);
            HostColumnSlab &eslab = out_slab.nested_children[0];
            const uint64_t elem_base = row_offset * static_cast<uint64_t>(col.fixed_vec_dim);
            eslab.slab_base_row = elem_base;
            eslab.row_count = total_elems;
            eslab.check_valid = true;
            eslab.first_valid_word = elem_base >> 6u;
            const uint64_t last_w = (elem_base + total_elems - 1ULL) >> 6u;
            const uint64_t nw = (last_w - eslab.first_valid_word) + 1ULL;
            eslab.valid_bits.resize(static_cast<size_t>(nw));
            CheckPrimStatus(
                api.memcpy_d2h(eslab.valid_bits.data(),
                               col.nested_children[0].ValidBitsPtr() + eslab.first_valid_word,
                               nw * sizeof(uint64_t), device_id),
                "DownloadNativeNestedSlabToHost:fixed_vec_elem_valid");
        }
        return;
    }
}

void CopyNativeNestedSlabToVector(const HostColumnSlab &slab, uint64_t local_offset, uint64_t count,
                                  Vector &dst_vec) {
    if (count == 0ULL) {
        return;
    }
    if (local_offset + count > slab.row_count) {
        throw InternalException("CopyNativeNestedSlabToVector out-of-bounds range");
    }
    ValidityMask &dst_valid = FlatVector::Validity(dst_vec);
    if (!dst_valid.AllValid()) {
        dst_valid.SetAllValid(static_cast<idx_t>(count));
    }

    const LogicalTypeId tid = slab.logical_type.id();
    if (tid == LogicalTypeId::LIST || tid == LogicalTypeId::MAP) {
        const uint32_t local_base =
            slab.nested_offsets[static_cast<size_t>(local_offset)] - slab.nested_base_off;
        const uint32_t local_end =
            slab.nested_offsets[static_cast<size_t>(local_offset + count)] - slab.nested_base_off;
        const uint64_t total_elems =
            (local_end >= local_base) ? static_cast<uint64_t>(local_end - local_base) : 0ULL;

        ListVector::Reserve(dst_vec, static_cast<idx_t>(total_elems));
        ListVector::SetListSize(dst_vec, static_cast<idx_t>(total_elems));
        list_entry_t *entries = ListVector::GetData(dst_vec);

        for (uint64_t i = 0ULL; i < count; ++i) {
            if (!ReadSlabRowValid(slab, local_offset + i)) {
                FlatVector::SetNull(dst_vec, static_cast<idx_t>(i), true);
                entries[i].offset = 0u;
                entries[i].length = 0u;
            } else {
                const uint32_t s =
                    slab.nested_offsets[static_cast<size_t>(local_offset + i)] - slab.nested_base_off;
                const uint32_t e =
                    slab.nested_offsets[static_cast<size_t>(local_offset + i + 1ULL)] -
                    slab.nested_base_off;
                entries[i].offset = static_cast<uint64_t>(s - local_base);
                entries[i].length = static_cast<uint64_t>(e - s);
            }
        }

        if (total_elems > 0ULL) {
            if (tid == LogicalTypeId::LIST) {
                CopyHostSlabToVector(slab.nested_children[0], local_base, total_elems,
                                     ListVector::GetEntry(dst_vec));
            } else {
                // MAP: ensure entry STRUCT validity is all-valid, then populate keys & values.
                ValidityMask &entry_valid = FlatVector::Validity(ListVector::GetEntry(dst_vec));
                if (!entry_valid.AllValid()) {
                    entry_valid.SetAllValid(static_cast<idx_t>(total_elems));
                }
                if (slab.nested_children.size() == 2u) {
                    CopyHostSlabToVector(slab.nested_children[0], local_base, total_elems,
                                         MapVector::GetKeys(dst_vec));
                    CopyHostSlabToVector(slab.nested_children[1], local_base, total_elems,
                                         MapVector::GetValues(dst_vec));
                } else if (slab.nested_children.size() == 1u) {
                    CopyHostSlabToVector(slab.nested_children[0], local_base, total_elems,
                                         ListVector::GetEntry(dst_vec));
                }
            }
        }
        return;
    }

    if (tid == LogicalTypeId::STRUCT) {
        for (uint64_t i = 0ULL; i < count; ++i) {
            if (!ReadSlabRowValid(slab, local_offset + i)) {
                FlatVector::SetNull(dst_vec, static_cast<idx_t>(i), true);
            }
        }
        auto &entries = StructVector::GetEntries(dst_vec);
        for (size_t f = 0u; f < entries.size() && f < slab.nested_children.size(); ++f) {
            CopyHostSlabToVector(slab.nested_children[f], local_offset, count, *entries[f]);
        }
        return;
    }

    if (tid == LogicalTypeId::ARRAY) {
        for (uint64_t i = 0ULL; i < count; ++i) {
            if (!ReadSlabRowValid(slab, local_offset + i)) {
                FlatVector::SetNull(dst_vec, static_cast<idx_t>(i), true);
            }
        }
        const uint32_t dim = static_cast<uint32_t>(ArrayType::GetSize(slab.logical_type));
        const uint64_t elem_off = local_offset * static_cast<uint64_t>(dim);
        const uint64_t elem_cnt = count * static_cast<uint64_t>(dim);
        if (slab.storage_kind == TENZZA_STORAGE_FIXED_VECTOR) {
            HostColumnSlab elem_slab;
            elem_slab.logical_type = ArrayType::GetChildType(slab.logical_type);
            elem_slab.dtype = slab.fixed_vec_elem_dtype;
            elem_slab.row_count = slab.row_count * static_cast<uint64_t>(dim);
            elem_slab.slab_base_row = slab.slab_base_row * static_cast<uint64_t>(dim);
            elem_slab.raw_bytes = slab.raw_bytes;
            if (!slab.nested_children.empty() && slab.nested_children[0].check_valid) {
                elem_slab.check_valid = true;
                elem_slab.first_valid_word = slab.nested_children[0].first_valid_word;
                elem_slab.valid_bits = slab.nested_children[0].valid_bits;
            }
            CopyHostSlabToVector(elem_slab, elem_off, elem_cnt, ArrayVector::GetEntry(dst_vec));
        } else if (!slab.nested_children.empty()) {
            CopyHostSlabToVector(slab.nested_children[0], elem_off, elem_cnt,
                                 ArrayVector::GetEntry(dst_vec));
        }
        return;
    }

    throw InternalException("CopyNativeNestedSlabToVector called on non-nested type: " +
                            slab.logical_type.ToString());
}

DeviceColumn GatherNativeNestedColumnOnGpu(const DeviceColumn &src, const int32_t *d_row_ids,
                                           uint64_t out_rows, bool allow_null_sentinel,
                                           int32_t device_id) {
    if (out_rows == 0ULL) {
        return AllocateEmptyNativeNestedColumn(src.logical_type, src.dtype, 0ULL, true, device_id);
    }
    if (src.row_count == 0ULL) {
        if (allow_null_sentinel) {
            return MakeAllNullNativeNestedColumnOnGpu(src.logical_type, out_rows, device_id);
        }
        throw InternalException("GatherNativeNestedColumnOnGpu: non-empty gather from empty source");
    }

    const PrimitivesApiTable &api = RequirePrimApi();
    if (api.gather_nested_column != nullptr && api.free_nested_column != nullptr) {
        const TenzzaColumnView src_view = src.MakeViewAllowIndexed();
        TenzzaColumnView dst_view;
        std::memset(&dst_view, 0, sizeof(dst_view));
        int32_t rc = api.gather_nested_column(&src_view, d_row_ids, out_rows,
                                              allow_null_sentinel ? 1u : 0u, &dst_view, device_id);
        if (rc == TENZZA_PRIM_ERR_INVALID_ARG &&
            src_view.storage_kind == TENZZA_STORAGE_NESTED_MAP &&
            src_view.nested_num_children == 2u) {
            TenzzaColumnView struct_entry;
            TenzzaColumnView wrapped_map;
            if (BuildArrowOneChildMapView(src_view, struct_entry, wrapped_map)) {
                std::memset(&dst_view, 0, sizeof(dst_view));
                rc = api.gather_nested_column(&wrapped_map, d_row_ids, out_rows,
                                              allow_null_sentinel ? 1u : 0u, &dst_view, device_id);
            }
        }
        if (rc == TENZZA_PRIM_OK) {
            std::shared_ptr<void> owner(
                new NativeNestedViewOwner(dst_view, device_id, api.free_nested_column));
            return BorrowNestedViewTree(dst_view, src.logical_type, device_id, owner);
        }
        if (rc != TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE) {
            CheckPrimStatus(rc, "tenzza_prim_gather_nested_column");
        }
    }

    return GatherNativeNestedFallbackHost(src, d_row_ids, out_rows, allow_null_sentinel, device_id);
}

DeviceColumn EncodeNativeNestedSortKeyOnGpu(const DeviceColumn &src, int32_t device_id) {
    if (src.row_count == 0ULL) {
        return AllocateDeviceColumn(LogicalType::BLOB, TENZZA_DTYPE_VARCHAR, 0ULL, 0ULL, true,
                                    device_id);
    }

    // Engine nested_encode_sort_key operates on physical TenzzaDType (I128/I64) without
    // LogicalTypeId metadata, so nested INTERVAL (normalized) or TIME_TZ (UTC-ordered)
    // leaves must use DuckDB's exact reversible CreateSortKeyWithValidity encoder.
    struct TemporalLeafCheck {
        static bool HasTemporalKeyLeaf(const LogicalType &t) {
            switch (t.id()) {
            case LogicalTypeId::INTERVAL:
            case LogicalTypeId::TIME_TZ:
                return true;
            case LogicalTypeId::LIST:
            case LogicalTypeId::MAP:
                return HasTemporalKeyLeaf(ListType::GetChildType(t));
            case LogicalTypeId::ARRAY:
                return HasTemporalKeyLeaf(ArrayType::GetChildType(t));
            case LogicalTypeId::STRUCT: {
                const auto &fields = StructType::GetChildTypes(t);
                for (size_t i = 0u; i < fields.size(); ++i) {
                    if (HasTemporalKeyLeaf(fields[i].second)) return true;
                }
                return false;
            }
            default:
                return false;
            }
        }
    };
    if (TemporalLeafCheck::HasTemporalKeyLeaf(src.logical_type)) {
        return EncodeNativeNestedSortKeyFallbackHost(src, device_id);
    }

    const PrimitivesApiTable &api = RequirePrimApi();
    if (api.nested_encode_sort_key != nullptr) {
        const TenzzaColumnView base_src_view = src.MakeViewAllowIndexed();
        TenzzaColumnView struct_entry;
        TenzzaColumnView wrapped_map;
        const bool has_alt_map = BuildArrowOneChildMapView(base_src_view, struct_entry, wrapped_map);

        for (int map_mode = 0; map_mode < (has_alt_map ? 2 : 1); ++map_mode) {
            const TenzzaColumnView &src_view = (map_mode == 0) ? base_src_view : wrapped_map;

            // Try Convention A first (engine allocates flat VARCHAR buffers on zeroed dst_key).
            TenzzaColumnView dst_key;
            std::memset(&dst_key, 0, sizeof(dst_key));
            dst_key.dtype = TENZZA_DTYPE_VARCHAR;
            dst_key.storage_kind = TENZZA_STORAGE_FLAT;
            dst_key.row_count = src.row_count;
            int32_t rc = api.nested_encode_sort_key(&src_view, &dst_key, device_id);
            if (rc == TENZZA_PRIM_OK && dst_key.d_offs != nullptr) {
                return AdoptEngineAllocatedFlatVarchar(dst_key, LogicalType::BLOB, device_id);
            }

            // Try Convention B (caller-allocated offsets/lengths/valid_bits + Mode-A probe/copy).
            if (rc == TENZZA_PRIM_ERR_INVALID_ARG || rc == TENZZA_PRIM_ERR_OVERFLOW) {
                DeviceColumn dst;
                dst.logical_type = LogicalType::BLOB;
                dst.dtype = TENZZA_DTYPE_VARCHAR;
                dst.row_count = src.row_count;
                dst.device_id = device_id;
                dst.storage_kind = TENZZA_STORAGE_FLAT;
                dst.offsets.Allocate((src.row_count + 1ULL) * sizeof(uint32_t), device_id);
                dst.lengths.Allocate(src.row_count * sizeof(uint32_t), device_id);
                dst.valid_bits.Allocate(BitmaskWordCount(src.row_count) * sizeof(uint64_t),
                                        device_id);
                TenzzaColumnView probe_v = dst.MakeMutableView();
                probe_v.d_data = nullptr;
                probe_v.byte_count = 0ULL;
                rc = api.nested_encode_sort_key(&src_view, &probe_v, device_id);
                if (rc == TENZZA_PRIM_OK) {
                    const uint64_t total_b = probe_v.byte_count;
                    dst.data.Allocate(std::max<uint64_t>(16ULL, total_b), device_id);
                    dst.byte_count = total_b;
                    if (total_b > 0ULL) {
                        TenzzaColumnView copy_v = dst.MakeMutableView();
                        rc = api.nested_encode_sort_key(&src_view, &copy_v, device_id);
                        if (rc == TENZZA_PRIM_OK) {
                            dst.row_count = copy_v.row_count;
                            dst.byte_count = copy_v.byte_count;
                            dst.has_nulls = (copy_v.has_nulls != 0u);
                            return dst;
                        }
                    } else {
                        dst.has_nulls = (probe_v.has_nulls != 0u);
                        return dst;
                    }
                }
            }

            if (rc != TENZZA_PRIM_ERR_INVALID_ARG && rc != TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE) {
                CheckPrimStatus(rc, "tenzza_prim_nested_encode_sort_key");
            }
            if (rc == TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE) {
                break;
            }
        }
    }

    return EncodeNativeNestedSortKeyFallbackHost(src, device_id);
}

DeviceColumn MuxNativeNestedColumnsOnGpu(const DeviceColumn &cond_bool,
                                         const DeviceColumn &lhs_nested,
                                         const DeviceColumn &rhs_nested, int32_t device_id) {
    const uint64_t n = cond_bool.row_count;
    if (n == 0ULL) {
        return AllocateEmptyNativeNestedColumn(lhs_nested.logical_type, lhs_nested.dtype, 0ULL,
                                               true, device_id);
    }
    DeviceColumn flat_cond =
        cond_bool.IsStoreRef() ? MaterializeStoreRefToFlatOnGpu(cond_bool, device_id)
                               : ShareColumn(cond_bool);
    HostColumnSlab cond_slab;
    DownloadColumnSlabToHost(flat_cond, 0ULL, n, device_id, cond_slab);

    HostColumnSlab l_slab;
    HostColumnSlab r_slab;
    DownloadNativeNestedSlabToHost(lhs_nested, 0ULL, n, device_id, l_slab);
    DownloadNativeNestedSlabToHost(rhs_nested, 0ULL, n, device_id, r_slab);

    NestedUploadBuilder builder(lhs_nested.logical_type);
    const uint64_t batch_cap = static_cast<uint64_t>(STANDARD_VECTOR_SIZE);
    for (uint64_t base = 0ULL; base < n; base += batch_cap) {
        const uint64_t cnt = std::min<uint64_t>(batch_cap, n - base);
        Vector l_vec(lhs_nested.logical_type, static_cast<idx_t>(cnt));
        Vector r_vec(rhs_nested.logical_type, static_cast<idx_t>(cnt));
        CopyNativeNestedSlabToVector(l_slab, base, cnt, l_vec);
        CopyNativeNestedSlabToVector(r_slab, base, cnt, r_vec);

        Vector out_vec(lhs_nested.logical_type, static_cast<idx_t>(cnt));
        for (uint64_t i = 0ULL; i < cnt; ++i) {
            const bool valid = ReadSlabRowValid(cond_slab, base + i);
            const bool take_lhs =
                valid && (cond_slab.raw_bytes[static_cast<size_t>(base + i)] != 0u);
            out_vec.SetValue(static_cast<idx_t>(i),
                             take_lhs ? l_vec.GetValue(static_cast<idx_t>(i))
                                      : r_vec.GetValue(static_cast<idx_t>(i)));
        }
        builder.AppendVector(out_vec, cnt);
    }
    return builder.Finalize(device_id);
}

DeviceColumn ConcatNativeNestedColumnsOnGpu(const DeviceColumn &lhs_nested,
                                            const DeviceColumn &rhs_nested, int32_t device_id) {
    if (lhs_nested.row_count == 0ULL) {
        return ShareColumn(rhs_nested);
    }
    if (rhs_nested.row_count == 0ULL) {
        return ShareColumn(lhs_nested);
    }
    const LogicalType &lt = lhs_nested.logical_type;
    NestedUploadBuilder builder(lt);
    const uint64_t batch_cap = static_cast<uint64_t>(STANDARD_VECTOR_SIZE);
    auto append_col = [&](const DeviceColumn &col) {
        HostColumnSlab slab;
        DownloadNativeNestedSlabToHost(col, 0ULL, col.row_count, device_id, slab);
        for (uint64_t off = 0ULL; off < col.row_count; off += batch_cap) {
            const uint64_t cnt = std::min<uint64_t>(batch_cap, col.row_count - off);
            Vector vec(lt, static_cast<idx_t>(cnt));
            CopyNativeNestedSlabToVector(slab, off, cnt, vec);
            builder.AppendVector(vec, cnt);
        }
    };
    append_col(lhs_nested);
    append_col(rhs_nested);
    return builder.Finalize(device_id);
}

// ============================================================================
// M2 TransientDict (VARCHAR_DICT_TRANSIENT) Bridge Helpers
// ============================================================================

DeviceColumn MaterializeTransientDictToFlatOnGpu(const DeviceColumn &src, int32_t device_id) {
    if (!src.IsTransientDict()) {
        return MaterializeStoreRefToFlatOnGpu(src, device_id);
    }
    if (src.row_count == 0ULL) {
        return AllocateDeviceColumn(src.logical_type, TENZZA_DTYPE_VARCHAR, 0ULL, 0ULL, true,
                                    device_id);
    }

    const StringExprEngineApiTable &sapi = GetStringExprEngineApi();
    if (sapi.dict_materialize_flat != nullptr) {
        const TenzzaColumnView src_view = src.MakeViewAllowIndexed();

        // Convention A: engine allocates output buffers on zeroed dst_flat_out.
        TenzzaColumnView dst_flat;
        std::memset(&dst_flat, 0, sizeof(dst_flat));
        dst_flat.dtype = TENZZA_DTYPE_VARCHAR;
        dst_flat.storage_kind = TENZZA_STORAGE_FLAT;
        dst_flat.row_count = src.row_count;
        int32_t rc = sapi.dict_materialize_flat(&src_view, &dst_flat, device_id);
        if (rc == TENZZA_EXPR_OK && dst_flat.d_offs != nullptr) {
            return AdoptEngineAllocatedFlatVarchar(dst_flat, src.logical_type, device_id);
        }

        // Convention B: caller-allocated offsets/lengths/valid_bits + Mode-A probe/copy.
        if (rc == TENZZA_EXPR_ERR_INVALID_ARG || rc == TENZZA_EXPR_ERR_BUFFER_TOO_SMALL) {
            DeviceColumn dst;
            dst.logical_type = src.logical_type;
            dst.dtype = TENZZA_DTYPE_VARCHAR;
            dst.row_count = src.row_count;
            dst.device_id = device_id;
            dst.storage_kind = TENZZA_STORAGE_FLAT;
            dst.offsets.Allocate((src.row_count + 1ULL) * sizeof(uint32_t), device_id);
            dst.lengths.Allocate(src.row_count * sizeof(uint32_t), device_id);
            dst.valid_bits.Allocate(BitmaskWordCount(src.row_count) * sizeof(uint64_t), device_id);

            TenzzaColumnView probe_v = dst.MakeMutableView();
            probe_v.d_data = nullptr;
            probe_v.byte_count = 0ULL;
            rc = sapi.dict_materialize_flat(&src_view, &probe_v, device_id);
            if (rc == TENZZA_EXPR_OK || rc == TENZZA_EXPR_ERR_BUFFER_TOO_SMALL) {
                const uint64_t total_b = probe_v.byte_count;
                if (total_b > 0xF0000000ULL) {
                    throw FlatVarcharOverflowException(
                        "NATIVE_PLAN_UNAVAILABLE: dict_materialize_flat exceeds 32-bit offset limit");
                }
                dst.data.Allocate(std::max<uint64_t>(16ULL, total_b), device_id);
                dst.byte_count = total_b;
                if (total_b > 0ULL || rc == TENZZA_EXPR_ERR_BUFFER_TOO_SMALL) {
                    TenzzaColumnView copy_v = dst.MakeMutableView();
                    rc = sapi.dict_materialize_flat(&src_view, &copy_v, device_id);
                    if (rc == TENZZA_EXPR_OK) {
                        dst.row_count = copy_v.row_count;
                        dst.byte_count = copy_v.byte_count;
                        dst.has_nulls = (copy_v.has_nulls != 0u);
                        return dst;
                    }
                } else {
                    dst.has_nulls = (probe_v.has_nulls != 0u);
                    return dst;
                }
            }
        }
        if (rc == TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE) {
            throw FlatVarcharOverflowException(
                "NATIVE_PLAN_UNAVAILABLE: dict_materialize_flat exceeds 32-bit offset limit");
        }
        if (rc != TENZZA_EXPR_ERR_UNSUPPORTED) {
            MapExprEngineStatusToDuckDBException(rc, "tenzza_dict_materialize_flat");
        }
    }

    // Pure-GPU fallback: treat dictionary entries as a FLAT VARCHAR table of dict_cardinality rows
    // and gather via d_dict_codes, then intersect with row-level valid_bits.
    DeviceColumn dict_flat;
    dict_flat.logical_type = src.logical_type;
    dict_flat.dtype = TENZZA_DTYPE_VARCHAR;
    dict_flat.row_count = src.dict_cardinality;
    dict_flat.byte_count = src.byte_count;
    dict_flat.has_nulls = !src.dict_valid_bits.Empty();
    dict_flat.device_id = device_id;
    dict_flat.storage_kind = TENZZA_STORAGE_FLAT;
    dict_flat.data = src.data.Share();
    dict_flat.offsets = src.offsets.Share();
    dict_flat.lengths = src.lengths.Share();
    dict_flat.valid_bits = src.dict_valid_bits.Share();

    DeviceColumn flat =
        GatherColumn(dict_flat, reinterpret_cast<const int32_t *>(src.DictCodesPtr()),
                     src.row_count, true, device_id);
    if (src.has_nulls && src.ValidBitsPtr() != nullptr) {
        const PrimitivesApiTable &api = RequirePrimApi();
        DeviceBuffer row_valid_tmp;
        if (!src.valid_bits.Empty()) {
            row_valid_tmp = src.valid_bits.Share();
        } else {
            const uint64_t vbytes = BitmaskWordCount(src.row_count) * sizeof(uint64_t);
            row_valid_tmp.Allocate(vbytes, device_id);
            TenzzaColumnView sv;
            std::memset(&sv, 0, sizeof(sv));
            sv.d_data = const_cast<uint64_t *>(src.ValidBitsPtr());
            sv.row_count = BitmaskWordCount(src.row_count);
            sv.dtype = TENZZA_DTYPE_U64;
            sv.storage_kind = TENZZA_STORAGE_FLAT;
            TenzzaColumnView dv = sv;
            dv.d_data = row_valid_tmp.Data();
            CheckPrimStatus(api.gather(&sv, nullptr, sv.row_count, 0u, &dv, device_id),
                            "MaterializeTransientDict:copy_row_valid");
        }
        if (flat.has_nulls && !flat.valid_bits.Empty()) {
            flat.valid_bits =
                IntersectBitmasksOnGpu(flat.valid_bits, row_valid_tmp, src.row_count, device_id);
        } else {
            flat.valid_bits = std::move(row_valid_tmp);
        }
        flat.has_nulls = true;
    }
    return flat;
}

DeviceColumn CanonicalizeTransientDictOnGpu(const DeviceColumn &src, int32_t device_id) {
    if (!src.IsTransientDict() || src.dict_is_canonical || src.row_count == 0ULL) {
        return ShareColumn(src);
    }
    const StringExprEngineApiTable &sapi = GetStringExprEngineApi();
    if (sapi.dict_canonicalize == nullptr) {
        return MaterializeTransientDictToFlatOnGpu(src, device_id);
    }
    const TenzzaColumnView src_view = src.MakeViewAllowIndexed();
    TenzzaColumnView dst_view;
    std::memset(&dst_view, 0, sizeof(dst_view));
    const int32_t rc = sapi.dict_canonicalize(&src_view, &dst_view, device_id);
    if (rc == TENZZA_EXPR_ERR_UNSUPPORTED) {
        return MaterializeTransientDictToFlatOnGpu(src, device_id);
    }
    if (rc != TENZZA_EXPR_OK) {
        MapExprEngineStatusToDuckDBException(rc, "tenzza_dict_canonicalize");
    }

    DeviceColumn dst;
    dst.logical_type = src.logical_type;
    dst.dtype = TENZZA_DTYPE_VARCHAR;
    dst.row_count = dst_view.row_count;
    dst.byte_count = dst_view.byte_count;
    dst.has_nulls = (dst_view.has_nulls != 0u);
    dst.device_id = device_id;
    dst.storage_kind = TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT;
    dst.dict_cardinality = dst_view.dict_cardinality;
    dst.dict_is_canonical = (dst_view.dict_is_canonical != 0u);
    dst.dict_is_sorted_lex = (dst_view.dict_is_sorted_lex != 0u);

    if (dst_view.d_data != nullptr) {
        dst.data = (dst_view.d_data == src_view.d_data)
                       ? src.data.Share()
                       : DeviceBuffer::Adopt(dst_view.d_data,
                                             std::max<uint64_t>(16ULL, dst_view.byte_count),
                                             device_id);
    }
    if (dst_view.d_offs != nullptr) {
        dst.offsets =
            (dst_view.d_offs == src_view.d_offs)
                ? src.offsets.Share()
                : DeviceBuffer::Adopt(
                      dst_view.d_offs,
                      (static_cast<uint64_t>(dst_view.dict_cardinality) + 1ULL) * sizeof(uint32_t),
                      device_id);
    }
    if (dst_view.d_lens != nullptr && dst_view.dict_cardinality > 0u) {
        dst.lengths = (dst_view.d_lens == src_view.d_lens)
                          ? src.lengths.Share()
                          : DeviceBuffer::Adopt(
                                dst_view.d_lens,
                                static_cast<uint64_t>(dst_view.dict_cardinality) * sizeof(uint32_t),
                                device_id);
    }
    if (dst_view.d_dict_codes != nullptr) {
        if (dst_view.d_dict_codes == src_view.d_dict_codes) {
            dst.dict_codes = src.dict_codes.Share();
            dst.borrowed_dict_codes = src.borrowed_dict_codes;
        } else {
            dst.dict_codes = DeviceBuffer::Adopt(const_cast<uint32_t *>(dst_view.d_dict_codes),
                                                 dst_view.row_count * sizeof(uint32_t), device_id);
        }
    }
    if (dst_view.d_valid_bits != nullptr) {
        if (dst_view.d_valid_bits == src_view.d_valid_bits) {
            dst.valid_bits = src.valid_bits.Share();
            dst.borrowed_valid_bits = src.borrowed_valid_bits;
        } else {
            dst.valid_bits = DeviceBuffer::Adopt(
                dst_view.d_valid_bits, BitmaskWordCount(dst_view.row_count) * sizeof(uint64_t),
                device_id);
        }
    }
    if (dst_view.d_dict_valid_bits != nullptr && dst_view.dict_cardinality > 0u) {
        if (dst_view.d_dict_valid_bits == src_view.d_dict_valid_bits) {
            dst.dict_valid_bits = src.dict_valid_bits.Share();
        } else {
            dst.dict_valid_bits = DeviceBuffer::Adopt(
                const_cast<uint64_t *>(dst_view.d_dict_valid_bits),
                BitmaskWordCount(dst_view.dict_cardinality) * sizeof(uint64_t), device_id);
        }
    }
    return dst;
}

DeviceColumn GatherTransientDictColumnOnGpu(const DeviceColumn &src, const int32_t *d_row_ids,
                                            uint64_t out_rows, bool allow_null_sentinel,
                                            int32_t device_id) {
    if (out_rows == 0ULL) {
        return AllocateDeviceColumn(src.logical_type, TENZZA_DTYPE_VARCHAR, 0ULL, 0ULL, true,
                                    device_id);
    }
    if (src.row_count == 0ULL) {
        if (allow_null_sentinel) {
            return MakeAllNullColumnOnGpu(src.logical_type, out_rows, device_id);
        }
        throw InternalException("GatherTransientDictColumnOnGpu: gather from empty source");
    }
    if (src.DictCodesPtr() == nullptr) {
        DeviceColumn flat = MaterializeTransientDictToFlatOnGpu(src, device_id);
        return GatherColumn(flat, d_row_ids, out_rows, allow_null_sentinel, device_id);
    }

    const PrimitivesApiTable &api = RequirePrimApi();
    DeviceColumn dst;
    dst.logical_type = src.logical_type;
    dst.dtype = TENZZA_DTYPE_VARCHAR;
    dst.row_count = out_rows;
    dst.byte_count = src.byte_count;
    dst.device_id = device_id;
    dst.storage_kind = TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT;
    dst.dict_cardinality = src.dict_cardinality;
    dst.dict_is_canonical = src.dict_is_canonical;
    dst.dict_is_sorted_lex = src.dict_is_sorted_lex;
    dst.data = src.data.Share();
    dst.offsets = src.offsets.Share();
    dst.lengths = src.lengths.Share();
    dst.dict_valid_bits = src.dict_valid_bits.Share();

    dst.dict_codes.Allocate(out_rows * sizeof(uint32_t), device_id);
    const bool need_valid =
        allow_null_sentinel || (src.has_nulls && src.ValidBitsPtr() != nullptr);
    if (need_valid) {
        dst.valid_bits.Allocate(BitmaskWordCount(out_rows) * sizeof(uint64_t), device_id);
    }

    TenzzaColumnView src_codes_v;
    std::memset(&src_codes_v, 0, sizeof(src_codes_v));
    src_codes_v.d_data = const_cast<uint32_t *>(src.DictCodesPtr());
    src_codes_v.d_valid_bits = const_cast<uint64_t *>(src.ValidBitsPtr());
    src_codes_v.row_count = src.row_count;
    src_codes_v.dtype = TENZZA_DTYPE_U32;
    src_codes_v.storage_kind = TENZZA_STORAGE_FLAT;
    src_codes_v.has_nulls = (src.has_nulls && src.ValidBitsPtr() != nullptr) ? 1u : 0u;

    TenzzaColumnView dst_codes_v;
    std::memset(&dst_codes_v, 0, sizeof(dst_codes_v));
    dst_codes_v.d_data = dst.dict_codes.Data();
    dst_codes_v.d_valid_bits = need_valid ? dst.valid_bits.As<uint64_t>() : nullptr;
    dst_codes_v.row_count = out_rows;
    dst_codes_v.dtype = TENZZA_DTYPE_U32;
    dst_codes_v.storage_kind = TENZZA_STORAGE_FLAT;
    dst_codes_v.has_nulls = need_valid ? 1u : 0u;

    CheckPrimStatus(api.gather(&src_codes_v, d_row_ids, out_rows, allow_null_sentinel ? 1u : 0u,
                               &dst_codes_v, device_id),
                    "GatherTransientDictColumnOnGpu:codes");
    dst.has_nulls = src.has_nulls || (dst_codes_v.has_nulls != 0u) || !dst.dict_valid_bits.Empty();
    return dst;
}

DeviceColumn AdoptNativeNestedColumn(const TenzzaColumnView &raw_view,
                                     const LogicalType &logical_type, int32_t device_id,
                                     void (*free_fn)(TenzzaColumnView *, int32_t)) {
    std::shared_ptr<NativeNestedViewOwner> owner(
        new NativeNestedViewOwner(raw_view, device_id, free_fn));
    DeviceColumn col = BorrowNestedViewTree(owner->raw_view, logical_type, device_id, owner);
    if (col.storage_kind == TENZZA_STORAGE_FLAT && col.dtype == TENZZA_DTYPE_VARCHAR &&
        col.row_count > 0ULL && col.lengths.Empty() && !col.offsets.Empty()) {
        EnsureVarcharLengthsOnGpu(col, device_id);
    }
    return col;
}

} // namespace tenzza
} // namespace duckdb
