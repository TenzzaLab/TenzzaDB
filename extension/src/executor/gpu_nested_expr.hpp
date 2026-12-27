// SPDX-License-Identifier: Apache-2.0
// Header-only deterministic GPU nested list/array/struct/map expression helpers.
// Strict -std=c++11; all functions inline (zero ODR hazards).
#pragma once

#include "abi/nested_column_bridge.hpp"
#include "abi/string_expr_loader.hpp"
#include "executor/expr_eval_internal.hpp"
#include "executor/gpu_micro_ops.hpp"
#include "executor/operators/fused_stage_op.hpp"
#include "plan/gpu_capability_contract.hpp"
#include "planner/expr_program_lowerer.hpp"
#include "planner/expr_text_format.hpp"
#include "planner/fd_strip_and_rewriters.hpp"

#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"

#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {
namespace nested_expr {
using namespace expr_eval_detail;

inline DeviceColumn Offsets(const DeviceBuffer &buffer, uint64_t count, int32_t dev, uint64_t start = 0) {
    if (buffer.SizeBytes() < (count + start) * sizeof(uint32_t))
        throw InternalException("Incomplete nested offsets");
    std::shared_ptr<DeviceBuffer> owner(new DeviceBuffer(buffer.Share()));
    return gpu_micro::WrapI32Buf(DeviceBuffer::Borrow(owner->As<uint32_t>() + start,
                                  count * sizeof(uint32_t), dev, owner), count, dev);
}

inline DeviceColumn ParentIds(ExecRuntimeState &state, const DeviceColumn &parent, uint64_t count) {
    const auto dev = state.device_id;
    const auto rows = parent.row_count;
    const auto &api = GetPrimitivesApi();
    if (!api.repeat_interleave || rows >= INT32_MAX || count >= INT32_MAX)
        throw NotImplementedException("Nested expansion requires GPU repeat_interleave and 32-bit indices");
    auto starts = Offsets(parent.offsets, rows, dev);
    auto ends = Offsets(parent.offsets, rows, dev, 1);
    auto sizes = gpu_micro::EvalBinaryOp(state, ends, starts, TENZZA_EOP_SUBTRACT, TENZZA_DTYPE_I32, LogicalType::INTEGER);
    auto ids = gpu_micro::MakeArangeI32(state, rows);
    auto expanded = AllocateDeviceColumn(LogicalType::INTEGER, TENZZA_DTYPE_I32, count, 0, false, dev);
    auto input = ids.MakeView(), output = expanded.MakeMutableView();
    CheckPrimStatus(api.repeat_interleave(&input, sizes.data.As<uint32_t>(), count, &output, dev), "nested parent ids");
    state.RecordKernelLaunch(1);
    return expanded;
}

inline DeviceColumn Extract(ExecRuntimeState &state, DeviceColumn parent, idx_t field, DeviceColumn *lookup) {
    const auto dev = state.device_id;
    gpu_micro::EnsureFlatIfRef(parent, dev);
    const auto rows = parent.row_count;
    auto &children = parent.nested_children;
    if (rows >= INT32_MAX || (lookup ? children.size() != 2 : field >= children.size()))
        throw NotImplementedException("Unsupported nested extraction layout");
    auto &values = children[lookup ? 1 : field];
    if (!rows || !values.row_count) return MakeAllNullColumnOnGpu(values.logical_type, rows, dev);
    DeviceColumn indices;
    if (!lookup) {
        if (values.row_count != rows) throw InternalException("Unaligned struct child");
        if (!parent.has_nulls) return ShareColumn(values);
        indices = gpu_micro::MakeArangeI32(state, rows);
    } else {
        auto &keys = children[0];
        const auto count = keys.row_count;
        if (values.row_count != count || lookup->row_count != rows) throw InternalException("Unaligned map operands");
        auto ids = ParentIds(state, parent, count);
        gpu_micro::EnsureFlatIfRef(*lookup, dev);
        auto expanded = GatherColumn(*lookup, ids.data.As<int32_t>(), count, false, dev);
        auto matches = EvalBinaryVmOp(state, TENZZA_EOP_EQUAL, keys, expanded, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
        auto positions = gpu_micro::MakeArangeI32(state, count, 1);
        gpu_micro::GpuProg prog;
        const auto match = prog.In(matches), pos = prog.In(positions);
        auto weights = prog.Run(state, prog.Sel(match, pos, prog.I32(0), TENZZA_DTYPE_I32),
                                TENZZA_DTYPE_I32, LogicalType::INTEGER, true);
        const auto &api = GetPrimitivesApi();
        if (!api.histogram_scatter || !api.device_memset) throw NotImplementedException("Missing GPU map scatter");
        auto slots = AllocateDeviceColumn(LogicalType::BIGINT, TENZZA_DTYPE_I64, rows, 0, false, dev);
        CheckPrimStatus(api.device_memset(slots.data.Data(), 0, rows * sizeof(int64_t), dev), "map slots");
        auto input = weights.MakeView(), output = slots.MakeMutableView();
        CheckPrimStatus(api.histogram_scatter(ids.data.As<uint32_t>(), &input, count, static_cast<uint32_t>(rows),
                                              &output, dev), "map matched positions");
        state.RecordKernelLaunch(2);
        gpu_micro::GpuProg decode;
        const auto slot = decode.In(slots);
        const auto index = decode.Bin(TENZZA_EOP_SUBTRACT, slot, decode.I64(1), TENZZA_DTYPE_I64);
        indices = decode.Run(state, decode.Cast(index, TENZZA_DTYPE_I32), TENZZA_DTYPE_I32, LogicalType::INTEGER, true);
    }
    if (parent.has_nulls) {
        auto missing = EvalUnaryVmOp(state, TENZZA_EOP_IS_NULL, parent, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
        gpu_micro::GpuProg mask;
        const auto absent = mask.In(missing), index = mask.In(indices);
        indices = mask.Run(state, mask.Sel(absent, mask.I32(-1), index, TENZZA_DTYPE_I32),
                           TENZZA_DTYPE_I32, LogicalType::INTEGER, true);
    }
    return GatherColumn(values, indices.data.As<int32_t>(), rows, true, dev);
}

inline DeviceColumn Adopt(ExecRuntimeState &state, int32_t status, fused_stage_op::ScopedRawViewGuard &guard,
                          bool predicate = false) {
    if (status == TENZZA_STRING_ERR_BUFFER_TOO_SMALL)
        throw FlatVarcharOverflowException("NATIVE_PLAN_UNAVAILABLE: nested text exceeds flat offset limit");
    if (status != TENZZA_STRING_OK) MapStringEngineStatusToDuckDBException(status, "nested text");
    state.RecordKernelLaunch(1);
    return fused_stage_op::AdoptRawViewToOwnedColumnOnGpu(guard, predicate ? LogicalType::BOOLEAN : LogicalType::VARCHAR,
        predicate ? TENZZA_DTYPE_BOOL : TENZZA_DTYPE_VARCHAR, state.device_id);
}

inline DeviceColumn Join(ExecRuntimeState &state, std::initializer_list<const DeviceColumn *> parts) {
    const auto concat = GetStringExprEngineApi().string_concat;
    if (!concat) throw NotImplementedException("Missing GPU string concat");
    std::vector<TenzzaColumnView> views;
    for (auto part : parts) views.push_back(part->MakeView());
    fused_stage_op::ScopedRawViewGuard guard(state.device_id);
    const auto status = concat(views.data(), static_cast<uint32_t>(views.size()), 0, nullptr, 0, 0, &guard.view, state.device_id);
    return Adopt(state, status, guard);
}

inline DeviceColumn Escape(ExecRuntimeState &state, const DeviceColumn &text, char symbol) {
    const auto replace = GetStringExprEngineApi().string_replace_split;
    if (!replace) throw NotImplementedException("Missing GPU string replace");
    const char escaped[] = {'\\', symbol};
    auto view = text.MakeView();
    fused_stage_op::ScopedRawViewGuard guard(state.device_id);
    const auto status = replace(&view, TENZZA_REPLACE_ALL, &symbol, 1, escaped, 2, 0, &guard.view, state.device_id);
    return Adopt(state, status, guard);
}

inline DeviceColumn FormatTypedLeafOnGpu(ExecRuntimeState &state, const DeviceColumn &src,
                                         const TenzzaTextFormat &fmt, const StringExprEngineApiTable &api) {
    const int32_t dev = state.device_id;
    DeviceColumn flat = src.IsStoreRef() ? MaterializeStoreRefToFlatOnGpu(src, dev) : ShareColumn(src);
    const TenzzaColumnView sv = flat.MakeView();
    DeviceColumn res = AllocateDeviceColumn(LogicalType::VARCHAR, TENZZA_DTYPE_VARCHAR, flat.row_count, 0ULL, false, dev);
    TenzzaColumnView dv = res.MakeMutableView(); dv.d_data = nullptr;
    const int32_t rc = api.string_cast_typed_to_varchar(&sv, &fmt, &dv, dev);
    if (rc == TENZZA_STRING_ERR_BUFFER_TOO_SMALL) throw FlatVarcharOverflowException("NATIVE_PLAN_UNAVAILABLE: nested text exceeds flat offset limit");
    if (rc == TENZZA_STRING_ERR_UNSUPPORTED_OP) throw NotImplementedException("Unsupported GPU nested text leaf");
    if (rc != TENZZA_STRING_OK) MapStringEngineStatusToDuckDBException(rc, "typed text conversion");
    if (dv.d_data) { try { res.data = DeviceBuffer::Adopt(dv.d_data, dv.byte_count, dev); } catch (...) { GetPrimitivesApi().device_free(dv.d_data, dev); throw; } }
    res.byte_count = dv.byte_count; res.has_nulls = dv.has_nulls != 0u;
    if (res.has_nulls) res.valid_bits = flat.valid_bits.Share();
    state.RecordVariant("str.s2_flat", "string_flat"); state.RecordKernelLaunch(2ULL);
    return res;
}

inline DeviceColumn FormatLeaf(ExecRuntimeState &state, const DeviceColumn &child) {
    const auto dev = state.device_id;
    DeviceColumn text;
    if (child.logical_type.id() == LogicalTypeId::VARCHAR) {
        const auto regex = GetStringRegexNfaEvalFn();
        if (!regex) throw NotImplementedException("Missing GPU nested quoting predicate");
        auto flat = ShareColumn(child);
        gpu_micro::EnsureFlatIfRef(flat, dev);
        static const char pattern[] = R"rx(^$|^[nN][uU][lL][lL]$|^[\x09-\x0d ]|[\x09-\x0d ]$|["'(),:=\[\]{}])rx";
        TenzzaRegexNfaSpec spec{};
        spec.op_mode = TENZZA_REGEX_NFA_MATCHES;
        spec.h_pattern = pattern;
        spec.pattern_len = sizeof(pattern) - 1;
        auto view = flat.MakeView();
        fused_stage_op::ScopedRawViewGuard guard(dev);
        const auto status = regex(&view, &spec, &guard.view, dev);
        auto needs_quotes = Adopt(state, status, guard, true);
        auto escaped = Escape(state, Escape(state, flat, '\\'), '\'');
        auto quote = MakeConstantColumnOnGpu(Value("'"), LogicalType::VARCHAR, 1, dev);
        auto wrapped = Join(state, {&quote, &escaped, &quote});
        text = EvalCaseWhenVmOp(state, needs_quotes, wrapped, flat, LogicalType::VARCHAR);
    } else {
        TenzzaTextFormat format{};
        const auto &api = GetStringExprEngineApi();
        if (!api.string_cast_typed_to_varchar || !ResolveTextFormat(child.logical_type, format))
            throw NotImplementedException("Unsupported GPU nested text leaf");
        text = FormatTypedLeafOnGpu(state, child, format, api);
    }
    if (child.has_nulls) {
        auto missing = EvalUnaryVmOp(state, TENZZA_EOP_IS_NULL, child, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
        text = EvalCaseWhenVarcharLitVmOp(state, missing, &text, true, false, "NULL", false, false, "", LogicalType::VARCHAR);
    }
    return text;
}

inline DeviceColumn Format(ExecRuntimeState &state, DeviceColumn parent) {
    const auto dev = state.device_id;
    gpu_micro::EnsureFlatIfRef(parent, dev);
    const auto rows = parent.row_count;
    if (!rows) return gpu_micro::MakeEmptyColumn(LogicalType::VARCHAR, dev);
    const auto &children = parent.nested_children;
    const auto &type = parent.logical_type;
    const bool is_struct = type.id() == LogicalTypeId::STRUCT, is_map = type.id() == LogicalTypeId::MAP;
    const bool unnamed = is_struct && StructType::IsUnnamed(type);
    const bool list = type.id() == LogicalTypeId::LIST;
    auto literal = [&](const std::string &str) { return MakeConstantColumnOnGpu(Value(str), LogicalType::VARCHAR, 1, dev); };
    auto left = literal(list ? "[" : unnamed ? "(" : "{");
    auto right = literal(list ? "]" : unnamed ? ")" : "}");
    DeviceColumn result;
    if (is_struct) {
        const auto &fields = StructType::GetChildTypes(type);
        if (children.size() != fields.size()) throw InternalException("Incomplete struct fields");
        result = std::move(left);
        for (idx_t field = 0; field < fields.size(); ++field) {
            if (children[field].row_count != rows) throw InternalException("Unaligned struct field");
            std::string label = field ? ", " : "";
            if (!unnamed) {
                label += '\'';
                for (char symbol : fields[field].first) {
                    if (symbol == '\'' || symbol == '\\') label += '\\';
                    label += symbol;
                }
                label += "': ";
            }
            auto prefix = literal(label);
            auto value = FormatLeaf(state, children[field]);
            result = Join(state, {&result, &prefix, &value});
        }
        result = Join(state, {&result, &right});
    } else {
        if (children.size() != (is_map ? 2u : 1u) || children.front().row_count != children.back().row_count)
            throw InternalException("Incomplete collection children");
        const auto count = children.front().row_count;
        if (!count) {
            result = MakeConstantColumnOnGpu(Value(list ? "[]" : "{}"), LogicalType::VARCHAR, rows, dev);
        } else {
            auto ids = ParentIds(state, parent, count);
            auto boundaries = Offsets(parent.offsets, rows + 1, dev);
            auto starts = GatherColumn(boundaries, ids.data.As<int32_t>(), count, false, dev);
            auto positions = gpu_micro::MakeArangeI32(state, count);
            auto first = gpu_micro::EvalCmpOp(state, starts, positions, TENZZA_EOP_EQUAL);
            auto sep = EvalCaseWhenVarcharLitVmOp(state, first, nullptr, true, false, "", true, false, ", ", LogicalType::VARCHAR);
            auto entries = FormatLeaf(state, children.front());
            if (is_map) {
                auto equal = literal("=");
                auto values = FormatLeaf(state, children.back());
                entries = Join(state, {&sep, &entries, &equal, &values});
            } else {
                entries = Join(state, {&sep, &entries});
            }
            auto offsets = Offsets(entries.offsets, count + 1, dev);
            auto grouped = GatherColumn(offsets, boundaries.data.As<int32_t>(), rows + 1, false, dev);
            entries.row_count = rows;
            entries.offsets = std::move(grouped.data);
            entries.lengths = DeviceBuffer();
            EnsureVarcharLengthsOnGpu(entries, dev);
            result = Join(state, {&left, &entries, &right});
        }
    }
    if (parent.has_nulls) {
        auto missing = EvalUnaryVmOp(state, TENZZA_EOP_IS_NULL, parent, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
        result = EvalCaseWhenVarcharLitVmOp(state, missing, &result, true, true, "", false, false, "", LogicalType::VARCHAR);
    }
    return result;
}

inline const CompiledExprNode *GetChildCompiled(const CompiledExprNode &node, size_t idx, const Expression &child_expr) {
    return (idx < node.children.size() && node.children[idx] && node.children[idx]->source_expr == &child_expr)
               ? node.children[idx].get() : nullptr;
}

inline DeviceColumn MakeI32ArangeCol(uint64_t n, int32_t dev) {
    return gpu_micro::WrapI32Buf(MakeArangeI32OnGpu(0LL, n, dev), n, dev);
}

inline DeviceColumn WrapFixedArrayFlatElems(const DeviceColumn &arr, const LogicalType &elem_t, uint64_t total_elems, int32_t dev) {
    DeviceColumn c; c.logical_type = elem_t; c.dtype = arr.fixed_vec_elem_dtype; c.row_count = total_elems;
    c.device_id = dev; c.storage_kind = TENZZA_STORAGE_FLAT; c.data = arr.data.Share();
    if (!arr.nested_children.empty() && arr.nested_children[0].has_nulls &&
        arr.nested_children[0].ValidBitsPtr() != nullptr && arr.nested_children[0].row_count == total_elems) {
        c.has_nulls = true; c.valid_bits = arr.nested_children[0].valid_bits.Share();
        c.borrowed_valid_bits = arr.nested_children[0].borrowed_valid_bits;
    }
    return c;
}

inline bool ExtractListOrArrayElementOnGpu(ExecRuntimeState &state, const DeviceColumn &col, int64_t idx_1based, bool idx_is_null,
                                           const LogicalType &elem_type, const DeviceColumn *parent_null_opt, DeviceColumn &out_col) {
    const LogicalTypeId cid = col.logical_type.id();
    if (cid != LogicalTypeId::ARRAY && cid != LogicalTypeId::LIST) return false;
    const LogicalType &col_elem_t = (cid == LogicalTypeId::ARRAY) ? ArrayType::GetChildType(col.logical_type) : ListType::GetChildType(col.logical_type);
    if (col_elem_t.IsNested() || col_elem_t != elem_type) return false;
    const uint64_t rows = col.row_count; const int32_t dev = state.device_id;
    if (rows == 0ULL) {
        TenzzaDType edt = TENZZA_DTYPE_I64; if (!TryMapLogicalTypeToBridgeDType(elem_type, edt)) return false;
        out_col = AllocateDeviceColumn(elem_type, edt, 0ULL, 0ULL, true, dev); return true;
    }
    if (idx_is_null || idx_1based == 0LL || idx_1based == std::numeric_limits<int64_t>::min()) {
        out_col = MakeAllNullColumnOnGpu(elem_type, rows, dev); return true;
    }
    const uint64_t max_i32 = static_cast<uint64_t>(std::numeric_limits<int32_t>::max());
    const bool has_pnull = col.has_nulls && col.ValidBitsPtr() != nullptr;
    DeviceColumn local_pnull; const DeviceColumn *pnull = nullptr;
    if (has_pnull) {
        if (parent_null_opt) pnull = parent_null_opt;
        else { local_pnull = EvalUnaryVmOp(state, TENZZA_EOP_IS_NULL, col, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL); pnull = &local_pnull; }
    }
    if (col.storage_kind == TENZZA_STORAGE_FIXED_VECTOR) {
        if (cid != LogicalTypeId::ARRAY) return false;
        const uint64_t dim = static_cast<uint64_t>(ArrayType::GetSize(col.logical_type));
        if (dim == 0ULL) return false;
        const uint64_t abs_k = static_cast<uint64_t>(idx_1based > 0LL ? idx_1based : -idx_1based);
        if (abs_k > dim) { out_col = MakeAllNullColumnOnGpu(elem_type, rows, dev); return true; }
        const int64_t idx0 = (idx_1based > 0LL) ? (idx_1based - 1LL) : (static_cast<int64_t>(dim) + idx_1based);
        if (rows > max_i32 / dim) return false;
        const uint64_t elem_bytes = DTypeElementBytes(col.fixed_vec_elem_dtype);
        if (elem_bytes == 0ULL || col.data.Empty() || col.data.SizeBytes() < rows * dim * elem_bytes) return false;
        DeviceColumn flat_view = WrapFixedArrayFlatElems(col, elem_type, rows * dim, dev);
        DeviceColumn arange_col = MakeI32ArangeCol(rows, dev);
        DeviceColumn idx_col;
        if (pnull) {
            fused_stage_op::ExprProgBuilder b(2u, TENZZA_DTYPE_I32);
            const uint8_t r0 = b.Col(0u, 0u, TENZZA_DTYPE_I32), r1 = b.Col(1u, 1u, TENZZA_DTYPE_BOOL);
            const uint8_t r2 = b.ConstI64(2u, TENZZA_DTYPE_I32, static_cast<int64_t>(dim));
            const uint8_t r3 = b.Emit(TENZZA_EOP_MULTIPLY, 3u, r0, r2, 0u, TENZZA_DTYPE_I32);
            const uint8_t r4 = b.ConstI64(4u, TENZZA_DTYPE_I32, idx0);
            const uint8_t r5 = b.Emit(TENZZA_EOP_ADD, 5u, r3, r4, 0u, TENZZA_DTYPE_I32);
            const uint8_t r6 = b.ConstI64(6u, TENZZA_DTYPE_I32, -1LL);
            b.Emit(TENZZA_EOP_CASE_WHEN, 7u, r1, r6, r5, TENZZA_DTYPE_I32);
            idx_col = RunCompiledProgramOnGpu(state, b.prog, {&arange_col, pnull}, LogicalType::INTEGER);
        } else {
            fused_stage_op::ExprProgBuilder b(1u, TENZZA_DTYPE_I32);
            const uint8_t r0 = b.Col(0u, 0u, TENZZA_DTYPE_I32), r1 = b.ConstI64(1u, TENZZA_DTYPE_I32, static_cast<int64_t>(dim));
            const uint8_t r2 = b.Emit(TENZZA_EOP_MULTIPLY, 2u, r0, r1, 0u, TENZZA_DTYPE_I32);
            const uint8_t r3 = b.ConstI64(3u, TENZZA_DTYPE_I32, idx0);
            b.Emit(TENZZA_EOP_ADD, 4u, r2, r3, 0u, TENZZA_DTYPE_I32);
            idx_col = RunCompiledProgramOnGpu(state, b.prog, {&arange_col}, LogicalType::INTEGER);
        }
        out_col = GatherColumn(flat_view, idx_col.data.As<int32_t>(), rows, true, dev); state.RecordKernelLaunch(1ULL); return true;
    }
    if (col.storage_kind == TENZZA_STORAGE_NESTED_LIST) {
        if (col.nested_children.empty() || col.nested_children[0].row_count == 0ULL) { out_col = MakeAllNullColumnOnGpu(elem_type, rows, dev); return true; }
        const DeviceColumn &child = col.nested_children[0];
        const uint64_t abs_k = static_cast<uint64_t>(idx_1based > 0LL ? idx_1based : -idx_1based);
        if (abs_k > child.row_count) { out_col = MakeAllNullColumnOnGpu(elem_type, rows, dev); return true; }
        if (child.row_count > max_i32 || col.offsets.Empty() || col.offsets.SizeBytes() < (rows + 1ULL) * sizeof(uint32_t)) return false;
        std::shared_ptr<DeviceBuffer> offs_owner(new DeviceBuffer(col.offsets.Share()));
        auto wrap_off = [&](uint32_t delta) {
            DeviceColumn o; o.logical_type = LogicalType::INTEGER; o.dtype = TENZZA_DTYPE_I32; o.row_count = rows; o.has_nulls = false;
            o.device_id = dev; o.storage_kind = TENZZA_STORAGE_FLAT;
            o.data = DeviceBuffer::Borrow(offs_owner->As<uint32_t>() + delta, rows * sizeof(uint32_t), dev, offs_owner);
            return o;
        };
        DeviceColumn offs_start = wrap_off(0u), offs_end = wrap_off(1u);
        fused_stage_op::ExprProgBuilder b(pnull ? 3u : 2u, TENZZA_DTYPE_I32);
        const uint8_t r_st = b.Col(0u, 0u, TENZZA_DTYPE_I32), r_en = b.Col(1u, 1u, TENZZA_DTYPE_I32);
        const uint8_t r_len = b.Emit(TENZZA_EOP_SUBTRACT, 2u, r_en, r_st, 0u, TENZZA_DTYPE_I32);
        const uint8_t r_ak = b.ConstI64(3u, TENZZA_DTYPE_I32, static_cast<int64_t>(abs_k));
        const uint8_t r_ib = b.Emit(TENZZA_EOP_LESS_THAN_OR_EQUAL, 4u, r_ak, r_len, 0u, TENZZA_DTYPE_BOOL);
        const uint8_t r_off = b.ConstI64(5u, TENZZA_DTYPE_I32, idx_1based > 0LL ? (idx_1based - 1LL) : idx_1based);
        const uint8_t r_tgt = b.Emit(TENZZA_EOP_ADD, 6u, idx_1based > 0LL ? r_st : r_en, r_off, 0u, TENZZA_DTYPE_I32);
        const uint8_t r_neg1 = b.ConstI64(7u, TENZZA_DTYPE_I32, -1LL);
        const uint8_t r_sel = b.Emit(TENZZA_EOP_CASE_WHEN, 8u, r_ib, r_tgt, r_neg1, TENZZA_DTYPE_I32);
        std::vector<const DeviceColumn *> ins = {&offs_start, &offs_end};
        if (pnull) { const uint8_t r_pn = b.Col(9u, 2u, TENZZA_DTYPE_BOOL); b.Emit(TENZZA_EOP_CASE_WHEN, 10u, r_pn, r_neg1, r_sel, TENZZA_DTYPE_I32); ins.push_back(pnull); }
        DeviceColumn idx_col = RunCompiledProgramOnGpu(state, b.prog, ins, LogicalType::INTEGER);
        out_col = GatherColumn(child, idx_col.data.As<int32_t>(), rows, true, dev); state.RecordKernelLaunch(1ULL); return true;
    }
    return false;
}

inline bool EvalListOrArrayExtractOnGpu(ExecRuntimeState &state, const DeviceTable &input, const BoundFunctionExpression &fn,
                                        const std::string &lname, ExprLoweringSite site, DeviceColumn &out_col, const CompiledExprNode &node) {
    if ((lname != "array_extract" && lname != "list_extract") || fn.children.size() != 2u || !fn.children[0] || !fn.children[1]) return false;
    const Expression *src_expr = plan::detail::UnwrapFixedArrayArg(*fn.children[0]);
    if (!src_expr) src_expr = fn.children[0].get();
    const LogicalType &arg_t = src_expr->return_type; LogicalType elem_t;
    if (arg_t.id() == LogicalTypeId::ARRAY) { if (ArrayType::GetSize(arg_t) == 0u) return false; elem_t = ArrayType::GetChildType(arg_t); }
    else if (arg_t.id() == LogicalTypeId::LIST) elem_t = ListType::GetChildType(arg_t);
    else return false;
    if (elem_t.IsNested() || elem_t != fn.return_type) return false;
    bool idx_null = false; int64_t idx_val = 0LL;
    if (fn.children[1]->return_type.id() == LogicalTypeId::SQLNULL) idx_null = true;
    else if (!ExtractConstInt64Value(*fn.children[1], idx_null, idx_val, &state.exec_ctx.client)) return false;
    const CompiledExprNode *src_cc = (src_expr == fn.children[0].get()) ? GetChildCompiled(node, 0u, *src_expr) : nullptr;
    DeviceColumn col = EvaluateExprOnGpu(state, input, *src_expr, site, src_cc);
    return (col.storage_kind == TENZZA_STORAGE_FIXED_VECTOR || col.storage_kind == TENZZA_STORAGE_NESTED_LIST) &&
           ExtractListOrArrayElementOnGpu(state, col, idx_val, idx_null, elem_t, nullptr, out_col);
}

inline bool CastFixedArrayToListOnGpu(ExecRuntimeState &state, const DeviceColumn &arr, const LogicalType &dst, DeviceColumn &out_col) {
    if (arr.logical_type.id() != LogicalTypeId::ARRAY || dst.id() != LogicalTypeId::LIST) return false;
    const uint64_t dim = static_cast<uint64_t>(ArrayType::GetSize(arr.logical_type));
    const LogicalType &elem_t = ArrayType::GetChildType(arr.logical_type);
    if (dim == 0ULL || elem_t.IsNested() || elem_t != ListType::GetChildType(dst)) return false;
    const uint64_t rows = arr.row_count; const int32_t dev = state.device_id;
    if (arr.storage_kind == TENZZA_STORAGE_NESTED_LIST) {
        DeviceColumn res = ShareColumn(arr); res.logical_type = dst; res.dtype = TENZZA_DTYPE_LIST;
        res.nested_schema_hash = ComputeNestedSchemaHash(dst); out_col = std::move(res); return true;
    }
    if (arr.storage_kind != TENZZA_STORAGE_FIXED_VECTOR) return false;
    if (rows > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) / dim) return false;
    const uint64_t elem_bytes = DTypeElementBytes(arr.fixed_vec_elem_dtype);
    if (rows > 0ULL && (elem_bytes == 0ULL || arr.data.Empty() || arr.data.SizeBytes() < rows * dim * elem_bytes)) return false;
    DeviceColumn res; res.logical_type = dst; res.dtype = TENZZA_DTYPE_LIST; res.row_count = rows;
    res.has_nulls = arr.has_nulls; res.device_id = dev; res.storage_kind = TENZZA_STORAGE_NESTED_LIST;
    res.nested_schema_hash = ComputeNestedSchemaHash(dst);
    if (arr.has_nulls) { res.valid_bits = arr.valid_bits.Share(); res.borrowed_valid_bits = arr.borrowed_valid_bits; }
    if (rows == 0ULL) {
        res.offsets.Allocate(sizeof(uint32_t), dev); res.offsets.Memset(0, sizeof(uint32_t));
        res.nested_children.push_back(AllocateDeviceColumn(elem_t, arr.fixed_vec_elem_dtype, 0ULL, 0ULL, true, dev));
        out_col = std::move(res); return true;
    }
    DeviceColumn arange_col = MakeI32ArangeCol(rows + 1ULL, dev);
    fused_stage_op::ExprProgBuilder b(1u, TENZZA_DTYPE_I32);
    const uint8_t r0 = b.Col(0u, 0u, TENZZA_DTYPE_I32), r1 = b.ConstI64(1u, TENZZA_DTYPE_I32, static_cast<int64_t>(dim));
    b.Emit(TENZZA_EOP_MULTIPLY, 2u, r0, r1, 0u, TENZZA_DTYPE_I32);
    res.offsets = std::move(RunCompiledProgramOnGpu(state, b.prog, {&arange_col}, LogicalType::INTEGER).data);
    res.nested_children.push_back(WrapFixedArrayFlatElems(arr, elem_t, rows * dim, dev));
    out_col = std::move(res); return true;
}

inline bool CastFixedArrayToVarcharOnGpu(ExecRuntimeState &state, const DeviceColumn &arr, const LogicalType &target_type, DeviceColumn &out_col) {
    if (arr.storage_kind != TENZZA_STORAGE_FIXED_VECTOR || arr.logical_type.id() != LogicalTypeId::ARRAY || target_type.id() != LogicalTypeId::VARCHAR) return false;
    const LogicalType &elem_t = ArrayType::GetChildType(arr.logical_type);
    const uint64_t dim = static_cast<uint64_t>(ArrayType::GetSize(arr.logical_type));
    if (dim < 1ULL || dim > 16ULL || elem_t.IsNested() || elem_t.id() == LogicalTypeId::VARCHAR ||
        elem_t.id() == LogicalTypeId::BLOB || elem_t.id() == LogicalTypeId::INTERVAL || !plan::detail::IsNativeGpuCastPair(elem_t, target_type)) return false;
    const StringExprEngineApiTable &sapi = GetStringExprEngineApi();
    if (!sapi.library_loaded || !sapi.string_concat) return false;
    const int32_t dev = state.device_id;
    if (arr.row_count == 0ULL) { out_col = AllocateDeviceColumn(target_type, TENZZA_DTYPE_VARCHAR, 0ULL, 0ULL, true, dev); return true; }
    const bool has_pnull = arr.has_nulls && arr.ValidBitsPtr() != nullptr;
    DeviceColumn parent_null;
    if (has_pnull) parent_null = EvalUnaryVmOp(state, TENZZA_EOP_IS_NULL, arr, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
    std::vector<DeviceColumn> elem_strs; elem_strs.reserve(static_cast<size_t>(dim));
    for (uint64_t j = 0ULL; j < dim; ++j) {
        DeviceColumn elem, estr;
        if (!ExtractListOrArrayElementOnGpu(state, arr, static_cast<int64_t>(j + 1ULL), false, elem_t, has_pnull ? &parent_null : nullptr, elem) ||
            !FormatTextOnGpu(state, elem, LogicalType::VARCHAR, estr)) return false;
        if (estr.IsIndexedStoreRef() || estr.IsTransientDict()) EnsureFlatOnGpu(estr, dev);
        if (estr.has_nulls || estr.IsStoreRef()) {
            DeviceColumn en = EvalUnaryVmOp(state, TENZZA_EOP_IS_NULL, estr, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
            estr = EvalCaseWhenVarcharLitVmOp(state, en, &estr, true, false, "NULL", false, false, std::string(), LogicalType::VARCHAR);
        }
        elem_strs.push_back(std::move(estr));
    }
    DeviceColumn inner;
    if (dim == 1ULL) inner = std::move(elem_strs[0]);
    else {
        std::vector<TenzzaColumnView> ivs; ivs.reserve(elem_strs.size());
        for (size_t j = 0u; j < elem_strs.size(); ++j) ivs.push_back(elem_strs[j].MakeView());
        fused_stage_op::ScopedRawViewGuard irg(dev);
        const int32_t irc = sapi.string_concat(ivs.data(), static_cast<uint32_t>(ivs.size()), 2u, ", ", 2u, 0u, &irg.view, dev);
        if (irc == TENZZA_STRING_ERR_BUFFER_TOO_SMALL) throw FlatVarcharOverflowException("NATIVE_PLAN_UNAVAILABLE: array cast output exceeds 32-bit offset limit");
        if (irc != TENZZA_STRING_OK) MapStringEngineStatusToDuckDBException(irc, "tenzza_string_concat(array_inner)");
        inner = fused_stage_op::AdoptRawViewToOwnedColumnOnGpu(irg, LogicalType::VARCHAR, TENZZA_DTYPE_VARCHAR, dev); state.RecordKernelLaunch(1ULL);
    }
    DeviceColumn lb = MakeConstantColumnOnGpu(Value("["), LogicalType::VARCHAR, 1ULL, dev);
    DeviceColumn rb = MakeConstantColumnOnGpu(Value("]"), LogicalType::VARCHAR, 1ULL, dev);
    TenzzaColumnView wvs[3] = {lb.MakeView(), inner.MakeView(), rb.MakeView()};
    fused_stage_op::ScopedRawViewGuard wrg(dev);
    const int32_t wrc = sapi.string_concat(wvs, 3u, 0u, nullptr, 0u, 0u, &wrg.view, dev);
    if (wrc == TENZZA_STRING_ERR_BUFFER_TOO_SMALL) throw FlatVarcharOverflowException("NATIVE_PLAN_UNAVAILABLE: array cast output exceeds 32-bit offset limit");
    if (wrc != TENZZA_STRING_OK) MapStringEngineStatusToDuckDBException(wrc, "tenzza_string_concat(array_wrap)");
    DeviceColumn wrapped = fused_stage_op::AdoptRawViewToOwnedColumnOnGpu(wrg, target_type, TENZZA_DTYPE_VARCHAR, dev);
    state.RecordVariant("str.concat", "string_concat"); state.RecordKernelLaunch(1ULL);
    if (has_pnull) wrapped = EvalCaseWhenVarcharLitVmOp(state, parent_null, &wrapped, true, true, std::string(), false, false, std::string(), target_type);
    out_col = std::move(wrapped); return true;
}

inline uint32_t BoundListSortFlags(ClientContext &client, const BoundFunctionExpression &fn) {
    for (bool desc : {false, true}) {
        for (bool first : {false, true}) {
            auto func = fn.function; vector<unique_ptr<Expression>> args;
            args.push_back(make_uniq<BoundReferenceExpression>(fn.return_type, 0));
            args.push_back(make_uniq<BoundConstantExpression>(Value(desc ? "DESC" : "ASC")));
            args.push_back(make_uniq<BoundConstantExpression>(Value(first ? "NULLS_FIRST" : "NULLS_LAST")));
            auto candidate = func.bind(client, func, args);
            if (candidate && fn.bind_info->Equals(*candidate)) return gpu_micro::EncodeSortFlags(desc, first);
        }
    }
    throw NotImplementedException("Unsupported bound list_sort ordering");
}

inline DeviceColumn EvalListSortOnGpu(ExecRuntimeState &state, DeviceColumn lists, uint32_t flags) {
    const auto dev = state.device_id; gpu_micro::EnsureFlatIfRef(lists, dev);
    if (!lists.row_count) return lists;
    if (lists.storage_kind != TENZZA_STORAGE_NESTED_LIST || lists.nested_children.size() != 1u ||
        lists.row_count > static_cast<uint64_t>(INT32_MAX) || lists.offsets.SizeBytes() < (lists.row_count + 1ULL) * sizeof(uint32_t))
        throw NotImplementedException("list_sort requires native list offsets");
    auto &child = lists.nested_children[0]; const auto count = child.row_count;
    if (count < 2ULL) return lists;
    if (count > static_cast<uint64_t>(INT32_MAX)) throw OutOfRangeException("list_sort exceeds GPU gather index range");
    gpu_micro::EnsureFlatIfRef(child, dev);
    auto starts = gpu_micro::WrapI32Buf(lists.offsets.Share(), lists.row_count, dev);
    auto positions = gpu_micro::MakeArangeI32(state, count);
    auto segments = AllocateDeviceColumn(LogicalType::INTEGER, TENZZA_DTYPE_I32, count, 0ULL, false, dev);
    auto offsets = starts.MakeView(), indices = positions.MakeView();
    const auto search = GetPrimitivesApi().binary_search;
    if (!search || search(&offsets, &indices, TENZZA_BSEARCH_UPPER_BOUND, segments.data.As<uint32_t>(), dev) != TENZZA_PRIM_OK)
        throw InternalException("[OWNER:EXECUTOR_EXEC] GPU list_sort segment lookup failed");
    state.RecordKernelLaunch(1ULL);
    std::vector<DeviceColumn> keys; keys.push_back(std::move(segments)); keys.push_back(ShareColumn(child));
    uint64_t sorted = 0ULL; gpu_micro::SortKeysToPerm(state, keys, {0u, flags}, count, positions.data.As<uint32_t>(), sorted);
    if (sorted != count) throw InternalException("[OWNER:EXECUTOR_EXEC] GPU list_sort permutation length mismatch");
    child = GatherColumn(child, positions.data.As<int32_t>(), count, false, dev); state.RecordKernelLaunch(1ULL); return lists;
}
}
}
}
