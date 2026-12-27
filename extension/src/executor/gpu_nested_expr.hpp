#pragma once

#include "abi/string_expr_loader.hpp"
#include "executor/expr_eval_internal.hpp"
#include "executor/gpu_micro_ops.hpp"
#include "executor/operators/fused_stage_op.hpp"
#include "planner/expr_program_lowerer.hpp"
#include "planner/expr_text_format.hpp"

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
}
}
}
