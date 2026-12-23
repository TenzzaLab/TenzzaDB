// SPDX-License-Identifier: Apache-2.0
// Dynamic GPU scalar string, temporal, and math evaluators with per-row
// fallback for complex UTF-8 graphemes. Strict -std=c++11.

#include "executor/dict_propagation.hpp"
#include "executor/expr_eval_internal.hpp"
#include "executor/expr_eval_ext.hpp"
#include "executor/expr_eval.hpp"
#include "abi/column_bridge.hpp"
#include "abi/primitives_loader.hpp"
#include "abi/string_expr_loader.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/exception/conversion_exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/interval.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {
namespace expr_eval_detail {

DeviceColumn ScatterCompactedColumnToMaskOnGpu(ExecRuntimeState &state,
                                               const DeviceColumn &compacted,
                                               const DeviceBuffer &filter_bitmask,
                                               uint64_t total_rows);
DeviceColumn EvaluateLeafNodeViaDuckDBMasked(ExecRuntimeState &state, const DeviceTable &input,
                                             const Expression &orig_expr,
                                             const std::vector<const DeviceColumn *> &child_cols,
                                             const std::vector<LogicalType> &child_types);

namespace {

static const uint64_t kDuckDbNullHashU64 = 0xbf58476d1ce4e5b9ULL;
static const double kDuckDbPiF64 = 3.14159265358979323846;

struct ScopedDynRawViewGuard {
    TenzzaColumnView view;
    int32_t device_id;

    explicit ScopedDynRawViewGuard(int32_t dev_id) : device_id(dev_id) {
        std::memset(&view, 0, sizeof(view));
    }

    ~ScopedDynRawViewGuard() {
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        if (papi.device_free == nullptr) return;
        void *ptrs[4] = {view.d_data, view.d_offs, view.d_lens, view.d_valid_bits};
        for (int i = 0; i < 4; ++i) {
            if (ptrs[i] == nullptr) continue;
            bool dup = false;
            for (int j = 0; j < i; ++j) {
                if (ptrs[j] == ptrs[i]) {
                    dup = true;
                    break;
                }
            }
            if (!dup) (void)papi.device_free(ptrs[i], device_id);
        }
        view.d_data = nullptr;
        view.d_offs = nullptr;
        view.d_lens = nullptr;
        view.d_valid_bits = nullptr;
    }

private:
    ScopedDynRawViewGuard(const ScopedDynRawViewGuard &);
    ScopedDynRawViewGuard &operator=(const ScopedDynRawViewGuard &);
};

DeviceColumn AdoptDynRawViewToColumn(ScopedDynRawViewGuard &raw_guard, const LogicalType &out_ltype,
                                     TenzzaDType out_dtype, int32_t device_id) {
    TenzzaColumnView &raw_view = raw_guard.view;
    const uint64_t rows = raw_view.row_count;
    if (rows == 0ULL) {
        return AllocateDeviceColumn(out_ltype, out_dtype, 0ULL, 0ULL, true, device_id);
    }
    DeviceColumn dst;
    dst.logical_type = out_ltype;
    dst.dtype = out_dtype;
    dst.row_count = rows;
    dst.byte_count = (out_dtype == TENZZA_DTYPE_VARCHAR) ? raw_view.byte_count : 0ULL;
    dst.has_nulls = (raw_view.has_nulls != 0u && raw_view.d_valid_bits != nullptr);
    dst.device_id = device_id;
    dst.storage_kind = TENZZA_STORAGE_FLAT;

    void *p_data = raw_view.d_data;
    void *p_offs = raw_view.d_offs;
    void *p_lens = raw_view.d_lens;
    void *p_valid = raw_view.d_valid_bits;
    raw_view.d_data = nullptr;
    raw_view.d_offs = nullptr;
    raw_view.d_lens = nullptr;
    raw_view.d_valid_bits = nullptr;

    if (out_dtype == TENZZA_DTYPE_VARCHAR) {
        const uint64_t data_bytes = (raw_view.byte_count > 0ULL) ? raw_view.byte_count : 16ULL;
        if (p_data != nullptr) {
            dst.data = DeviceBuffer::Adopt(p_data, data_bytes, device_id);
        } else {
            dst.data.Allocate(16ULL, device_id);
        }
        if (p_offs != nullptr) {
            dst.offsets = DeviceBuffer::Adopt(p_offs, (rows + 1ULL) * sizeof(uint32_t), device_id);
        }
        if (p_lens != nullptr) {
            dst.lengths = DeviceBuffer::Adopt(p_lens, rows * sizeof(uint32_t), device_id);
        } else {
            EnsureVarcharLengthsOnGpu(dst, device_id);
        }
    } else {
        const uint64_t elem_bytes = DTypeElementBytes(out_dtype);
        if (p_data != nullptr) {
            dst.data = DeviceBuffer::Adopt(p_data, rows * elem_bytes, device_id);
        } else {
            dst.data.Allocate(rows * elem_bytes, device_id);
        }
        if (p_offs != nullptr) (void)DeviceBuffer::Adopt(p_offs, 0ULL, device_id);
        if (p_lens != nullptr) (void)DeviceBuffer::Adopt(p_lens, 0ULL, device_id);
    }
    if (p_valid != nullptr) {
        if (dst.has_nulls) {
            dst.valid_bits = DeviceBuffer::Adopt(
                p_valid, BitmaskWordCount(rows) * sizeof(uint64_t), device_id);
        } else {
            (void)DeviceBuffer::Adopt(p_valid, 0ULL, device_id);
        }
    }
    return dst;
}

void MapDynamicInvalidArgOrThrow(int32_t rc, const TenzzaColumnView &view) {
    if (rc == TENZZA_STRING_ERR_INVALID_ARG) {
        if (view.has_nulls == 4u) {
            throw SyntaxException("Invalid LIKE escape or pattern syntax");
        }
        if (view.has_nulls == 3u) {
            throw InvalidInputException("Invalid input argument in GPU scalar function");
        }
        if (view.has_nulls == 2u) {
            throw OutOfRangeException("Scalar argument out of range");
        }
    }
}

bool MatchTimestampDiffExpr(const Expression &expr, const Expression *&ts1_out,
                            const Expression *&ts2_out) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION ||
        expr.return_type.id() != LogicalTypeId::INTERVAL) {
        return false;
    }
    const BoundFunctionExpression &sub = expr.Cast<BoundFunctionExpression>();
    if (sub.function.name != "-" || sub.children.size() != 2u ||
        !sub.children[0] || !sub.children[1]) {
        return false;
    }
    const LogicalTypeId l = sub.children[0]->return_type.id();
    const LogicalTypeId r = sub.children[1]->return_type.id();
    if (!((l == LogicalTypeId::TIMESTAMP && r == LogicalTypeId::TIMESTAMP) ||
          (l == LogicalTypeId::TIMESTAMP_TZ && r == LogicalTypeId::TIMESTAMP_TZ))) {
        return false;
    }
    ts1_out = sub.children[0].get();
    ts2_out = sub.children[1].get();
    return true;
}

DeviceColumn MaskInactiveRowsToNullOnGpu(const DeviceColumn &src, const DeviceTable &input,
                                         int32_t device_id) {
    if (!input.has_filter_bitmask || input.filter_bitmask.Empty() || src.row_count == 0ULL ||
        src.row_count != input.row_count) {
        return ShareColumn(src);
    }
    DeviceColumn out = ShareColumn(src);
    if (out.IsStoreRef() || out.IsTransientDict()) {
        EnsureFlatOnGpu(out, device_id);
    }
    if (out.has_nulls && !out.valid_bits.Empty()) {
        out.valid_bits =
            IntersectBitmasksOnGpu(out.valid_bits, input.filter_bitmask, out.row_count, device_id);
    } else {
        out.valid_bits = input.filter_bitmask.Share();
    }
    out.has_nulls = true;
    return out;
}

// Computes exact checked (ts1 - ts2) microseconds on GPU, rejecting +/-infinity timestamps
// and signed 64-bit subtraction overflow with exact DuckDB exception types.
DeviceColumn EvalCheckedTsDiffMicrosOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                          const DeviceColumn &ts1, const DeviceColumn &ts2) {
    const int64_t kPosInf = std::numeric_limits<int64_t>::max();
    const int64_t kNegInf = -std::numeric_limits<int64_t>::max();
    const uint8_t ov_fl = static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW);

    TenzzaExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.output_dtype = TENZZA_DTYPE_I64;
    prog.num_inputs = 2u;

    // Regs:
    //  0: ts1, 1: ts2, 2: +Inf, 3: -Inf, 4: 0, 5: 1
    //  6: ts1 == +Inf, 7: ts1 == -Inf, 8: ts1_inf
    //  9: ts2 == +Inf, 10: ts2 == -Inf, 11: ts2_inf, 12: any_inf
    //  13: ts1 IS NOT NULL, 14: ts2 IS NOT NULL, 15: both_nn, 16: bad_inf
    //  17: safe_ts1, 18: safe_ts2, 19: delta_us (checked)
    //  20: chk_in = bad_inf ? +Inf : 0, 21: chk_p1 = chk_in + 1 (checked), 22: chk_z = 21 - 21
    //  23: delta_us + chk_z
    SetInstr(prog.instructions[0], TENZZA_EOP_COLUMN, 0, 0, 0, 0, TENZZA_DTYPE_I64);
    SetInstr(prog.instructions[1], TENZZA_EOP_COLUMN, 1, 1, 0, 0, TENZZA_DTYPE_I64);
    SetInstr(prog.instructions[2], TENZZA_EOP_CONSTANT, 2, 0, 0, 0, TENZZA_DTYPE_I64, 0u, 0u,
             kPosInf);
    SetInstr(prog.instructions[3], TENZZA_EOP_CONSTANT, 3, 0, 0, 0, TENZZA_DTYPE_I64, 0u, 0u,
             kNegInf);
    SetInstr(prog.instructions[4], TENZZA_EOP_CONSTANT, 4, 0, 0, 0, TENZZA_DTYPE_I64, 0u, 0u, 0LL);
    SetInstr(prog.instructions[5], TENZZA_EOP_CONSTANT, 5, 0, 0, 0, TENZZA_DTYPE_I64, 0u, 0u, 1LL);

    SetInstr(prog.instructions[6], TENZZA_EOP_EQUAL, 6, 0, 2, 0, TENZZA_DTYPE_BOOL);
    SetInstr(prog.instructions[7], TENZZA_EOP_EQUAL, 7, 0, 3, 0, TENZZA_DTYPE_BOOL);
    SetInstr(prog.instructions[8], TENZZA_EOP_OR, 8, 6, 7, 0, TENZZA_DTYPE_BOOL);
    SetInstr(prog.instructions[9], TENZZA_EOP_EQUAL, 9, 1, 2, 0, TENZZA_DTYPE_BOOL);
    SetInstr(prog.instructions[10], TENZZA_EOP_EQUAL, 10, 1, 3, 0, TENZZA_DTYPE_BOOL);
    SetInstr(prog.instructions[11], TENZZA_EOP_OR, 11, 9, 10, 0, TENZZA_DTYPE_BOOL);
    SetInstr(prog.instructions[12], TENZZA_EOP_OR, 12, 8, 11, 0, TENZZA_DTYPE_BOOL);

    SetInstr(prog.instructions[13], TENZZA_EOP_IS_NOT_NULL, 13, 0, 0, 0, TENZZA_DTYPE_BOOL);
    SetInstr(prog.instructions[14], TENZZA_EOP_IS_NOT_NULL, 14, 1, 0, 0, TENZZA_DTYPE_BOOL);
    SetInstr(prog.instructions[15], TENZZA_EOP_AND, 15, 13, 14, 0, TENZZA_DTYPE_BOOL);
    SetInstr(prog.instructions[16], TENZZA_EOP_AND, 16, 15, 12, 0, TENZZA_DTYPE_BOOL);

    // Mask infinite rows to 0 before checked subtract so bad_inf check runs uniformly,
    // while keeping NULL propagation from original ts1/ts2 intact via reg 19.
    SetInstr(prog.instructions[17], TENZZA_EOP_CASE_WHEN, 17, 16, 4, 0, TENZZA_DTYPE_I64);
    SetInstr(prog.instructions[18], TENZZA_EOP_CASE_WHEN, 18, 16, 4, 1, TENZZA_DTYPE_I64);
    SetInstr(prog.instructions[19], TENZZA_EOP_SUBTRACT, 19, 17, 18, 0, TENZZA_DTYPE_I64, ov_fl);
    SetInstr(prog.instructions[20], TENZZA_EOP_CASE_WHEN, 20, 16, 2, 4, TENZZA_DTYPE_I64);
    SetInstr(prog.instructions[21], TENZZA_EOP_ADD, 21, 20, 5, 0, TENZZA_DTYPE_I64, ov_fl);
    SetInstr(prog.instructions[22], TENZZA_EOP_SUBTRACT, 22, 21, 21, 0, TENZZA_DTYPE_I64);
    SetInstr(prog.instructions[23], TENZZA_EOP_ADD, 23, 19, 22, 0, TENZZA_DTYPE_I64);

    prog.num_instructions = 24u;
    prog.output_reg = 23u;
    prog.max_live_regs = 24u;

    DeviceColumn ts1_m = MaskInactiveRowsToNullOnGpu(ts1, input, state.device_id);
    DeviceColumn ts2_m = MaskInactiveRowsToNullOnGpu(ts2, input, state.device_id);
    std::vector<const DeviceColumn *> ins;
    ins.push_back(&ts1_m);
    ins.push_back(&ts2_m);
    try {
        return RunCompiledProgramOnGpu(state, prog, ins, LogicalType::BIGINT);
    } catch (const OutOfRangeException &) {
        // Distinguish infinite-timestamp subtraction from signed i64 overflow on error path.
        TenzzaExprProgramDesc inf_prog;
        std::memset(&inf_prog, 0, sizeof(inf_prog));
        for (uint16_t i = 0u; i <= 16u; ++i) {
            inf_prog.instructions[i] = prog.instructions[i];
        }
        SetInstr(inf_prog.instructions[17], TENZZA_EOP_IS_TRUE, 17, 16, 0, 0, TENZZA_DTYPE_BOOL);
        inf_prog.num_instructions = 18u;
        inf_prog.output_reg = 17u;
        inf_prog.output_dtype = TENZZA_DTYPE_BOOL;
        inf_prog.num_inputs = 2u;
        inf_prog.max_live_regs = 18u;
        DeviceColumn bad = RunCompiledProgramOnGpu(state, inf_prog, ins, LogicalType::BOOLEAN);
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        if (papi.HasCorePrimitives() && papi.select_nonzero != nullptr && bad.row_count > 0ULL &&
            bad.row_count <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
            DeviceBuffer ids(bad.row_count * sizeof(uint32_t), state.device_id);
            uint64_t inf_cnt = 0ULL;
            if (papi.select_nonzero(bad.data.As<uint8_t>(), nullptr, bad.row_count,
                                    ids.As<uint32_t>(), &inf_cnt,
                                    state.device_id) == TENZZA_PRIM_OK &&
                inf_cnt > 0ULL) {
                throw InvalidInputException("Cannot subtract infinite timestamps");
            }
        }
        throw ConversionException("Timestamp difference is out of bounds");
    }
}

bool TryIntervalNormalizedTotalMicros(const interval_t &iv, int64_t &out_micros) {
    int64_t rm = 0LL;
    int64_t rd = 0LL;
    int64_t ru = 0LL;
    iv.Normalize(rm, rd, ru);
    const bool all_nonneg = (rm >= 0LL && rd >= 0LL && ru >= 0LL);
    const bool all_nonpos = (rm <= 0LL && rd <= 0LL && ru <= 0LL);
    if (!all_nonneg && !all_nonpos) {
        return false;
    }
    return Interval::TryGetMicro(iv, out_micros);
}

DeviceColumn EvalEpochMsOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                              const DeviceColumn &src, LogicalTypeId src_tid) {
    TenzzaExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.output_dtype = TENZZA_DTYPE_I64;
    prog.num_inputs = 1u;

    if (src_tid == LogicalTypeId::TIME) {
        SetInstr(prog.instructions[0], TENZZA_EOP_COLUMN, 0, 0, 0, 0, TENZZA_DTYPE_I64);
        SetInstr(prog.instructions[1], TENZZA_EOP_CONSTANT, 1, 0, 0, 0, TENZZA_DTYPE_I64, 0u, 0u,
                 1000LL);
        SetInstr(prog.instructions[2], TENZZA_EOP_INT_DIV, 2, 0, 1, 0, TENZZA_DTYPE_I64);
        prog.num_instructions = 3u;
        prog.output_reg = 2u;
        prog.max_live_regs = 3u;
    } else if (src_tid == LogicalTypeId::DATE) {
        const uint8_t ov_fl = static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW);
        SetInstr(prog.instructions[0], TENZZA_EOP_COLUMN, 0, 0, 0, 0, TENZZA_DTYPE_I32);
        SetInstr(prog.instructions[1], TENZZA_EOP_EXTRACT_YEAR, 1, 0, 0, 0, TENZZA_DTYPE_I64, 0u,
                 static_cast<uint8_t>(TENZZA_DTYPE_I32));
        SetInstr(prog.instructions[2], TENZZA_EOP_BIT_XOR, 2, 1, 1, 0, TENZZA_DTYPE_I64);
        SetInstr(prog.instructions[3], TENZZA_EOP_CAST, 3, 0, 0, 0, TENZZA_DTYPE_I64, 0u,
                 static_cast<uint8_t>(TENZZA_DTYPE_I32));
        SetInstr(prog.instructions[4], TENZZA_EOP_ADD, 4, 3, 2, 0, TENZZA_DTYPE_I64);
        SetInstr(prog.instructions[5], TENZZA_EOP_CONSTANT, 5, 0, 0, 0, TENZZA_DTYPE_I64, 0u, 0u,
                 86400000LL);
        SetInstr(prog.instructions[6], TENZZA_EOP_MULTIPLY, 6, 4, 5, 0, TENZZA_DTYPE_I64, ov_fl);
        prog.num_instructions = 7u;
        prog.output_reg = 6u;
        prog.max_live_regs = 7u;
    } else {
        // TIMESTAMP / TIMESTAMP_TZ: +/-INT64_MAX (+/-infinity) -> NULL; else truncating x / 1000.
        const int64_t kPosInf = std::numeric_limits<int64_t>::max();
        const int64_t kNegInf = -std::numeric_limits<int64_t>::max();
        SetInstr(prog.instructions[0], TENZZA_EOP_COLUMN, 0, 0, 0, 0, TENZZA_DTYPE_I64);
        SetInstr(prog.instructions[1], TENZZA_EOP_CONSTANT, 1, 0, 0, 0, TENZZA_DTYPE_I64, 0u, 0u,
                 kPosInf);
        SetInstr(prog.instructions[2], TENZZA_EOP_CONSTANT, 2, 0, 0, 0, TENZZA_DTYPE_I64, 0u, 0u,
                 kNegInf);
        SetInstr(prog.instructions[3], TENZZA_EOP_CONSTANT, 3, 0, 0, 0, TENZZA_DTYPE_I64,
                 static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CONST_NULL));
        SetInstr(prog.instructions[4], TENZZA_EOP_EQUAL, 4, 0, 1, 0, TENZZA_DTYPE_BOOL);
        SetInstr(prog.instructions[5], TENZZA_EOP_EQUAL, 5, 0, 2, 0, TENZZA_DTYPE_BOOL);
        SetInstr(prog.instructions[6], TENZZA_EOP_OR, 6, 4, 5, 0, TENZZA_DTYPE_BOOL);
        SetInstr(prog.instructions[7], TENZZA_EOP_CASE_WHEN, 7, 6, 3, 0, TENZZA_DTYPE_I64);
        SetInstr(prog.instructions[8], TENZZA_EOP_CONSTANT, 8, 0, 0, 0, TENZZA_DTYPE_I64, 0u, 0u,
                 1000LL);
        SetInstr(prog.instructions[9], TENZZA_EOP_INT_DIV, 9, 7, 8, 0, TENZZA_DTYPE_I64);
        prog.num_instructions = 10u;
        prog.output_reg = 9u;
        prog.max_live_regs = 10u;
    }

    DeviceColumn src_m = MaskInactiveRowsToNullOnGpu(src, input, state.device_id);
    std::vector<const DeviceColumn *> ins(1u, &src_m);
    return RunCompiledProgramOnGpu(state, prog, ins, LogicalType::BIGINT);
}

DeviceColumn EvalFloatClassPredOnGpu(ExecRuntimeState &state, const DeviceColumn &src,
                                     const std::string &lname, LogicalTypeId src_tid) {
    TenzzaExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.output_dtype = TENZZA_DTYPE_BOOL;
    prog.num_inputs = 1u;

    if (src_tid == LogicalTypeId::FLOAT || src_tid == LogicalTypeId::DOUBLE) {
        const bool is_f32 = (src_tid == LogicalTypeId::FLOAT);
        const uint8_t dt = static_cast<uint8_t>(is_f32 ? TENZZA_DTYPE_F32 : TENZZA_DTYPE_F64);
        auto make_flt_bits = [&](double d) -> int64_t {
            if (is_f32) {
                const float f = static_cast<float>(d);
                uint32_t u32 = 0u;
                std::memcpy(&u32, &f, sizeof(u32));
                return static_cast<int64_t>(static_cast<uint64_t>(u32));
            }
            int64_t i64 = 0LL;
            std::memcpy(&i64, &d, sizeof(i64));
            return i64;
        };
        SetInstr(prog.instructions[0], TENZZA_EOP_COLUMN, 0, 0, 0, 0, dt);
        if (lname == "isnan") {
            const int64_t nan_b = make_flt_bits(std::numeric_limits<double>::quiet_NaN());
            SetInstr(prog.instructions[1], TENZZA_EOP_CONSTANT, 1, 0, 0, 0, dt, 0u, 0u, nan_b);
            SetInstr(prog.instructions[2], TENZZA_EOP_EQUAL, 2, 0, 1, 0, TENZZA_DTYPE_BOOL);
            prog.num_instructions = 3u;
            prog.output_reg = 2u;
            prog.max_live_regs = 3u;
        } else if (lname == "isinf") {
            const int64_t pinf_b = make_flt_bits(std::numeric_limits<double>::infinity());
            const int64_t ninf_b = make_flt_bits(-std::numeric_limits<double>::infinity());
            SetInstr(prog.instructions[1], TENZZA_EOP_CONSTANT, 1, 0, 0, 0, dt, 0u, 0u, pinf_b);
            SetInstr(prog.instructions[2], TENZZA_EOP_CONSTANT, 2, 0, 0, 0, dt, 0u, 0u, ninf_b);
            SetInstr(prog.instructions[3], TENZZA_EOP_EQUAL, 3, 0, 1, 0, TENZZA_DTYPE_BOOL);
            SetInstr(prog.instructions[4], TENZZA_EOP_EQUAL, 4, 0, 2, 0, TENZZA_DTYPE_BOOL);
            SetInstr(prog.instructions[5], TENZZA_EOP_OR, 5, 3, 4, 0, TENZZA_DTYPE_BOOL);
            prog.num_instructions = 6u;
            prog.output_reg = 5u;
            prog.max_live_regs = 6u;
        } else {
            // isfinite: (x > -Inf) AND (x < +Inf). Under Float/DoubleTotalOrderKey,
            // -Inf < finite < +Inf < canonical NaN, so NaN and +/-Inf evaluate FALSE.
            const int64_t pinf_b = make_flt_bits(std::numeric_limits<double>::infinity());
            const int64_t ninf_b = make_flt_bits(-std::numeric_limits<double>::infinity());
            SetInstr(prog.instructions[1], TENZZA_EOP_CONSTANT, 1, 0, 0, 0, dt, 0u, 0u, ninf_b);
            SetInstr(prog.instructions[2], TENZZA_EOP_CONSTANT, 2, 0, 0, 0, dt, 0u, 0u, pinf_b);
            SetInstr(prog.instructions[3], TENZZA_EOP_GREATER_THAN, 3, 0, 1, 0, TENZZA_DTYPE_BOOL);
            SetInstr(prog.instructions[4], TENZZA_EOP_LESS_THAN, 4, 0, 2, 0, TENZZA_DTYPE_BOOL);
            SetInstr(prog.instructions[5], TENZZA_EOP_AND, 5, 3, 4, 0, TENZZA_DTYPE_BOOL);
            prog.num_instructions = 6u;
            prog.output_reg = 5u;
            prog.max_live_regs = 6u;
        }
    } else {
        // DATE (I32) or TIMESTAMP/TIMESTAMPTZ (I64) infinity test: +/-max.
        const bool is_date = (src_tid == LogicalTypeId::DATE);
        const uint8_t dt = static_cast<uint8_t>(is_date ? TENZZA_DTYPE_I32 : TENZZA_DTYPE_I64);
        const int64_t pos_inf = is_date ? static_cast<int64_t>(std::numeric_limits<int32_t>::max())
                                        : std::numeric_limits<int64_t>::max();
        const int64_t neg_inf = -pos_inf;
        SetInstr(prog.instructions[0], TENZZA_EOP_COLUMN, 0, 0, 0, 0, dt);
        SetInstr(prog.instructions[1], TENZZA_EOP_CONSTANT, 1, 0, 0, 0, dt, 0u, 0u, pos_inf);
        SetInstr(prog.instructions[2], TENZZA_EOP_CONSTANT, 2, 0, 0, 0, dt, 0u, 0u, neg_inf);
        SetInstr(prog.instructions[3], TENZZA_EOP_EQUAL, 3, 0, 1, 0, TENZZA_DTYPE_BOOL);
        SetInstr(prog.instructions[4], TENZZA_EOP_EQUAL, 4, 0, 2, 0, TENZZA_DTYPE_BOOL);
        SetInstr(prog.instructions[5], TENZZA_EOP_OR, 5, 3, 4, 0, TENZZA_DTYPE_BOOL);
        if (lname == "isinf") {
            prog.num_instructions = 6u;
            prog.output_reg = 5u;
            prog.max_live_regs = 6u;
        } else {
            SetInstr(prog.instructions[6], TENZZA_EOP_NOT, 6, 5, 0, 0, TENZZA_DTYPE_BOOL);
            prog.num_instructions = 7u;
            prog.output_reg = 6u;
            prog.max_live_regs = 7u;
        }
    }
    std::vector<const DeviceColumn *> ins(1u, &src);
    return RunCompiledProgramOnGpu(state, prog, ins, LogicalType::BOOLEAN);
}

} // namespace

bool IsDynamicIntArgType(const LogicalType &t) {
    switch (t.id()) {
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::UTINYINT:
    case LogicalTypeId::USMALLINT:
    case LogicalTypeId::UINTEGER:
    case LogicalTypeId::UBIGINT:
        return true;
    default:
        return false;
    }
}

bool TryRunDynamicStringOpOnGpu(ExecRuntimeState &state, const DeviceTable &input, uint8_t mode,
                                const std::vector<const DeviceColumn *> &arg_cols,
                                const LogicalType &out_ltype, TenzzaDType out_dtype,
                                const char *variant_tag, DeviceColumn &out_col,
                                uint32_t sep_len = 0u, bool allow_store_ref_retry = true) {
    const StringExprEngineApiTable &sapi = GetStringExprEngineApi();
    if (!sapi.library_loaded || sapi.string_concat == nullptr) return false;
    if (input.row_count == 0ULL) {
        out_col = AllocateDeviceColumn(out_ltype, out_dtype, 0ULL, 0ULL, true, state.device_id);
        return true;
    }

    auto invoke = [&](bool force_flat_varchar, int32_t &rc_out,
                      ScopedDynRawViewGuard &guard_out) -> void {
        std::vector<DeviceColumn> mat_holders;
        mat_holders.reserve(arg_cols.size());
        std::vector<TenzzaColumnView> views;
        views.reserve(arg_cols.size() + 1u);
        for (size_t i = 0; i < arg_cols.size(); ++i) {
            const DeviceColumn *col = arg_cols[i];
            const bool need_flat =
                (col->dtype != TENZZA_DTYPE_VARCHAR && col->IsStoreRef()) ||
                col->IsIndexedStoreRef() ||
                (force_flat_varchar && col->dtype == TENZZA_DTYPE_VARCHAR &&
                 (col->IsStoreRef() || col->IsTransientDict()));
            if (need_flat) {
                mat_holders.push_back(MaterializeStoreRefToFlatOnGpu(*col, state.device_id));
                col = &mat_holders.back();
            }
            views.push_back(col->MakeView());
        }
        const bool use_mask = input.has_filter_bitmask && !input.filter_bitmask.Empty();
        if (use_mask) {
            TenzzaColumnView mv;
            std::memset(&mv, 0, sizeof(mv));
            mv.dtype = TENZZA_DTYPE_BOOL;
            mv.storage_kind = TENZZA_STORAGE_FLAT;
            mv.row_count = input.row_count;
            mv.has_nulls = 1u;
            mv.d_valid_bits = input.filter_bitmask.As<uint64_t>();
            views.push_back(mv);
        }
        rc_out = sapi.string_concat(views.data(), static_cast<uint32_t>(views.size()), mode,
                                    nullptr, sep_len, use_mask ? 1u : 0u, &guard_out.view,
                                    state.device_id);
    };

    ScopedDynRawViewGuard raw_guard(state.device_id);
    int32_t rc = TENZZA_STRING_OK;
    invoke(false, rc, raw_guard);
    if (allow_store_ref_retry && rc == TENZZA_STRING_ERR_UNSUPPORTED_OP) {
        bool any_compressed_str = false;
        for (size_t i = 0; i < arg_cols.size(); ++i) {
            if (arg_cols[i]->dtype == TENZZA_DTYPE_VARCHAR &&
                (arg_cols[i]->IsStoreRef() || arg_cols[i]->IsTransientDict())) {
                any_compressed_str = true;
                break;
            }
        }
        if (any_compressed_str) {
            ScopedDynRawViewGuard retry_guard(state.device_id);
            invoke(true, rc, retry_guard);
            if (rc == TENZZA_STRING_OK) {
                out_col = AdoptDynRawViewToColumn(retry_guard, out_ltype, out_dtype,
                                                  state.device_id);
                state.RecordVariant(variant_tag, "string_dynamic");
                state.RecordKernelLaunch(1ULL);
                return true;
            }
            MapDynamicInvalidArgOrThrow(rc, retry_guard.view);
        }
    }
    MapDynamicInvalidArgOrThrow(rc, raw_guard.view);
    if (rc == TENZZA_STRING_ERR_UNSUPPORTED_OP) return false;
    if (rc == TENZZA_STRING_ERR_BUFFER_TOO_SMALL) {
        throw FlatVarcharOverflowException(
            "NATIVE_PLAN_UNAVAILABLE: tenzza_string_concat dynamic op: output exceeds 32-bit offset limit");
    }
    if (rc != TENZZA_STRING_OK) {
        MapStringEngineStatusToDuckDBException(rc, "tenzza_string_concat_dynamic");
    }
    out_col = AdoptDynRawViewToColumn(raw_guard, out_ltype, out_dtype, state.device_id);
    state.RecordVariant(variant_tag, "string_dynamic");
    state.RecordKernelLaunch(1ULL);
    return true;
}

bool ParseLikePatternWithEscapeOnHost(const std::string &pattern, const std::string &escape_str,
                                      bool negated, bool collation_is_non_binary,
                                      bool case_insensitive, LoweredStringOp &out_op,
                                      int32_t &fail_code, std::string &error) {
    if (collation_is_non_binary) {
        fail_code = static_cast<int32_t>(TENZZA_STRING_ERR_NON_BINARY_COLLATION);
        error = "UNSUPPORTED_COLLATION: LIKE requires binary VARCHAR collation";
        return false;
    }
    if (escape_str.size() > 1u) {
        fail_code = static_cast<int32_t>(TENZZA_STRING_ERR_UNSUPPORTED_OP);
        error = "LIKE escape string length > 1 requires row-level evaluation";
        return false;
    }
    const bool has_esc_byte =
        (escape_str.size() == 1u) || (pattern.find('\0') != std::string::npos);
    if (!has_esc_byte) {
        return ExprProgramLowerer::ParseLikePattern(pattern, negated, false, out_op, fail_code,
                                                    error, case_insensitive);
    }
    const char esc_ch = escape_str.empty() ? '\0' : escape_str[0];
    if (esc_ch == '%' && pattern.find('%') != std::string::npos) {
        // DuckDB TemplatedLikeOperator skips trailing '%' after end-of-string even when escape=='%'.
        fail_code = static_cast<int32_t>(TENZZA_STRING_ERR_UNSUPPORTED_OP);
        error = "LIKE ESCAPE '%' requires row-level evaluation";
        return false;
    }
    std::string eff_pat = pattern;
    if (case_insensitive) {
        if (static_cast<uint8_t>(esc_ch) >= 0x80u || PatternHasNonAsciiBytes(pattern)) {
            fail_code = static_cast<int32_t>(TENZZA_STRING_ERR_UNSUPPORTED_OP);
            error = "non-ASCII ILIKE ESCAPE requires UTF-8 lowercasing";
            return false;
        }
        // DuckDB ILikeOperatorFunction lowercases pattern BEFORE applying unchanged escape_char.
        for (size_t i = 0u; i < eff_pat.size(); ++i) {
            const unsigned char c = static_cast<unsigned char>(eff_pat[i]);
            if (c >= 'A' && c <= 'Z') {
                eff_pat[i] = static_cast<char>(c + ('a' - 'A'));
            }
        }
    }

    struct LikeTok {
        uint8_t ch;
        bool is_pct;
        bool is_under;
    };
    std::vector<LikeTok> toks;
    toks.reserve(eff_pat.size());
    for (size_t i = 0u; i < eff_pat.size();) {
        if (eff_pat[i] == esc_ch) {
            if (i + 1u >= eff_pat.size()) {
                // Fail closed so runtime row-level evaluation matches DuckDB empty-row vs SyntaxException.
                fail_code = static_cast<int32_t>(TENZZA_STRING_ERR_UNSUPPORTED_OP);
                error = "LIKE pattern ends with escape character";
                return false;
            }
            LikeTok t;
            t.ch = static_cast<uint8_t>(eff_pat[i + 1u]);
            t.is_pct = false;
            t.is_under = false;
            toks.push_back(t);
            i += 2u;
        } else if (eff_pat[i] == '%') {
            LikeTok t;
            t.ch = static_cast<uint8_t>('%');
            t.is_pct = true;
            t.is_under = false;
            toks.push_back(t);
            ++i;
        } else if (eff_pat[i] == '_') {
            LikeTok t;
            t.ch = static_cast<uint8_t>('_');
            t.is_pct = false;
            t.is_under = true;
            toks.push_back(t);
            ++i;
        } else {
            LikeTok t;
            t.ch = static_cast<uint8_t>(eff_pat[i]);
            t.is_pct = false;
            t.is_under = false;
            toks.push_back(t);
            ++i;
        }
    }

    out_op = LoweredStringOp();
    out_op.has_like_desc = true;
    out_op.like_desc.negated = negated ? 1u : 0u;
    out_op.like_desc.collation_is_non_binary = 0u;
    out_op.like_desc.case_insensitive = case_insensitive ? 1u : 0u;
    out_op.like_desc.anchored_start = (!toks.empty() && toks.front().is_pct) ? 0u : 1u;
    out_op.like_desc.anchored_end = (!toks.empty() && toks.back().is_pct) ? 0u : 1u;

    uint32_t segs = 0u;
    bool has_under = false;
    for (size_t pos = 0u; pos < toks.size();) {
        while (pos < toks.size() && toks[pos].is_pct) ++pos;
        if (pos >= toks.size()) break;
        size_t end = pos;
        while (end < toks.size() && !toks[end].is_pct) {
            if (toks[end].is_under) has_under = true;
            ++end;
        }
        if (segs >= TENZZA_STRING_LIKE_MAX_SEGMENTS) {
            fail_code = static_cast<int32_t>(TENZZA_STRING_ERR_UNSUPPORTED_OP);
            error = "LIKE pattern exceeds TENZZA_STRING_LIKE_MAX_SEGMENTS";
            return false;
        }
        out_op.like_desc.seg_offsets[segs] = static_cast<uint32_t>(out_op.pattern_storage.size());
        out_op.like_desc.seg_lengths[segs] = static_cast<uint32_t>(end - pos);
        for (size_t k = pos; k < end; ++k) {
            out_op.pattern_storage.push_back(toks[k].ch);
            out_op.wildcard_storage.push_back(toks[k].is_under ? 1u : 0u);
        }
        ++segs;
        pos = end;
    }
    out_op.like_desc.num_segments = segs;
    out_op.has_wildcard = has_under;
    out_op.SyncPointers();

    if (!has_under && segs == 1u) {
        if (out_op.like_desc.anchored_start && out_op.like_desc.anchored_end) {
            out_op.op_kind = case_insensitive ? TENZZA_STR_OP_LIKE_MULTI_PERCENT
                                              : (negated ? TENZZA_STR_OP_NEQ : TENZZA_STR_OP_EQ);
        } else if (out_op.like_desc.anchored_start) {
            out_op.op_kind = TENZZA_STR_OP_PREFIX;
        } else if (out_op.like_desc.anchored_end) {
            out_op.op_kind = TENZZA_STR_OP_SUFFIX;
        } else {
            out_op.op_kind = TENZZA_STR_OP_CONTAINS;
        }
    } else {
        out_op.op_kind = TENZZA_STR_OP_LIKE_MULTI_PERCENT;
    }
    fail_code = static_cast<int32_t>(TENZZA_STRING_OK);
    error.clear();
    return true;
}

DeviceColumn EvalReverseWithPerRowFallbackOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                                const BoundFunctionExpression &fn,
                                                const DeviceColumn &src) {
    std::vector<const DeviceColumn *> args(1u, &src);
    DeviceColumn res;
    if (TryRunDynamicStringOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_REVERSE),
                                   args, fn.return_type, TENZZA_DTYPE_VARCHAR, "str.reverse", res,
                                   0u, false)) {
        res.logical_type = fn.return_type;
        return res;
    }

    const uint64_t n = input.row_count;
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    const StringExprEngineApiTable &sapi = GetStringExprEngineApi();
    if (src.row_count == n && n > 0ULL &&
        n <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) &&
        papi.HasCorePrimitives() && papi.select_nonzero != nullptr &&
        sapi.library_loaded && sapi.string_case_when != nullptr) {
        DeviceColumn eff_src = ShareColumn(src);
        DeviceColumn unsup_bool;
        if (TryRunDynamicStringOpOnGpu(
                state, input, static_cast<uint8_t>(TENZZA_STR_DYN_REVERSE_UNSUP_MASK), args,
                LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL, "str.reverse_unsup_mask", unsup_bool, 0u,
                false)) {
            DeviceBuffer unsup_ids(n * sizeof(uint32_t), state.device_id);
            uint64_t unsup_count = 0ULL;
            CheckPrimStatus(papi.select_nonzero(unsup_bool.data.As<uint8_t>(), nullptr, n,
                                                unsup_ids.As<uint32_t>(), &unsup_count,
                                                state.device_id),
                            "reverse per-row fallback selection");
            state.RecordKernelLaunch(1ULL);

            // If a compressed column triggered many unsup rows (e.g. >2 KiB FSST rows),
            // materialize flat once and retry GPU reverse + unsup mask.
            if (unsup_count > 65536ULL && (eff_src.IsStoreRef() || eff_src.IsTransientDict())) {
                eff_src = MaterializeStoreRefToFlatOnGpu(eff_src, state.device_id);
                std::vector<const DeviceColumn *> flat_args(1u, &eff_src);
                if (TryRunDynamicStringOpOnGpu(state, input,
                                               static_cast<uint8_t>(TENZZA_STR_DYN_REVERSE),
                                               flat_args, fn.return_type, TENZZA_DTYPE_VARCHAR,
                                               "str.reverse", res, 0u, false)) {
                    res.logical_type = fn.return_type;
                    return res;
                }
                if (TryRunDynamicStringOpOnGpu(
                        state, input, static_cast<uint8_t>(TENZZA_STR_DYN_REVERSE_UNSUP_MASK),
                        flat_args, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL,
                        "str.reverse_unsup_mask", unsup_bool, 0u, false)) {
                    CheckPrimStatus(papi.select_nonzero(unsup_bool.data.As<uint8_t>(), nullptr, n,
                                                        unsup_ids.As<uint32_t>(), &unsup_count,
                                                        state.device_id),
                                    "reverse per-row fallback selection (flat)");
                    state.RecordKernelLaunch(1ULL);
                }
            }

            if (unsup_count == 0ULL) {
                std::vector<const DeviceColumn *> retry_args(1u, &eff_src);
                if (TryRunDynamicStringOpOnGpu(state, input,
                                               static_cast<uint8_t>(TENZZA_STR_DYN_REVERSE),
                                               retry_args, fn.return_type, TENZZA_DTYPE_VARCHAR,
                                               "str.reverse", res, 0u, true)) {
                    res.logical_type = fn.return_type;
                    return res;
                }
            } else if (unsup_count < n) {
                DeviceColumn safe_bool = EvalUnaryVmOp(state, TENZZA_EOP_NOT, unsup_bool,
                                                       LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
                DeviceBuffer safe_mask = PackBoolColumnToBitmaskOnGpu(safe_bool, state.device_id);
                if (input.has_filter_bitmask && !input.filter_bitmask.Empty()) {
                    safe_mask = IntersectBitmasksOnGpu(safe_mask, input.filter_bitmask, n,
                                                       state.device_id);
                }
                DeviceTable safe_tbl;
                safe_tbl.row_count = n;
                safe_tbl.device_id = state.device_id;
                safe_tbl.has_filter_bitmask = true;
                safe_tbl.filter_bitmask = safe_mask.Share();

                std::vector<const DeviceColumn *> safe_args(1u, &eff_src);
                DeviceColumn gpu_safe_res;
                if (TryRunDynamicStringOpOnGpu(state, safe_tbl,
                                               static_cast<uint8_t>(TENZZA_STR_DYN_REVERSE),
                                               safe_args, fn.return_type, TENZZA_DTYPE_VARCHAR,
                                               "str.reverse_safe_gpu", gpu_safe_res, 0u, false)) {
                    DeviceColumn unsup_src = GatherColumn(
                        eff_src, reinterpret_cast<const int32_t *>(unsup_ids.As<uint32_t>()),
                        unsup_count, false, state.device_id);
                    state.RecordKernelLaunch(1ULL);
                    unsup_ids.Reset();

                    std::vector<const DeviceColumn *> cpu_args(1u, &unsup_src);
                    std::vector<LogicalType> cpu_types(1u, fn.children[0]->return_type);
                    DeviceColumn cpu_compact =
                        EvaluateLeafNodeViaDuckDB(state, fn, cpu_args, cpu_types);

                    DeviceBuffer unsup_bits =
                        PackBoolColumnToBitmaskOnGpu(unsup_bool, state.device_id);
                    DeviceColumn cpu_scattered =
                        ScatterCompactedColumnToMaskOnGpu(state, cpu_compact, unsup_bits, n);

                    const TenzzaColumnView cond_v = unsup_bool.MakeView();
                    const TenzzaColumnView then_v = cpu_scattered.MakeView();
                    const TenzzaColumnView else_v = gpu_safe_res.MakeView();
                    ScopedDynRawViewGuard merged_guard(state.device_id);
                    const int32_t mrc = sapi.string_case_when(
                        &cond_v, &then_v, 1u, &else_v, n, &merged_guard.view, state.device_id);
                    if (mrc == TENZZA_STRING_OK) {
                        DeviceColumn merged = AdoptDynRawViewToColumn(
                            merged_guard, fn.return_type, TENZZA_DTYPE_VARCHAR, state.device_id);
                        merged.logical_type = fn.return_type;
                        state.RecordVariant("str.reverse_hybrid_merge", "string_case_when");
                        state.RecordKernelLaunch(1ULL);
                        return merged;
                    }
                    if (mrc == TENZZA_STRING_ERR_BUFFER_TOO_SMALL) {
                        throw FlatVarcharOverflowException(
                            "NATIVE_PLAN_UNAVAILABLE: reverse merge exceeds 32-bit offset limit");
                    }
                }
            }
        }
    }

    std::vector<LogicalType> types(1u, fn.children[0]->return_type);
    return EvaluateLeafNodeViaDuckDBMasked(state, input, fn, args, types);
}

bool TryEvalDynamicLikeOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                             const BoundFunctionExpression &fn, const std::string &lname,
                             ExprLoweringSite site, DeviceColumn &out_col) {
    const bool is_2arg = (lname == "~~" || lname == "!~~" || lname == "~~*" || lname == "!~~*");
    const bool is_3arg = (lname == "like_escape" || lname == "not_like_escape" ||
                          lname == "ilike_escape" || lname == "not_ilike_escape");
    if (!is_2arg && !is_3arg) return false;
    if (fn.return_type.id() != LogicalTypeId::BOOLEAN) return false;
    if ((is_2arg && fn.children.size() != 2u) || (is_3arg && fn.children.size() != 3u)) {
        return false;
    }
    for (size_t i = 0u; i < fn.children.size(); ++i) {
        if (!fn.children[i]) return false;
        const LogicalTypeId tid = fn.children[i]->return_type.id();
        if (tid != LogicalTypeId::VARCHAR && tid != LogicalTypeId::SQLNULL) return false;
        if (tid == LogicalTypeId::VARCHAR) {
            CheckNonBinaryCollationInTypeOrThrow(fn.children[i]->return_type);
        }
    }
    const bool is_neg = (lname == "!~~" || lname == "!~~*" || lname == "not_like_escape" ||
                         lname == "not_ilike_escape");
    const bool is_ci = (lname == "~~*" || lname == "!~~*" || lname == "ilike_escape" ||
                        lname == "not_ilike_escape");

    // Fast path for constant pattern + constant active escape via S1/S2 string engine.
    if (is_3arg) {
        bool pat_null = false;
        bool esc_null = false;
        std::string pat;
        std::string esc;
        if (TryExtractConstString(*fn.children[1], pat_null, pat) &&
            TryExtractConstString(*fn.children[2], esc_null, esc)) {
            if (pat_null || esc_null) {
                out_col = MakeAllNullColumnOnGpu(LogicalType::BOOLEAN, input.row_count,
                                                 state.device_id);
                return true;
            }
            if (esc.size() <= 1u) {
                DeviceColumn hay = EvaluateExprOnGpu(state, input, *fn.children[0], site);
                if (hay.logical_type.id() == LogicalTypeId::SQLNULL) {
                    out_col = MakeAllNullColumnOnGpu(LogicalType::BOOLEAN, input.row_count,
                                                     state.device_id);
                    return true;
                }
                if (is_ci && PatternHasNonAsciiBytes(pat)) {
                    if (esc.empty() || static_cast<uint8_t>(esc[0]) < 0x80u) {
                        const std::string low_pat = Utf8LowerPattern(pat);
                        LoweredStringOp cs_sop;
                        int32_t pfail = 0;
                        std::string perr;
                        if (ParseLikePatternWithEscapeOnHost(low_pat, esc, is_neg, false, false,
                                                             cs_sop, pfail, perr)) {
                            DeviceColumn low_hay;
                            if (EvaluateUnicodeLowerOnGpu(state, hay, low_hay)) {
                                out_col = EvaluateStringOpOnGpu(state, cs_sop, low_hay);
                                return true;
                            }
                        }
                    }
                } else {
                    LoweredStringOp sop;
                    int32_t pfail = 0;
                    std::string perr;
                    if (ParseLikePatternWithEscapeOnHost(pat, esc, is_neg, false, is_ci, sop,
                                                         pfail, perr)) {
                        out_col = EvaluateStringOpOnGpu(state, sop, hay);
                        return true;
                    }
                }
            }
        }
    }

    // General dynamic GPU LIKE / ILIKE (supports dynamic pattern, dynamic escape, >16 segments,
    // trailing escape SyntaxException, and Unicode ILIKE via GPU UTF-8 lowercase).
    for (size_t i = 0u; i < fn.children.size(); ++i) {
        if (fn.children[i]->return_type.id() == LogicalTypeId::SQLNULL) {
            out_col = MakeAllNullColumnOnGpu(LogicalType::BOOLEAN, input.row_count,
                                             state.device_id);
            return true;
        }
    }
    DeviceColumn hay = EvaluateExprOnGpu(state, input, *fn.children[0], site);
    DeviceColumn pat = EvaluateExprOnGpu(state, input, *fn.children[1], site);
    DeviceColumn esc;
    std::vector<const DeviceColumn *> args;
    args.push_back(&hay);
    args.push_back(&pat);
    if (is_3arg) {
        esc = EvaluateExprOnGpu(state, input, *fn.children[2], site);
        args.push_back(&esc);
    }

    const uint8_t dmode =
        is_ci ? static_cast<uint8_t>(is_neg ? TENZZA_STR_DYN_NOT_ILIKE_2COL
                                            : TENZZA_STR_DYN_ILIKE_2COL)
              : static_cast<uint8_t>(is_neg ? TENZZA_STR_DYN_NOT_LIKE_2COL
                                            : TENZZA_STR_DYN_LIKE_2COL);
    if (TryRunDynamicStringOpOnGpu(state, input, dmode, args, LogicalType::BOOLEAN,
                                   TENZZA_DTYPE_BOOL, "str.dynamic_like", out_col)) {
        return true;
    }

    // Non-ASCII UTF-8 ILIKE fallback: GPU-lowercase hay & pat, keep escape unchanged, then
    // run exact case-sensitive dynamic LIKE on GPU (mirrors DuckDB ILikeOperatorFunction).
    if (is_ci) {
        DeviceColumn low_hay;
        DeviceColumn low_pat;
        if (EvaluateUnicodeLowerOnGpu(state, hay, low_hay) &&
            EvaluateUnicodeLowerOnGpu(state, pat, low_pat)) {
            std::vector<const DeviceColumn *> cs_args;
            cs_args.push_back(&low_hay);
            cs_args.push_back(&low_pat);
            if (is_3arg) cs_args.push_back(&esc);
            const uint8_t cs_mode = static_cast<uint8_t>(is_neg ? TENZZA_STR_DYN_NOT_LIKE_2COL
                                                                : TENZZA_STR_DYN_LIKE_2COL);
            if (TryRunDynamicStringOpOnGpu(state, input, cs_mode, cs_args, LogicalType::BOOLEAN,
                                           TENZZA_DTYPE_BOOL, "str.dynamic_ilike_utf8", out_col)) {
                return true;
            }
        }
    }
    return false;
}

bool TryEvalDynamicSplitPartOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                  const Expression &src_expr, const Expression &delim_expr,
                                  const Expression &idx_expr, const LogicalType &out_ltype,
                                  bool coalesce_nulls_to_empty, ExprLoweringSite site,
                                  DeviceColumn &out_col) {
    if (out_ltype.id() != LogicalTypeId::VARCHAR) return false;
    if (src_expr.return_type.id() != LogicalTypeId::VARCHAR &&
        src_expr.return_type.id() != LogicalTypeId::SQLNULL) {
        return false;
    }
    if (delim_expr.return_type.id() != LogicalTypeId::VARCHAR &&
        delim_expr.return_type.id() != LogicalTypeId::SQLNULL) {
        return false;
    }
    if (!IsDynamicIntArgType(idx_expr.return_type) &&
        idx_expr.return_type.id() != LogicalTypeId::SQLNULL) {
        return false;
    }
    CheckNonBinaryCollationInTypeOrThrow(src_expr.return_type);
    CheckNonBinaryCollationInTypeOrThrow(delim_expr.return_type);
    CheckNonBinaryCollationInTypeOrThrow(out_ltype);

    if (src_expr.return_type.id() == LogicalTypeId::SQLNULL ||
        idx_expr.return_type.id() == LogicalTypeId::SQLNULL ||
        (!coalesce_nulls_to_empty && delim_expr.return_type.id() == LogicalTypeId::SQLNULL)) {
        out_col = coalesce_nulls_to_empty
                      ? MakeConstantColumnOnGpu(Value(""), out_ltype, input.row_count,
                                                state.device_id)
                      : MakeAllNullColumnOnGpu(out_ltype, input.row_count, state.device_id);
        return true;
    }

    DeviceColumn src = EvaluateExprOnGpu(state, input, src_expr, site);
    DeviceColumn delim =
        (delim_expr.return_type.id() == LogicalTypeId::SQLNULL)
            ? MakeAllNullColumnOnGpu(LogicalType::VARCHAR, 1ULL, state.device_id)
            : EvaluateExprOnGpu(state, input, delim_expr, site);
    DeviceColumn idx = EvaluateExprOnGpu(state, input, idx_expr, site);

    std::vector<const DeviceColumn *> args;
    args.push_back(&src);
    args.push_back(&delim);
    args.push_back(&idx);
    if (TryRunDynamicStringOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_SPLIT_PART),
                                   args, out_ltype, TENZZA_DTYPE_VARCHAR, "str.dynamic_split_part",
                                   out_col, coalesce_nulls_to_empty ? 1u : 0u)) {
        out_col.logical_type = out_ltype;
        return true;
    }
    return false;
}

bool TryEvalDynamicReplaceOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                const BoundFunctionExpression &fn, ExprLoweringSite site,
                                DeviceColumn &out_col) {
    if (fn.children.size() != 3u || fn.return_type.id() != LogicalTypeId::VARCHAR) return false;
    CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
    for (size_t i = 0u; i < 3u; ++i) {
        if (!fn.children[i]) return false;
        const LogicalTypeId tid = fn.children[i]->return_type.id();
        if (tid == LogicalTypeId::SQLNULL) {
            out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
            return true;
        }
        if (tid != LogicalTypeId::VARCHAR) return false;
        CheckNonBinaryCollationInTypeOrThrow(fn.children[i]->return_type);
    }
    DeviceColumn src = EvaluateExprOnGpu(state, input, *fn.children[0], site);
    DeviceColumn from_c = EvaluateExprOnGpu(state, input, *fn.children[1], site);
    DeviceColumn to_c = EvaluateExprOnGpu(state, input, *fn.children[2], site);
    std::vector<const DeviceColumn *> args;
    args.push_back(&src);
    args.push_back(&from_c);
    args.push_back(&to_c);
    if (TryRunDynamicStringOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_REPLACE),
                                   args, fn.return_type, TENZZA_DTYPE_VARCHAR,
                                   "str.dynamic_replace", out_col)) {
        out_col.logical_type = fn.return_type;
        return true;
    }
    return false;
}

bool TryEvalDynamicScalarFuncOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                   const BoundFunctionExpression &fn, const std::string &lname,
                                   ExprLoweringSite site, DeviceColumn &out_col) {
    // 1. Dynamic / Unicode-fallback TRIM, LTRIM, RTRIM (1-arg or 2-arg).
    if ((lname == "trim" || lname == "btrim" || lname == "ltrim" || lname == "rtrim") &&
        (fn.children.size() == 1u || fn.children.size() == 2u) &&
        fn.return_type.id() == LogicalTypeId::VARCHAR) {
        CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
        for (size_t i = 0u; i < fn.children.size(); ++i) {
            if (!fn.children[i]) return false;
            const LogicalTypeId tid = fn.children[i]->return_type.id();
            if (tid == LogicalTypeId::SQLNULL) {
                out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
                return true;
            }
            if (tid != LogicalTypeId::VARCHAR) return false;
            CheckNonBinaryCollationInTypeOrThrow(fn.children[i]->return_type);
        }
        DeviceColumn src = EvaluateExprOnGpu(state, input, *fn.children[0], site);
        DeviceColumn chars;
        std::vector<const DeviceColumn *> args;
        args.push_back(&src);
        if (fn.children.size() == 2u) {
            chars = EvaluateExprOnGpu(state, input, *fn.children[1], site);
            args.push_back(&chars);
        }
        const uint8_t dmode =
            (lname == "ltrim")
                ? static_cast<uint8_t>(TENZZA_STR_DYN_LTRIM)
                : ((lname == "rtrim") ? static_cast<uint8_t>(TENZZA_STR_DYN_RTRIM)
                                      : static_cast<uint8_t>(TENZZA_STR_DYN_TRIM));
        if (TryRunDynamicStringOpOnGpu(state, input, dmode, args, fn.return_type,
                                       TENZZA_DTYPE_VARCHAR, "str.dynamic_trim", out_col)) {
            out_col.logical_type = fn.return_type;
            return true;
        }
        return false;
    }

    // 2. LPAD / RPAD(str, len, pad) -> VARCHAR (UTF-8 codepoint padding/truncation).
    if ((lname == "lpad" || lname == "rpad") && fn.children.size() == 3u &&
        fn.return_type.id() == LogicalTypeId::VARCHAR && fn.children[0] && fn.children[1] &&
        fn.children[2]) {
        CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
        const LogicalTypeId t0 = fn.children[0]->return_type.id();
        const LogicalTypeId t1 = fn.children[1]->return_type.id();
        const LogicalTypeId t2 = fn.children[2]->return_type.id();
        if (t0 == LogicalTypeId::SQLNULL || t1 == LogicalTypeId::SQLNULL ||
            t2 == LogicalTypeId::SQLNULL) {
            out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
            return true;
        }
        if (t0 == LogicalTypeId::VARCHAR && IsDynamicIntArgType(fn.children[1]->return_type) &&
            t2 == LogicalTypeId::VARCHAR) {
            CheckNonBinaryCollationInTypeOrThrow(fn.children[0]->return_type);
            CheckNonBinaryCollationInTypeOrThrow(fn.children[2]->return_type);
            DeviceColumn src = EvaluateExprOnGpu(state, input, *fn.children[0], site);
            DeviceColumn len_c = EvaluateExprOnGpu(state, input, *fn.children[1], site);
            DeviceColumn pad_c = EvaluateExprOnGpu(state, input, *fn.children[2], site);
            std::vector<const DeviceColumn *> args;
            args.push_back(&src);
            args.push_back(&len_c);
            args.push_back(&pad_c);
            const uint8_t dmode = (lname == "lpad") ? static_cast<uint8_t>(TENZZA_STR_DYN_LPAD)
                                                    : static_cast<uint8_t>(TENZZA_STR_DYN_RPAD);
            if (TryRunDynamicStringOpOnGpu(state, input, dmode, args, fn.return_type,
                                           TENZZA_DTYPE_VARCHAR, "str.dynamic_pad", out_col)) {
                out_col.logical_type = fn.return_type;
                return true;
            }
        }
        return false;
    }

    // 3. TRANSLATE(str, from, to) -> VARCHAR (ASCII fast path + full UTF-8).
    if (lname == "translate" && fn.children.size() == 3u &&
        fn.return_type.id() == LogicalTypeId::VARCHAR && fn.children[0] && fn.children[1] &&
        fn.children[2]) {
        CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
        for (size_t i = 0u; i < 3u; ++i) {
            const LogicalTypeId tid = fn.children[i]->return_type.id();
            if (tid == LogicalTypeId::SQLNULL) {
                out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
                return true;
            }
            if (tid != LogicalTypeId::VARCHAR) return false;
            CheckNonBinaryCollationInTypeOrThrow(fn.children[i]->return_type);
        }
        DeviceColumn src = EvaluateExprOnGpu(state, input, *fn.children[0], site);
        DeviceColumn from_c = EvaluateExprOnGpu(state, input, *fn.children[1], site);
        DeviceColumn to_c = EvaluateExprOnGpu(state, input, *fn.children[2], site);
        std::vector<const DeviceColumn *> args;
        args.push_back(&src);
        args.push_back(&from_c);
        args.push_back(&to_c);
        if (TryRunDynamicStringOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_TRANSLATE),
                                       args, fn.return_type, TENZZA_DTYPE_VARCHAR,
                                       "str.dynamic_translate", out_col)) {
            out_col.logical_type = fn.return_type;
            return true;
        }
        return false;
    }

    // 4. ASCII / UNICODE(str) -> INTEGER.
    if ((lname == "ascii" || lname == "unicode") && fn.children.size() == 1u && fn.children[0] &&
        fn.return_type.id() == LogicalTypeId::INTEGER) {
        const LogicalTypeId tid = fn.children[0]->return_type.id();
        if (tid == LogicalTypeId::SQLNULL) {
            out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
            return true;
        }
        if (tid == LogicalTypeId::VARCHAR) {
            CheckNonBinaryCollationInTypeOrThrow(fn.children[0]->return_type);
            DeviceColumn src = EvaluateExprOnGpu(state, input, *fn.children[0], site);
            std::vector<const DeviceColumn *> args(1u, &src);
            const uint8_t dmode = (lname == "ascii") ? static_cast<uint8_t>(TENZZA_STR_DYN_ASCII)
                                                     : static_cast<uint8_t>(TENZZA_STR_DYN_UNICODE);
            if (TryRunDynamicStringOpOnGpu(state, input, dmode, args, fn.return_type,
                                           TENZZA_DTYPE_I32, "str.dynamic_ascii_unicode",
                                           out_col)) {
                out_col.logical_type = fn.return_type;
                return true;
            }
        }
        return false;
    }

    // 5. CHR(codepoint) -> VARCHAR.
    if (lname == "chr" && fn.children.size() == 1u && fn.children[0] &&
        fn.return_type.id() == LogicalTypeId::VARCHAR) {
        CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
        const LogicalTypeId tid = fn.children[0]->return_type.id();
        if (tid == LogicalTypeId::SQLNULL) {
            out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
            return true;
        }
        if (IsDynamicIntArgType(fn.children[0]->return_type)) {
            DeviceColumn cp_c = EvaluateExprOnGpu(state, input, *fn.children[0], site);
            std::vector<const DeviceColumn *> args(1u, &cp_c);
            if (TryRunDynamicStringOpOnGpu(state, input, static_cast<uint8_t>(TENZZA_STR_DYN_CHR),
                                           args, fn.return_type, TENZZA_DTYPE_VARCHAR,
                                           "str.dynamic_chr", out_col)) {
                out_col.logical_type = fn.return_type;
                return true;
            }
        }
        return false;
    }

    // 6. BIT_LENGTH(VARCHAR) -> BIGINT (= byte_len * 8).
    if (lname == "bit_length" && fn.children.size() == 1u && fn.children[0] &&
        fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
        fn.return_type.id() == LogicalTypeId::BIGINT) {
        CheckNonBinaryCollationInTypeOrThrow(fn.children[0]->return_type);
        DeviceColumn src = EvaluateExprOnGpu(state, input, *fn.children[0], site);
        LoweredStringOp sop;
        sop.op_kind = TENZZA_STR_OP_STRLEN_BYTES;
        DeviceColumn blen = EvaluateStringOpOnGpu(state, sop, src);
        TenzzaExprProgramDesc prog;
        std::memset(&prog, 0, sizeof(prog));
        prog.num_instructions = 3u;
        prog.output_reg = 2u;
        prog.output_dtype = TENZZA_DTYPE_I64;
        prog.num_inputs = 1u;
        prog.max_live_regs = 3u;
        SetInstr(prog.instructions[0], TENZZA_EOP_COLUMN, 0, 0, 0, 0, TENZZA_DTYPE_I64);
        SetInstr(prog.instructions[1], TENZZA_EOP_CONSTANT, 1, 0, 0, 0, TENZZA_DTYPE_I64, 0u, 0u,
                 8LL);
        SetInstr(prog.instructions[2], TENZZA_EOP_MULTIPLY, 2, 0, 1, 0, TENZZA_DTYPE_I64);
        std::vector<const DeviceColumn *> ins(1u, &blen);
        out_col = RunCompiledProgramOnGpu(state, prog, ins, fn.return_type);
        return true;
    }

    // 7. MD5(VARCHAR|BLOB) -> VARCHAR (32-char lowercase hex).
    if (lname == "md5" && fn.children.size() == 1u && fn.children[0] &&
        fn.return_type.id() == LogicalTypeId::VARCHAR) {
        CheckNonBinaryCollationInTypeOrThrow(fn.return_type);
        const LogicalTypeId tid = fn.children[0]->return_type.id();
        if (tid == LogicalTypeId::SQLNULL) {
            out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
            return true;
        }
        if (tid == LogicalTypeId::VARCHAR || tid == LogicalTypeId::BLOB) {
            if (tid == LogicalTypeId::VARCHAR) {
                CheckNonBinaryCollationInTypeOrThrow(fn.children[0]->return_type);
            }
            DeviceColumn src = EvaluateExprOnGpu(state, input, *fn.children[0], site);
            if (src.dtype == TENZZA_DTYPE_VARCHAR) {
                std::vector<const DeviceColumn *> args(1u, &src);
                if (TryRunDynamicStringOpOnGpu(state, input,
                                               static_cast<uint8_t>(TENZZA_STR_DYN_MD5), args,
                                               fn.return_type, TENZZA_DTYPE_VARCHAR,
                                               "str.dynamic_md5", out_col)) {
                    out_col.logical_type = fn.return_type;
                    return true;
                }
            }
        }
        return false;
    }

    // 8. HASH(VARCHAR|BLOB) -> UBIGINT (DuckDB HashBytes; NULL -> 0xbf58476d1ce4e5b9ULL).
    if (lname == "hash" && fn.children.size() == 1u && fn.children[0] &&
        fn.return_type.id() == LogicalTypeId::UBIGINT) {
        const LogicalTypeId tid = fn.children[0]->return_type.id();
        if (tid == LogicalTypeId::SQLNULL) {
            out_col = MakeConstantColumnOnGpu(Value::UBIGINT(kDuckDbNullHashU64), fn.return_type,
                                              input.row_count, state.device_id);
            return true;
        }
        if (tid == LogicalTypeId::VARCHAR || tid == LogicalTypeId::BLOB) {
            if (tid == LogicalTypeId::VARCHAR) {
                CheckNonBinaryCollationInTypeOrThrow(fn.children[0]->return_type);
            }
            DeviceColumn src = EvaluateExprOnGpu(state, input, *fn.children[0], site);
            if (src.dtype == TENZZA_DTYPE_VARCHAR) {
                std::vector<const DeviceColumn *> args(1u, &src);
                if (TryRunDynamicStringOpOnGpu(state, input,
                                               static_cast<uint8_t>(TENZZA_STR_DYN_HASH_STR), args,
                                               fn.return_type, TENZZA_DTYPE_U64,
                                               "str.dynamic_hash", out_col)) {
                    out_col.logical_type = fn.return_type;
                    return true;
                }
            }
        }
        return false;
    }

    // 9. EPOCH_MS(TIMESTAMP|TIMESTAMP_TZ|DATE|TIME) -> BIGINT.
    if (lname == "epoch_ms" && fn.children.size() == 1u && fn.children[0] &&
        fn.return_type.id() == LogicalTypeId::BIGINT) {
        const LogicalTypeId cid = fn.children[0]->return_type.id();
        if (cid == LogicalTypeId::SQLNULL) {
            out_col = MakeAllNullColumnOnGpu(fn.return_type, input.row_count, state.device_id);
            return true;
        }
        if (cid == LogicalTypeId::TIMESTAMP || cid == LogicalTypeId::TIMESTAMP_TZ ||
            cid == LogicalTypeId::DATE || cid == LogicalTypeId::TIME) {
            DeviceColumn child = EvaluateExprOnGpu(state, input, *fn.children[0], site);
            out_col = EvalEpochMsOnGpu(state, input, child, cid);
            return true;
        }
        return false;
    }

    // 10. IEEE-754 & temporal predicates: ISNAN, ISINF, ISFINITE.
    if ((lname == "isnan" || lname == "isinf" || lname == "isfinite") &&
        fn.children.size() == 1u && fn.children[0] &&
        fn.return_type.id() == LogicalTypeId::BOOLEAN) {
        const LogicalTypeId cid = fn.children[0]->return_type.id();
        if (cid == LogicalTypeId::SQLNULL) {
            out_col = MakeAllNullColumnOnGpu(LogicalType::BOOLEAN, input.row_count,
                                             state.device_id);
            return true;
        }
        const bool ok_type =
            (cid == LogicalTypeId::FLOAT || cid == LogicalTypeId::DOUBLE) ||
            (lname != "isnan" &&
             (cid == LogicalTypeId::DATE || cid == LogicalTypeId::TIMESTAMP ||
              cid == LogicalTypeId::TIMESTAMP_TZ));
        if (ok_type) {
            DeviceColumn child = EvaluateExprOnGpu(state, input, *fn.children[0], site);
            out_col = EvalFloatClassPredOnGpu(state, child, lname, cid);
            return true;
        }
        return false;
    }

    // 11. Common DOUBLE math functions (LOG2, CBRT, SIN, COS, TAN, ASIN, ACOS, ATAN,
    //     DEGREES, RADIANS, ATAN2, 2-arg LOG).
    if (fn.return_type.id() == LogicalTypeId::DOUBLE && fn.children.size() == 1u &&
        fn.children[0]) {
        uint32_t math_op = 0u;
        if (lname == "log2") math_op = 1u;
        else if (lname == "cbrt") math_op = 2u;
        else if (lname == "sin") math_op = 3u;
        else if (lname == "cos") math_op = 4u;
        else if (lname == "tan") math_op = 5u;
        else if (lname == "asin") math_op = 6u;
        else if (lname == "acos") math_op = 7u;
        else if (lname == "atan") math_op = 8u;
        else if (lname == "degrees") math_op = 9u;
        else if (lname == "radians") math_op = 10u;
        if (math_op != 0u) {
            const LogicalTypeId cid = fn.children[0]->return_type.id();
            if (cid == LogicalTypeId::SQLNULL) {
                out_col = MakeAllNullColumnOnGpu(LogicalType::DOUBLE, input.row_count,
                                                 state.device_id);
                return true;
            }
            if (cid == LogicalTypeId::DOUBLE) {
                DeviceColumn x = EvaluateExprOnGpu(state, input, *fn.children[0], site);
                if (math_op == 9u || math_op == 10u) {
                    const double factor =
                        (math_op == 9u) ? (180.0 / kDuckDbPiF64) : (kDuckDbPiF64 / 180.0);
                    int64_t fbits = 0LL;
                    std::memcpy(&fbits, &factor, sizeof(fbits));
                    TenzzaExprProgramDesc prog;
                    std::memset(&prog, 0, sizeof(prog));
                    prog.num_instructions = 3u;
                    prog.output_reg = 2u;
                    prog.output_dtype = TENZZA_DTYPE_F64;
                    prog.num_inputs = 1u;
                    prog.max_live_regs = 3u;
                    SetInstr(prog.instructions[0], TENZZA_EOP_COLUMN, 0, 0, 0, 0, TENZZA_DTYPE_F64);
                    SetInstr(prog.instructions[1], TENZZA_EOP_CONSTANT, 1, 0, 0, 0,
                             TENZZA_DTYPE_F64, 0u, 0u, fbits);
                    SetInstr(prog.instructions[2], TENZZA_EOP_MULTIPLY, 2, 0, 1, 0,
                             TENZZA_DTYPE_F64);
                    std::vector<const DeviceColumn *> ins(1u, &x);
                    out_col = RunCompiledProgramOnGpu(state, prog, ins, fn.return_type);
                    return true;
                }
                std::vector<const DeviceColumn *> args(1u, &x);
                if (TryRunDynamicStringOpOnGpu(state, input,
                                               static_cast<uint8_t>(TENZZA_STR_DYN_MATH_UNARY_F64),
                                               args, fn.return_type, TENZZA_DTYPE_F64,
                                               "math.dynamic_unary_f64", out_col, math_op)) {
                    out_col.logical_type = fn.return_type;
                    return true;
                }
            }
            return false;
        }
    }

    if (fn.return_type.id() == LogicalTypeId::DOUBLE && fn.children.size() == 2u &&
        fn.children[0] && fn.children[1] && (lname == "atan2" || lname == "log")) {
        const LogicalTypeId l_id = fn.children[0]->return_type.id();
        const LogicalTypeId r_id = fn.children[1]->return_type.id();
        if (l_id == LogicalTypeId::SQLNULL || r_id == LogicalTypeId::SQLNULL) {
            out_col = MakeAllNullColumnOnGpu(LogicalType::DOUBLE, input.row_count, state.device_id);
            return true;
        }
        if (l_id == LogicalTypeId::DOUBLE && r_id == LogicalTypeId::DOUBLE) {
            DeviceColumn lhs = EvaluateExprOnGpu(state, input, *fn.children[0], site);
            DeviceColumn rhs = EvaluateExprOnGpu(state, input, *fn.children[1], site);
            std::vector<const DeviceColumn *> args;
            args.push_back(&lhs);
            args.push_back(&rhs);
            const uint32_t math_op = (lname == "atan2") ? 1u : 2u;
            if (TryRunDynamicStringOpOnGpu(state, input,
                                           static_cast<uint8_t>(TENZZA_STR_DYN_MATH_BINARY_F64),
                                           args, fn.return_type, TENZZA_DTYPE_F64,
                                           "math.dynamic_binary_f64", out_col, math_op)) {
                out_col.logical_type = fn.return_type;
                return true;
            }
        }
        return false;
    }

    return false;
}

bool TryEvalTsDiffExtractOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                               const BoundFunctionExpression &fn, const std::string &lname,
                               ExprLoweringSite site, DeviceColumn &out_col) {
    // 0. Direct (ts1 - ts2) -> INTERVAL packed in PackTenzzaInterval wire format on GPU.
    {
        const Expression *ts1_e = nullptr;
        const Expression *ts2_e = nullptr;
        if (MatchTimestampDiffExpr(fn, ts1_e, ts2_e)) {
            DeviceColumn ts1 = EvaluateExprOnGpu(state, input, *ts1_e, site);
            DeviceColumn ts2 = EvaluateExprOnGpu(state, input, *ts2_e, site);
            DeviceColumn delta_us = EvalCheckedTsDiffMicrosOnGpu(state, input, ts1, ts2);
            std::vector<const DeviceColumn *> pargs(1u, &delta_us);
            if (TryRunDynamicStringOpOnGpu(
                    state, input, static_cast<uint8_t>(TENZZA_STR_DYN_TS_DIFF_INTERVAL), pargs,
                    fn.return_type, TENZZA_DTYPE_I128, "temporal.ts_diff_interval", out_col)) {
                out_col.logical_type = fn.return_type;
                return true;
            }
            return false;
        }
    }

    const Expression *iv_arg = nullptr;
    int kind = 0; // 1=epoch(F64), 2=epoch_ms(I64), 3=epoch_us(I64), 4=epoch_ns(I64)
    if (fn.children.size() == 1u && fn.children[0]) {
        if (lname == "epoch" && fn.return_type.id() == LogicalTypeId::DOUBLE) {
            kind = 1;
            iv_arg = fn.children[0].get();
        } else if (lname == "epoch_ms" && fn.return_type.id() == LogicalTypeId::BIGINT) {
            kind = 2;
            iv_arg = fn.children[0].get();
        } else if (lname == "epoch_us" && fn.return_type.id() == LogicalTypeId::BIGINT) {
            kind = 3;
            iv_arg = fn.children[0].get();
        } else if (lname == "epoch_ns" && fn.return_type.id() == LogicalTypeId::BIGINT) {
            kind = 4;
            iv_arg = fn.children[0].get();
        }
    } else if ((lname == "extract" || lname == "date_part" || lname == "datepart") &&
               fn.children.size() == 2u && fn.children[0] && fn.children[1]) {
        bool u_null = false;
        std::string unit;
        if (TryExtractConstString(*fn.children[0], u_null, unit) && !u_null) {
            const std::string lu = StringUtil::Lower(unit);
            if (lu == "epoch" && fn.return_type.id() == LogicalTypeId::DOUBLE) {
                kind = 1;
                iv_arg = fn.children[1].get();
            } else if ((lu == "epoch_ms" || lu == "milliseconds_since_epoch") &&
                       fn.return_type.id() == LogicalTypeId::BIGINT) {
                kind = 2;
                iv_arg = fn.children[1].get();
            }
        }
    }
    if (kind == 0 || iv_arg == nullptr) return false;

    const Expression *ts1_expr = nullptr;
    const Expression *ts2_expr = nullptr;
    if (!MatchTimestampDiffExpr(*iv_arg, ts1_expr, ts2_expr)) {
        if (iv_arg->return_type.id() != LogicalTypeId::INTERVAL) return false;
        DeviceColumn iv_col = EvaluateExprOnGpu(state, input, *iv_arg, site);
        if (iv_col.dtype != TENZZA_DTYPE_I128) return false;
        if (iv_col.IsStoreRef() || iv_col.IsTransientDict()) {
            EnsureFlatOnGpu(iv_col, state.device_id);
        }
        std::vector<const DeviceColumn *> eargs(1u, &iv_col);
        const TenzzaDType out_dt = (kind == 1) ? TENZZA_DTYPE_F64 : TENZZA_DTYPE_I64;
        if (TryRunDynamicStringOpOnGpu(
                state, input, static_cast<uint8_t>(TENZZA_STR_DYN_INTERVAL_EPOCH), eargs,
                fn.return_type, out_dt, "temporal.interval_epoch", out_col,
                static_cast<uint32_t>(kind))) {
            out_col.logical_type = fn.return_type;
            return true;
        }
        return false;
    }

    DeviceColumn ts1 = EvaluateExprOnGpu(state, input, *ts1_expr, site);
    DeviceColumn ts2 = EvaluateExprOnGpu(state, input, *ts2_expr, site);
    DeviceColumn delta_us = EvalCheckedTsDiffMicrosOnGpu(state, input, ts1, ts2);

    if (kind == 3) {
        out_col = std::move(delta_us);
        out_col.logical_type = fn.return_type;
        return true;
    }

    TenzzaExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.num_inputs = 1u;
    std::vector<const DeviceColumn *> ins(1u, &delta_us);

    if (kind == 2) {
        prog.output_dtype = TENZZA_DTYPE_I64;
        SetInstr(prog.instructions[0], TENZZA_EOP_COLUMN, 0, 0, 0, 0, TENZZA_DTYPE_I64);
        SetInstr(prog.instructions[1], TENZZA_EOP_CONSTANT, 1, 0, 0, 0, TENZZA_DTYPE_I64, 0u, 0u,
                 1000LL);
        SetInstr(prog.instructions[2], TENZZA_EOP_INT_DIV, 2, 0, 1, 0, TENZZA_DTYPE_I64);
        prog.num_instructions = 3u;
        prog.output_reg = 2u;
        prog.max_live_regs = 3u;
        out_col = RunCompiledProgramOnGpu(state, prog, ins, fn.return_type);
        return true;
    }
    if (kind == 4) {
        DeviceColumn delta_m = MaskInactiveRowsToNullOnGpu(delta_us, input, state.device_id);
        std::vector<const DeviceColumn *> mins(1u, &delta_m);
        prog.output_dtype = TENZZA_DTYPE_I64;
        SetInstr(prog.instructions[0], TENZZA_EOP_COLUMN, 0, 0, 0, 0, TENZZA_DTYPE_I64);
        SetInstr(prog.instructions[1], TENZZA_EOP_CONSTANT, 1, 0, 0, 0, TENZZA_DTYPE_I64, 0u, 0u,
                 1000LL);
        SetInstr(prog.instructions[2], TENZZA_EOP_MULTIPLY, 2, 0, 1, 0, TENZZA_DTYPE_I64,
                 static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW));
        prog.num_instructions = 3u;
        prog.output_reg = 2u;
        prog.max_live_regs = 3u;
        out_col = RunCompiledProgramOnGpu(state, prog, mins, fn.return_type);
        return true;
    }

    // kind == 1: Exact DuckDB DatePart::EpochOperator::Operation(interval_t):
    //   days = delta_us / 86400000000LL, rem = delta_us % 86400000000LL
    //   double(days * 86400LL) + double(rem) / 1000000.0
    const double kMicrosPerSec = 1000000.0;
    int64_t mps_bits = 0LL;
    std::memcpy(&mps_bits, &kMicrosPerSec, sizeof(mps_bits));

    prog.output_dtype = TENZZA_DTYPE_F64;
    SetInstr(prog.instructions[0], TENZZA_EOP_COLUMN, 0, 0, 0, 0, TENZZA_DTYPE_I64);
    SetInstr(prog.instructions[1], TENZZA_EOP_CONSTANT, 1, 0, 0, 0, TENZZA_DTYPE_I64, 0u, 0u,
             Interval::MICROS_PER_DAY);
    SetInstr(prog.instructions[2], TENZZA_EOP_CONSTANT, 2, 0, 0, 0, TENZZA_DTYPE_I64, 0u, 0u,
             static_cast<int64_t>(Interval::SECS_PER_DAY));
    SetInstr(prog.instructions[3], TENZZA_EOP_CONSTANT, 3, 0, 0, 0, TENZZA_DTYPE_F64, 0u, 0u,
             mps_bits);
    SetInstr(prog.instructions[4], TENZZA_EOP_INT_DIV, 4, 0, 1, 0, TENZZA_DTYPE_I64);
    SetInstr(prog.instructions[5], TENZZA_EOP_MOD, 5, 0, 1, 0, TENZZA_DTYPE_I64);
    SetInstr(prog.instructions[6], TENZZA_EOP_MULTIPLY, 6, 4, 2, 0, TENZZA_DTYPE_I64);
    SetInstr(prog.instructions[7], TENZZA_EOP_CAST, 7, 6, 0, 0, TENZZA_DTYPE_F64, 0u,
             static_cast<uint8_t>(TENZZA_DTYPE_I64));
    SetInstr(prog.instructions[8], TENZZA_EOP_CAST, 8, 5, 0, 0, TENZZA_DTYPE_F64, 0u,
             static_cast<uint8_t>(TENZZA_DTYPE_I64));
    SetInstr(prog.instructions[9], TENZZA_EOP_DIVIDE, 9, 8, 3, 0, TENZZA_DTYPE_F64);
    SetInstr(prog.instructions[10], TENZZA_EOP_ADD, 10, 7, 9, 0, TENZZA_DTYPE_F64);
    prog.num_instructions = 11u;
    prog.output_reg = 10u;
    prog.max_live_regs = 11u;
    out_col = RunCompiledProgramOnGpu(state, prog, ins, fn.return_type);
    return true;
}

bool TryEvalTsDiffIntervalCmpOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                   const BoundComparisonExpression &cmp, ExprLoweringSite site,
                                   DeviceColumn &out_col) {
    if (!cmp.left || !cmp.right) return false;
    const ExpressionType cet = cmp.GetExpressionType();
    TenzzaExprOp op = TENZZA_EOP_EQUAL;
    switch (cet) {
    case ExpressionType::COMPARE_EQUAL:
        op = TENZZA_EOP_EQUAL;
        break;
    case ExpressionType::COMPARE_NOTEQUAL:
        op = TENZZA_EOP_NOT_EQUAL;
        break;
    case ExpressionType::COMPARE_LESSTHAN:
        op = TENZZA_EOP_LESS_THAN;
        break;
    case ExpressionType::COMPARE_LESSTHANOREQUALTO:
        op = TENZZA_EOP_LESS_THAN_OR_EQUAL;
        break;
    case ExpressionType::COMPARE_GREATERTHAN:
        op = TENZZA_EOP_GREATER_THAN;
        break;
    case ExpressionType::COMPARE_GREATERTHANOREQUALTO:
        op = TENZZA_EOP_GREATER_THAN_OR_EQUAL;
        break;
    default:
        return false;
    }

    const Expression *ts1_expr = nullptr;
    const Expression *ts2_expr = nullptr;
    const Expression *iv_expr = nullptr;
    bool flipped = false;
    if (MatchTimestampDiffExpr(*cmp.left, ts1_expr, ts2_expr) &&
        cmp.right->return_type.id() == LogicalTypeId::INTERVAL &&
        IsSupportedConstantIntervalExpr(*cmp.right)) {
        iv_expr = cmp.right.get();
    } else if (MatchTimestampDiffExpr(*cmp.right, ts1_expr, ts2_expr) &&
               cmp.left->return_type.id() == LogicalTypeId::INTERVAL &&
               IsSupportedConstantIntervalExpr(*cmp.left)) {
        iv_expr = cmp.left.get();
        flipped = true;
    } else {
        return false;
    }

    Value iv_val;
    if (!ExpressionExecutor::TryEvaluateScalar(state.exec_ctx.client, *iv_expr, iv_val)) {
        return false;
    }
    if (flipped) {
        if (op == TENZZA_EOP_LESS_THAN) op = TENZZA_EOP_GREATER_THAN;
        else if (op == TENZZA_EOP_LESS_THAN_OR_EQUAL) op = TENZZA_EOP_GREATER_THAN_OR_EQUAL;
        else if (op == TENZZA_EOP_GREATER_THAN) op = TENZZA_EOP_LESS_THAN;
        else if (op == TENZZA_EOP_GREATER_THAN_OR_EQUAL) op = TENZZA_EOP_LESS_THAN_OR_EQUAL;
    }

    if (iv_val.IsNull()) {
        DeviceColumn ts1 = EvaluateExprOnGpu(state, input, *ts1_expr, site);
        DeviceColumn ts2 = EvaluateExprOnGpu(state, input, *ts2_expr, site);
        (void)EvalCheckedTsDiffMicrosOnGpu(state, input, ts1, ts2);
        out_col = MakeAllNullColumnOnGpu(LogicalType::BOOLEAN, input.row_count, state.device_id);
        return true;
    }

    const interval_t iv = IntervalValue::Get(iv_val);
    int64_t target_us = 0LL;
    if (!TryIntervalNormalizedTotalMicros(iv, target_us)) {
        return false;
    }

    DeviceColumn ts1 = EvaluateExprOnGpu(state, input, *ts1_expr, site);
    DeviceColumn ts2 = EvaluateExprOnGpu(state, input, *ts2_expr, site);
    DeviceColumn delta_us = EvalCheckedTsDiffMicrosOnGpu(state, input, ts1, ts2);

    TenzzaExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.num_instructions = 3u;
    prog.output_reg = 2u;
    prog.output_dtype = TENZZA_DTYPE_BOOL;
    prog.num_inputs = 1u;
    prog.max_live_regs = 3u;
    SetInstr(prog.instructions[0], TENZZA_EOP_COLUMN, 0, 0, 0, 0, TENZZA_DTYPE_I64);
    SetInstr(prog.instructions[1], TENZZA_EOP_CONSTANT, 1, 0, 0, 0, TENZZA_DTYPE_I64, 0u, 0u,
             target_us);
    SetInstr(prog.instructions[2], static_cast<uint8_t>(op), 2, 0, 1, 0, TENZZA_DTYPE_BOOL);
    std::vector<const DeviceColumn *> ins(1u, &delta_us);
    out_col = RunCompiledProgramOnGpu(state, prog, ins, LogicalType::BOOLEAN);
    return true;
}

} // namespace expr_eval_detail
} // namespace tenzza
} // namespace duckdb
