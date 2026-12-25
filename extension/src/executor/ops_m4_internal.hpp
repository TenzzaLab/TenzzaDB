// SPDX-License-Identifier: Apache-2.0
// Shared inline helpers for M4 Tier-1 general GPU operator translation units
// (ops_m4_window.cpp, ops_m4_agg.cpp, ops_m4_join_str.cpp). Strict -std=c++11.
#pragma once

#include "abi/column_bridge.hpp"
#include "abi/nested_column_bridge.hpp"
#include "abi/primitives_loader.hpp"
#include "executor/expr_eval.hpp"
#include "executor/fragment_executor.hpp"
#include "planner/column_type.hpp"
#include "tenzza_types.h"

#include "duckdb/common/enums/order_type.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"

#include <algorithm>
#include <cstdint>
#include <string>

namespace duckdb {
namespace tenzza {
namespace m4_detail {

inline bool TryExtractConstInt64Local(ClientContext &client, const Expression &expr,
                               bool &is_null_out, int64_t &val_out) {
    is_null_out = false;
    val_out = 0LL;
    Value v;
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
        v = expr.Cast<BoundConstantExpression>().value;
    } else if (expr.IsFoldable()) {
        if (!ExpressionExecutor::TryEvaluateScalar(client, expr, v)) {
            return false;
        }
    } else {
        return false;
    }
    if (v.IsNull()) {
        is_null_out = true;
        return true;
    }
    if (!v.type().IsIntegral()) {
        return false;
    }
    try {
        val_out = v.DefaultCastAs(LogicalType::BIGINT).GetValue<int64_t>();
        return true;
    } catch (...) {
        return false;
    }
}

inline uint32_t EncodeOrderFlagsM4(OrderType order_type, OrderByNullType null_order) {
    uint32_t flags = (order_type == OrderType::DESCENDING)
                         ? static_cast<uint32_t>(TENZZA_ORDER_DESC)
                         : static_cast<uint32_t>(TENZZA_ORDER_ASC);
    if (null_order == OrderByNullType::NULLS_LAST) {
        flags |= static_cast<uint32_t>(TENZZA_ORDER_NULLS_LAST);
    } else {
        flags |= static_cast<uint32_t>(TENZZA_ORDER_NULLS_FIRST);
    }
    return flags;
}

inline DeviceBuffer PackFilterExprToBitmaskOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                          const Expression &filter_expr,
                                          ExprLoweringSite site) {
    CheckNonBinaryCollationOrThrow(filter_expr);
    DeviceColumn mask_col = EvaluateExprOnGpu(state, input, filter_expr, site);
    if (mask_col.dtype != TENZZA_DTYPE_BOOL) {
        mask_col = CastColumnOnGpu(state, mask_col, LogicalType::BOOLEAN);
    }
    if (mask_col.IsStoreRef()) {
        EnsureFlatOnGpu(mask_col, state.device_id);
    }
    const uint64_t n = input.row_count;
    const uint64_t words = std::max<uint64_t>(1ULL, BitmaskWordCount(n));
    DeviceBuffer bits(words * sizeof(uint64_t), state.device_id);
    if (n > 0ULL) {
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        if (papi.pack_bool_to_bitmask == nullptr) {
            throw NotImplementedException(
                "tenzza_prim_pack_bool_to_bitmask unavailable for FILTER clause");
        }
        CheckPrimStatus(
            papi.pack_bool_to_bitmask(
                mask_col.data.As<uint8_t>(),
                mask_col.has_nulls ? mask_col.valid_bits.As<uint64_t>() : nullptr,
                nullptr, n, bits.As<uint64_t>(), 0u, state.device_id),
            "PackFilterExprToBitmaskOnGpu");
        state.RecordKernelLaunch(1ULL);
    }
    return bits;
}

inline const Expression *UnwrapSafeCastM4(const Expression *expr) {
    int depth = 0;
    while (expr != nullptr && depth < 8 &&
           expr->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
        const BoundCastExpression &bc = expr->Cast<BoundCastExpression>();
        if (bc.try_cast || !bc.child) {
            break;
        }
        expr = bc.child.get();
        ++depth;
    }
    return expr;
}

inline bool TryExtractConstValueNoClient(const Expression &expr, Value &out_val) {
    const Expression *cur = &expr;
    if (cur->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
        out_val = cur->Cast<BoundConstantExpression>().value;
        return true;
    }
    const Expression *unwrapped = UnwrapSafeCastM4(cur);
    if (unwrapped != nullptr &&
        unwrapped->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
        const Value &raw = unwrapped->Cast<BoundConstantExpression>().value;
        if (raw.IsNull()) {
            out_val = raw;
            return true;
        }
        try {
            out_val = raw.DefaultCastAs(expr.return_type);
            return true;
        } catch (...) {
            out_val = raw;
            return true;
        }
    }
    return false;
}

inline bool IsNativeNestedOrArrayType(const LogicalType &ltype) {
    TenzzaDType dt = TENZZA_DTYPE_I64;
    return TryMapLogicalTypeToBridgeDType(ltype, dt) && IsNativeNestedDType(dt);
}

inline DeviceColumn MakeEmptyColumnForType(const LogicalType &ltype, int32_t device_id) {
    if (IsNativeNestedOrArrayType(ltype)) {
        TenzzaDType dt = TENZZA_DTYPE_LIST;
        TryMapLogicalTypeToBridgeDType(ltype, dt);
        return AllocateEmptyNativeNestedColumn(ltype, dt, 0ULL, true, device_id);
    }
    TenzzaDType dt = TENZZA_DTYPE_I64;
    if (!TryMapLogicalTypeToBridgeDType(ltype, dt)) {
        throw NotImplementedException("Unsupported column type in M4 general operator: " +
                                      ltype.ToString());
    }
    return AllocateDeviceColumn(ltype, dt, 0ULL, 0ULL, true, device_id);
}

inline DeviceTable MakeEmptyM4SchemaTable(const vector<LogicalType> &types,
                                   const vector<ColumnBinding> &bindings, int32_t device_id) {
    DeviceTable tbl;
    tbl.row_count = 0ULL;
    tbl.device_id = device_id;
    tbl.bindings = bindings;
    tbl.columns.reserve(types.size());
    for (size_t i = 0u; i < types.size(); ++i) {
        tbl.columns.push_back(MakeEmptyColumnForType(types[i], device_id));
    }
    return tbl;
}

} // namespace m4_detail
} // namespace tenzza
} // namespace duckdb
