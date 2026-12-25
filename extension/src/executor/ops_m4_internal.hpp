// SPDX-License-Identifier: Apache-2.0
// Shared inline helpers for M4 Tier-1 general GPU operator translation units
// (ops_m4_window.cpp, ops_m4_agg.cpp, ops_m4_join_str.cpp). Strict -std=c++11.
#pragma once

#include "abi/column_bridge.hpp"
#include "abi/nested_column_bridge.hpp"
#include "abi/primitives_loader.hpp"
#include "executor/expr_eval.hpp"
#include "executor/fragment_executor.hpp"
#include "executor/gpu_micro_ops.hpp"
#include "planner/column_type.hpp"
#include "duckdb/common/enums/order_type.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include <algorithm>
#include <cstdint>

namespace duckdb {
namespace tenzza {
namespace m4_detail {

inline bool TryExtractConstInt64Local(ClientContext &client, const Expression &expr, bool &is_null, int64_t &val) {
    is_null = false; val = 0LL; Value v;
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) v = expr.Cast<BoundConstantExpression>().value;
    else if (!expr.IsFoldable() || !ExpressionExecutor::TryEvaluateScalar(client, expr, v)) return false;
    if (v.IsNull()) { is_null = true; return true; }
    if (!v.type().IsIntegral()) return false;
    try { val = v.DefaultCastAs(LogicalType::BIGINT).GetValue<int64_t>(); return true; } catch (...) { return false; }
}
inline uint32_t EncodeOrderFlagsM4(OrderType ot, OrderByNullType nt) { return gpu_micro::EncodeOrderFlags(ot, nt); }
inline DeviceBuffer PackFilterExprToBitmaskOnGpu(ExecRuntimeState &st, const DeviceTable &in,
                                                 const Expression &flt, ExprLoweringSite site) {
    CheckNonBinaryCollationOrThrow(flt);
    DeviceColumn m = EvaluateExprOnGpu(st, in, flt, site);
    if (m.dtype != TENZZA_DTYPE_BOOL) m = CastColumnOnGpu(st, m, LogicalType::BOOLEAN);
    if (m.IsStoreRef()) EnsureFlatOnGpu(m, st.device_id);
    const uint64_t n = in.row_count;
    DeviceBuffer bits(std::max<uint64_t>(1ULL, BitmaskWordCount(n)) * sizeof(uint64_t), st.device_id);
    if (n > 0ULL) {
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        if (!papi.pack_bool_to_bitmask) throw NotImplementedException("tenzza_prim_pack_bool_to_bitmask unavailable for FILTER clause");
        CheckPrimStatus(papi.pack_bool_to_bitmask(m.data.As<uint8_t>(), m.has_nulls ? m.valid_bits.As<uint64_t>() : nullptr,
                                                  nullptr, n, bits.As<uint64_t>(), 0u, st.device_id), "PackFilterExprToBitmaskOnGpu");
        st.RecordKernelLaunch(1ULL);
    }
    return bits;
}
inline const Expression *UnwrapSafeCastM4(const Expression *e) {
    for (int d = 0; e && d < 8 && e->GetExpressionClass() == ExpressionClass::BOUND_CAST; ++d) {
        const BoundCastExpression &bc = e->Cast<BoundCastExpression>();
        if (bc.try_cast || !bc.child) break;
        e = bc.child.get();
    }
    return e;
}
inline bool TryExtractConstValueNoClient(const Expression &expr, Value &out_val) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) { out_val = expr.Cast<BoundConstantExpression>().value; return true; }
    const Expression *u = UnwrapSafeCastM4(&expr);
    if (!u || u->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) return false;
    const Value &raw = u->Cast<BoundConstantExpression>().value;
    if (raw.IsNull()) { out_val = raw; return true; }
    try { out_val = raw.DefaultCastAs(expr.return_type); } catch (...) { out_val = raw; }
    return true;
}
inline bool IsNativeNestedOrArrayType(const LogicalType &lt) {
    TenzzaDType dt = TENZZA_DTYPE_I64; return TryMapLogicalTypeToBridgeDType(lt, dt) && IsNativeNestedDType(dt);
}
inline DeviceColumn MakeEmptyColumnForType(const LogicalType &lt, int32_t dev) { return gpu_micro::MakeEmptyColumn(lt, dev, true); }
inline DeviceTable MakeEmptyM4SchemaTable(const vector<LogicalType> &types, const vector<ColumnBinding> &bindings, int32_t dev) {
    return gpu_micro::MakeEmptySchemaTable(types, bindings, dev, true);
}

} // namespace m4_detail
} // namespace tenzza
} // namespace duckdb
