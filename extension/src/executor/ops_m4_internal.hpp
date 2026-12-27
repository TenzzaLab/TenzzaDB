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
#include <algorithm>
#include <cstdint>

namespace duckdb {
namespace tenzza {
namespace m4_detail {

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

inline bool IsNativeNestedOrArrayType(const LogicalType &lt) {
    TenzzaDType dt = TENZZA_DTYPE_I64;
    const bool mapped = TryMapLogicalTypeToBridgeDType(lt, dt);
    return mapped && IsNativeNestedDType(dt);
}

inline DeviceColumn MakeEmptyColumnForType(const LogicalType &lt, int32_t dev) { return gpu_micro::MakeEmptyColumn(lt, dev, true); }

inline DeviceTable MakeEmptyM4SchemaTable(const vector<LogicalType> &types, const vector<ColumnBinding> &bindings, int32_t dev) {
    return gpu_micro::MakeEmptySchemaTable(types, bindings, dev, true);
}

} // namespace m4_detail
} // namespace tenzza
} // namespace duckdb
