// SPDX-License-Identifier: Apache-2.0
// Internal shared helpers between column_bridge_upload.cpp and column_bridge_download.cpp.
// Strict -std=c++11; SC-12 invariant: zero dependencies on executor headers.
#pragma once

#include "abi/column_bridge.hpp"
#include "planner/expr_program_lowerer.hpp"
#include "tenzza_expr_api.h"

#include "duckdb/common/bit_utils.hpp"
#include "duckdb/common/exception.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace duckdb {
namespace tenzza {

inline const PrimitivesApiTable &RequirePrimitivesApi() {
    const PrimitivesApiTable &api = GetPrimitivesApi();
    if (!api.HasCorePrimitives()) {
        throw NotImplementedException(
            "Native GPU primitives library (libtenzza_engine.so) is unavailable");
    }
    return api;
}

inline void InitInstr(TenzzaExprInstr &ins, uint8_t opcode, uint8_t dst, uint8_t s0, uint8_t s1,
                      uint8_t s2, uint8_t res_type) {
    std::memset(&ins, 0, sizeof(ins));
    ins.opcode = opcode;
    ins.dst_reg = dst;
    ins.src0_reg = s0;
    ins.src1_reg = s1;
    ins.src2_reg = s2;
    ins.result_type = res_type;
}

inline void RunInternalExprVm(const TenzzaExprProgramDesc &prog, const TenzzaColumnView *inputs,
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

// Internal zero-ABI-overhead protocol constants carried in TenzzaColumnView::_reserved_m2
// for table-batched fixed gather (<= 1 post-table stream fence per <= 64 fixed columns).
namespace gather_bridge_protocol {
static const uint64_t kTagMask = 0xFFFFFFFF00000000ULL;
static const uint64_t kVarcharProbeReqTag = 0x545A565200000000ULL;
static const uint64_t kBatchStartTag = 0x545A474200000000ULL;
static const uint64_t kBatchActivePrefix = 0x545A474100000000ULL;
static const uint64_t kBatchFlushPrefix = 0x545A474600000000ULL;
static const uint64_t kQueryStoreHasNullsTag = 0x545A474E00000000ULL;
static const uint32_t kMaxBatchColumns = 64u;

inline bool IsBatchActiveToken(uint64_t token) {
    return (token & kTagMask) == kBatchActivePrefix;
}

inline uint64_t MakeBatchFlushToken(uint64_t active_token) {
    return kBatchFlushPrefix | (active_token & 0xFFFFFFFFULL);
}
} // namespace gather_bridge_protocol

} // namespace tenzza
} // namespace duckdb
