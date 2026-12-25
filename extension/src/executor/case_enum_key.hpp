// SPDX-License-Identifier: Apache-2.0
// GPU remapper for GROUP BY constant-string CASE enum-key rewriting.
// Pure AST analysis & rewriting live in `planner/fd_strip_and_rewriters.{hpp,cpp}`.
// Strict -std=c++11.
#pragma once

#include "abi/column_bridge.hpp"
#include "executor/expr_eval.hpp"
#include "executor/fragment_executor.hpp"
#include "planner/fd_strip_and_rewriters.hpp"

#include "duckdb/common/exception.hpp"

#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace case_enum_detail {

inline DeviceColumn UploadHostFlatVarchar(const LogicalType &target_type, uint64_t rows,
                                          const std::vector<uint32_t> &offs,
                                          const std::vector<uint32_t> &lens,
                                          const std::vector<uint8_t> &chars,
                                          const std::vector<uint64_t> *valid_or_null,
                                          bool any_null, int32_t device_id) {
    const uint64_t bytes = static_cast<uint64_t>(chars.size());
    DeviceColumn vcol = AllocateDeviceColumn(target_type, TENZZA_DTYPE_VARCHAR, rows, bytes, any_null, device_id);
    if (bytes > 0ULL) vcol.data.CopyFromHost(chars.data(), bytes);
    vcol.offsets.CopyFromHost(offs.data(), (rows + 1ULL) * sizeof(uint32_t));
    vcol.lengths.CopyFromHost(lens.data(), rows * sizeof(uint32_t));
    if (any_null && valid_or_null != nullptr) {
        vcol.valid_bits.CopyFromHost(valid_or_null->data(), BitmaskWordCount(rows) * sizeof(uint64_t));
    }
    vcol.row_count = rows;
    vcol.byte_count = bytes;
    vcol.has_nulls = any_null;
    return vcol;
}

inline DeviceColumn PackIndexedStringsToGpu(const LogicalType &target_type,
                                            const std::vector<std::string> &dict_vals,
                                            const int32_t *ids_or_null,
                                            const uint64_t *in_valid_or_null,
                                            size_t nrows, int32_t device_id) {
    const uint64_t u32_max = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());
    const uint64_t nwords = BitmaskWordCount(static_cast<uint64_t>(nrows));
    std::vector<uint32_t> offs(nrows + 1u, 0u), lens(nrows, 0u);
    std::vector<uint64_t> out_valid(static_cast<size_t>(nwords), 0ULL);
    uint64_t total_bytes = 0ULL;
    bool any_null = false;
    for (size_t r = 0u; r < nrows; ++r) {
        const bool valid = !in_valid_or_null || (((in_valid_or_null[r >> 6u] >> (r & 63u)) & 1ULL) != 0ULL);
        if (!valid) { any_null = true; offs[r] = static_cast<uint32_t>(total_bytes); continue; }
        const int32_t id = ids_or_null ? ids_or_null[r] : static_cast<int32_t>(r);
        if (id < 0 || static_cast<size_t>(id) >= dict_vals.size()) {
            throw InternalException("CaseEnumKey remap: enum ID out of bounds");
        }
        const uint64_t slen = static_cast<uint64_t>(dict_vals[static_cast<size_t>(id)].size());
        if (slen > u32_max - total_bytes) {
            throw FlatVarcharOverflowException("CaseEnumKey remap exceeded 32-bit capacity");
        }
        offs[r] = static_cast<uint32_t>(total_bytes);
        lens[r] = static_cast<uint32_t>(slen);
        total_bytes += slen;
        out_valid[r >> 6u] |= (1ULL << (r & 63u));
    }
    offs[nrows] = static_cast<uint32_t>(total_bytes);
    std::vector<uint8_t> chars(static_cast<size_t>(total_bytes), 0u);
    for (size_t r = 0u; r < nrows; ++r) {
        if (lens[r] > 0u) {
            const size_t id = ids_or_null ? static_cast<size_t>(ids_or_null[r]) : r;
            std::memcpy(chars.data() + offs[r], dict_vals[id].data(), lens[r]);
        }
    }
    return UploadHostFlatVarchar(target_type, static_cast<uint64_t>(nrows), offs, lens, chars,
                                 any_null ? &out_valid : nullptr, any_null, device_id);
}

} // namespace case_enum_detail

inline DeviceColumn RemapCaseEnumKeyColumnToVarchar(ExecRuntimeState &state,
                                                    const DeviceColumn &enum_col,
                                                    const std::vector<std::string> &dict_vals,
                                                    const LogicalType &target_type) {
    const uint64_t g_rows = enum_col.row_count;
    if (g_rows == 0ULL) return AllocateDeviceColumn(target_type, TENZZA_DTYPE_VARCHAR, 0ULL, 0ULL, true, state.device_id);
    if (dict_vals.empty()) return MakeAllNullColumnOnGpu(target_type, g_rows, state.device_id);

    DeviceColumn flat_holder;
    const DeviceColumn *src = &enum_col;
    if (src->IsStoreRef()) { flat_holder = MaterializeStoreRefToFlatOnGpu(*src, state.device_id); src = &flat_holder; }
    if (src->dtype != TENZZA_DTYPE_I32) { flat_holder = CastColumnOnGpu(state, *src, LogicalType::INTEGER); src = &flat_holder; }
    const bool check_valid = src->has_nulls && !src->valid_bits.Empty();

    if (g_rows <= 65536ULL) {
        const size_t gn = static_cast<size_t>(g_rows);
        std::vector<int32_t> h_ids(gn, 0);
        src->data.CopyToHost(h_ids.data(), g_rows * sizeof(int32_t));
        std::vector<uint64_t> h_in_valid;
        if (check_valid) {
            const uint64_t nw = BitmaskWordCount(g_rows);
            h_in_valid.assign(static_cast<size_t>(nw), 0ULL);
            src->valid_bits.CopyToHost(h_in_valid.data(), nw * sizeof(uint64_t));
        }
        return case_enum_detail::PackIndexedStringsToGpu(
            target_type, dict_vals, h_ids.data(), check_valid ? h_in_valid.data() : nullptr, gn,
            state.device_id);
    }

    DeviceColumn dict_col = case_enum_detail::PackIndexedStringsToGpu(
        target_type, dict_vals, nullptr, nullptr, dict_vals.size(), state.device_id);
    if (!check_valid) {
        DeviceColumn out = GatherColumn(dict_col, src->data.As<int32_t>(), g_rows, false, state.device_id);
        out.logical_type = target_type;
        return out;
    }
    TenzzaExprProgramDesc cp;
    std::memset(&cp, 0, sizeof(cp));
    cp.num_instructions = 3u; cp.output_reg = 2u; cp.output_dtype = TENZZA_DTYPE_I32;
    cp.num_inputs = 1u; cp.max_live_regs = 3u;
    cp.instructions[0].opcode = TENZZA_EOP_COLUMN;   cp.instructions[0].dst_reg = 0u; cp.instructions[0].src0_reg = 0u; cp.instructions[0].result_type = TENZZA_DTYPE_I32;
    cp.instructions[1].opcode = TENZZA_EOP_CONSTANT; cp.instructions[1].dst_reg = 1u; cp.instructions[1].result_type = TENZZA_DTYPE_I32; cp.instructions[1].imm_i64 = -1LL;
    cp.instructions[2].opcode = TENZZA_EOP_COALESCE; cp.instructions[2].dst_reg = 2u; cp.instructions[2].src0_reg = 0u; cp.instructions[2].src1_reg = 1u; cp.instructions[2].result_type = TENZZA_DTYPE_I32;
    std::vector<const DeviceColumn *> cin(1u, src);
    DeviceColumn coal_ids = RunCompiledProgramOnGpu(state, cp, cin, LogicalType::INTEGER);
    DeviceColumn out = GatherColumn(dict_col, coal_ids.data.As<int32_t>(), g_rows, true, state.device_id);
    out.logical_type = target_type;
    return out;
}

} // namespace tenzza
} // namespace duckdb
