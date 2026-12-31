// SPDX-License-Identifier: Apache-2.0
// Pure host C++20/C++23 inline string predicate bricks for StageIR JIT:
//   - DictBitmapPredBrick: register-level VARCHAR_DICT_REF / VARCHAR_DICT_TRANSIENT bitmap check
//   - FlatShortStrPredBrick: register-level <=16B flat VARCHAR = / != / LIKE 'prefix%' check
// Wave32/Wave64 portable; zero intermediate N-byte d_string_preds HBM materialization.
#pragma once
#include "expr/jit_codegen/dialect_ops.hpp"
#include "expr/jit_codegen/stage_ir.hpp"
#include <cstdint>
#include <string>

namespace tenzza::jit {

inline constexpr uint8_t kStageMaxShortStrPredBytes = 16u;

struct StageDictBitmapPredSpec {
    uint16_t col_load_id = 0u;
    uint8_t is_transient_dict = 0u, invert = 0u, out_reg = 0u;
    uint32_t bitmap_slot_idx = 0u, dict_cardinality = 0u;
};

enum class StageFlatShortStrOp : uint8_t { EQ = 0u, NEQ = 1u, LIKE_PREFIX = 2u };

struct StageFlatShortStrPredSpec {
    uint16_t col_load_id = 0u;
    StageFlatShortStrOp op = StageFlatShortStrOp::EQ;
    uint8_t pat_len = 0u, out_reg = 0u;
    uint64_t pat_lo = 0ULL, pat_hi = 0ULL;
};

class DictBitmapPredBrick {
public:
    static bool Validate(const StageDictBitmapPredSpec &spec, std::string &error_out);
    static bool EmitDeviceHelpers(const DialectOps &dialect, std::string &out);
    static bool EmitEval(const DialectOps &dialect, const StageDictBitmapPredSpec &spec,
                         const std::string &code_var, const std::string &valid_var,
                         const std::string &bitmap_ptr_var, const std::string &indent,
                         std::string &out, std::string &error_out);
};

class FlatShortStrPredBrick {
public:
    static bool Validate(const StageFlatShortStrPredSpec &spec, std::string &error_out);
    static void PackPattern(const char *bytes, uint8_t len, uint64_t &lo_out, uint64_t &hi_out) noexcept;
    static bool EmitDeviceHelpers(const DialectOps &dialect, std::string &out);
    static bool EmitEval(const DialectOps &dialect, const StageFlatShortStrPredSpec &spec,
                         const std::string &offs_ptr_var, const std::string &chars_ptr_var,
                         const std::string &row_var, const std::string &valid_var,
                         const std::string &indent, std::string &out, std::string &error_out);
};

} // namespace tenzza::jit
