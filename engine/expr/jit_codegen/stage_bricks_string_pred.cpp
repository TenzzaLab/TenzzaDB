// SPDX-License-Identifier: Apache-2.0
// Pure host C++20/C++23 implementations of DictBitmapPredBrick & FlatShortStrPredBrick.
// Generates Wave32/Wave64-portable CUDA/HIP device code with strict NULL and bounds handling.

#include "expr/jit_codegen/stage_bricks_string_pred.hpp"
#include <cstring>

namespace tenzza::jit {

using std::string;
using std::to_string;

bool DictBitmapPredBrick::Validate(const StageDictBitmapPredSpec &spec, string &error_out) {
    error_out.clear();
    if (spec.out_reg >= kStageMaxRegs) { error_out = "DictBitmapPredBrick: out_reg exceeds kStageMaxRegs"; return false; }
    return true;
}

bool DictBitmapPredBrick::EmitDeviceHelpers(const DialectOps &dialect, string &out) {
    if (dialect.Kind() != DialectKind::CUDA_HIP) return false;
    out += "__device__ __forceinline__ Val<Byte> stageEvalDictBitmapPred("
           "const Word* __restrict__ d_dict_bitmap, uint32_t dict_card, uint32_t code, bool row_valid, bool invert) {\n"
           "    if (!row_valid || !d_dict_bitmap || code == 0xFFFFFFFFu || (dict_card != 0u && code >= dict_card)) return Val<Byte>{Byte(0), false, false};\n"
           "    const bool bit = ((d_dict_bitmap[code >> 6u] >> (code & 63u)) & 1ULL) != 0ULL;\n"
           "    return Val<Byte>{Byte((invert ? !bit : bit) ? 1u : 0u), true, false};\n}\n";
    return true;
}

bool DictBitmapPredBrick::EmitEval(const DialectOps &dialect, const StageDictBitmapPredSpec &spec,
                                   const string &code_var, const string &valid_var,
                                   const string &bitmap_ptr_var, const string &indent, string &out, string &error_out) {
    if (dialect.Kind() != DialectKind::CUDA_HIP) { error_out = "DictBitmapPredBrick: requires CUDA_HIP dialect"; return false; }
    if (!Validate(spec, error_out)) return false;
    out += indent + "const Val<Byte> r" + to_string(spec.out_reg) + " = stageEvalDictBitmapPred(" +
           bitmap_ptr_var + ", " + to_string(spec.dict_cardinality) + "u, " + code_var + ", " +
           valid_var + ", " + (spec.invert ? "true" : "false") + ");\n";
    return true;
}

bool FlatShortStrPredBrick::Validate(const StageFlatShortStrPredSpec &spec, string &error_out) {
    error_out.clear();
    if (spec.out_reg >= kStageMaxRegs) { error_out = "FlatShortStrPredBrick: out_reg exceeds kStageMaxRegs"; return false; }
    if (spec.pat_len > kStageMaxShortStrPredBytes) { error_out = "FlatShortStrPredBrick: pat_len exceeds 16 bytes"; return false; }
    if (static_cast<uint8_t>(spec.op) > static_cast<uint8_t>(StageFlatShortStrOp::LIKE_PREFIX)) { error_out = "FlatShortStrPredBrick: invalid op"; return false; }
    return true;
}

void FlatShortStrPredBrick::PackPattern(const char *bytes, uint8_t len, uint64_t &lo_out, uint64_t &hi_out) noexcept {
    lo_out = 0ULL; hi_out = 0ULL;
    if (!bytes || len == 0u) return;
    const uint8_t n = (len > kStageMaxShortStrPredBytes) ? kStageMaxShortStrPredBytes : len;
    uint8_t buf[kStageMaxShortStrPredBytes]{};
    std::memcpy(buf, bytes, n); std::memcpy(&lo_out, buf, 8u); std::memcpy(&hi_out, buf + 8u, 8u);
}

bool FlatShortStrPredBrick::EmitDeviceHelpers(const DialectOps &dialect, string &out) {
    if (dialect.Kind() != DialectKind::CUDA_HIP) return false;
    out += "__device__ __forceinline__ Val<Byte> stageEvalFlatShortStrPred("
           "const uint32_t* __restrict__ d_offs, const Byte* __restrict__ d_chars, Word row, bool row_valid, uint8_t op, uint8_t pat_len, Word pat_lo, Word pat_hi) {\n"
           "    if (!row_valid || !d_offs) return Val<Byte>{Byte(0), false, false};\n"
           "    const uint32_t beg = d_offs[row], end = d_offs[row + 1ULL], len = (end >= beg) ? (end - beg) : 0u;\n"
           "    bool match = (op == 2u) ? (len >= uint32_t(pat_len)) : (len == uint32_t(pat_len));\n"
           "    if (match && pat_len > 0u) {\n"
           "        if (!d_chars) match = false;\n"
           "        else for (uint32_t i = 0u; i < uint32_t(pat_len); ++i) {\n"
           "            const Word w = (i < 8u) ? pat_lo : pat_hi;\n"
           "            if (d_chars[Word(beg) + Word(i)] != Byte((w >> ((i & 7u) * 8u)) & 0xFFULL)) { match = false; break; }\n"
           "        }\n    }\n"
           "    return Val<Byte>{Byte(((op == 1u) ? !match : match) ? 1u : 0u), true, false};\n}\n";
    return true;
}

bool FlatShortStrPredBrick::EmitEval(const DialectOps &dialect, const StageFlatShortStrPredSpec &spec,
                                     const string &offs_ptr_var, const string &chars_ptr_var,
                                     const string &row_var, const string &valid_var,
                                     const string &indent, string &out, string &error_out) {
    if (dialect.Kind() != DialectKind::CUDA_HIP) { error_out = "FlatShortStrPredBrick: requires CUDA_HIP dialect"; return false; }
    if (!Validate(spec, error_out)) return false;
    out += indent + "const Val<Byte> r" + to_string(spec.out_reg) + " = stageEvalFlatShortStrPred(" +
           offs_ptr_var + ", " + chars_ptr_var + ", " + row_var + ", " + valid_var + ", " +
           to_string(static_cast<uint32_t>(spec.op)) + "u, " + to_string(static_cast<uint32_t>(spec.pat_len)) +
           "u, " + to_string(spec.pat_lo) + "ULL, " + to_string(spec.pat_hi) + "ULL);\n";
    return true;
}

} // namespace tenzza::jit
