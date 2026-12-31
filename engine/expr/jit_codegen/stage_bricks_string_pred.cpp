// SPDX-License-Identifier: Apache-2.0
// Pure host C++20/C++23 inline string predicate bricks for StageIR JIT (CUDA/ROCm HIP portable).
#include "expr/jit_codegen/stage_bricks_string_pred.hpp"
#include <string>

namespace tenzza::jit {
void EmitInlineStrPredDevStruct(std::string &out) {
    out += "struct alignas(8) StageInlineStrPredDev { const void* ptr0; const void* ptr1; const Word* d_valid_bits; Word pat_lo; Word pat_hi; uint32_t card_or_len; Byte op; Byte invert; Byte pat_len; Byte _pad; };\n";
}
void DictBitmapPredBrick::EmitDeviceHelpers(std::string &out) {
    out += "__device__ __forceinline__ Cell<Byte> stageEvalDictBitmapPred(const StageInlineStrPredDev& sp, uint32_t code, bool row_valid) {\n"
           "    if (!row_valid || !sp.ptr0 || code == 0xFFFFFFFFu || code >= sp.card_or_len) return missing<Byte>();\n"
           "    const bool bit = ((reinterpret_cast<const Word*>(sp.ptr0)[code >> 6u] >> (code & 63u)) & 1ULL) != 0ULL;\n"
           "    return good<Byte>(Byte((sp.invert ? !bit : bit) ? 1u : 0u));\n}\n";
}
void FlatShortStrPredBrick::EmitDeviceHelpers(std::string &out) {
    out += "__device__ __forceinline__ Cell<Byte> stageEvalFlatShortStrPred(const StageInlineStrPredDev& sp, Word row) {\n"
           "    if (sp.d_valid_bits && !bitValid(sp.d_valid_bits, row)) return missing<Byte>();\n"
           "    if (!sp.ptr0 || sp.pat_len > 16u || sp.op > 2u) return missing<Byte>();\n"
           "    const uint32_t* offs = reinterpret_cast<const uint32_t*>(sp.ptr0);\n"
           "    const uint32_t beg = offs[row], end = offs[row + 1ULL]; if (end < beg) return missing<Byte>();\n"
           "    const uint32_t len = end - beg;\n"
           "    if (sp.pat_len > 0u && len > 0u && !sp.ptr1) return missing<Byte>();\n"
           "    bool match = (sp.op == 2u) ? (len >= uint32_t(sp.pat_len)) : (len == uint32_t(sp.pat_len));\n"
           "    if (match && sp.pat_len > 0u) {\n"
           "        const Byte* chars = reinterpret_cast<const Byte*>(sp.ptr1);\n"
           "        for (uint32_t i = 0u; i < uint32_t(sp.pat_len); ++i) {\n"
           "            const Byte pb = Byte(((i < 8u) ? (sp.pat_lo >> (i * 8u)) : (sp.pat_hi >> ((i - 8u) * 8u))) & 0xFFULL);\n"
           "            if (chars[Word(beg) + Word(i)] != pb) { match = false; break; }\n        }\n    }\n"
           "    const bool raw = (sp.op == 1u) ? !match : match;\n"
           "    return good<Byte>(Byte((sp.invert ? !raw : raw) ? 1u : 0u));\n}\n";
}
bool DictBitmapPredBrick::EmitClause(BrickEmitContext &ctx, std::size_t ci, uint16_t pi, const std::string &act, const std::string &ind, std::string &out) {
    const auto &sp = ctx.ir.inline_str_preds[pi];
    if (!SourceBrick::EmitColumnLoadIfNeeded(ctx, sp.col_load_id, ind, out)) return false;
    ctx.flags.inline_dict_str_pred = true;
    const std::string k = "f" + std::to_string(ci), id = std::to_string(sp.col_load_id);
    out += ind + "const Cell<Byte> " + k + "_sp = d_inline_spreds ? stageEvalDictBitmapPred(d_inline_spreds[" + std::to_string(pi) + "u], c" + id + "_v, c" + id + "_ok) : missing<Byte>();\n" +
           ind + "if (!" + k + "_sp.valid || " + k + "_sp.value == 0u) { " + act + " = false; break; }\n";
    return true;
}
bool FlatShortStrPredBrick::EmitClause(BrickEmitContext &ctx, std::size_t ci, uint16_t pi, const std::string &act, const std::string &ind, std::string &out) {
    ctx.flags.inline_flat_str_pred = true;
    const std::string k = "f" + std::to_string(ci);
    out += ind + "const Cell<Byte> " + k + "_sp = d_inline_spreds ? stageEvalFlatShortStrPred(d_inline_spreds[" + std::to_string(pi) + "u], " + ctx.row_var + ") : missing<Byte>();\n" +
           ind + "if (!" + k + "_sp.valid || " + k + "_sp.value == 0u) { " + act + " = false; break; }\n";
    return true;
}
} // namespace tenzza::jit
