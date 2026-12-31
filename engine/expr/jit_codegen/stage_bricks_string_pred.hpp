// SPDX-License-Identifier: Apache-2.0
// Pure host C++20/C++23 inline string predicate bricks (DictBitmapPredBrick & FlatShortStrPredBrick).
#pragma once
#include "expr/jit_codegen/stage_bricks_core.hpp"
#include "expr/jit_codegen/stage_ir.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace tenzza::jit {

struct alignas(8) StageInlineStrPredDev {
    const void *ptr0 = nullptr, *ptr1 = nullptr; // DICT: bitmap,null | FLAT: offs,chars
    const uint64_t *d_valid_bits = nullptr;      // FLAT: optional row validity bitmask
    uint64_t pat_lo = 0ULL, pat_hi = 0ULL;       // FLAT: pattern bytes 0..15 (LE)
    uint32_t card_or_len = 0u;                   // DICT: dict_cardinality (0 => fail-closed)
    uint8_t op = 0u, invert = 0u, pat_len = 0u, _pad = 0u;
};
static_assert(sizeof(StageInlineStrPredDev) == 48u && alignof(StageInlineStrPredDev) == 8u, "StageInlineStrPredDev ABI");

inline StageInlineStrPredDev MakeDictBitmapPredDev(const uint64_t *bm, uint32_t card, bool inv = false) noexcept {
    return {bm, nullptr, nullptr, 0ULL, 0ULL, card, 0u, static_cast<uint8_t>(inv), 0u, 0u};
}
inline StageInlineStrPredDev MakeFlatShortStrPredDev(const uint32_t *offs, const uint8_t *chars, const uint64_t *valid,
                                                     StageFlatShortStrOp op, const void *pat, uint8_t len, bool inv = false) noexcept {
    const uint8_t eff_len = (len > 0u && !pat) ? 0xFFu : len;
    StageInlineStrPredDev d{offs, chars, valid, 0ULL, 0ULL, 0u, static_cast<uint8_t>(op), static_cast<uint8_t>(inv), eff_len, 0u};
    for (uint8_t i = 0u; i < len && i < 16u && pat; ++i)
        (i < 8u ? d.pat_lo : d.pat_hi) |= static_cast<uint64_t>(static_cast<const uint8_t *>(pat)[i]) << ((i & 7u) * 8u);
    return d;
}
void EmitInlineStrPredDevStruct(std::string &out);
inline void AppendInlineStrPredParamIfNeeded(BrickEmitContext &ctx, std::vector<std::string> &p) {
    if (!ctx.ir.inline_str_preds.empty()) {
        ctx.flags.inline_str_pred_struct = true;
        p.push_back(ctx.dialect.ConstPtr("StageInlineStrPredDev") + " d_inline_spreds");
    }
}
class DictBitmapPredBrick { public:
    static void EmitDeviceHelpers(std::string &out);
    static bool EmitClause(BrickEmitContext &ctx, std::size_t ci, uint16_t pi, const std::string &act, const std::string &ind, std::string &out);
};
class FlatShortStrPredBrick { public:
    static void EmitDeviceHelpers(std::string &out);
    static bool EmitClause(BrickEmitContext &ctx, std::size_t ci, uint16_t pi, const std::string &act, const std::string &ind, std::string &out);
};
} // namespace tenzza::jit
