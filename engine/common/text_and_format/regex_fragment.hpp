// SPDX-License-Identifier: LicenseRef-MITNAR-1.0
#pragma once

#include <cstdint>

namespace tenzza::common::text {

// Host compiler state only. Each instruction in the 128-instruction Unicode
// VM contributes at most one dangling edge, including each split of (X+)?.
struct RegexFragment {
    uint8_t start = 0;
    uint8_t out_patch[128]{};
    uint8_t out_which[128]{};
    uint8_t num_out = 0;
    bool nullable = true;

    static RegexFragment Single(uint8_t pc, bool nullable) {
        RegexFragment f;
        f.start = pc;
        f.out_patch[0] = pc;
        f.out_which[0] = 1;
        f.num_out = 1;
        f.nullable = nullable;
        return f;
    }

    template <class Inst>
    void Patch(Inst *inst, uint8_t target) const {
        for (uint8_t i = 0; i < num_out; ++i) {
            auto &ins = inst[out_patch[i]];
            (out_which[i] == 1 ? ins.out1 : ins.out2) = target;
        }
    }

    void AppendOut(const RegexFragment &other, bool &ok) {
        if (num_out + other.num_out > 128) {
            ok = false;
            return;
        }
        for (uint8_t i = 0; i < other.num_out; ++i) {
            out_patch[num_out] = other.out_patch[i];
            out_which[num_out++] = other.out_which[i];
        }
        nullable = nullable || other.nullable;
    }

    template <class Inst>
    RegexFragment Concat(Inst *inst, RegexFragment next) const {
        if (!num_out) return next;
        if (!next.num_out) return *this;
        Patch(inst, next.start);
        next.start = start;
        next.nullable = nullable && next.nullable;
        return next;
    }

    template <class Inst, class EmitSplit>
    RegexFragment Quantify(Inst *inst, uint8_t op, bool lazy, EmitSplit split, bool &ok) const {
        if (!num_out || !ok) return *this;
        auto branch = [&]() {
            const uint8_t pc = split(lazy ? 255u : start, lazy ? start : 255u);
            auto result = Single(pc, true);
            result.out_which[0] = lazy ? 1u : 2u;
            return result;
        };
        auto loop = branch();
        if (op == '?') {
            loop.AppendOut(*this, ok);
            return loop;
        }
        Patch(inst, loop.start);
        if (op == '+') {
            loop.start = start;
            loop.nullable = nullable;
        } else if (nullable) {
            // With X* the first empty traversal must reach an exit before
            // the VM deduplicates the entry PC. RE2 uses (X+)? for this.
            auto entry = branch();
            entry.AppendOut(loop, ok);
            return entry;
        }
        return loop;
    }
};

} // namespace tenzza::common::text
