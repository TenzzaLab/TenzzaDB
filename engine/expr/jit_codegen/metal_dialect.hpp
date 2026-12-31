// SPDX-License-Identifier: Apache-2.0
// Pure host C++20/C++23 Apple Metal Shading Language (MSL) dialect implementation (J12 / P1-6).
// Zero Objective-C++ or Apple framework headers; compiles cleanly on Linux & macOS with -Werror.
#pragma once

#include "expr/jit_codegen/dialect_ops.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace tenzza::jit {

class StageEmitter;
struct StageIR;

class MetalDialect final : public DialectOps {
public:
    MetalDialect() = default;
    ~MetalDialect() override = default;

    DialectKind Kind() const noexcept override { return DialectKind::METAL; }
    std::string ScalarTypeName(int32_t dtype) const override;
    std::string WideTypeName() const override { return {}; }
    std::string GlobalPtr(const std::string &t, bool c = false, bool = true) const override { return c ? ("const device " + t + "*") : ("device " + t + "*"); }
    std::string ConstPtr(const std::string &t, bool = true) const override { return "constant " + t + "*"; }
    std::string SharedDecl(const std::string &t, const std::string &n, const std::string &s = {}) const override { return "threadgroup " + t + " " + n + s + ";"; }
    std::string KernelAttr(uint32_t, uint32_t = 2u) const override { return "kernel"; }
    std::string KernelEntryHeader(const std::string &entry_name, uint32_t block_threads, uint32_t min_blocks,
                                  const std::vector<std::string> &params) const override;
    std::string ThreadIdxX() const override { return "msl_tid"; }
    std::string BlockIdxX() const override { return "msl_bid"; }
    std::string BlockDimX() const override { return "msl_bdim"; }
    std::string GridDimX() const override { return "msl_gdim"; }
    std::string BlockBarrier() const override { return "threadgroup_barrier(mem_flags::mem_threadgroup);"; }
    void EmitWaveBallot64(const std::string &pred_expr, const std::string &dst_word_var, const std::string &s_wmask_expr,
                          const std::string &tid_expr, const std::string &indent, std::string &out) const override;
    void EmitFilterSubTileZeroSkip(const std::string &u_expr, const std::string &sw0_expr, const std::string &swe_expr,
                                   const std::string &tid_expr, const std::string &indent, std::string &out) const override;
    void EmitFilterSubTileBallot(const std::string &pred_expr, const std::string &u_expr, const std::string &sub_row_expr,
                                 const std::string &tid_expr, const std::string &indent, std::string &out) const override;
    void EmitFilterTileFlushWmask(const std::string &w0_expr, const std::string &we_expr, const std::string &tid_expr,
                                  const std::string &indent, std::string &out) const override;
    std::string AtomicAddU64(const std::string &p, const std::string &v) const override { return "atomicAddU64(" + p + ", " + v + ")"; }
    std::string AtomicOrU32(const std::string &p, const std::string &v) const override { return "atomicOrU32(" + p + ", " + v + ")"; }
    std::string AtomicAddF64(const std::string &, const std::string &) const override { return {}; }
    std::string BitsToFloatExpr(const std::string &b) const override { return "asFloat(" + b + ")"; }
    std::string BitsToDoubleExpr(const std::string &) const override { return {}; }
    std::string CanonicalizeNegZeroExpr(int32_t dt, const std::string &v) const override { return (dt == TENZZA_DTYPE_F32) ? ("canonNegZeroF32(" + v + ")") : v; }
    std::string CanonicalizeNaNExpr(int32_t dt, const std::string &v) const override { return (dt == TENZZA_DTYPE_F32) ? ("canonicalNaN(" + v + ")") : v; }
    void EmitPrelude(const StagePreludeFlags &flags, std::string &out) const override;
    void EmitEpilogue(std::string &out) const override { out += "#undef computeBlockChunk\n#undef packBlockBits256\n"; }
};

bool ValidateMetalStageSupport(const StageIR &ir, std::string &error_out);
void NormalizeMslIntSuffixes(std::string &src);
void EmitMetalProbeDeviceHelpers(std::string &out);
void RegisterMetalStageSinkEmitters(StageEmitter &emitter);

} // namespace tenzza::jit
