// SPDX-License-Identifier: Apache-2.0
// Pure host C++20/C++23 CUDA (NVRTC) & AMD ROCm HIP (hipRTC) dialect implementation
// over DialectOps. Supports both warp32 and wave64 with zero raw CUDA runtime APIs.
#pragma once

#include "expr/jit_codegen/dialect_ops.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace tenzza::jit {

class CudaHipDialect final : public DialectOps {
public:
    CudaHipDialect() = default;
    ~CudaHipDialect() override = default;

    DialectKind Kind() const noexcept override { return DialectKind::CUDA_HIP; }

    std::string ScalarTypeName(int32_t dtype) const override;
    std::string WideTypeName() const override;

    std::string GlobalPtr(const std::string &type,
                          bool is_const = false,
                          bool restrict_qual = true) const override;
    std::string ConstPtr(const std::string &type,
                         bool restrict_qual = true) const override;
    std::string SharedDecl(const std::string &type,
                           const std::string &name,
                           const std::string &array_suffix = {}) const override;

    std::string KernelAttr(uint32_t block_threads,
                           uint32_t min_blocks = 2u) const override;
    std::string KernelEntryHeader(const std::string &entry_name,
                                  uint32_t block_threads,
                                  uint32_t min_blocks,
                                  const std::vector<std::string> &params) const override;
    std::string ThreadIdxX() const override;
    std::string BlockIdxX() const override;
    std::string BlockDimX() const override;
    std::string GridDimX() const override;

    std::string BlockBarrier() const override;
    void EmitWaveBallot64(const std::string &pred_expr,
                          const std::string &dst_word_var,
                          const std::string &s_wmask_expr,
                          const std::string &tid_expr,
                          const std::string &indent,
                          std::string &out) const override;
    void EmitFilterSubTileZeroSkip(const std::string &u_expr,
                                   const std::string &sw0_expr,
                                   const std::string &swe_expr,
                                   const std::string &tid_expr,
                                   const std::string &indent,
                                   std::string &out) const override;
    void EmitFilterSubTileBallot(const std::string &pred_expr,
                                 const std::string &u_expr,
                                 const std::string &sub_row_expr,
                                 const std::string &tid_expr,
                                 const std::string &indent,
                                 std::string &out) const override;
    void EmitFilterTileFlushWmask(const std::string &w0_expr,
                                  const std::string &we_expr,
                                  const std::string &tid_expr,
                                  const std::string &indent,
                                  std::string &out) const override;
    std::string AtomicAddU64(const std::string &ptr_expr,
                             const std::string &val_expr) const override;
    std::string AtomicOrU32(const std::string &ptr_expr,
                            const std::string &val_expr) const override;
    std::string AtomicAddF64(const std::string &ptr_expr,
                             const std::string &val_expr) const override;

    std::string BitsToFloatExpr(const std::string &bits_expr) const override;
    std::string BitsToDoubleExpr(const std::string &bits_expr) const override;
    std::string CanonicalizeNegZeroExpr(int32_t dtype,
                                        const std::string &val_expr) const override;
    std::string CanonicalizeNaNExpr(int32_t dtype,
                                    const std::string &val_expr) const override;

    void EmitPrelude(const StagePreludeFlags &flags, std::string &out) const override;
    void EmitEpilogue(std::string &out) const override;
};

} // namespace tenzza::jit
