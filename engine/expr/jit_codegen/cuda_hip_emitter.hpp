#pragma once

#include "structural_ir.hpp"

namespace tenzza::jit {

class CudaHipEmitter final : public JitSourceEmitter {
public:
    bool Eligible(const StructuralJitProgram &program) const;
    bool Emit(const StructuralJitProgram &program, std::string &source,
              std::string &entry, std::string &error) const override;
};

}
