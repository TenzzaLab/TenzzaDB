#pragma once

#include "common/runtime_utils/jit_cache_key.hpp"
#include "tenzza_expr_api.h"

#include <memory>
#include <string>

namespace tenzza::jit {

struct StructuralJitProgram;
class CompiledJitModule;
using JitModuleHandle = std::shared_ptr<CompiledJitModule>;

using tenzza::common::runtime_utils::LruCache;

int Acquire(const StructuralJitProgram& program, int device, const std::string& arch,
            bool block, JitModuleHandle& result);
void CacheStats(TenzzaExprJitStats& stats);
void ClearCache();

}
