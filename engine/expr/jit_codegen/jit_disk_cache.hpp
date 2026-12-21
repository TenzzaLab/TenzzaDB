// SPDX-License-Identifier: Apache-2.0
// Persistent on-disk cubin/ptx/hsaco binary cache for Whole-Stage E5 JIT modules.
// Atomic temp-file + rename() with binary header validation and FNV-1a checksum.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace tenzza::jit {

#ifndef TENZZA_GPU_BACKEND_ROCM
inline constexpr const char *kJitDiskCacheAbiVer = "v1_cuda_e5r1a";
#else
inline constexpr const char *kJitDiskCacheAbiVer = "v1_rocm_e5r1a";
#endif

// Returns true unless TENZZA_JIT_DISK_CACHE is explicitly disabled (0/false/no/off).
bool IsJitDiskCacheEnabled();

// Returns true if TENZZA_JIT_DISK_CACHE_CLEAR is enabled (1/true/yes/on).
bool ShouldClearJitDiskCacheOnClearCall();

// Resolves cache root directory (TENZZA_JIT_DISK_CACHE_DIR or ~/.cache/tenzza/jit_cache).
std::string GetJitDiskCacheRootDir();

// Attempts to load and validate a cached binary for (gpu_arch, abi_ver, ir_hash, kernel_name).
// Returns true and populates bytes_out on valid hit; returns false on miss or corrupt/mismatched entry.
bool LoadJitBinaryFromDisk(const std::string &gpu_arch,
                           const std::string &abi_ver,
                           const std::string &ir_hash,
                           const std::string &kernel_name,
                           std::vector<uint8_t> &bytes_out);

// Atomically persists a compiled binary via <hash>.<pid>.<tid>.tmp -> <hash>.bin rename().
// Never exposes torn reads to concurrent processes or threads.
bool StoreJitBinaryToDisk(const std::string &gpu_arch,
                          const std::string &abi_ver,
                          const std::string &ir_hash,
                          const std::string &kernel_name,
                          const std::vector<uint8_t> &bytes);

// Safely removes only .bin and .tmp files inside the resolved JIT disk cache directory.
void ClearDiskCache();

} // namespace tenzza::jit
