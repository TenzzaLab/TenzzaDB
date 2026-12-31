// SPDX-License-Identifier: Apache-2.0
// Persistent on-disk cubin/ptx/hsaco binary cache for Whole-Stage E5 & StageIR JIT modules.
// Atomic temp-file + rename() with binary header validation, FNV-1a checksum, and
// read-only prewarmed seed cache fallback with strict test isolation.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace tenzza::jit {

#ifndef TENZZA_GPU_BACKEND_ROCM
inline constexpr const char *kJitDiskCacheAbiVer = "v7_cuda_e5";
inline constexpr const char *kStageJitDiskCacheAbiVer = "v9_cuda_stage";
#else
inline constexpr const char *kJitDiskCacheAbiVer = "v7_rocm_e5";
inline constexpr const char *kStageJitDiskCacheAbiVer = "v9_rocm_stage";
#endif

// Returns true unless TENZZA_JIT_DISK_CACHE is explicitly disabled (0/false/no/off).
bool IsJitDiskCacheEnabled();

// Returns false if TENZZA_JIT_DISK_CACHE or TENZZA_JIT_SEED_CACHE is disabled (0/false/no/off).
bool IsJitSeedCacheEnabled();

// Returns true if TENZZA_JIT_DISK_CACHE_CLEAR is enabled (1/true/yes/on).
bool ShouldClearJitDiskCacheOnClearCall();

// Resolves user disk cache root directory (TENZZA_JIT_DISK_CACHE_DIR or ~/.cache/tenzza/jit_cache).
std::string GetJitDiskCacheRootDir();

// Resolves read-only prewarmed seed cache directory with strict B5 isolation:
//   1. If TENZZA_JIT_SEED_DIR is explicitly set and non-empty, returns it.
//   2. Else if TENZZA_JIT_DISK_CACHE_DIR is explicitly set and non-empty, returns ""
//      (disables default installed seed fallback for isolated temp-dir tests).
//   3. Else probes share/tenzza/jit_seed relative to the loaded binary/library, or
//      $HOME/.cache/tenzza/jit_seed if present.
std::string GetJitSeedCacheRootDir();

// Attempts to load and validate a cached binary from the user disk cache.
// Returns true and populates bytes_out on valid hit; returns false on miss or corrupt/mismatched entry.
bool LoadJitBinaryFromDisk(const std::string &gpu_arch,
                           const std::string &abi_ver,
                           const std::string &ir_hash,
                           const std::string &kernel_name,
                           std::vector<uint8_t> &bytes_out);

// Checks user disk cache first; on miss, checks read-only seed cache (when enabled) using
// identical header + FNV-1a checksum validation. Never writes to the seed directory.
// Sets *from_seed_out = true iff served from the read-only seed directory.
bool LoadJitBinaryFromDiskOrSeed(const std::string &gpu_arch,
                                 const std::string &abi_ver,
                                 const std::string &ir_hash,
                                 const std::string &kernel_name,
                                 std::vector<uint8_t> &bytes_out,
                                 bool *from_seed_out = nullptr);

// Atomically persists a compiled binary via <hash>.<pid>.<tid>.tmp -> <hash>.bin rename().
// Never exposes torn reads to concurrent processes or threads.
bool StoreJitBinaryToDisk(const std::string &gpu_arch,
                          const std::string &abi_ver,
                          const std::string &ir_hash,
                          const std::string &kernel_name,
                          const std::vector<uint8_t> &bytes);

// Safely removes only .bin and .tmp files inside the resolved user JIT disk cache directory.
// Never modifies the read-only seed cache directory.
void ClearDiskCache();

} // namespace tenzza::jit
