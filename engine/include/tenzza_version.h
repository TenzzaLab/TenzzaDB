/* SPDX-License-Identifier: Apache-2.0
 * Pure-C11 ABI Version, Status Codes, Backend Enumeration & Device Probe API.
 * Host-safe header: zero vendor GPU runtime, LibTorch, or DuckDB C++ types.
 */
#ifndef TENZZA_VERSION_H
#define TENZZA_VERSION_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TENZZA_ABI_VERSION 1u
#define TENZZA_ABI_MINOR 4u

typedef enum TenzzaStatus {
    TENZZA_OK = 0,
    TENZZA_ERR_INVALID_ARG = -1,
    TENZZA_ERR_UNSUPPORTED = -2,
    TENZZA_ERR_DEVICE_ALLOC = -3,
    TENZZA_ERR_KERNEL_LAUNCH = -4,
    TENZZA_ERR_OVERFLOW = -5,
    TENZZA_ERR_EMPTY_OR_BOUNDS = -6,
    TENZZA_ERR_BUFFER_TOO_SMALL = -7,
    TENZZA_ERR_NON_BINARY_COLLATION = -8,
    TENZZA_ERR_CORRUPT_INPUT = -9,
    TENZZA_ERR_DEVICE = -10,
    TENZZA_ERR_CANCELLED = -11
} TenzzaStatus;

/* GPU compute backend identifier (reserves Metal for Apple Silicon UMA). */
typedef enum TenzzaBackendKind {
    TENZZA_BACKEND_UNKNOWN = 0,
    TENZZA_BACKEND_CUDA = 1,
    TENZZA_BACKEND_ROCM = 2,
    TENZZA_BACKEND_METAL = 3
} TenzzaBackendKind;

/* Hardware-agnostic device capability summary. */
typedef struct TenzzaDeviceInfo {
    int32_t device_id;
    int32_t backend_kind;              /* TenzzaBackendKind */
    uint64_t total_vram_bytes;
    uint64_t l2_cache_bytes;
    uint32_t multiprocessor_count;
    uint32_t warp_size;
    uint32_t max_shared_mem_per_block;
    uint8_t unified_memory;            /* 1 on UMA platforms (e.g. Apple Silicon / APU), 0 on discrete */
    uint8_t _pad[3];
    char name[128];
} TenzzaDeviceInfo;

/* Returns 0 on success and sets *count_out to the number of visible GPU devices; non-zero on error. */
int32_t tenzza_device_count(int32_t *count_out);

/* Probes device_id with a minimal allocation + kernel launch.
 * Returns 1 if available and healthy, 0 otherwise (populating error_buf when non-NULL). */
int32_t tenzza_device_available(int32_t device_id, char *error_buf, size_t error_cap);

/* Populates hardware-agnostic device characteristics for device_id.
 * Returns TENZZA_OK (0) on success, negative TenzzaStatus on error. */
int32_t tenzza_device_info(int32_t device_id, TenzzaDeviceInfo *info_out);

/* Pre-warms GPU runtime context, kernel modules, pinned ring pool, and scratch arenas.
 * Returns 0 on success, -1 if no GPU device is available or warmup fails. */
int32_t tenzza_warmup_runtime(void);

#ifdef __cplusplus
}
#endif

#endif /* TENZZA_VERSION_H */
