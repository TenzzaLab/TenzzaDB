// SPDX-License-Identifier: Apache-2.0
#pragma once

#if defined(TENZZA_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_runtime.h>
#include <cstdint>
#ifndef TENZZA_GPU_BACKEND_ROCM
#define TENZZA_GPU_BACKEND_ROCM 1
#endif
constexpr hipDeviceAttribute_t hipDeviceAttributeMaxSharedMemoryPerBlockOptin =
    hipDeviceAttributeMaxSharedMemoryPerBlock;
template <class Fn>
inline void tenzzaPreferMaxSharedCarveout(Fn) {}

#if defined(__HIPCC__) || defined(__HIP_DEVICE_COMPILE__)
__device__ __forceinline__ uint32_t tenzza_sys_atomic_load_u32(const uint32_t *ptr) {
    return __hip_atomic_load(ptr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ uint64_t tenzza_sys_atomic_load_u64(const uint64_t *ptr) {
    return __hip_atomic_load(ptr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ void tenzza_sys_atomic_store_u32(uint32_t *ptr, uint32_t val) {
    __hip_atomic_store(ptr, val, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ void tenzza_sys_atomic_store_u64(uint64_t *ptr, uint64_t val) {
    __hip_atomic_store(ptr, val, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ uint32_t tenzza_sys_atomic_add_u32(uint32_t *ptr, uint32_t val) {
    return __hip_atomic_fetch_add(ptr, val, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ void tenzza_sys_threadfence() {
    __threadfence_system();
}

__device__ __forceinline__ uint32_t tenzza_dev_atomic_load_u32(const uint32_t *ptr) {
    return __hip_atomic_load(ptr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
}

__device__ __forceinline__ void tenzza_dev_atomic_store_u32(uint32_t *ptr, uint32_t val) {
    __hip_atomic_store(ptr, val, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}

__device__ __forceinline__ uint32_t tenzza_dev_atomic_sub_u32(uint32_t *ptr, uint32_t val) {
    return __hip_atomic_fetch_sub(ptr, val, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
}
#endif
#else
#include <cuda_runtime.h>
#include <cstdint>
#ifdef __CUDACC__
#include <cuda/atomic>
#endif
#ifndef TENZZA_GPU_BACKEND_CUDA
#define TENZZA_GPU_BACKEND_CUDA 1
#endif

#ifdef __CUDACC__
constexpr int __HIP_MEMORY_SCOPE_AGENT = 0;

template <class T>
__device__ inline T __hip_atomic_load(const T *ptr, int /*order*/, int /*scope*/) {
    cuda::atomic_ref<const T, cuda::thread_scope_device> ref(*ptr);
    return ref.load(cuda::memory_order_acquire);
}

template <class T>
__device__ inline bool __hip_atomic_compare_exchange_strong(
    T *ptr, T *expected, T desired, int /*success_order*/, int /*fail_order*/, int /*scope*/) {
    cuda::atomic_ref<T, cuda::thread_scope_device> ref(*ptr);
    return ref.compare_exchange_strong(*expected, desired,
                                       cuda::memory_order_acq_rel,
                                       cuda::memory_order_acquire);
}

__device__ __forceinline__ uint32_t tenzza_sys_atomic_load_u32(const uint32_t *ptr) {
    cuda::atomic_ref<const uint32_t, cuda::thread_scope_system> ref(*ptr);
    return ref.load(cuda::memory_order_acquire);
}

__device__ __forceinline__ uint64_t tenzza_sys_atomic_load_u64(const uint64_t *ptr) {
    cuda::atomic_ref<const uint64_t, cuda::thread_scope_system> ref(*ptr);
    return ref.load(cuda::memory_order_acquire);
}

__device__ __forceinline__ void tenzza_sys_atomic_store_u32(uint32_t *ptr, uint32_t val) {
    cuda::atomic_ref<uint32_t, cuda::thread_scope_system> ref(*ptr);
    ref.store(val, cuda::memory_order_release);
}

__device__ __forceinline__ void tenzza_sys_atomic_store_u64(uint64_t *ptr, uint64_t val) {
    cuda::atomic_ref<uint64_t, cuda::thread_scope_system> ref(*ptr);
    ref.store(val, cuda::memory_order_release);
}

__device__ __forceinline__ uint32_t tenzza_sys_atomic_add_u32(uint32_t *ptr, uint32_t val) {
    cuda::atomic_ref<uint32_t, cuda::thread_scope_system> ref(*ptr);
    return ref.fetch_add(val, cuda::memory_order_acq_rel);
}

__device__ __forceinline__ void tenzza_sys_threadfence() {
    __threadfence_system();
}

__device__ __forceinline__ uint32_t tenzza_dev_atomic_load_u32(const uint32_t *ptr) {
    cuda::atomic_ref<const uint32_t, cuda::thread_scope_device> ref(*ptr);
    return ref.load(cuda::memory_order_acquire);
}

__device__ __forceinline__ void tenzza_dev_atomic_store_u32(uint32_t *ptr, uint32_t val) {
    cuda::atomic_ref<uint32_t, cuda::thread_scope_device> ref(*ptr);
    ref.store(val, cuda::memory_order_release);
}

__device__ __forceinline__ uint32_t tenzza_dev_atomic_sub_u32(uint32_t *ptr, uint32_t val) {
    cuda::atomic_ref<uint32_t, cuda::thread_scope_device> ref(*ptr);
    return ref.fetch_sub(val, cuda::memory_order_acq_rel);
}
#endif

using hipError_t = cudaError_t;
using hipStream_t = cudaStream_t;
using hipEvent_t = cudaEvent_t;
using hipStreamCaptureStatus = cudaStreamCaptureStatus;
using hipDeviceAttribute_t = cudaDeviceAttr;
using hipDeviceProp_t = cudaDeviceProp;
using hipFuncAttribute = cudaFuncAttribute;

constexpr hipError_t hipSuccess = cudaSuccess;
constexpr hipError_t hipErrorOutOfMemory = cudaErrorMemoryAllocation;
constexpr hipError_t hipErrorNotReady = cudaErrorNotReady;
constexpr hipDeviceAttribute_t hipDeviceAttributeL2CacheSize = cudaDevAttrL2CacheSize;
constexpr hipDeviceAttribute_t hipDeviceAttributeMultiprocessorCount =
    cudaDevAttrMultiProcessorCount;
constexpr hipDeviceAttribute_t hipDeviceAttributeWarpSize = cudaDevAttrWarpSize;
constexpr hipDeviceAttribute_t hipDeviceAttributeMaxSharedMemoryPerBlock =
    cudaDevAttrMaxSharedMemoryPerBlock;
constexpr hipDeviceAttribute_t hipDeviceAttributeMaxSharedMemoryPerBlockOptin =
    cudaDevAttrMaxSharedMemoryPerBlockOptin;
constexpr hipDeviceAttribute_t hipDeviceAttributeMaxThreadsPerBlock =
    cudaDevAttrMaxThreadsPerBlock;
constexpr hipDeviceAttribute_t hipDeviceAttributeIntegrated = cudaDevAttrIntegrated;
constexpr hipDeviceAttribute_t hipDeviceAttributeClockRate = cudaDevAttrClockRate;
constexpr hipDeviceAttribute_t hipDeviceAttributeMemoryClockRate = cudaDevAttrMemoryClockRate;
constexpr hipDeviceAttribute_t hipDeviceAttributeMemoryBusWidth = cudaDevAttrGlobalMemoryBusWidth;
constexpr hipDeviceAttribute_t hipDeviceAttributeCanMapHostMemory = cudaDevAttrCanMapHostMemory;
constexpr hipFuncAttribute hipFuncAttributeMaxDynamicSharedMemorySize =
    cudaFuncAttributeMaxDynamicSharedMemorySize;
constexpr unsigned int hipStreamNonBlocking = cudaStreamNonBlocking;
constexpr unsigned int hipEventDisableTiming = cudaEventDisableTiming;
constexpr cudaMemcpyKind hipMemcpyHostToDevice = cudaMemcpyHostToDevice;
constexpr cudaMemcpyKind hipMemcpyDeviceToHost = cudaMemcpyDeviceToHost;
constexpr cudaMemcpyKind hipMemcpyDeviceToDevice = cudaMemcpyDeviceToDevice;
constexpr hipStreamCaptureStatus hipStreamCaptureStatusNone = cudaStreamCaptureStatusNone;
#ifndef hipStreamPerThread
#define hipStreamPerThread cudaStreamPerThread
#endif

inline hipError_t hipGetDeviceCount(int *count) { return cudaGetDeviceCount(count); }
inline hipError_t hipGetDevice(int *device) { return cudaGetDevice(device); }
inline hipError_t hipSetDevice(int device) { return cudaSetDevice(device); }
inline hipError_t hipDeviceGetAttribute(int *value, hipDeviceAttribute_t attr, int device) {
    return cudaDeviceGetAttribute(value, attr, device);
}
inline hipError_t hipGetDeviceProperties(hipDeviceProp_t *prop, int device) {
    return cudaGetDeviceProperties(prop, device);
}
inline hipError_t hipDeviceSynchronize() { return cudaDeviceSynchronize(); }
inline hipError_t hipGetLastError() { return cudaGetLastError(); }
inline hipError_t hipPeekAtLastError() { return cudaPeekAtLastError(); }
inline const char *hipGetErrorString(hipError_t err) { return cudaGetErrorString(err); }

template <class T>
inline hipError_t hipMalloc(T **ptr, size_t size) {
    return cudaMalloc(reinterpret_cast<void **>(ptr), size);
}
inline hipError_t hipFree(void *ptr) { return cudaFree(ptr); }
inline hipError_t hipMemGetInfo(size_t *free, size_t *total) { return cudaMemGetInfo(free, total); }

constexpr unsigned int hipHostMallocDefault = cudaHostAllocDefault;
constexpr unsigned int hipHostMallocNonCoherent = cudaHostAllocDefault;
constexpr unsigned int hipHostMallocMapped = cudaHostAllocMapped;

template <class T>
inline hipError_t hipHostMalloc(T **ptr, size_t size, unsigned int flags = hipHostMallocDefault) {
    return cudaHostAlloc(reinterpret_cast<void **>(ptr), size, flags);
}
inline hipError_t hipHostFree(void *ptr) { return cudaFreeHost(ptr); }
template <typename T>
inline hipError_t hipHostGetDevicePointer(T **dev_ptr, void *host_ptr, unsigned int flags = 0u) {
    return cudaHostGetDevicePointer(reinterpret_cast<void **>(dev_ptr), host_ptr, flags);
}

inline hipError_t hipMemcpy(void *dst, const void *src, size_t count, cudaMemcpyKind kind) {
    return cudaMemcpy(dst, src, count, kind);
}
inline hipError_t hipMemcpyAsync(void *dst, const void *src, size_t count, cudaMemcpyKind kind,
                                 hipStream_t stream = nullptr) {
    return cudaMemcpyAsync(dst, src, count, kind, stream);
}
inline hipError_t hipMemset(void *dst, int value, size_t count) {
    return cudaMemset(dst, value, count);
}
inline hipError_t hipMemsetAsync(void *dst, int value, size_t count, hipStream_t stream = nullptr) {
    return cudaMemsetAsync(dst, value, count, stream);
}
inline hipError_t hipStreamCreateWithFlags(hipStream_t *stream, unsigned int flags) {
    return cudaStreamCreateWithFlags(stream, flags);
}
inline hipError_t hipStreamDestroy(hipStream_t stream) { return cudaStreamDestroy(stream); }
inline hipError_t hipStreamSynchronize(hipStream_t stream) { return cudaStreamSynchronize(stream); }
inline hipError_t hipStreamQuery(hipStream_t stream) { return cudaStreamQuery(stream); }
inline hipError_t hipStreamWaitEvent(hipStream_t stream, hipEvent_t event, unsigned int flags = 0) {
    return cudaStreamWaitEvent(stream, event, flags);
}
inline hipError_t hipStreamIsCapturing(hipStream_t stream, hipStreamCaptureStatus *status) {
    return cudaStreamIsCapturing(stream, status);
}
inline hipError_t hipEventCreateWithFlags(hipEvent_t *event, unsigned int flags) {
    return cudaEventCreateWithFlags(event, flags);
}
inline hipError_t hipEventDestroy(hipEvent_t event) { return cudaEventDestroy(event); }
inline hipError_t hipEventRecord(hipEvent_t event, hipStream_t stream = nullptr) {
    return cudaEventRecord(event, stream);
}
inline hipError_t hipEventSynchronize(hipEvent_t event) { return cudaEventSynchronize(event); }
inline hipError_t hipEventQuery(hipEvent_t event) { return cudaEventQuery(event); }
inline hipError_t hipEventElapsedTime(float *ms, hipEvent_t start, hipEvent_t end) {
    return cudaEventElapsedTime(ms, start, end);
}
template <class Fn>
inline hipError_t hipFuncSetAttribute(Fn fn, hipFuncAttribute attr, int value) {
    return cudaFuncSetAttribute(fn, attr, value);
}
template <class Fn>
inline void tenzzaPreferMaxSharedCarveout(Fn fn) {
    (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                               cudaSharedmemCarveoutMaxShared);
}
#endif

namespace tenzza::runtime {

// Opts a kernel into >default dynamic shared memory (e.g. >48 KiB on SM 8.9/9.0/10.0) when needed.
template <class Fn>
inline hipError_t EnableDynamicSmemOptIn(Fn kernel_fn, uint32_t dyn_smem_bytes,
                                         uint32_t default_smem_bytes = 49152u) {
    if (dyn_smem_bytes <= default_smem_bytes) return hipSuccess;
    return hipFuncSetAttribute(kernel_fn, hipFuncAttributeMaxDynamicSharedMemorySize,
                               static_cast<int>(dyn_smem_bytes));
}

#if defined(__CUDACC__) || defined(__HIPCC__) || defined(__HIP_DEVICE_COMPILE__)

__device__ __forceinline__ uint32_t WarpLaneCount() {
    return static_cast<uint32_t>(warpSize);
}

__device__ __forceinline__ uint32_t WarpLaneId() {
    return threadIdx.x & (static_cast<uint32_t>(warpSize) - 1u);
}

__device__ __forceinline__ uint64_t WarpBelowMask() {
    return (1ULL << WarpLaneId()) - 1ULL;
}

__device__ __forceinline__ uint32_t WarpFirstLane(uint64_t mask) {
    return static_cast<uint32_t>(__ffsll(static_cast<long long>(mask)) - 1);
}

__device__ __forceinline__ uint32_t WarpBitCount(uint64_t mask) {
    return static_cast<uint32_t>(__popcll(static_cast<unsigned long long>(mask)));
}

__device__ __forceinline__ uint64_t WarpActiveMask() {
#if defined(TENZZA_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
    return static_cast<uint64_t>(__ballot(1));
#else
    return static_cast<uint64_t>(__activemask());
#endif
}

__device__ __forceinline__ uint64_t WarpBallot(bool pred) {
#if defined(TENZZA_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
    return static_cast<uint64_t>(__ballot(pred ? 1 : 0));
#else
    return static_cast<uint64_t>(__ballot_sync(0xFFFFFFFFu, pred ? 1 : 0));
#endif
}

__device__ __forceinline__ bool WarpAny(bool pred) {
#if defined(TENZZA_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
    return __any(pred ? 1 : 0) != 0;
#else
    return __any_sync(0xFFFFFFFFu, pred ? 1 : 0) != 0;
#endif
}

template <class T>
__device__ __forceinline__ T WarpShfl(T val, int src_lane) {
#if defined(TENZZA_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
    if constexpr (sizeof(T) == 8u) {
        uint64_t bits = 0ULL;
        __builtin_memcpy(&bits, &val, sizeof(bits));
        const uint32_t lo =
            static_cast<uint32_t>(__shfl(static_cast<unsigned int>(bits), src_lane));
        const uint32_t hi =
            static_cast<uint32_t>(__shfl(static_cast<unsigned int>(bits >> 32u), src_lane));
        const uint64_t out_bits =
            static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32u);
        T out{};
        __builtin_memcpy(&out, &out_bits, sizeof(out));
        return out;
    } else {
        return __shfl(val, src_lane);
    }
#else
    return __shfl_sync(0xFFFFFFFFu, val, src_lane);
#endif
}

__device__ __forceinline__ uint64_t WarpMatchAny(uint64_t active_mask, uint64_t val) {
#if defined(TENZZA_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    return static_cast<uint64_t>(__match_any_sync(static_cast<unsigned int>(active_mask), val));
#else
    uint64_t rem = active_mask;
    uint64_t result = 0ULL;
    while (rem != 0ULL) {
        const int leader = static_cast<int>(WarpFirstLane(rem));
        const uint64_t lv = WarpShfl(val, leader);
        const bool eq = (lv == val);
        const uint64_t gm = WarpBallot(eq) & rem;
        if (eq) result = gm;
        rem &= ~(gm | (1ULL << static_cast<uint32_t>(leader)));
    }
    return result;
#endif
}

#endif // device compile

} // namespace tenzza::runtime

inline void ClearHipNotReadyLastError() noexcept {
    if (hipPeekAtLastError() == hipErrorNotReady) {
        (void)hipGetLastError();
    }
}
