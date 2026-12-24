// SPDX-License-Identifier: Apache-2.0
#pragma once

#if defined(TENZZA_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_runtime.h>
#ifndef TENZZA_GPU_BACKEND_ROCM
#define TENZZA_GPU_BACKEND_ROCM 1
#endif
template <class Fn>
inline void tenzzaPreferMaxSharedCarveout(Fn) {}
#else
#include <cuda_runtime.h>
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
#endif

using hipError_t = cudaError_t;
using hipStream_t = cudaStream_t;
using hipEvent_t = cudaEvent_t;
using hipStreamCaptureStatus = cudaStreamCaptureStatus;
using hipDeviceAttribute_t = cudaDeviceAttr;
using hipDeviceProp_t = cudaDeviceProp;

constexpr hipError_t hipSuccess = cudaSuccess;
constexpr hipError_t hipErrorOutOfMemory = cudaErrorMemoryAllocation;
constexpr hipError_t hipErrorNotReady = cudaErrorNotReady;
constexpr hipDeviceAttribute_t hipDeviceAttributeL2CacheSize = cudaDevAttrL2CacheSize;
constexpr hipDeviceAttribute_t hipDeviceAttributeMultiprocessorCount =
    cudaDevAttrMultiProcessorCount;
constexpr hipDeviceAttribute_t hipDeviceAttributeWarpSize = cudaDevAttrWarpSize;
constexpr hipDeviceAttribute_t hipDeviceAttributeMaxSharedMemoryPerBlock =
    cudaDevAttrMaxSharedMemoryPerBlock;
constexpr hipDeviceAttribute_t hipDeviceAttributeMaxThreadsPerBlock =
    cudaDevAttrMaxThreadsPerBlock;
constexpr hipDeviceAttribute_t hipDeviceAttributeIntegrated = cudaDevAttrIntegrated;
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
inline void tenzzaPreferMaxSharedCarveout(Fn fn) {
    (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                               cudaSharedmemCarveoutMaxShared);
}
#endif

inline void ClearHipNotReadyLastError() noexcept {
    if (hipPeekAtLastError() == hipErrorNotReady) {
        (void)hipGetLastError();
    }
}
