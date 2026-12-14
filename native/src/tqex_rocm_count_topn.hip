// SPDX-License-Identifier: Apache-2.0
#include "tqex_rocm_count_topn.hpp"
#include "tqex_gpu_compat.hpp"
#include "tqex_fast_pool.hpp"
#include <atomic>
#include "tqex_sort_c_api.h"
#include <cstdio>
#include <algorithm>

namespace tqex_gpu_store_internal {
bool WarmScratchArena(int device_id);
} // namespace tqex_gpu_store_internal

namespace {
__global__ void WriteProbe(int64_t *value) { *value = 1; }

template<bool Desc>
__global__ void BlockTop(const int64_t *counts, const int64_t *input, int64_t length,
                         int keep, int64_t *output) {
    __shared__ int64_t values[kCountTopNBlock], ids[kCountTopNBlock];
    const int lane = threadIdx.x;
    const auto pos = int64_t(blockIdx.x) * kCountTopNBlock + lane;
    const auto id = pos >= length ? -1 : (input ? input[pos] : pos);
    ids[lane] = id;
    values[lane] = id < 0 ? 0 : counts[id];
    __syncthreads();
    // Local total order: valid before padding, then count, then lower dense ID.
    for (int width = 2; width <= kCountTopNBlock; width *= 2) {
        for (int distance = width / 2; distance; distance /= 2) {
            const int other = lane ^ distance;
            if (lane < other) {
                const auto a = ids[lane], b = ids[other];
                const auto x = values[lane], y = values[other];
                const bool b_first = b >= 0 && (a < 0 || (x == y ? b < a : (Desc ? y > x : y < x)));
                if (b_first != bool(lane & width)) {
                    ids[lane] = b;
                    ids[other] = a;
                    values[lane] = y;
                    values[other] = x;
                }
            }
            __syncthreads();
        }
    }
    if (lane < keep) {
        output[int64_t(blockIdx.x) * keep + lane] = ids[lane];
    }
}
} // namespace

const char *TqexRocmWriteProbe(int64_t *value, void *stream) {
    WriteProbe<<<1, 1, 0, static_cast<hipStream_t>(stream)>>>(value);
    const auto err = hipGetLastError();
    return err == hipSuccess ? nullptr : hipGetErrorString(err);
}
#ifdef TQEX_FAST_HIP_ONLY
extern "C" int tqex_rocm_fast_device_count(int *count) {
    return hipGetDeviceCount(count) == hipSuccess ? 0 : 1;
}
extern "C" int tqex_rocm_fast_device_available(int device, char *error, size_t cap) {
    static std::atomic<bool> dev0_verified{false};
    if (error && cap) error[0] = '\0';
    if (device == 0 && dev0_verified.load(std::memory_order_acquire)) {
        return 1;
    }
    int64_t *ptr = nullptr, value = 0;
    int count = 0;
    auto rc = hipGetDeviceCount(&count);
    if (rc == hipSuccess && (device < 0 || device >= count)) {
        if (error && cap) std::snprintf(error,cap,"invalid device ordinal: %d",device);
        return 0;
    }
    if (rc == hipSuccess) rc = hipSetDevice(device);
    if (rc == hipSuccess) rc = hipMalloc(&ptr,sizeof(value));
    if (rc == hipSuccess) rc = hipMemset(ptr,0,sizeof(value));
    if (rc == hipSuccess) {
        WriteProbe<<<1,1>>>(ptr);
        rc = hipGetLastError();
    }
    if (rc == hipSuccess) rc = hipMemcpy(&value,ptr,sizeof(value),hipMemcpyDeviceToHost);
    if (ptr) {
        auto freed = hipFree(ptr);
        if (rc == hipSuccess) rc = freed;
    }
    if (rc == hipSuccess && value == 1) {
        if (device == 0) {
            // Keep pinned staging slots and scratch arenas lazy on first cold query so
            // small cold queries allocate only the exact slot size they need (e.g. 8 MiB)
            // instead of paying synchronous multi-tens-of-ms hipHostMalloc upfront.
            // Explicit pre-warming remains available via tqex_gpu_store_warmup_runtime_v1().
            dev0_verified.store(true, std::memory_order_release);
        }
        return 1;
    }
    if (error && cap) std::snprintf(error,cap,"%s",rc != hipSuccess ? hipGetErrorString(rc) : "GPU probe mismatch");
    return 0;
}
#endif

namespace {
__device__ int CompareRow(TqexRowKeyView k, int64_t a, int64_t b) {
    const bool av = !k.valid || k.valid[a], bv = !k.valid || k.valid[b];
    if (av != bv) return av == k.null_first ? 1 : -1;
    if (!av) return 0;
    int cmp;
    if (k.type == 2) {
        const auto offsets = static_cast<const int64_t *>(k.values);
        auto x = offsets[a], y = offsets[b];
        const auto xe = offsets[a+1], ye = offsets[b+1];
        while (x < xe && y < ye && k.bytes[x] == k.bytes[y]) { ++x; ++y; }
        cmp = x == xe ? -(y != ye) : y == ye ? 1 : k.bytes[x] < k.bytes[y] ? -1 : 1;
    } else {
        const auto x = k.type ? static_cast<const int64_t *>(k.values)[a] : static_cast<const int32_t *>(k.values)[a];
        const auto y = k.type ? static_cast<const int64_t *>(k.values)[b] : static_cast<const int32_t *>(k.values)[b];
        cmp = (x > y) - (x < y);
    }
    return k.desc ? -cmp : cmp;
}
__global__ void RowWindow(TqexRowKeyView k, TqexRowKeyView l, int keys, const int64_t *in,
                          int64_t n, int keep, int64_t *out) {
    __shared__ int64_t ids[256];
    const int lane = threadIdx.x;
    const auto pos = int64_t(blockIdx.x)*256 + lane;
    ids[lane] = pos >= n ? -1 : in ? in[pos] : pos;
    __syncthreads();
    for (int width=2; width<=256; width*=2) for (int d=width/2; d; d/=2) {
        const int other=lane^d;
        if (lane<other) {
            const auto a=ids[lane], b=ids[other];
            int cmp = a < 0 ? int(b >= 0) : b < 0 ? -1 : CompareRow(k,a,b);
            if (!cmp && a>=0 && b>=0 && keys==2) cmp=CompareRow(l,a,b);
            if (!cmp) cmp=(a>b)-(a<b);
            if ((cmp>0) != bool(lane&width)) { ids[lane]=b; ids[other]=a; }
        }
        __syncthreads();
    }
    if (lane<keep) out[int64_t(blockIdx.x)*keep+lane]=ids[lane];
}
}
const char *TqexRocmRowWindowPass(TqexRowKeyView a, TqexRowKeyView b, int keys,
    const int64_t *ids, int64_t n, int blocks, int keep, int64_t *out, void *stream) {
    RowWindow<<<blocks,256,0,static_cast<hipStream_t>(stream)>>>(a,b,keys,ids,n,keep,out);
    auto err=hipGetLastError();
    return err==hipSuccess ? nullptr : hipGetErrorString(err);
}

extern "C" int32_t tqex_rocm_host_window_v1(const tqex_host_window_key *keys, int32_t nkeys,
    int64_t rows, int32_t window, int32_t device, int64_t *ids, size_t capacity, char *error, size_t error_capacity) {
    auto fail = [&](const char *msg) { if (error && error_capacity) std::snprintf(error,error_capacity,"%s",msg); return 1; };
    if (!keys || nkeys<1 || nkeys>2 || rows<1 || rows>INT32_MAX || window<1 || window>32 ||
        !ids || device<0 || capacity<size_t(std::min<int64_t>(rows,window))) return fail("invalid host window");
    const int keep=std::min<int64_t>(rows,window);
    size_t size=0;
    auto reserve=[&](size_t n) { const auto p=size; size+=(n+7)&~size_t(7); return p; };
    struct Layout { size_t values, bytes, validity, nvalues; } layout[2];
    for (int i=0;i<nkeys;i++) {
        const auto &k=keys[i]; const bool str=k.type==TQEX_SORT_SCALAR_STRING;
        if ((!str && k.type!=TQEX_SORT_SCALAR_INT64 && k.type!=TQEX_SORT_SCALAR_INT32) ||
            !k.values || k.byte_count<0 || k.byte_count>INT32_MAX || (k.byte_count && !k.bytes) ||
            (k.descending!=0 && k.descending!=1) || (k.nulls_first!=0 && k.nulls_first!=1)) return fail("invalid host sort key");
        if (str) {
            const auto *off=static_cast<const int64_t *>(k.values);
            if (off[0]!=0 || off[rows]!=k.byte_count || !std::is_sorted(off,off+rows+1)) return fail("invalid string offsets");
        }
        auto &l=layout[i]; l.nvalues=str?(rows+1)*8:rows*(k.type==TQEX_SORT_SCALAR_INT64?8:4);
        l.values=reserve(l.nvalues); l.bytes=reserve(k.byte_count); l.validity=reserve(k.validity?rows:0);
    }
    const auto tmpbytes=((rows+255)/256)*keep*sizeof(int64_t);
    const auto p0=reserve(tmpbytes), p1=reserve(tmpbytes);
    struct Scope {
        int prev=-1; hipStream_t stream=nullptr; uint8_t *allocation=nullptr;
        ~Scope() { if(stream) (void)hipStreamSynchronize(stream); if(allocation) (void)hipFree(allocation);
            if(prev>=0) (void)hipSetDevice(prev); }
    } s;
#define TQEX_WINDOW_HIP(call) do { const auto rc=(call); if(rc!=hipSuccess) return fail(hipGetErrorString(rc)); } while(false)
    TQEX_WINDOW_HIP(hipGetDevice(&s.prev));
    TQEX_WINDOW_HIP(hipSetDevice(device));
    // The API is synchronous and has no input device buffers. All transfers and
    // kernels use this calling thread's stream, including the final wait.
    s.stream = hipStreamPerThread;
    TQEX_WINDOW_HIP(hipMalloc(&s.allocation,size));
    TqexRowKeyView view[2]{};
    for (int i=0;i<nkeys;i++) {
        auto &k=keys[i]; auto &l=layout[i]; auto *mem=s.allocation;
        TQEX_WINDOW_HIP(hipMemcpyAsync(mem+l.values,k.values,l.nvalues,hipMemcpyHostToDevice,s.stream));
        if(k.byte_count) TQEX_WINDOW_HIP(hipMemcpyAsync(mem+l.bytes,k.bytes,k.byte_count,hipMemcpyHostToDevice,s.stream));
        if(k.validity) TQEX_WINDOW_HIP(hipMemcpyAsync(mem+l.validity,k.validity,rows,hipMemcpyHostToDevice,s.stream));
        view[i]={mem+l.values,mem+l.bytes,k.validity?mem+l.validity:nullptr,
            k.type==TQEX_SORT_SCALAR_STRING?2:int(k.type==TQEX_SORT_SCALAR_INT64),bool(k.descending),bool(k.nulls_first)};
    }
    int64_t *in=nullptr, *out=reinterpret_cast<int64_t *>(s.allocation+p0);
    for(auto n=rows;;) {
        const int blocks=(n+255)/256;
        if(const auto *err=TqexRocmRowWindowPass(view[0],view[1],nkeys,in,n,blocks,keep,out,s.stream)) return fail(err);
        if(blocks==1) break;
        in=out; out=reinterpret_cast<int64_t *>(s.allocation + (in==reinterpret_cast<int64_t *>(s.allocation+p0)?p1:p0));
        n=int64_t(blocks)*keep;
    }
    TQEX_WINDOW_HIP(hipMemcpyAsync(ids,out,keep*sizeof(int64_t),hipMemcpyDeviceToHost,s.stream));
    TQEX_WINDOW_HIP(hipStreamSynchronize(s.stream));
#undef TQEX_WINDOW_HIP
    return 0;
}

const char *TqexRocmCountTopNPass(const int64_t *counts, const int64_t *input_ids,
                                 int64_t length, int blocks, int keep, bool descending,
                                 int64_t *output_ids, void *stream) {
    const auto s = static_cast<hipStream_t>(stream);
    if (descending) {
        BlockTop<true><<<blocks, kCountTopNBlock, 0, s>>>(counts, input_ids, length, keep, output_ids);
    } else {
        BlockTop<false><<<blocks, kCountTopNBlock, 0, s>>>(counts, input_ids, length, keep, output_ids);
    }
    const auto err = hipGetLastError();
    return err == hipSuccess ? nullptr : hipGetErrorString(err);
}
