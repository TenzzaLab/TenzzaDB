#include "storage/tzdb_delta.hpp"
#include "runtime/prim_compat.hpp"
#include "tenzza_storage_api.h"

namespace tenzza::storage::tzdb::delta {
namespace {

constexpr unsigned kThreads = 256u;

class DeviceScope {
    int previous_ = -1;
    bool changed_ = false;

public:
    bool Select(int device) {
        if (hipGetDevice(&previous_) != hipSuccess) return false;
        if (device == previous_) return true;
        changed_ = hipSetDevice(device) == hipSuccess;
        return changed_;
    }

    ~DeviceScope() {
        if (changed_) (void)hipSetDevice(previous_);
    }
};

struct ScanWorkspace {
    uint64_t *offsets = nullptr;
    void *scratch = nullptr;

    ~ScanWorkspace() {
        if (scratch) (void)hipFree(scratch);
        if (offsets) (void)hipFree(offsets);
    }
};

__device__ uint64_t WordIndex() {
    return static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
}

__global__ void CountAlive(const uint64_t *deleted, RowRange range, uint64_t *counts) {
    const uint64_t word = WordIndex();
    if (word == 0u) counts[range.Words()] = 0u;
    if (word < range.Words()) counts[word] = __popcll(range.AliveWord(deleted, word));
}

__global__ void ScatterAlive(const uint64_t *deleted, RowRange range,
                             const uint64_t *offsets, uint32_t *ids) {
    const uint64_t word = WordIndex();
    if (word >= range.Words()) return;
    uint64_t alive = range.AliveWord(deleted, word);
    uint64_t position = offsets[word];
    const uint64_t base = range.offset + word * 64u;
    while (alive != 0u) {
        const unsigned bit = static_cast<unsigned>(__ffsll(static_cast<long long>(alive)) - 1);
        ids[position++] = static_cast<uint32_t>(base + bit);
        alive &= alive - 1u;
    }
}

__global__ void MaskFilter(uint64_t *filter, const uint64_t *deleted, RowRange range) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t word = WordIndex(); word < range.Words(); word += stride) {
        filter[word] &= ~(range.LoadShiftedDeleteWord(deleted, word) & range.ValidBits(word));
    }
}

}
}

extern "C" int32_t tenzza_tzdb_delta_build_alive_row_ids(
    const uint64_t *d_delete_bits, uint64_t row_offset, uint64_t row_count,
    uint32_t *d_alive_row_ids_out, uint64_t *h_alive_count_out, int32_t device_id) {
    using namespace tenzza::storage::tzdb::delta;
    if (!h_alive_count_out) return TENZZA_CODEC_ERR_INVALID_ARG;
    *h_alive_count_out = 0u;
    if (row_count == 0u) return TENZZA_CODEC_OK;
    if (!d_delete_bits || !d_alive_row_ids_out || device_id < 0) return TENZZA_CODEC_ERR_INVALID_ARG;
    if (row_offset > UINT32_MAX || row_count - 1u > UINT32_MAX - row_offset) {
        return TENZZA_CODEC_ERR_OUTPUT_OVERFLOW;
    }

    DeviceScope device;
    if (!device.Select(device_id)) return TENZZA_CODEC_ERR_DEVICE;
    const RowRange range{row_offset, row_count};
    const size_t items = range.Words() + 1u;
    const unsigned blocks = static_cast<unsigned>((range.Words() + kThreads - 1u) / kThreads);
    ScanWorkspace workspace;
    if (hipMalloc(&workspace.offsets, items * sizeof(uint64_t)) != hipSuccess) {
        return TENZZA_CODEC_ERR_DEVICE;
    }
    size_t bytes = 0u;
    const auto scan = [&]() {
        return tenzza::runtime::prim::ExclusiveSum(workspace.scratch, bytes, workspace.offsets,
                                                   workspace.offsets, items, nullptr);
    };
    if (scan() != hipSuccess || hipMalloc(&workspace.scratch, bytes ? bytes : 1u) != hipSuccess) {
        return TENZZA_CODEC_ERR_DEVICE;
    }
    CountAlive<<<blocks, kThreads>>>(d_delete_bits, range, workspace.offsets);
    if (hipGetLastError() != hipSuccess || scan() != hipSuccess) return TENZZA_CODEC_ERR_DEVICE;
    ScatterAlive<<<blocks, kThreads>>>(d_delete_bits, range, workspace.offsets, d_alive_row_ids_out);
    if (hipGetLastError() != hipSuccess ||
        hipMemcpy(h_alive_count_out, workspace.offsets + range.Words(), sizeof(uint64_t),
                  hipMemcpyDeviceToHost) != hipSuccess) {
        return TENZZA_CODEC_ERR_DEVICE;
    }
    return TENZZA_CODEC_OK;
}

extern "C" int32_t tenzza_tzdb_delta_mask_filter_bits(
    uint64_t *d_filter_bits_inout, const uint64_t *d_delete_bits, uint64_t row_offset,
    uint64_t row_count, int32_t device_id) {
    using namespace tenzza::storage::tzdb::delta;
    if (row_count == 0u) return TENZZA_CODEC_OK;
    if (!d_filter_bits_inout || !d_delete_bits || device_id < 0 ||
        row_count - 1u > UINT64_MAX - row_offset) {
        return TENZZA_CODEC_ERR_INVALID_ARG;
    }
    DeviceScope device;
    if (!device.Select(device_id)) return TENZZA_CODEC_ERR_DEVICE;
    const RowRange range{row_offset, row_count};
    const uint64_t blocks = (range.Words() + kThreads - 1u) / kThreads;
    const unsigned grid = static_cast<unsigned>(blocks > 65535u ? 65535u : blocks);
    MaskFilter<<<grid, kThreads>>>(d_filter_bits_inout, d_delete_bits, range);
    if (hipGetLastError() != hipSuccess || hipStreamSynchronize(nullptr) != hipSuccess) {
        return TENZZA_CODEC_ERR_DEVICE;
    }
    return TENZZA_CODEC_OK;
}
