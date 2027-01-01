// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "tenzza_storage_api.h"
#include "tenzza_version.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <fcntl.h>
#include <limits>
#include <sys/types.h>

namespace tenzza::storage::lakehouse {

constexpr unsigned kDepth = 128u;
constexpr unsigned kRingSlots = 4u;
constexpr size_t kAlignment = 4096u;
constexpr size_t kSlabBytes = 8u * 1024u * 1024u;
constexpr size_t kGdsSlabBytes = 16u * 1024u * 1024u;

using Request = TenzzaLakehouseIoReadReq;
using Transport = TenzzaLakehouseIoTransport;

struct Range {
    int fd = -1;
    off_t offset = 0;
    unsigned char *host = nullptr;
    unsigned char *device = nullptr;
    size_t prefix = 0u;
    size_t bytes = 0u;
    unsigned read_size = 0u;
};

struct Wave {
    std::array<Range, kDepth> ranges{};
    unsigned count = 0u;
};

class Cursor {
public:
    Cursor(const Request *requests, uint32_t count) : requests_(requests), count_(count) {}

    bool done() {
        while (index_ < count_ && consumed_ == requests_[index_].byte_length) {
            ++index_;
            consumed_ = 0u;
        }
        return index_ == count_;
    }

    Wave next(unsigned char *slab, size_t capacity, unsigned max_ranges = kDepth) {
        Wave wave;
        const unsigned limit = std::min(kDepth, std::max(1u, max_ranges));
        size_t used = 0u;
        while (!done() && wave.count < limit && capacity - used >= kAlignment) {
            const Request &req = requests_[index_];
            if (!consumed_) {
#ifdef O_DIRECT
                const int fl = ::fcntl(req.fd, F_GETFL);
                direct_ = (fl >= 0) && ((fl & O_DIRECT) != 0);
#else
                direct_ = false;
#endif
            }
            const uint64_t offset = req.file_offset + consumed_;
            const size_t prefix = direct_ ? static_cast<size_t>(offset % kAlignment) : 0u;
            const size_t bytes =
                static_cast<size_t>(std::min<uint64_t>(req.byte_length - consumed_,
                                                       capacity - used - prefix));
            const size_t reserved = ((prefix + bytes + kAlignment - 1u) / kAlignment) * kAlignment;
            wave.ranges[wave.count++] = {
                req.fd,
                static_cast<off_t>(offset - prefix),
                slab + used,
                static_cast<unsigned char *>(req.d_dst_buf) + consumed_,
                prefix,
                bytes,
                static_cast<unsigned>(direct_ ? reserved : bytes),
            };
            used += reserved;
            consumed_ += bytes;
        }
        return wave;
    }

private:
    const Request *requests_;
    uint32_t count_;
    uint32_t index_ = 0u;
    uint64_t consumed_ = 0u;
    bool direct_ = false;
};

// Runtime GPUDirect Storage (cuFile) probe & direct-to-GPU batch-read entrypoints
// for HostIoProxy (pure lazy dlopen("libcufile.so.0") + dlsym; zero DT_NEEDED;
// zero-overhead transparent fallback when GDS driver or O_DIRECT is unavailable).
bool ProbeGdsCuFile(int32_t device_id) noexcept;
bool TryGdsReadBatchDirect(const Request *requests,
                           uint32_t count,
                           TenzzaStream stream,
                           int32_t device_id) noexcept;

} // namespace tenzza::storage::lakehouse
