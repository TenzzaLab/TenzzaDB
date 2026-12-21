#pragma once

#include "tenzza_storage_api.h"
#include "tenzza_version.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <fcntl.h>
#include <limits>
#include <sys/types.h>

namespace tenzza::storage::lakehouse {

constexpr unsigned kDepth = 16;
constexpr size_t kAlignment = 4096;
constexpr size_t kSlabBytes = 4 * 1024 * 1024;
using Request = TenzzaLakehouseIoReadReq;
using Transport = TenzzaLakehouseIoTransport;

struct Range {
    int fd;
    off_t offset;
    unsigned char *host;
    unsigned char *device;
    size_t prefix;
    size_t bytes;
    unsigned read_size;
};

struct Wave {
    std::array<Range, kDepth> ranges{};
    unsigned count = 0;
};

class Cursor {
public:
    Cursor(const Request *requests, uint32_t count) : requests_(requests), count_(count) {}

    bool done() {
        while (index_ < count_ && consumed_ == requests_[index_].byte_length) {
            ++index_;
            consumed_ = 0;
        }
        return index_ == count_;
    }

    Wave next(unsigned char *slab, size_t capacity) {
        Wave wave;
        size_t used = 0;
        while (!done() && wave.count < kDepth && capacity - used >= kAlignment) {
            const Request &req = requests_[index_];
            if (!consumed_) {
#ifdef O_DIRECT
                direct_ = (::fcntl(req.fd, F_GETFL) & O_DIRECT) != 0;
#endif
            }
            const uint64_t offset = req.file_offset + consumed_;
            const size_t prefix = direct_ ? offset % kAlignment : 0;
            const size_t bytes = std::min<uint64_t>(req.byte_length - consumed_, capacity - used - prefix);
            const size_t reserved = (prefix + bytes + kAlignment - 1) / kAlignment * kAlignment;
            wave.ranges[wave.count++] = {req.fd, static_cast<off_t>(offset - prefix), slab + used,
                                         static_cast<unsigned char *>(req.d_dst_buf) + consumed_,
                                         prefix, bytes, static_cast<unsigned>(direct_ ? reserved : bytes)};
            used += reserved;
            consumed_ += bytes;
        }
        return wave;
    }

private:
    const Request *requests_;
    uint32_t count_;
    uint32_t index_ = 0;
    uint64_t consumed_ = 0;
    bool direct_ = false;
};

}
