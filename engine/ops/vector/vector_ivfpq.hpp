#pragma once

#include "vector_distance.hpp"

namespace tenzza::vec {

struct Index {
    int device;
    TenzzaIvfPqParams params;
    unsigned count;
    Buffer<float> centers, book;
    Buffer<unsigned> offsets, rows;
    Buffer<unsigned char> codes;

    Index(int device_id, TenzzaIvfPqParams config, unsigned size)
        : device(device_id), params(config), count(size),
          centers(allocate<float>(device, size_t(params.num_lists) * params.vector_dim)),
          book(allocate<float>(device, size_t(params.pq_ksub) * params.vector_dim)),
          offsets(allocate<unsigned>(device, params.num_lists + 1)),
          rows(allocate<unsigned>(device, size)),
          codes(allocate<unsigned char>(device, size_t(size) * params.pq_m)) {}
};

struct Training {
    unsigned count, dim, groups, clusters;
    const float *data;
    float *centers;
    unsigned *labels;
};

}
