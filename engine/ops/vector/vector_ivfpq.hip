#include "vector_ivfpq.hpp"
#include "runtime/cancellation.hpp"
#include "tilelang/generated_vector_kernels.hpp"

#include <vector>

namespace tenzza::vec {

static __global__ void mark_rows(unsigned count, const uint64_t *mask, unsigned *flags) {
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < count) flags[row] = valid(mask, row);
}

static __global__ void pack_input(unsigned count, unsigned dim, const float *input,
                                   const unsigned *flags, const unsigned *offsets,
                                   float *data, unsigned *ids, unsigned *error) {
    const unsigned pos = blockIdx.x * blockDim.x + threadIdx.x;
    if (pos >= count * dim || !flags[pos / dim]) return;
    const unsigned row = pos / dim, dest = offsets[row];
    if (pos % dim == 0) ids[dest] = row;
    if (!isfinite(input[pos])) atomicExch(error, 1u);
    data[dest * dim + pos % dim] = input[pos];
}

static __global__ void seed(Training train) {
    const unsigned pos = blockIdx.x * blockDim.x + threadIdx.x;
    if (pos >= train.clusters * train.dim) return;
    const unsigned width = train.dim / train.groups;
    const unsigned group = pos / (train.clusters * width);
    const unsigned cluster = pos / width % train.clusters;
    const unsigned sample = uint64_t(cluster) * train.count / train.clusters;
    train.centers[pos] = train.data[sample * train.dim + group * width + pos % width];
}

static __device__ float squared(const float *left, const float *right, unsigned width) {
    float sum = 0;
    for (unsigned col = 0; col < width; ++col) {
        const float diff = left[col] - right[col];
        sum += diff * diff;
    }
    return sum;
}

static __global__ void assign(Training train, float *sums, unsigned *sizes) {
    const unsigned pos = blockIdx.x * blockDim.x + threadIdx.x;
    if (pos >= train.count * train.groups) return;
    const unsigned width = train.dim / train.groups;
    const unsigned base = (pos % train.groups) * train.clusters;
    const float *sample = train.data + pos * width;
    unsigned best = 0;
    float minimum = INFINITY;
    for (unsigned cluster = 0; cluster < train.clusters; ++cluster) {
        const float score = squared(sample, train.centers + (base + cluster) * width, width);
        if (score < minimum) {
            minimum = score;
            best = cluster;
        }
    }
    train.labels[pos] = best;
    if (!sizes) return;
    atomicAdd(sizes + base + best, 1u);
    for (unsigned col = 0; col < width; ++col)
        atomicAdd(sums + (base + best) * width + col, sample[col]);
}

static __global__ void update(Training train, const float *sums, const unsigned *sizes) {
    const unsigned pos = blockIdx.x * blockDim.x + threadIdx.x;
    if (pos >= train.clusters * train.dim) return;
    const unsigned size = sizes[pos / (train.dim / train.groups)];
    if (size) train.centers[pos] = sums[pos] / size;
}

static void fit(int device, Training train, unsigned iterations) {
    const unsigned elements = train.clusters * train.dim;
    const unsigned samples = train.count * train.groups;
    const unsigned bins = train.clusters * train.groups;
    auto sums = allocate<float>(device, elements);
    auto sizes = allocate<unsigned>(device, bins);
    seed<<<blocks(elements), threads>>>(train);
    check(hipGetLastError());
    for (unsigned iter = 0; iter < iterations; ++iter) {
        if (runtime::IsActiveThreadCancelled()) throw TENZZA_SETOP_ERR_KERNEL_LAUNCH;
        check(hipMemset(sums.get(), 0, elements * sizeof(float)));
        check(hipMemset(sizes.get(), 0, bins * sizeof(unsigned)));
        assign<<<blocks(samples), threads>>>(train, sums.get(), sizes.get());
        check(hipGetLastError());
        update<<<blocks(elements), threads>>>(train, sums.get(), sizes.get());
        check(hipGetLastError());
    }
    assign<<<blocks(samples), threads>>>(train, nullptr, nullptr);
    finish();
}

static __global__ void residuals(unsigned count, unsigned dim, float *data, const float *centers,
                                  const unsigned *labels, unsigned *order, unsigned *sizes) {
    const unsigned pos = blockIdx.x * blockDim.x + threadIdx.x;
    if (pos >= count * dim) return;
    const unsigned row = pos / dim, list = labels[row];
    data[pos] -= centers[list * dim + pos % dim];
    if (pos % dim == 0) {
        order[row] = row;
        atomicAdd(sizes + list, 1u);
    }
}

static __global__ void invert(unsigned count, unsigned groups, const unsigned *order,
                              const unsigned *ids, const unsigned *labels,
                              unsigned *rows, unsigned char *codes) {
    const unsigned pos = blockIdx.x * blockDim.x + threadIdx.x;
    if (pos >= count * groups) return;
    const unsigned row = pos / groups, source = order[row];
    if (pos % groups == 0) rows[row] = ids[source];
    codes[pos] = static_cast<unsigned char>(labels[source * groups + pos % groups]);
}

static void train_index(Index &index, float *data, const unsigned *ids) {
    const auto params = index.params;
    const unsigned dim = params.vector_dim, count = index.count, lists = params.num_lists;
    const int device = index.device;
    const unsigned iterations = params.kmeans_iters ? params.kmeans_iters : 10;
    auto labels = allocate<unsigned>(device, count * params.pq_m);
    auto order = allocate<unsigned>(device, count);
    fit(device, {count, dim, 1, lists, data, index.centers.get(), labels.get()}, iterations);
    {
        auto sizes = allocate<unsigned>(device, lists + 1);
        auto sorted = allocate<unsigned>(device, count);
        auto positions = allocate<unsigned>(device, count);
        check(hipMemset(sizes.get(), 0, lists * sizeof(unsigned)));
        residuals<<<blocks(count * dim), threads>>>(count, dim, data, index.centers.get(),
                                                     labels.get(), positions.get(), sizes.get());
        check(hipGetLastError());
        scan(device, sizes.get(), index.offsets.get(), lists);
        sort_pairs(device, count, labels.get(), sorted.get(), positions.get(), order.get());
    }
    fit(device, {count, dim, params.pq_m, params.pq_ksub, data, index.book.get(), labels.get()}, iterations);
    invert<<<blocks(count * params.pq_m), threads>>>(count, params.pq_m, order.get(), ids,
                                                    labels.get(), index.rows.get(), index.codes.get());
    finish();
}

}

extern "C" int32_t tenzza_vector_ivfpq_build(const TenzzaColumnView *column,
                                             const TenzzaIvfPqParams *params,
                                             TenzzaIvfPqHandle *output, int32_t device) {
    using namespace tenzza::vec;
    if (output) *output = nullptr;
    return execute(device, [&] {
        require(output && params && params->pq_m && params->pq_ksub == 256 && params->num_lists &&
                params->nprobe <= params->num_lists && params->vector_dim % params->pq_m == 0);
        const unsigned dim = params->vector_dim;
        validate(column, dim);
        require(column->row_count >= params->num_lists && dim <= INT_MAX / params->pq_ksub);
        const unsigned count = column->row_count;
        auto flags = allocate<unsigned>(device, count + 1);
        auto offsets = allocate<unsigned>(device, count + 1);
        mark_rows<<<blocks(count), threads>>>(count, column->d_valid_bits, flags.get());
        check(hipGetLastError());
        const unsigned alive = scan(device, flags.get(), offsets.get(), count);
        require(alive >= params->num_lists);
        auto data = allocate<float>(device, alive * dim);
        auto ids = allocate<unsigned>(device, alive);
        auto error = allocate<unsigned>(device, 1);
        check(hipMemset(error.get(), 0, sizeof(unsigned)));
        pack_input<<<blocks(count * dim), threads>>>(count, dim, static_cast<float *>(column->d_data),
                flags.get(), offsets.get(), data.get(), ids.get(), error.get());
        finish();
        unsigned invalid = 0;
        check(hipMemcpy(&invalid, error.get(), sizeof(invalid), hipMemcpyDeviceToHost));
        require(!invalid);
        auto index = std::make_unique<Index>(device, *params, alive);
        train_index(*index, data.get(), ids.get());
        *output = index.release();
    });
}

extern "C" void tenzza_vector_ivfpq_destroy(TenzzaIvfPqHandle handle) {
    auto *index = static_cast<tenzza::vec::Index *>(handle);
    if (index) tenzza::vec::execute(index->device, [&] { delete index; });
}

namespace tenzza::vec {

static __global__ void compact(unsigned count, unsigned groups, const uint64_t *mask,
                               const unsigned *rows, const unsigned char *codes,
                               unsigned *dest_rows, unsigned char *dest_codes, unsigned *size) {
    const unsigned pos = blockIdx.x * blockDim.x + threadIdx.x;
    if (pos >= count || !valid(mask, rows[pos])) return;
    const unsigned slot = atomicAdd(size, 1u);
    dest_rows[slot] = rows[pos];
    for (unsigned sub = 0; sub < groups; ++sub)
        dest_codes[slot * groups + sub] = codes[pos * groups + sub];
}

static __global__ void build_lut(unsigned entries, unsigned width, const float *center,
                                 const float *book, const float *query, float *lut,
                                 float *norms, bool euclidean) {
    const unsigned pos = blockIdx.x * blockDim.x + threadIdx.x;
    if (pos >= entries) return;
    const unsigned first = (pos / 256) * width;
    float sum = 0, norm = 0;
    for (unsigned col = 0; col < width; ++col) {
        const float value = center[first + col] + book[pos * width + col];
        const float target = query[first + col];
        const float diff = value - target;
        sum += euclidean ? diff * diff : value * target;
        norm += value * value;
    }
    lut[pos] = sum;
    if (norms) norms[pos] = norm;
}

static __global__ void convert_adc(unsigned count, int metric, float *scores,
                                   const float *norms, double query_norm) {
    const unsigned pos = blockIdx.x * blockDim.x + threadIdx.x;
    if (pos >= count) return;
    if (metric == TENZZA_VEC_METRIC_L2) scores[pos] = sqrtf(scores[pos]);
    if (norms) {
        const double denom = sqrt(query_norm * norms[pos]);
        const float ratio = denom == 0.0 ? -1.0f : static_cast<float>(scores[pos] / denom);
        const float similarity = !(ratio <= 1.0f) ? (ratio > 1.0f ? 1.0f : -1.0f)
                                                  : (ratio < -1.0f ? -1.0f : ratio);
        scores[pos] = metric == TENZZA_VEC_METRIC_COSINE_SIM ? similarity : 1.0f - similarity;
    }
}

static std::vector<unsigned> probe_lists(const Index &index, TenzzaVectorSearchSpec spec, unsigned probes) {
    const int device = index.device;
    TenzzaColumnView centers{};
    centers.dtype = TENZZA_DTYPE_FIXED_VECTOR;
    centers.storage_kind = TENZZA_STORAGE_FIXED_VECTOR;
    centers.row_count = index.params.num_lists;
    centers.fixed_vec_dim = spec.vector_dim;
    centers.fixed_vec_elem_dtype = TENZZA_DTYPE_F32;
    centers.d_data = index.centers.get();
    spec.top_k = probes;
    spec.d_filter_bits_or_null = nullptr;
    auto ids = allocate<unsigned>(device, probes);
    auto scores = allocate<float>(device, probes);
    uint64_t returned = 0;
    const int32_t status = tenzza_vector_topk_eval(&centers, &spec, ids.get(), scores.get(), &returned, device);
    if (status) throw static_cast<TenzzaSetOpStatus>(status);
    require(returned == probes);
    std::vector<unsigned> lists(probes);
    check(hipMemcpy(lists.data(), ids.get(), probes * sizeof(unsigned), hipMemcpyDeviceToHost));
    return lists;
}

static unsigned search(const Index &index, const TenzzaVectorSearchSpec &spec, unsigned probes,
                       unsigned *out_rows, float *out_scores) {
    const auto params = index.params;
    const int device = index.device;
    const unsigned dim = params.vector_dim, groups = params.pq_m, entries = groups * params.pq_ksub;
    const bool cosine = spec.metric_kind == TENZZA_VEC_METRIC_COSINE_SIM ||
                        spec.metric_kind == TENZZA_VEC_METRIC_COSINE_DIST;
    double query_norm = 0;
    for (unsigned col = 0; col < dim; ++col) {
        const double value = spec.h_query_vec[col];
        require(std::isfinite(value));
        query_norm += value * value;
    }
    const auto lists = probe_lists(index, spec, probes);
    std::vector<unsigned> offsets(params.num_lists + 1);
    check(hipMemcpy(offsets.data(), index.offsets.get(), offsets.size() * sizeof(unsigned), hipMemcpyDeviceToHost));
    unsigned capacity = 0, largest = 0;
    for (unsigned list : lists) {
        const unsigned length = offsets[list + 1] - offsets[list];
        capacity += length;
        largest = std::max(largest, length);
    }
    if (!capacity) return 0;
    auto query = allocate<float>(device, dim, spec.h_query_vec);
    auto rows = allocate<unsigned>(device, capacity);
    auto scores = allocate<float>(device, capacity);
    auto codes = allocate<unsigned char>(device, largest * groups);
    auto size = allocate<unsigned>(device, 1);
    auto lut = allocate<float>(device, entries);
    auto norm_lut = allocate<float>(device, cosine ? entries : 0);
    auto norms = allocate<float>(device, cosine ? largest : 0);
    unsigned used = 0;
    for (unsigned list : lists) {
        const unsigned first = offsets[list], length = offsets[list + 1] - first;
        if (runtime::IsActiveThreadCancelled()) throw TENZZA_SETOP_ERR_KERNEL_LAUNCH;
        if (!length) continue;
        check(hipMemset(size.get(), 0, sizeof(unsigned)));
        compact<<<blocks(length), threads>>>(length, groups, spec.d_filter_bits_or_null,
            index.rows.get() + first, index.codes.get() + first * groups, rows.get() + used,
            codes.get(), size.get());
        check(hipGetLastError());
        unsigned alive = 0;
        check(hipMemcpy(&alive, size.get(), sizeof(unsigned), hipMemcpyDeviceToHost));
        if (!alive) continue;
        build_lut<<<blocks(entries), threads>>>(entries, dim / groups, index.centers.get() + list * dim,
            index.book.get(), query.get(), lut.get(), norm_lut.get(), spec.metric_kind <= TENZZA_VEC_METRIC_L2_SQ);
        check(hipGetLastError());
        auto adc = [&](float *table, float *output) {
            tl_vec_pq_adc_scan_u8_kernel<<<(alive + 127) / 128, 128, kSmem_tl_vec_pq_adc_scan_u8>>>(
                codes.get(), table, output, groups, alive);
            check(hipGetLastError());
        };
        adc(lut.get(), scores.get() + used);
        if (cosine) adc(norm_lut.get(), norms.get());
        convert_adc<<<blocks(alive), threads>>>(alive, spec.metric_kind, scores.get() + used,
                                                norms.get(), query_norm);
        check(hipGetLastError());
        used += alive;
    }
    return select(device, used, scores.get(), rows.get(), nullptr, spec.top_k,
                  spec.descending, out_rows, out_scores);
}

}

extern "C" int32_t tenzza_vector_ivfpq_search(TenzzaIvfPqHandle handle,
                                              const TenzzaVectorSearchSpec *spec, uint32_t probes,
                                              uint32_t *ids, float *scores, uint64_t *count, int32_t device) {
    using namespace tenzza::vec;
    if (count) *count = 0;
    return execute(device, [&] {
        const auto *index = static_cast<const Index *>(handle);
        require(index && index->device == device && ids && scores && count);
        validate_search(spec);
        if (!probes) probes = index->params.nprobe;
        require(probes && probes <= index->params.num_lists && spec->vector_dim == index->params.vector_dim);
        *count = tenzza::vec::search(*index, *spec, probes, ids, scores);
    });
}
