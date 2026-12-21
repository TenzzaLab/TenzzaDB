#include "vector_distance.hpp"
#include "tilelang/generated_vector_kernels.hpp"

namespace tenzza::vec {

unsigned scan(int device, unsigned *flags, unsigned *offsets, unsigned count) {
    size_t bytes = 0;
    check(hipMemset(flags + count, 0, sizeof(unsigned)));
    auto run = [&](void *temp) {
        check(runtime::prim::ExclusiveSum(temp, bytes, flags, offsets, count + 1u, nullptr));
    };
    run(nullptr);
    auto temp = allocate<unsigned char>(device, bytes ? bytes : 1);
    run(temp.get());
    unsigned total = 0;
    check(hipMemcpy(&total, offsets + count, sizeof(total), hipMemcpyDeviceToHost));
    return total;
}

static __global__ void finalize(unsigned count, int metric, bool descending, float *scores,
                                const float *left_norm, const float *right_norm,
                                const uint64_t *left, const uint64_t *right,
                                const uint64_t *filter, uint64_t *mask) {
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= count) return;
    if (!valid(left, row) || !valid(right, row) || !valid(filter, row)) {
        scores[row] = descending ? -INFINITY : INFINITY;
        return;
    }
    if (mask) atomicOr(reinterpret_cast<unsigned long long *>(mask + row / 64), 1ULL << (row % 64));
    if (metric == TENZZA_VEC_METRIC_L2) scores[row] = sqrtf(scores[row]);
    if (metric == TENZZA_VEC_METRIC_COSINE_SIM || metric == TENZZA_VEC_METRIC_COSINE_DIST) {
        const double denom = sqrt(double(left_norm[row]) * right_norm[row]);
        const float ratio = denom == 0.0 ? -1.0f : static_cast<float>(scores[row] / denom);
        const float similarity = !(ratio <= 1.0f) ? (ratio > 1.0f ? 1.0f : -1.0f)
                                                  : (ratio < -1.0f ? -1.0f : ratio);
        scores[row] = metric == TENZZA_VEC_METRIC_COSINE_SIM ? similarity : 1.0f - similarity;
    }
}

struct Distances {
    Buffer<float> scores;
    Buffer<uint64_t> mask;
};

static Distances evaluate(int device, const TenzzaColumnView &left, const TenzzaColumnView *right,
                          const TenzzaVectorSearchSpec &spec) {
    const unsigned count = left.row_count, words = (count + 63) / 64;
    auto *left_bits = left.d_valid_bits;
    auto *right_bits = right ? right->d_valid_bits : nullptr;
    auto *filter = const_cast<uint64_t *>(spec.d_filter_bits_or_null);
    const bool masked = left_bits || right_bits || filter;
    Distances result{allocate<float>(device, count), allocate<uint64_t>(device, masked ? words : 0)};
    if (!count) return result;
    if (masked) check(hipMemset(result.mask.get(), 0, words * sizeof(uint64_t)));
    auto query = allocate<float>(device, right ? 0 : spec.vector_dim, spec.h_query_vec);
    auto *first = static_cast<float *>(left.d_data);
    auto *second = right ? static_cast<float *>(right->d_data) : query.get();
    const bool moments = spec.metric_kind >= TENZZA_VEC_METRIC_COSINE_SIM;
    auto norms = allocate<float>(device, moments ? 2ULL * count : 0);
    auto *other = moments ? norms.get() + count : nullptr;
    if (moments) {
        tl_vec_cosine_ip_batch_f32_kernel<<<count, 128, kSmem_tl_vec_cosine_ip_batch_f32>>>(
            first, second, filter, result.scores.get(), norms.get(), other, left_bits, right_bits,
            !right, spec.vector_dim, filter != nullptr, left_bits != nullptr, right_bits != nullptr, count, words);
    } else {
        tl_vec_l2_batch_f32_kernel<<<count, 128, kSmem_tl_vec_l2_batch_f32>>>(
            first, second, filter, result.scores.get(), left_bits, right_bits, !right,
            spec.vector_dim, filter != nullptr, left_bits != nullptr, right_bits != nullptr, count, words);
    }
    check(hipGetLastError());
    finalize<<<blocks(count), threads>>>(count, spec.metric_kind, spec.descending, result.scores.get(),
        norms.get(), other, left_bits, right_bits, filter, result.mask.get());
    finish();
    return result;
}

static __global__ void rank_keys(unsigned count, const float *scores, const unsigned *ids,
                                 const uint64_t *mask, bool descending, uint64_t *keys,
                                 unsigned *positions, unsigned *alive) {
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= count) return;
    positions[row] = row;
    if (!valid(mask, row)) {
        keys[row] = UINT64_MAX;
        return;
    }
    if (mask) atomicAdd(alive, 1u);
    const float score = scores[row];
    const unsigned ord = isnan(score)
                             ? 0xFFFFFFFFu
                             : (descending ? ~runtime::prim::FloatToCanonicalOrderKey(score)
                                           : runtime::prim::FloatToCanonicalOrderKey(score));
    keys[row] = (uint64_t(ord) << 32) | (ids ? ids[row] : row);
}

static __global__ void gather_results(unsigned count, const unsigned *positions, const float *scores,
                                      const unsigned *ids, unsigned *out_ids, float *out_scores) {
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= count) return;
    const unsigned pos = positions[row];
    out_ids[row] = ids ? ids[pos] : pos;
    out_scores[row] = scores[pos];
}

unsigned select(int device, unsigned count, const float *scores, const unsigned *ids,
                const uint64_t *mask, unsigned limit, bool descending, unsigned *out_ids, float *out_scores) {
    if (!count) return 0;
    auto keys = allocate<uint64_t>(device, count);
    auto sorted = allocate<uint64_t>(device, count);
    auto positions = allocate<unsigned>(device, count);
    auto order = allocate<unsigned>(device, count);
    auto alive = allocate<unsigned>(device, mask ? 1 : 0);
    if (mask) check(hipMemset(alive.get(), 0, sizeof(unsigned)));
    rank_keys<<<blocks(count), threads>>>(count, scores, ids, mask, descending, keys.get(),
                                          positions.get(), alive.get());
    check(hipGetLastError());
    unsigned total = count;
    if (mask) check(hipMemcpy(&total, alive.get(), sizeof(total), hipMemcpyDeviceToHost));
    if (!total) return 0;
    sort_pairs(device, count, keys.get(), sorted.get(), positions.get(), order.get());
    total = std::min(total, limit);
    gather_results<<<blocks(total), threads>>>(total, order.get(), scores, ids, out_ids, out_scores);
    finish();
    return total;
}

}

extern "C" int32_t tenzza_vector_distance_eval(const TenzzaColumnView *left,
                                              const TenzzaColumnView *right,
                                              const TenzzaVectorSearchSpec *spec,
                                              TenzzaColumnView *output, int32_t device) {
    using namespace tenzza::vec;
    return execute(device, [&] {
        require(output && output != left && output != right && spec && (right || spec->h_query_vec) && spec->descending <= 1 &&
                spec->metric_kind >= TENZZA_VEC_METRIC_L2 && spec->metric_kind <= TENZZA_VEC_METRIC_INNER_PROD);
        validate(left, spec->vector_dim);
        if (right) {
            validate(right, spec->vector_dim);
            require(left->row_count == right->row_count);
        }
        auto result = evaluate(device, *left, right, *spec);
        TenzzaColumnView view{};
        view.row_count = left->row_count;
        view.dtype = TENZZA_DTYPE_F32;
        view.storage_kind = TENZZA_STORAGE_FLAT;
        view.d_data = result.scores.release();
        view.d_valid_bits = result.mask.release();
        view.has_nulls = view.d_valid_bits != nullptr;
        *output = view;
    });
}

extern "C" int32_t tenzza_vector_topk_eval(const TenzzaColumnView *column,
                                          const TenzzaVectorSearchSpec *spec,
                                          uint32_t *ids, float *scores, uint64_t *count, int32_t device) {
    using namespace tenzza::vec;
    if (count) *count = 0;
    return execute(device, [&] {
        require(count && ids && scores);
        validate_search(spec);
        validate(column, spec->vector_dim);
        auto result = evaluate(device, *column, nullptr, *spec);
        *count = tenzza::vec::select(device, column->row_count, result.scores.get(), nullptr,
                                     result.mask.get(), spec->top_k, spec->descending, ids, scores);
    });
}
