#include "metal_context.hpp"
#include "metal_jit_compiler.hpp"
#include "tenzza_join_api.h"
#include "metal_memory.hpp"
#include "metal_varchar_store.hpp"
#include "tenzza_agg_api.h"
#include "tenzza_primitives_api.h"
#include "tenzza_storage_api.h"
#include "tenzza_sort_api.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <string_view>
#include <unordered_set>
#include <map>
#include <memory>
#include <mutex>
#include <tuple>
#include <deque>
#include <vector>

namespace {
using Column = TenzzaColumnView;
using U32 = uint32_t;
constexpr int invalid = TENZZA_AGG_ERR_INVALID_ARG;
constexpr int unsupported = TENZZA_AGG_ERR_UNSUPPORTED;
constexpr int allocation = TENZZA_AGG_ERR_DEVICE_ALLOC;
constexpr int launch = TENZZA_AGG_ERR_KERNEL_LAUNCH;
constexpr int capacity = TENZZA_AGG_ERR_BUFFER_TOO_SMALL;

struct AggArgs {
    U32 rows, groups, slots, flags;
    U32 dtype, op, outputType, workers;
};
static_assert(sizeof(AggArgs) == 32);

struct Buffer {
    void *ptr = nullptr;
    Buffer() = default;
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
    ~Buffer() { if (ptr) tenzza_device_free(ptr, 0); }
    bool allocate(size_t bytes, uint64_t &scratch) {
        if (!bytes) return true;
        if (tenzza_device_alloc(bytes, &ptr, 0) || !ptr) return false;
        scratch += bytes;
        return true;
    }
    U32 *words() const { return static_cast<U32 *>(ptr); }
    Column view(U32 count) const {
        Column result{};
        result.d_data = ptr;
        result.dtype = TENZZA_DTYPE_U32;
        result.row_count = count;
        return result;
    }
};

bool numeric(int type) {
    return (type >= TENZZA_DTYPE_I8 && type <= TENZZA_DTYPE_BOOL) || type == TENZZA_DTYPE_I128;
}

bool aggSpecializationsDisabled(const TenzzaAggPlanDesc &plan,
                                const TenzzaAggFusedExprInput *fusion) {
    if (m8::specializationsDisabled()) return true;
    if (fusion) {
        if (m8::specializationsDisabled(fusion->filter_prog_or_null)) return true;
        if (fusion->key_progs_or_null && plan.num_keys <= TENZZA_AGG_MAX_KEYS) {
            for (U32 k = 0; k < plan.num_keys; ++k) {
                if (m8::specializationsDisabled(fusion->key_progs_or_null[k])) return true;
            }
        }
        if (fusion->agg_progs_or_null && plan.num_aggs <= TENZZA_AGG_MAX_AGGS) {
            for (U32 a = 0; a < plan.num_aggs; ++a) {
                if (m8::specializationsDisabled(fusion->agg_progs_or_null[a])) return true;
            }
        }
    }
    if (plan.keys && plan.num_keys <= TENZZA_AGG_MAX_KEYS) {
        for (U32 k = 0; k < plan.num_keys; ++k) {
            if (plan.keys[k].is_expr &&
                m8::specializationsDisabled(plan.keys[k].expr_program_or_null)) {
                return true;
            }
        }
    }
    if (plan.aggs && plan.num_aggs <= TENZZA_AGG_MAX_AGGS) {
        for (U32 a = 0; a < plan.num_aggs; ++a) {
            if (plan.aggs[a].has_expr_input &&
                m8::specializationsDisabled(plan.aggs[a].expr_input_or_null)) {
                return true;
            }
        }
    }
    return false;
}

bool compatible(int op, int src, int dst) {
    bool fp = src == TENZZA_DTYPE_F32 || src == TENZZA_DTYPE_F64;
    switch (op) {
        case TENZZA_AGG_OP_COUNT_STAR: case TENZZA_AGG_OP_COUNT: case TENZZA_AGG_OP_COUNT_DISTINCT:
            return dst == TENZZA_DTYPE_I64 || dst == TENZZA_DTYPE_U64;
        case TENZZA_AGG_OP_SUM_I128: case TENZZA_AGG_OP_SUM_CHECKED_I128:
            return !fp && dst == TENZZA_DTYPE_I128;
        case TENZZA_AGG_OP_SUM_F64: return fp && dst == TENZZA_DTYPE_F64;
        case TENZZA_AGG_OP_AVG: case TENZZA_AGG_OP_AVG_CHECKED_I128: return dst == TENZZA_DTYPE_F64;
        case TENZZA_AGG_OP_MIN: case TENZZA_AGG_OP_MAX: return src == dst;
        case TENZZA_AGG_OP_FIRST: case TENZZA_AGG_OP_LAST: case TENZZA_AGG_OP_ANY_VALUE:
            return src == dst;
        case TENZZA_AGG_OP_BOOL_AND: case TENZZA_AGG_OP_BOOL_OR: return src == TENZZA_DTYPE_BOOL && dst == src;
        case TENZZA_AGG_OP_BIT_AND: case TENZZA_AGG_OP_BIT_OR: case TENZZA_AGG_OP_BIT_XOR:
            return !fp && src == dst;
        default: return false;
    }
}

int validate(const TenzzaTableDesc &input, const TenzzaAggPlanDesc &plan, const TenzzaAggResultDesc &out) {
    if (plan.num_keys > TENZZA_AGG_MAX_KEYS || plan.num_aggs > TENZZA_AGG_MAX_AGGS ||
        (!plan.num_keys && !plan.num_aggs) || (plan.num_keys && !plan.keys) ||
        (plan.num_aggs && (!plan.aggs || !out.out_agg_cols)) || (input.num_cols && !input.cols)) return invalid;
    if (plan.has_limit && plan.order_by_agg_idx != UINT32_MAX && plan.order_by_agg_idx >= plan.num_aggs) return invalid;
    if (input.row_count > INT32_MAX) return TENZZA_AGG_ERR_OVERFLOW;
    for (U32 index = 0; index < plan.num_keys; ++index) {
        const auto &key = plan.keys[index];
        if (key.collation_is_non_binary) return TENZZA_AGG_ERR_NON_BINARY_COLLATION;
        if (key.is_expr || key.d_rle_run_lengths_or_null) return unsupported;
        if (key.col_idx >= input.num_cols) return invalid;
        const Column &src = input.cols[key.col_idx];
        bool text = src.dtype == TENZZA_DTYPE_VARCHAR;
        if (src.storage_kind || src.d_indexed_row_ids || (!text && !numeric(src.dtype))) return unsupported;
        if (src.row_count < input.row_count || (input.row_count &&
            ((text && !src.d_offs) || ((!text || src.byte_count) && !src.d_data)))) return invalid;
        if (out.out_key_cols && out.out_key_cols[index].dtype != src.dtype) return invalid;
    }
    for (U32 index = 0; index < plan.num_aggs; ++index) {
        const auto &spec = plan.aggs[index];
        if (spec.collation_is_non_binary) return TENZZA_AGG_ERR_NON_BINARY_COLLATION;
        if (spec.has_expr_input || spec.val_transform) return unsupported;
        if (spec.has_filter_mask && !spec.d_filter_bitmask_or_null) return invalid;
        int type = TENZZA_DTYPE_U8;
        if (spec.agg_op != TENZZA_AGG_OP_COUNT_STAR) {
            if (spec.value_col_idx >= input.num_cols) return invalid;
            const Column &src = input.cols[spec.value_col_idx];
            type = src.dtype;
            const bool isText = (type == TENZZA_DTYPE_VARCHAR);
            const bool isDictText = isText && src.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT &&
                                    !src.d_dict_valid_bits && src.d_dict_codes != nullptr;
            const bool textOpOk = (spec.agg_op == TENZZA_AGG_OP_COUNT ||
                                   spec.agg_op == TENZZA_AGG_OP_COUNT_DISTINCT ||
                                   spec.agg_op == TENZZA_AGG_OP_MIN ||
                                   spec.agg_op == TENZZA_AGG_OP_MAX ||
                                   spec.agg_op == TENZZA_AGG_OP_FIRST ||
                                   spec.agg_op == TENZZA_AGG_OP_LAST ||
                                   spec.agg_op == TENZZA_AGG_OP_ANY_VALUE);
            if (src.d_indexed_row_ids) return unsupported;
            if (isText) {
                if (!textOpOk) return unsupported;
                if (src.storage_kind != TENZZA_STORAGE_FLAT && !isDictText) return unsupported;
                if (src.row_count < input.row_count) return invalid;
                if (input.row_count && spec.agg_op != TENZZA_AGG_OP_COUNT) {
                    if (!src.d_offs || (src.byte_count && !src.d_data)) return invalid;
                }
            } else {
                if (src.storage_kind || !numeric(type)) return unsupported;
                if (src.row_count < input.row_count || (input.row_count && !src.d_data && spec.agg_op != TENZZA_AGG_OP_COUNT))
                    return invalid;
            }
        }
        if (!compatible(spec.agg_op, type, out.out_agg_cols[index].dtype)) return unsupported;
    }
    return 0;
}

int primitiveStatus(int code) {
    if (code == TENZZA_PRIM_ERR_DEVICE_ALLOC) return allocation;
    if (code == TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE) return unsupported;
    return code ? launch : 0;
}

struct Groups {
    Buffer ranges, indices, representatives;
    U32 count = 0;

    int sorted(Column key, U32 rows, TenzzaAggResultDesc &out) {
        auto &scratch = out.peak_scratch_bytes;
        Buffer data, bits, uniqueData, uniqueBits, lengths, ends;
        size_t mask = key.d_valid_bits ? (rows + 63ull) / 64 * 8 : 0;
        if (!data.allocate(rows * 8ull, scratch) || !uniqueData.allocate(rows * 8ull, scratch) ||
            !bits.allocate(mask, scratch) || !uniqueBits.allocate(mask, scratch) ||
            !indices.allocate(rows * 4ull, scratch) || !lengths.allocate(rows * 4ull, scratch)) return allocation;
        key.row_count = rows;
        Column ordered = data.view(rows), unique = uniqueData.view(rows), sizes = lengths.view(rows);
        ordered.dtype = unique.dtype = key.dtype;
        ordered.d_valid_bits = static_cast<uint64_t *>(bits.ptr);
        unique.d_valid_bits = static_cast<uint64_t *>(uniqueBits.ptr);
        int rc = tenzza_prim_radix_sort(&key, nullptr, 0, &ordered, indices.words(), 0);
        if (rc) return primitiveStatus(rc);
        uint64_t runs = 0;
        rc = tenzza_prim_reduce_by_key(&ordered, nullptr, TENZZA_PRIM_AGG_COUNT, &unique, &sizes, &runs, 0);
        if (rc) return primitiveStatus(rc);
        if (runs > out.capacity_groups) return capacity;
        count = U32(runs);
        if (!count) return launch;
        if (!ends.allocate(runs * 4, scratch) || !ranges.allocate(runs * 8, scratch)) return allocation;
        Column prefix = ends.view(count);
        rc = tenzza_prim_prefix_sum(&sizes, nullptr, 0, &prefix, 0);
        if (rc) return primitiveStatus(rc);
        if (!m8::dispatch("agg_sorted_ranges", count, {ends.ptr, ranges.ptr})) return launch;
        out.executed_variant = TENZZA_AGG_VARIANT_A6_SORT_RADIX257;
        return 0;
    }

    int build(const TenzzaTableDesc &input, const TenzzaAggPlanDesc &plan, TenzzaAggResultDesc &out) {
        auto &scratch = out.peak_scratch_bytes;
        U32 rows = U32(input.row_count);
        if (!plan.num_keys) {
            out.executed_variant = TENZZA_AGG_VARIANT_A0_TREE_RLE;
            count = 1;
            if (!out.capacity_groups) return capacity;
            if (out.d_rep_row_ids_out) *out.d_rep_row_ids_out = 0;
            return 0;
        }
        int type = input.cols[plan.keys[0].col_idx].dtype;
        bool shared = plan.variant_hint == TENZZA_AGG_VARIANT_A2_SMEM_SPILL;
        bool partitioned = plan.variant_hint == TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED;
        bool direct = !shared && !partitioned && plan.num_keys == 1 &&
                      (type == TENZZA_DTYPE_I8 || type == TENZZA_DTYPE_U8 || type == TENZZA_DTYPE_BOOL);
        out.executed_variant = direct ? TENZZA_AGG_VARIANT_A1_SMEM_DIRECT : TENZZA_AGG_VARIANT_A4_GLOBAL_HASH;
        if (shared || partitioned) out.executed_variant = plan.variant_hint;
        if (!rows) return 0;
        bool sortable = !shared && !partitioned && plan.num_keys == 1 && type != TENZZA_DTYPE_I128 && type != TENZZA_DTYPE_VARCHAR &&
                        !plan.d_global_filter_bitmask_or_null;
        if (sortable && (plan.variant_hint == TENZZA_AGG_VARIANT_A6_SORT_RADIX257 ||
                         (plan.vram_budget_bytes && !direct && rows * 16ull > plan.vram_budget_bytes))) {
            int rc = sorted(input.cols[plan.keys[0].col_idx], rows, out);
            if (rc) return rc;
            return gather(input, plan, out);
        }
        if (!direct && rows > (1u << 29)) return TENZZA_AGG_ERR_OVERFLOW;
        if (partitioned && plan.partition_bits > 16) return unsupported;
        U32 partitions = partitioned ? 1u << (plan.partition_bits ? plan.partition_bits : 6u) : 0u;
        U32 limit = U32(std::min<uint64_t>(out.capacity_groups, rows));
        Buffer labels[2];
        if (!labels[0].allocate(rows * 4ull, scratch) ||
            (plan.num_keys > 1 && !labels[1].allocate(rows * 4ull, scratch)) ||
            !ranges.allocate(std::max(1u, limit) * 8ull, scratch) ||
            !indices.allocate(rows * 4ull, scratch)) return allocation;

        const bool tryCompact = !direct && !shared && !partitioned && rows > 4096u;
        for (int attempt = 0; attempt < 2; ++attempt) {
            bool compact = (attempt == 0 && tryCompact);
            U32 slots = direct ? 257u : (compact ? 8192u : std::bit_ceil(rows * 2u));
            slots = std::max(slots, partitions);
            size_t slotBytes = (size_t(slots) + 1) * 4;
            Buffer counts, offsets, total;
            if (!counts.allocate(slotBytes, scratch) || !offsets.allocate(slotBytes, scratch) ||
                !total.allocate(4, scratch)) return allocation;
            AggArgs args{rows, limit, slots, 0, 0, 0, 0, 0};
            void *previous = nullptr;
            bool overflowed = false;
            for (U32 index = 0; index < plan.num_keys; ++index) {
                const auto &src = input.cols[plan.keys[index].col_idx];
                args.dtype = U32(src.dtype);
                args.flags = (src.d_valid_bits ? 1u : 0u) | (plan.d_global_filter_bitmask_or_null ? 2u : 0u) |
                             (index ? 4u : 0u) | (direct ? 8u : 0u) | (compact ? 128u : 0u);
                void *next = labels[index % 2].ptr;
                auto classify = [&](const AggArgs &config) {
                    return m8::dispatch("agg_classify", rows, {src.d_data, src.d_valid_bits, plan.d_global_filter_bitmask_or_null,
                                        previous, counts.ptr, next, src.d_offs, src.d_lens, indices.ptr, offsets.ptr},
                                        &config, sizeof(config));
                };
                if (!direct && !m8::fillZero(counts.ptr, slotBytes)) return launch;
                if (partitioned) {
                    AggArgs radix = args;
                    radix.flags |= 32u;
                    radix.slots = partitions;
                    if (!classify(radix)) return launch;
                    Column digits = counts.view(partitions + 1), starts = offsets.view(partitions + 1);
                    int rc = tenzza_prim_prefix_sum(&digits, nullptr, 1, &starts, 0);
                    if (rc) return primitiveStatus(rc);
                    if (!m8::flush()) return launch;
                    std::memcpy(counts.ptr, offsets.ptr, partitions * sizeof(U32));
                    if (!m8::dispatch("agg_scatter", rows, {next, counts.ptr, indices.ptr})) return launch;
                    if (!m8::fillZero(counts.ptr, slotBytes)) return launch;
                    args.flags |= 64u;
                    args.workers = partitions;
                }
                if (shared) args.flags |= 16u;
                if (!classify(args)) return launch;
                if (compact || shared) {
                    if (!m8::flush()) return launch;
                    if (shared) out.spill_triggered |= counts.words()[slots];
                    if (compact && counts.words()[slots]) { overflowed = true; break; }
                }
                if (partitioned) out.partitions_processed = partitions;
                previous = next;
            }
            if (overflowed) continue;
            {
                m8::BatchScope batch;
                if (!m8::fillZero(counts.ptr, slotBytes)) return launch;
                if (!m8::fillZero(total.ptr, 4)) return launch;
                if (!m8::dispatch("agg_histogram", (size_t(rows) + 255) / 256 * 256, {previous, counts.ptr}, &args, sizeof(args))) return launch;
                Column hist = counts.view(slots + 1), prefix = offsets.view(slots + 1);
                int status = tenzza_prim_prefix_sum(&hist, nullptr, 1, &prefix, 0);
                if (status) return primitiveStatus(status);
                if (!m8::dispatch("agg_ranges", slots, {offsets.ptr, ranges.ptr, total.ptr}, &args, sizeof(args))) return launch;
            }
            count = *total.words();
            if (count > limit) return capacity;
            if (!count) return 0;
            {
                m8::BatchScope batch;
                if (!m8::dispatch("agg_scatter", rows, {previous, offsets.ptr, indices.ptr})) return launch;
                int rc = gather(input, plan, out);
                if (rc) return rc;
            }
            return 0;
        }
        return launch;
    }

    int gather(const TenzzaTableDesc &input, const TenzzaAggPlanDesc &plan, TenzzaAggResultDesc &out) {
        auto &scratch = out.peak_scratch_bytes;
        U32 *reps = out.d_rep_row_ids_out;
        if (!reps && !representatives.allocate(count * 4ull, scratch)) return allocation;
        if (!reps) reps = representatives.words();
        if (!m8::dispatch("agg_reps", count, {ranges.ptr, indices.ptr, reps})) return launch;
        if (out.out_key_cols) {
            for (U32 index = 0; index < plan.num_keys; ++index) {
                const auto &src = input.cols[plan.keys[index].col_idx];
                int status = tenzza_prim_gather(&src, reinterpret_cast<const int32_t *>(reps), count, 0,
                                            &out.out_key_cols[index], 0);
                if (status) return primitiveStatus(status);
            }
        }
        return 0;
    }
};

inline bool bitmaskHasAnyNull(const uint64_t *bits, U32 count);
int tryFastSmemGrouped(const TenzzaTableDesc &, const TenzzaAggPlanDesc &, TenzzaAggResultDesc &);
int evaluate(const TenzzaTableDesc &, const TenzzaAggPlanDesc &, TenzzaAggResultDesc &);

int bounded(const TenzzaTableDesc &input, TenzzaAggPlanDesc plan, TenzzaAggResultDesc &out) {
    if (!plan.num_keys) return unsupported;
    bool hasVarcharAgg = false;
    for (U32 idx = 0; idx < plan.num_aggs; ++idx) {
        if (out.out_agg_cols[idx].dtype == TENZZA_DTYPE_VARCHAR) hasVarcharAgg = true;
    }
    if (hasVarcharAgg) {
        if (plan.order_by_agg_idx != UINT32_MAX &&
            out.out_agg_cols[plan.order_by_agg_idx].dtype == TENZZA_DTYPE_VARCHAR) return unsupported;
        // Build groups once, evaluate numeric aggs, select Top-K groups, then evaluate VARCHAR aggs ONLY on the Top-K groups!
        TenzzaAggPlanDesc numPlan = plan;
        numPlan.has_limit = 0;
        TenzzaAggSpec numSpecs[TENZZA_AGG_MAX_AGGS]{};
        U32 origToNum[TENZZA_AGG_MAX_AGGS]{};
        U32 numCnt = 0;
        for (U32 idx = 0; idx < plan.num_aggs; ++idx) {
            if (out.out_agg_cols[idx].dtype != TENZZA_DTYPE_VARCHAR) {
                origToNum[idx] = numCnt;
                numSpecs[numCnt++] = plan.aggs[idx];
            }
        }
        numPlan.num_aggs = numCnt;
        numPlan.aggs = numSpecs;
        uint64_t rows = input.row_count, scratch = 0;
        Groups groups;
        TenzzaAggResultDesc gOut{};
        gOut.capacity_groups = std::max<uint64_t>(1ull, rows);
        Buffer reps;
        if (!reps.allocate(std::max<uint64_t>(1ull, rows) * 4ull, scratch)) return allocation;
        gOut.d_rep_row_ids_out = reps.words();
        int status = groups.build(input, numPlan, gOut);
        if (status) return status;
        out.executed_variant = gOut.executed_variant;
        out.spill_triggered = gOut.spill_triggered;
        out.partitions_processed = gOut.partitions_processed;
        out.peak_scratch_bytes = scratch + gOut.peak_scratch_bytes;
        uint64_t count = groups.count;
        uint64_t size = std::min(plan.limit_k, count - std::min(count, plan.offset_m));
        out.out_num_groups = size;
        if (size > out.capacity_groups) return capacity;
        if (!size) {
            for (U32 idx = 0; idx < plan.num_aggs; ++idx) out.out_agg_cols[idx].row_count = 0;
            for (U32 idx = 0; out.out_key_cols && idx < plan.num_keys; ++idx) out.out_key_cols[idx].row_count = 0;
            return 0;
        }
        Buffer values[TENZZA_AGG_MAX_AGGS], masks[TENZZA_AGG_MAX_AGGS], ids, selected, errors, rowGroupBuf;
        Column cols[TENZZA_AGG_MAX_AGGS]{};
        if (!ids.allocate(count * 4ull, out.peak_scratch_bytes) ||
            !errors.allocate(8u, out.peak_scratch_bytes)) return allocation;
        std::memset(errors.ptr, 0, 8u);
        bool needRowGroup = false;
        for (U32 j = 0; j < numCnt; ++j) {
            if (!values[j].allocate(count * 16ull, out.peak_scratch_bytes) ||
                !masks[j].allocate((count + 63ull) / 64ull * 8ull, out.peak_scratch_bytes)) return allocation;
            U32 orig = 0;
            for (U32 i = 0; i < plan.num_aggs; ++i) if (out.out_agg_cols[i].dtype != TENZZA_DTYPE_VARCHAR && origToNum[i] == j) orig = i;
            cols[j].dtype = out.out_agg_cols[orig].dtype;
            cols[j].d_data = values[j].ptr;
            cols[j].d_valid_bits = static_cast<uint64_t *>(masks[j].ptr);
            std::memset(masks[j].ptr, 0, (count + 63ull) / 64ull * 8ull);
            if (numSpecs[j].agg_op == TENZZA_AGG_OP_COUNT_DISTINCT) needRowGroup = true;
        }
        if (needRowGroup && rows > 0ull) {
            if (!rowGroupBuf.allocate(rows * 4ull, out.peak_scratch_bytes)) return allocation;
            if (m8::hasPendingWork() && !m8::flush()) return launch;
            std::memset(rowGroupBuf.ptr, 0xff, rows * 4ull);
            U32 w = std::bit_ceil(std::clamp(U32(rows) / std::max<U32>(1u, groups.count), 1u, 256u));
            AggArgs fargs{U32(rows), groups.count, 0, 0, 0, 0, 0, w};
            if (!m8::dispatch("agg_fill_row_groups", size_t(groups.count) * w,
                {groups.indices.ptr, groups.ranges.ptr, rowGroupBuf.ptr}, &fargs, sizeof(fargs))) return launch;
        }
        struct DistinctHtArgs { U32 rows, groups, htSlots, flags, dtype, isVarchar, isDict, pad; };
        Buffer avgSlots[TENZZA_AGG_MAX_AGGS];
        for (U32 j = 0; j < numCnt; ++j) {
            const auto &spec = numSpecs[j];
            Column &dst = cols[j];
            const Column empty{};
            const Column &src = spec.agg_op == TENZZA_AGG_OP_COUNT_STAR ? empty : input.cols[spec.value_col_idx];
            U32 flags = (src.d_valid_bits ? 1u : 0u) | (spec.has_filter_mask ? 2u : 0u) |
                        (plan.d_global_filter_bitmask_or_null ? 4u : 0u) | 8u | 64u;
            U32 workers = std::bit_ceil(std::clamp(U32(rows) / std::max<U32>(1u, groups.count), 1u, 256u));
            AggArgs args{U32(rows), groups.count, 0, flags, U32(src.dtype), U32(spec.agg_op), U32(dst.dtype), workers};
            if (spec.agg_op == TENZZA_AGG_OP_COUNT_DISTINCT) {
                const bool isText = (src.dtype == TENZZA_DTYPE_VARCHAR);
                const bool isDict = isText && src.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT && src.d_dict_codes != nullptr;
                const bool isCanonDict = isDict && src.dict_is_canonical;
                uint64_t cap64 = std::bit_ceil(std::clamp<uint64_t>(rows * 2ull, 4096ull, 1ull << 23));
                Buffer gCounts, ovf;
                if (!gCounts.allocate(size_t(groups.count) * 4ull, out.peak_scratch_bytes) ||
                    !ovf.allocate(4u, out.peak_scratch_bytes)) return allocation;
                bool ok = false;
                for (int attempt = 0; attempt < 3; ++attempt) {
                    Buffer ht;
                    if (!ht.allocate(size_t(cap64) * 4ull, out.peak_scratch_bytes)) return allocation;
                    DistinctHtArgs dargs{U32(rows), groups.count, U32(cap64), flags, U32(src.dtype), U32(isText), U32(isCanonDict), 0u};
                    {
                        m8::BatchScope batch;
                        if (!m8::fillZero(ht.ptr, size_t(cap64) * 4ull) ||
                            !m8::fillZero(gCounts.ptr, size_t(groups.count) * 4ull) ||
                            !m8::fillZero(ovf.ptr, 4u)) return launch;
                        if (rows && !m8::dispatch("agg_distinct_ht", rows,
                            {src.d_data ? src.d_data : src.d_offs, src.d_offs, src.d_lens,
                             isDict ? src.d_dict_codes : nullptr, src.d_valid_bits,
                             spec.has_filter_mask ? spec.d_filter_bitmask_or_null : nullptr,
                             plan.d_global_filter_bitmask_or_null, rowGroupBuf.ptr,
                             ht.ptr, gCounts.ptr, ovf.ptr}, &dargs, sizeof(dargs))) return launch;
                    }
                    if (*ovf.words() == 0u) { ok = true; break; }
                    uint64_t nextCap = std::bit_ceil(std::max<uint64_t>(cap64 * 2ull, rows * 2ull));
                    if (nextCap <= cap64 || nextCap > (1ull << 26)) break;
                    cap64 = nextCap;
                }
                if (!ok) return launch;
                auto *out64 = static_cast<uint64_t *>(dst.d_data);
                for (U32 g = 0; g < groups.count; ++g) {
                    out64[g] = gCounts.words()[g];
                    dst.d_valid_bits[g >> 6u] |= (1ull << (g & 63u));
                }
                dst.row_count = groups.count;
                dst.has_nulls = 0;
            } else {
                if (spec.agg_op == TENZZA_AGG_OP_AVG || spec.agg_op == TENZZA_AGG_OP_AVG_CHECKED_I128) {
                    if (!avgSlots[j].allocate(16ull * groups.count, out.peak_scratch_bytes)) return allocation;
                }
                size_t threads = size_t(groups.count) * workers;
                if (!m8::dispatch("agg_reduce", (threads + 255) / 256 * 256,
                    {src.d_data, src.d_valid_bits, spec.has_filter_mask ? spec.d_filter_bitmask_or_null : nullptr,
                     plan.d_global_filter_bitmask_or_null, groups.indices.ptr, groups.ranges.ptr, nullptr,
                     dst.d_data, dst.d_valid_bits, errors.ptr, avgSlots[j].ptr}, &args, sizeof(args))) return launch;
                dst.row_count = groups.count;
                dst.has_nulls = spec.agg_op > TENZZA_AGG_OP_COUNT && bitmaskHasAnyNull(dst.d_valid_bits, groups.count);
            }
        }
        if (errors.words()[0]) return TENZZA_AGG_ERR_OVERFLOW;
        if (plan.order_by_agg_idx == UINT32_MAX) {
            if (!m8::dispatch("js_sequence", count, {ids.ptr})) return launch;
        } else {
            TenzzaSortKeySpec key{};
            key.col_idx = origToNum[plan.order_by_agg_idx];
            key.order_flags = TENZZA_ORDER_NULLS_LAST | (plan.order_desc ? TENZZA_ORDER_DESC : TENZZA_ORDER_ASC);
            TenzzaSortPlanDesc order{};
            order.num_keys = order.stable_tiebreak = 1;
            order.keys = &key;
            order.has_limit = 1;
            order.offset_m = plan.offset_m;
            order.limit_k = plan.limit_k;
            TenzzaTableDesc table{numCnt, 0, count, cols};
            uint64_t sortedN = 0;
            if (tenzza_sort_multi_key(&table, &order, ids.words(), &sortedN, 0)) return launch;
            size = sortedN;
        }
        const auto *perm = reinterpret_cast<const int32_t *>(plan.order_by_agg_idx == UINT32_MAX ? (ids.words() + plan.offset_m) : ids.words());
        // Build compact subRanges for ONLY the `size` winning groups!
        Buffer subRanges, winners;
        if (!subRanges.allocate(size * 8ull, out.peak_scratch_bytes) ||
            !winners.allocate(size * 4ull, out.peak_scratch_bytes)) return allocation;
        if (m8::hasPendingWork() && !m8::flush()) return launch;
        const auto *allRanges = static_cast<const uint64_t *>(groups.ranges.ptr);
        auto *topRanges = static_cast<uint64_t *>(subRanges.ptr);
        for (uint64_t i = 0; i < size; ++i) topRanges[i] = allRanges[perm[i]];

        for (U32 idx = 0; idx < plan.num_aggs; ++idx) {
            if (out.out_agg_cols[idx].dtype != TENZZA_DTYPE_VARCHAR) {
                U32 j = origToNum[idx];
                status = tenzza_prim_gather(&cols[j], perm, size, 0, &out.out_agg_cols[idx], 0);
                if (status) return primitiveStatus(status);
                if (avgSlots[j].ptr) {
                    Buffer topAvg;
                    if (!topAvg.allocate(16ull * size, out.peak_scratch_bytes)) return allocation;
                    const auto *srcAvg = static_cast<const uint64_t *>(avgSlots[j].ptr);
                    auto *dstAvg = static_cast<uint64_t *>(topAvg.ptr);
                    for (uint64_t i = 0; i < size; ++i) {
                        dstAvg[i * 2] = srcAvg[size_t(perm[i]) * 2];
                        dstAvg[i * 2 + 1] = srcAvg[size_t(perm[i]) * 2 + 1];
                    }
                    topAvg.ptr = m8::exchangeAverage(out.out_agg_cols[idx].d_data, topAvg.ptr);
                }
            } else {
                const auto &spec = plan.aggs[idx];
                const Column &src = input.cols[spec.value_col_idx];
                const bool isDict = src.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT && src.d_dict_codes != nullptr;
                U32 flags = (src.d_valid_bits ? 1u : 0u) | (spec.has_filter_mask ? 2u : 0u) |
                            (plan.d_global_filter_bitmask_or_null ? 4u : 0u) | 8u |
                            (out.out_agg_cols[idx].d_valid_bits ? 64u : 0u);
                U32 workers = std::bit_ceil(std::clamp(U32(rows) / std::max<U32>(1u, U32(size)), 1u, 256u));
                AggArgs args{U32(rows), U32(size), 0, flags, U32(src.dtype), U32(spec.agg_op), U32(TENZZA_DTYPE_VARCHAR), workers};
                size_t threads = size_t(size) * workers;
                if (!m8::dispatch("agg_varchar_win", (threads + 255) / 256 * 256,
                    {src.d_data ? src.d_data : src.d_offs, src.d_offs, src.d_lens,
                     isDict ? src.d_dict_codes : nullptr, src.d_valid_bits,
                     spec.has_filter_mask ? spec.d_filter_bitmask_or_null : nullptr,
                     plan.d_global_filter_bitmask_or_null, groups.indices.ptr, subRanges.ptr,
                     winners.ptr}, &args, sizeof(args))) return launch;
                if (!m8::flush()) return launch;
                int gr = tenzza_prim_gather(&src, static_cast<const int32_t *>(winners.ptr), size, 1, &out.out_agg_cols[idx], 0);
                if (gr == TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS) return capacity;
                if (gr) return primitiveStatus(gr);
            }
        }
        if (!out.d_rep_row_ids_out && !selected.allocate(size * 4ull, out.peak_scratch_bytes)) return allocation;
        Column source = reps.view(U32(count)), target = selected.view(U32(size));
        if (out.d_rep_row_ids_out) target.d_data = out.d_rep_row_ids_out;
        status = tenzza_prim_gather(&source, perm, size, 0, &target, 0);
        if (status) return primitiveStatus(status);
        for (U32 idx = 0; out.out_key_cols && idx < plan.num_keys; ++idx) {
            status = tenzza_prim_gather(&input.cols[plan.keys[idx].col_idx], static_cast<const int32_t *>(target.d_data),
                                        size, 0, &out.out_key_cols[idx], 0);
            if (status == TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS) return capacity;
            if (status) return primitiveStatus(status);
        }
        out.out_num_groups = size;
        return 0;
    }
    Buffer values[TENZZA_AGG_MAX_AGGS], masks[TENZZA_AGG_MAX_AGGS], reps, ids, selected;
    Column cols[TENZZA_AGG_MAX_AGGS]{};
    uint64_t rows = input.row_count, scratch = 0;
    TenzzaAggResultDesc full{};
    plan.has_limit = 0;
    int status = 1;
    // Fast probe with tiny 512-group buffers via SMEM hash agg BEFORE allocating multi-hundred-MB rows*16 buffers!
    if (rows > 16384ull) {
        const uint64_t probeCap = 512ull;
        Buffer pVals[TENZZA_AGG_MAX_AGGS], pMasks[TENZZA_AGG_MAX_AGGS], pReps;
        Column pCols[TENZZA_AGG_MAX_AGGS]{};
        uint64_t pScratch = 0;
        bool allocOk = pReps.allocate(probeCap * 4, pScratch);
        for (U32 idx = 0; allocOk && idx < plan.num_aggs; ++idx) {
            allocOk = pVals[idx].allocate(probeCap * 16, pScratch) &&
                      pMasks[idx].allocate((probeCap + 63) / 64 * 8, pScratch);
            pCols[idx].dtype = out.out_agg_cols[idx].dtype;
            pCols[idx].d_data = pVals[idx].ptr;
            pCols[idx].d_valid_bits = static_cast<uint64_t *>(pMasks[idx].ptr);
        }
        if (allocOk) {
            TenzzaAggResultDesc pRes{};
            pRes.capacity_groups = probeCap;
            pRes.out_agg_cols = pCols;
            pRes.d_rep_row_ids_out = pReps.words();
            int smRc = tryFastSmemGrouped(input, plan, pRes);
            if (smRc == 0) {
                status = 0;
                full = pRes;
                scratch = pScratch;
                std::swap(reps.ptr, pReps.ptr);
                if (!ids.allocate(std::max<uint64_t>(1ull, full.out_num_groups) * 4, scratch)) return allocation;
                for (U32 idx = 0; idx < plan.num_aggs; ++idx) {
                    std::swap(values[idx].ptr, pVals[idx].ptr);
                    std::swap(masks[idx].ptr, pMasks[idx].ptr);
                    cols[idx] = pCols[idx];
                }
            }
        }
    }
    if (status != 0) {
        if (!reps.allocate(rows * 4, scratch) || !ids.allocate(rows * 4, scratch)) return allocation;
        for (U32 idx = 0; idx < plan.num_aggs; ++idx) {
            if (!values[idx].allocate(rows * 16, scratch) || !masks[idx].allocate((rows + 63) / 64 * 8, scratch)) return allocation;
            cols[idx].dtype = out.out_agg_cols[idx].dtype;
            cols[idx].d_data = values[idx].ptr;
            cols[idx].d_valid_bits = static_cast<uint64_t *>(masks[idx].ptr);
        }
        full = {};
        full.capacity_groups = rows;
        full.out_agg_cols = cols;
        full.d_rep_row_ids_out = reps.words();
        status = evaluate(input, plan, full);
    }
    if (status) return status;
    out.executed_variant = full.executed_variant;
    out.spill_triggered = full.spill_triggered;
    out.partitions_processed = full.partitions_processed;
    out.peak_scratch_bytes = scratch + full.peak_scratch_bytes;
    uint64_t count = full.out_num_groups;
    uint64_t size = std::min(plan.limit_k, count - std::min(count, plan.offset_m));
    if (size > out.capacity_groups) return capacity;
    if (!size) {
        for (U32 idx = 0; idx < plan.num_aggs; ++idx) out.out_agg_cols[idx].row_count = 0;
        for (U32 idx = 0; out.out_key_cols && idx < plan.num_keys; ++idx) out.out_key_cols[idx].row_count = 0;
        return 0;
    }
    if (plan.order_by_agg_idx == UINT32_MAX) {
        if (!m8::dispatch("js_sequence", count, {ids.ptr})) return launch;
    } else {
        TenzzaSortKeySpec key{};
        key.col_idx = plan.order_by_agg_idx;
        key.order_flags = TENZZA_ORDER_NULLS_LAST | (plan.order_desc ? TENZZA_ORDER_DESC : TENZZA_ORDER_ASC);
        TenzzaSortPlanDesc order{};
        order.num_keys = order.stable_tiebreak = 1;
        order.keys = &key;
        order.has_limit = 1;
        order.offset_m = plan.offset_m;
        order.limit_k = plan.limit_k;
        TenzzaTableDesc table{plan.num_aggs, 0, count, cols};
        uint64_t sortedN = 0;
        if (tenzza_sort_multi_key(&table, &order, ids.words(), &sortedN, 0)) return launch;
        size = sortedN;
    }
    auto permutation = reinterpret_cast<const int32_t *>(plan.order_by_agg_idx == UINT32_MAX ? (ids.words() + plan.offset_m) : ids.words());
    for (U32 idx = 0; idx < plan.num_aggs; ++idx) {
        status = tenzza_prim_gather(&cols[idx], permutation, size, 0, &out.out_agg_cols[idx], 0);
        if (status) return primitiveStatus(status);
    }
    if (!out.d_rep_row_ids_out && !selected.allocate(size * 4, out.peak_scratch_bytes)) return allocation;
    Column source = reps.view(count), target = selected.view(size);
    if (out.d_rep_row_ids_out) target.d_data = out.d_rep_row_ids_out;
    status = tenzza_prim_gather(&source, permutation, size, 0, &target, 0);
    if (status) return primitiveStatus(status);
    for (U32 idx = 0; out.out_key_cols && idx < plan.num_keys; ++idx) {
        status = tenzza_prim_gather(&input.cols[plan.keys[idx].col_idx], static_cast<const int32_t *>(target.d_data),
                                    size, 0, &out.out_key_cols[idx], 0);
        if (status == TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS) return capacity;
        if (status) return primitiveStatus(status);
    }
    out.out_num_groups = size;
    return 0;
}

struct FastKeyDesc {
    uint64_t data, validity, offs, lens;
    U32 dtype, pad;
};
struct FastAggDesc {
    uint64_t data, validity, filter, outData, outValid, outAvg;
    U32 op, dtype, outType, mode, smemOff, hasValidOut;
};
struct FastGroupedParams {
    uint64_t globalMask;
    U32 rows, numKeys, numAggs, numBlocks, smemTotalWords, htSlots, capGroups, pad;
    FastKeyDesc keys[4];
    FastAggDesc aggs[10];
};
static_assert(sizeof(FastKeyDesc) == 40 && sizeof(FastAggDesc) == 72 && sizeof(FastGroupedParams) == 920);

inline bool bitmaskHasAnyNull(const uint64_t *bits, U32 count) {
    if (!bits || !count) return false;
    U32 full = count >> 6;
    for (U32 w = 0; w < full; ++w) if (bits[w] != ~0ull) return true;
    U32 rem = count & 63u;
    if (rem) {
        uint64_t mask = (1ull << rem) - 1ull;
        if ((bits[full] & mask) != mask) return true;
    }
    return false;
}

int tryFastSmemGrouped(const TenzzaTableDesc &input, const TenzzaAggPlanDesc &plan, TenzzaAggResultDesc &out) {
    U32 rows = U32(input.row_count);
    if (!rows || rows < 1024u || plan.num_keys < 1 || plan.num_keys > 4 || plan.num_aggs < 1 || plan.num_aggs > 10)
        return 1;
    if (plan.variant_hint == TENZZA_AGG_VARIANT_A2_SMEM_SPILL ||
        plan.variant_hint == TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED ||
        plan.variant_hint == TENZZA_AGG_VARIANT_A6_SORT_RADIX257) return 1;
    FastGroupedParams cfg{};
    cfg.rows = rows;
    cfg.numKeys = plan.num_keys;
    cfg.numAggs = plan.num_aggs;
    if (plan.d_global_filter_bitmask_or_null &&
        !m8::resolveSpan(plan.d_global_filter_bitmask_or_null, ((rows + 63ull) / 64) * 8, cfg.globalMask)) return 1;
    for (U32 k = 0; k < plan.num_keys; ++k) {
        const auto &src = input.cols[plan.keys[k].col_idx];
        auto &kd = cfg.keys[k];
        kd.dtype = U32(src.dtype);
        size_t bytes = src.dtype == TENZZA_DTYPE_VARCHAR ? src.byte_count :
                       rows * (src.dtype == TENZZA_DTYPE_I128 ? 16ull :
                               src.dtype == TENZZA_DTYPE_BOOL ? 1ull :
                               src.dtype == TENZZA_DTYPE_F32 ? 4ull :
                               src.dtype == TENZZA_DTYPE_F64 ? 8ull : (1ull << (src.dtype & 3)));
        if (!m8::resolveSpan(src.d_data, bytes, kd.data)) return 1;
        if (src.d_valid_bits && !m8::resolveSpan(src.d_valid_bits, ((rows + 63ull) / 64) * 8, kd.validity)) return 1;
        if (src.dtype == TENZZA_DTYPE_VARCHAR) {
            if (!m8::resolveSpan(src.d_offs, (rows + !src.d_lens) * 4ull, kd.offs)) return 1;
            if (src.d_lens && !m8::resolveSpan(src.d_lens, rows * 4ull, kd.lens)) return 1;
        }
    }
    U32 smemSlotCursor = 0;
    for (U32 a = 0; a < plan.num_aggs; ++a) {
        const auto &spec = plan.aggs[a];
        const Column &src = spec.agg_op == TENZZA_AGG_OP_COUNT_STAR ? input.cols[0] : input.cols[spec.value_col_idx];
        if (spec.agg_op == TENZZA_AGG_OP_COUNT_STAR || spec.agg_op == TENZZA_AGG_OP_COUNT) smemSlotCursor += 1u;
        else if ((spec.agg_op == TENZZA_AGG_OP_SUM_I128 || spec.agg_op == TENZZA_AGG_OP_SUM_CHECKED_I128 ||
                  spec.agg_op == TENZZA_AGG_OP_AVG || spec.agg_op == TENZZA_AGG_OP_AVG_CHECKED_I128) &&
                 ((src.dtype >= TENZZA_DTYPE_I8 && src.dtype <= TENZZA_DTYPE_U64) || src.dtype == TENZZA_DTYPE_BOOL)) smemSlotCursor += 4u;
        else if ((spec.agg_op == TENZZA_AGG_OP_SUM_I128 || spec.agg_op == TENZZA_AGG_OP_SUM_CHECKED_I128 ||
                  spec.agg_op == TENZZA_AGG_OP_AVG || spec.agg_op == TENZZA_AGG_OP_AVG_CHECKED_I128) &&
                 src.dtype == TENZZA_DTYPE_I128) smemSlotCursor += 6u;
        else if ((spec.agg_op == TENZZA_AGG_OP_MIN || spec.agg_op == TENZZA_AGG_OP_MAX) &&
                 (src.dtype == TENZZA_DTYPE_I8 || src.dtype == TENZZA_DTYPE_I16 || src.dtype == TENZZA_DTYPE_I32 ||
                  src.dtype == TENZZA_DTYPE_U8 || src.dtype == TENZZA_DTYPE_U16 || src.dtype == TENZZA_DTYPE_U32 ||
                  src.dtype == TENZZA_DTYPE_BOOL)) smemSlotCursor += 2u;
        else return 1;
    }
    if (smemSlotCursor <= 12u) cfg.htSlots = 512u;
    else if (smemSlotCursor <= 24u) cfg.htSlots = 256u;
    else if (smemSlotCursor <= 96u) cfg.htSlots = 64u;
    else return 1;
    cfg.capGroups = U32(std::min<uint64_t>(out.capacity_groups, cfg.htSlots));
    smemSlotCursor = 0;
    Buffer averages[10];
    for (U32 a = 0; a < plan.num_aggs; ++a) {
        const auto &spec = plan.aggs[a];
        Column &dst = out.out_agg_cols[a];
        if (!dst.d_data || dst.storage_kind) return invalid;
        auto &ad = cfg.aggs[a];
        ad.op = U32(spec.agg_op);
        ad.outType = U32(dst.dtype);
        ad.smemOff = smemSlotCursor;
        ad.hasValidOut = dst.d_valid_bits != nullptr;
        const Column empty{};
        const Column &src = spec.agg_op == TENZZA_AGG_OP_COUNT_STAR ? empty : input.cols[spec.value_col_idx];
        ad.dtype = U32(src.dtype);
        if (spec.agg_op == TENZZA_AGG_OP_COUNT_STAR || spec.agg_op == TENZZA_AGG_OP_COUNT) {
            ad.mode = 0u;
            smemSlotCursor += 1u;
        } else if ((spec.agg_op == TENZZA_AGG_OP_SUM_I128 || spec.agg_op == TENZZA_AGG_OP_SUM_CHECKED_I128 ||
                    spec.agg_op == TENZZA_AGG_OP_AVG || spec.agg_op == TENZZA_AGG_OP_AVG_CHECKED_I128) &&
                   src.dtype == TENZZA_DTYPE_I128) {
            ad.mode = 4u;
            smemSlotCursor += 6u;
        } else if (spec.agg_op == TENZZA_AGG_OP_SUM_I128 || spec.agg_op == TENZZA_AGG_OP_SUM_CHECKED_I128 ||
                   spec.agg_op == TENZZA_AGG_OP_AVG || spec.agg_op == TENZZA_AGG_OP_AVG_CHECKED_I128) {
            ad.mode = 1u;
            smemSlotCursor += 4u;
        } else {
            ad.mode = spec.agg_op == TENZZA_AGG_OP_MIN ? 2u : 3u;
            smemSlotCursor += 2u;
        }
        if (spec.agg_op != TENZZA_AGG_OP_COUNT_STAR) {
            if (spec.agg_op != TENZZA_AGG_OP_COUNT) {
                size_t elemBytes = src.dtype == TENZZA_DTYPE_I128 ? 16ull :
                                   src.dtype == TENZZA_DTYPE_BOOL ? 1ull : (1ull << (src.dtype & 3));
                if (!m8::resolveSpan(src.d_data, rows * elemBytes, ad.data)) return 1;
            }
            if (src.d_valid_bits && !m8::resolveSpan(src.d_valid_bits, ((rows + 63ull) / 64) * 8, ad.validity)) return 1;
        }
        if (spec.has_filter_mask && !m8::resolveSpan(spec.d_filter_bitmask_or_null, ((rows + 63ull) / 64) * 8, ad.filter)) return 1;
        if (!m8::resolveSpan(dst.d_data, 1, ad.outData)) return 1;
        if (dst.d_valid_bits && !m8::resolveSpan(dst.d_valid_bits, 8, ad.outValid)) return 1;
        if (spec.agg_op == TENZZA_AGG_OP_AVG || spec.agg_op == TENZZA_AGG_OP_AVG_CHECKED_I128) {
            if (!averages[a].allocate(16ull * std::max<U32>(1u, cfg.capGroups), out.peak_scratch_bytes)) return allocation;
            if (!m8::resolveSpan(averages[a].ptr, 16ull * std::max<U32>(1u, cfg.capGroups), ad.outAvg)) return 1;
        }
    }
    cfg.smemTotalWords = smemSlotCursor * cfg.htSlots;
    cfg.numBlocks = std::min<U32>(128u, std::max<U32>(1u, (rows + 4095u) / 4096u));
    uint64_t scratch = 0;
    Buffer htRep, overflowFlag, blockPartials, repsBuf, numGroupsBuf, errors;
    if (!htRep.allocate(cfg.htSlots * 4ull, scratch) || !overflowFlag.allocate(4u, scratch) ||
        !blockPartials.allocate(size_t(plan.num_aggs) * cfg.numBlocks * cfg.htSlots * 24ull, scratch) ||
        !repsBuf.allocate(cfg.htSlots * 4ull, scratch) || !numGroupsBuf.allocate(4u, scratch) ||
        !errors.allocate(8u, scratch)) return allocation;
    for (U32 a = 0; a < plan.num_aggs; ++a) {
        if (out.out_agg_cols[a].d_valid_bits)
            std::memset(out.out_agg_cols[a].d_valid_bits, 0, ((cfg.capGroups + 63ull) / 64) * 8);
    }
    {
        m8::BatchScope batch;
        if (!m8::fillZero(htRep.ptr, cfg.htSlots * 4ull) || !m8::fillZero(overflowFlag.ptr, 4u) ||
            !m8::fillZero(numGroupsBuf.ptr, 4u) || !m8::fillZero(errors.ptr, 8u)) return launch;
        if (!m8::dispatchGroups("agg_grouped_smem_part", cfg.numBlocks, 256,
                {htRep.ptr, overflowFlag.ptr, blockPartials.ptr}, &cfg, sizeof(cfg)) ||
            !m8::dispatchGroups("agg_grouped_smem_finalize", 1, 256,
                {htRep.ptr, overflowFlag.ptr, blockPartials.ptr, repsBuf.ptr, numGroupsBuf.ptr, errors.ptr},
                &cfg, sizeof(cfg))) return launch;
    }
    if (*overflowFlag.words()) return 1;
    U32 gCount = *numGroupsBuf.words();
    if (gCount > out.capacity_groups) return capacity;
    if (errors.words()[0]) return TENZZA_AGG_ERR_OVERFLOW;
    if (errors.words()[1]) return invalid;
    out.peak_scratch_bytes += scratch;
    int type0 = input.cols[plan.keys[0].col_idx].dtype;
    bool direct = plan.num_keys == 1 && (type0 == TENZZA_DTYPE_I8 || type0 == TENZZA_DTYPE_U8 || type0 == TENZZA_DTYPE_BOOL);
    out.executed_variant = direct ? TENZZA_AGG_VARIANT_A1_SMEM_DIRECT : TENZZA_AGG_VARIANT_A4_GLOBAL_HASH;
    out.out_num_groups = gCount;
    if (out.d_rep_row_ids_out && gCount) std::memcpy(out.d_rep_row_ids_out, repsBuf.ptr, gCount * 4ull);
    if (out.out_key_cols) {
        m8::BatchScope batch;
        for (U32 k = 0; k < plan.num_keys; ++k) {
            const auto &src = input.cols[plan.keys[k].col_idx];
            int rc = tenzza_prim_gather(&src, static_cast<const int32_t *>(repsBuf.ptr), gCount, 0,
                                        &out.out_key_cols[k], 0);
            if (rc) return primitiveStatus(rc);
        }
    }
    for (U32 a = 0; a < plan.num_aggs; ++a) {
        auto &dst = out.out_agg_cols[a];
        if (averages[a].ptr) averages[a].ptr = m8::exchangeAverage(dst.d_data, averages[a].ptr);
        dst.row_count = gCount;
        dst.has_nulls = plan.aggs[a].agg_op > TENZZA_AGG_OP_COUNT && bitmaskHasAnyNull(dst.d_valid_bits, gCount);
    }
    return 0;
}

int tryFastHighCardGrouped(const TenzzaTableDesc &input, const TenzzaAggPlanDesc &plan, TenzzaAggResultDesc &out) {
    U32 rows = U32(input.row_count);
    if (rows < 8192u || plan.num_keys < 1 || plan.num_keys > 4 || plan.num_aggs < 1 || plan.num_aggs > 8) return 1;
    if (plan.variant_hint == TENZZA_AGG_VARIANT_A2_SMEM_SPILL ||
        plan.variant_hint == TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED ||
        plan.variant_hint == TENZZA_AGG_VARIANT_A6_SORT_RADIX257) return 1;
    FastGroupedParams cfg{};
    cfg.rows = rows;
    cfg.numKeys = plan.num_keys;
    cfg.numAggs = plan.num_aggs;
    if (plan.d_global_filter_bitmask_or_null &&
        !m8::resolveSpan(plan.d_global_filter_bitmask_or_null, ((rows + 63ull) / 64) * 8, cfg.globalMask)) return 1;
    for (U32 k = 0; k < plan.num_keys; ++k) {
        const auto &kSrc = input.cols[plan.keys[k].col_idx];
        if (kSrc.storage_kind != TENZZA_STORAGE_FLAT) return 1;
        cfg.keys[k].dtype = U32(kSrc.dtype);
        if (kSrc.dtype == TENZZA_DTYPE_VARCHAR) {
            if (!m8::resolveSpan(kSrc.d_offs, (rows + 1ull) * 4ull, cfg.keys[k].offs)) return 1;
            if (kSrc.d_lens && !m8::resolveSpan(kSrc.d_lens, rows * 4ull, cfg.keys[k].lens)) return 1;
            if (kSrc.byte_count && !m8::resolveSpan(kSrc.d_data, kSrc.byte_count, cfg.keys[k].data)) return 1;
        } else {
            size_t kElem = kSrc.dtype == TENZZA_DTYPE_I128 ? 16ull :
                           kSrc.dtype == TENZZA_DTYPE_F32 ? 4ull :
                           kSrc.dtype == TENZZA_DTYPE_F64 ? 8ull :
                           kSrc.dtype == TENZZA_DTYPE_BOOL ? 1ull : (1ull << (kSrc.dtype & 3));
            if (!m8::resolveSpan(kSrc.d_data, rows * kElem, cfg.keys[k].data)) return 1;
        }
        if (kSrc.d_valid_bits && !m8::resolveSpan(kSrc.d_valid_bits, ((rows + 63ull) / 64) * 8, cfg.keys[k].validity)) return 1;
    }
    U32 accStride = 0;
    for (U32 a = 0; a < plan.num_aggs; ++a) {
        const auto &spec = plan.aggs[a];
        const Column &dst = out.out_agg_cols[a];
        if (!dst.d_data || dst.storage_kind || dst.dtype == TENZZA_DTYPE_VARCHAR) return 1;
        auto &ad = cfg.aggs[a];
        ad.op = U32(spec.agg_op);
        ad.outType = U32(dst.dtype);
        ad.smemOff = accStride;
        ad.hasValidOut = dst.d_valid_bits != nullptr;
        const Column empty{};
        const Column &src = spec.agg_op == TENZZA_AGG_OP_COUNT_STAR ? empty : input.cols[spec.value_col_idx];
        ad.dtype = U32(src.dtype);
        if (spec.agg_op == TENZZA_AGG_OP_COUNT_STAR || spec.agg_op == TENZZA_AGG_OP_COUNT) {
            ad.mode = 0u;
            accStride += 1u;
        } else if ((spec.agg_op == TENZZA_AGG_OP_SUM_I128 || spec.agg_op == TENZZA_AGG_OP_SUM_CHECKED_I128 ||
                    spec.agg_op == TENZZA_AGG_OP_AVG || spec.agg_op == TENZZA_AGG_OP_AVG_CHECKED_I128) &&
                   ((src.dtype >= TENZZA_DTYPE_I8 && src.dtype <= TENZZA_DTYPE_U64) || src.dtype == TENZZA_DTYPE_BOOL)) {
            ad.mode = 1u;
            accStride += 4u;
        } else if ((spec.agg_op == TENZZA_AGG_OP_SUM_I128 || spec.agg_op == TENZZA_AGG_OP_SUM_CHECKED_I128 ||
                    spec.agg_op == TENZZA_AGG_OP_AVG || spec.agg_op == TENZZA_AGG_OP_AVG_CHECKED_I128) &&
                   src.dtype == TENZZA_DTYPE_I128) {
            ad.mode = 4u;
            accStride += 6u;
        } else if ((spec.agg_op == TENZZA_AGG_OP_SUM_F64 || spec.agg_op == TENZZA_AGG_OP_AVG) &&
                   (src.dtype == TENZZA_DTYPE_F32 || src.dtype == TENZZA_DTYPE_F64)) {
            if (accStride & 1u) ++accStride; // ensure 8-byte alignment for atomic_ulong CAS!
            ad.smemOff = accStride;
            ad.mode = 5u;
            accStride += 4u;
        } else if ((spec.agg_op == TENZZA_AGG_OP_MIN || spec.agg_op == TENZZA_AGG_OP_MAX) &&
                   (src.dtype == TENZZA_DTYPE_I8 || src.dtype == TENZZA_DTYPE_I16 || src.dtype == TENZZA_DTYPE_I32 ||
                    src.dtype == TENZZA_DTYPE_U8 || src.dtype == TENZZA_DTYPE_U16 || src.dtype == TENZZA_DTYPE_U32 ||
                    src.dtype == TENZZA_DTYPE_BOOL)) {
            ad.mode = (spec.agg_op == TENZZA_AGG_OP_MIN) ? 2u : 3u;
            accStride += 2u;
        } else if ((spec.agg_op == TENZZA_AGG_OP_MIN || spec.agg_op == TENZZA_AGG_OP_MAX) &&
                   (src.dtype == TENZZA_DTYPE_I64 || src.dtype == TENZZA_DTYPE_U64 ||
                    src.dtype == TENZZA_DTYPE_F32 || src.dtype == TENZZA_DTYPE_F64)) {
            if (accStride & 1u) ++accStride; // ensure 8-byte alignment for atomic_ulong CAS!
            ad.smemOff = accStride;
            ad.mode = (spec.agg_op == TENZZA_AGG_OP_MIN) ? 6u : 7u;
            accStride += 4u;
        } else return 1;
        if (spec.agg_op != TENZZA_AGG_OP_COUNT_STAR) {
            if (spec.agg_op != TENZZA_AGG_OP_COUNT) {
                if (src.storage_kind != TENZZA_STORAGE_FLAT) return 1;
                size_t elemB = src.dtype == TENZZA_DTYPE_I128 ? 16ull :
                               src.dtype == TENZZA_DTYPE_F32 ? 4ull :
                               src.dtype == TENZZA_DTYPE_F64 ? 8ull :
                               src.dtype == TENZZA_DTYPE_BOOL ? 1ull : (1ull << (src.dtype & 3));
                if (!m8::resolveSpan(src.d_data, rows * elemB, ad.data)) return 1;
            }
            if (src.d_valid_bits && !m8::resolveSpan(src.d_valid_bits, ((rows + 63ull) / 64) * 8, ad.validity)) return 1;
        }
        if (spec.has_filter_mask && !m8::resolveSpan(spec.d_filter_bitmask_or_null, ((rows + 63ull) / 64) * 8, ad.filter)) return 1;
        if (!m8::resolveSpan(dst.d_data, 1, ad.outData)) return 1;
        if (dst.d_valid_bits && !m8::resolveSpan(dst.d_valid_bits, 8, ad.outValid)) return 1;
    }
    if (accStride > 24u) return 1;
    uint64_t effRows = rows;
    if (plan.d_global_filter_bitmask_or_null && rows >= 65536u) {
        if (m8::hasPendingWork() && !m8::flush()) return launch;
        U32 fullW = rows >> 6u;
        uint64_t pop = 0;
        for (U32 w = 0; w < fullW; ++w) pop += uint64_t(std::popcount(plan.d_global_filter_bitmask_or_null[w]));
        if (rows & 63u) {
            uint64_t remMask = (1ull << (rows & 63u)) - 1ull;
            pop += uint64_t(std::popcount(plan.d_global_filter_bitmask_or_null[fullW] & remMask));
        }
        if (pop == 0ull) {
            out.out_num_groups = 0;
            out.executed_variant = TENZZA_AGG_VARIANT_A4_GLOBAL_HASH;
            for (U32 k = 0; out.out_key_cols && k < plan.num_keys; ++k) out.out_key_cols[k].row_count = 0;
            for (U32 a = 0; a < plan.num_aggs; ++a) out.out_agg_cols[a].row_count = 0;
            return 0;
        }
        effRows = pop;
    }
    uint64_t cap64 = effRows <= (1u << 22) ? std::bit_ceil(effRows * 2ull) : std::bit_ceil(effRows);
    cap64 = std::clamp<uint64_t>(cap64, 2048ull, 1ull << 24);
    U32 cap = U32(cap64);
    U32 numTiles = cap / 1024u;
    cfg.htSlots = cap;
    if (accStride & 1u) ++accStride; // keep every hash slot 8-byte aligned for 64-bit atomics
    cfg.smemTotalWords = accStride;
    uint64_t scratch = 0;
    Buffer htRep, htAcc, overflowFlag, tileCounts, errors;
    if (!htRep.allocate(size_t(cap) * 4ull, scratch) ||
        !htAcc.allocate(size_t(cap) * accStride * 4ull, scratch) ||
        !overflowFlag.allocate(4u, scratch) ||
        !tileCounts.allocate((size_t(numTiles) + 1ull) * 4ull, scratch) ||
        !errors.allocate(8u, scratch)) return allocation;
    tileCounts.words()[numTiles] = 0;
    {
        m8::BatchScope batch;
        if (!m8::fillZero(htRep.ptr, size_t(cap) * 4ull) ||
            !m8::fillZero(htAcc.ptr, size_t(cap) * accStride * 4ull) ||
            !m8::fillZero(overflowFlag.ptr, 4u) ||
            !m8::fillZero(errors.ptr, 8u)) return launch;
        const bool useMasked = (cfg.globalMask != 0ull && rows >= 65536u);
        const bool okAccum = useMasked
            ? m8::dispatch("agg_global_hash_accum_masked", (rows + 31u) / 32u,
                           {htRep.ptr, htAcc.ptr, overflowFlag.ptr}, &cfg, sizeof(cfg))
            : m8::dispatch("agg_global_hash_accum", rows,
                           {htRep.ptr, htAcc.ptr, overflowFlag.ptr}, &cfg, sizeof(cfg));
        if (!okAccum ||
            !m8::dispatchGroups("agg_global_hash_count", numTiles, 256, {htRep.ptr, overflowFlag.ptr, tileCounts.ptr},
                                &cfg, sizeof(cfg))) return launch;
        Column tileCol = tileCounts.view(numTiles + 1u);
        int ps = tenzza_prim_prefix_sum(&tileCol, nullptr, 1, &tileCol, 0);
        if (ps) return primitiveStatus(ps);
    }
    if (*overflowFlag.words()) return 1;
    U32 gCount = tileCounts.words()[numTiles];
    out.out_num_groups = gCount;
    if (gCount > out.capacity_groups) return capacity;
    out.peak_scratch_bytes += scratch;
    out.executed_variant = TENZZA_AGG_VARIANT_A4_GLOBAL_HASH;
    if (!gCount) {
        for (U32 k = 0; out.out_key_cols && k < plan.num_keys; ++k) out.out_key_cols[k].row_count = 0;
        for (U32 a = 0; a < plan.num_aggs; ++a) out.out_agg_cols[a].row_count = 0;
        return 0;
    }
    cfg.capGroups = gCount;
    Buffer averages[8], repsTmp;
    for (U32 a = 0; a < plan.num_aggs; ++a) {
        const auto &spec = plan.aggs[a];
        if (spec.agg_op == TENZZA_AGG_OP_AVG || spec.agg_op == TENZZA_AGG_OP_AVG_CHECKED_I128) {
            if (!averages[a].allocate(16ull * gCount, out.peak_scratch_bytes)) return allocation;
            if (!m8::resolveSpan(averages[a].ptr, 16ull * gCount, cfg.aggs[a].outAvg)) return 1;
        }
    }
    const auto &kSrc0 = input.cols[plan.keys[0].col_idx];
    const bool directKey0 = (plan.num_keys == 1u) && out.out_key_cols != nullptr &&
                            (kSrc0.dtype == TENZZA_DTYPE_I32 || kSrc0.dtype == TENZZA_DTYPE_I64 ||
                             kSrc0.dtype == TENZZA_DTYPE_U32 || kSrc0.dtype == TENZZA_DTYPE_U64);
    void *repsPtr = out.d_rep_row_ids_out;
    if (!repsPtr && out.out_key_cols && !directKey0) {
        if (!repsTmp.allocate(size_t(gCount) * 4ull, out.peak_scratch_bytes)) return allocation;
        repsPtr = repsTmp.ptr;
    }
    void *keyOut = directKey0 ? out.out_key_cols[0].d_data : nullptr;
    void *keyValidOut = directKey0 ? out.out_key_cols[0].d_valid_bits : nullptr;
    {
        m8::BatchScope batch;
        size_t validBytes = ((gCount + 63ull) / 64) * 8;
        if (keyValidOut && !m8::fillZero(keyValidOut, validBytes)) return launch;
        for (U32 a = 0; a < plan.num_aggs; ++a) {
            if (out.out_agg_cols[a].d_valid_bits && !m8::fillZero(out.out_agg_cols[a].d_valid_bits, validBytes))
                return launch;
        }
        if (!m8::dispatchGroups("agg_global_hash_compact", numTiles, 256,
                {htRep.ptr, htAcc.ptr, tileCounts.ptr, repsPtr, keyOut, keyValidOut, errors.ptr},
                &cfg, sizeof(cfg))) return launch;
    }
    if (errors.words()[0]) return TENZZA_AGG_ERR_OVERFLOW;
    if (errors.words()[1]) return invalid;
    if (out.out_key_cols) {
        if (directKey0) {
            out.out_key_cols[0].row_count = gCount;
            out.out_key_cols[0].has_nulls = kSrc0.d_valid_bits != nullptr && keyValidOut != nullptr;
        } else {
            for (U32 k = 0; k < plan.num_keys; ++k) {
                int gr = tenzza_prim_gather(&input.cols[plan.keys[k].col_idx],
                                            static_cast<const int32_t *>(repsPtr), gCount, 0,
                                            &out.out_key_cols[k], 0);
                if (gr == TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS) return capacity;
                if (gr) return primitiveStatus(gr);
            }
        }
    }
    for (U32 a = 0; a < plan.num_aggs; ++a) {
        auto &dst = out.out_agg_cols[a];
        if (averages[a].ptr) averages[a].ptr = m8::exchangeAverage(dst.d_data, averages[a].ptr);
        dst.row_count = gCount;
        dst.has_nulls = plan.aggs[a].agg_op > TENZZA_AGG_OP_COUNT && bitmaskHasAnyNull(dst.d_valid_bits, gCount);
    }
    return 0;
}

inline bool aggHostBit(const uint64_t *bits, U32 row) {
    return !bits || (((bits[row >> 6u] >> (row & 63u)) & 1ull) != 0ull);
}

int tryUmaSmallAgg(const TenzzaTableDesc &input, const TenzzaAggPlanDesc &plan, TenzzaAggResultDesc &out) {
    U32 rows = U32(input.row_count);
    if (rows > 16384u || plan.has_limit) return 1;
    if (plan.variant_hint != TENZZA_AGG_VARIANT_AUTO &&
        plan.variant_hint != TENZZA_AGG_VARIANT_A0_TREE_RLE &&
        plan.variant_hint != TENZZA_AGG_VARIANT_A1_SMEM_DIRECT &&
        plan.variant_hint != TENZZA_AGG_VARIANT_A4_GLOBAL_HASH) return 1;
    for (U32 k = 0; k < plan.num_keys; ++k) {
        if (input.cols[plan.keys[k].col_idx].dtype == TENZZA_DTYPE_I128) return 1;
    }
    for (U32 a = 0; a < plan.num_aggs; ++a) {
        const auto &sp = plan.aggs[a];
        if (sp.agg_op != TENZZA_AGG_OP_COUNT_STAR) {
            const auto &c = input.cols[sp.value_col_idx];
            if (c.dtype == TENZZA_DTYPE_I128) return 1;
        }
        if (sp.agg_op == TENZZA_AGG_OP_SUM_CHECKED_I128 || sp.agg_op == TENZZA_AGG_OP_AVG_CHECKED_I128) {
            // Checked I128 overflow is impossible on <= 8192 rows of <= 64-bit integers!
        } else if (sp.agg_op != TENZZA_AGG_OP_COUNT_STAR && sp.agg_op != TENZZA_AGG_OP_COUNT &&
                   sp.agg_op != TENZZA_AGG_OP_COUNT_DISTINCT && sp.agg_op != TENZZA_AGG_OP_SUM_I128 &&
                   sp.agg_op != TENZZA_AGG_OP_SUM_F64 && sp.agg_op != TENZZA_AGG_OP_AVG &&
                   sp.agg_op != TENZZA_AGG_OP_MIN && sp.agg_op != TENZZA_AGG_OP_MAX &&
                   sp.agg_op != TENZZA_AGG_OP_FIRST && sp.agg_op != TENZZA_AGG_OP_LAST &&
                   sp.agg_op != TENZZA_AGG_OP_ANY_VALUE && sp.agg_op != TENZZA_AGG_OP_BOOL_AND &&
                   sp.agg_op != TENZZA_AGG_OP_BOOL_OR && sp.agg_op != TENZZA_AGG_OP_BIT_AND &&
                   sp.agg_op != TENZZA_AGG_OP_BIT_OR && sp.agg_op != TENZZA_AGG_OP_BIT_XOR) {
            return 1;
        }
    }
    if (m8::hasPendingWork() && !m8::flush()) return launch;
    auto loadNum64 = [](const Column &c, U32 r) -> uint64_t {
        const auto *p = static_cast<const uint8_t *>(c.d_data);
        switch (c.dtype) {
            case TENZZA_DTYPE_I8: return uint64_t(int64_t(reinterpret_cast<const int8_t *>(p)[r]));
            case TENZZA_DTYPE_I16: { int16_t v; std::memcpy(&v, p + size_t(r)*2, 2); return uint64_t(int64_t(v)); }
            case TENZZA_DTYPE_I32: { int32_t v; std::memcpy(&v, p + size_t(r)*4, 4); return uint64_t(int64_t(v)); }
            case TENZZA_DTYPE_I64: { int64_t v; std::memcpy(&v, p + size_t(r)*8, 8); return uint64_t(v); }
            case TENZZA_DTYPE_U8: case TENZZA_DTYPE_BOOL: return p[r];
            case TENZZA_DTYPE_U16: { uint16_t v; std::memcpy(&v, p + size_t(r)*2, 2); return v; }
            case TENZZA_DTYPE_U32: { uint32_t v; std::memcpy(&v, p + size_t(r)*4, 4); return v; }
            case TENZZA_DTYPE_U64: { uint64_t v; std::memcpy(&v, p + size_t(r)*8, 8); return v; }
            case TENZZA_DTYPE_F32: { float v; std::memcpy(&v, p + size_t(r)*4, 4); double dv = double(v); uint64_t u; std::memcpy(&u, &dv, 8); return u; }
            case TENZZA_DTYPE_F64: { uint64_t u; std::memcpy(&u, p + size_t(r)*8, 8); return u; }
            default: return 0ull;
        }
    };
    auto f64Ord = [](uint64_t bits) -> uint64_t {
        uint64_t mag = bits & 0x7fffffffffffffffull;
        if (!mag) return 0x8000000000000000ull;
        if (mag > 0x7ff0000000000000ull) return ~0ull;
        return (bits & 0x8000000000000000ull) ? (0x7fffffffffffffffull - mag) : (0x8000000000000000ull + mag);
    };
    auto loadStr = [](const Column &c, U32 r, bool &valid) -> std::string_view {
        valid = aggHostBit(c.d_valid_bits, r);
        if (!valid) return {};
        U32 idx = r;
        if (c.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) {
            idx = c.d_dict_codes[r];
            if (idx == 0xffffffffu) { valid = false; return {}; }
        }
        U32 beg = c.d_offs[idx];
        U32 len = c.d_lens ? c.d_lens[idx] : (c.d_offs[idx + 1] - beg);
        return std::string_view(len ? (static_cast<const char *>(c.d_data) + beg) : "", len);
    };

    // Group rows on UMA
    std::vector<U32> repRows;
    std::vector<U32> rowGroup(rows, 0xffffffffu);
    if (!plan.num_keys) {
        out.executed_variant = TENZZA_AGG_VARIANT_A0_TREE_RLE;
        if (!out.capacity_groups) { out.out_num_groups = 1; return capacity; }
        repRows.push_back(0u);
        for (U32 r = 0; r < rows; ++r) {
            if (aggHostBit(plan.d_global_filter_bitmask_or_null, r)) rowGroup[r] = 0u;
        }
    } else {
        int type0 = input.cols[plan.keys[0].col_idx].dtype;
        bool direct = plan.num_keys == 1 && (type0 == TENZZA_DTYPE_I8 || type0 == TENZZA_DTYPE_U8 || type0 == TENZZA_DTYPE_BOOL);
        out.executed_variant = direct ? TENZZA_AGG_VARIANT_A1_SMEM_DIRECT : TENZZA_AGG_VARIANT_A4_GLOBAL_HASH;
        U32 cap = U32(std::bit_ceil(std::max<size_t>(32u, size_t(rows) * 2u)));
        U32 mask = cap - 1u;
        std::vector<U32> ht(cap, 0xffffffffu);
        for (U32 r = 0; r < rows; ++r) {
            if (!aggHostBit(plan.d_global_filter_bitmask_or_null, r)) continue;
            uint64_t h = 14695981039346656037ull;
            for (U32 k = 0; k < plan.num_keys; ++k) {
                const auto &kc = input.cols[plan.keys[k].col_idx];
                bool v = aggHostBit(kc.d_valid_bits, r);
                if (!v) { h = (h ^ 0x9e3779b97f4a7c15ull) * 1099511628211ull; continue; }
                if (kc.dtype == TENZZA_DTYPE_VARCHAR) {
                    auto sv = loadStr(kc, r, v);
                    if (!v) { h = (h ^ 0x9e3779b97f4a7c15ull) * 1099511628211ull; continue; }
                    for (unsigned char ch : sv) h = (h ^ ch) * 1099511628211ull;
                    h = (h ^ sv.size()) * 1099511628211ull;
                } else {
                    uint64_t kv = loadNum64(kc, r);
                    if (kc.dtype == TENZZA_DTYPE_F32 || kc.dtype == TENZZA_DTYPE_F64) kv = f64Ord(kv);
                    h = (h ^ (kv + 0x9e3779b97f4a7c15ull)) * 1099511628211ull;
                }
            }
            U32 slot = U32(h ^ (h >> 33u)) & mask;
            while (true) {
                U32 g = ht[slot];
                if (g == 0xffffffffu) {
                    g = U32(repRows.size());
                    ht[slot] = g;
                    repRows.push_back(r);
                    rowGroup[r] = g;
                    break;
                }
                U32 o = repRows[g];
                bool eq = true;
                for (U32 k = 0; k < plan.num_keys && eq; ++k) {
                    const auto &kc = input.cols[plan.keys[k].col_idx];
                    if (kc.dtype == TENZZA_DTYPE_VARCHAR) {
                        bool va = false, vb = false;
                        auto sa = loadStr(kc, r, va), sb = loadStr(kc, o, vb);
                        if (va != vb || (va && sa != sb)) eq = false;
                    } else {
                        bool va = aggHostBit(kc.d_valid_bits, r), vb = aggHostBit(kc.d_valid_bits, o);
                        if (va != vb) { eq = false; break; }
                        if (!va) continue;
                        uint64_t ka = loadNum64(kc, r), kb = loadNum64(kc, o);
                        if (kc.dtype == TENZZA_DTYPE_F32 || kc.dtype == TENZZA_DTYPE_F64) { ka = f64Ord(ka); kb = f64Ord(kb); }
                        if (ka != kb) eq = false;
                    }
                }
                if (eq) { rowGroup[r] = g; break; }
                slot = (slot + 1u) & mask;
            }
        }
    }
    U32 gCount = U32(repRows.size());
    out.out_num_groups = gCount;
    if (gCount > out.capacity_groups) return capacity;
    if (!gCount) {
        for (U32 k = 0; out.out_key_cols && k < plan.num_keys; ++k) out.out_key_cols[k].row_count = 0;
        for (U32 a = 0; a < plan.num_aggs; ++a) out.out_agg_cols[a].row_count = 0;
        return 0;
    }
    if (out.d_rep_row_ids_out) std::memcpy(out.d_rep_row_ids_out, repRows.data(), size_t(gCount) * 4u);
    for (U32 k = 0; out.out_key_cols && k < plan.num_keys; ++k) {
        int gr = tenzza_prim_gather(&input.cols[plan.keys[k].col_idx],
                                    reinterpret_cast<const int32_t *>(repRows.data()), gCount, 0,
                                    &out.out_key_cols[k], 0);
        if (gr == TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS) return capacity;
        if (gr) return primitiveStatus(gr);
    }

    std::vector<std::vector<U32>> groupRows(gCount);
    for (U32 r = 0; r < rows; ++r) {
        if (rowGroup[r] < gCount) groupRows[rowGroup[r]].push_back(r);
    }

    size_t validBytes = ((gCount + 63ull) / 64ull) * 8ull;
    for (U32 a = 0; a < plan.num_aggs; ++a) {
        const auto &spec = plan.aggs[a];
        Column &dst = out.out_agg_cols[a];
        if (dst.storage_kind) return invalid;
        if (dst.d_valid_bits) std::memset(dst.d_valid_bits, 0, validBytes);
        const Column empty{};
        const Column &src = spec.agg_op == TENZZA_AGG_OP_COUNT_STAR ? empty : input.cols[spec.value_col_idx];
        const bool isText = (spec.agg_op != TENZZA_AGG_OP_COUNT_STAR && src.dtype == TENZZA_DTYPE_VARCHAR);

        if (isText && (spec.agg_op == TENZZA_AGG_OP_MIN || spec.agg_op == TENZZA_AGG_OP_MAX ||
                       spec.agg_op == TENZZA_AGG_OP_FIRST || spec.agg_op == TENZZA_AGG_OP_LAST ||
                       spec.agg_op == TENZZA_AGG_OP_ANY_VALUE)) {
            std::vector<int32_t> winners(gCount, -1);
            for (U32 g = 0; g < gCount; ++g) {
                int32_t best = -1;
                std::string_view bestSv;
                for (U32 r : groupRows[g]) {
                    if (spec.has_filter_mask && !aggHostBit(spec.d_filter_bitmask_or_null, r)) continue;
                    bool v = false;
                    auto sv = loadStr(src, r, v);
                    if (!v) continue;
                    if (best < 0) { best = int32_t(r); bestSv = sv; }
                    else if (spec.agg_op == TENZZA_AGG_OP_MIN) { if (sv < bestSv) { best = int32_t(r); bestSv = sv; } }
                    else if (spec.agg_op == TENZZA_AGG_OP_MAX) { if (sv > bestSv) { best = int32_t(r); bestSv = sv; } }
                    else if (spec.agg_op == TENZZA_AGG_OP_LAST) { best = int32_t(r); bestSv = sv; }
                }
                if (best < 0 && !dst.d_valid_bits) return invalid;
                winners[g] = best;
            }
            int gr = tenzza_prim_gather(&src, winners.data(), gCount, 1, &dst, 0);
            if (gr == TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS) return capacity;
            if (gr) return primitiveStatus(gr);
            continue;
        }
        if (!dst.d_data) return invalid;
        Buffer avgSlot;
        if (spec.agg_op == TENZZA_AGG_OP_AVG || spec.agg_op == TENZZA_AGG_OP_AVG_CHECKED_I128) {
            if (!avgSlot.allocate(16ull * gCount, out.peak_scratch_bytes)) return allocation;
        }
        const bool fp = (src.dtype == TENZZA_DTYPE_F32 || src.dtype == TENZZA_DTYPE_F64);
        const bool isSigned = (src.dtype >= TENZZA_DTYPE_I8 && src.dtype <= TENZZA_DTYPE_I64);
        bool anyNull = false;
        for (U32 g = 0; g < gCount; ++g) {
            uint64_t cnt = 0;
            __int128 isum = 0;
            double dsum = 0.0;
            uint64_t extU = 0;
            int64_t extI = 0;
            uint64_t extOrd = 0;
            uint64_t bitAcc = (spec.agg_op == TENZZA_AGG_OP_BIT_AND) ? ~0ull : (spec.agg_op == TENZZA_AGG_OP_BOOL_AND ? 1ull : 0ull);
            if (spec.agg_op == TENZZA_AGG_OP_COUNT_DISTINCT) {
                if (isText) {
                    if (src.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT && src.dict_is_canonical) {
                        std::unordered_set<U32> seen;
                        for (U32 r : groupRows[g]) {
                            if (spec.has_filter_mask && !aggHostBit(spec.d_filter_bitmask_or_null, r)) continue;
                            if (!aggHostBit(src.d_valid_bits, r)) continue;
                            U32 c = src.d_dict_codes[r];
                            if (c != 0xffffffffu) seen.insert(c);
                        }
                        cnt = seen.size();
                    } else {
                        std::unordered_set<std::string_view> seen;
                        for (U32 r : groupRows[g]) {
                            if (spec.has_filter_mask && !aggHostBit(spec.d_filter_bitmask_or_null, r)) continue;
                            bool v = false;
                            auto sv = loadStr(src, r, v);
                            if (v) seen.insert(sv);
                        }
                        cnt = seen.size();
                    }
                } else {
                    std::unordered_set<uint64_t> seen;
                    for (U32 r : groupRows[g]) {
                        if (spec.has_filter_mask && !aggHostBit(spec.d_filter_bitmask_or_null, r)) continue;
                        if (!aggHostBit(src.d_valid_bits, r)) continue;
                        uint64_t kv = loadNum64(src, r);
                        if (fp) kv = f64Ord(kv);
                        seen.insert(kv);
                    }
                    cnt = seen.size();
                }
                std::memcpy(static_cast<uint8_t *>(dst.d_data) + size_t(g) * 8u, &cnt, 8u);
                if (dst.d_valid_bits) dst.d_valid_bits[g >> 6u] |= (1ull << (g & 63u));
                continue;
            }
            for (U32 r : groupRows[g]) {
                if (spec.has_filter_mask && !aggHostBit(spec.d_filter_bitmask_or_null, r)) continue;
                if (spec.agg_op == TENZZA_AGG_OP_COUNT_STAR) { ++cnt; continue; }
                if (!aggHostBit(src.d_valid_bits, r)) continue;
                if (isText && src.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT && src.d_dict_codes[r] == 0xffffffffu) continue;
                if (spec.agg_op == TENZZA_AGG_OP_COUNT) { ++cnt; continue; }
                uint64_t v = loadNum64(src, r);
                if (spec.agg_op == TENZZA_AGG_OP_SUM_I128 || spec.agg_op == TENZZA_AGG_OP_SUM_CHECKED_I128 ||
                    spec.agg_op == TENZZA_AGG_OP_AVG || spec.agg_op == TENZZA_AGG_OP_AVG_CHECKED_I128 ||
                    spec.agg_op == TENZZA_AGG_OP_SUM_F64) {
                    if (fp) { double dv; std::memcpy(&dv, &v, 8); dsum += dv; }
                    else if (isSigned) isum += static_cast<__int128>(int64_t(v));
                    else isum += static_cast<__int128>(v);
                } else if (spec.agg_op == TENZZA_AGG_OP_MIN || spec.agg_op == TENZZA_AGG_OP_MAX) {
                    if (fp) {
                        uint64_t o = f64Ord(v);
                        if (!cnt || (spec.agg_op == TENZZA_AGG_OP_MIN ? o < extOrd : o > extOrd)) { extOrd = o; extU = v; }
                    } else if (isSigned) {
                        int64_t iv = int64_t(v);
                        if (!cnt || (spec.agg_op == TENZZA_AGG_OP_MIN ? iv < extI : iv > extI)) { extI = iv; extU = v; }
                    } else {
                        if (!cnt || (spec.agg_op == TENZZA_AGG_OP_MIN ? v < extU : v > extU)) extU = v;
                    }
                } else if (spec.agg_op == TENZZA_AGG_OP_FIRST || spec.agg_op == TENZZA_AGG_OP_ANY_VALUE) {
                    if (!cnt) extU = v;
                } else if (spec.agg_op == TENZZA_AGG_OP_LAST) {
                    extU = v;
                } else if (spec.agg_op == TENZZA_AGG_OP_BOOL_AND) {
                    bitAcc = bitAcc && (v != 0);
                } else if (spec.agg_op == TENZZA_AGG_OP_BOOL_OR) {
                    bitAcc = bitAcc || (v != 0);
                } else if (spec.agg_op == TENZZA_AGG_OP_BIT_AND) {
                    bitAcc &= v;
                } else if (spec.agg_op == TENZZA_AGG_OP_BIT_OR) {
                    bitAcc |= v;
                } else if (spec.agg_op == TENZZA_AGG_OP_BIT_XOR) {
                    bitAcc ^= v;
                }
                ++cnt;
            }
            bool ok = (cnt > 0) || spec.agg_op <= TENZZA_AGG_OP_COUNT;
            auto *dp = static_cast<uint8_t *>(dst.d_data);
            if (!ok) {
                anyNull = true;
                if (!dst.d_valid_bits) return invalid;
            } else {
                if (dst.d_valid_bits) dst.d_valid_bits[g >> 6u] |= (1ull << (g & 63u));
            }
            if (spec.agg_op <= TENZZA_AGG_OP_COUNT) {
                std::memcpy(dp + size_t(g) * 8u, &cnt, 8u);
            } else if (spec.agg_op == TENZZA_AGG_OP_SUM_I128 || spec.agg_op == TENZZA_AGG_OP_SUM_CHECKED_I128) {
                TenzzaI128 out128{uint64_t(static_cast<unsigned __int128>(isum)), int64_t(isum >> 64)};
                std::memcpy(dp + size_t(g) * 16u, &out128, 16u);
            } else if (spec.agg_op == TENZZA_AGG_OP_SUM_F64) {
                std::memcpy(dp + size_t(g) * 8u, &dsum, 8u);
            } else if (spec.agg_op == TENZZA_AGG_OP_AVG || spec.agg_op == TENZZA_AGG_OP_AVG_CHECKED_I128) {
                double sVal = fp ? dsum : static_cast<double>(isum);
                double avg = cnt ? (sVal / double(cnt)) : 0.0;
                std::memcpy(dp + size_t(g) * 8u, &avg, 8u);
                if (avgSlot.ptr) {
                    auto *st16 = static_cast<uint64_t *>(avgSlot.ptr) + size_t(g) * 2u;
                    std::memcpy(&st16[0], &sVal, 8u);
                    st16[1] = cnt;
                }
            } else {
                uint64_t wv = (spec.agg_op >= TENZZA_AGG_OP_BOOL_AND && spec.agg_op <= TENZZA_AGG_OP_BIT_XOR) ? bitAcc : extU;
                switch (dst.dtype) {
                    case TENZZA_DTYPE_I8: case TENZZA_DTYPE_U8: case TENZZA_DTYPE_BOOL: dp[g] = uint8_t(wv); break;
                    case TENZZA_DTYPE_I16: case TENZZA_DTYPE_U16: { uint16_t t = uint16_t(wv); std::memcpy(dp + size_t(g)*2, &t, 2); break; }
                    case TENZZA_DTYPE_I32: case TENZZA_DTYPE_U32: { uint32_t t = uint32_t(wv); std::memcpy(dp + size_t(g)*4, &t, 4); break; }
                    case TENZZA_DTYPE_F32: { double dv; std::memcpy(&dv, &wv, 8); float fv = float(dv); std::memcpy(dp + size_t(g)*4, &fv, 4); break; }
                    default: std::memcpy(dp + size_t(g)*8, &wv, 8); break;
                }
            }
        }
        if (avgSlot.ptr) avgSlot.ptr = m8::exchangeAverage(dst.d_data, avgSlot.ptr);
        dst.row_count = gCount;
        dst.has_nulls = anyNull ? 1u : 0u;
    }
    return 0;
}

int evaluate(const TenzzaTableDesc &input, const TenzzaAggPlanDesc &plan, TenzzaAggResultDesc &out) {
    int status = validate(input, plan, out);
    if (status) return status;
    out.out_num_groups = out.peak_scratch_bytes = 0;
    out.spill_triggered = out.partitions_processed = 0;
    if (plan.has_limit) return bounded(input, plan, out);
    {
        int smallRc = tryUmaSmallAgg(input, plan, out);
        if (smallRc <= 0) return smallRc;
    }
    if (plan.num_keys) {
        int fastRc = tryFastSmemGrouped(input, plan, out);
        if (fastRc <= 0) return fastRc;
        fastRc = tryFastHighCardGrouped(input, plan, out);
        if (fastRc <= 0) return fastRc;
    }
    Groups groups;
    status = groups.build(input, plan, out);
    if (status) return status;
    if (!groups.count) {
        for (U32 index = 0; index < plan.num_keys && out.out_key_cols; ++index) out.out_key_cols[index].row_count = 0;
        for (U32 index = 0; index < plan.num_aggs; ++index) out.out_agg_cols[index].row_count = 0;
        return 0;
    }
    U32 rows = U32(input.row_count);
    U32 a0Blocks = !plan.num_keys && rows > 256 ? std::min<U32>(512u, (rows + 1023u) / 1024u) : 0u;
    Buffer errors, partials;
    if (!errors.allocate(8, out.peak_scratch_bytes) ||
        !partials.allocate(a0Blocks * 24ull, out.peak_scratch_bytes)) return allocation;
    std::memset(errors.ptr, 0, 8);
    Buffer avgSlots[TENZZA_AGG_MAX_AGGS];
    Buffer rowGroupBuf;
    bool hasAnyDistinct = false;
    for (U32 index = 0; index < plan.num_aggs; ++index) {
        const auto &spec = plan.aggs[index];
        Column &dst = out.out_agg_cols[index];
        if (dst.storage_kind || (dst.dtype != TENZZA_DTYPE_VARCHAR && !dst.d_data)) return invalid;
        if (dst.d_valid_bits) std::memset(dst.d_valid_bits, 0, ((groups.count + 63ull) / 64) * 8);
        if (spec.agg_op == TENZZA_AGG_OP_AVG || spec.agg_op == TENZZA_AGG_OP_AVG_CHECKED_I128) {
            if (!avgSlots[index].allocate(16ull * groups.count, out.peak_scratch_bytes)) return allocation;
        }
        if (spec.agg_op == TENZZA_AGG_OP_COUNT_DISTINCT) hasAnyDistinct = true;
    }
    if (hasAnyDistinct && plan.num_keys && rows > 0u) {
        if (!rowGroupBuf.allocate(size_t(rows) * 4ull, out.peak_scratch_bytes)) return allocation;
        if (m8::hasPendingWork() && !m8::flush()) return launch;
        std::memset(rowGroupBuf.ptr, 0xff, size_t(rows) * 4ull);
        U32 w = std::bit_ceil(std::clamp(rows / std::max<U32>(1u, groups.count), 1u, 256u));
        AggArgs fargs{rows, groups.count, 0, 0, 0, 0, 0, w};
        if (!m8::dispatch("agg_fill_row_groups", size_t(groups.count) * w,
            {groups.indices.ptr, groups.ranges.ptr, rowGroupBuf.ptr}, &fargs, sizeof(fargs))) return launch;
    }
    struct DistinctHtArgs { U32 rows, groups, htSlots, flags, dtype, isVarchar, isDict, pad; };
    for (U32 index = 0; index < plan.num_aggs; ++index) {
        const auto &spec = plan.aggs[index];
        Column &dst = out.out_agg_cols[index];
        const Column empty{};
        const Column &src = spec.agg_op == TENZZA_AGG_OP_COUNT_STAR ? empty : input.cols[spec.value_col_idx];
        const bool isText = (spec.agg_op != TENZZA_AGG_OP_COUNT_STAR && src.dtype == TENZZA_DTYPE_VARCHAR);
        U32 flags = (src.d_valid_bits ? 1u : 0u) | (spec.has_filter_mask ? 2u : 0u) |
                    (plan.d_global_filter_bitmask_or_null ? 4u : 0u) | (plan.num_keys ? 8u : 0u) |
                    (dst.d_valid_bits ? 64u : 0u);
        U32 workers = std::bit_ceil(std::clamp(rows / std::max<U32>(1u, groups.count), 1u, 256u));
        AggArgs args{rows, groups.count, 0, flags, U32(src.dtype), U32(spec.agg_op), U32(dst.dtype), workers};
        if (spec.agg_op == TENZZA_AGG_OP_COUNT_DISTINCT) {
            const bool isDict = isText && src.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT && src.d_dict_codes != nullptr;
            const bool isCanonDict = isDict && src.dict_is_canonical;
            uint64_t cap64 = std::bit_ceil(std::clamp<uint64_t>(uint64_t(rows) * 2ull, 4096ull, 1ull << 24));
            if (rows > (1u << 22)) cap64 = std::min<uint64_t>(cap64, 1ull << 23);
            Buffer gCounts, ovf;
            if (!gCounts.allocate(size_t(groups.count) * 4ull, out.peak_scratch_bytes) ||
                !ovf.allocate(4u, out.peak_scratch_bytes)) return allocation;
            bool ok = false;
            for (int attempt = 0; attempt < 3; ++attempt) {
                Buffer ht;
                if (!ht.allocate(size_t(cap64) * 4ull, out.peak_scratch_bytes)) return allocation;
                DistinctHtArgs dargs{rows, groups.count, U32(cap64), flags, U32(src.dtype),
                                     U32(isText), U32(isCanonDict), 0u};
                {
                    m8::BatchScope batch;
                    if (!m8::fillZero(ht.ptr, size_t(cap64) * 4ull) ||
                        !m8::fillZero(gCounts.ptr, size_t(groups.count) * 4ull) ||
                        !m8::fillZero(ovf.ptr, 4u)) return launch;
                    if (rows && !m8::dispatch("agg_distinct_ht", rows,
                        {src.d_data ? src.d_data : src.d_offs, src.d_offs, src.d_lens,
                         isDict ? src.d_dict_codes : nullptr, src.d_valid_bits,
                         spec.has_filter_mask ? spec.d_filter_bitmask_or_null : nullptr,
                         plan.d_global_filter_bitmask_or_null, rowGroupBuf.ptr,
                         ht.ptr, gCounts.ptr, ovf.ptr}, &dargs, sizeof(dargs))) return launch;
                }
                if (*ovf.words() == 0u) { ok = true; break; }
                uint64_t nextCap = std::bit_ceil(std::max<uint64_t>(cap64 * 2ull, uint64_t(rows) * 2ull));
                if (nextCap <= cap64 || nextCap > (1ull << 26)) break;
                cap64 = nextCap;
            }
            if (!ok) return launch;
            auto *out64 = static_cast<uint64_t *>(dst.d_data);
            for (U32 g = 0; g < groups.count; ++g) {
                out64[g] = gCounts.words()[g];
                if (dst.d_valid_bits) dst.d_valid_bits[g >> 6u] |= (1ull << (g & 63u));
            }
            dst.row_count = groups.count;
            dst.has_nulls = 0;
            continue;
        }
        if (isText && (spec.agg_op == TENZZA_AGG_OP_MIN || spec.agg_op == TENZZA_AGG_OP_MAX ||
                       spec.agg_op == TENZZA_AGG_OP_FIRST || spec.agg_op == TENZZA_AGG_OP_LAST ||
                       spec.agg_op == TENZZA_AGG_OP_ANY_VALUE)) {
            const bool isDict = src.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT && src.d_dict_codes != nullptr;
            Buffer winners;
            if (!winners.allocate(size_t(groups.count) * 4ull, out.peak_scratch_bytes)) return allocation;
            size_t threads = size_t(groups.count) * workers;
            if (!m8::dispatch("agg_varchar_win", (threads + 255) / 256 * 256,
                {src.d_data ? src.d_data : src.d_offs, src.d_offs, src.d_lens,
                 isDict ? src.d_dict_codes : nullptr, src.d_valid_bits,
                 spec.has_filter_mask ? spec.d_filter_bitmask_or_null : nullptr,
                 plan.d_global_filter_bitmask_or_null, groups.indices.ptr, groups.ranges.ptr,
                 winners.ptr}, &args, sizeof(args))) return launch;
            if (!m8::flush()) return launch;
            if (!dst.d_valid_bits) {
                const auto *wp = static_cast<const int32_t *>(winners.ptr);
                for (U32 g = 0; g < groups.count; ++g) if (wp[g] < 0) return invalid;
            }
            out.out_num_groups = groups.count;
            int gr = tenzza_prim_gather(&src, static_cast<const int32_t *>(winners.ptr), groups.count, 1, &dst, 0);
            if (gr == TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS) return capacity;
            if (gr) return primitiveStatus(gr);
            continue;
        }
        {
            m8::BatchScope batch;
            if (spec.agg_op == TENZZA_AGG_OP_FIRST || spec.agg_op == TENZZA_AGG_OP_LAST ||
                spec.agg_op == TENZZA_AGG_OP_ANY_VALUE) {
                if (!m8::dispatch("agg_pick", groups.count,
                    {src.d_data, src.d_valid_bits, spec.has_filter_mask ? spec.d_filter_bitmask_or_null : nullptr,
                     plan.d_global_filter_bitmask_or_null, groups.indices.ptr, groups.ranges.ptr,
                     dst.d_data, dst.d_valid_bits, errors.ptr}, &args, sizeof(args))) return launch;
                dst.row_count = groups.count;
                dst.has_nulls = dst.d_valid_bits != nullptr;
                continue;
            }
            if (a0Blocks) {
                if (!m8::dispatchGroups("agg_reduce_a0_part", a0Blocks, 256,
                    {src.d_data, src.d_valid_bits, spec.has_filter_mask ? spec.d_filter_bitmask_or_null : nullptr,
                     plan.d_global_filter_bitmask_or_null, partials.ptr}, &args, sizeof(args))) return launch;
                args.flags = flags | 32u;
                args.groups = 1;
                args.rows = a0Blocks;
                args.workers = 256;
            }
            size_t threads = size_t(args.groups) * args.workers;
            if (!m8::dispatch("agg_reduce", (threads + 255) / 256 * 256,
                {src.d_data, src.d_valid_bits, spec.has_filter_mask ? spec.d_filter_bitmask_or_null : nullptr,
                 plan.d_global_filter_bitmask_or_null, groups.indices.ptr, groups.ranges.ptr, partials.ptr,
                 dst.d_data, dst.d_valid_bits, errors.ptr, avgSlots[index].ptr}, &args, sizeof(args))) return launch;
        }
    }
    if (errors.words()[0]) return TENZZA_AGG_ERR_OVERFLOW;
    if (errors.words()[1]) return invalid;
    for (U32 index = 0; index < plan.num_aggs; ++index) {
        const auto &spec = plan.aggs[index];
        Column &dst = out.out_agg_cols[index];
        if (avgSlots[index].ptr) avgSlots[index].ptr = m8::exchangeAverage(dst.d_data, avgSlots[index].ptr);
        dst.row_count = groups.count;
        dst.has_nulls = spec.agg_op > TENZZA_AGG_OP_COUNT && bitmaskHasAnyNull(dst.d_valid_bits, groups.count);
    }
    out.out_num_groups = groups.count;
    return 0;
}
}

extern "C" uint32_t tenzza_agg_abi_version(void) { return TENZZA_AGG_ABI_VERSION; }

namespace {
struct FixedColumn {
    Buffer data, bits;
    Column view{};
    uint64_t bytes = 0;
    bool pinned = false;
    uint64_t lastUsed = 0;
};
using FixedKey = std::tuple<uint64_t, uint64_t, U32>;
struct FixedStore {
    std::mutex mutex;
    uint64_t lruClock = 0;
    std::map<FixedKey, std::shared_ptr<FixedColumn>> columns;
};

FixedStore &fixedStore() {
    static FixedStore store;
    return store;
}

int uploadFixed(TenzzaColKey key, const void *data, int32_t width, const uint8_t *valid,
                uint64_t rows, int32_t hasNull) try {
    if (rows != key.row_count || rows > INT32_MAX || (rows && (!data || (hasNull && !valid))) ||
        (width != 1 && width != 2 && width != 4 && width != 8)) return invalid;
    auto column = std::make_shared<FixedColumn>();
    size_t maskBytes = hasNull ? (rows + 63) / 64 * 8 : 0;
    if (rows * width) {
        if (m8::allocStore(rows * width, &column->data.ptr) || !column->data.ptr) return allocation;
        column->bytes += rows * width;
    }
    if (maskBytes) {
        if (m8::allocStore(maskBytes, &column->bits.ptr) || !column->bits.ptr) return allocation;
        column->bytes += maskBytes;
    }
    if (rows) std::memcpy(column->data.ptr, data, rows * width);
    auto &view = column->view;
    view.d_data = column->data.ptr;
    view.row_count = rows;
    view.dtype = width == 1 ? TENZZA_DTYPE_I8 : width == 2 ? TENZZA_DTYPE_I16 :
                 width == 4 ? TENZZA_DTYPE_I32 : TENZZA_DTYPE_I64;
    if (maskBytes) {
        view.has_nulls = 1;
        view.d_valid_bits = static_cast<uint64_t *>(column->bits.ptr);
        std::memset(column->bits.ptr, 0, maskBytes);
        for (size_t row = 0; row < rows; ++row)
            if (valid[row]) view.d_valid_bits[row >> 6] |= uint64_t(1) << (row & 63);
    }
    auto &store = fixedStore();
    std::lock_guard lock(store.mutex);
    column->lastUsed = ++store.lruClock;
    store.columns[{key.table_hash, rows, key.col_idx}] = std::move(column);
    return 0;
} catch (...) { return allocation; }

struct ResidentArgs {
    int64_t literal;
    U32 rows, dtype, flags, kind, transform, pad;
};
struct ResidentState { TenzzaI128 value; U32 count, overflow; };
static_assert(sizeof(ResidentArgs) == 32 && sizeof(ResidentState) == 24);
}

namespace m8 {
std::shared_ptr<void> pinFixed(TenzzaColumnView &view) {
    auto &store = fixedStore();
    std::lock_guard lock(store.mutex);
    auto it = store.columns.find({view.store_table_hash, view.store_table_rows, view.store_col_idx});
    if (it == store.columns.end()) return {};
    it->second->lastUsed = ++store.lruClock;
    auto type = view.dtype;
    view = it->second->view;
    view.dtype = type;
    return it->second;
}

const TenzzaColumnStoreAPI *residentStore() {
    static const auto api = [] {
        TenzzaColumnStoreAPI result{};
        result.upload_fixed = uploadFixed;
        result.upload_varchar_flat = m8::uploadVarcharFlat;
        result.upload_varchar_comp = [](TenzzaColKey, const TenzzaVarcharCompUpload *) -> int {
            return unsupported;
        };
        result.has_col = [](TenzzaColKey key) -> int32_t {
            {
                auto &store = fixedStore();
                std::lock_guard lock(store.mutex);
                if (store.columns.contains({key.table_hash, key.row_count, key.col_idx})) return TENZZA_COL_FIXED;
            }
            return m8::varcharHasCol(key);
        };
        result.clear_all = [] {
            {
                auto &store = fixedStore();
                std::lock_guard lock(store.mutex);
                store.columns.clear();
            }
            m8::varcharClearAll();
        };
        result.resident_bytes = [] {
            uint64_t bytes = 0;
            {
                auto &store = fixedStore();
                std::lock_guard lock(store.mutex);
                for (const auto &entry : store.columns) bytes += entry.second->bytes;
            }
            return bytes + m8::varcharResidentBytes();
        };
        result.dict_builder_create = m8::dictBuilderCreate;
        result.dict_builder_push_dict_seg = m8::dictBuilderPushDictSeg;
        result.dict_builder_push_fsst_seg = m8::dictBuilderPushFsstSeg;
        result.dict_builder_push_flat_rows = m8::dictBuilderPushFlatRows;
        result.dict_builder_mark_nulls = m8::dictBuilderMarkNulls;
        result.dict_builder_finish = m8::dictBuilderFinish;
        result.dict_builder_destroy = m8::dictBuilderDestroy;
        result.invalidate_table = [](uint64_t hash, uint64_t *freed) {
            uint64_t bytes = 0;
            {
                auto &store = fixedStore();
                std::lock_guard lock(store.mutex);
                std::erase_if(store.columns, [&](const auto &entry) {
                    if (std::get<0>(entry.first) != hash) return false;
                    bytes += entry.second->bytes;
                    return true;
                });
            }
            bytes += m8::varcharInvalidateTable(hash);
            if (freed) *freed = bytes;
            return 0;
        };
        m8::registerStoreEvictor(+[](uint64_t need) -> uint64_t {
            uint64_t freed = 0;
            std::vector<std::shared_ptr<FixedColumn>> evictedFixed;
            {
                auto &store = fixedStore();
                std::lock_guard lock(store.mutex);
                std::vector<std::pair<uint64_t, FixedKey>> cands;
                for (const auto &entry : store.columns) {
                    if (!entry.second->pinned && entry.second.use_count() == 1) {
                        cands.emplace_back(entry.second->lastUsed, entry.first);
                    }
                }
                std::sort(cands.begin(), cands.end(),
                          [](const auto &a, const auto &b) { return a.first < b.first; });
                for (const auto &c : cands) {
                    auto it = store.columns.find(c.second);
                    if (it == store.columns.end() || it->second->pinned || it->second.use_count() != 1) continue;
                    freed += it->second->bytes;
                    evictedFixed.push_back(std::move(it->second));
                    store.columns.erase(it);
                    if (freed >= need) break;
                }
            }
            evictedFixed.clear();
            if (freed < need) freed += m8::varcharEvictUnpinned(need - freed);
            return freed;
        });
        result.evict_to_free = [](uint64_t targetBytes, uint64_t *freed) -> int32_t {
            uint64_t f = 0;
            if (targetBytes) {
                std::vector<std::shared_ptr<FixedColumn>> evictedFixed;
                {
                    auto &store = fixedStore();
                    std::lock_guard lock(store.mutex);
                    std::vector<std::pair<uint64_t, FixedKey>> cands;
                    for (const auto &entry : store.columns) {
                        if (!entry.second->pinned && entry.second.use_count() == 1) {
                            cands.emplace_back(entry.second->lastUsed, entry.first);
                        }
                    }
                    std::sort(cands.begin(), cands.end(),
                              [](const auto &a, const auto &b) { return a.first < b.first; });
                    for (const auto &c : cands) {
                        auto it = store.columns.find(c.second);
                        if (it == store.columns.end() || it->second->pinned || it->second.use_count() != 1) continue;
                        f += it->second->bytes;
                        evictedFixed.push_back(std::move(it->second));
                        store.columns.erase(it);
                        if (f >= targetBytes) break;
                    }
                }
                evictedFixed.clear();
                if (f < targetBytes) f += m8::varcharEvictUnpinned(targetBytes - f);
            }
            if (freed) *freed = f;
            return 0;
        };
        result.set_table_pinned = [](uint64_t hash, const uint32_t *colIds, uint32_t numCols,
                                     int32_t pinned, uint64_t *pinnedOut) {
            uint64_t bytes = 0;
            {
                auto &store = fixedStore();
                std::lock_guard lock(store.mutex);
                for (auto &entry : store.columns) {
                    if (std::get<0>(entry.first) != hash) continue;
                    if (numCols && colIds) {
                        bool match = false;
                        for (uint32_t i = 0; i < numCols; ++i)
                            if (colIds[i] == std::get<2>(entry.first)) { match = true; break; }
                        if (!match) continue;
                    }
                    entry.second->pinned = (pinned != 0);
                    if (pinned) bytes += entry.second->bytes;
                }
            }
            bytes += m8::varcharSetTablePinned(hash, colIds, numCols, pinned);
            if (pinnedOut) *pinnedOut = bytes;
            return 0;
        };
        result.pinned_bytes = []() -> uint64_t {
            uint64_t bytes = 0;
            {
                auto &store = fixedStore();
                std::lock_guard lock(store.mutex);
                for (const auto &entry : store.columns) {
                    if (entry.second->pinned) bytes += entry.second->bytes;
                }
            }
            return bytes + m8::varcharPinnedBytes();
        };
        result.get_storage_stats = [](TenzzaStorageStats *out) {
            if (!out) return invalid;
            *out = {};
            {
                auto &store = fixedStore();
                std::lock_guard lock(store.mutex);
                for (const auto &entry : store.columns) out->resident_bytes += entry.second->bytes;
            }
            out->resident_bytes += m8::varcharResidentBytes();
            out->last_col_layout = TENZZA_COL_FIXED;
            return 0;
        };
        result.warmup_runtime = []() -> int { return tenzza_warmup_runtime(); };
        return result;
    }();
    return &api;
}
}

extern "C" int32_t tenzza_agg_res_fixed_multi(
    uint64_t hash, uint64_t rows, const TenzzaResAggFilter *filters, int32_t nf,
    const TenzzaResAggKey *keys, int32_t nk, const TenzzaResAggSpec *aggs, int32_t na,
    int64_t *outKeys, uint8_t *nulls, uint64_t *lo, int64_t *hi, int64_t *counts,
    int32_t stride, int32_t *numGroups) try {
    if (!numGroups || rows > INT32_MAX || stride < 0 || nf < 0 || nf > TENZZA_RES_MULTI_AGG_MAX_FILTERS ||
        nk < 0 || nk > TENZZA_RES_MULTI_AGG_MAX_KEYS || na < 0 || na > TENZZA_RES_MULTI_AGG_MAX_AGGS ||
        (!nk && !na) || (nf && !filters) || (nk && (!keys || !outKeys || !nulls)) ||
        (na && (!aggs || !lo || !counts))) return invalid;
    *numGroups = 0;
    std::shared_ptr<FixedColumn> predicates[8], dimensions[2], measures[8];
    {
        auto &store = fixedStore();
        std::lock_guard lock(store.mutex);
        auto find = [&](U32 index) -> std::shared_ptr<FixedColumn> {
            auto entry = store.columns.find({hash, rows, index});
            return entry == store.columns.end() ? nullptr : entry->second;
        };
        for (int idx = 0; idx < nf; ++idx) {
            predicates[idx] = find(filters[idx].col_id);
            if (!predicates[idx] || U32(filters[idx].pred_op) > 7) return invalid;
        }
        for (int idx = 0; idx < nk; ++idx) {
            dimensions[idx] = find(keys[idx].col_id);
            if (!dimensions[idx] || U32(keys[idx].transform) > 11) return invalid;
        }
        for (int idx = 0; idx < na; ++idx) {
            const auto &spec = aggs[idx];
            if (spec.kind == TENZZA_MA_AGG_COUNT_STAR) continue;
            measures[idx] = find(spec.col_id);
            if (!measures[idx] || U32(spec.kind) > 7 ||
                (spec.kind == TENZZA_MA_AGG_SUM_COND_COUNT && U32(spec.aux_op) > 7) ||
                ((spec.kind == TENZZA_MA_AGG_MIN_I64 || spec.kind == TENZZA_MA_AGG_MAX_I64) &&
                 U32(spec.aux_op) > 11)) return invalid;
        }
    }
    TenzzaAggResultDesc result{};
    result.capacity_groups = stride;
    auto &scratch = result.peak_scratch_bytes;
    Buffer mask, keyData[2], states, owners;
    if (nf && rows) {
        size_t bytes = (rows + 63) / 64 * 8;
        if (!mask.allocate(bytes, scratch)) return allocation;
        std::memset(mask.ptr, 0xff, bytes);
        for (int idx = 0; idx < nf; ++idx) {
            const auto &src = predicates[idx]->view;
            ResidentArgs args{filters[idx].val, U32(rows), U32(src.dtype), U32(src.d_valid_bits != nullptr),
                              U32(filters[idx].pred_op), 0, 0};
            if (!m8::dispatch("agg_res_filter", (rows + 31) / 32,
                              {src.d_data, src.d_valid_bits, mask.ptr}, &args, sizeof(args))) return launch;
        }
    }
    Column columns[2]{};
    TenzzaAggKeySpec keySpecs[2]{};
    for (int idx = 0; idx < nk; ++idx) {
        const auto &src = dimensions[idx]->view;
        ResidentArgs args{keys[idx].cmp_val, U32(rows), U32(src.dtype), U32(src.d_valid_bits != nullptr),
                          0, U32(keys[idx].transform), 0};
        if (!keyData[idx].allocate(rows * 8, scratch)) return allocation;
        if (rows && !m8::dispatch("agg_res_key", rows, {src.d_data, src.d_valid_bits, keyData[idx].ptr},
                                  &args, sizeof(args))) return launch;
        columns[idx] = src;
        columns[idx].dtype = TENZZA_DTYPE_I64;
        columns[idx].d_data = keyData[idx].ptr;
        keySpecs[idx].col_idx = idx;
    }
    TenzzaTableDesc input{U32(nk), 0, rows, columns};
    TenzzaAggPlanDesc plan{};
    plan.num_keys = nk;
    plan.keys = keySpecs;
    plan.d_global_filter_bitmask_or_null = static_cast<const uint64_t *>(mask.ptr);
    Groups groups;
    int status = groups.build(input, plan, result);
    if (status == capacity) return -2;
    if (status || !groups.count) return status;
    for (int idx = 0; idx < nk; ++idx) {
        const auto *bits = columns[idx].d_valid_bits;
        for (U32 group = 0; group < groups.count; ++group) {
            U32 row = groups.representatives.words()[group];
            size_t dest = size_t(idx) * stride + group;
            outKeys[dest] = static_cast<const int64_t *>(keyData[idx].ptr)[row];
            nulls[dest] = bits && !(bits[row >> 6] & (uint64_t(1) << (row & 63)));
        }
    }
    if (na && !states.allocate(groups.count * sizeof(ResidentState), scratch)) return allocation;
    for (int idx = 0; idx < na; ++idx) {
        const auto &spec = aggs[idx];
        Column src = measures[idx] ? measures[idx]->view : Column{};
        U32 flags = U32(src.d_valid_bits != nullptr) | (mask.ptr ? 4u : 0u) | (nk ? 8u : 0u);
        ResidentArgs args{spec.aux_val, U32(rows), U32(src.dtype), flags, U32(spec.kind), U32(spec.aux_op), 0};
        if (rows && spec.kind == TENZZA_MA_AGG_COUNT_DISTINCT_I64) {
            if (!owners.ptr && !owners.allocate(rows * 8, scratch)) return allocation;
            std::memset(owners.ptr, 0, rows * 8);
        }
        if (!nk && rows > 256 && spec.kind != TENZZA_MA_AGG_COUNT_DISTINCT_I64) {
            U32 blocks = std::min<U32>(512u, U32((rows + 1023) / 1024));
            Buffer partials;
            if (!partials.allocate(blocks * sizeof(ResidentState), scratch)) return allocation;
            if (!m8::dispatchGroups("agg_res_reduce_a0", blocks, 256,
                    {src.d_data, src.d_valid_bits, mask.ptr, partials.ptr}, &args, sizeof(args))) return launch;
            ResidentState acc{{0, 0}, 0, 0};
            const auto *parts = static_cast<const ResidentState *>(partials.ptr);
            for (U32 b = 0; b < blocks; ++b) {
                const auto &r = parts[b];
                if (!r.count) continue;
                if (!acc.count) {
                    acc = r;
                } else if (spec.kind == TENZZA_MA_AGG_MIN_I64 || spec.kind == TENZZA_MA_AGG_MAX_I64) {
                    int64_t a = int64_t(acc.value.lo), bv = int64_t(r.value.lo);
                    if (spec.kind == TENZZA_MA_AGG_MIN_I64 ? bv < a : bv > a) acc.value = r.value;
                    acc.count += r.count;
                } else {
                    uint64_t prev = acc.value.lo;
                    acc.value.lo += r.value.lo;
                    acc.value.hi += r.value.hi + int64_t(acc.value.lo < prev);
                    acc.count += r.count;
                }
            }
            if (spec.kind <= TENZZA_MA_AGG_COUNT_NONNULL) { acc.value.lo = acc.count; acc.value.hi = 0; }
            size_t dest = size_t(idx) * stride;
            lo[dest] = acc.value.lo;
            if (hi) hi[dest] = acc.value.hi;
            counts[dest] = acc.count;
        } else {
            if (!m8::dispatch("agg_res_reduce", groups.count, {src.d_data, src.d_valid_bits, mask.ptr,
                              groups.indices.ptr, groups.ranges.ptr, owners.ptr, states.ptr}, &args, sizeof(args))) return launch;
            for (U32 group = 0; group < groups.count; ++group) {
                const auto &state = static_cast<const ResidentState *>(states.ptr)[group];
                size_t dest = size_t(idx) * stride + group;
                lo[dest] = state.value.lo;
                if (hi) hi[dest] = state.value.hi;
                counts[dest] = state.count;
            }
        }
    }
    *numGroups = int32_t(groups.count);
    return 0;
} catch (...) { return allocation; }

extern "C" int32_t tenzza_agg_eval(const TenzzaTableDesc *input, const TenzzaAggPlanDesc *plan,
                                   TenzzaAggResultDesc *out, int32_t device) {
    if (!input || !plan || !out || device) return invalid;
    return tenzza_agg_eval_fused(input, plan, nullptr, out, device);
}

extern "C" int32_t tenzza_agg_eval_ext(const TenzzaTableDesc *input, const TenzzaAggPlanDesc *plan,
                                       const TenzzaAggExtSpec *, TenzzaAggResultDesc *out, int32_t device) {
    return tenzza_agg_eval(input, plan, out, device);
}

extern "C" int32_t tenzza_agg_eval_fused(const TenzzaTableDesc *input, const TenzzaAggPlanDesc *plan,
                                         const TenzzaAggFusedExprInput *fusion, TenzzaAggResultDesc *out, int32_t device) try {
    if (!input || !plan || !out || device || (input->num_cols && !input->cols) ||
        plan->num_keys > TENZZA_AGG_MAX_KEYS || plan->num_aggs > TENZZA_AGG_MAX_AGGS ||
        (plan->num_keys && !plan->keys) || (plan->num_aggs && !plan->aggs)) return invalid;
    if (fusion && fusion->flags) return unsupported;
    if (input->row_count > INT32_MAX) return TENZZA_AGG_ERR_OVERFLOW;
    auto work = *plan;
    auto table = *input;
    TenzzaAggKeySpec keys[TENZZA_AGG_MAX_KEYS]{};
    TenzzaAggSpec aggs[TENZZA_AGG_MAX_AGGS]{};
    std::vector<Column> columns;
    if (table.num_cols) columns.assign(table.cols, table.cols + table.num_cols);
    std::vector<std::shared_ptr<const void>> pins;
    std::deque<Buffer> matBufs;
    uint64_t matScratch = 0;
    std::vector<Column> origDictCols(columns.size());
    std::vector<bool> isCanonDictKey(columns.size(), false);
    std::vector<bool> isKeyCol(columns.size(), false);
    for (U32 k = 0; k < work.num_keys; ++k) {
        if (plan->keys[k].col_idx < isKeyCol.size() && !plan->keys[k].is_expr &&
            !(fusion && fusion->key_progs_or_null && fusion->key_progs_or_null[k]))
            isKeyCol[plan->keys[k].col_idx] = true;
    }
    for (size_t c = 0; c < columns.size(); ++c) {
        auto &col = columns[c];
        if (col.d_indexed_row_ids) {
            uint64_t n = col.row_count;
            Column flatCol{};
            flatCol.dtype = col.dtype;
            flatCol.storage_kind = TENZZA_STORAGE_FLAT;
            flatCol.row_count = n;
            const int32_t *gatherIds = nullptr;
            uint8_t gatherAllowNull = 0;
            Column gatherSrc = col;
            if (col.storage_kind == TENZZA_STORAGE_FLAT) {
                gatherIds = col.d_indexed_row_ids;
                gatherAllowNull = col.indexed_allow_null_sentinel;
                gatherSrc.d_indexed_row_ids = nullptr;
            }
            if (col.dtype == TENZZA_DTYPE_VARCHAR) {
                matBufs.emplace_back(); auto &bOffs = matBufs.back();
                matBufs.emplace_back(); auto &bLens = matBufs.back();
                matBufs.emplace_back(); auto &bValid = matBufs.back();
                if (!bOffs.allocate((n + 1) * 4ull, matScratch) ||
                    !bLens.allocate(std::max<uint64_t>(1, n) * 4ull, matScratch) ||
                    !bValid.allocate(((n + 63) / 64) * 8ull, matScratch)) return allocation;
                flatCol.d_offs = static_cast<U32 *>(bOffs.ptr);
                flatCol.d_lens = static_cast<U32 *>(bLens.ptr);
                flatCol.d_valid_bits = static_cast<uint64_t *>(bValid.ptr);
                int gr = tenzza_prim_gather(&gatherSrc, gatherIds, n, gatherAllowNull, &flatCol, 0);
                if (gr) return primitiveStatus(gr);
                if (flatCol.byte_count) {
                    matBufs.emplace_back(); auto &bData = matBufs.back();
                    if (!bData.allocate(flatCol.byte_count, matScratch)) return allocation;
                    flatCol.d_data = bData.ptr;
                    gr = tenzza_prim_gather(&gatherSrc, gatherIds, n, gatherAllowNull, &flatCol, 0);
                    if (gr) return primitiveStatus(gr);
                }
            } else {
                static constexpr U32 kElemW[] = {1,2,4,8,1,2,4,8,4,8,1,0,16};
                U32 elemW = (col.dtype >= 0 && col.dtype <= TENZZA_DTYPE_I128) ? kElemW[col.dtype] : 0;
                if (!elemW) return unsupported;
                matBufs.emplace_back(); auto &bData = matBufs.back();
                matBufs.emplace_back(); auto &bValid = matBufs.back();
                if (!bData.allocate(std::max<uint64_t>(1, n) * elemW, matScratch) ||
                    !bValid.allocate(((n + 63) / 64) * 8ull, matScratch)) return allocation;
                flatCol.d_data = bData.ptr;
                flatCol.d_valid_bits = static_cast<uint64_t *>(bValid.ptr);
                int gr = tenzza_prim_gather(&gatherSrc, gatherIds, n, gatherAllowNull, &flatCol, 0);
                if (gr) return primitiveStatus(gr);
            }
            col = flatCol;
        } else if (col.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF) {
            pins.push_back(m8::pinFixed(col));
            if (!pins.back()) return invalid;
        } else if (col.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF || col.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF) {
            auto vc = m8::pinVarchar(col);
            if (!vc) return invalid;
            m8::fillVarcharView(*vc, col);
            pins.push_back(std::move(vc));
        }
        if (col.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT && !col.d_indexed_row_ids &&
            col.dict_is_canonical && !col.d_dict_valid_bits && col.d_dict_codes && isKeyCol[c]) {
            origDictCols[c] = col;
            isCanonDictKey[c] = true;
            // Group directly by 4-byte canonical U32 dictionary codes!
            Column codeKey{};
            codeKey.dtype = TENZZA_DTYPE_U32;
            codeKey.storage_kind = TENZZA_STORAGE_FLAT;
            codeKey.row_count = col.row_count;
            codeKey.byte_count = col.row_count * 4ull;
            codeKey.d_data = const_cast<U32 *>(col.d_dict_codes);
            codeKey.d_valid_bits = col.d_valid_bits;
            codeKey.has_nulls = col.has_nulls;
            col = codeKey;
        }
    }
    table.cols = columns.data();
    table.num_cols = U32(columns.size());
    const bool disableSpec = aggSpecializationsDisabled(work, fusion);
    if (!disableSpec && !work.num_keys) {
        int jrc = m8::jitEvalFusedAggUngrouped(table, work, fusion, nullptr, 0u, *out);
        if (jrc <= 0) return jrc;
    } else if (!disableSpec && work.num_keys <= 4u && !work.has_limit) {
        bool anySub = false;
        for (U32 k = 0; k < work.num_keys; ++k) {
            if (work.keys[k].col_idx < isCanonDictKey.size() && isCanonDictKey[work.keys[k].col_idx]) anySub = true;
        }
        if (!anySub || !out->out_key_cols) {
            int jrc = m8::jitEvalFusedAggGrouped(table, work, fusion, nullptr, 0u, *out);
            if (jrc <= 0) return jrc;
        } else {
            TenzzaAggResultDesc subOut = *out;
            Buffer repsTmp;
            uint64_t jScratch = 0;
            if (!subOut.d_rep_row_ids_out) {
                if (!repsTmp.allocate(std::max<uint64_t>(1ull, out->capacity_groups) * 4ull, jScratch)) return allocation;
                subOut.d_rep_row_ids_out = repsTmp.words();
            }
            subOut.out_key_cols = nullptr;
            int jrc = m8::jitEvalFusedAggGrouped(table, work, fusion, nullptr, 0u, subOut);
            if (jrc < 0) return jrc;
            if (jrc == 0) {
                out->out_num_groups = subOut.out_num_groups;
                out->executed_variant = subOut.executed_variant;
                out->peak_scratch_bytes = subOut.peak_scratch_bytes + jScratch;
                out->spill_triggered = subOut.spill_triggered;
                out->partitions_processed = subOut.partitions_processed;
                U32 gCount = U32(subOut.out_num_groups);
                for (U32 k = 0; k < work.num_keys; ++k) {
                    U32 cidx = work.keys[k].col_idx;
                    const Column &srcKey = (cidx < isCanonDictKey.size() && isCanonDictKey[cidx]) ? origDictCols[cidx] : columns[cidx];
                    int gr = tenzza_prim_gather(&srcKey, reinterpret_cast<const int32_t *>(subOut.d_rep_row_ids_out), gCount, 0,
                                                &out->out_key_cols[k], 0);
                    if (gr == TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS) return capacity;
                    if (gr) return primitiveStatus(gr);
                }
                return 0;
            }
        }
    }
    Buffer values[TENZZA_AGG_MAX_KEYS + TENZZA_AGG_MAX_AGGS + 1];
    Buffer validity[TENZZA_AGG_MAX_KEYS + TENZZA_AGG_MAX_AGGS + 1];
    uint64_t scratch = 0;
    auto materialize = [&](const TenzzaExprProgramDesc *prog, const Column *src, U32 count, U32 &index) -> int {
        if (!prog || !numeric(prog->output_dtype)) return unsupported;
        size_t slot = columns.size() - input->num_cols;
        if (!values[slot].allocate(table.row_count * 16, scratch) ||
            !validity[slot].allocate((table.row_count + 63) / 64 * 8, scratch)) return allocation;
        Column result{};
        result.dtype = prog->output_dtype;
        result.row_count = table.row_count;
        result.d_data = values[slot].ptr;
        result.d_valid_bits = static_cast<uint64_t *>(validity[slot].ptr);
        if (table.row_count) {
            int rc = tenzza_expr_eval_vm(prog, src ? src : input->cols, src ? count : input->num_cols,
                                         nullptr, 0, &result, device);
            if (rc) return rc == TENZZA_EXPR_ERR_UNSUPPORTED ? unsupported : launch;
        }
        index = U32(columns.size());
        columns.push_back(result);
        return 0;
    };
    Buffer mask;
    if (fusion && fusion->filter_prog_or_null) {
        if (fusion->filter_prog_or_null->output_dtype != TENZZA_DTYPE_BOOL) return invalid;
        U32 index = 0;
        int rc = materialize(fusion->filter_prog_or_null, fusion->filter_cols_or_null, fusion->num_filter_cols, index);
        if (rc) return rc;
        U32 rows = U32(table.row_count), words = (rows + 63) / 64;
        if (!mask.allocate(words * 8ull, scratch)) return allocation;
        U32 config[] = {rows, U32(work.d_global_filter_bitmask_or_null != nullptr)};
        if (words && !m8::dispatch("agg_filter_words", words, {columns[index].d_data, columns[index].d_valid_bits,
            work.d_global_filter_bitmask_or_null, mask.ptr}, config, sizeof(config))) return launch;
        work.d_global_filter_bitmask_or_null = static_cast<uint64_t *>(mask.ptr);
    }
    for (U32 idx = 0; idx < work.num_keys; ++idx) {
        auto &key = keys[idx];
        key = plan->keys[idx];
        auto prog = fusion && fusion->key_progs_or_null ? fusion->key_progs_or_null[idx] : nullptr;
        if (!prog && !key.is_expr) continue;
        auto src = prog && fusion->key_prog_cols_or_null ? fusion->key_prog_cols_or_null[idx] : nullptr;
        if (src && !fusion->key_prog_num_cols_or_null) return invalid;
        int rc = materialize(prog ? prog : key.expr_program_or_null, src,
                             src ? fusion->key_prog_num_cols_or_null[idx] : 0, key.col_idx);
        if (rc) return rc;
        key.is_expr = 0;
    }
    for (U32 idx = 0; idx < work.num_aggs; ++idx) {
        auto &agg = aggs[idx];
        agg = plan->aggs[idx];
        auto prog = fusion && fusion->agg_progs_or_null ? fusion->agg_progs_or_null[idx] : nullptr;
        if (!prog && !agg.has_expr_input) continue;
        auto src = prog && fusion->agg_prog_cols_or_null ? fusion->agg_prog_cols_or_null[idx] : nullptr;
        if (src && !fusion->agg_prog_num_cols_or_null) return invalid;
        int rc = materialize(prog ? prog : agg.expr_input_or_null, src,
                             src ? fusion->agg_prog_num_cols_or_null[idx] : 0, agg.value_col_idx);
        if (rc) return rc;
        agg.has_expr_input = 0;
    }
    work.keys = keys;
    work.aggs = aggs;
    table.cols = columns.data();
    table.num_cols = U32(columns.size());
    bool hasSubstitutedDictKey = false;
    for (U32 k = 0; k < work.num_keys; ++k) {
        if (work.keys[k].col_idx < isCanonDictKey.size() && isCanonDictKey[work.keys[k].col_idx])
            hasSubstitutedDictKey = true;
    }
    if (!hasSubstitutedDictKey || !out->out_key_cols) {
        int status = evaluate(table, work, *out);
        if (!status) out->peak_scratch_bytes += scratch;
        return status;
    }
    TenzzaAggResultDesc subOut = *out;
    Buffer repsTmp;
    if (!subOut.d_rep_row_ids_out) {
        if (!repsTmp.allocate(std::max<uint64_t>(1ull, out->capacity_groups) * 4ull, scratch)) return allocation;
        subOut.d_rep_row_ids_out = repsTmp.words();
    }
    subOut.out_key_cols = nullptr;
    int status = evaluate(table, work, subOut);
    if (status) return status;
    out->out_num_groups = subOut.out_num_groups;
    out->executed_variant = subOut.executed_variant;
    out->peak_scratch_bytes = subOut.peak_scratch_bytes + scratch;
    out->spill_triggered = subOut.spill_triggered;
    out->partitions_processed = subOut.partitions_processed;
    U32 gCount = U32(subOut.out_num_groups);
    for (U32 k = 0; k < work.num_keys; ++k) {
        U32 cidx = work.keys[k].col_idx;
        const Column &srcKey = (cidx < isCanonDictKey.size() && isCanonDictKey[cidx]) ? origDictCols[cidx] : columns[cidx];
        int gr = tenzza_prim_gather(&srcKey, reinterpret_cast<const int32_t *>(subOut.d_rep_row_ids_out), gCount, 0,
                                    &out->out_key_cols[k], 0);
        if (gr == TENZZA_PRIM_ERR_EMPTY_OR_BOUNDS) return capacity;
        if (gr) return primitiveStatus(gr);
    }
    return 0;
} catch (...) { return allocation; }

extern "C" int32_t tenzza_agg_eval_fused_sip(const TenzzaTableDesc *input,
                                             const TenzzaAggPlanDesc *plan,
                                             const TenzzaAggFusedExprInput *fusion,
                                             const TenzzaJoinBloomFilterHandle *sip_bloom_or_null,
                                             uint32_t sip_key_col_idx,
                                             TenzzaAggResultDesc *out,
                                             int32_t device) try {
    if (!input || !plan || !out || device || (input->num_cols && !input->cols) ||
        plan->num_keys > TENZZA_AGG_MAX_KEYS || plan->num_aggs > TENZZA_AGG_MAX_AGGS ||
        (plan->num_keys && !plan->keys) || (plan->num_aggs && !plan->aggs)) {
        return invalid;
    }
    const bool hasSip = sip_bloom_or_null && sip_bloom_or_null->d_bloom_words &&
                        sip_bloom_or_null->num_blocks > 0u;
    if (!hasSip) {
        return tenzza_agg_eval_fused(input, plan, fusion, out, device);
    }
    if (sip_key_col_idx >= input->num_cols) return invalid;

    const bool disableSpec = aggSpecializationsDisabled(*plan, fusion);
    // Fast path: single-pass Metal 4 JIT with inline SIP Bloom probe
    if (!disableSpec && !plan->num_keys) {
        int jrc = m8::jitEvalFusedAggUngrouped(*input, *plan, fusion, sip_bloom_or_null, sip_key_col_idx, *out);
        if (jrc <= 0) return jrc;
    } else if (!disableSpec && plan->num_keys <= 4u && !plan->has_limit) {
        int jrc = m8::jitEvalFusedAggGrouped(*input, *plan, fusion, sip_bloom_or_null, sip_key_col_idx, *out);
        if (jrc <= 0) return jrc;
    }

    // General fallback: materialize SIP Bloom bitmask and intersect with plan global filter bitmask
    const uint64_t rows = input->row_count;
    if (!rows) return tenzza_agg_eval_fused(input, plan, fusion, out, device);
    const size_t maskBytes = ((rows + 63ull) / 64ull) * 8ull;
    Buffer sipMask;
    uint64_t scratch = 0ull;
    if (!sipMask.allocate(maskBytes, scratch)) return allocation;
    TenzzaJoinKeySpec ks{};
    ks.build_col_idx = sip_key_col_idx;
    ks.probe_col_idx = sip_key_col_idx;
    int brc = tenzza_join_bloom_probe_bitmask(sip_bloom_or_null, input, &ks, 1u,
                                              plan->d_global_filter_bitmask_or_null,
                                              static_cast<uint64_t *>(sipMask.ptr), nullptr, device);
    if (brc != 0) return launch;

    TenzzaAggPlanDesc work = *plan;
    work.d_global_filter_bitmask_or_null = static_cast<const uint64_t *>(sipMask.ptr);
    int rc = tenzza_agg_eval_fused(input, &work, fusion, out, device);
    if (!rc) out->peak_scratch_bytes += scratch;
    return rc;
} catch (...) {
    return allocation;
}

extern "C" int32_t tenzza_agg_l2_radix_bitmask_eval(const TenzzaTableDesc *table,
                                                    const TenzzaAggPlanDesc *plan,
                                                    const TenzzaBitmaskDistinctHint *hints,
                                                    uint32_t num_hints,
                                                    TenzzaAggResultDesc *result_inout,
                                                    int32_t device_id) {
    if (!table || !plan || !result_inout || device_id || (num_hints && !hints)) {
        return invalid;
    }
    // Delegate cleanly to general grouped DISTINCT agg via UNSUPPORTED contract (tenzza_agg_api.h:393)
    return unsupported;
}
