#include "metal_context.hpp"
#include "metal_jit_compiler.hpp"
#include "tenzza_join_api.h"
#include "metal_memory.hpp"
#include "metal_column_store.hpp"
#include "metal_varchar_store.hpp"
namespace m8 {
int32_t evalAggExt(const TenzzaTableDesc *input, const TenzzaAggPlanDesc *plan,
                   const TenzzaAggExtSpec *extSpecs, TenzzaAggResultDesc *out, int32_t device);
int tryFastVarcharTopK(const TenzzaTableDesc &, const TenzzaAggPlanDesc &, TenzzaAggResultDesc &);
int tryFastHighCardTopK(const TenzzaTableDesc &, const TenzzaAggPlanDesc &, TenzzaAggResultDesc &);
int tryFastHighCardCompact(const TenzzaTableDesc &, const TenzzaAggPlanDesc &, TenzzaAggResultDesc &);
int tryFastHashGroupDistinct(const TenzzaTableDesc &, const TenzzaAggPlanDesc &, TenzzaAggResultDesc &);
int tryUmaSmallAgg(const TenzzaTableDesc &, const TenzzaAggPlanDesc &, TenzzaAggResultDesc &);
int tryUnorderedLimitPart0(const TenzzaTableDesc &, const TenzzaAggPlanDesc &, TenzzaAggResultDesc &);
int tryL2PartitionedCountDistinct(const TenzzaColumnView &src, uint32_t rows, uint32_t groups,
                                  const uint64_t *aggFilterMask, const uint64_t *globalFilterMask,
                                  const uint32_t *rowGroupBuf, TenzzaColumnView &dst);
int tryL2RadixFusedAgg(const TenzzaTableDesc &input, const TenzzaAggPlanDesc &plan,
                       const TenzzaAggFusedExprInput *fusion, TenzzaAggResultDesc &out);
}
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
            if (m8::hasPendingWork() && !m8::flush()) return launch;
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
        U32 findMin = 0u;
        for (U32 k = 0u; k < plan.num_keys; ++k) {
            int dt = input.cols[plan.keys[k].col_idx].dtype;
            if (dt == TENZZA_DTYPE_F32 || dt == TENZZA_DTYPE_F64) findMin = 1u;
        }
        if (!m8::dispatch("agg_reps", count, {ranges.ptr, indices.ptr, reps}, &findMin, sizeof(findMin))) return launch;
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
inline bool keysSampleHighCard(const TenzzaTableDesc &, const TenzzaAggPlanDesc &,
                               const TenzzaAggFusedExprInput *, U32);
int tryFastSmemGrouped(const TenzzaTableDesc &, const TenzzaAggPlanDesc &, TenzzaAggResultDesc &);
int evaluate(const TenzzaTableDesc &, const TenzzaAggPlanDesc &, TenzzaAggResultDesc &);

int sortLimitedGroups(const TenzzaTableDesc &input, const TenzzaAggPlanDesc &plan,
                      const Column *aggCols, U32 numAggCols, U32 primaryAggColIdx,
                      const U32 *reps, uint64_t groupCount, U32 *idsOut, uint64_t &sortedNOut) {
    Column sortCols[32]{};
    TenzzaSortKeySpec sortKeys[16]{};
    for (U32 i = 0; i < numAggCols; ++i) sortCols[i] = aggCols[i];
    U32 numSortCols = numAggCols;
    sortKeys[0].col_idx = primaryAggColIdx;
    sortKeys[0].order_flags = ((plan.order_desc & 0x01u) ? TENZZA_ORDER_DESC : TENZZA_ORDER_ASC) |
                              ((plan.order_desc & 0x02u) ? TENZZA_ORDER_NULLS_FIRST : TENZZA_ORDER_NULLS_LAST);
    U32 numSortKeys = 1u;

    const uint8_t secFlags = plan._pad[0];
    const uint8_t secKeyIdx = plan._pad[1];
    const bool hasSec = ((secFlags & 0x01u) != 0u) && (U32(secKeyIdx) < plan.num_keys) && (reps != nullptr);
    Buffer secBufs[64];
    U32 secBufCnt = 0;
    auto nextSecBuf = [&]() -> Buffer & { return secBufs[secBufCnt++]; };
    if (hasSec) {
        const U32 kEnd = ((secFlags & 0x08u) != 0u) ? plan.num_keys : (U32(secKeyIdx) + 1u);
        const U32 secOrderFlags = ((secFlags & 0x02u) ? TENZZA_ORDER_DESC : TENZZA_ORDER_ASC) |
                                  ((secFlags & 0x04u) ? TENZZA_ORDER_NULLS_FIRST : TENZZA_ORDER_NULLS_LAST);
        uint64_t tmpScratch = 0;
        for (U32 k = secKeyIdx; k < kEnd && numSortKeys < 16u && numSortCols < 32u && secBufCnt + 4u <= 64u; ++k) {
            const Column &src = input.cols[plan.keys[k].col_idx];
            Column gCol{};
            gCol.dtype = src.dtype;
            gCol.storage_kind = TENZZA_STORAGE_FLAT;
            gCol.row_count = groupCount;
            if (src.d_valid_bits) {
                auto &vb = nextSecBuf();
                if (!vb.allocate(((groupCount + 63ull) / 64ull) * 8ull, tmpScratch)) return allocation;
                gCol.d_valid_bits = static_cast<uint64_t *>(vb.ptr);
            }
            if (src.dtype == TENZZA_DTYPE_VARCHAR) {
                auto &ob = nextSecBuf();
                if (!ob.allocate((groupCount + 1ull) * 4ull, tmpScratch)) return allocation;
                gCol.d_offs = ob.words();
                auto &lb = nextSecBuf();
                if (!lb.allocate(std::max<uint64_t>(1ull, groupCount) * 4ull, tmpScratch)) return allocation;
                gCol.d_lens = lb.words();
                int gr = tenzza_prim_gather(&src, reinterpret_cast<const int32_t *>(reps), groupCount, 0, &gCol, 0);
                if (gr) return primitiveStatus(gr);
                if (gCol.byte_count) {
                    auto &db = nextSecBuf();
                    if (!db.allocate(gCol.byte_count, tmpScratch)) return allocation;
                    gCol.d_data = db.ptr;
                    gr = tenzza_prim_gather(&src, reinterpret_cast<const int32_t *>(reps), groupCount, 0, &gCol, 0);
                    if (gr) return primitiveStatus(gr);
                }
            } else {
                const size_t w = src.dtype == TENZZA_DTYPE_I128 ? 16u :
                                 src.dtype == TENZZA_DTYPE_F32 ? 4u :
                                 src.dtype == TENZZA_DTYPE_F64 ? 8u :
                                 src.dtype == TENZZA_DTYPE_BOOL ? 1u : (1u << (src.dtype & 3));
                auto &db = nextSecBuf();
                if (!db.allocate(std::max<size_t>(1u, size_t(groupCount) * w), tmpScratch)) return allocation;
                gCol.d_data = db.ptr;
                int gr = tenzza_prim_gather(&src, reinterpret_cast<const int32_t *>(reps), groupCount, 0, &gCol, 0);
                if (gr) return primitiveStatus(gr);
            }
            sortKeys[numSortKeys].col_idx = numSortCols;
            sortKeys[numSortKeys].order_flags = secOrderFlags;
            sortCols[numSortCols] = gCol;
            ++numSortCols;
            ++numSortKeys;
        }
    }

    TenzzaSortPlanDesc order{};
    order.num_keys = numSortKeys;
    order.stable_tiebreak = 1u;
    order.keys = sortKeys;
    order.has_limit = 1u;
    order.offset_m = plan.offset_m;
    order.limit_k = plan.limit_k;
    TenzzaTableDesc table{numSortCols, 0, groupCount, sortCols};
    sortedNOut = 0;
    return tenzza_sort_multi_key(&table, &order, idsOut, &sortedNOut, 0) ? launch : 0;
}

int bounded(const TenzzaTableDesc &input, TenzzaAggPlanDesc plan, TenzzaAggResultDesc &out) {
    if (!plan.num_keys) return unsupported;
    if (!m8::specializationsDisabled() && plan.order_by_agg_idx == UINT32_MAX) {
        if (int p0Rc = m8::tryUnorderedLimitPart0(input, plan, out); p0Rc <= 0) return p0Rc;
    }
    if (int topkRc = m8::tryFastVarcharTopK(input, plan, out); topkRc <= 0) return topkRc;
    if (int hcTopkRc = m8::tryFastHighCardTopK(input, plan, out); hcTopkRc <= 0) return hcTopkRc;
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
        Buffer errSlots[TENZZA_AGG_MAX_AGGS];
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
                    if (m8::hasPendingWork() && !m8::flush()) return launch;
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
                if (!errSlots[j].allocate(8, out.peak_scratch_bytes)) return allocation;
                std::memset(errSlots[j].ptr, 0, 8);
                size_t threads = size_t(groups.count) * workers;
                if (!m8::dispatchRW("agg_reduce", (threads + 255) / 256 * 256,
                    {src.d_data, src.d_valid_bits, spec.has_filter_mask ? spec.d_filter_bitmask_or_null : nullptr,
                     plan.d_global_filter_bitmask_or_null, groups.indices.ptr, groups.ranges.ptr, nullptr,
                     dst.d_data, dst.d_valid_bits, errSlots[j].ptr, avgSlots[j].ptr},
                    (1u << 7) | (1u << 8) | (1u << 9) | (1u << 10), &args, sizeof(args))) return launch;
                dst.row_count = groups.count;
            }
        }
        if (m8::hasPendingWork() && !m8::flush()) return launch;
        if (errors.words()[0]) return TENZZA_AGG_ERR_OVERFLOW;
        for (U32 j = 0; j < numCnt; ++j) {
            if (errSlots[j].ptr && errSlots[j].words()[0]) return TENZZA_AGG_ERR_OVERFLOW;
        }
        for (U32 j = 0; j < numCnt; ++j) {
            if (numSpecs[j].agg_op != TENZZA_AGG_OP_COUNT_DISTINCT) {
                cols[j].has_nulls = numSpecs[j].agg_op > TENZZA_AGG_OP_COUNT &&
                                    bitmaskHasAnyNull(cols[j].d_valid_bits, groups.count);
            }
        }
        if (plan.order_by_agg_idx == UINT32_MAX) {
            if (!m8::dispatch("js_sequence", count, {ids.ptr})) return launch;
        } else {
            Buffer allReps;
            const U32 *repsForSort = nullptr;
            if ((plan._pad[0] & 0x01u) != 0u && U32(plan._pad[1]) < plan.num_keys) {
                if (!allReps.allocate(count * 4ull, out.peak_scratch_bytes)) return allocation;
                U32 findMin = 0u;
                for (U32 k = 0u; k < plan.num_keys; ++k) {
                    int dt = input.cols[plan.keys[k].col_idx].dtype;
                    if (dt == TENZZA_DTYPE_F32 || dt == TENZZA_DTYPE_F64) findMin = 1u;
                }
                if (!m8::dispatch("agg_reps", count, {groups.ranges.ptr, groups.indices.ptr, allReps.ptr}, &findMin, sizeof(findMin))) return launch;
                repsForSort = allReps.words();
            }
            uint64_t sortedN = 0;
            int srcRc = sortLimitedGroups(input, plan, cols, numCnt, origToNum[plan.order_by_agg_idx],
                                          repsForSort, count, ids.words(), sortedN);
            if (srcRc) return srcRc;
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
    uint64_t capAlloc = rows;
    if (plan.d_global_filter_bitmask_or_null && rows > 65536ull && !m8::shaderValidationEnabled()) {
        if (m8::isPtrPending(plan.d_global_filter_bitmask_or_null) && !m8::flush()) return launch;
        const uint64_t *gm = plan.d_global_filter_bitmask_or_null;
        const uint64_t fullW = rows >> 6u;
        uint64_t pop = 0ull;
        for (uint64_t w = 0; w < fullW; ++w) pop += uint64_t(__builtin_popcountll(gm[w]));
        const uint32_t rem = uint32_t(rows & 63ull);
        if (rem) pop += uint64_t(__builtin_popcountll(gm[fullW] & ((1ull << rem) - 1ull)));
        if (pop == 0ull) {
            out.out_num_groups = 0ull;
            out.executed_variant = TENZZA_AGG_VARIANT_A4_GLOBAL_HASH;
            for (U32 idx = 0; idx < plan.num_aggs; ++idx) out.out_agg_cols[idx].row_count = 0;
            for (U32 idx = 0; out.out_key_cols && idx < plan.num_keys; ++idx) out.out_key_cols[idx].row_count = 0;
            return 0;
        }
        capAlloc = pop;
    }
    // Fast probe with small 4096-group buffers via SMEM / hash-group-distinct ONLY when capAlloc is large (> 256K)!
    const uint64_t probeCap = 4096ull;
    if (capAlloc > 262144ull && plan.offset_m < probeCap) {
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
            int smRc = 1;
            if (!m8::specializationsDisabled() && plan.num_keys <= 4u && plan.num_aggs <= 10u) {
                TenzzaAggPlanDesc noLim = plan;
                noLim.has_limit = 0u;
                if (!keysSampleHighCard(input, noLim, nullptr, 230u)) {
                    smRc = m8::jitEvalFusedAggGrouped(input, noLim, nullptr, nullptr, 0u, pRes);
                }
            }
            if (smRc > 0) smRc = tryFastSmemGrouped(input, plan, pRes);
            if (smRc > 0 && (plan.ndv_hint == 0ull || plan.ndv_hint <= probeCap * 2ull)) {
                pRes.out_num_groups = 0;
                pRes.executed_variant = 0;
                pRes.peak_scratch_bytes = 0;
                TenzzaAggPlanDesc distPlan = plan;
                if (distPlan.variant_hint == TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED) {
                    distPlan.variant_hint = TENZZA_AGG_VARIANT_AUTO;
                }
                smRc = m8::tryFastHashGroupDistinct(input, distPlan, pRes);
                if (smRc == 0 && plan.variant_hint == TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED) {
                    pRes.executed_variant = TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED;
                }
            }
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
        if (!reps.allocate(capAlloc * 4, scratch) || !ids.allocate(capAlloc * 4, scratch)) return allocation;
        for (U32 idx = 0; idx < plan.num_aggs; ++idx) {
            if (!values[idx].allocate(capAlloc * 16, scratch) || !masks[idx].allocate((capAlloc + 63) / 64 * 8, scratch)) return allocation;
            cols[idx].dtype = out.out_agg_cols[idx].dtype;
            cols[idx].d_data = values[idx].ptr;
            cols[idx].d_valid_bits = static_cast<uint64_t *>(masks[idx].ptr);
        }
        full = {};
        full.capacity_groups = capAlloc;
        full.out_agg_cols = cols;
        full.d_rep_row_ids_out = reps.words();
        TenzzaAggPlanDesc evalPlan = plan;
        const uint64_t targetFloor = std::min<uint64_t>(capAlloc, plan.offset_m + plan.limit_k);
        if (evalPlan.ndv_hint < targetFloor) evalPlan.ndv_hint = targetFloor;
        if (plan.d_global_filter_bitmask_or_null && evalPlan.ndv_hint == 0ull && capAlloc >= 16384ull) {
            evalPlan.ndv_hint = std::min<uint64_t>(capAlloc, std::max<uint64_t>(16384ull, capAlloc / 2ull));
        }
        status = evaluate(input, evalPlan, full);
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
        uint64_t sortedN = 0;
        int srcRc = sortLimitedGroups(input, plan, cols, plan.num_aggs, plan.order_by_agg_idx,
                                      reps.words(), count, ids.words(), sortedN);
        if (srcRc) return srcRc;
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

inline bool keysSampleHighCard(const TenzzaTableDesc &input,
                               const TenzzaAggPlanDesc &plan,
                               const TenzzaAggFusedExprInput *fusion,
                               U32 maxUniq) {
    if (plan.variant_hint != TENZZA_AGG_VARIANT_AUTO || input.row_count < 16384ull ||
        m8::shaderValidationEnabled()) {
        return false;
    }
    for (U32 a = 0u; a < plan.num_aggs; ++a) {
        if (plan.aggs[a].agg_op == TENZZA_AGG_OP_COUNT_DISTINCT) return true;
    }
    if (fusion && fusion->filter_prog_or_null) return false;
    const uint64_t *gm = plan.d_global_filter_bitmask_or_null;
    if (gm && m8::isPtrPending(gm)) return false;
    const U32 rows = U32(input.row_count);
    const U32 step = std::max<U32>(1u, rows / 256u);
    for (U32 k = 0u; k < plan.num_keys; ++k) {
        if (plan.keys[k].is_expr || (fusion && fusion->key_progs_or_null && fusion->key_progs_or_null[k])) {
            continue;
        }
        if (plan.keys[k].col_idx >= input.num_cols) continue;
        const auto &kc = input.cols[plan.keys[k].col_idx];
        if (kc.storage_kind != TENZZA_STORAGE_FLAT || kc.d_indexed_row_ids ||
            kc.dtype == TENZZA_DTYPE_I128) {
            continue;
        }
        if (kc.d_valid_bits && m8::isPtrPending(kc.d_valid_bits)) {
            if (!gm && rows >= 32768u) { if (!m8::flush()) return false; }
            else continue;
        }
        uint64_t seenVals[256];
        U32 nUniq = 0u;
        if (kc.dtype == TENZZA_DTYPE_VARCHAR) {
            if (!kc.d_offs) continue;
            if (m8::isPtrPending(kc.d_offs) ||
                (kc.d_lens && m8::isPtrPending(kc.d_lens)) ||
                (kc.d_data && m8::isPtrPending(kc.d_data))) {
                if (!gm && rows >= 32768u) { if (!m8::flush()) return false; }
                else continue;
            }
            const auto *offs = kc.d_offs;
            const auto *lens = kc.d_lens;
            const auto *bytes = static_cast<const uint8_t *>(kc.d_data);
            for (U32 r = 0u; r < rows && nUniq <= maxUniq; r += step) {
                if (gm && !((gm[r >> 6u] >> (r & 63u)) & 1ull)) continue;
                if (kc.d_valid_bits && !((kc.d_valid_bits[r >> 6u] >> (r & 63u)) & 1ull)) continue;
                const U32 o = offs[r];
                const U32 l = lens ? lens[r] : (offs[r + 1u] - o);
                uint64_t h = 14695981039346656037ull ^ uint64_t(l);
                h *= 1099511628211ull;
                const U32 cap = std::min<U32>(l, 32u);
                if (bytes) {
                    for (U32 i = 0u; i < cap; ++i) {
                        h ^= uint64_t(bytes[o + i]);
                        h *= 1099511628211ull;
                    }
                }
                bool dup = false;
                for (U32 j = 0u; j < nUniq; ++j) if (seenVals[j] == h) { dup = true; break; }
                if (!dup) seenVals[nUniq++] = h;
            }
            if (nUniq > maxUniq) return true;
        } else {
            if (!kc.d_data) continue;
            if (m8::isPtrPending(kc.d_data)) {
                if (!gm && rows >= 32768u) { if (!m8::flush()) return false; }
                else continue;
            }
            for (U32 r = 0u; r < rows && nUniq <= maxUniq; r += step) {
                if (gm && !((gm[r >> 6u] >> (r & 63u)) & 1ull)) continue;
                if (kc.d_valid_bits && !((kc.d_valid_bits[r >> 6u] >> (r & 63u)) & 1ull)) continue;
                uint64_t v = 0ull;
                switch (kc.dtype) {
                    case TENZZA_DTYPE_I8: case TENZZA_DTYPE_U8: case TENZZA_DTYPE_BOOL: v = static_cast<const uint8_t *>(kc.d_data)[r]; break;
                    case TENZZA_DTYPE_I16: case TENZZA_DTYPE_U16: v = static_cast<const uint16_t *>(kc.d_data)[r]; break;
                    case TENZZA_DTYPE_I32: case TENZZA_DTYPE_U32: case TENZZA_DTYPE_F32: v = static_cast<const uint32_t *>(kc.d_data)[r]; break;
                    case TENZZA_DTYPE_I64: case TENZZA_DTYPE_U64: case TENZZA_DTYPE_F64: v = static_cast<const uint64_t *>(kc.d_data)[r]; break;
                    default: break;
                }
                bool dup = false;
                for (U32 j = 0u; j < nUniq; ++j) if (seenVals[j] == v) { dup = true; break; }
                if (!dup) seenVals[nUniq++] = v;
            }
            if (nUniq > maxUniq) return true;
        }
    }
    return false;
}

int tryFastSmemGrouped(const TenzzaTableDesc &input, const TenzzaAggPlanDesc &plan, TenzzaAggResultDesc &out) {
    U32 rows = U32(input.row_count);
    if (!rows || rows < 1024u || (plan.has_limit && plan.offset_m >= 512ull) ||
        plan.num_keys < 1 || plan.num_keys > 4 || plan.num_aggs < 1 || plan.num_aggs > 10)
        return 1;
    if (plan.variant_hint == TENZZA_AGG_VARIANT_A2_SMEM_SPILL ||
        plan.variant_hint == TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED ||
        plan.variant_hint == TENZZA_AGG_VARIANT_A6_SORT_RADIX257) return 1;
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
    FastGroupedParams cfg{};
    cfg.rows = rows;
    cfg.numKeys = plan.num_keys;
    cfg.numAggs = plan.num_aggs;
    if (smemSlotCursor <= 12u) cfg.htSlots = 512u;
    else if (smemSlotCursor <= 24u) cfg.htSlots = 256u;
    else if (smemSlotCursor <= 96u) cfg.htSlots = 64u;
    else return 1;
    if (keysSampleHighCard(input, plan, nullptr, 180u)) return 1;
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
    if (m8::hasPendingWork() && !m8::flush()) return launch;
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
    if (gCount) m8::markValidRowIds(repsBuf.ptr, gCount, rows);
    if (out.d_rep_row_ids_out && gCount) {
        if (!m8::flushIfPending(out.d_rep_row_ids_out)) return launch;
        std::memcpy(out.d_rep_row_ids_out, repsBuf.ptr, gCount * 4ull);
        m8::markValidRowIds(out.d_rep_row_ids_out, gCount, rows);
    }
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
            // Avoid relaxed-fence device spinlocks for F32/F64 SUM/AVG; fall back to lock-free deterministic agg.
            return 1;
        } else if ((spec.agg_op == TENZZA_AGG_OP_MIN || spec.agg_op == TENZZA_AGG_OP_MAX) &&
                   (src.dtype == TENZZA_DTYPE_I8 || src.dtype == TENZZA_DTYPE_I16 || src.dtype == TENZZA_DTYPE_I32 ||
                    src.dtype == TENZZA_DTYPE_U8 || src.dtype == TENZZA_DTYPE_U16 || src.dtype == TENZZA_DTYPE_U32 ||
                    src.dtype == TENZZA_DTYPE_BOOL)) {
            ad.mode = (spec.agg_op == TENZZA_AGG_OP_MIN) ? 2u : 3u;
            accStride += 2u;
        } else if ((spec.agg_op == TENZZA_AGG_OP_MIN || spec.agg_op == TENZZA_AGG_OP_MAX) &&
                   (src.dtype == TENZZA_DTYPE_I64 || src.dtype == TENZZA_DTYPE_U64)) {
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
    if (m8::hasPendingWork() && !m8::flush()) return launch;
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
    if (m8::hasPendingWork() && !m8::flush()) return launch;
    if (errors.words()[0]) return TENZZA_AGG_ERR_OVERFLOW;
    if (errors.words()[1]) return invalid;
    if (repsPtr && gCount) m8::markValidRowIds(repsPtr, gCount, rows);
    if (out.out_key_cols) {
        if (directKey0) {
            out.out_key_cols[0].row_count = gCount;
            out.out_key_cols[0].has_nulls = kSrc0.d_valid_bits != nullptr && keyValidOut != nullptr;
        } else {
            m8::BatchScope batch;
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

int evaluate(const TenzzaTableDesc &input, const TenzzaAggPlanDesc &plan, TenzzaAggResultDesc &out) {
    int status = validate(input, plan, out);
    if (status) return status;
    out.out_num_groups = out.peak_scratch_bytes = 0;
    out.spill_triggered = out.partitions_processed = 0;
    if (plan.has_limit) return bounded(input, plan, out);
    {
        int smallRc = m8::tryUmaSmallAgg(input, plan, out);
        if (smallRc <= 0) return smallRc;
    }

    if (plan.num_keys) {
        int fastRc = tryFastSmemGrouped(input, plan, out);
        if (fastRc <= 0) return fastRc;
        fastRc = m8::tryFastHighCardCompact(input, plan, out);
        if (fastRc <= 0) return fastRc;
        fastRc = tryFastHighCardGrouped(input, plan, out);
        if (fastRc <= 0) return fastRc;
        if (plan.variant_hint == TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED) {
            TenzzaAggPlanDesc distPlan = plan;
            distPlan.variant_hint = TENZZA_AGG_VARIANT_AUTO;
            fastRc = m8::tryFastHashGroupDistinct(input, distPlan, out);
            if (fastRc == 0) out.executed_variant = TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED;
        } else {
            fastRc = m8::tryFastHashGroupDistinct(input, plan, out);
        }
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
    Buffer aggErrors[TENZZA_AGG_MAX_AGGS];
    Buffer aggPartials[TENZZA_AGG_MAX_AGGS];
    Buffer avgSlots[TENZZA_AGG_MAX_AGGS];
    struct PendingA0 { U32 index; AggArgs args; };
    std::vector<PendingA0> pendingA0;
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
        if (!m8::fillByte(rowGroupBuf.ptr, 0xffu, size_t(rows) * 4ull)) return launch;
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
            if (!m8::specializationsDisabled()) {
                int l2dRc = m8::tryL2PartitionedCountDistinct(
                    src, rows, groups.count,
                    spec.has_filter_mask ? spec.d_filter_bitmask_or_null : nullptr,
                    plan.d_global_filter_bitmask_or_null,
                    plan.num_keys ? rowGroupBuf.words() : nullptr, dst);
                if (l2dRc < 0) return l2dRc;
                if (l2dRc == 0) continue;
            }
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
                if (m8::hasPendingWork() && !m8::flush()) return launch;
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
        if (!aggErrors[index].allocate(8, out.peak_scratch_bytes)) return allocation;
        std::memset(aggErrors[index].ptr, 0, 8);
        {
            m8::BatchScope batch;
            if (spec.agg_op == TENZZA_AGG_OP_FIRST || spec.agg_op == TENZZA_AGG_OP_LAST ||
                spec.agg_op == TENZZA_AGG_OP_ANY_VALUE) {
                if (!m8::dispatchRW("agg_pick", groups.count,
                    {src.d_data, src.d_valid_bits, spec.has_filter_mask ? spec.d_filter_bitmask_or_null : nullptr,
                     plan.d_global_filter_bitmask_or_null, groups.indices.ptr, groups.ranges.ptr,
                     dst.d_data, dst.d_valid_bits, aggErrors[index].ptr},
                    (1u << 6) | (1u << 7) | (1u << 8), &args, sizeof(args))) return launch;
                dst.row_count = groups.count;
                dst.has_nulls = dst.d_valid_bits != nullptr;
                continue;
            }
            if (a0Blocks) {
                if (!aggPartials[index].allocate(a0Blocks * 24ull, out.peak_scratch_bytes)) return allocation;
                if (!m8::dispatchGroupsRW("agg_reduce_a0_part", a0Blocks, 256,
                    {src.d_data, src.d_valid_bits, spec.has_filter_mask ? spec.d_filter_bitmask_or_null : nullptr,
                     plan.d_global_filter_bitmask_or_null, aggPartials[index].ptr},
                    (1u << 4), &args, sizeof(args))) return launch;
                args.flags = flags | 32u;
                args.groups = 1;
                args.rows = a0Blocks;
                args.workers = 256;
                pendingA0.push_back(PendingA0{index, args});
                continue;
            }
            size_t threads = size_t(args.groups) * args.workers;
            if (!m8::dispatchRW("agg_reduce", (threads + 255) / 256 * 256,
                {src.d_data, src.d_valid_bits, spec.has_filter_mask ? spec.d_filter_bitmask_or_null : nullptr,
                 plan.d_global_filter_bitmask_or_null, groups.indices.ptr, groups.ranges.ptr, nullptr,
                 dst.d_data, dst.d_valid_bits, aggErrors[index].ptr, avgSlots[index].ptr},
                (1u << 7) | (1u << 8) | (1u << 9) | (1u << 10), &args, sizeof(args))) return launch;
        }
    }
    if (!pendingA0.empty()) {
        m8::BatchScope batch;
        for (const auto &item : pendingA0) {
            const auto &spec = plan.aggs[item.index];
            Column &dst = out.out_agg_cols[item.index];
            const Column empty{};
            const Column &src = spec.agg_op == TENZZA_AGG_OP_COUNT_STAR ? empty : input.cols[spec.value_col_idx];
            size_t threads = size_t(item.args.groups) * item.args.workers;
            if (!m8::dispatchRW("agg_reduce", (threads + 255) / 256 * 256,
                {src.d_data, src.d_valid_bits, spec.has_filter_mask ? spec.d_filter_bitmask_or_null : nullptr,
                 plan.d_global_filter_bitmask_or_null, groups.indices.ptr, groups.ranges.ptr,
                 aggPartials[item.index].ptr, dst.d_data, dst.d_valid_bits, aggErrors[item.index].ptr,
                 avgSlots[item.index].ptr},
                (1u << 7) | (1u << 8) | (1u << 9) | (1u << 10), &item.args, sizeof(item.args))) return launch;
        }
    }
    if (m8::hasPendingWork() && !m8::flush()) return launch;
    for (U32 index = 0; index < plan.num_aggs; ++index) {
        if (aggErrors[index].ptr) {
            if (aggErrors[index].words()[0]) return TENZZA_AGG_ERR_OVERFLOW;
            if (aggErrors[index].words()[1]) return invalid;
        }
    }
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
struct ResidentArgs {
    int64_t literal;
    U32 rows, dtype, flags, kind, transform, pad;
};
struct ResidentState { TenzzaI128 value; U32 count, overflow; };
static_assert(sizeof(ResidentArgs) == 32 && sizeof(ResidentState) == 24);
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
    std::shared_ptr<void> predPins[8], dimPins[2], measPins[8];
    Column predViews[8]{}, dimViews[2]{}, measViews[8]{};
    for (int idx = 0; idx < nf; ++idx) {
        predPins[idx] = m8::pinFixedByKey(hash, rows, filters[idx].col_id, predViews[idx]);
        if (!predPins[idx] || U32(filters[idx].pred_op) > 7) return invalid;
    }
    for (int idx = 0; idx < nk; ++idx) {
        dimPins[idx] = m8::pinFixedByKey(hash, rows, keys[idx].col_id, dimViews[idx]);
        if (!dimPins[idx] || U32(keys[idx].transform) > 11) return invalid;
    }
    for (int idx = 0; idx < na; ++idx) {
        const auto &spec = aggs[idx];
        if (spec.kind == TENZZA_MA_AGG_COUNT_STAR) continue;
        measPins[idx] = m8::pinFixedByKey(hash, rows, spec.col_id, measViews[idx]);
        if (!measPins[idx] || U32(spec.kind) > 7 ||
            (spec.kind == TENZZA_MA_AGG_SUM_COND_COUNT && U32(spec.aux_op) > 7) ||
            ((spec.kind == TENZZA_MA_AGG_MIN_I64 || spec.kind == TENZZA_MA_AGG_MAX_I64) &&
             U32(spec.aux_op) > 11)) return invalid;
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
            const auto &src = predViews[idx];
            ResidentArgs args{filters[idx].val, U32(rows), U32(src.dtype), U32(src.d_valid_bits != nullptr),
                              U32(filters[idx].pred_op), 0, 0};
            if (!m8::dispatch("agg_res_filter", (rows + 31) / 32,
                              {src.d_data, src.d_valid_bits, mask.ptr}, &args, sizeof(args))) return launch;
        }
    }
    Column columns[2]{};
    TenzzaAggKeySpec keySpecs[2]{};
    for (int idx = 0; idx < nk; ++idx) {
        const auto &src = dimViews[idx];
        ResidentArgs args{keys[idx].cmp_val, U32(rows), U32(src.dtype), U32(src.d_valid_bits != nullptr),
                          0, U32(keys[idx].transform), 0};
        if (!keyData[idx].allocate(rows * 8, scratch)) return allocation;
        if (rows && !m8::dispatchRW("agg_res_key", rows, {src.d_data, src.d_valid_bits, keyData[idx].ptr},
                                    (1u << 2), &args, sizeof(args))) return launch;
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
    if (m8::hasPendingWork() && !m8::flush()) return launch;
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
        Column src = measPins[idx] ? measViews[idx] : Column{};
        U32 flags = U32(src.d_valid_bits != nullptr) | (mask.ptr ? 4u : 0u) | (nk ? 8u : 0u);
        ResidentArgs args{spec.aux_val, U32(rows), U32(src.dtype), flags, U32(spec.kind), U32(spec.aux_op), 0};
        if (rows && spec.kind == TENZZA_MA_AGG_COUNT_DISTINCT_I64) {
            if (!owners.ptr && !owners.allocate(rows * 8, scratch)) return allocation;
            if (!m8::fillZero(owners.ptr, rows * 8)) return launch;
        }
        if (!nk && rows > 256 && spec.kind != TENZZA_MA_AGG_COUNT_DISTINCT_I64) {
            U32 blocks = std::min<U32>(512u, U32((rows + 1023) / 1024));
            Buffer partials;
            if (!partials.allocate(blocks * sizeof(ResidentState), scratch)) return allocation;
            if (!m8::dispatchGroups("agg_res_reduce_a0", blocks, 256,
                    {src.d_data, src.d_valid_bits, mask.ptr, partials.ptr}, &args, sizeof(args))) return launch;
            if (m8::hasPendingWork() && !m8::flush()) return launch;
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
            if (m8::hasPendingWork() && !m8::flush()) return launch;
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

static int32_t evalAggBasic(const TenzzaTableDesc *input, const TenzzaAggPlanDesc *plan,
                            TenzzaAggResultDesc *out, int32_t device);

extern "C" int32_t tenzza_agg_eval(const TenzzaTableDesc *input, const TenzzaAggPlanDesc *plan,
                                   TenzzaAggResultDesc *out, int32_t device) {
    int32_t rc = evalAggBasic(input, plan, out, device);
    if (rc == unsupported && input && plan && out && !device && plan->aggs && plan->num_aggs > 0u &&
        plan->num_aggs <= TENZZA_AGG_MAX_AGGS) {
        bool canExtNoSpec = true;
        for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
            const int32_t op = plan->aggs[a].agg_op;
            if (plan->aggs[a].val_transform != 0u ||
                op == TENZZA_AGG_OP_ARG_MIN || op == TENZZA_AGG_OP_ARG_MAX ||
                op == TENZZA_AGG_OP_ARG_MIN_NULL || op == TENZZA_AGG_OP_ARG_MAX_NULL ||
                op == TENZZA_AGG_OP_QUANTILE_CONT || op == TENZZA_AGG_OP_QUANTILE_DISC ||
                op == TENZZA_AGG_OP_CORR || op == TENZZA_AGG_OP_COVAR_POP ||
                op == TENZZA_AGG_OP_COVAR_SAMP) {
                canExtNoSpec = false;
                break;
            }
        }
        if (canExtNoSpec) return m8::evalAggExt(input, plan, nullptr, out, device);
    }
    return rc;
}

static int32_t evalAggBasic(const TenzzaTableDesc *input, const TenzzaAggPlanDesc *plan,
                            TenzzaAggResultDesc *out, int32_t device) {
    if (!input || !plan || !out || device) return invalid;
    return tenzza_agg_eval_fused(input, plan, nullptr, out, device);
}

extern "C" int32_t tenzza_agg_eval_ext(const TenzzaTableDesc *input, const TenzzaAggPlanDesc *plan,
                                       const TenzzaAggExtSpec *extSpecs, TenzzaAggResultDesc *out, int32_t device) {
    if (!input || !plan || !out || device) return invalid;
    bool needsExt = false;
    if (plan->aggs && plan->num_aggs <= TENZZA_AGG_MAX_AGGS) {
        for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
            const int32_t op = plan->aggs[a].agg_op;
            if (!((op >= TENZZA_AGG_OP_COUNT_STAR && op <= TENZZA_AGG_OP_COUNT_DISTINCT) ||
                  (op >= TENZZA_AGG_OP_BOOL_AND && op <= TENZZA_AGG_OP_BIT_XOR) ||
                  (op >= TENZZA_AGG_OP_FIRST && op <= TENZZA_AGG_OP_LAST) ||
                  op == TENZZA_AGG_OP_AVG_CHECKED_I128 || op == TENZZA_AGG_OP_SUM_CHECKED_I128)) {
                needsExt = true;
                break;
            }
        }
    }
    if (needsExt) return m8::evalAggExt(input, plan, extSpecs, out, device);
    int32_t rc = tenzza_agg_eval(input, plan, out, device);
    bool hasValTransform = false;
    if (plan->aggs && plan->num_aggs <= TENZZA_AGG_MAX_AGGS) {
        for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
            if (plan->aggs[a].val_transform != 0u) { hasValTransform = true; break; }
        }
    }
    if (rc == unsupported && !hasValTransform) return m8::evalAggExt(input, plan, extSpecs, out, device);
    return rc;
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
                if (!bData.allocate(std::max<uint64_t>(1, n) * elemW, matScratch)) return allocation;
                flatCol.d_data = bData.ptr;
                if (gatherSrc.d_valid_bits || gatherAllowNull) {
                    matBufs.emplace_back(); auto &bValid = matBufs.back();
                    if (!bValid.allocate(((n + 63) / 64) * 8ull, matScratch)) return allocation;
                    flatCol.d_valid_bits = static_cast<uint64_t *>(bValid.ptr);
                } else {
                    flatCol.d_valid_bits = nullptr;
                }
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
    if (!fusion && !work.has_limit && table.row_count <= 16384ull) {
        int smallRc = m8::tryUmaSmallAgg(table, work, *out);
        if (smallRc <= 0) return smallRc;
    }
    const bool disableSpec = aggSpecializationsDisabled(work, fusion);
    if (!disableSpec && !work.num_keys) {
        int jrc = m8::jitEvalFusedAggUngrouped(table, work, fusion, nullptr, 0u, *out);
        if (jrc <= 0) return jrc;
    } else if (!disableSpec && work.num_keys <= 4u && !work.has_limit &&
               (work.ndv_hint == 0ull || work.ndv_hint <= 1024ull) &&
               !keysSampleHighCard(table, work, fusion, 230u)) {
        bool anySub = false;
        bool anyKeyExpr = false;
        for (U32 k = 0; k < work.num_keys; ++k) {
            bool isExprK = work.keys[k].is_expr || (fusion && fusion->key_progs_or_null && fusion->key_progs_or_null[k] != nullptr);
            if (isExprK) anyKeyExpr = true;
            else if (work.keys[k].col_idx < isCanonDictKey.size() && isCanonDictKey[work.keys[k].col_idx]) anySub = true;
        }
        if (!anySub || !out->out_key_cols) {
            int jrc = m8::jitEvalFusedAggGrouped(table, work, fusion, nullptr, 0u, *out);
            if (jrc <= 0) return jrc;
        } else if (!anyKeyExpr) {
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
    Buffer mask;
    if (fusion && fusion->filter_prog_or_null) {
        if (fusion->filter_prog_or_null->output_dtype != TENZZA_DTYPE_BOOL) return invalid;
        U32 rows = U32(table.row_count), words = (rows + 63) / 64;
        if (!mask.allocate(std::max<size_t>(8u, words * 8ull), scratch)) return allocation;
        if (rows) {
            const Column *fSrc = fusion->filter_cols_or_null ? fusion->filter_cols_or_null : input->cols;
            const U32 fCnt = fusion->filter_cols_or_null ? fusion->num_filter_cols : input->num_cols;
            int brc = tenzza_expr_eval_bitmask_sip(fusion->filter_prog_or_null, fSrc, fCnt, rows,
                                                   work.d_global_filter_bitmask_or_null, nullptr, 0u,
                                                   static_cast<uint64_t *>(mask.ptr), nullptr, device);
            if (brc != TENZZA_EXPR_OK) {
                return brc == TENZZA_EXPR_ERR_UNSUPPORTED ? unsupported : launch;
            }
        }
        work.d_global_filter_bitmask_or_null = static_cast<uint64_t *>(mask.ptr);
    }
    // Compact low-selectivity global filter bitmask BEFORE materializing agg/key expressions!
    // Avoids allocating & evaluating large temporary expression buffers over full-table inputs when filter selectivity is low.
    std::deque<Buffer> compactBufs;
    std::vector<Column> compactAggColsStore;
    std::vector<const Column *> compactAggColPtrs;
    std::vector<U32> compactAggColCnts;
    TenzzaAggFusedExprInput compactFusion{};
    if (work.d_global_filter_bitmask_or_null && table.row_count >= 524288ull && !out->d_rep_row_ids_out) {
        bool anyAggExpr = false;
        bool canCompact = true;
        for (U32 k = 0u; k < work.num_keys; ++k) {
            if (work.keys[k].is_expr || (fusion && fusion->key_progs_or_null && fusion->key_progs_or_null[k])) {
                canCompact = false;
            }
        }
        for (U32 a = 0u; a < work.num_aggs; ++a) {
            const auto &ag = plan->aggs[a];
            if (ag.has_filter_mask) { canCompact = false; break; }
            auto prog = (fusion && fusion->agg_progs_or_null) ? fusion->agg_progs_or_null[a] : nullptr;
            if (prog || ag.has_expr_input) anyAggExpr = true;
        }
        if (anyAggExpr && canCompact) {
            if (m8::isPtrPending(work.d_global_filter_bitmask_or_null) && !m8::flush()) return launch;
            const uint64_t rows = table.row_count;
            const auto *gm = work.d_global_filter_bitmask_or_null;
            const size_t fullW = size_t(rows >> 6u);
            uint64_t effRows = 0ull;
            for (size_t w = 0u; w < fullW; ++w) effRows += uint64_t(__builtin_popcountll(gm[w]));
            if (rows & 63ull) effRows += uint64_t(__builtin_popcountll(gm[fullW] & ((1ull << (rows & 63ull)) - 1ull)));
            if (effRows == 0ull) {
                out->out_num_groups = 0ull;
                out->executed_variant = TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED;
                if (work.has_limit && work.num_keys > 0u) {
                    if (work.order_by_agg_idx == UINT32_MAX &&
                        (work.variant_hint == TENZZA_AGG_VARIANT_AUTO ||
                         work.variant_hint == TENZZA_AGG_VARIANT_A8_UNORDERED_LIMIT)) {
                        out->executed_variant = TENZZA_AGG_VARIANT_A8_UNORDERED_LIMIT;
                    } else if (work.order_by_agg_idx != UINT32_MAX &&
                               (work.variant_hint == TENZZA_AGG_VARIANT_AUTO ||
                                work.variant_hint == TENZZA_AGG_VARIANT_A7_BLOOM_TOPK)) {
                        out->executed_variant = TENZZA_AGG_VARIANT_A7_BLOOM_TOPK;
                    }
                }
                for (U32 k = 0u; out->out_key_cols && k < work.num_keys; ++k) out->out_key_cols[k].row_count = 0ull;
                for (U32 a = 0u; a < work.num_aggs; ++a) out->out_agg_cols[a].row_count = 0ull;
                return 0;
            }
            if (effRows * 4ull <= rows) {
                Buffer rowIdsBuf;
                if (!rowIdsBuf.allocate(size_t(effRows) * 4u, scratch)) return allocation;
                auto *ridsW = static_cast<int32_t *>(rowIdsBuf.ptr);
                uint64_t outCnt = 0ull;
                const size_t totalW = size_t((rows + 63ull) >> 6u);
                for (size_t w = 0u; w < totalW; ++w) {
                    uint64_t bits = gm[w];
                    if (w == fullW && (rows & 63ull)) bits &= ((1ull << (rows & 63ull)) - 1ull);
                    const uint32_t baseR = uint32_t(w << 6u);
                    while (bits) {
                        ridsW[outCnt++] = int32_t(baseR + uint32_t(__builtin_ctzll(bits)));
                        bits &= (bits - 1ull);
                    }
                }
                if (outCnt == effRows) {
                    const auto *rids = static_cast<const int32_t *>(rowIdsBuf.ptr);
                    auto gatherOne = [&](const Column &orig, Column &dst) -> bool {
                        Column src = orig;
                        if (src.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF && !src.d_indexed_row_ids) {
                            auto p = m8::pinFixed(src);
                            if (!p) return false;
                            pins.push_back(std::move(p));
                        }
                        if (src.storage_kind != TENZZA_STORAGE_FLAT || src.d_indexed_row_ids ||
                            src.dtype == TENZZA_DTYPE_VARCHAR) {
                            return false;
                        }
                        static constexpr U32 kEw[] = {1,2,4,8,1,2,4,8,4,8,1,0,16};
                        size_t ew = (src.dtype >= 0 && src.dtype <= TENZZA_DTYPE_I128) ? kEw[src.dtype] : 0u;
                        if (!ew) return false;
                        compactBufs.emplace_back();
                        auto &db = compactBufs.back();
                        if (!db.allocate(size_t(effRows) * ew, scratch)) return false;
                        dst = {};
                        dst.dtype = src.dtype;
                        dst.storage_kind = TENZZA_STORAGE_FLAT;
                        dst.row_count = effRows;
                        dst.byte_count = effRows * ew;
                        dst.d_data = db.ptr;
                        if (src.d_valid_bits) {
                            compactBufs.emplace_back();
                            auto &vb = compactBufs.back();
                            if (!vb.allocate(((size_t(effRows) + 63u) / 64u) * 8u, scratch)) return false;
                            dst.d_valid_bits = static_cast<uint64_t *>(vb.ptr);
                        }
                        return tenzza_prim_gather(&src, rids, effRows, 0, &dst, device) == 0;
                    };
                    bool gOk = true;
                    std::vector<Column> newCols(columns.size());
                    std::vector<bool> gathered(columns.size(), false);
                    for (U32 k = 0u; k < work.num_keys && gOk; ++k) {
                        U32 ci = plan->keys[k].col_idx;
                        if (ci < columns.size() && !gathered[ci]) {
                            gOk = gatherOne(columns[ci], newCols[ci]);
                            gathered[ci] = true;
                        }
                    }
                    for (U32 a = 0u; a < work.num_aggs && gOk; ++a) {
                        const auto &ag = plan->aggs[a];
                        auto prog = (fusion && fusion->agg_progs_or_null) ? fusion->agg_progs_or_null[a] : nullptr;
                        if (!prog && !ag.has_expr_input && ag.agg_op != TENZZA_AGG_OP_COUNT_STAR &&
                            ag.value_col_idx < columns.size() && !gathered[ag.value_col_idx]) {
                            gOk = gatherOne(columns[ag.value_col_idx], newCols[ag.value_col_idx]);
                            gathered[ag.value_col_idx] = true;
                        }
                    }
                    if (gOk && fusion && fusion->agg_progs_or_null) {
                        compactFusion = *fusion;
                        compactFusion.filter_prog_or_null = nullptr;
                        compactAggColPtrs.assign(work.num_aggs, nullptr);
                        compactAggColCnts.assign(work.num_aggs, 0u);
                        std::vector<size_t> starts(work.num_aggs, 0u);
                        for (U32 a = 0u; a < work.num_aggs && gOk; ++a) {
                            auto prog = fusion->agg_progs_or_null[a];
                            if (!prog) continue;
                            const Column *eSrc = (fusion->agg_prog_cols_or_null && fusion->agg_prog_cols_or_null[a])
                                                     ? fusion->agg_prog_cols_or_null[a]
                                                     : input->cols;
                            const U32 eCnt = (fusion->agg_prog_cols_or_null && fusion->agg_prog_cols_or_null[a] &&
                                              fusion->agg_prog_num_cols_or_null)
                                                 ? fusion->agg_prog_num_cols_or_null[a]
                                                 : input->num_cols;
                            starts[a] = compactAggColsStore.size();
                            compactAggColCnts[a] = eCnt;
                            for (U32 c = 0u; c < eCnt && gOk; ++c) {
                                bool used = false;
                                for (U32 pc = 0u; pc < prog->num_instructions; ++pc) {
                                    if (prog->instructions[pc].opcode == TENZZA_EOP_COLUMN &&
                                        prog->instructions[pc].src0_reg == c) { used = true; break; }
                                }
                                Column gc{};
                                if (used) gOk = gatherOne(eSrc[c], gc);
                                compactAggColsStore.push_back(gc);
                            }
                        }
                        if (gOk) {
                            for (U32 a = 0u; a < work.num_aggs; ++a) {
                                if (compactAggColCnts[a]) {
                                    compactAggColPtrs[a] = compactAggColsStore.data() + starts[a];
                                }
                            }
                            compactFusion.agg_prog_cols_or_null = compactAggColPtrs.data();
                            compactFusion.agg_prog_num_cols_or_null = compactAggColCnts.data();
                        }
                    } else if (gOk) {
                        for (U32 a = 0u; a < work.num_aggs && gOk; ++a) {
                            const auto &ag = plan->aggs[a];
                            if (!ag.has_expr_input || !ag.expr_input_or_null) continue;
                            for (U32 pc = 0u; pc < ag.expr_input_or_null->num_instructions && gOk; ++pc) {
                                if (ag.expr_input_or_null->instructions[pc].opcode == TENZZA_EOP_COLUMN) {
                                    U32 ci = ag.expr_input_or_null->instructions[pc].src0_reg;
                                    if (ci < columns.size() && !gathered[ci]) {
                                        gOk = gatherOne(columns[ci], newCols[ci]);
                                        gathered[ci] = true;
                                    }
                                }
                            }
                        }
                    }
                    if (gOk) {
                        for (size_t c = 0u; c < columns.size(); ++c) {
                            if (gathered[c]) columns[c] = newCols[c];
                        }
                        table.row_count = effRows;
                        table.cols = columns.data();
                        work.d_global_filter_bitmask_or_null = nullptr;
                        if (fusion && fusion->agg_progs_or_null) fusion = &compactFusion;
                    }
                }
            }
        }
    }
    if (!disableSpec && work.num_keys >= 1u && work.num_keys <= 3u && table.row_count >= 65536ull) {
        bool anyKE = false;
        for (U32 k = 0; k < work.num_keys; ++k) {
            if (work.keys[k].is_expr || (fusion && fusion->key_progs_or_null && fusion->key_progs_or_null[k])) anyKE = true;
        }
        if (anyKE) {
            int l2fRc = m8::tryL2RadixFusedAgg(table, work, fusion, *out);
            if (l2fRc <= 0) return l2fRc;
        }
    }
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
            const Column *eSrc = src ? src : table.cols;
            const U32 eCnt = src ? count : table.num_cols;
            int rc = (m8::specializationsDisabled(prog) ||
                      (table.row_count <= 16384ull && !m8::shaderValidationEnabled()))
                         ? 1
                         : m8::jitEvalExpr(prog, eSrc, eCnt, nullptr, 0u,
                                           work.d_global_filter_bitmask_or_null, &result);
            if (rc > 0) {
                rc = tenzza_expr_eval_vm(prog, eSrc, eCnt, nullptr, 0, &result, device);
            }
            if (rc) return rc == TENZZA_EXPR_ERR_UNSUPPORTED ? unsupported : launch;
        }
        if (table.row_count && result.d_valid_bits) {
            if (m8::isPtrPending(result.d_valid_bits) && !m8::flush()) return launch;
            const size_t fullW = size_t(table.row_count >> 6u);
            const auto *vb = result.d_valid_bits;
            bool allValid = true;
            for (size_t w = 0u; w < fullW; ++w) {
                if (vb[w] != ~0ull) { allValid = false; break; }
            }
            if (allValid && (table.row_count & 63ull)) {
                const uint64_t tailMask = (1ull << (table.row_count & 63ull)) - 1ull;
                if ((vb[fullW] & tailMask) != tailMask) allValid = false;
            }
            if (allValid) result.d_valid_bits = nullptr;
        }
        index = U32(columns.size());
        columns.push_back(result);
        return 0;
    };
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
    auto applyLimitVariant = [&](TenzzaAggResultDesc &res) {
        if (work.has_limit && work.num_keys > 0u) {
            const bool hasOrderBy = (work.order_by_agg_idx != UINT32_MAX);
            if (!hasOrderBy &&
                (work.variant_hint == TENZZA_AGG_VARIANT_AUTO ||
                 work.variant_hint == TENZZA_AGG_VARIANT_A8_UNORDERED_LIMIT)) {
                res.executed_variant = TENZZA_AGG_VARIANT_A8_UNORDERED_LIMIT;
            } else if (hasOrderBy &&
                       (work.variant_hint == TENZZA_AGG_VARIANT_AUTO ||
                        work.variant_hint == TENZZA_AGG_VARIANT_A7_BLOOM_TOPK)) {
                res.executed_variant = TENZZA_AGG_VARIANT_A7_BLOOM_TOPK;
            }
        }
    };
    if (!hasSubstitutedDictKey || !out->out_key_cols) {
        int status = evaluate(table, work, *out);
        if (!status) {
            applyLimitVariant(*out);
            out->peak_scratch_bytes += scratch;
        }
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
    applyLimitVariant(subOut);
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
    if (!sip_bloom_or_null) {
        return tenzza_agg_eval_fused(input, plan, fusion, out, device);
    }
    if (sip_key_col_idx >= input->num_cols) return invalid;
    const bool emptyBuildSip = (sip_bloom_or_null->build_row_count == 0ull);
    if (!emptyBuildSip && (!sip_bloom_or_null->d_bloom_words || sip_bloom_or_null->num_blocks == 0u)) {
        return invalid;
    }

    const bool disableSpec = aggSpecializationsDisabled(*plan, fusion);
    // Fast path: single-pass Metal 4 JIT with inline SIP Bloom probe (non-empty build)
    if (!emptyBuildSip && !disableSpec && !plan->num_keys) {
        int jrc = m8::jitEvalFusedAggUngrouped(*input, *plan, fusion, sip_bloom_or_null, sip_key_col_idx, *out);
        if (jrc <= 0) return jrc;
    } else if (!emptyBuildSip && !disableSpec && plan->num_keys <= 4u && !plan->has_limit) {
        int jrc = m8::jitEvalFusedAggGrouped(*input, *plan, fusion, sip_bloom_or_null, sip_key_col_idx, *out);
        if (jrc <= 0) return jrc;
    }

    // General fallback: materialize SIP Bloom bitmask (or all-zero for empty build) and intersect with global filter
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
    if (brc == TENZZA_JOIN_ERR_NON_BINARY_COLLATION) return TENZZA_AGG_ERR_NON_BINARY_COLLATION;
    if (brc != 0) return launch;

    TenzzaAggPlanDesc work = *plan;
    work.d_global_filter_bitmask_or_null = static_cast<const uint64_t *>(sipMask.ptr);
    int rc = tenzza_agg_eval_fused(input, &work, fusion, out, device);
    if (!rc) out->peak_scratch_bytes += scratch;
    return rc;
} catch (...) {
    return allocation;
}

// tenzza_agg_l2_radix_bitmask_eval implemented in metal_agg_fast.mm
