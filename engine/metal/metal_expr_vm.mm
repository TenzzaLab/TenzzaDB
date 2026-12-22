#include "metal_context.hpp"
#include "metal_jit_compiler.hpp"
#include "tenzza_join_api.h"
#include "metal_memory.hpp"
#include "metal_varchar_store.hpp"
#include <memory>
#include <vector>
#include "tenzza_expr_api.h"
#include "tenzza_primitives_api.h"
#include "../expr/expr_cast_spec.hpp"
#include <algorithm>
#include <cstring>

extern "C" uint32_t tenzza_expr_abi_version() { return TENZZA_EXPR_ABI_VERSION; }

namespace {
struct VmColumn {
    uint64_t data, validity, offsets, lengths, bytes, codes, dictValid;
    uint32_t type, rows;
};
struct VmParams {
    TenzzaExprProgramDesc program;
    uint32_t rows, base, mode, target, width, scale, output, options;
};
static_assert(sizeof(VmColumn) == 64 && sizeof(VmParams) == 1904);
static_assert(offsetof(TenzzaExprProgramDesc, instructions) == 336);

struct Scratch {
    void *ptr = nullptr;
    bool allocate(size_t bytes) { return !tenzza_device_alloc(bytes, &ptr, 0) && ptr; }
    ~Scratch() { if (ptr) tenzza_device_free(ptr, 0); }
};

bool spans(const void *ptr, size_t bytes) {
    uint64_t addr = 0;
    return m8::resolveSpan(ptr, bytes, addr);
}

constexpr unsigned widths[] = {1, 2, 4, 8, 1, 2, 4, 8, 4, 8, 1, 0, 16};

bool buildDirectColumn(const TenzzaColumnView &orig, VmColumn &desc,
                       std::vector<std::shared_ptr<const void>> &pins) {
    if (orig.dtype < 0 || orig.dtype > TENZZA_DTYPE_I128 || orig.row_count > UINT32_MAX ||
        orig.d_indexed_row_ids) return false;
    TenzzaColumnView src = orig;
    if (src.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF) {
        auto p = m8::pinFixed(src);
        if (!p) return false;
        pins.push_back(std::move(p));
    } else if ((src.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF || src.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF)) {
        auto p = m8::pinVarchar(src);
        if (!p) return false;
        m8::fillVarcharView(*p, src);
        pins.push_back(std::move(p));
    }
    const bool isDict = src.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT &&
                        src.dtype == TENZZA_DTYPE_VARCHAR && src.d_dict_codes != nullptr;
    if (src.storage_kind != TENZZA_STORAGE_FLAT && !isDict) return false;
    desc = {};
    desc.rows = uint32_t(src.row_count);
    desc.type = uint32_t(src.dtype);
    const size_t rows = src.row_count;
    const bool text = src.dtype == TENZZA_DTYPE_VARCHAR;
    desc.bytes = text ? src.byte_count : rows * widths[src.dtype];
    if (text && desc.bytes > UINT32_MAX) return false;
    if (!m8::resolveSpan(src.d_data, desc.bytes, desc.data)) return false;
    if (src.d_valid_bits && !m8::resolveSpan(src.d_valid_bits, ((rows + 63) / 64) * 8, desc.validity))
        return false;
    if (isDict) {
        const size_t card = src.dict_cardinality;
        if (rows && !m8::resolveSpan(src.d_dict_codes, rows * 4, desc.codes)) return false;
        if (card && !m8::resolveSpan(src.d_offs, (card + !src.d_lens) * 4, desc.offsets)) return false;
        if (card && src.d_lens && !m8::resolveSpan(src.d_lens, card * 4, desc.lengths)) return false;
        if (card && src.d_dict_valid_bits &&
            !m8::resolveSpan(src.d_dict_valid_bits, ((card + 63) / 64) * 8, desc.dictValid)) return false;
    } else if (text && rows) {
        if (!m8::resolveSpan(src.d_offs, (rows + !src.d_lens) * 4, desc.offsets)) return false;
        if (src.d_lens && !m8::resolveSpan(src.d_lens, rows * 4, desc.lengths)) return false;
    }
    return true;
}

int validate(const TenzzaExprProgramDesc &prog, const TenzzaColumnView *inputs, unsigned count,
             unsigned predicates, unsigned limit, bool *needed) {
    if (prog.collation_is_non_binary) return TENZZA_EXPR_ERR_NON_BINARY_COLLATION;
    if (prog.num_instructions > 64 || prog.max_live_regs > limit || prog.num_string_lits > 16 ||
        prog.string_pool_bytes > 256) return TENZZA_EXPR_ERR_PROGRAM_TOO_LARGE;
    if (!prog.num_instructions || prog.output_reg >= limit || prog.num_inputs > count)
        return TENZZA_EXPR_ERR_INVALID_ARG;
    int types[64];
    std::fill_n(types, 64, -1);
    auto defined = [&](unsigned reg) { return reg < limit && types[reg] >= 0; };
    for (unsigned pc = 0; pc < prog.num_instructions; ++pc) {
        const auto &ins = prog.instructions[pc];
        const unsigned op = ins.opcode, first = ins.src0_reg, second = ins.src1_reg;
        if (ins.dst_reg >= limit || ins.result_type > TENZZA_DTYPE_I128 || !op || op > 87)
            return TENZZA_EXPR_ERR_INVALID_ARG;
        if (op == TENZZA_EOP_COLUMN) {
            if (first >= count || inputs[first].dtype != ins.result_type) return TENZZA_EXPR_ERR_INVALID_ARG;
            needed[first] = true;
        } else if (op == TENZZA_EOP_CONSTANT || op == TENZZA_EOP_STRING_SLICE_LIT) {
            if (op == TENZZA_EOP_STRING_SLICE_LIT && ins.result_type != TENZZA_DTYPE_VARCHAR)
                return TENZZA_EXPR_ERR_INVALID_ARG;
            if (ins.result_type == TENZZA_DTYPE_VARCHAR && !(ins.flags & 1)) {
                if (first >= prog.num_string_lits) return TENZZA_EXPR_ERR_INVALID_ARG;
                auto lit = prog.string_lits[first];
                if (lit.offset + lit.length > int(prog.string_pool_bytes)) return TENZZA_EXPR_ERR_INVALID_ARG;
            }
        } else if (op == TENZZA_EOP_STRING_PRED_REF) {
            if (first >= predicates || ins.result_type != TENZZA_DTYPE_BOOL) return TENZZA_EXPR_ERR_INVALID_ARG;
        } else {
            if ((op >= 61 && op <= 65) || op == 83 || op == 84 || op == 85 || op == 34)
                return TENZZA_EXPR_ERR_UNSUPPORTED;
            const bool binary = (op >= 3 && op <= 14) || op == 17 || (op >= 21 && op <= 31 && op != 24) ||
                                (op >= 66 && op <= 75 && op != 73) || op == 82 || op >= 86;
            if (!defined(first) || (binary && !defined(second)) ||
                ((op == 17 || op == 82) && !defined(ins.src2_reg))) return TENZZA_EXPR_ERR_INVALID_ARG;
            if ((op == 16 || op == 76) && (ins.flags & 8)) {
                if (!tenzza::expr::cast::ValidSpec(ins.imm_u64, types[first], ins.result_type))
                    return TENZZA_EXPR_ERR_INVALID_ARG;
                if ((ins.imm_u64 & 255) > 1 || ((ins.imm_u64 >> 8) & 255) > 1)
                    return TENZZA_EXPR_ERR_UNSUPPORTED;
            }
            if ((op == 27 || op == 28 || (op >= 21 && op <= 23) || (op >= 29 && op <= 31) || op >= 86) &&
                (ins.result_type == 8 || ins.result_type == 9 || types[first] == 8 || types[first] == 9 ||
                 types[second] == 8 || types[second] == 9)) return TENZZA_EXPR_ERR_UNSUPPORTED;
            if ((op == 59 && ins.imm_i64 != 0) || (op >= 68 && op <= 73 && ins.result_type >= 8))
                return TENZZA_EXPR_ERR_UNSUPPORTED;
            const bool text = types[first] == 11 || (binary && types[second] == 11) || ins.result_type == 11 ||
                              ((op == 17 || op == 82) && types[ins.src2_reg] == 11);
            if (text) {
                if (op == 17) {
                    if (types[second] != 11 || types[ins.src2_reg] != 11 || ins.result_type != 11)
                        return TENZZA_EXPR_ERR_UNSUPPORTED;
                } else if (op == 24 || op == 25 || op == 26 || op == 66 || op == 67) {
                    if (types[first] != 11 || (binary && types[second] != 11) || ins.result_type != 11)
                        return TENZZA_EXPR_ERR_UNSUPPORTED;
                } else if (op == 35 || op == 36 || (op >= 7 && op <= 12) || op == 74 || op == 75) {
                    if (ins.result_type != 10 || (binary && (types[first] != 11 || types[second] != 11)))
                        return TENZZA_EXPR_ERR_UNSUPPORTED;
                } else return TENZZA_EXPR_ERR_UNSUPPORTED;
            }
        }
        types[ins.dst_reg] = ins.result_type;
    }
    return types[prog.output_reg] == prog.output_dtype ? TENZZA_EXPR_OK : TENZZA_EXPR_ERR_INVALID_ARG;
}

int run(VmParams &args, const TenzzaColumnView *inputs, unsigned count, const bool *needed,
        const uint8_t *predicates, TenzzaColumnView *out, bool tiled) {
    const size_t rows = args.rows;
    if (out->storage_kind != TENZZA_STORAGE_FLAT || out->dtype < 0 || out->dtype > 12 ||
        (out->row_count && out->row_count != rows)) return TENZZA_EXPR_ERR_INVALID_ARG;
    args.output = out->dtype;
    const bool text = out->dtype == TENZZA_DTYPE_VARCHAR;
    const size_t maskBytes = ((rows + 63) / 64) * 8;
    if (!rows) {
        if (text && out->d_offs) {
            if (!spans(out->d_offs, sizeof(uint32_t))) return TENZZA_EXPR_ERR_INVALID_ARG;
            out->d_offs[0] = 0;
        }
        if (text) out->byte_count = 0;
        out->row_count = out->has_nulls = 0;
        return TENZZA_EXPR_OK;
    }
    if (!spans(out->d_data, rows * widths[out->dtype]) ||
        (out->d_valid_bits && !spans(out->d_valid_bits, maskBytes)) ||
        (text && (!spans(out->d_offs, (rows + 1) * 4) || !spans(out->d_lens, rows * 4))))
        return TENZZA_EXPR_ERR_INVALID_ARG;
    Scratch colDesc, flags, slices;
    unsigned maxCol = 0;
    for (unsigned index = 0; index < count; ++index)
        if (needed[index]) maxCol = index + 1;
    if (!colDesc.allocate(std::max<size_t>(1, maxCol) * sizeof(VmColumn))) return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    auto *cols = static_cast<VmColumn *>(colDesc.ptr);
    if (maxCol) std::memset(cols, 0, maxCol * sizeof(VmColumn));
    std::vector<std::shared_ptr<const void>> pins;
    for (unsigned index = 0; index < count; ++index) {
        if (!needed[index]) continue;
        if ((args.mode != 1 && inputs[index].row_count != rows) || !buildDirectColumn(inputs[index], cols[index], pins))
            return TENZZA_EXPR_ERR_UNSUPPORTED;
    }
    if (!flags.allocate(4) || (text && !slices.allocate(rows * 16))) return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    auto *status = static_cast<uint32_t *>(flags.ptr);
    *status = 0;
    args.options |= out->d_valid_bits ? 4u : 0u;
    args.base = 0;
    const char *kernelName = tiled ? "expr_tile" : "expr_vm";
    const size_t gridThreads = ((rows + 255u) / 256u) * 256u;
    if (!m8::dispatch(kernelName, gridThreads,
            {colDesc.ptr, predicates, text ? slices.ptr : out->d_data, out->d_valid_bits,
             flags.ptr, text ? out->d_lens : nullptr}, &args, sizeof(args)))
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    if (*status & 1) return TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE;
    if (*status & 8) return TENZZA_EXPR_ERR_INVALID_ARG;
    if (text) {
        TenzzaColumnView lengths{}, offsets{};
        lengths.dtype = offsets.dtype = TENZZA_DTYPE_U32;
        lengths.row_count = offsets.row_count = rows;
        lengths.d_data = out->d_lens;
        offsets.d_data = out->d_offs;
        if (tenzza_prim_prefix_sum(&lengths, nullptr, 1, &offsets, 0)) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        uint64_t total = uint64_t(out->d_offs[rows - 1]) + out->d_lens[rows - 1];
        if (total > UINT32_MAX || (out->byte_count && total > out->byte_count) || !spans(out->d_data, total))
            return TENZZA_EXPR_ERR_BUFFER_TOO_SMALL;
        out->d_offs[rows] = total;
        if (!m8::dispatch("expr_copy", rows, {slices.ptr, out->d_offs, out->d_data, flags.ptr},
                          &args, sizeof(args))) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        if (*status & 8) return TENZZA_EXPR_ERR_BUFFER_TOO_SMALL;
        out->byte_count = total;
    }
    out->row_count = rows;
    out->has_nulls = (*status & 2) != 0;
    return TENZZA_EXPR_OK;
}

int applyExactScaledAverage(int rc, const TenzzaExprProgramDesc *prog, const TenzzaColumnView *inputs,
                            uint32_t count, uint64_t rows, TenzzaColumnView *out) {
    if (!rc && rows && count == 1 && prog->num_instructions == 3 &&
        prog->instructions[0].opcode == TENZZA_EOP_COLUMN &&
        prog->instructions[1].opcode == TENZZA_EOP_CONSTANT &&
        prog->instructions[2].opcode == TENZZA_EOP_DIVIDE && out->dtype == TENZZA_DTYPE_F64) {
        Scratch average;
        average.ptr = m8::exchangeAverage(inputs[0].d_data, nullptr);
        if (average.ptr && (!spans(average.ptr, rows * 16) || !m8::dispatch("agg_scaled_average", rows,
                {average.ptr, out->d_data}, &prog->instructions[1].imm_i64, sizeof(uint64_t))))
            return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }
    return rc;
}

int evaluate(const TenzzaExprProgramDesc *prog, const TenzzaColumnView *inputs, uint32_t count,
             const uint8_t *predicates, uint32_t numPreds, TenzzaColumnView *out, int device, bool tiled) {
    if (device || !prog || !out || (count && !inputs) || count > 256 || prog->output_dtype != out->dtype)
        return TENZZA_EXPR_ERR_INVALID_ARG;
    if (out->dtype == TENZZA_DTYPE_BOOL && !out->d_data && out->d_valid_bits && !predicates && !numPreds) {
        const uint64_t rows = count ? inputs[0].row_count : out->row_count;
        int brc = tenzza_expr_eval_bitmask_sip(prog, inputs, count, rows, nullptr,
                                               nullptr, 0u, out->d_valid_bits, nullptr, device);
        if (brc == TENZZA_EXPR_OK) {
            out->row_count = rows;
            out->has_nulls = 0u;
        }
        return brc;
    }
    TenzzaColumnView resolved[256];
    std::shared_ptr<void> pins[256];
    for (uint32_t idx = 0; idx < count; ++idx) {
        resolved[idx] = inputs[idx];
        if (resolved[idx].storage_kind != TENZZA_STORAGE_FIXED_COMP_REF || resolved[idx].d_indexed_row_ids) continue;
        pins[idx] = m8::pinFixed(resolved[idx]);
        if (!pins[idx]) return TENZZA_EXPR_ERR_INVALID_ARG;
    }
    inputs = resolved;
    const auto rows = count ? inputs[0].row_count : out->row_count;
    if (rows > UINT32_MAX || !spans(predicates, rows * numPreds)) return TENZZA_EXPR_ERR_INVALID_ARG;
    bool needed[256]{};
    int rc = validate(*prog, inputs, count, numPreds, tiled ? 64 : 16, needed);
    if (rc) return rc;
    VmParams args{};
    args.program = *prog;
    args.rows = rows;
    int jitRc = (!m8::specializationsDisabled(prog) && rows >= 1024u && out->dtype != TENZZA_DTYPE_VARCHAR)
                    ? m8::jitEvalExpr(prog, inputs, count, predicates, numPreds, nullptr, out)
                    : 1;
    rc = (jitRc <= 0) ? jitRc : run(args, inputs, count, needed, predicates, out, tiled);
    return applyExactScaledAverage(rc, prog, inputs, count, rows, out);
}
}

extern "C" int32_t tenzza_expr_eval_vm(const TenzzaExprProgramDesc *prog, const TenzzaColumnView *inputs,
    uint32_t count, const uint8_t *predicates, uint32_t numPreds, TenzzaColumnView *out, int32_t device) {
    return evaluate(prog, inputs, count, predicates, numPreds, out, device, false);
}

extern "C" int32_t tenzza_expr_eval_microtile(const TenzzaExprProgramDesc *prog, const TenzzaColumnView *inputs,
    uint32_t count, const uint8_t *predicates, uint32_t numPreds, TenzzaColumnView *out, int32_t device) {
    return evaluate(prog, inputs, count, predicates, numPreds, out, device, true);
}

extern "C" int32_t tenzza_expr_eval_in_list(const TenzzaColumnView *col, const TenzzaColumnView *list,
    uint8_t hasNull, uint8_t negate, TenzzaColumnView *out, int32_t device) {
    if (device || !col || !out || out->dtype != TENZZA_DTYPE_BOOL || col->row_count > UINT32_MAX ||
        (list && list->dtype != col->dtype)) return TENZZA_EXPR_ERR_INVALID_ARG;
    TenzzaColumnView pair[] = {*col, list ? *list : TenzzaColumnView{}};
    const bool needed[] = {true, true};
    VmParams args{};
    args.mode = 1;
    args.rows = col->row_count;
    args.options = (hasNull ? 1u : 0u) | (negate ? 2u : 0u);
    return run(args, pair, 2, needed, nullptr, out, false);
}

extern "C" int32_t tenzza_expr_eval_try_cast_varchar(const TenzzaColumnView *col, int32_t target,
    int32_t width, int32_t scale, TenzzaColumnView *out, int32_t device) {
    if (device || !col || !out || col->dtype != TENZZA_DTYPE_VARCHAR || col->row_count > UINT32_MAX)
        return TENZZA_EXPR_ERR_INVALID_ARG;
    if (target < 0 || target > 13) return TENZZA_EXPR_ERR_UNSUPPORTED;
    if (target == 13) {
        if (width < 1 || width > 18 || scale < 0 || scale > width || out->dtype < 1 || out->dtype > 3 ||
            width > (out->dtype == 1 ? 4 : out->dtype == 2 ? 9 : 18)) return TENZZA_EXPR_ERR_INVALID_ARG;
    } else if (out->dtype != (target == 11 ? 2 : target == 12 ? 3 : target)) return TENZZA_EXPR_ERR_INVALID_ARG;
    const bool needed[] = {true};
    VmParams args{};
    args.mode = 2;
    args.rows = col->row_count;
    args.target = target;
    args.width = width;
    args.scale = scale;
    return run(args, col, 1, needed, nullptr, out, false);
}

extern "C" int32_t tenzza_expr_eval_tiny_alu(const TenzzaExprProgramDesc *prog,
                                             const TenzzaColumnView *inputs,
                                             uint32_t count,
                                             const uint64_t *d_filter_bits_or_null,
                                             TenzzaColumnView *dst_out,
                                             int32_t device) {
    if (device || !prog || !dst_out || (count && !inputs) || count > 256u) {
        return TENZZA_EXPR_ERR_INVALID_ARG;
    }
    if (m8::specializationsDisabled(prog)) {
        return TENZZA_EXPR_ERR_UNSUPPORTED;
    }
    if (dst_out->dtype == TENZZA_DTYPE_BOOL && !dst_out->d_data && dst_out->d_valid_bits) {
        const uint64_t rows = count ? inputs[0].row_count : dst_out->row_count;
        int brc = tenzza_expr_eval_bitmask_sip(prog, inputs, count, rows, d_filter_bits_or_null,
                                               nullptr, 0u, dst_out->d_valid_bits, nullptr, device);
        if (brc == TENZZA_EXPR_OK) {
            dst_out->row_count = rows;
            dst_out->has_nulls = 0u;
        }
        return brc;
    }
    int rc = m8::jitEvalExpr(prog, inputs, count, nullptr, 0u, d_filter_bits_or_null, dst_out);
    if (rc <= 0) {
        const uint64_t rows = count ? inputs[0].row_count : dst_out->row_count;
        return applyExactScaledAverage(rc, prog, inputs, count, rows, dst_out);
    }
    return evaluate(prog, inputs, count, nullptr, 0u, dst_out, device, false);
}

extern "C" int32_t tenzza_expr_eval_bitmask_sip(const TenzzaExprProgramDesc *prog,
                                                const TenzzaColumnView *inputs,
                                                uint32_t count,
                                                uint64_t row_count,
                                                const uint64_t *d_in_filter_bits_or_null,
                                                const TenzzaJoinBloomFilterHandle *sip_bloom_or_null,
                                                uint32_t sip_key_col_idx,
                                                uint64_t *d_dst_bits,
                                                uint64_t *h_popcount_out_or_null,
                                                int32_t device) {
    if (device || !prog || (count && !inputs) || count > 256u || row_count > UINT32_MAX ||
        prog->output_dtype != TENZZA_DTYPE_BOOL || (row_count && !d_dst_bits)) {
        return TENZZA_EXPR_ERR_INVALID_ARG;
    }
    if (h_popcount_out_or_null) *h_popcount_out_or_null = 0ull;
    if (!row_count) return TENZZA_EXPR_OK;

    int jrc = m8::specializationsDisabled(prog)
                  ? 1
                  : m8::jitEvalBitmask(prog, inputs, count, row_count, d_in_filter_bits_or_null,
                                       sip_bloom_or_null, sip_key_col_idx, d_dst_bits, h_popcount_out_or_null);
    if (jrc <= 0) return jrc;

    // General fallback: evaluate VM -> pack bool to bitmask -> intersect input & SIP bloom masks
    const size_t maskBytes = ((row_count + 63ull) / 64ull) * 8ull;
    Scratch boolBuf, valBuf, sipBuf;
    if (!boolBuf.allocate(row_count) || !valBuf.allocate(maskBytes)) {
        return TENZZA_EXPR_ERR_DEVICE_ALLOC;
    }
    TenzzaColumnView tmp{};
    tmp.dtype = TENZZA_DTYPE_BOOL;
    tmp.storage_kind = TENZZA_STORAGE_FLAT;
    tmp.row_count = row_count;
    tmp.d_data = boolBuf.ptr;
    tmp.d_valid_bits = static_cast<uint64_t *>(valBuf.ptr);
    int rc = evaluate(prog, inputs, count, nullptr, 0u, &tmp, device, false);
    if (rc != TENZZA_EXPR_OK) return rc;

    if (tenzza_prim_pack_bool_to_bitmask(static_cast<const uint8_t *>(boolBuf.ptr),
                                         tmp.d_valid_bits, d_in_filter_bits_or_null,
                                         row_count, d_dst_bits, 0u, device) != 0) {
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    }

    const uint64_t words = (row_count + 63ull) / 64ull;
    const bool hasSip = sip_bloom_or_null && sip_bloom_or_null->d_bloom_words &&
                        sip_bloom_or_null->num_blocks > 0u;
    if (hasSip) {
        if (sip_key_col_idx >= count) return TENZZA_EXPR_ERR_INVALID_ARG;
        if (!sipBuf.allocate(maskBytes)) return TENZZA_EXPR_ERR_DEVICE_ALLOC;
        TenzzaTableDesc tbl{};
        tbl.cols = inputs;
        tbl.num_cols = count;
        tbl.row_count = row_count;
        TenzzaJoinKeySpec ks{};
        ks.build_col_idx = sip_key_col_idx;
        ks.probe_col_idx = sip_key_col_idx;
        int brc = tenzza_join_bloom_probe_bitmask(sip_bloom_or_null, &tbl, &ks, 1u,
                                                  d_in_filter_bits_or_null,
                                                  static_cast<uint64_t *>(sipBuf.ptr), nullptr, device);
        if (brc != 0) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        m8::flush();
        const auto *sbits = static_cast<const uint64_t *>(sipBuf.ptr);
        for (uint64_t w = 0; w < words; ++w) d_dst_bits[w] &= sbits[w];
    } else if (d_in_filter_bits_or_null) {
        m8::flush();
        for (uint64_t w = 0; w < words; ++w) d_dst_bits[w] &= d_in_filter_bits_or_null[w];
    } else {
        m8::flush();
    }

    if (h_popcount_out_or_null) {
        uint64_t pop = 0ull;
        const uint64_t full = row_count / 64ull;
        for (uint64_t w = 0; w < full; ++w) pop += static_cast<uint64_t>(__builtin_popcountll(d_dst_bits[w]));
        const uint64_t rem = row_count & 63ull;
        if (rem) {
            const uint64_t tailMask = (1ull << rem) - 1ull;
            d_dst_bits[full] &= tailMask;
            pop += static_cast<uint64_t>(__builtin_popcountll(d_dst_bits[full]));
        }
        *h_popcount_out_or_null = pop;
    }
    return TENZZA_EXPR_OK;
}
