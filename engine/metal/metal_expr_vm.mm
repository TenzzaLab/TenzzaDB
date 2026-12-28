// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// Nullable interval parsing changes are licensed under LicenseRef-MITNAR-1.0.
// Expression error diagnostics: MITNAR-1.0, TenzzaLab 2026.
#include "metal_context.hpp"
#include "../common/try_evaluation.hpp"
#include "../common/semantics/interval_parse.hpp"
#include "metal_jit_compiler.hpp"
#include "tenzza_join_api.h"
#include "metal_memory.hpp"
#include "metal_varchar_store.hpp"
#include <memory>
#include <vector>
#include "tenzza_expr_api.h"
#include "tenzza_primitives_api.h"
#include "../expr/expr_cast_spec.hpp"
#include "../common/semantics/exact_avg.hpp"
#include "../runtime/duckdb_semantics.hpp"
#include <algorithm>
#include <cstring>

namespace tenzza::m8 {
int32_t evalIntervalTryCast(const TenzzaColumnView &, TenzzaColumnView &);
int32_t evalScalarTextTryCast(const TenzzaColumnView &, int32_t, TenzzaColumnView &);
}
namespace m8 {
int tryUmaSmallExpr(const TenzzaExprProgramDesc *, const TenzzaColumnView *, uint32_t, const uint64_t *, TenzzaColumnView *);
int tryUmaSmallBitmask(const TenzzaExprProgramDesc *, const TenzzaColumnView *, uint32_t, uint64_t, const uint64_t *, const TenzzaJoinBloomFilterHandle *, uint32_t, uint64_t *, uint64_t *);
}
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
            if ((op >= 61 && op <= 65) || op == 34)
                return TENZZA_EXPR_ERR_UNSUPPORTED;
            const bool binary = (op >= 3 && op <= 14) || op == 17 || (op >= 21 && op <= 31 && op != 24) ||
                                (op == 59 && second != 255u) ||
                                (op >= 66 && op <= 75 && op != 73) || op == 82 ||
                                ((op == 83 || op == 84 || op == 85) && second != 255u) || op >= 86;
            if (!defined(first) || (binary && !defined(second)) ||
                ((op == 17 || op == 82) && !defined(ins.src2_reg))) return TENZZA_EXPR_ERR_INVALID_ARG;
            if (op == 59 && second != 255u &&
                (types[second] < TENZZA_DTYPE_I8 || types[second] > TENZZA_DTYPE_U64))
                return TENZZA_EXPR_ERR_INVALID_ARG;
            if ((op == 16 || op == 76) && (ins.flags & 8)) {
                if (!tenzza::expr::cast::ValidSpec(ins.imm_u64, types[first], ins.result_type))
                    return TENZZA_EXPR_ERR_INVALID_ARG;
            }
            if (op == TENZZA_EOP_DECIMAL128_DIV && ins.result_type == TENZZA_DTYPE_F64) {
                if (types[first] != TENZZA_DTYPE_I128 || types[second] != TENZZA_DTYPE_I64 ||
                    (ins.aux_u8 != 1u && ins.aux_u8 != 2u) || ins.imm_i64 != 0LL ||
                    ins.imm_u64 < 0x3FF0000000000000ULL || ins.imm_u64 >= (1150ULL << 52u))
                    return TENZZA_EXPR_ERR_INVALID_ARG;
            } else if ((op == 27 || op == 28 || (op >= 21 && op <= 23) || (op >= 29 && op <= 31) || op >= 86) &&
                (ins.result_type == 8 || ins.result_type == 9 || types[first] == 8 || types[first] == 9 ||
                 types[second] == 8 || types[second] == 9)) return TENZZA_EXPR_ERR_UNSUPPORTED;
            if (op >= 68 && op <= 73 && ins.result_type >= 8)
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
    bool usesExtTemporal = false;
    for (unsigned pc = 0u; pc < args.program.num_instructions; ++pc) {
        const auto &ins = args.program.instructions[pc];
        if (ins.opcode == TENZZA_EOP_ADD_MONTHS_INTERVAL ||
            ins.opcode == TENZZA_EOP_DECIMAL_ROUND ||
            ins.opcode == TENZZA_EOP_DECIMAL_TRUNC) { usesExtTemporal = true; break; }
        if ((ins.opcode == TENZZA_EOP_CAST || ins.opcode == TENZZA_EOP_TRY_CAST) && (ins.flags & 8u)) {
            if ((ins.imm_u64 & 255u) >= 2u || ((ins.imm_u64 >> 8) & 255u) >= 2u) {
                usesExtTemporal = true; break;
            }
        }
    }
    unsigned maxReg = args.program.output_reg;
    for (unsigned pc = 0u; pc < args.program.num_instructions; ++pc) {
        if (args.program.instructions[pc].dst_reg > maxReg) maxReg = args.program.instructions[pc].dst_reg;
    }
    const char *kernelName = usesExtTemporal ? "expr_vm_ext"
                           : (maxReg < 8u ? "expr_vm8" : (maxReg < 16u && !tiled ? "expr_vm" : (maxReg < 16u ? "expr_vm" : "expr_tile")));
    const size_t gridThreads = ((rows + 255u) / 256u) * 256u;
    if (!m8::dispatch(kernelName, gridThreads,
            {colDesc.ptr, predicates, text ? slices.ptr : out->d_data, out->d_valid_bits,
             flags.ptr, text ? out->d_lens : nullptr}, &args, sizeof(args)))
        return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    bool vmOverflowFree = (args.mode == 0u && !text && (args.options >> 8u) == 0u);
    for (unsigned index = 0u; vmOverflowFree && index < count; ++index) {
        if (needed[index] && inputs[index].dtype == TENZZA_DTYPE_VARCHAR) vmOverflowFree = false;
    }
    if (vmOverflowFree) {
        for (unsigned pc = 0u; pc < args.program.num_instructions; ++pc) {
            const auto &ins = args.program.instructions[pc];
            const int op = ins.opcode;
            const int dt = ins.result_type;
            const bool isFp = (dt == TENZZA_DTYPE_F32 || dt == TENZZA_DTYPE_F64);
            if (op == TENZZA_EOP_COLUMN || op == TENZZA_EOP_CONSTANT || op == TENZZA_EOP_REFERENCE ||
                (op >= TENZZA_EOP_EQUAL && op <= TENZZA_EOP_NOT) ||
                op == TENZZA_EOP_CASE_WHEN || op == TENZZA_EOP_COALESCE || op == TENZZA_EOP_NULLIF ||
                op == TENZZA_EOP_IS_NULL || op == TENZZA_EOP_IS_NOT_NULL ||
                op == TENZZA_EOP_IS_DISTINCT_FROM || op == TENZZA_EOP_IS_NOT_DISTINCT_FROM ||
                (op >= TENZZA_EOP_IS_TRUE && op <= TENZZA_EOP_IS_NOT_FALSE) ||
                op == TENZZA_EOP_GREATEST || op == TENZZA_EOP_LEAST ||
                (op >= TENZZA_EOP_FLOOR && op <= TENZZA_EOP_SIGN) ||
                (op >= TENZZA_EOP_BIT_AND && op <= TENZZA_EOP_BIT_NOT) ||
                (op >= TENZZA_EOP_EXTRACT_YEAR && op <= TENZZA_EOP_EXTRACT_MINUTE) ||
                (op >= TENZZA_EOP_DATE_TRUNC_SECOND && op <= TENZZA_EOP_TIMESTAMP_TO_DATE) ||
                (op == TENZZA_EOP_TRY_CAST && !(ins.flags & 8u)) ||
                (isFp && (op == TENZZA_EOP_ADD || op == TENZZA_EOP_SUBTRACT || op == TENZZA_EOP_MULTIPLY || op == TENZZA_EOP_DIVIDE || op == TENZZA_EOP_NEG))) {
                continue;
            }
            vmOverflowFree = false;
            break;
        }
    }
    if (vmOverflowFree) {
        out->row_count = rows;
        out->has_nulls = (out->d_valid_bits != nullptr) ? 1u : 0u;
        return TENZZA_EXPR_OK;
    }
    if (m8::hasPendingWork() && !m8::flush()) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    if (*status & 1) return TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE;
    if (*status & 8) return TENZZA_EXPR_ERR_INVALID_ARG;
    if (text) {
        TenzzaColumnView lengths{}, offsets{};
        lengths.dtype = offsets.dtype = TENZZA_DTYPE_U32;
        lengths.row_count = offsets.row_count = rows;
        lengths.d_data = out->d_lens;
        offsets.d_data = out->d_offs;
        if (tenzza_prim_prefix_sum(&lengths, nullptr, 1, &offsets, 0)) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        if (m8::hasPendingWork() && !m8::flush()) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        uint64_t total = uint64_t(out->d_offs[rows - 1]) + out->d_lens[rows - 1];
        if (total > UINT32_MAX || (out->byte_count && total > out->byte_count) || !spans(out->d_data, total))
            return TENZZA_EXPR_ERR_BUFFER_TOO_SMALL;
        out->d_offs[rows] = total;
        if (!m8::dispatch("expr_copy", rows, {slices.ptr, out->d_offs, out->d_data, flags.ptr},
                          &args, sizeof(args))) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        if (m8::hasPendingWork() && !m8::flush()) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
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

int tryEvalDecimal128DivF64(const TenzzaExprProgramDesc &prog, const TenzzaColumnView *inputs,
                            uint32_t count, uint64_t rows, TenzzaColumnView *out) {
    bool hasAvgDiv = false;
    for (unsigned pc = 0u; pc < prog.num_instructions; ++pc) {
        const auto &ins = prog.instructions[pc];
        if (ins.opcode == TENZZA_EOP_DECIMAL128_DIV && ins.result_type == TENZZA_DTYPE_F64) {
            hasAvgDiv = true;
            break;
        }
    }
    if (!hasAvgDiv) return 1;
    if (prog.num_instructions != 3u ||
        prog.instructions[0].opcode != TENZZA_EOP_COLUMN ||
        prog.instructions[1].opcode != TENZZA_EOP_COLUMN) return TENZZA_EXPR_ERR_UNSUPPORTED;
    const auto &c0 = prog.instructions[0];
    const auto &c1 = prog.instructions[1];
    const auto &divIns = prog.instructions[2];
    if (divIns.opcode != TENZZA_EOP_DECIMAL128_DIV || divIns.result_type != TENZZA_DTYPE_F64 ||
        divIns.dst_reg != prog.output_reg || c0.dst_reg == c1.dst_reg) return TENZZA_EXPR_ERR_UNSUPPORTED;
    uint32_t sumColIdx = UINT32_MAX, cntColIdx = UINT32_MAX;
    if (divIns.src0_reg == c0.dst_reg && divIns.src1_reg == c1.dst_reg) {
        sumColIdx = c0.src0_reg;
        cntColIdx = c1.src0_reg;
    } else if (divIns.src0_reg == c1.dst_reg && divIns.src1_reg == c0.dst_reg) {
        sumColIdx = c1.src0_reg;
        cntColIdx = c0.src0_reg;
    } else {
        return TENZZA_EXPR_ERR_UNSUPPORTED;
    }
    if (sumColIdx >= count || cntColIdx >= count) return TENZZA_EXPR_ERR_INVALID_ARG;
    if (out->storage_kind != TENZZA_STORAGE_FLAT || out->dtype != TENZZA_DTYPE_F64 ||
        (out->row_count && out->row_count != rows)) return TENZZA_EXPR_ERR_INVALID_ARG;
    if (!rows) {
        out->row_count = out->has_nulls = 0u;
        return TENZZA_EXPR_OK;
    }
    const TenzzaColumnView &sumView = inputs[sumColIdx];
    const TenzzaColumnView &cntView = inputs[cntColIdx];
    if (sumView.storage_kind != TENZZA_STORAGE_FLAT || cntView.storage_kind != TENZZA_STORAGE_FLAT ||
        sumView.d_indexed_row_ids || cntView.d_indexed_row_ids ||
        sumView.row_count != rows || cntView.row_count != rows) return TENZZA_EXPR_ERR_UNSUPPORTED;
    const size_t maskBytes = ((rows + 63ull) / 64ull) * 8ull;
    if (!sumView.d_data || !cntView.d_data || !out->d_data ||
        !spans(sumView.d_data, rows * sizeof(TenzzaI128)) ||
        !spans(cntView.d_data, rows * sizeof(int64_t)) ||
        !spans(out->d_data, rows * sizeof(double)) ||
        (sumView.d_valid_bits && !spans(sumView.d_valid_bits, maskBytes)) ||
        (cntView.d_valid_bits && !spans(cntView.d_valid_bits, maskBytes)) ||
        (out->d_valid_bits && !spans(out->d_valid_bits, maskBytes))) return TENZZA_EXPR_ERR_INVALID_ARG;
    const bool pending = m8::isPtrPending(sumView.d_data) ||
                         (sumView.d_valid_bits && m8::isPtrPending(sumView.d_valid_bits)) ||
                         m8::isPtrPending(cntView.d_data) ||
                         (cntView.d_valid_bits && m8::isPtrPending(cntView.d_valid_bits)) ||
                         m8::isPtrPending(out->d_data) ||
                         (out->d_valid_bits && m8::isPtrPending(out->d_valid_bits));
    if (pending && !m8::flush()) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
    const auto *sums = static_cast<const TenzzaI128 *>(sumView.d_data);
    const auto *cnts = static_cast<const int64_t *>(cntView.d_data);
    auto *dst = static_cast<double *>(out->d_data);
    uint64_t *dstValid = out->d_valid_bits;
    if (dstValid && maskBytes) std::memset(dstValid, 0, maskBytes);
    auto bitOk = [](const uint64_t *bits, uint64_t r) -> bool {
        return !bits || (((bits[r >> 6u] >> (r & 63u)) & 1ull) != 0ull);
    };
    const double scaleFactor = tenzza::runtime::semantics::BitsToDouble(divIns.imm_u64);
    const bool narrow = (divIns.aux_u8 == 2u);
    bool anyNull = false;
    for (uint64_t r = 0ull; r < rows; ++r) {
        if (!bitOk(sumView.d_valid_bits, r) || !bitOk(cntView.d_valid_bits, r)) {
            dst[r] = 0.0;
            anyNull = true;
            continue;
        }
        const int64_t cnt = cnts[r];
        if (cnt <= 0) {
            dst[r] = 0.0;
            anyNull = true;
            continue;
        }
        const TenzzaI128 s = sums[r];
        dst[r] = narrow
            ? static_cast<double>(static_cast<int64_t>(s.lo)) /
                  (static_cast<double>(cnt) * scaleFactor)
            : tenzza::agg::DivI128ByU64ScaleToDoubleExact(
                  tenzza::runtime::semantics::SignedI128{s.lo, s.hi},
                  static_cast<uint64_t>(cnt), divIns.imm_u64);
        if (dstValid) dstValid[r >> 6u] |= (1ull << (r & 63u));
    }
    out->row_count = rows;
    out->has_nulls = anyNull ? 1u : 0u;
    return TENZZA_EXPR_OK;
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
    const auto errorLimit = (prog->flags >> tenzza::try_evaluation::kExprErrorLimitShift) &
                            tenzza::try_evaluation::kExprErrorLimitMask;
    const bool nullOnError = (prog->flags & tenzza::try_evaluation::kExprNullOnError) && out->d_valid_bits;
    if (errorLimit || nullOnError) {
        VmParams diagnostic{};
        diagnostic.program = *prog;
        diagnostic.rows = rows;
        diagnostic.options = (errorLimit << 8u) | (nullOnError ? 8u : 0u);
        return run(diagnostic, inputs, count, needed, predicates, out, true);
    }
    int avgRc = tryEvalDecimal128DivF64(*prog, inputs, count, rows, out);
    if (avgRc <= 0) return avgRc;
    VmParams args{};
    args.program = *prog;
    args.rows = rows;
    if (!predicates) {
        int urc = m8::tryUmaSmallExpr(prog, inputs, count, nullptr, out);
        if (urc <= 0) return applyExactScaledAverage(urc, prog, inputs, count, rows, out);
    }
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
    if (col->row_count <= 4096ull && !m8::specializationsDisabled() && !m8::shaderValidationEnabled() &&
        !col->d_indexed_row_ids && (!list || !list->d_indexed_row_ids) &&
        out->storage_kind == TENZZA_STORAGE_FLAT && out->d_data &&
        col->dtype != TENZZA_DTYPE_I128 && col->dtype != TENZZA_DTYPE_F32 && col->dtype != TENZZA_DTYPE_F64 &&
        (!list || list->row_count <= 64ull)) {
        TenzzaColumnView c = *col;
        TenzzaColumnView l = list ? *list : TenzzaColumnView{};
        std::shared_ptr<const void> pinC, pinL;
        bool okResolve = true;
        if (c.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF) {
            pinC = m8::pinFixed(c);
            if (!pinC) okResolve = false;
        } else if (c.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF || c.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF) {
            auto vp = m8::pinVarchar(c);
            if (!vp) okResolve = false;
            else { m8::fillVarcharView(*vp, c); pinC = std::move(vp); }
        }
        if (okResolve && list) {
            if (l.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF) {
                pinL = m8::pinFixed(l);
                if (!pinL) okResolve = false;
            } else if (l.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF || l.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF) {
                auto vp = m8::pinVarchar(l);
                if (!vp) okResolve = false;
                else { m8::fillVarcharView(*vp, l); pinL = std::move(vp); }
            }
        }
        const bool cIsDict = (c.dtype == TENZZA_DTYPE_VARCHAR && c.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT && c.d_dict_codes);
        const bool lIsFlat = (!list || l.storage_kind == TENZZA_STORAGE_FLAT);
        const bool pending = m8::isPtrPending(c.d_data) || m8::isPtrPending(c.d_valid_bits) ||
                             m8::isPtrPending(c.d_offs) || m8::isPtrPending(c.d_lens) || m8::isPtrPending(c.d_dict_codes) ||
                             (list && (m8::isPtrPending(l.d_data) || m8::isPtrPending(l.d_valid_bits) || m8::isPtrPending(l.d_offs))) ||
                             m8::isPtrPending(out->d_data) || m8::isPtrPending(out->d_valid_bits);
        if (okResolve && lIsFlat && (c.storage_kind == TENZZA_STORAGE_FLAT || cIsDict) && !pending) {
            const uint32_t n = uint32_t(c.row_count);
            const uint32_t m = list ? uint32_t(l.row_count) : 0u;
            bool listHasNull = hasNull != 0u;
            auto bitTest = [](const uint64_t *bits, uint32_t idx) -> bool {
                return !bits || (((bits[idx >> 6u] >> (idx & 63u)) & 1ull) != 0ull);
            };
            auto *dst = static_cast<uint8_t *>(out->d_data);
            const size_t maskBytes = ((size_t(n) + 63u) / 64u) * 8u;
            if (out->d_valid_bits && maskBytes) std::memset(out->d_valid_bits, 0, maskBytes);
            bool anyNull = false;
            if (c.dtype == TENZZA_DTYPE_VARCHAR) {
                struct StrSpan { const char *p; uint32_t len; };
                StrSpan lits[64]{};
                uint32_t nLits = 0u;
                const auto *lb = static_cast<const char *>(l.d_data);
                for (uint32_t j = 0u; j < m; ++j) {
                    if (!bitTest(l.d_valid_bits, j)) { listHasNull = true; continue; }
                    uint32_t beg = l.d_offs[j];
                    uint32_t slen = l.d_lens ? l.d_lens[j] : (l.d_offs[j + 1u] - beg);
                    lits[nLits++] = StrSpan{lb + beg, slen};
                }
                const auto *cb = static_cast<const char *>(c.d_data);
                for (uint32_t i = 0u; i < n; ++i) {
                    bool v = bitTest(c.d_valid_bits, i);
                    uint32_t idx = i;
                    if (v && cIsDict) {
                        idx = c.d_dict_codes[i];
                        if (idx == 0xFFFFFFFFu || !bitTest(c.d_dict_valid_bits, idx)) v = false;
                    }
                    if (!v) {
                        dst[i] = 0u;
                        anyNull = true;
                        continue;
                    }
                    uint32_t beg = c.d_offs[idx];
                    uint32_t slen = c.d_lens ? c.d_lens[idx] : (c.d_offs[idx + 1u] - beg);
                    bool found = false;
                    for (uint32_t j = 0u; j < nLits; ++j) {
                        if (slen == lits[j].len && (slen == 0u || std::memcmp(cb + beg, lits[j].p, slen) == 0)) {
                            found = true; break;
                        }
                    }
                    if (!found && listHasNull) {
                        dst[i] = 0u;
                        anyNull = true;
                    } else {
                        dst[i] = (found != (negate != 0u)) ? 1u : 0u;
                        if (out->d_valid_bits) out->d_valid_bits[i >> 6u] |= (1ull << (i & 63u));
                    }
                }
            } else {
                auto loadNorm = [](const TenzzaColumnView &cv, uint32_t r) -> uint64_t {
                    const auto *p = static_cast<const uint8_t *>(cv.d_data);
                    switch (cv.dtype) {
                        case TENZZA_DTYPE_I8: return uint64_t(int64_t(reinterpret_cast<const int8_t *>(p)[r]));
                        case TENZZA_DTYPE_I16: { int16_t v; std::memcpy(&v, p + size_t(r)*2u, 2u); return uint64_t(int64_t(v)); }
                        case TENZZA_DTYPE_I32: { int32_t v; std::memcpy(&v, p + size_t(r)*4u, 4u); return uint64_t(int64_t(v)); }
                        case TENZZA_DTYPE_I64: { uint64_t v; std::memcpy(&v, p + size_t(r)*8u, 8u); return v; }
                        case TENZZA_DTYPE_U8: case TENZZA_DTYPE_BOOL: return p[r];
                        case TENZZA_DTYPE_U16: { uint16_t v; std::memcpy(&v, p + size_t(r)*2u, 2u); return v; }
                        case TENZZA_DTYPE_U32: { uint32_t v; std::memcpy(&v, p + size_t(r)*4u, 4u); return v; }
                        case TENZZA_DTYPE_U64: { uint64_t v; std::memcpy(&v, p + size_t(r)*8u, 8u); return v; }
                        default: return 0ull;
                    }
                };
                uint64_t lits[64]{};
                uint32_t nLits = 0u;
                for (uint32_t j = 0u; j < m; ++j) {
                    if (!bitTest(l.d_valid_bits, j)) { listHasNull = true; continue; }
                    lits[nLits++] = loadNorm(l, j);
                }
                for (uint32_t i = 0u; i < n; ++i) {
                    if (!bitTest(c.d_valid_bits, i)) {
                        dst[i] = 0u;
                        anyNull = true;
                        continue;
                    }
                    uint64_t cv = loadNorm(c, i);
                    bool found = false;
                    for (uint32_t j = 0u; j < nLits; ++j) {
                        if (cv == lits[j]) { found = true; break; }
                    }
                    if (!found && listHasNull) {
                        dst[i] = 0u;
                        anyNull = true;
                    } else {
                        dst[i] = (found != (negate != 0u)) ? 1u : 0u;
                        if (out->d_valid_bits) out->d_valid_bits[i >> 6u] |= (1ull << (i & 63u));
                    }
                }
            }
            out->row_count = n;
            out->has_nulls = anyNull ? 1u : 0u;
            return TENZZA_EXPR_OK;
        }
    }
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
    const bool isInterval = target == tenzza::common::semantics::kIntervalCastKind;
    const bool isCommonScalar = target == TENZZA_TRYCAST_F32 || target == TENZZA_TRYCAST_F64 ||
                                target == TENZZA_TRYCAST_BOOL || target == TENZZA_TRYCAST_TIMESTAMP;
    if (isInterval || isCommonScalar) {
        const auto rows = col->row_count;
        const bool badType = isInterval
            ? (width || scale || (out->dtype != TENZZA_DTYPE_I128 && out->dtype != TENZZA_DTYPE_BOOL))
            : (out->dtype != (target == TENZZA_TRYCAST_TIMESTAMP
                                  ? static_cast<int32_t>(TENZZA_DTYPE_I64)
                                  : target));
        if (badType || out->storage_kind != TENZZA_STORAGE_FLAT ||
            (out->row_count && out->row_count != rows)) return TENZZA_EXPR_ERR_INVALID_ARG;
        if (!rows) {
            out->row_count = out->byte_count = out->_reserved_m2 = 0;
            out->has_nulls = 0u;
            return TENZZA_EXPR_OK;
        }
        const size_t maskBytes = ((rows + 63u) / 64u) * sizeof(uint64_t);
        const auto *filter = reinterpret_cast<const uint64_t *>(col->_reserved_m2);
        if (!spans(out->d_data, rows * widths[out->dtype]) ||
            (isInterval ? !spans(out->d_valid_bits, maskBytes)
                        : (out->d_valid_bits && !spans(out->d_valid_bits, maskBytes))) ||
            (filter && !spans(filter, maskBytes)))
            return TENZZA_EXPR_ERR_INVALID_ARG;
        // Apply the same column contract as the other fixed-width VM
        // results, keeping any resolved dictionary pinned until completion.
        TenzzaColumnView source = *col;
        std::vector<std::shared_ptr<const void>> pins;
        if (source.d_indexed_row_ids) return TENZZA_EXPR_ERR_UNSUPPORTED;
        if (source.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF ||
            source.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF) {
            auto pin = m8::pinVarchar(source);
            if (!pin) return TENZZA_EXPR_ERR_INVALID_ARG;
            m8::fillVarcharView(*pin, source);
            pins.push_back(std::move(pin));
        }
        VmColumn descriptor{};
        if (source.row_count != rows || !buildDirectColumn(source, descriptor, pins))
            return TENZZA_EXPR_ERR_INVALID_ARG;
        source._reserved_m2 = col->_reserved_m2;
        return isInterval ? tenzza::m8::evalIntervalTryCast(source, *out)
                          : tenzza::m8::evalScalarTextTryCast(source, target, *out);
    }
    if (target < 0 || target > 13) return TENZZA_EXPR_ERR_UNSUPPORTED;
    if (target == 13) {
        if (width < 1 || width > 18 || scale < 0 || scale > width || out->dtype < 1 || out->dtype > 3 ||
            width > (out->dtype == 1 ? 4 : out->dtype == 2 ? 9 : 18)) return TENZZA_EXPR_ERR_INVALID_ARG;
    } else if (out->dtype != (target == 11 ? 2 : target)) return TENZZA_EXPR_ERR_INVALID_ARG;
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
    if (prog->collation_is_non_binary) {
        return TENZZA_EXPR_ERR_NON_BINARY_COLLATION;
    }
    if (m8::specializationsDisabled(prog)) {
        return TENZZA_EXPR_ERR_UNSUPPORTED;
    }
    if (prog->output_dtype == TENZZA_DTYPE_VARCHAR || dst_out->dtype == TENZZA_DTYPE_VARCHAR) {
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
    int urc = m8::tryUmaSmallExpr(prog, inputs, count, d_filter_bits_or_null, dst_out);
    if (urc <= 0) {
        const uint64_t rows = count ? inputs[0].row_count : dst_out->row_count;
        return applyExactScaledAverage(urc, prog, inputs, count, rows, dst_out);
    }
    int rc = m8::jitEvalExpr(prog, inputs, count, nullptr, 0u, d_filter_bits_or_null, dst_out);
    if (rc <= 0) {
        const uint64_t rows = count ? inputs[0].row_count : dst_out->row_count;
        return applyExactScaledAverage(rc, prog, inputs, count, rows, dst_out);
    }
    int erc = evaluate(prog, inputs, count, nullptr, 0u, dst_out, device, false);
    if (erc == TENZZA_EXPR_OK && d_filter_bits_or_null) {
        const uint64_t rows = count ? inputs[0].row_count : dst_out->row_count;
        if (rows) {
            if (m8::hasPendingWork() && !m8::flush()) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
            const size_t words = size_t((rows + 63ull) >> 6u);
            if (dst_out->dtype == TENZZA_DTYPE_BOOL && dst_out->d_data) {
                auto *bp = static_cast<uint8_t *>(dst_out->d_data);
                for (uint64_t r = 0; r < rows; ++r) {
                    if (!((d_filter_bits_or_null[r >> 6u] >> (r & 63u)) & 1ull)) bp[r] = 0u;
                }
            }
            if (dst_out->d_valid_bits) {
                bool anyNull = false;
                for (size_t w = 0; w < words; ++w) {
                    const uint64_t tail = (w + 1u == words && (rows & 63ull))
                                              ? ((1ull << (rows & 63ull)) - 1ull) : ~0ull;
                    dst_out->d_valid_bits[w] &= (d_filter_bits_or_null[w] & tail);
                    if (dst_out->d_valid_bits[w] != tail) anyNull = true;
                }
                if (anyNull) dst_out->has_nulls = 1u;
            }
        }
    }
    return erc;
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
    if (h_popcount_out_or_null) *h_popcount_out_or_null = 0ull;
    if (device || !prog || (count && !inputs) || count > 256u || row_count > UINT32_MAX ||
        prog->output_dtype != TENZZA_DTYPE_BOOL || (row_count && !d_dst_bits)) {
        return TENZZA_EXPR_ERR_INVALID_ARG;
    }
    if (prog->collation_is_non_binary) {
        return TENZZA_EXPR_ERR_NON_BINARY_COLLATION;
    }
    if (sip_bloom_or_null != nullptr) {
        if (sip_key_col_idx >= count) return TENZZA_EXPR_ERR_INVALID_ARG;
        if ((sip_bloom_or_null->d_bloom_words == nullptr || sip_bloom_or_null->num_blocks == 0u) &&
            sip_bloom_or_null->build_row_count != 0ull) {
            return TENZZA_EXPR_ERR_INVALID_ARG;
        }
    }
    if (!row_count) return TENZZA_EXPR_OK;
    const size_t maskBytes = ((row_count + 63ull) / 64ull) * 8ull;
    if (sip_bloom_or_null != nullptr && sip_bloom_or_null->build_row_count == 0ull) {
        if (!m8::fillZero(d_dst_bits, maskBytes)) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        return TENZZA_EXPR_OK;
    }

    int urc = m8::tryUmaSmallBitmask(prog, inputs, count, row_count, d_in_filter_bits_or_null,
                                     sip_bloom_or_null, sip_key_col_idx, d_dst_bits, h_popcount_out_or_null);
    if (urc <= 0) return urc;
    int jrc = m8::specializationsDisabled(prog)
                  ? 1
                  : m8::jitEvalBitmask(prog, inputs, count, row_count, d_in_filter_bits_or_null,
                                       sip_bloom_or_null, sip_key_col_idx, d_dst_bits, h_popcount_out_or_null);
    if (jrc <= 0) return jrc;

    // General fallback: evaluate VM -> pack bool to bitmask -> intersect input & SIP bloom masks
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
    if (sip_bloom_or_null != nullptr) {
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
        if (m8::hasPendingWork() && !m8::flush()) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        const auto *sbits = static_cast<const uint64_t *>(sipBuf.ptr);
        for (uint64_t w = 0; w < words; ++w) d_dst_bits[w] &= sbits[w];
    } else if (d_in_filter_bits_or_null) {
        if (m8::hasPendingWork() && !m8::flush()) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
        for (uint64_t w = 0; w < words; ++w) d_dst_bits[w] &= d_in_filter_bits_or_null[w];
    } else if (h_popcount_out_or_null) {
        if (m8::hasPendingWork() && !m8::flush()) return TENZZA_EXPR_ERR_KERNEL_LAUNCH;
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
