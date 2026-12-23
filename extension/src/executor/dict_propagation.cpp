// SPDX-License-Identifier: Apache-2.0
// Cross-operator dictionary-as-integer propagation and native GPU Unicode UTF-8
// ILIKE lowering (strict -std=c++11).

#include "executor/dict_propagation.hpp"

#include "abi/nested_column_bridge.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "abi/string_expr_loader.hpp"
#include "executor/expr_eval_ext.hpp"
#include "executor/expr_eval_internal.hpp"
#include "executor/expr_eval_r7_ops.hpp"
#include "executor/ops_m4_general.hpp"
#include "tenzza_join_api.h"
#include "tenzza_sort_api.h"
#include "tenzza_string_api.h"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/types/string_type.hpp"
#include "utf8proc_wrapper.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace {

static const uint32_t kMaxDictLutCard = 65536u;
static const uint32_t kNullDictCodeU32 = 0xFFFFFFFFu;

bool HasBinaryCollation(const LogicalType &lt) {
    return lt.id() != LogicalTypeId::VARCHAR || StringType::GetCollation(lt).empty();
}

DeviceBuffer CopyOrShareRowValidBitsOnGpu(const DeviceColumn &td, int32_t device_id) {
    if (!td.valid_bits.Empty()) {
        return td.valid_bits.Share();
    }
    if (td.borrowed_valid_bits == nullptr || td.row_count == 0ULL) {
        return DeviceBuffer();
    }
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (!papi.library_loaded || papi.gather == nullptr) {
        throw NotImplementedException("GPU primitives gather unavailable");
    }
    const uint64_t words = BitmaskWordCount(td.row_count);
    DeviceBuffer copy(words * sizeof(uint64_t), device_id);
    TenzzaColumnView sv;
    std::memset(&sv, 0, sizeof(sv));
    sv.d_data = const_cast<uint64_t *>(td.borrowed_valid_bits);
    sv.row_count = words;
    sv.dtype = TENZZA_DTYPE_U64;
    sv.storage_kind = TENZZA_STORAGE_FLAT;
    TenzzaColumnView dv = sv;
    dv.d_data = copy.Data();
    CheckPrimStatus(papi.gather(&sv, nullptr, words, 0u, &dv, device_id),
                    "DictPropagation:copy_row_valid_bits");
    return copy;
}

DeviceColumn MakeFlatDictEntriesColumn(const DeviceColumn &td, int32_t device_id) {
    DeviceColumn d;
    d.logical_type = td.logical_type;
    d.dtype = TENZZA_DTYPE_VARCHAR;
    d.row_count = td.dict_cardinality;
    d.byte_count = td.byte_count;
    d.has_nulls = !td.dict_valid_bits.Empty();
    d.device_id = device_id;
    d.storage_kind = TENZZA_STORAGE_FLAT;
    d.data = td.data.Share();
    d.offsets = td.offsets.Share();
    d.lengths = td.lengths.Share();
    if (!td.dict_valid_bits.Empty()) {
        d.valid_bits = td.dict_valid_bits.Share();
    }
    if (d.row_count > 0ULL && d.lengths.Empty() && !d.offsets.Empty()) {
        EnsureVarcharLengthsOnGpu(d, device_id);
    }
    return d;
}

DeviceColumn GatherLutByTransientDictCodesOnGpu(ExecRuntimeState &state, const DeviceColumn &lut,
                                                const DeviceColumn &td) {
    if (td.row_count == 0ULL) {
        return AllocateDeviceColumn(lut.logical_type, lut.dtype, 0ULL, 0ULL, true, state.device_id);
    }
    DeviceColumn out = GatherColumn(
        lut, reinterpret_cast<const int32_t *>(td.DictCodesPtr()), td.row_count, true,
        state.device_id);
    state.RecordKernelLaunch(1ULL);

    if (td.has_nulls && td.ValidBitsPtr() != nullptr) {
        DeviceBuffer row_valid = CopyOrShareRowValidBitsOnGpu(td, state.device_id);
        if (!row_valid.Empty()) {
            if (out.has_nulls && !out.valid_bits.Empty()) {
                out.valid_bits =
                    IntersectBitmasksOnGpu(out.valid_bits, row_valid, td.row_count, state.device_id);
                state.RecordKernelLaunch(1ULL);
            } else {
                out.valid_bits = std::move(row_valid);
            }
            out.has_nulls = true;
        }
    }
    return out;
}

bool AdoptIdentityTransientDictView(const DeviceColumn &src, const TenzzaColumnView &src_view,
                                    const TenzzaColumnView &dst_view, uint8_t owns_codes,
                                    uint64_t out_rows, int32_t device_id, DeviceColumn &dst_out) {
    DeviceColumn dst;
    dst.logical_type = src.logical_type;
    dst.dtype = TENZZA_DTYPE_VARCHAR;
    dst.row_count = (dst_view.row_count > 0ULL) ? dst_view.row_count : out_rows;
    dst.byte_count = dst_view.byte_count;
    dst.has_nulls = (dst_view.has_nulls != 0u);
    dst.device_id = device_id;
    dst.storage_kind = TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT;
    dst.dict_cardinality = dst_view.dict_cardinality;
    dst.dict_is_canonical = (dst_view.dict_is_canonical != 0u);
    dst.dict_is_sorted_lex = (dst_view.dict_is_sorted_lex != 0u);
    if (src.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF && dst.dict_is_canonical) {
        dst.ref_table_hash = src.ref_table_hash;
        dst.ref_table_rows = src.ref_table_rows;
        dst.ref_col_idx = src.ref_col_idx;
    }

    const uint64_t card64 = static_cast<uint64_t>(dst_view.dict_cardinality);
    if (dst_view.d_data != nullptr) {
        dst.data = (dst_view.d_data == src_view.d_data && !src.data.Empty())
                       ? src.data.Share()
                       : DeviceBuffer::Adopt(dst_view.d_data,
                                             std::max<uint64_t>(16ULL, dst_view.byte_count),
                                             device_id);
    }
    if (dst_view.d_offs != nullptr) {
        dst.offsets =
            (dst_view.d_offs == src_view.d_offs && !src.offsets.Empty())
                ? src.offsets.Share()
                : DeviceBuffer::Adopt(dst_view.d_offs, (card64 + 1ULL) * sizeof(uint32_t),
                                      device_id);
    }
    if (dst_view.d_lens != nullptr && card64 > 0ULL) {
        dst.lengths = (dst_view.d_lens == src_view.d_lens && !src.lengths.Empty())
                          ? src.lengths.Share()
                          : DeviceBuffer::Adopt(dst_view.d_lens, card64 * sizeof(uint32_t),
                                                device_id);
    }
    if (dst_view.d_dict_valid_bits != nullptr && card64 > 0ULL) {
        dst.dict_valid_bits =
            (dst_view.d_dict_valid_bits == src_view.d_dict_valid_bits &&
             !src.dict_valid_bits.Empty())
                ? src.dict_valid_bits.Share()
                : DeviceBuffer::Adopt(const_cast<uint64_t *>(dst_view.d_dict_valid_bits),
                                      BitmaskWordCount(card64) * sizeof(uint64_t), device_id);
    }
    if (dst_view.d_dict_codes != nullptr) {
        if (owns_codes != 0u) {
            if (dst_view.d_dict_codes == src_view.d_dict_codes && !src.dict_codes.Empty()) {
                dst.dict_codes = src.dict_codes.Share();
            } else {
                dst.dict_codes = DeviceBuffer::Adopt(
                    const_cast<uint32_t *>(dst_view.d_dict_codes),
                    dst.row_count * sizeof(uint32_t), device_id);
            }
        } else if (dst_view.d_dict_codes == src_view.d_dict_codes && !src.dict_codes.Empty()) {
            dst.dict_codes = src.dict_codes.Share();
        } else {
            dst.borrowed_dict_codes = dst_view.d_dict_codes;
        }
    }
    if (dst_view.d_valid_bits != nullptr) {
        if (dst_view.d_valid_bits == src_view.d_valid_bits) {
            if (!src.valid_bits.Empty()) {
                dst.valid_bits = src.valid_bits.Share();
            } else {
                dst.borrowed_valid_bits = dst_view.d_valid_bits;
            }
        } else if (owns_codes != 0u) {
            dst.valid_bits = DeviceBuffer::Adopt(
                dst_view.d_valid_bits, BitmaskWordCount(dst.row_count) * sizeof(uint64_t),
                device_id);
        } else {
            dst.borrowed_valid_bits = dst_view.d_valid_bits;
        }
    }
    dst_out = std::move(dst);
    return true;
}

bool LiftDictRefToIdentityTransientDict(const DeviceColumn &src, int32_t device_id,
                                        DeviceColumn &dst_out) {
    if (src.storage_kind != TENZZA_STORAGE_VARCHAR_DICT_REF || src.dtype != TENZZA_DTYPE_VARCHAR ||
        src.device_id != device_id || device_id != 0) {
        return false;
    }
    const StringExprEngineApiTable &sapi = GetStringExprEngineApi();
    if (!sapi.HasTransientDictApi()) {
        return false;
    }
    TenzzaTransientDictOpDesc id_op;
    std::memset(&id_op, 0, sizeof(id_op));
    id_op.op_kind = TENZZA_TDICT_OP_IDENTITY;

    const TenzzaColumnView src_view = src.MakeViewAllowIndexed();
    TenzzaColumnView dst_view;
    std::memset(&dst_view, 0, sizeof(dst_view));
    uint8_t owns_codes = 0u;
    const int32_t rc = sapi.expr_eval_transient_dict_string(
        &src_view, &id_op, 1u, 0u, &dst_view, &owns_codes, device_id);
    if (rc != TENZZA_EXPR_OK) {
        return false;
    }
    return AdoptIdentityTransientDictView(src, src_view, dst_view, owns_codes, src.row_count,
                                          device_id, dst_out);
}

bool WrapTransientDictAsExactNullU32OnGpu(ExecRuntimeState &state, const DeviceColumn &td,
                                          DeviceColumn &u32_out) {
    if (!td.IsTransientDict() || td.device_id != state.device_id) {
        return false;
    }
    if (td.row_count == 0ULL) {
        u32_out =
            AllocateDeviceColumn(LogicalType::UINTEGER, TENZZA_DTYPE_U32, 0ULL, 0ULL, true,
                                 state.device_id);
        return true;
    }
    if (td.DictCodesPtr() == nullptr) {
        return false;
    }

    DeviceBuffer codes_buf;
    if (!td.dict_codes.Empty()) {
        codes_buf = td.dict_codes.Share();
    } else {
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        if (!papi.library_loaded || papi.gather == nullptr) {
            return false;
        }
        codes_buf.Allocate(td.row_count * sizeof(uint32_t), state.device_id);
        TenzzaColumnView sv;
        std::memset(&sv, 0, sizeof(sv));
        sv.d_data = const_cast<uint32_t *>(td.borrowed_dict_codes);
        sv.row_count = td.row_count;
        sv.dtype = TENZZA_DTYPE_U32;
        sv.storage_kind = TENZZA_STORAGE_FLAT;
        TenzzaColumnView dv = sv;
        dv.d_data = codes_buf.Data();
        CheckPrimStatus(papi.gather(&sv, nullptr, td.row_count, 0u, &dv, state.device_id),
                        "WrapTransientDictAsExactNullU32:copy_codes");
        state.RecordKernelLaunch(1ULL);
    }

    DeviceColumn u32_col;
    u32_col.logical_type = LogicalType::UINTEGER;
    u32_col.dtype = TENZZA_DTYPE_U32;
    u32_col.row_count = td.row_count;
    u32_col.device_id = state.device_id;
    u32_col.storage_kind = TENZZA_STORAGE_FLAT;
    u32_col.data = std::move(codes_buf);
    u32_col.has_nulls = false;

    const bool maybe_has_nulls =
        td.has_nulls || (td.ValidBitsPtr() != nullptr) || !td.dict_valid_bits.Empty() ||
        (td.dict_cardinality == 0u);
    if (!maybe_has_nulls) {
        u32_out = std::move(u32_col);
        return true;
    }

    if (td.dict_cardinality == 0u) {
        u32_out = MakeAllNullColumnOnGpu(LogicalType::UINTEGER, td.row_count, state.device_id);
        return true;
    }

    // Build exact per-row validity bitmask: valid iff (code < dict_cardinality) &&
    // (row_valid[r]) && (dict_valid[code]). This guarantees 0xFFFFFFFFu NULL sentinels NEVER
    // false-match as equal uint32 values in SQL equi-joins.
    TenzzaExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.num_instructions = 3u;
    prog.output_reg = 2u;
    prog.output_dtype = TENZZA_DTYPE_BOOL;
    prog.num_inputs = 1u;
    prog.max_live_regs = 3u;
    expr_eval_detail::SetInstr(prog.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, 0u,
                               TENZZA_DTYPE_U32);
    expr_eval_detail::SetInstr(prog.instructions[1], TENZZA_EOP_CONSTANT, 1u, 0u, 0u, 0u,
                               TENZZA_DTYPE_U32, 0u, 0u,
                               static_cast<int64_t>(td.dict_cardinality),
                               static_cast<uint64_t>(td.dict_cardinality));
    expr_eval_detail::SetInstr(prog.instructions[2], TENZZA_EOP_LESS_THAN, 2u, 0u, 1u, 0u,
                               TENZZA_DTYPE_BOOL);

    std::vector<const DeviceColumn *> ins(1u, &u32_col);
    DeviceColumn code_in_range =
        RunCompiledProgramOnGpu(state, prog, ins, LogicalType::BOOLEAN);
    DeviceBuffer combined_valid = PackBoolColumnToBitmaskOnGpu(code_in_range, state.device_id);
    state.RecordKernelLaunch(1ULL);

    if (!td.dict_valid_bits.Empty()) {
        DeviceColumn dict_ok_lut = MakeConstantColumnOnGpu(
            Value::BOOLEAN(true), LogicalType::BOOLEAN, td.dict_cardinality, state.device_id);
        dict_ok_lut.valid_bits = td.dict_valid_bits.Share();
        dict_ok_lut.has_nulls = true;
        DeviceColumn row_dict_ok = GatherColumn(
            dict_ok_lut, reinterpret_cast<const int32_t *>(td.DictCodesPtr()), td.row_count, true,
            state.device_id);
        state.RecordKernelLaunch(1ULL);
        DeviceBuffer dict_bits = PackBoolColumnToBitmaskOnGpu(row_dict_ok, state.device_id);
        state.RecordKernelLaunch(1ULL);
        combined_valid =
            IntersectBitmasksOnGpu(combined_valid, dict_bits, td.row_count, state.device_id);
        state.RecordKernelLaunch(1ULL);
    }

    if (td.ValidBitsPtr() != nullptr) {
        DeviceBuffer row_valid = CopyOrShareRowValidBitsOnGpu(td, state.device_id);
        if (!row_valid.Empty()) {
            combined_valid =
                IntersectBitmasksOnGpu(combined_valid, row_valid, td.row_count, state.device_id);
            state.RecordKernelLaunch(1ULL);
        }
    }

    u32_col.valid_bits = std::move(combined_valid);
    u32_col.has_nulls = true;
    u32_out = std::move(u32_col);
    return true;
}

size_t Utf8SeqLenFromLeadByte(unsigned char lead) {
    if (lead < 0x80u) return 1u;
    if ((lead & 0xE0u) == 0xC0u) return 2u;
    if ((lead & 0xF0u) == 0xE0u) return 3u;
    if ((lead & 0xF8u) == 0xF0u) return 4u;
    return 1u;
}

} // namespace

bool TryGatherVarcharDictRefToTransientDictOnGpu(const DeviceColumn &src,
                                                 const int32_t *d_row_ids,
                                                 uint64_t out_rows,
                                                 bool allow_null_sentinel,
                                                 int32_t device_id,
                                                 DeviceColumn &dst_out) {
    if (src.storage_kind != TENZZA_STORAGE_VARCHAR_DICT_REF || src.dtype != TENZZA_DTYPE_VARCHAR ||
        d_row_ids == nullptr || out_rows == 0ULL || src.device_id != device_id || device_id != 0) {
        return false;
    }
    const StringExprEngineApiTable &sapi = GetStringExprEngineApi();
    if (!sapi.HasTransientDictApi()) {
        return false;
    }
    const PrimitivesApiTable &papi = GetPrimitivesApi();

    TenzzaColumnView src_view = src.MakeBaseStoreView();
    DeviceBuffer composed_ids;
    if (src.IsIndexedStoreRef()) {
        if (papi.compose_row_ids == nullptr) {
            return false;
        }
        composed_ids.Allocate(out_rows * sizeof(int32_t), device_id);
        const int32_t crc = papi.compose_row_ids(
            src.indexed_row_ids.As<int32_t>(), src.row_count, d_row_ids, out_rows,
            allow_null_sentinel ? 1u : 0u, composed_ids.As<int32_t>(), device_id);
        if (crc != TENZZA_PRIM_OK) {
            return false;
        }
        src_view.d_indexed_row_ids = composed_ids.As<int32_t>();
        src_view.indexed_allow_null_sentinel =
            (src.indexed_allow_null_sentinel || allow_null_sentinel) ? 1u : 0u;
    } else {
        src_view.d_indexed_row_ids = d_row_ids;
        src_view.indexed_allow_null_sentinel = allow_null_sentinel ? 1u : 0u;
    }
    src_view.row_count = out_rows;

    TenzzaTransientDictOpDesc id_op;
    std::memset(&id_op, 0, sizeof(id_op));
    id_op.op_kind = TENZZA_TDICT_OP_IDENTITY;

    TenzzaColumnView dst_view;
    std::memset(&dst_view, 0, sizeof(dst_view));
    uint8_t owns_codes = 0u;
    const int32_t rc = sapi.expr_eval_transient_dict_string(
        &src_view, &id_op, 1u, 0u, &dst_view, &owns_codes, device_id);
    if (rc != TENZZA_EXPR_OK) {
        return false;
    }
    return AdoptIdentityTransientDictView(src, src_view, dst_view, owns_codes, out_rows, device_id,
                                          dst_out);
}

bool IsEligibleForTransientDictUnaryLut(const ExecRuntimeState &state,
                                        const DeviceColumn &dict_col) {
    if (state.disable_specializations) {
        return false;
    }
    if (!dict_col.IsTransientDict() || dict_col.dtype != TENZZA_DTYPE_VARCHAR) {
        return false;
    }
    if (dict_col.DictCodesPtr() == nullptr || dict_col.row_count == 0ULL) {
        return false;
    }
    if (dict_col.dict_cardinality > kMaxDictLutCard) {
        return false;
    }
    return dict_col.row_count > static_cast<uint64_t>(dict_col.dict_cardinality) * 4ULL;
}

bool TryEvalUnaryStringOpOnTransientDict(ExecRuntimeState &state,
                                         const DeviceColumn &dict_col,
                                         const LoweredStringOp &op,
                                         const LogicalType &out_ltype,
                                         TenzzaDType out_dtype,
                                         DeviceColumn &out_col) {
    if (!IsEligibleForTransientDictUnaryLut(state, dict_col)) {
        return false;
    }
    if (out_dtype != TENZZA_DTYPE_BOOL && out_dtype != TENZZA_DTYPE_I64) {
        return false;
    }
    if (dict_col.dict_cardinality == 0u) {
        out_col = MakeAllNullColumnOnGpu(out_ltype, dict_col.row_count, state.device_id);
        return true;
    }
    DeviceColumn dict_flat = MakeFlatDictEntriesColumn(dict_col, state.device_id);
    DeviceColumn lut = expr_eval_detail::EvaluateStringOpOnGpu(state, op, dict_flat);
    out_col = GatherLutByTransientDictCodesOnGpu(state, lut, dict_col);
    out_col.logical_type = out_ltype;
    return true;
}

bool TryEvalStringCmpConstOnTransientDict(ExecRuntimeState &state,
                                          const DeviceColumn &dict_col,
                                          TenzzaExprOp cmp_op,
                                          const Value &rhs_const,
                                          bool dict_on_lhs,
                                          DeviceColumn &out_col) {
    if (!IsEligibleForTransientDictUnaryLut(state, dict_col)) {
        return false;
    }
    if (cmp_op != TENZZA_EOP_EQUAL && cmp_op != TENZZA_EOP_NOT_EQUAL &&
        cmp_op != TENZZA_EOP_LESS_THAN && cmp_op != TENZZA_EOP_LESS_THAN_OR_EQUAL &&
        cmp_op != TENZZA_EOP_GREATER_THAN && cmp_op != TENZZA_EOP_GREATER_THAN_OR_EQUAL) {
        return false;
    }
    if (rhs_const.IsNull() || dict_col.dict_cardinality == 0u) {
        out_col = MakeAllNullColumnOnGpu(LogicalType::BOOLEAN, dict_col.row_count, state.device_id);
        return true;
    }
    DeviceColumn dict_flat = MakeFlatDictEntriesColumn(dict_col, state.device_id);
    DeviceColumn const_col = MakeConstantColumnOnGpu(
        rhs_const, dict_col.logical_type, dict_flat.row_count, state.device_id);
    DeviceColumn lut =
        dict_on_lhs
            ? expr_eval_detail::EvalBinaryVmOp(state, cmp_op, dict_flat, const_col,
                                               LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL)
            : expr_eval_detail::EvalBinaryVmOp(state, cmp_op, const_col, dict_flat,
                                               LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
    out_col = GatherLutByTransientDictCodesOnGpu(state, lut, dict_col);
    return true;
}

bool TryEvalInListOnTransientDict(ExecRuntimeState &state,
                                  const DeviceColumn &dict_col,
                                  const TenzzaColumnView *list_view_ptr,
                                  uint8_t list_has_null,
                                  bool is_not_in,
                                  DeviceColumn &out_col) {
    if (!IsEligibleForTransientDictUnaryLut(state, dict_col)) {
        return false;
    }
    if (list_view_ptr == nullptr && list_has_null == 0u) {
        // Empty IN () / NOT IN () yields constant FALSE / TRUE even for NULL rows.
        out_col = MakeConstantColumnOnGpu(
            Value::BOOLEAN(is_not_in), LogicalType::BOOLEAN, dict_col.row_count, state.device_id);
        state.RecordVariant("expr.in_list", "expr_in_list");
        state.RecordKernelLaunch(1ULL);
        return true;
    }
    if (dict_col.dict_cardinality == 0u) {
        out_col = MakeAllNullColumnOnGpu(LogicalType::BOOLEAN, dict_col.row_count, state.device_id);
        state.RecordVariant("expr.in_list", "expr_in_list");
        state.RecordKernelLaunch(1ULL);
        return true;
    }

    const StringExprEngineApiTable &api = GetStringExprEngineApi();
    if (!api.library_loaded || api.expr_eval_in_list == nullptr) {
        return false;
    }

    DeviceColumn dict_flat = MakeFlatDictEntriesColumn(dict_col, state.device_id);
    DeviceColumn lut = AllocateDeviceColumn(
        LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL, dict_flat.row_count, 0ULL, true, state.device_id);
    const TenzzaColumnView dict_view = dict_flat.MakeView();
    TenzzaColumnView lut_view = lut.MakeMutableView();
    const int32_t rc = api.expr_eval_in_list(
        &dict_view, list_view_ptr, list_has_null, is_not_in ? 1u : 0u, &lut_view, state.device_id);
    if (rc == TENZZA_EXPR_ERR_UNSUPPORTED) {
        return false;
    }
    if (rc != TENZZA_EXPR_OK) {
        MapExprEngineStatusToDuckDBException(rc, "tenzza_expr_eval_in_list");
    }
    lut.row_count = lut_view.row_count;
    lut.has_nulls = (lut_view.has_nulls != 0u);
    state.RecordVariant("expr.in_list", "expr_in_list");
    state.RecordKernelLaunch(1ULL);

    out_col = GatherLutByTransientDictCodesOnGpu(state, lut, dict_col);
    return true;
}

bool TryBindSharedDictJoinKeyAsU32(ExecRuntimeState &state,
                                   const DeviceColumn &build_key,
                                   const DeviceColumn &probe_key,
                                   uint8_t cmp_op,
                                   DeviceColumn &u32_build_out,
                                   DeviceColumn &u32_probe_out) {
    if (state.disable_specializations || cmp_op != TENZZA_JOIN_CMP_EQ ||
        build_key.dtype != TENZZA_DTYPE_VARCHAR || probe_key.dtype != TENZZA_DTYPE_VARCHAR ||
        build_key.device_id != state.device_id || probe_key.device_id != state.device_id ||
        !HasBinaryCollation(build_key.logical_type) ||
        !HasBinaryCollation(probe_key.logical_type)) {
        return false;
    }

    // Case 1: Both are canonical VARCHAR_DICT_TRANSIENT sharing identical dictionary storage
    // (same data.AllocId() or untransformed identity copies of the same VARCHAR_DICT_REF).
    if (build_key.IsTransientDict() && probe_key.IsTransientDict() &&
        build_key.dict_is_canonical && probe_key.dict_is_canonical &&
        build_key.dict_cardinality == probe_key.dict_cardinality) {
        const bool same_alloc =
            (build_key.data.AllocId() != 0ULL &&
             build_key.data.AllocId() == probe_key.data.AllocId());
        const bool same_store_origin =
            (build_key.ref_table_hash != 0ULL &&
             build_key.ref_table_hash == probe_key.ref_table_hash &&
             build_key.ref_table_rows == probe_key.ref_table_rows &&
             build_key.ref_col_idx == probe_key.ref_col_idx);
        if (same_alloc || same_store_origin) {
            return WrapTransientDictAsExactNullU32OnGpu(state, build_key, u32_build_out) &&
                   WrapTransientDictAsExactNullU32OnGpu(state, probe_key, u32_probe_out);
        }
        return false;
    }

    // Case 2: Both originate from the exact same resident global VARCHAR_DICT_REF column
    // (either both VARCHAR_DICT_REF or one VARCHAR_DICT_REF + one untransformed TransientDict).
    const bool build_is_dict_ref =
        (build_key.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF);
    const bool probe_is_dict_ref =
        (probe_key.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF);
    const bool build_is_origin_tdict =
        (build_key.IsTransientDict() && build_key.dict_is_canonical &&
         build_key.ref_table_hash != 0ULL);
    const bool probe_is_origin_tdict =
        (probe_key.IsTransientDict() && probe_key.dict_is_canonical &&
         probe_key.ref_table_hash != 0ULL);

    if ((build_is_dict_ref || build_is_origin_tdict) &&
        (probe_is_dict_ref || probe_is_origin_tdict) &&
        build_key.ref_table_hash != 0ULL &&
        build_key.ref_table_hash == probe_key.ref_table_hash &&
        build_key.ref_table_rows == probe_key.ref_table_rows &&
        build_key.ref_col_idx == probe_key.ref_col_idx) {
        DeviceColumn b_holder;
        DeviceColumn p_holder;
        const DeviceColumn *b_td = &build_key;
        const DeviceColumn *p_td = &probe_key;
        if (build_is_dict_ref) {
            if (!LiftDictRefToIdentityTransientDict(build_key, state.device_id, b_holder)) {
                return false;
            }
            b_td = &b_holder;
        }
        if (probe_is_dict_ref) {
            if (!LiftDictRefToIdentityTransientDict(probe_key, state.device_id, p_holder)) {
                return false;
            }
            p_td = &p_holder;
        }
        if (!b_td->dict_is_canonical || !p_td->dict_is_canonical ||
            b_td->dict_cardinality != p_td->dict_cardinality) {
            return false;
        }
        return WrapTransientDictAsExactNullU32OnGpu(state, *b_td, u32_build_out) &&
               WrapTransientDictAsExactNullU32OnGpu(state, *p_td, u32_probe_out);
    }

    return false;
}

bool EnsureLexSortedTransientDictOnGpu(DeviceColumn &col, int32_t device_id) {
    if (!col.IsTransientDict() || col.dtype != TENZZA_DTYPE_VARCHAR ||
        col.device_id != device_id || !HasBinaryCollation(col.logical_type)) {
        return false;
    }
    if (col.dict_is_canonical && col.dict_is_sorted_lex) {
        return true;
    }
    if (col.row_count == 0ULL || col.dict_cardinality == 0u) {
        col.dict_is_canonical = true;
        col.dict_is_sorted_lex = true;
        return true;
    }
    if (col.DictCodesPtr() == nullptr || col.dict_cardinality > kMaxDictLutCard ||
        col.row_count <= static_cast<uint64_t>(col.dict_cardinality) * 4ULL) {
        return false;
    }

    if (!col.dict_is_canonical) {
        DeviceColumn canon = CanonicalizeTransientDictOnGpu(col, device_id);
        if (!canon.IsTransientDict() || !canon.dict_is_canonical) {
            return false;
        }
        col = std::move(canon);
        if (col.dict_cardinality == 0u || col.dict_cardinality == 1u) {
            col.dict_is_sorted_lex = true;
            return true;
        }
        if (col.dict_cardinality > kMaxDictLutCard ||
            col.row_count <= static_cast<uint64_t>(col.dict_cardinality) * 4ULL ||
            col.DictCodesPtr() == nullptr) {
            return false;
        }
    } else if (col.dict_cardinality <= 1u) {
        col.dict_is_sorted_lex = true;
        return true;
    }

    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasSort()) {
        return false;
    }

    const uint32_t m = col.dict_cardinality;
    const uint64_t n = col.row_count;
    DeviceColumn dict_flat = MakeFlatDictEntriesColumn(col, device_id);
    const TenzzaColumnView dict_view = dict_flat.MakeView();

    TenzzaTableDesc dict_desc;
    std::memset(&dict_desc, 0, sizeof(dict_desc));
    dict_desc.num_cols = 1u;
    dict_desc.row_count = static_cast<uint64_t>(m);
    dict_desc.cols = &dict_view;

    TenzzaSortKeySpec ks;
    std::memset(&ks, 0, sizeof(ks));
    ks.col_idx = 0u;
    ks.order_flags = TENZZA_ORDER_ASC | TENZZA_ORDER_NULLS_LAST;
    ks.collation_is_non_binary = 0u;
    ks.use_exact_lex_dict = 0u;

    TenzzaSortPlanDesc splan;
    std::memset(&splan, 0, sizeof(splan));
    splan.num_keys = 1u;
    splan.stable_tiebreak = 1u;
    splan.has_limit = 0u;
    splan.keys = &ks;

    DeviceBuffer d_sorted_old(static_cast<uint64_t>(m) * sizeof(uint32_t), device_id);
    uint64_t sorted_count = 0ULL;
    DispatchSortMultiKey(dict_desc, splan, d_sorted_old.As<uint32_t>(), &sorted_count, device_id);
    if (sorted_count != static_cast<uint64_t>(m)) {
        return false;
    }

    std::vector<uint32_t> h_sorted_old(m, 0u);
    d_sorted_old.CopyToHost(&h_sorted_old[0], static_cast<uint64_t>(m) * sizeof(uint32_t));

    std::vector<uint64_t> h_dict_valid;
    const bool has_dict_valid = !col.dict_valid_bits.Empty();
    if (has_dict_valid) {
        const uint64_t vw = BitmaskWordCount(m);
        h_dict_valid.assign(static_cast<size_t>(vw), ~0ULL);
        col.dict_valid_bits.CopyToHost(&h_dict_valid[0], vw * sizeof(uint64_t));
    }

    std::vector<uint32_t> h_rank(m, kNullDictCodeU32);
    for (uint32_t new_rank = 0u; new_rank < m; ++new_rank) {
        const uint32_t old_code = h_sorted_old[new_rank];
        if (old_code >= m) {
            return false;
        }
        if (has_dict_valid) {
            const bool is_ok =
                ((h_dict_valid[old_code >> 6u] >> (old_code & 63u)) & 1ULL) != 0ULL;
            if (!is_ok) {
                h_rank[old_code] = kNullDictCodeU32;
                continue;
            }
        }
        h_rank[old_code] = new_rank;
    }

    DeviceColumn rank_col = AllocateDeviceColumn(
        LogicalType::UINTEGER, TENZZA_DTYPE_U32, static_cast<uint64_t>(m), 0ULL, has_dict_valid,
        device_id);
    rank_col.data.CopyFromHost(&h_rank[0], static_cast<uint64_t>(m) * sizeof(uint32_t));
    if (has_dict_valid) {
        rank_col.valid_bits = col.dict_valid_bits.Share();
        rank_col.has_nulls = true;
    } else {
        rank_col.has_nulls = false;
    }

    DeviceColumn sorted_dict = GatherColumn(
        dict_flat, reinterpret_cast<const int32_t *>(d_sorted_old.As<uint32_t>()),
        static_cast<uint64_t>(m), false, device_id);
    DeviceColumn remapped_codes = GatherColumn(
        rank_col, reinterpret_cast<const int32_t *>(col.DictCodesPtr()), n, true, device_id);

    DeviceBuffer final_valid;
    if (remapped_codes.has_nulls && !remapped_codes.valid_bits.Empty()) {
        final_valid = std::move(remapped_codes.valid_bits);
    }
    if (col.has_nulls && col.ValidBitsPtr() != nullptr) {
        DeviceBuffer row_valid = CopyOrShareRowValidBitsOnGpu(col, device_id);
        if (!row_valid.Empty()) {
            if (!final_valid.Empty()) {
                final_valid = IntersectBitmasksOnGpu(final_valid, row_valid, n, device_id);
            } else {
                final_valid = std::move(row_valid);
            }
        }
    }

    col.data = std::move(sorted_dict.data);
    col.offsets = std::move(sorted_dict.offsets);
    col.lengths = std::move(sorted_dict.lengths);
    col.byte_count = sorted_dict.byte_count;
    col.dict_valid_bits =
        sorted_dict.has_nulls ? std::move(sorted_dict.valid_bits) : DeviceBuffer();
    col.dict_codes = std::move(remapped_codes.data);
    col.borrowed_dict_codes = nullptr;
    col.valid_bits = std::move(final_valid);
    col.borrowed_valid_bits = nullptr;
    col.has_nulls = !col.valid_bits.Empty() || !col.dict_valid_bits.Empty();
    col.dict_is_canonical = true;
    col.dict_is_sorted_lex = true;
    col.ref_table_hash = 0ULL;
    col.ref_table_rows = 0ULL;
    col.ref_col_idx = 0u;
    return true;
}

bool PatternHasNonAsciiBytes(const std::string &pat) {
    for (size_t i = 0u; i < pat.size(); ++i) {
        if (static_cast<uint8_t>(pat[i]) >= 0x80u) {
            return true;
        }
    }
    return false;
}

bool PatternHasNonAsciiBytes(const std::vector<uint8_t> &pat_bytes) {
    for (size_t i = 0u; i < pat_bytes.size(); ++i) {
        if (pat_bytes[i] >= 0x80u) {
            return true;
        }
    }
    return false;
}

std::string Utf8LowerPattern(const std::string &pat) {
    std::string out;
    out.reserve(pat.size());
    size_t pos = 0u;
    while (pos < pat.size()) {
        const unsigned char lead = static_cast<unsigned char>(pat[pos]);
        if (lead < 0x80u) {
            out.push_back((lead >= 'A' && lead <= 'Z') ? static_cast<char>(lead + ('a' - 'A'))
                                                       : pat[pos]);
            ++pos;
            continue;
        }
        const size_t expected_len = Utf8SeqLenFromLeadByte(lead);
        if (pos + expected_len > pat.size()) {
            out.push_back(pat[pos]);
            ++pos;
            continue;
        }
        int sz = 0;
        const int32_t cp = Utf8Proc::UTF8ToCodepoint(pat.data() + pos, sz);
        if (cp < 0 || sz <= 0 || pos + static_cast<size_t>(sz) > pat.size()) {
            out.push_back(pat[pos]);
            ++pos;
            continue;
        }
        const int32_t lower_cp = Utf8Proc::CodepointToLower(cp);
        char buf[8];
        int out_sz = 0;
        if (Utf8Proc::CodepointToUtf8(lower_cp, out_sz, buf) && out_sz > 0) {
            out.append(buf, static_cast<size_t>(out_sz));
        } else {
            out.append(pat.data() + pos, static_cast<size_t>(sz));
        }
        pos += static_cast<size_t>(sz);
    }
    return out;
}

bool EvaluateUnicodeLowerOnGpu(ExecRuntimeState &state, const DeviceColumn &src_col,
                               DeviceColumn &out_col) {
    if (src_col.dtype != TENZZA_DTYPE_VARCHAR) {
        return false;
    }
    if (src_col.row_count == 0ULL) {
        out_col = AllocateDeviceColumn(
            LogicalType::VARCHAR, TENZZA_DTYPE_VARCHAR, 0ULL, 0ULL, true, state.device_id);
        return true;
    }
    DeviceTable dummy;
    dummy.row_count = src_col.row_count;
    dummy.device_id = state.device_id;
    if ((state.disable_specializations || state.forced_variant == "str.unicode_case_2pass") &&
        r7_ops::TryEvalUnicodeCase2PassMaskedOnGpu(state, dummy, src_col, false,
                                                   LogicalType::VARCHAR, out_col)) {
        return true;
    }
    if (TryEvalExtendedStringTransformOnGpu(state, TENZZA_STR_OP_LOWER_UTF8_BMP, "lower",
                                            src_col, nullptr, nullptr, LogicalType::VARCHAR,
                                            out_col)) {
        return true;
    }
    if (r7_ops::TryEvalUnicodeCase2PassMaskedOnGpu(state, dummy, src_col, false,
                                                   LogicalType::VARCHAR, out_col)) {
        return true;
    }
    return false;
}

bool TryEvalNonAsciiIlikeOnGpu(ExecRuntimeState &state, const DeviceColumn &hay,
                               const std::string &pat, bool is_neg, DeviceColumn &out_col) {
    if (!PatternHasNonAsciiBytes(pat)) {
        return false;
    }
    const std::string lower_pat = Utf8LowerPattern(pat);
    LoweredStringOp cs_sop;
    int32_t pfail = 0;
    std::string perr;
    if (!ExprProgramLowerer::ParseLikePattern(lower_pat, is_neg, false, cs_sop, pfail, perr,
                                              false)) {
        return false;
    }
    if (hay.row_count == 0ULL) {
        out_col = AllocateDeviceColumn(
            LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL, 0ULL, 0ULL, true, state.device_id);
        return true;
    }
    if (IsEligibleForTransientDictUnaryLut(state, hay)) {
        if (hay.dict_cardinality == 0u) {
            out_col = MakeAllNullColumnOnGpu(LogicalType::BOOLEAN, hay.row_count, state.device_id);
            return true;
        }
        DeviceColumn dict_flat = MakeFlatDictEntriesColumn(hay, state.device_id);
        DeviceColumn lowered_dict;
        if (!EvaluateUnicodeLowerOnGpu(state, dict_flat, lowered_dict)) {
            return false;
        }
        DeviceColumn lut = expr_eval_detail::EvaluateStringOpOnGpu(state, cs_sop, lowered_dict);
        out_col = GatherLutByTransientDictCodesOnGpu(state, lut, hay);
        return true;
    }
    DeviceColumn lowered_hay;
    if (!EvaluateUnicodeLowerOnGpu(state, hay, lowered_hay)) {
        return false;
    }
    out_col = expr_eval_detail::EvaluateStringOpOnGpu(state, cs_sop, lowered_hay);
    return true;
}

bool TryEvalNonAsciiIlikeLoweredOpOnGpu(ExecRuntimeState &state, const DeviceColumn &hay,
                                        const LoweredStringOp &op, DeviceColumn &out_col) {
    if (!op.has_like_desc || op.like_desc.case_insensitive == 0u ||
        !PatternHasNonAsciiBytes(op.pattern_storage)) {
        return false;
    }
    LoweredStringOp cs_op = op;
    cs_op.pattern_storage.clear();
    cs_op.like_desc.case_insensitive = 0u;

    const uint32_t num_segs =
        std::min<uint32_t>(op.like_desc.num_segments,
                           static_cast<uint32_t>(TENZZA_STRING_LIKE_MAX_SEGMENTS));
    for (uint32_t s = 0u; s < num_segs; ++s) {
        const uint32_t off = op.like_desc.seg_offsets[s];
        const uint32_t len = op.like_desc.seg_lengths[s];
        if (static_cast<size_t>(off) + static_cast<size_t>(len) > op.pattern_storage.size()) {
            return false;
        }
        const std::string seg_str(
            reinterpret_cast<const char *>(op.pattern_storage.data() + off),
            static_cast<size_t>(len));
        const std::string low_seg = Utf8LowerPattern(seg_str);
        cs_op.like_desc.seg_offsets[s] = static_cast<uint32_t>(cs_op.pattern_storage.size());
        cs_op.like_desc.seg_lengths[s] = static_cast<uint32_t>(low_seg.size());
        cs_op.pattern_storage.insert(cs_op.pattern_storage.end(), low_seg.begin(), low_seg.end());
    }
    cs_op.SyncPointers();

    if (hay.row_count == 0ULL) {
        out_col = AllocateDeviceColumn(
            LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL, 0ULL, 0ULL, true, state.device_id);
        return true;
    }
    if (IsEligibleForTransientDictUnaryLut(state, hay)) {
        if (hay.dict_cardinality == 0u) {
            out_col = MakeAllNullColumnOnGpu(LogicalType::BOOLEAN, hay.row_count, state.device_id);
            return true;
        }
        DeviceColumn dict_flat = MakeFlatDictEntriesColumn(hay, state.device_id);
        DeviceColumn lowered_dict;
        if (!EvaluateUnicodeLowerOnGpu(state, dict_flat, lowered_dict)) {
            return false;
        }
        DeviceColumn lut = expr_eval_detail::EvaluateStringOpOnGpu(state, cs_op, lowered_dict);
        out_col = GatherLutByTransientDictCodesOnGpu(state, lut, hay);
        return true;
    }
    DeviceColumn lowered_hay;
    if (!EvaluateUnicodeLowerOnGpu(state, hay, lowered_hay)) {
        return false;
    }
    out_col = expr_eval_detail::EvaluateStringOpOnGpu(state, cs_op, lowered_hay);
    return true;
}

} // namespace tenzza
} // namespace duckdb
