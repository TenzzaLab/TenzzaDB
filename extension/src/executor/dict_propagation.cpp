// SPDX-License-Identifier: Apache-2.0
// Cross-operator dictionary-as-integer propagation and native GPU Unicode UTF-8
// ILIKE lowering (strict -std=c++11; ZERO SC-07 tier-flag tokens).

#include "executor/dict_propagation.hpp"

#include "abi/nested_column_bridge.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "abi/string_expr_loader.hpp"
#include "common/error_and_cancel.hpp"
#include "executor/expr_eval_ext.hpp"
#include "executor/expr_eval_internal.hpp"
#include "executor/expr_eval_dyn_dispatch.hpp"
#include "executor/join_runtime_aqe.hpp"
#include "executor/ops_agg_dict_lift.hpp"
#include "executor/ops_m4_general.hpp"
#include "executor/ops_window_partitioned.hpp"
#include "planner/dict_peel_and_weighted_plan.hpp"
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
bool HasBinaryCollation(const LogicalType &lt) { return lt.id() != LogicalTypeId::VARCHAR || StringType::GetCollation(lt).empty(); }
DeviceBuffer CopyOrShareRowValidBitsOnGpu(const DeviceColumn &td, int32_t device_id) {
    if (!td.valid_bits.Empty()) return td.valid_bits.Share();
    if (td.borrowed_valid_bits == nullptr || td.row_count == 0ULL) return DeviceBuffer();
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (!papi.library_loaded || papi.gather == nullptr) throw NotImplementedException("GPU primitives gather unavailable");
    const uint64_t words = BitmaskWordCount(td.row_count); DeviceBuffer copy(words * sizeof(uint64_t), device_id);
    TenzzaColumnView sv{};
    sv.d_data = const_cast<uint64_t *>(td.borrowed_valid_bits); sv.row_count = words; sv.dtype = TENZZA_DTYPE_U64;
    sv.storage_kind = TENZZA_STORAGE_FLAT; TenzzaColumnView dv = sv; dv.d_data = copy.Data();
    CheckPrimStatus(papi.gather(&sv, nullptr, words, 0u, &dv, device_id), "DictPropagation:copy_row_valid_bits");
    return copy;
}
DeviceColumn MakeFlatDictEntriesColumn(const DeviceColumn &td, int32_t device_id) {
    DeviceColumn d; d.logical_type = td.logical_type; d.dtype = TENZZA_DTYPE_VARCHAR; d.row_count = td.dict_cardinality;
    d.byte_count = td.byte_count; d.has_nulls = !td.dict_valid_bits.Empty(); d.device_id = device_id;
    d.storage_kind = TENZZA_STORAGE_FLAT; d.data = td.data.Share(); d.offsets = td.offsets.Share(); d.lengths = td.lengths.Share();
    if (!td.dict_valid_bits.Empty()) d.valid_bits = td.dict_valid_bits.Share();
    if (d.row_count > 0ULL && d.lengths.Empty() && !d.offsets.Empty()) EnsureVarcharLengthsOnGpu(d, device_id);
    return d;
}
DeviceColumn GatherLutByTransientDictCodesOnGpu(ExecRuntimeState &state, const DeviceColumn &lut, const DeviceColumn &td) {
    if (td.row_count == 0ULL) return AllocateDeviceColumn(lut.logical_type, lut.dtype, 0ULL, 0ULL, true, state.device_id);
    DeviceColumn out = GatherColumn(lut, reinterpret_cast<const int32_t *>(td.DictCodesPtr()), td.row_count, true, state.device_id);
    state.RecordKernelLaunch(1ULL);
    if (td.has_nulls && td.ValidBitsPtr() != nullptr) {
        DeviceBuffer row_valid = CopyOrShareRowValidBitsOnGpu(td, state.device_id);
        if (!row_valid.Empty()) {
            if (out.has_nulls && !out.valid_bits.Empty()) {
                out.valid_bits = IntersectBitmasksOnGpu(out.valid_bits, row_valid, td.row_count, state.device_id); state.RecordKernelLaunch(1ULL);
            } else { out.valid_bits = std::move(row_valid); }
            out.has_nulls = true;
        }
    }
    return out;
}
bool LiftStoreRefToIdentityTransientDict(const DeviceColumn &src, int32_t device_id,
                                         bool canonicalize, DeviceColumn &dst_out) {
    if ((src.storage_kind != TENZZA_STORAGE_VARCHAR_DICT_REF &&
         src.storage_kind != TENZZA_STORAGE_VARCHAR_NATIVE_REF) ||
        src.dtype != TENZZA_DTYPE_VARCHAR || src.device_id != device_id || device_id != 0) {
        return false;
    }
    const StringExprEngineApiTable &sapi = GetStringExprEngineApi();
    if (!sapi.HasTransientDictApi()) return false;
    TenzzaTransientDictOpDesc id_op{};
    id_op.op_kind = TENZZA_TDICT_OP_IDENTITY;
    const TenzzaColumnView src_view = src.MakeViewAllowIndexed();
    TenzzaColumnView dst_view{};
    uint8_t owns_codes = 0u;
    const int32_t rc = sapi.expr_eval_transient_dict_string(
        &src_view, &id_op, 1u, canonicalize ? 1u : 0u, &dst_view, &owns_codes, device_id);
    if (rc != TENZZA_EXPR_OK) return false;
    return AdoptIdentityTransientDictView(src, src_view, dst_view, owns_codes, src.row_count, device_id, dst_out);
}
DeviceBuffer CopyOrShareDictCodesOnGpu(ExecRuntimeState &state, const DeviceColumn &td) {
    if (!td.dict_codes.Empty()) return td.dict_codes.Share();
    if (!td.borrowed_dict_codes || td.row_count == 0ULL) return DeviceBuffer();
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (!papi.library_loaded || !papi.gather) throw NotImplementedException("GPU primitives gather unavailable");
    DeviceBuffer copy(td.row_count * sizeof(uint32_t), state.device_id);
    TenzzaColumnView sv{}; sv.d_data = const_cast<uint32_t *>(td.borrowed_dict_codes); sv.row_count = td.row_count;
    sv.dtype = TENZZA_DTYPE_U32; sv.storage_kind = TENZZA_STORAGE_FLAT; TenzzaColumnView dv = sv; dv.d_data = copy.Data();
    CheckPrimStatus(papi.gather(&sv, nullptr, td.row_count, 0u, &dv, state.device_id), "DictPropagation:copy_dict_codes");
    state.RecordKernelLaunch(1ULL); return copy;
}
bool WrapTransientDictAsExactNullU32OnGpu(ExecRuntimeState &state, const DeviceColumn &td, DeviceColumn &u32_out) {
    if (!td.IsTransientDict() || td.device_id != state.device_id) return false;
    if (td.row_count == 0ULL) {
        u32_out = AllocateDeviceColumn(LogicalType::UINTEGER, TENZZA_DTYPE_U32, 0ULL, 0ULL, true, state.device_id);
        return true;
    }
    if (td.DictCodesPtr() == nullptr) return false;
    DeviceBuffer codes_buf = CopyOrShareDictCodesOnGpu(state, td);
    if (codes_buf.Empty()) return false;
    DeviceColumn u32_col; u32_col.logical_type = LogicalType::UINTEGER; u32_col.dtype = TENZZA_DTYPE_U32;
    u32_col.row_count = td.row_count; u32_col.device_id = state.device_id;
    u32_col.storage_kind = TENZZA_STORAGE_FLAT; u32_col.data = std::move(codes_buf); u32_col.has_nulls = false;
    const bool maybe_has_nulls = td.has_nulls || (td.ValidBitsPtr() != nullptr) || !td.dict_valid_bits.Empty() || (td.dict_cardinality == 0u);
    if (!maybe_has_nulls) { u32_out = std::move(u32_col); return true; }
    if (td.dict_cardinality == 0u) { u32_out = MakeAllNullColumnOnGpu(LogicalType::UINTEGER, td.row_count, state.device_id); return true; }
    TenzzaExprProgramDesc prog{};
    prog.num_instructions = 3u; prog.output_reg = 2u; prog.output_dtype = TENZZA_DTYPE_BOOL; prog.num_inputs = 1u; prog.max_live_regs = 3u;
    expr_eval_detail::SetInstr(prog.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, 0u, TENZZA_DTYPE_U32);
    expr_eval_detail::SetInstr(prog.instructions[1], TENZZA_EOP_CONSTANT, 1u, 0u, 0u, 0u, TENZZA_DTYPE_U32, 0u, 0u,
                               static_cast<int64_t>(td.dict_cardinality), static_cast<uint64_t>(td.dict_cardinality));
    expr_eval_detail::SetInstr(prog.instructions[2], TENZZA_EOP_LESS_THAN, 2u, 0u, 1u, 0u, TENZZA_DTYPE_BOOL);
    std::vector<const DeviceColumn *> ins(1u, &u32_col);
    DeviceColumn code_in_range = RunCompiledProgramOnGpu(state, prog, ins, LogicalType::BOOLEAN);
    DeviceBuffer combined_valid = PackBoolColumnToBitmaskOnGpu(code_in_range, state.device_id); state.RecordKernelLaunch(1ULL);
    if (!td.dict_valid_bits.Empty()) {
        DeviceColumn dict_ok_lut = MakeConstantColumnOnGpu(Value::BOOLEAN(true), LogicalType::BOOLEAN, td.dict_cardinality, state.device_id);
        dict_ok_lut.valid_bits = td.dict_valid_bits.Share(); dict_ok_lut.has_nulls = true;
        DeviceColumn row_dict_ok = GatherColumn(
            dict_ok_lut, reinterpret_cast<const int32_t *>(td.DictCodesPtr()), td.row_count, true, state.device_id);
        state.RecordKernelLaunch(1ULL); DeviceBuffer dict_bits = PackBoolColumnToBitmaskOnGpu(row_dict_ok, state.device_id);
        state.RecordKernelLaunch(1ULL); combined_valid = IntersectBitmasksOnGpu(combined_valid, dict_bits, td.row_count, state.device_id);
        state.RecordKernelLaunch(1ULL);
    }
    if (td.ValidBitsPtr() != nullptr) {
        DeviceBuffer row_valid = CopyOrShareRowValidBitsOnGpu(td, state.device_id);
        if (!row_valid.Empty()) {
            combined_valid = IntersectBitmasksOnGpu(combined_valid, row_valid, td.row_count, state.device_id); state.RecordKernelLaunch(1ULL);
        }
    }
    u32_col.valid_bits = std::move(combined_valid); u32_col.has_nulls = true; u32_out = std::move(u32_col);
    return true;
}
size_t Utf8SeqLenFromLeadByte(unsigned char lead) {
    if (lead < 0x80u) return 1u;
    if ((lead & 0xE0u) == 0xC0u) return 2u;
    if ((lead & 0xF0u) == 0xE0u) return 3u;
    if ((lead & 0xF8u) == 0xF0u) return 4u;
    return 1u;
}
bool EvalLoweredNonAsciiLikeHelper(ExecRuntimeState &state, const DeviceColumn &hay, const LoweredStringOp &cs_op, DeviceColumn &out_col) {
    if (hay.row_count == 0ULL) {
        out_col = AllocateDeviceColumn(LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL, 0ULL, 0ULL, true, state.device_id);
        return true;
    }
    if (IsEligibleForTransientDictUnaryLut(state, hay)) {
        if (hay.dict_cardinality == 0u) { out_col = MakeAllNullColumnOnGpu(LogicalType::BOOLEAN, hay.row_count, state.device_id); return true; }
        DeviceColumn dict_flat = MakeFlatDictEntriesColumn(hay, state.device_id); DeviceColumn lowered_dict;
        if (!EvaluateUnicodeLowerOnGpu(state, dict_flat, lowered_dict)) return false;
        DeviceColumn lut = expr_eval_detail::EvaluateStringOpOnGpu(state, cs_op, lowered_dict);
        out_col = GatherLutByTransientDictCodesOnGpu(state, lut, hay);
        return true;
    }
    DeviceColumn lowered_hay;
    if (!EvaluateUnicodeLowerOnGpu(state, hay, lowered_hay)) return false;
    out_col = expr_eval_detail::EvaluateStringOpOnGpu(state, cs_op, lowered_hay);
    return true;
}
} // namespace
bool EvalDictPeeledExprOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                             const Expression &expr, ExprLoweringSite site, DeviceColumn &out_col) {
    size_t slot = 0u;
    if (state.EffectiveExecutionTier() == ExecutionTier::Tier1Base || !state.forced_variant.empty() ||
        state.in_dict_peel_eval || input.row_count == 0ULL ||
        !IsExprEligibleForDictPeel(expr, input.bindings, input.columns.size(), slot)) return false;
    const DeviceColumn &src = input.columns[slot];
    const bool is_ref = (src.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF);
    if (src.host_source || src.IsIndexedStoreRef() || src.dtype != TENZZA_DTYPE_VARCHAR ||
        src.device_id != state.device_id || src.row_count != input.row_count || !HasBinaryCollation(src.logical_type) ||
        (!is_ref && src.storage_kind != TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT)) return false;
    uint64_t eff_rows = EffectiveObservedRows(input);
    if (input.has_filter_bitmask && !input.has_filter_surviving_count && !input.filter_bitmask.Empty()) {
        uint64_t pop = 0ULL;
        if (ops_detail::CountBitmaskSetBitsOnGpu(state, input.filter_bitmask, input.row_count, pop)) eff_rows = std::min<uint64_t>(pop, input.row_count);
    }
    if (eff_rows == 0ULL) return false;
    std::vector<uint8_t> pin_mask(input.columns.size(), 0u); if (is_ref) pin_mask[slot] = 1u;
    ops_detail::ScopedStoreRefPinGuard pin_guard(input, pin_mask);
    DeviceColumn lifted_td;
    if (is_ref && !LiftStoreRefToIdentityTransientDict(src, state.device_id, false, lifted_td)) return false;
    const DeviceColumn &td = is_ref ? lifted_td : src; const uint32_t m = td.dict_cardinality;
    if (m == 0u || m > kMaxDictLutCard || !td.DictCodesPtr() || eff_rows <= static_cast<uint64_t>(m) * 4ULL) return false;
    const bool needs_null = td.has_nulls || (td.ValidBitsPtr() != nullptr) || !td.dict_valid_bits.Empty();
    DeviceColumn dict_flat = MakeFlatDictEntriesColumn(td, state.device_id);
    if (needs_null) {
        std::vector<int32_t> hids(static_cast<size_t>(m) + 1u);
        for (uint32_t i = 0u; i < m; ++i) hids[i] = static_cast<int32_t>(i);
        hids[m] = -1; DeviceBuffer dids(hids.size() * sizeof(int32_t), state.device_id); dids.CopyFromHost(&hids[0], hids.size() * sizeof(int32_t));
        dict_flat = GatherColumn(dict_flat, dids.As<int32_t>(), static_cast<uint64_t>(m) + 1ULL, true, state.device_id);
    }
    DeviceTable tiny; tiny.row_count = dict_flat.row_count; tiny.device_id = state.device_id; tiny.has_filter_bitmask = false;
    if (slot < input.bindings.size()) tiny.bindings.push_back(input.bindings[slot]);
    tiny.columns.push_back(std::move(dict_flat));
    unique_ptr<Expression> remapped = CloneExprWithBoundRefRemap(expr, slot, 0u);
    if (!remapped) return false;
    const auto saved_vars = state.stats.executed_variants;
    const std::string saved_pvar = state.stats.primary_variant, saved_pfam = state.stats.primary_operator_family;
    auto restore_stats = [&]() { state.stats.executed_variants = saved_vars; state.stats.primary_variant = saved_pvar; state.stats.primary_operator_family = saved_pfam; };
    struct ScopedClearMask {
        const ExecRuntimeState &s; const DeviceTable *prev;
        explicit ScopedClearMask(const ExecRuntimeState &st) : s(st), prev(dyn_dispatch::GetActiveFilterMaskTable(st)) { if (prev) dyn_dispatch::PopActiveFilterMask(s, nullptr); }
        ~ScopedClearMask() { if (prev) dyn_dispatch::PopActiveFilterMask(s, prev); }
    } clear_mask(state);
    DeviceColumn ed;
    try { ScopedActivePlanGuard pg(state, nullptr); ScopedDictPeelEvalGuard dg(state); ed = EvaluateExprOnGpu(state, tiny, *remapped, site); }
    catch (const InterruptException &) { throw; } catch (const GpuVramBudgetExceeded &) { throw; } catch (const OutOfMemoryException &) { throw; }
    catch (const Exception &) { restore_stats(); return false; }
    if (ed.IsNativeNested() || ed.row_count != tiny.row_count) { restore_stats(); return false; }
    if (ed.host_source) { DeviceTable et; et.row_count = ed.row_count; et.device_id = state.device_id; et.columns.push_back(std::move(ed)); EnsureHostTableUploadedToGpu(state, et); ed = std::move(et.columns[0]); }
    if (ed.IsStoreRef()) EnsureFlatOnGpu(ed, state.device_id);
    if (ed.dtype == TENZZA_DTYPE_VARCHAR && ed.row_count > 0ULL && ed.lengths.Empty() && !ed.offsets.Empty()) EnsureVarcharLengthsOnGpu(ed, state.device_id);
    const uint64_t n = td.row_count; const bool ret_vdict = (ed.dtype == TENZZA_DTYPE_VARCHAR && ed.logical_type.id() == LogicalTypeId::VARCHAR);
    DeviceColumn mapped;
    if (needs_null) {
        DeviceColumn su32; su32.logical_type = LogicalType::UINTEGER; su32.dtype = TENZZA_DTYPE_U32; su32.row_count = n; su32.device_id = state.device_id; su32.storage_kind = TENZZA_STORAGE_FLAT;
        su32.data = CopyOrShareDictCodesOnGpu(state, td); if (td.has_nulls) su32.valid_bits = CopyOrShareRowValidBitsOnGpu(td, state.device_id); su32.has_nulls = !su32.valid_bits.Empty();
        mapped = ops_detail::BuildMappedDictCodesOnGpu(state, su32, m, static_cast<int32_t>(m), !ret_vdict);
    }
    if (ret_vdict) {
        DeviceColumn res; res.logical_type = ed.logical_type; res.dtype = TENZZA_DTYPE_VARCHAR; res.row_count = n; res.byte_count = ed.byte_count;
        res.device_id = state.device_id; res.storage_kind = TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT; res.dict_cardinality = static_cast<uint32_t>(tiny.row_count);
        res.data = ed.data.Share(); res.offsets = ed.offsets.Share(); res.lengths = ed.lengths.Share();
        if (ed.has_nulls && ed.ValidBitsPtr() != nullptr) { res.dict_valid_bits = CopyOrShareRowValidBitsOnGpu(ed, state.device_id); res.has_nulls = !res.dict_valid_bits.Empty(); }
        res.dict_codes = needs_null ? std::move(mapped.data) : CopyOrShareDictCodesOnGpu(state, td);
        out_col = std::move(res); return true;
    }
    out_col = GatherColumn(ed, needs_null ? mapped.data.As<int32_t>() : reinterpret_cast<const int32_t *>(td.DictCodesPtr()), n, false, state.device_id);
    state.RecordKernelLaunch(1ULL); return true;
}
bool IsEligibleForTransientDictUnaryLut(const ExecRuntimeState &state, const DeviceColumn &dict_col) {
    if (state.EffectiveExecutionTier() == ExecutionTier::Tier1Base) return false;
    if (!dict_col.IsTransientDict() || dict_col.dtype != TENZZA_DTYPE_VARCHAR) return false;
    if (dict_col.DictCodesPtr() == nullptr || dict_col.row_count == 0ULL) return false;
    if (dict_col.dict_cardinality > kMaxDictLutCard) return false;
    return dict_col.row_count > static_cast<uint64_t>(dict_col.dict_cardinality) * 4ULL;
}
bool EvalUnaryStringOpOnTransientDict(ExecRuntimeState &state, const DeviceColumn &dict_col,
                                         const LoweredStringOp &op, const LogicalType &out_ltype, TenzzaDType out_dtype, DeviceColumn &out_col) {
    if (!IsEligibleForTransientDictUnaryLut(state, dict_col)) return false;
    if (out_dtype != TENZZA_DTYPE_BOOL && out_dtype != TENZZA_DTYPE_I64) return false;
    if (dict_col.dict_cardinality == 0u) { out_col = MakeAllNullColumnOnGpu(out_ltype, dict_col.row_count, state.device_id); return true; }
    DeviceColumn dict_flat = MakeFlatDictEntriesColumn(dict_col, state.device_id);
    DeviceColumn lut = expr_eval_detail::EvaluateStringOpOnGpu(state, op, dict_flat);
    out_col = GatherLutByTransientDictCodesOnGpu(state, lut, dict_col); out_col.logical_type = out_ltype;
    return true;
}
bool EvalStringCmpConstOnTransientDict(ExecRuntimeState &state, const DeviceColumn &dict_col,
                                          TenzzaExprOp cmp_op, const Value &rhs_const, bool dict_on_lhs, DeviceColumn &out_col) {
    if (!IsEligibleForTransientDictUnaryLut(state, dict_col)) return false;
    if (cmp_op != TENZZA_EOP_EQUAL && cmp_op != TENZZA_EOP_NOT_EQUAL && cmp_op != TENZZA_EOP_LESS_THAN && cmp_op != TENZZA_EOP_LESS_THAN_OR_EQUAL &&
        cmp_op != TENZZA_EOP_GREATER_THAN && cmp_op != TENZZA_EOP_GREATER_THAN_OR_EQUAL) { return false; }
    if (rhs_const.IsNull() || dict_col.dict_cardinality == 0u) {
        out_col = MakeAllNullColumnOnGpu(LogicalType::BOOLEAN, dict_col.row_count, state.device_id);
        return true;
    }
    DeviceColumn dict_flat = MakeFlatDictEntriesColumn(dict_col, state.device_id);
    DeviceColumn const_col = MakeConstantColumnOnGpu(rhs_const, dict_col.logical_type, dict_flat.row_count, state.device_id);
    DeviceColumn lut = dict_on_lhs ? expr_eval_detail::EvalBinaryVmOp(state, cmp_op, dict_flat, const_col, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL)
            : expr_eval_detail::EvalBinaryVmOp(state, cmp_op, const_col, dict_flat, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
    out_col = GatherLutByTransientDictCodesOnGpu(state, lut, dict_col);
    return true;
}
bool EvalInListOnTransientDict(ExecRuntimeState &state, const DeviceColumn &dict_col,
                                  const TenzzaColumnView *list_view_ptr, uint8_t list_has_null, bool is_not_in, DeviceColumn &out_col) {
    if (state.EffectiveExecutionTier() == ExecutionTier::Tier1Base || !dict_col.IsTransientDict() || !dict_col.DictCodesPtr()) return false;
    if (list_view_ptr == nullptr && list_has_null == 0u) {
        out_col = MakeConstantColumnOnGpu(Value::BOOLEAN(is_not_in), LogicalType::BOOLEAN, dict_col.row_count, state.device_id);
        state.RecordVariant("expr.in_list", "expr_in_list"); state.RecordKernelLaunch(1ULL);
        return true;
    }
    if (dict_col.dict_cardinality == 0u) {
        out_col = MakeAllNullColumnOnGpu(LogicalType::BOOLEAN, dict_col.row_count, state.device_id);
        state.RecordVariant("expr.in_list", "expr_in_list"); state.RecordKernelLaunch(1ULL);
        return true;
    }
    const StringExprEngineApiTable &api = GetStringExprEngineApi();
    if (!api.library_loaded || api.expr_eval_in_list == nullptr) return false;
    DeviceColumn dict_flat = MakeFlatDictEntriesColumn(dict_col, state.device_id);
    DeviceColumn lut = AllocateDeviceColumn(LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL, dict_flat.row_count, 0ULL, true, state.device_id);
    const TenzzaColumnView dict_view = dict_flat.MakeView(); TenzzaColumnView lut_view = lut.MakeMutableView();
    const int32_t rc = api.expr_eval_in_list(&dict_view, list_view_ptr, list_has_null, is_not_in ? 1u : 0u, &lut_view, state.device_id);
    if (rc == TENZZA_EXPR_ERR_UNSUPPORTED) return false;
    if (rc != TENZZA_EXPR_OK) MapExprEngineStatusToDuckDBException(rc, "tenzza_expr_eval_in_list");
    lut.row_count = lut_view.row_count; lut.has_nulls = (lut_view.has_nulls != 0u); state.RecordVariant("expr.in_list", "expr_in_list");
    state.RecordKernelLaunch(1ULL); out_col = GatherLutByTransientDictCodesOnGpu(state, lut, dict_col);
    return true;
}
bool BindSharedDictJoinKeyAsU32(ExecRuntimeState &state, const DeviceColumn &build_key,
                                   const DeviceColumn &probe_key, uint8_t cmp_op, DeviceColumn &u32_build_out, DeviceColumn &u32_probe_out) {
    if (state.EffectiveExecutionTier() == ExecutionTier::Tier1Base || cmp_op != TENZZA_JOIN_CMP_EQ ||
        build_key.dtype != TENZZA_DTYPE_VARCHAR || probe_key.dtype != TENZZA_DTYPE_VARCHAR ||
        build_key.device_id != state.device_id || probe_key.device_id != state.device_id ||
        !HasBinaryCollation(build_key.logical_type) || !HasBinaryCollation(probe_key.logical_type)) { return false; }
    if (state.active_node_plan != nullptr && state.active_node_plan->cost_selected && !state.active_node_plan->dict_meta.can_lift_join_on_codes) {
        return false;
    }
    if (build_key.IsTransientDict() && probe_key.IsTransientDict() && build_key.dict_is_canonical && probe_key.dict_is_canonical &&
        build_key.dict_cardinality == probe_key.dict_cardinality) {
        const bool same_alloc = (build_key.data.AllocId() != 0ULL && build_key.data.AllocId() == probe_key.data.AllocId());
        const bool same_origin = (build_key.ref_table_hash != 0ULL && build_key.ref_table_hash == probe_key.ref_table_hash &&
             build_key.ref_table_rows == probe_key.ref_table_rows && build_key.ref_col_idx == probe_key.ref_col_idx);
        if (same_alloc || same_origin) {
            return WrapTransientDictAsExactNullU32OnGpu(state, build_key, u32_build_out) &&
                   WrapTransientDictAsExactNullU32OnGpu(state, probe_key, u32_probe_out);
        }
        return false;
    }
    const bool b_ref = (build_key.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF);
    const bool p_ref = (probe_key.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF);
    const bool b_td = (build_key.IsTransientDict() && build_key.dict_is_canonical && build_key.ref_table_hash != 0ULL);
    const bool p_td = (probe_key.IsTransientDict() && probe_key.dict_is_canonical && probe_key.ref_table_hash != 0ULL);
    if ((b_ref || b_td) && (p_ref || p_td) && build_key.ref_table_hash != 0ULL && build_key.ref_table_hash == probe_key.ref_table_hash &&
        build_key.ref_table_rows == probe_key.ref_table_rows && build_key.ref_col_idx == probe_key.ref_col_idx) {
        DeviceColumn b_holder, p_holder; const DeviceColumn *b_ptr = &build_key; const DeviceColumn *p_ptr = &probe_key;
        if (b_ref) {
            if (!LiftStoreRefToIdentityTransientDict(build_key, state.device_id, false, b_holder)) return false;
            b_ptr = &b_holder;
        }
        if (p_ref) {
            if (!LiftStoreRefToIdentityTransientDict(probe_key, state.device_id, false, p_holder)) return false;
            p_ptr = &p_holder;
        }
        if (!b_ptr->dict_is_canonical || !p_ptr->dict_is_canonical || b_ptr->dict_cardinality != p_ptr->dict_cardinality) return false;
        return WrapTransientDictAsExactNullU32OnGpu(state, *b_ptr, u32_build_out) &&
               WrapTransientDictAsExactNullU32OnGpu(state, *p_ptr, u32_probe_out);
    }
    if (build_key.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF &&
        probe_key.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF &&
        build_key.ref_table_hash != 0ULL && build_key.ref_table_hash == probe_key.ref_table_hash &&
        build_key.ref_table_rows == probe_key.ref_table_rows && build_key.ref_col_idx == probe_key.ref_col_idx) {
        DeviceColumn b_holder, p_holder;
        if (!LiftStoreRefToIdentityTransientDict(build_key, state.device_id, true, b_holder) ||
            !LiftStoreRefToIdentityTransientDict(probe_key, state.device_id, true, p_holder)) {
            return false;
        }
        if (!b_holder.dict_is_canonical || !p_holder.dict_is_canonical ||
            b_holder.dict_cardinality != p_holder.dict_cardinality) {
            return false;
        }
        return WrapTransientDictAsExactNullU32OnGpu(state, b_holder, u32_build_out) &&
               WrapTransientDictAsExactNullU32OnGpu(state, p_holder, u32_probe_out);
    }
    return false;
}
bool BindCrossTableDictRemapJoinKeyAsU32(ExecRuntimeState &state, const DeviceColumn &build_key,
                                         const DeviceColumn &probe_key, uint8_t cmp_op,
                                         DeviceColumn &u32_build_out, DeviceColumn &u32_probe_out) {
    if (cmp_op != TENZZA_JOIN_CMP_EQ || build_key.dtype != TENZZA_DTYPE_VARCHAR ||
        probe_key.dtype != TENZZA_DTYPE_VARCHAR || build_key.device_id != state.device_id ||
        probe_key.device_id != state.device_id || !HasBinaryCollation(build_key.logical_type) ||
        !HasBinaryCollation(probe_key.logical_type) || build_key.row_count == 0ULL ||
        probe_key.row_count == 0ULL || build_key.row_count > static_cast<uint64_t>(INT32_MAX)) {
        return false;
    }
    const NativeAnalyticalApiTable &napi = GetNativeAnalyticalApi();
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (!napi.library_loaded || !napi.join_core_eval || !papi.library_loaded ||
        !papi.histogram_scatter || !papi.device_memset) {
        return false;
    }
    DeviceColumn p_holder;
    const DeviceColumn *p_td = nullptr;
    if (probe_key.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF) {
        if (!LiftStoreRefToIdentityTransientDict(probe_key, state.device_id, false, p_holder)) return false;
        p_td = &p_holder;
    } else if (probe_key.IsTransientDict()) {
        if (probe_key.dict_is_canonical) {
            p_td = &probe_key;
        } else {
            p_holder = CanonicalizeTransientDictOnGpu(probe_key, state.device_id);
            if (!p_holder.IsTransientDict() || !p_holder.dict_is_canonical) return false;
            p_td = &p_holder;
        }
    } else {
        return false;
    }
    const uint32_t m = p_td->dict_cardinality;
    const uint64_t n_dim = build_key.row_count;
    const uint64_t n_fact = probe_key.row_count;
    if (m == 0u || m > kMaxDictLutCard || !p_td->dict_is_canonical || p_td->DictCodesPtr() == nullptr ||
        n_fact <= static_cast<uint64_t>(m) * 4ULL || n_dim > std::max<uint64_t>(65536ULL, n_fact / 2ULL)) {
        return false;
    }
    DeviceColumn dict_flat = MakeFlatDictEntriesColumn(*p_td, state.device_id);
    DeviceColumn b_work = ShareColumn(build_key);
    DeviceBuffer b_valid_out;
    bool b_has_nulls_out = false;
    if (b_work.IsTransientDict()) {
        if (!b_work.dict_is_canonical) b_work = CanonicalizeTransientDictOnGpu(b_work, state.device_id);
        if (b_work.has_nulls || b_work.ValidBitsPtr() != nullptr || !b_work.dict_valid_bits.Empty()) {
            DeviceColumn b_tmp_u32;
            if (!WrapTransientDictAsExactNullU32OnGpu(state, b_work, b_tmp_u32)) return false;
            b_valid_out = std::move(b_tmp_u32.valid_bits);
            b_has_nulls_out = b_tmp_u32.has_nulls && !b_valid_out.Empty();
        }
    } else if (b_work.IsStoreRef()) {
        if (b_work.has_nulls || b_work.IsIndexedStoreRef()) EnsureFlatOnGpu(b_work, state.device_id);
        if (b_work.storage_kind == TENZZA_STORAGE_FLAT && b_work.has_nulls && b_work.ValidBitsPtr() != nullptr) {
            b_valid_out = CopyOrShareRowValidBitsOnGpu(b_work, state.device_id);
            b_has_nulls_out = !b_valid_out.Empty();
        }
    } else if (b_work.has_nulls && b_work.ValidBitsPtr() != nullptr) {
        b_valid_out = CopyOrShareRowValidBitsOnGpu(b_work, state.device_id);
        b_has_nulls_out = !b_valid_out.Empty();
    }
    const TenzzaColumnView dict_v = dict_flat.MakeView();
    const TenzzaColumnView bkey_v = b_work.MakeViewAllowIndexed();
    TenzzaTableDesc dict_tbl{}, bkey_tbl{};
    dict_tbl.num_cols = 1u; dict_tbl.row_count = static_cast<uint64_t>(m); dict_tbl.cols = &dict_v;
    bkey_tbl.num_cols = 1u; bkey_tbl.row_count = n_dim; bkey_tbl.cols = &bkey_v;
    TenzzaJoinKeySpec ks{}; ks.build_col_idx = 0u; ks.probe_col_idx = 0u; ks.cmp_op = TENZZA_JOIN_CMP_EQ;
    TenzzaJoinPlanDesc jplan{};
    jplan.join_kind = TENZZA_JOIN_LEFT; jplan.variant_hint = TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE;
    jplan.num_keys = 1u; jplan.keys = &ks;
    DeviceBuffer d_p_ids(n_dim * sizeof(int32_t), state.device_id);
    DeviceBuffer d_b_ids(n_dim * sizeof(int32_t), state.device_id);
    TenzzaJoinResultDesc jres{};
    jres.capacity_pairs = n_dim; jres.d_probe_row_ids_out = d_p_ids.As<int32_t>(); jres.d_build_row_ids_out = d_b_ids.As<int32_t>();
    const int32_t jrc = napi.join_core_eval(&dict_tbl, &bkey_tbl, &jplan, &jres, state.device_id);
    if (jrc != TENZZA_JOIN_OK || jres.out_match_count != n_dim) return false;
    state.RecordKernelLaunch(1ULL);
    DeviceColumn raw_c; raw_c.logical_type = LogicalType::INTEGER; raw_c.dtype = TENZZA_DTYPE_I32;
    raw_c.row_count = n_dim; raw_c.device_id = state.device_id; raw_c.storage_kind = TENZZA_STORAGE_FLAT;
    raw_c.data = std::move(d_b_ids);
    TenzzaExprProgramDesc mp{}; mp.num_instructions = 5u; mp.output_reg = 4u; mp.output_dtype = TENZZA_DTYPE_I32;
    mp.num_inputs = 1u; mp.max_live_regs = 5u;
    expr_eval_detail::SetInstr(mp.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, 0u, TENZZA_DTYPE_I32);
    expr_eval_detail::SetInstr(mp.instructions[1], TENZZA_EOP_CONSTANT, 1u, 0u, 0u, 0u, TENZZA_DTYPE_I32, 0u, 0u, 0LL, 0ULL);
    expr_eval_detail::SetInstr(mp.instructions[2], TENZZA_EOP_GREATER_THAN_OR_EQUAL, 2u, 0u, 1u, 0u, TENZZA_DTYPE_BOOL);
    expr_eval_detail::SetInstr(mp.instructions[3], TENZZA_EOP_CONSTANT, 3u, 0u, 0u, 0u, TENZZA_DTYPE_I32, 0u, 0u,
                               static_cast<int64_t>(m), static_cast<uint64_t>(m));
    expr_eval_detail::SetInstr(mp.instructions[4], TENZZA_EOP_CASE_WHEN, 4u, 2u, 0u, 3u, TENZZA_DTYPE_I32);
    std::vector<const DeviceColumn *> mins(1u, &raw_c);
    DeviceColumn mapped_c = RunCompiledProgramOnGpu(state, mp, mins, LogicalType::INTEGER);
    DeviceColumn b_u32 = AllocateDeviceColumn(LogicalType::UINTEGER, TENZZA_DTYPE_U32, n_dim, 0ULL, false, state.device_id);
    CheckPrimStatus(papi.device_memset(b_u32.data.Data(), 0, n_dim * sizeof(uint32_t), state.device_id),
                    "DictRemapJoin:zero_build_codes");
    TenzzaColumnView wv{}; wv.d_data = mapped_c.data.Data(); wv.row_count = n_dim;
    wv.dtype = TENZZA_DTYPE_U32; wv.storage_kind = TENZZA_STORAGE_FLAT;
    TenzzaColumnView dst_v = b_u32.MakeMutableView();
    CheckPrimStatus(papi.histogram_scatter(reinterpret_cast<const uint32_t *>(d_p_ids.Data()), &wv,
                                           n_dim, static_cast<uint32_t>(n_dim), &dst_v, state.device_id),
                    "DictRemapJoin:scatter_build_codes");
    state.RecordKernelLaunch(1ULL);
    if (b_has_nulls_out) { b_u32.valid_bits = std::move(b_valid_out); b_u32.has_nulls = true; }
    if (!WrapTransientDictAsExactNullU32OnGpu(state, *p_td, u32_probe_out)) return false;
    u32_build_out = std::move(b_u32);
    return true;
}
bool EnsureLexSortedTransientDictOnGpu(DeviceColumn &col, int32_t device_id) {
    if (!col.IsTransientDict() || col.dtype != TENZZA_DTYPE_VARCHAR || col.device_id != device_id || !HasBinaryCollation(col.logical_type)) {
        return false;
    }
    if (col.dict_is_canonical && col.dict_is_sorted_lex) return true;
    if (col.row_count == 0ULL || col.dict_cardinality == 0u) { col.dict_is_canonical = true; col.dict_is_sorted_lex = true; return true; }
    if (col.DictCodesPtr() == nullptr || col.dict_cardinality > kMaxDictLutCard ||
        col.row_count <= static_cast<uint64_t>(col.dict_cardinality) * 4ULL) { return false; }
    if (!col.dict_is_canonical) {
        DeviceColumn canon = CanonicalizeTransientDictOnGpu(col, device_id);
        if (!canon.IsTransientDict() || !canon.dict_is_canonical) return false;
        col = std::move(canon);
        if (col.dict_cardinality <= 1u) { col.dict_is_sorted_lex = true; return true; }
        if (col.dict_cardinality > kMaxDictLutCard ||
            col.row_count <= static_cast<uint64_t>(col.dict_cardinality) * 4ULL || col.DictCodesPtr() == nullptr) { return false; }
    } else if (col.dict_cardinality <= 1u) { col.dict_is_sorted_lex = true; return true; }
    if (!GetNativeAnalyticalApi().HasSort()) return false;
    const uint32_t m = col.dict_cardinality; const uint64_t n = col.row_count; DeviceColumn dict_flat = MakeFlatDictEntriesColumn(col, device_id);
    const TenzzaColumnView dict_view = dict_flat.MakeView();
    TenzzaTableDesc dict_desc{};
    dict_desc.num_cols = 1u; dict_desc.row_count = static_cast<uint64_t>(m); dict_desc.cols = &dict_view;
    TenzzaSortKeySpec ks{};
    ks.col_idx = 0u; ks.order_flags = TENZZA_ORDER_ASC | TENZZA_ORDER_NULLS_LAST;
    TenzzaSortPlanDesc splan{};
    splan.num_keys = 1u; splan.stable_tiebreak = 1u; splan.keys = &ks;
    DeviceBuffer d_sorted_old(static_cast<uint64_t>(m) * sizeof(uint32_t), device_id); uint64_t sorted_count = 0ULL;
    DispatchSortMultiKey(dict_desc, splan, d_sorted_old.As<uint32_t>(), &sorted_count, device_id);
    if (sorted_count != static_cast<uint64_t>(m)) return false;
    std::vector<uint32_t> h_sorted_old(m, 0u); d_sorted_old.CopyToHost(&h_sorted_old[0], static_cast<uint64_t>(m) * sizeof(uint32_t));
    std::vector<uint64_t> h_dict_valid; const bool has_dict_valid = !col.dict_valid_bits.Empty();
    if (has_dict_valid) {
        const uint64_t vw = BitmaskWordCount(m); h_dict_valid.assign(static_cast<size_t>(vw), ~0ULL);
        col.dict_valid_bits.CopyToHost(&h_dict_valid[0], vw * sizeof(uint64_t));
    }
    std::vector<uint32_t> h_rank(m, kNullDictCodeU32);
    for (uint32_t new_rank = 0u; new_rank < m; ++new_rank) {
        const uint32_t old_code = h_sorted_old[new_rank];
        if (old_code >= m) return false;
        if (has_dict_valid && ((h_dict_valid[old_code >> 6u] >> (old_code & 63u)) & 1ULL) == 0ULL) {
            h_rank[old_code] = kNullDictCodeU32;
            continue;
        }
        h_rank[old_code] = new_rank;
    }
    DeviceColumn rank_col = AllocateDeviceColumn(
        LogicalType::UINTEGER, TENZZA_DTYPE_U32, static_cast<uint64_t>(m), 0ULL, has_dict_valid, device_id);
    rank_col.data.CopyFromHost(&h_rank[0], static_cast<uint64_t>(m) * sizeof(uint32_t));
    if (has_dict_valid) {
        rank_col.valid_bits = col.dict_valid_bits.Share(); rank_col.has_nulls = true;
    } else { rank_col.has_nulls = false; }
    DeviceColumn sorted_dict = GatherColumn(dict_flat, reinterpret_cast<const int32_t *>(d_sorted_old.As<uint32_t>()),
        static_cast<uint64_t>(m), false, device_id);
    DeviceColumn remapped_codes = GatherColumn(rank_col, reinterpret_cast<const int32_t *>(col.DictCodesPtr()), n, true, device_id);
    DeviceBuffer final_valid;
    if (remapped_codes.has_nulls && !remapped_codes.valid_bits.Empty()) final_valid = std::move(remapped_codes.valid_bits);
    if (col.has_nulls && col.ValidBitsPtr() != nullptr) {
        DeviceBuffer row_valid = CopyOrShareRowValidBitsOnGpu(col, device_id);
        if (!row_valid.Empty()) {
            final_valid = final_valid.Empty() ? std::move(row_valid) : IntersectBitmasksOnGpu(final_valid, row_valid, n, device_id);
        }
    }
    col.data = std::move(sorted_dict.data); col.offsets = std::move(sorted_dict.offsets);
    col.lengths = std::move(sorted_dict.lengths); col.byte_count = sorted_dict.byte_count;
    col.dict_valid_bits = sorted_dict.has_nulls ? std::move(sorted_dict.valid_bits) : DeviceBuffer();
    col.dict_codes = std::move(remapped_codes.data); col.borrowed_dict_codes = nullptr;
    col.valid_bits = std::move(final_valid); col.borrowed_valid_bits = nullptr;
    col.has_nulls = !col.valid_bits.Empty() || !col.dict_valid_bits.Empty(); col.dict_is_canonical = true;
    col.dict_is_sorted_lex = true; col.ref_table_hash = 0ULL; col.ref_table_rows = 0ULL; col.ref_col_idx = 0u;
    return true;
}
bool PatternHasNonAsciiBytes(const std::string &pat) {
    for (size_t i = 0u; i < pat.size(); ++i) {
        const uint8_t b = static_cast<uint8_t>(pat[i]);
        // U+0130 ('İ' -> 'i') and U+212A ('K' -> 'k') fold to ASCII under Unicode lowercasing.
        if (b >= 0x80u || b == 'i' || b == 'I' || b == 'k' || b == 'K') return true;
    }
    return false;
}
bool PatternHasNonAsciiBytes(const std::vector<uint8_t> &pat_bytes) {
    for (size_t i = 0u; i < pat_bytes.size(); ++i) {
        const uint8_t b = pat_bytes[i];
        if (b >= 0x80u || b == 'i' || b == 'I' || b == 'k' || b == 'K') return true;
    }
    return false;
}
std::string Utf8LowerPattern(const std::string &pat) {
    std::string out; out.reserve(pat.size()); size_t pos = 0u;
    while (pos < pat.size()) {
        const unsigned char lead = static_cast<unsigned char>(pat[pos]);
        if (lead < 0x80u) { out.push_back((lead >= 'A' && lead <= 'Z') ? static_cast<char>(lead + ('a' - 'A')) : pat[pos]); ++pos; continue; }
        const size_t expected_len = Utf8SeqLenFromLeadByte(lead);
        if (pos + expected_len > pat.size()) { out.push_back(pat[pos++]); continue; }
        int sz = 0; const int32_t cp = Utf8Proc::UTF8ToCodepoint(pat.data() + pos, sz);
        if (cp < 0 || sz <= 0 || pos + static_cast<size_t>(sz) > pat.size()) { out.push_back(pat[pos++]); continue; }
        char buf[8]; int out_sz = 0;
        if (Utf8Proc::CodepointToUtf8(Utf8Proc::CodepointToLower(cp), out_sz, buf) && out_sz > 0) {
            out.append(buf, static_cast<size_t>(out_sz));
        } else { out.append(pat.data() + pos, static_cast<size_t>(sz)); }
        pos += static_cast<size_t>(sz);
    }
    return out;
}
bool EvaluateUnicodeLowerOnGpu(ExecRuntimeState &state, const DeviceColumn &src_col, DeviceColumn &out_col) {
    if (src_col.dtype != TENZZA_DTYPE_VARCHAR) return false;
    if (src_col.row_count == 0ULL) {
        out_col = AllocateDeviceColumn(LogicalType::VARCHAR, TENZZA_DTYPE_VARCHAR, 0ULL, 0ULL, true, state.device_id);
        return true;
    }
    DeviceTable dummy; dummy.row_count = src_col.row_count; dummy.device_id = state.device_id;
    const bool prefer_2pass = (state.EffectiveExecutionTier() == ExecutionTier::Tier1Base) || (state.forced_variant == "str.unicode_case_2pass");
    if (prefer_2pass && dyn_dispatch::EvalUnicodeCase2PassMaskedOnGpu(state, dummy, src_col, false, LogicalType::VARCHAR, out_col)) return true;
    if (EvalExtendedStringTransformOnGpu(state, TENZZA_STR_OP_LOWER_UTF8_BMP, "lower", src_col,
                                            nullptr, nullptr, LogicalType::VARCHAR, out_col)) { return true; }
    return dyn_dispatch::EvalUnicodeCase2PassMaskedOnGpu(state, dummy, src_col, false, LogicalType::VARCHAR, out_col);
}
bool EvalNonAsciiIlikeOnGpu(ExecRuntimeState &state, const DeviceColumn &hay, const std::string &pat, bool is_neg, DeviceColumn &out_col) {
    if (!PatternHasNonAsciiBytes(pat)) return false;
    const std::string lower_pat = Utf8LowerPattern(pat); LoweredStringOp cs_sop; int32_t pfail = 0; std::string perr;
    if (!ExprProgramLowerer::ParseLikePattern(lower_pat, is_neg, false, cs_sop, pfail, perr, false)) return false;
    return EvalLoweredNonAsciiLikeHelper(state, hay, cs_sop, out_col);
}
bool EvalNonAsciiIlikeLoweredOpOnGpu(ExecRuntimeState &state, const DeviceColumn &hay, const LoweredStringOp &op, DeviceColumn &out_col) {
    if (!op.has_like_desc || op.like_desc.case_insensitive == 0u || !PatternHasNonAsciiBytes(op.pattern_storage)) return false;
    const bool has_wc = ((op.has_wildcard || !op.wildcard_storage.empty()) &&
                         op.wildcard_storage.size() == op.pattern_storage.size());
    LoweredStringOp cs_op = op;
    cs_op.pattern_storage.clear();
    cs_op.wildcard_storage.clear();
    cs_op.like_desc.case_insensitive = 0u;
    const uint32_t num_segs = std::min<uint32_t>(op.like_desc.num_segments, static_cast<uint32_t>(TENZZA_STRING_LIKE_MAX_SEGMENTS));
    for (uint32_t s = 0u; s < num_segs; ++s) {
        const uint32_t off = op.like_desc.seg_offsets[s], len = op.like_desc.seg_lengths[s];
        if (static_cast<size_t>(off) + static_cast<size_t>(len) > op.pattern_storage.size()) return false;
        cs_op.like_desc.seg_offsets[s] = static_cast<uint32_t>(cs_op.pattern_storage.size());
        if (!has_wc) {
            const std::string low_seg = Utf8LowerPattern(std::string(
                reinterpret_cast<const char *>(op.pattern_storage.data() + off), static_cast<size_t>(len)));
            cs_op.pattern_storage.insert(cs_op.pattern_storage.end(), low_seg.begin(), low_seg.end());
        } else {
            uint32_t i = 0u;
            while (i < len) {
                const size_t idx = static_cast<size_t>(off) + static_cast<size_t>(i);
                if (op.wildcard_storage[idx] != 0u) {
                    cs_op.pattern_storage.push_back(op.pattern_storage[idx]);
                    cs_op.wildcard_storage.push_back(1u);
                    ++i;
                    continue;
                }
                uint32_t j = i;
                while (j < len && op.wildcard_storage[static_cast<size_t>(off) + static_cast<size_t>(j)] == 0u) ++j;
                const std::string low_run = Utf8LowerPattern(std::string(
                    reinterpret_cast<const char *>(op.pattern_storage.data() + off + i),
                    static_cast<size_t>(j - i)));
                cs_op.pattern_storage.insert(cs_op.pattern_storage.end(), low_run.begin(), low_run.end());
                cs_op.wildcard_storage.insert(cs_op.wildcard_storage.end(), low_run.size(), 0u);
                i = j;
            }
        }
        cs_op.like_desc.seg_lengths[s] =
            static_cast<uint32_t>(cs_op.pattern_storage.size()) - cs_op.like_desc.seg_offsets[s];
    }
    cs_op.SyncPointers();
    return EvalLoweredNonAsciiLikeHelper(state, hay, cs_op, out_col);
}
} // namespace tenzza
} // namespace duckdb
