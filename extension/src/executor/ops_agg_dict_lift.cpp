// SPDX-License-Identifier: Apache-2.0
// Dictionary-as-integer group-key lifting for low-cardinality VARCHAR columns
// (global VARCHAR_DICT_REF, VARCHAR_DICT_TRANSIENT, and LOCAL_DICT VARCHAR_NATIVE_REF),
// pre-aggregation projection peeling, deferred Top-K tie-break restore, and
// morsel-pipeline yield analysis.
// Strict -std=c++11.

#include "executor/ops_agg_dict_lift.hpp"

#include "abi/nested_column_bridge.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/string_expr_loader.hpp"
#include "executor/chunked_varchar_ops.hpp"
#include "planner/expr_program_lowerer.hpp"
#include "planner/fragment_tpch_ops.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/exception/conversion_exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/string_type.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace duckdb {
namespace tenzza {

using namespace ops_detail;

namespace {

static const uint32_t kMaxDictLiftCard = 262144u;
static const uint32_t kMaxDictLiftCardBase = 65536u;
static const uint64_t kMaxLocalDictSumEntriesComputed = 4194304ULL;
static const uint64_t kMaxLocalDictSumEntriesBare = 524288ULL;
static const uint64_t kMinDictLiftRows = 4096ULL;
static const uint32_t kMaxComposeAstBudget = 64u;
static const size_t kMaxNativeDictChainOps = 8u;

bool IsDictLiftCardEligible(uint32_t card, uint64_t rows) {
    if (card == 0u || card > kMaxDictLiftCard) {
        return false;
    }
    if (card <= kMaxDictLiftCardBase) {
        return true;
    }
    return static_cast<uint64_t>(card) * 16ULL <= rows;
}

bool HasBinaryVarcharCollationLocal(const LogicalType &lt) {
    return lt.id() != LogicalTypeId::VARCHAR || StringType::GetCollation(lt).empty();
}

DeviceColumn WrapDictCodesAsU32Local(const DeviceColumn &td, bool include_valid) {
    DeviceColumn c;
    c.logical_type = LogicalType::UINTEGER;
    c.dtype = TENZZA_DTYPE_U32;
    c.row_count = td.row_count;
    c.device_id = td.device_id;
    c.storage_kind = TENZZA_STORAGE_FLAT;
    c.data = td.dict_codes.Share();
    if (include_valid && !td.valid_bits.Empty()) {
        c.valid_bits = td.valid_bits.Share();
        c.has_nulls = true;
    }
    return c;
}

bool AdoptTransientDictView(const DeviceColumn &src_col, const TenzzaColumnView &src_view,
                            const TenzzaColumnView &dst_view, uint8_t owns_codes,
                            const LogicalType &out_type, int32_t device_id,
                            DeviceColumn &dst_out) {
    DeviceColumn dst;
    dst.logical_type = out_type;
    dst.dtype = TENZZA_DTYPE_VARCHAR;
    dst.row_count = (dst_view.row_count > 0ULL) ? dst_view.row_count : src_col.row_count;
    dst.byte_count = dst_view.byte_count;
    dst.has_nulls = (dst_view.has_nulls != 0u);
    dst.device_id = device_id;
    dst.storage_kind = TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT;
    dst.dict_cardinality = dst_view.dict_cardinality;
    dst.dict_is_canonical = (dst_view.dict_is_canonical != 0u);
    dst.dict_is_sorted_lex = (dst_view.dict_is_sorted_lex != 0u);

    const uint64_t card64 = static_cast<uint64_t>(dst_view.dict_cardinality);
    if (dst_view.d_data != nullptr) {
        dst.data = (dst_view.d_data == src_view.d_data && !src_col.data.Empty())
                       ? src_col.data.Share()
                       : DeviceBuffer::Adopt(dst_view.d_data,
                                             std::max<uint64_t>(16ULL, dst_view.byte_count),
                                             device_id);
    }
    if (dst_view.d_offs != nullptr) {
        dst.offsets =
            (dst_view.d_offs == src_view.d_offs && !src_col.offsets.Empty())
                ? src_col.offsets.Share()
                : DeviceBuffer::Adopt(dst_view.d_offs, (card64 + 1ULL) * sizeof(uint32_t),
                                      device_id);
    }
    if (dst_view.d_lens != nullptr && card64 > 0ULL) {
        dst.lengths = (dst_view.d_lens == src_view.d_lens && !src_col.lengths.Empty())
                          ? src_col.lengths.Share()
                          : DeviceBuffer::Adopt(dst_view.d_lens, card64 * sizeof(uint32_t),
                                                device_id);
    }
    if (dst_view.d_dict_valid_bits != nullptr && card64 > 0ULL) {
        dst.dict_valid_bits =
            (dst_view.d_dict_valid_bits == src_view.d_dict_valid_bits &&
             !src_col.dict_valid_bits.Empty())
                ? src_col.dict_valid_bits.Share()
                : DeviceBuffer::Adopt(const_cast<uint64_t *>(dst_view.d_dict_valid_bits),
                                      BitmaskWordCount(card64) * sizeof(uint64_t), device_id);
    }
    if (dst_view.d_dict_codes != nullptr) {
        if (owns_codes != 0u) {
            if (dst_view.d_dict_codes == src_view.d_dict_codes && !src_col.dict_codes.Empty()) {
                dst.dict_codes = src_col.dict_codes.Share();
            } else {
                dst.dict_codes = DeviceBuffer::Adopt(
                    const_cast<uint32_t *>(dst_view.d_dict_codes),
                    dst.row_count * sizeof(uint32_t), device_id);
            }
        } else if (dst_view.d_dict_codes == src_view.d_dict_codes && !src_col.dict_codes.Empty()) {
            dst.dict_codes = src_col.dict_codes.Share();
        } else {
            dst.borrowed_dict_codes = dst_view.d_dict_codes;
        }
    }
    if (dst_view.d_valid_bits != nullptr) {
        if (dst_view.d_valid_bits == src_view.d_valid_bits) {
            if (!src_col.valid_bits.Empty()) {
                dst.valid_bits = src_col.valid_bits.Share();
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

#ifdef TENZZA_PACKED_VARCHAR_130
bool IsTzdbVarcharColLowCardLocalDict(const TzdbTableHandle &tz, uint32_t col_idx, bool is_bare) {
    if (col_idx >= tz.num_cols()) {
        return false;
    }
    const uint32_t nrgs = tz.rg_count();
    if (nrgs == 0u) {
        return false;
    }
    const uint64_t max_sum =
        is_bare ? kMaxLocalDictSumEntriesBare : kMaxLocalDictSumEntriesComputed;
    uint64_t total_rows = 0ULL;
    for (uint32_t rg = 0u; rg < nrgs; ++rg) {
        total_rows += static_cast<uint64_t>(tz.chunk(col_idx, rg).row_count);
    }
    uint64_t sum_ents = 0ULL;
    for (uint32_t rg = 0u; rg < nrgs; ++rg) {
        const TzdbChunkDesc &cd = tz.chunk(col_idx, rg);
        if (cd.row_count == 0u || cd.validity_mode == TZDB_VAL_ALL_NULL) {
            continue;
        }
        if (cd.inner_codec != TZDB_INNER_VARCHAR_CONSTANT &&
            cd.inner_codec != TZDB_INNER_VARCHAR_SORTED_FC_DICT &&
            cd.inner_codec != TZDB_INNER_VARCHAR_DICT_SUBSTREAM) {
            return false;
        }
        uint64_t de = (cd.zone_map.distinct_count > 0ULL)
                          ? cd.zone_map.distinct_count
                          : static_cast<uint64_t>(cd.extra_u32_0);
        if (de == 0ULL) {
            de = (cd.inner_codec == TZDB_INNER_VARCHAR_CONSTANT)
                     ? 1ULL
                     : static_cast<uint64_t>(cd.row_count);
        }
        if (de > static_cast<uint64_t>(kMaxDictLiftCard) ||
            (de > static_cast<uint64_t>(kMaxDictLiftCardBase) && de * 16ULL > total_rows)) {
            return false;
        }
        sum_ents += de;
        if (sum_ents > max_sum) {
            return false;
        }
    }
    return true;
}

bool CheckVNativeLowCardMetadata(ExecRuntimeState &state, const ExecNode &agg_node,
                                 const DeviceColumn &src_col, bool is_bare,
                                 bool &verified_low_card_out) {
    verified_low_card_out = false;
    const ExecNode *sc = (!agg_node.children.empty()) ? agg_node.children[0].get() : nullptr;
    for (int h = 0; sc != nullptr && h < 16 &&
                    (sc->kind == ExecNodeKind::PROJECTION || sc->kind == ExecNodeKind::FILTER);
         ++h) {
        sc = sc->children.empty() ? nullptr : sc->children[0].get();
    }
    StoreScanSource src;
    if (sc != nullptr && sc->kind == ExecNodeKind::SEQ_SCAN &&
        TryResolveStoreScanSource(state, *sc, src) && src.tz &&
        src_col.ref_table_hash == src.table_hash &&
        src_col.ref_col_idx < src.tz->num_cols()) {
        if (!IsTzdbVarcharColLowCardLocalDict(*src.tz, src_col.ref_col_idx, is_bare)) {
            return false;
        }
        verified_low_card_out = true;
    }
    return !is_bare || verified_low_card_out;
}
#endif

bool VerifySourceDictStorageEligible(ExecRuntimeState &state, const ExecNode &agg_node,
                                     const DeviceColumn &src_col, bool is_bare) {
    if (src_col.dtype != TENZZA_DTYPE_VARCHAR || src_col.row_count == 0ULL ||
        !HasBinaryVarcharCollationLocal(src_col.logical_type)) {
        return false;
    }
    if (src_col.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) {
        return IsDictLiftCardEligible(src_col.dict_cardinality, src_col.row_count) &&
               src_col.DictCodesPtr() != nullptr;
    }
    if (src_col.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF) {
        return true;
    }
    if (src_col.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF) {
#ifdef TENZZA_PACKED_VARCHAR_130
        bool verified = false;
        return CheckVNativeLowCardMetadata(state, agg_node, src_col, is_bare, verified);
#else
        (void)state;
        (void)agg_node;
        return !is_bare;
#endif
    }
    return false;
}

bool ExtractCanonicalLowCardDictOnGpu(ExecRuntimeState &state, const ExecNode &agg_node,
                                      const DeviceColumn &src_col, bool is_bare,
                                      DeviceColumn &td_out) {
    if (!VerifySourceDictStorageEligible(state, agg_node, src_col, is_bare)) {
        return false;
    }
    if (src_col.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) {
        td_out = ShareColumn(src_col);
        if (!td_out.dict_is_canonical || !td_out.dict_valid_bits.Empty() ||
            td_out.dict_codes.Empty() ||
            (td_out.valid_bits.Empty() && td_out.borrowed_valid_bits != nullptr)) {
            td_out.dict_is_canonical = false;
            td_out = CanonicalizeTransientDictOnGpu(td_out, state.device_id);
        }
        return td_out.IsTransientDict() && !td_out.dict_codes.Empty() &&
               IsDictLiftCardEligible(td_out.dict_cardinality, td_out.row_count);
    }
    const StringExprEngineApiTable &sapi = GetStringExprEngineApi();
    if (!sapi.HasTransientDictApi()) {
        return false;
    }
    TenzzaTransientDictOpDesc id_op;
    std::memset(&id_op, 0, sizeof(id_op));
    id_op.op_kind = static_cast<int32_t>(TENZZA_TDICT_OP_IDENTITY);
    const TenzzaColumnView src_view = src_col.MakeViewAllowIndexed();
    TenzzaColumnView dst_view;
    std::memset(&dst_view, 0, sizeof(dst_view));
    uint8_t owns_codes = 0u;
    if (sapi.expr_eval_transient_dict_string(&src_view, &id_op, 1u, 1u, &dst_view, &owns_codes,
                                             state.device_id) != TENZZA_EXPR_OK) {
        return false;
    }
    DeviceColumn dst;
    AdoptTransientDictView(src_col, src_view, dst_view, owns_codes, src_col.logical_type,
                           state.device_id, dst);
    if (!IsDictLiftCardEligible(dst.dict_cardinality, dst.row_count) ||
        dst.dict_codes.Empty()) {
        return false;
    }
    td_out = std::move(dst);
    return true;
}

bool TryMatchNativeTransientDictChain(const Expression &ke,
                                      std::vector<TenzzaTransientDictOpDesc> &ops_out) {
    ops_out.clear();
    if (ke.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION ||
        ke.return_type.id() != LogicalTypeId::VARCHAR ||
        !HasBinaryVarcharCollationLocal(ke.return_type)) {
        return false;
    }
    std::vector<TenzzaTransientDictOpDesc> rev_ops;
    rev_ops.reserve(kMaxNativeDictChainOps);
    const Expression *cur = &ke;
    while (cur != nullptr && cur->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION &&
           rev_ops.size() < kMaxNativeDictChainOps) {
        const BoundFunctionExpression &cfn = cur->Cast<BoundFunctionExpression>();
        if (cfn.return_type.id() != LogicalTypeId::VARCHAR ||
            !HasBinaryVarcharCollationLocal(cfn.return_type) || cfn.children.empty() ||
            !cfn.children[0] || cfn.children[0]->return_type.id() != LogicalTypeId::VARCHAR ||
            !HasBinaryVarcharCollationLocal(cfn.children[0]->return_type)) {
            return false;
        }
        const std::string cname = StringUtil::Lower(cfn.function.name);
        TenzzaTransientDictOpDesc desc;
        std::memset(&desc, 0, sizeof(desc));
        if ((cname == "upper" || cname == "ucase") && cfn.children.size() == 1u) {
            desc.op_kind = static_cast<int32_t>(TENZZA_TDICT_OP_UPPER_ASCII);
        } else if ((cname == "lower" || cname == "lcase") && cfn.children.size() == 1u) {
            desc.op_kind = static_cast<int32_t>(TENZZA_TDICT_OP_LOWER_ASCII);
        } else if ((cname == "trim" || cname == "btrim") && cfn.children.size() == 1u) {
            desc.op_kind = static_cast<int32_t>(TENZZA_TDICT_OP_TRIM_WS);
        } else if (cname == "ltrim" && cfn.children.size() == 1u) {
            desc.op_kind = static_cast<int32_t>(TENZZA_TDICT_OP_LTRIM_WS);
        } else if (cname == "rtrim" && cfn.children.size() == 1u) {
            desc.op_kind = static_cast<int32_t>(TENZZA_TDICT_OP_RTRIM_WS);
        } else if ((cname == "substring" || cname == "substr") &&
                   (cfn.children.size() == 2u || cfn.children.size() == 3u) && cfn.children[1]) {
            int64_t start_pos = 1LL;
            int64_t slice_len = -1LL;
            if (!expr_lower_detail::TryExtractConstInt64(*cfn.children[1], start_pos)) {
                return false;
            }
            if (cfn.children.size() == 3u) {
                if (!cfn.children[2] ||
                    !expr_lower_detail::TryExtractConstInt64(*cfn.children[2], slice_len) ||
                    slice_len < 0LL) {
                    return false;
                }
            }
            desc.op_kind = static_cast<int32_t>(TENZZA_TDICT_OP_SUBSTRING_UTF8);
            desc.param0 = start_pos;
            desc.param1 = (cfn.children.size() == 2u) ? -1LL : slice_len;
        } else if (cname == "left" && cfn.children.size() == 2u && cfn.children[1]) {
            int64_t k_len = 0LL;
            if (!expr_lower_detail::TryExtractConstInt64(*cfn.children[1], k_len) || k_len < 0LL) {
                return false;
            }
            desc.op_kind = static_cast<int32_t>(TENZZA_TDICT_OP_SUBSTRING_UTF8);
            desc.param0 = 1LL;
            desc.param1 = k_len;
        } else {
            return false;
        }
        rev_ops.push_back(desc);
        cur = cfn.children[0].get();
    }
    if (rev_ops.empty() || cur == nullptr || !IsBareColumnOrBoundRef(*cur)) {
        return false;
    }
    ops_out.assign(rev_ops.rbegin(), rev_ops.rend());
    return true;
}

bool ResolveSingleReferencedSlot(const DeviceTable &table, const Expression &expr,
                                 size_t &slot_out) {
    std::unordered_set<uint64_t> binds;
    std::unordered_set<idx_t> refs;
    bool bad = false;
    if (!CollectExprRefsRecursive(expr, binds, refs, bad) || bad) {
        return false;
    }
    size_t c_slot = std::numeric_limits<size_t>::max();
    for (std::unordered_set<uint64_t>::const_iterator it = binds.begin(); it != binds.end(); ++it) {
        size_t found = std::numeric_limits<size_t>::max();
        for (size_t i = 0u; i < table.bindings.size() && i < table.columns.size(); ++i) {
            if (PackBindingKey(table.bindings[i]) == *it) {
                found = i;
                break;
            }
        }
        if (found == std::numeric_limits<size_t>::max()) {
            return false;
        }
        if (c_slot == std::numeric_limits<size_t>::max()) {
            c_slot = found;
        } else if (c_slot != found) {
            return false;
        }
    }
    for (std::unordered_set<idx_t>::const_iterator it = refs.begin(); it != refs.end(); ++it) {
        if (*it >= table.columns.size()) {
            return false;
        }
        if (c_slot == std::numeric_limits<size_t>::max()) {
            c_slot = static_cast<size_t>(*it);
        } else if (c_slot != static_cast<size_t>(*it)) {
            return false;
        }
    }
    if (c_slot >= table.columns.size()) {
        return false;
    }
    slot_out = c_slot;
    return true;
}

bool ResolveSingleReferencedBindingSlot(const vector<ColumnBinding> &bindings,
                                        const Expression &expr, size_t &slot_out) {
    std::unordered_set<uint64_t> binds;
    std::unordered_set<idx_t> refs;
    bool bad = false;
    if (!CollectExprRefsRecursive(expr, binds, refs, bad) || bad) {
        return false;
    }
    size_t c_slot = std::numeric_limits<size_t>::max();
    for (std::unordered_set<uint64_t>::const_iterator it = binds.begin(); it != binds.end(); ++it) {
        size_t found = std::numeric_limits<size_t>::max();
        for (size_t i = 0u; i < bindings.size(); ++i) {
            if (PackBindingKey(bindings[i]) == *it) {
                found = i;
                break;
            }
        }
        if (found == std::numeric_limits<size_t>::max()) {
            return false;
        }
        if (c_slot == std::numeric_limits<size_t>::max()) {
            c_slot = found;
        } else if (c_slot != found) {
            return false;
        }
    }
    for (std::unordered_set<idx_t>::const_iterator it = refs.begin(); it != refs.end(); ++it) {
        if (*it >= bindings.size()) {
            return false;
        }
        if (c_slot == std::numeric_limits<size_t>::max()) {
            c_slot = static_cast<size_t>(*it);
        } else if (c_slot != static_cast<size_t>(*it)) {
            return false;
        }
    }
    if (c_slot >= bindings.size()) {
        return false;
    }
    slot_out = c_slot;
    return true;
}

bool SubstituteExprThroughProjInPlace(unique_ptr<Expression> &expr_ptr, const ExecNode &proj,
                                      uint32_t &node_budget) {
    if (!expr_ptr || node_budget == 0u) {
        return false;
    }
    --node_budget;
    const ExpressionClass cls = expr_ptr->GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr_ptr->Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) {
            return false;
        }
        for (size_t i = 0u; i < proj.output_bindings.size() && i < proj.expressions.size(); ++i) {
            if (proj.output_bindings[i] == cr.binding) {
                if (!proj.expressions[i] || proj.expressions[i]->IsVolatile() ||
                    proj.expressions[i]->HasSubquery() ||
                    proj.expressions[i]->return_type != cr.return_type) {
                    return false;
                }
                expr_ptr = proj.expressions[i]->Copy();
                return true;
            }
        }
        return false;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        const BoundReferenceExpression &br = expr_ptr->Cast<BoundReferenceExpression>();
        if (br.index >= proj.expressions.size() || !proj.expressions[br.index] ||
            proj.expressions[br.index]->IsVolatile() ||
            proj.expressions[br.index]->HasSubquery() ||
            proj.expressions[br.index]->return_type != br.return_type) {
            return false;
        }
        expr_ptr = proj.expressions[br.index]->Copy();
        return true;
    }
    if (cls == ExpressionClass::BOUND_SUBQUERY || cls == ExpressionClass::BOUND_LAMBDA ||
        cls == ExpressionClass::BOUND_LAMBDA_REF || cls == ExpressionClass::BOUND_PARAMETER) {
        return false;
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(*expr_ptr, [&](unique_ptr<Expression> &child) {
        if (ok && child) {
            if (!SubstituteExprThroughProjInPlace(child, proj, node_budget)) {
                ok = false;
            }
        }
    });
    return ok;
}

bool ComposeExprThroughProjections(const Expression &expr,
                                   const std::vector<const ExecNode *> &proj_chain,
                                   size_t start_proj_idx, unique_ptr<Expression> &out_expr) {
    out_expr = expr.Copy();
    if (!out_expr) {
        return false;
    }
    for (size_t p = start_proj_idx; p < proj_chain.size(); ++p) {
        const ExecNode *pn = proj_chain[p];
        if (!pn || pn->kind != ExecNodeKind::PROJECTION ||
            pn->expressions.size() != pn->output_bindings.size()) {
            return false;
        }
        uint32_t budget = kMaxComposeAstBudget;
        if (!SubstituteExprThroughProjInPlace(out_expr, *pn, budget)) {
            out_expr.reset();
            return false;
        }
    }
    return true;
}

bool IsKeyAllowedForDictLift(const ExecNode &agg_node, const GroupedAggExecOptions *override_opts,
                             size_t key_idx) {
    if (key_idx >= agg_node.groups.size() || !agg_node.groups[key_idx] ||
        key_idx >= agg_node.output_types.size() ||
        agg_node.output_types[key_idx] != agg_node.groups[key_idx]->return_type) {
        return false;
    }
    const bool sec_tb_on_k =
        (override_opts != nullptr && (override_opts->sec_tiebreak_flags & 0x01u) != 0u &&
         override_opts->sec_tiebreak_key_idx == key_idx);
    // For single-key aggregates, secondary lexicographic tie-breaking is handled exactly via
    // post-restore Top-K sort over <= 65,537 groups. For multi-key aggregates, output group
    // cardinality is unbounded by this single key, so preserve direct A7 tie-breaking on it.
    if (sec_tb_on_k && agg_node.groups.size() > 1u) {
        return false;
    }
    return true;
}

bool ResolveBareTopProjSlot(const ExecNode &top_proj, const Expression &ke, size_t &slot_out) {
    const size_t nslots = top_proj.expressions.size();
    const ExpressionClass cls = ke.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = ke.Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) {
            return false;
        }
        for (size_t i = 0u; i < top_proj.output_bindings.size() && i < nslots; ++i) {
            if (top_proj.output_bindings[i] == cr.binding) {
                slot_out = i;
                return true;
            }
        }
        return false;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        const BoundReferenceExpression &br = ke.Cast<BoundReferenceExpression>();
        if (br.index < nslots) {
            slot_out = static_cast<size_t>(br.index);
            return true;
        }
    }
    return false;
}

bool MarkBlockedProjSlots(const ExecNode &top_proj, const Expression &expr,
                          std::vector<uint8_t> &blocked) {
    std::unordered_set<uint64_t> binds;
    std::unordered_set<idx_t> refs;
    bool bad = false;
    if (!CollectExprRefsRecursive(expr, binds, refs, bad) || bad) {
        return false;
    }
    for (std::unordered_set<uint64_t>::const_iterator it = binds.begin(); it != binds.end(); ++it) {
        for (size_t i = 0u; i < top_proj.output_bindings.size() && i < blocked.size(); ++i) {
            if (PackBindingKey(top_proj.output_bindings[i]) == *it) {
                blocked[i] = 1u;
                break;
            }
        }
    }
    for (std::unordered_set<idx_t>::const_iterator it = refs.begin(); it != refs.end(); ++it) {
        if (*it < blocked.size()) {
            blocked[*it] = 1u;
        }
    }
    return true;
}

LiftedDictKeyRestore ShareLiftedRestore(const LiftedDictKeyRestore &src) {
    LiftedDictKeyRestore copy;
    copy.active = src.active;
    copy.dict_card = src.dict_card;
    if (src.active) {
        copy.dict_values = ShareColumn(src.dict_values);
    }
    return copy;
}

bool HasAnyRemainingProactiveVarcharWork(const ExecNode &agg_node,
                                         const std::vector<const ExecNode *> &peeled_projs,
                                         const std::vector<uint8_t> &lifted_key_mask,
                                         const std::vector<uint8_t> &skipped_top_proj_slot,
                                         const std::vector<unique_ptr<Expression>> &top_slot_composed,
                                         const DeviceTable &base_table) {
    bool any_vref = false;
    for (size_t c = 0u; c < base_table.columns.size(); ++c) {
        if (base_table.columns[c].dtype == TENZZA_DTYPE_VARCHAR &&
            base_table.columns[c].IsStoreRef()) {
            any_vref = true;
            break;
        }
    }
    const uint64_t eff_rows =
        (base_table.has_filter_bitmask && base_table.has_filter_surviving_count &&
         base_table.filter_surviving_count <= base_table.row_count)
            ? base_table.filter_surviving_count
            : base_table.row_count;
    if (!any_vref || eff_rows <= 8388608ULL) {
        return false;
    }
    if (!peeled_projs.empty()) {
        for (size_t s = 0u; s < top_slot_composed.size(); ++s) {
            if (s < skipped_top_proj_slot.size() && skipped_top_proj_slot[s] != 0u) {
                continue;
            }
            if (top_slot_composed[s] && ExprHasComputedVarcharTransform(*top_slot_composed[s], true)) {
                return true;
            }
        }
    }
    for (size_t k = 0u; k < agg_node.groups.size(); ++k) {
        if (k < lifted_key_mask.size() && lifted_key_mask[k] != 0u) {
            continue;
        }
        if (agg_node.groups[k] && ExprHasComputedVarcharTransform(*agg_node.groups[k], true)) {
            return true;
        }
    }
    for (size_t a = 0u; a < agg_node.expressions.size(); ++a) {
        if (agg_node.expressions[a] &&
            ExprHasComputedVarcharTransform(*agg_node.expressions[a], true)) {
            return true;
        }
    }
    return false;
}

bool StaticHasDictLiftCandidate(const ExecNode &agg_node,
                                const GroupedAggExecOptions *override_opts,
                                const std::vector<const ExecNode *> &peeled_projs,
                                const ExecNode &base_child) {
    const size_t num_keys = agg_node.groups.size();
    for (size_t k = 0u; k < num_keys; ++k) {
        if (!IsKeyAllowedForDictLift(agg_node, override_opts, k)) {
            continue;
        }
        unique_ptr<Expression> comp;
        if (!ComposeExprThroughProjections(*agg_node.groups[k], peeled_projs, 0u, comp) || !comp) {
            continue;
        }
        if (comp->IsVolatile() || comp->HasSubquery() || ExprContainsErrorFunction(*comp) ||
            !HasBinaryVarcharCollationLocal(comp->return_type)) {
            continue;
        }
        size_t base_slot = 0u;
        if (!ResolveSingleReferencedBindingSlot(base_child.output_bindings, *comp, base_slot)) {
            continue;
        }
        if (base_slot < base_child.output_types.size() &&
            base_child.output_types[base_slot].id() == LogicalTypeId::VARCHAR &&
            HasBinaryVarcharCollationLocal(base_child.output_types[base_slot])) {
            return true;
        }
    }
    return false;
}

} // namespace

namespace ops_detail {

DeviceColumn BuildMappedDictCodesOnGpu(ExecRuntimeState &state, const DeviceColumn &u32_codes,
                                       uint32_t limit_u32, int32_t fallback_val, bool out_i32) {
    TenzzaExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    auto set_op = [&](uint32_t idx, uint8_t op, uint8_t d, uint8_t s0, uint8_t s1, uint8_t s2,
                      uint8_t rt) {
        prog.instructions[idx].opcode = op;
        prog.instructions[idx].dst_reg = d;
        prog.instructions[idx].src0_reg = s0;
        prog.instructions[idx].src1_reg = s1;
        prog.instructions[idx].src2_reg = s2;
        prog.instructions[idx].result_type = rt;
    };
    prog.num_inputs = 1u;
    set_op(0u, TENZZA_EOP_COLUMN, 0u, 0u, 0u, 0u, TENZZA_DTYPE_U32);
    set_op(1u, TENZZA_EOP_CONSTANT, 1u, 0u, 0u, 0u, TENZZA_DTYPE_U32);
    prog.instructions[1].imm_i64 = static_cast<int64_t>(limit_u32);
    set_op(2u, TENZZA_EOP_LESS_THAN, 2u, 0u, 1u, 0u, TENZZA_DTYPE_BOOL);
    if (out_i32) {
        set_op(3u, TENZZA_EOP_CAST, 3u, 0u, 0u, 0u, TENZZA_DTYPE_I32);
        set_op(4u, TENZZA_EOP_CONSTANT, 4u, 0u, 0u, 0u, TENZZA_DTYPE_I32);
        prog.instructions[4].imm_i64 = static_cast<int64_t>(fallback_val);
        set_op(5u, TENZZA_EOP_CASE_WHEN, 5u, 2u, 3u, 4u, TENZZA_DTYPE_I32);
        prog.num_instructions = 6u;
        prog.output_reg = 5u;
        prog.output_dtype = TENZZA_DTYPE_I32;
        prog.max_live_regs = 6u;
    } else {
        set_op(3u, TENZZA_EOP_CONSTANT, 3u, 0u, 0u, 0u, TENZZA_DTYPE_U32);
        prog.instructions[3].imm_i64 = static_cast<int64_t>(static_cast<uint32_t>(fallback_val));
        set_op(4u, TENZZA_EOP_CASE_WHEN, 4u, 2u, 0u, 3u, TENZZA_DTYPE_U32);
        prog.num_instructions = 5u;
        prog.output_reg = 4u;
        prog.output_dtype = TENZZA_DTYPE_U32;
        prog.max_live_regs = 5u;
    }
    std::vector<const DeviceColumn *> ins(1u, &u32_codes);
    return RunCompiledProgramOnGpu(state, prog, ins,
                                   out_i32 ? LogicalType::INTEGER : LogicalType::UINTEGER);
}

bool LiftCanonicalTransientDictToU32Key(ExecRuntimeState &state, DeviceColumn td,
                                        DeviceColumn &u32_key_out, DeviceColumn &dict_values_out,
                                        uint32_t &dict_card_out, bool &has_restore_out) {
    has_restore_out = false;
    dict_card_out = 0u;
    if (!td.IsTransientDict() || td.row_count == 0ULL) {
        return false;
    }
    if (!td.dict_is_canonical || !td.dict_valid_bits.Empty() || td.dict_codes.Empty() ||
        (td.valid_bits.Empty() && td.borrowed_valid_bits != nullptr)) {
        td.dict_is_canonical = false;
        td = CanonicalizeTransientDictOnGpu(td, state.device_id);
    }
    if (!td.IsTransientDict() || td.dict_codes.Empty() ||
        !IsDictLiftCardEligible(td.dict_cardinality, td.row_count)) {
        return false;
    }
    DeviceColumn u32_key = WrapDictCodesAsU32Local(td, false);
    if (td.has_nulls) {
        DeviceColumn tmp_u32 = WrapDictCodesAsU32Local(td, true);
        TenzzaExprProgramDesc prog;
        std::memset(&prog, 0, sizeof(prog));
        prog.num_instructions = 3u;
        prog.output_reg = 2u;
        prog.output_dtype = TENZZA_DTYPE_BOOL;
        prog.num_inputs = 1u;
        prog.max_live_regs = 3u;
        prog.instructions[0].opcode = TENZZA_EOP_COLUMN;
        prog.instructions[0].result_type = TENZZA_DTYPE_U32;
        prog.instructions[1].opcode = TENZZA_EOP_CONSTANT;
        prog.instructions[1].dst_reg = 1u;
        prog.instructions[1].result_type = TENZZA_DTYPE_U32;
        prog.instructions[1].imm_i64 = static_cast<int64_t>(td.dict_cardinality);
        prog.instructions[1].imm_u64 = static_cast<uint64_t>(td.dict_cardinality);
        prog.instructions[2].opcode = TENZZA_EOP_LESS_THAN;
        prog.instructions[2].dst_reg = 2u;
        prog.instructions[2].src1_reg = 1u;
        prog.instructions[2].result_type = TENZZA_DTYPE_BOOL;
        bool built_direct_bm = false;
        if (!state.disable_specializations && HasExprEvalBitmaskSip()) {
            const uint64_t words = BitmaskWordCount(td.row_count);
            DeviceBuffer bm(words * sizeof(uint64_t), state.device_id);
            const TenzzaColumnView in_view = tmp_u32.MakeView();
            const int32_t brc = DispatchExprEvalBitmaskSip(
                prog, &in_view, 1u, td.row_count, nullptr, nullptr, 0u, bm.As<uint64_t>(),
                nullptr, state.device_id);
            if (brc == TENZZA_EXPR_OK) {
                u32_key.valid_bits = std::move(bm);
                state.RecordKernelLaunch(1ULL);
                built_direct_bm = true;
            }
        }
        if (!built_direct_bm) {
            std::vector<const DeviceColumn *> ins(1u, &tmp_u32);
            DeviceColumn is_valid = RunCompiledProgramOnGpu(state, prog, ins, LogicalType::BOOLEAN);
            u32_key.valid_bits = PackBoolColumnToBitmaskOnGpu(is_valid, state.device_id);
        }
        u32_key.has_nulls = true;
    }
    DeviceColumn dict_vals;
    dict_vals.logical_type = td.logical_type;
    dict_vals.dtype = TENZZA_DTYPE_VARCHAR;
    dict_vals.row_count = td.dict_cardinality;
    dict_vals.byte_count = td.byte_count;
    dict_vals.device_id = state.device_id;
    dict_vals.storage_kind = TENZZA_STORAGE_FLAT;
    dict_vals.data = td.data.Share();
    dict_vals.offsets = td.offsets.Share();
    dict_vals.lengths = td.lengths.Share();
    u32_key_out = std::move(u32_key);
    dict_values_out = std::move(dict_vals);
    dict_card_out = td.dict_cardinality;
    has_restore_out = true;
    return true;
}

bool TryLiftDictGroupKeyFastOnGpu(ExecRuntimeState &state, const ExecNode &agg_node,
                                  const DeviceTable &input, const Expression &ke,
                                  DeviceColumn &key_col_out, DeviceColumn &dict_values_out,
                                  uint32_t &dict_card_out, bool &has_restore_out) {
    has_restore_out = false;
    dict_card_out = 0u;
    if (ke.IsVolatile() || ke.HasSubquery() || ExprContainsErrorFunction(ke) ||
        !HasBinaryVarcharCollationLocal(ke.return_type)) {
        return false;
    }
    size_t c_slot = 0u;
    if (!ResolveSingleReferencedSlot(input, ke, c_slot)) {
        return false;
    }
    const DeviceColumn &src_col = input.columns[c_slot];
    if (src_col.dtype != TENZZA_DTYPE_VARCHAR || src_col.row_count != input.row_count ||
        !HasBinaryVarcharCollationLocal(src_col.logical_type)) {
        return false;
    }
    const bool is_bare = IsBareColumnOrBoundRef(ke) && (ke.return_type == src_col.logical_type);

    // Single-pass fast path: native dictionary-domain transform chains (UPPER/LOWER/TRIM/
    // LTRIM/RTRIM/SUBSTRING/LEFT) transform & canonicalize M dict entries first and emit
    // final deduplicated U32 codes in ONE GPU pass over N rows.
    if (!is_bare) {
        std::vector<TenzzaTransientDictOpDesc> chain_ops;
        const StringExprEngineApiTable &sapi = GetStringExprEngineApi();
        if (sapi.HasTransientDictApi() &&
            VerifySourceDictStorageEligible(state, agg_node, src_col, false) &&
            TryMatchNativeTransientDictChain(ke, chain_ops)) {
            const TenzzaColumnView src_view = src_col.MakeViewAllowIndexed();
            TenzzaColumnView dst_view;
            std::memset(&dst_view, 0, sizeof(dst_view));
            uint8_t owns_codes = 0u;
            const int32_t rc = sapi.expr_eval_transient_dict_string(
                &src_view, &chain_ops[0], static_cast<uint32_t>(chain_ops.size()),
                /*canonicalize=*/1u, &dst_view, &owns_codes, state.device_id);
            if (rc == TENZZA_EXPR_OK) {
                DeviceColumn td;
                AdoptTransientDictView(src_col, src_view, dst_view, owns_codes, ke.return_type,
                                       state.device_id, td);
                if (!IsDictLiftCardEligible(td.dict_cardinality, td.row_count)) {
                    return false;
                }
                if (LiftCanonicalTransientDictToU32Key(state, std::move(td), key_col_out,
                                                       dict_values_out, dict_card_out,
                                                       has_restore_out)) {
                    state.RecordVariant("str.s4_lex_dict_lut", "string_transient_dict");
                    state.RecordKernelLaunch(1ULL);
                    return true;
                }
            }
        }
    }

    DeviceColumn src_dict;
    if (!ExtractCanonicalLowCardDictOnGpu(state, agg_node, src_col, is_bare, src_dict)) {
        return false;
    }
    if (is_bare) {
        return LiftCanonicalTransientDictToU32Key(state, std::move(src_dict), key_col_out,
                                                  dict_values_out, dict_card_out, has_restore_out);
    }

    // General dictionary-domain evaluation for arbitrary deterministic single-column expressions
    // (LENGTH, RIGHT, REPLACE, SPLIT_PART, CASE WHEN, COALESCE, NULLIF, CAST, etc.).
    const uint32_t d_cnt = src_dict.dict_cardinality;
    const bool src_has_nulls = src_dict.has_nulls;
    DeviceColumn dict_flat;
    dict_flat.logical_type = src_dict.logical_type;
    dict_flat.dtype = TENZZA_DTYPE_VARCHAR;
    dict_flat.row_count = d_cnt;
    dict_flat.byte_count = src_dict.byte_count;
    dict_flat.device_id = state.device_id;
    dict_flat.storage_kind = TENZZA_STORAGE_FLAT;
    dict_flat.data = src_dict.data.Share();
    dict_flat.offsets = src_dict.offsets.Share();
    dict_flat.lengths = src_dict.lengths.Share();
    if (src_has_nulls) {
        std::vector<int32_t> h_ids(static_cast<size_t>(d_cnt) + 1u);
        for (uint32_t i = 0u; i < d_cnt; ++i) {
            h_ids[i] = static_cast<int32_t>(i);
        }
        h_ids[d_cnt] = -1;
        DeviceBuffer d_ids(h_ids.size() * sizeof(int32_t), state.device_id);
        d_ids.CopyFromHost(&h_ids[0], h_ids.size() * sizeof(int32_t));
        dict_flat = GatherColumn(dict_flat, d_ids.As<int32_t>(), h_ids.size(), true,
                                 state.device_id);
    }
    const uint64_t d_ext = dict_flat.row_count;
    DeviceTable tiny_tbl;
    tiny_tbl.row_count = d_ext;
    tiny_tbl.device_id = state.device_id;
    tiny_tbl.bindings = input.bindings;
    tiny_tbl.columns.resize(input.columns.size());
    for (size_t i = 0u; i < input.columns.size(); ++i) {
        if (i == c_slot) {
            tiny_tbl.columns[i] = std::move(dict_flat);
        } else {
            tiny_tbl.columns[i].logical_type = input.columns[i].logical_type;
            tiny_tbl.columns[i].dtype = input.columns[i].dtype;
            tiny_tbl.columns[i].row_count = d_ext;
            tiny_tbl.columns[i].device_id = state.device_id;
        }
    }

    DeviceColumn eval_dict;
    try {
        eval_dict = EvaluateExprOnGpu(state, tiny_tbl, ke, ExprLoweringSite::GROUP_BY_KEY);
    } catch (const Exception &) {
        return false;
    }
    if (eval_dict.IsNativeNested() || eval_dict.row_count != d_ext) {
        return false;
    }
    if (eval_dict.IsStoreRef() || eval_dict.IsTransientDict()) {
        EnsureFlatOnGpu(eval_dict, state.device_id);
    }

    bool null_maps_to_null = true;
    if (src_has_nulls) {
        if (!eval_dict.has_nulls || eval_dict.valid_bits.Empty()) {
            null_maps_to_null = false;
        } else {
            std::vector<uint64_t> h_vb(BitmaskWordCount(d_ext), 0ULL);
            eval_dict.valid_bits.CopyToHost(&h_vb[0], h_vb.size() * sizeof(uint64_t));
            null_maps_to_null = (((h_vb[d_cnt >> 6u] >> (d_cnt & 63u)) & 1ULL) == 0ULL);
        }
    }

    DeviceColumn src_u32 = WrapDictCodesAsU32Local(src_dict, true);
    if (eval_dict.dtype != TENZZA_DTYPE_VARCHAR) {
        if (!src_has_nulls) {
            key_col_out = GatherColumn(eval_dict, src_dict.dict_codes.As<int32_t>(),
                                       input.row_count, false, state.device_id);
        } else {
            DeviceColumn idx_i32 = BuildMappedDictCodesOnGpu(
                state, src_u32, d_cnt, null_maps_to_null ? -1 : static_cast<int32_t>(d_cnt), true);
            key_col_out = GatherColumn(eval_dict, idx_i32.data.As<int32_t>(), input.row_count,
                                       null_maps_to_null, state.device_id);
        }
        return true;
    }

    DeviceColumn tmp_td;
    tmp_td.logical_type = eval_dict.logical_type;
    tmp_td.dtype = TENZZA_DTYPE_VARCHAR;
    tmp_td.row_count = input.row_count;
    tmp_td.byte_count = eval_dict.byte_count;
    tmp_td.device_id = state.device_id;
    tmp_td.storage_kind = TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT;
    tmp_td.dict_is_canonical = false;
    tmp_td.data = eval_dict.data.Share();
    tmp_td.offsets = eval_dict.offsets.Share();
    tmp_td.lengths = eval_dict.lengths.Share();
    if (eval_dict.has_nulls && !eval_dict.valid_bits.Empty()) {
        tmp_td.dict_valid_bits = eval_dict.valid_bits.Share();
    }
    if (src_has_nulls && !null_maps_to_null) {
        DeviceColumn mapped = BuildMappedDictCodesOnGpu(
            state, src_u32, d_cnt, static_cast<int32_t>(d_cnt), false);
        tmp_td.dict_cardinality = d_cnt + 1u;
        tmp_td.dict_codes = mapped.data.Share();
        tmp_td.has_nulls = eval_dict.has_nulls;
    } else {
        tmp_td.dict_cardinality = d_cnt;
        tmp_td.dict_codes = src_dict.dict_codes.Share();
        tmp_td.valid_bits = src_dict.valid_bits.Share();
        tmp_td.has_nulls = src_dict.has_nulls || eval_dict.has_nulls;
    }
    return LiftCanonicalTransientDictToU32Key(state, std::move(tmp_td), key_col_out,
                                              dict_values_out, dict_card_out, has_restore_out);
}

bool TryPrepareDictLiftedAggInputOnBase(ExecRuntimeState &state, const ExecNode &agg_node,
                                        const GroupedAggExecOptions *override_opts,
                                        const std::vector<const ExecNode *> &peeled_projs,
                                        DeviceTable &base_table, DeviceTable &input_out,
                                        PreparedDictLiftedAgg &out) {
    out.prepared = false;
    out.empty_result = false;
    out.lifted_input_slot_for_key.clear();
    out.lifted_restore_for_key.clear();

    if (state.disable_specializations || !state.forced_variant.empty() ||
        agg_node.groups.empty()) {
        return false;
    }
    if (base_table.row_count == 0ULL ||
        (base_table.has_filter_bitmask && base_table.has_filter_surviving_count &&
         base_table.filter_surviving_count == 0ULL)) {
        out.prepared = true;
        out.empty_result = true;
        return true;
    }
    if (base_table.row_count < kMinDictLiftRows) {
        return false;
    }

    const size_t num_keys = agg_node.groups.size();
    const bool has_projs = !peeled_projs.empty();
    const ExecNode *top_proj = has_projs ? peeled_projs[0] : nullptr;
    const size_t top_nslots = has_projs ? top_proj->expressions.size() : 0u;
    if (has_projs &&
        (top_proj == nullptr || top_proj->expressions.size() != top_proj->output_bindings.size() ||
         top_nslots == 0u)) {
        return false;
    }

    std::vector<unique_ptr<Expression>> composed_keys(num_keys);
    std::vector<uint8_t> cand_key(num_keys, 0u);
    std::vector<int32_t> key_top_slot(num_keys, -1);
    bool any_cand = false;

    for (size_t k = 0u; k < num_keys; ++k) {
        if (!IsKeyAllowedForDictLift(agg_node, override_opts, k)) {
            continue;
        }
        if (!ComposeExprThroughProjections(*agg_node.groups[k], peeled_projs, 0u,
                                           composed_keys[k]) ||
            !composed_keys[k]) {
            continue;
        }
        size_t base_slot = 0u;
        if (!ResolveSingleReferencedSlot(base_table, *composed_keys[k], base_slot)) {
            continue;
        }
        const DeviceColumn &bcol = base_table.columns[base_slot];
        if (bcol.dtype != TENZZA_DTYPE_VARCHAR ||
            (bcol.storage_kind != TENZZA_STORAGE_VARCHAR_DICT_REF &&
             bcol.storage_kind != TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT &&
             bcol.storage_kind != TENZZA_STORAGE_VARCHAR_NATIVE_REF)) {
            continue;
        }
        const bool is_bare_composed =
            IsBareColumnOrBoundRef(*composed_keys[k]) &&
            composed_keys[k]->return_type == bcol.logical_type;
        if (!VerifySourceDictStorageEligible(state, agg_node, bcol, is_bare_composed)) {
            continue;
        }
        cand_key[k] = 1u;
        any_cand = true;
        if (has_projs) {
            size_t ps = 0u;
            if (ResolveBareTopProjSlot(*top_proj, *agg_node.groups[k], ps) &&
                top_proj->expressions[ps] &&
                top_proj->expressions[ps]->return_type == agg_node.groups[k]->return_type) {
                key_top_slot[k] = static_cast<int32_t>(ps);
            }
        }
    }
    if (!any_cand) {
        return false;
    }

    // Identify top_proj slots referenced by aggregates or non-candidate group keys so we never
    // replace a shared slot with U32 codes while an aggregate still reads its original values.
    std::vector<uint8_t> blocked_top_slot(top_nslots, 0u);
    std::vector<unique_ptr<Expression>> top_slot_composed(top_nslots);
    if (has_projs) {
        for (size_t a = 0u; a < agg_node.expressions.size(); ++a) {
            if (!agg_node.expressions[a] ||
                agg_node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
                return false;
            }
            const BoundAggregateExpression &agg =
                agg_node.expressions[a]->Cast<BoundAggregateExpression>();
            for (size_t c = 0u; c < agg.children.size(); ++c) {
                if (agg.children[c] &&
                    !MarkBlockedProjSlots(*top_proj, *agg.children[c], blocked_top_slot)) {
                    return false;
                }
            }
            if (agg.filter && !MarkBlockedProjSlots(*top_proj, *agg.filter, blocked_top_slot)) {
                return false;
            }
        }
        for (size_t k = 0u; k < num_keys; ++k) {
            if (cand_key[k] == 0u || key_top_slot[k] < 0) {
                if (agg_node.groups[k] &&
                    !MarkBlockedProjSlots(*top_proj, *agg_node.groups[k], blocked_top_slot)) {
                    return false;
                }
            }
        }
        for (size_t s = 0u; s < top_nslots; ++s) {
            if (!top_proj->expressions[s]) {
                return false;
            }
            if (peeled_projs.size() > 1u) {
                if (!ComposeExprThroughProjections(*top_proj->expressions[s], peeled_projs, 1u,
                                                   top_slot_composed[s]) ||
                    !top_slot_composed[s]) {
                    return false;
                }
            } else {
                top_slot_composed[s] = top_proj->expressions[s]->Copy();
            }
        }
    }

    // Check upfront if un-lifted expressions still require proactive chunked VARCHAR streaming.
    std::vector<uint8_t> est_skipped_top_slot(top_nslots, 0u);
    if (has_projs) {
        for (size_t k = 0u; k < num_keys; ++k) {
            if (cand_key[k] != 0u && key_top_slot[k] >= 0) {
                const size_t ps = static_cast<size_t>(key_top_slot[k]);
                if (blocked_top_slot[ps] == 0u) {
                    est_skipped_top_slot[ps] = 1u;
                }
            }
        }
    }
    if (HasAnyRemainingProactiveVarcharWork(agg_node, peeled_projs, cand_key, est_skipped_top_slot,
                                            top_slot_composed, base_table)) {
        return false;
    }

    // If base_table has a lazy filter bitmask and any non-skipped projection slot contains an
    // error-throwing function, compact before lifting so lifted keys and input stay row-aligned.
    if (base_table.has_filter_bitmask && has_projs) {
        bool need_compact_err = false;
        for (size_t s = 0u; s < top_nslots; ++s) {
            if (est_skipped_top_slot[s] != 0u) {
                continue;
            }
            if (top_slot_composed[s] && ExprContainsErrorFunction(*top_slot_composed[s])) {
                need_compact_err = true;
                break;
            }
        }
        if (need_compact_err) {
            EnsureCompactedOnGpu(base_table, state.device_id);
            if (base_table.row_count == 0ULL) {
                out.prepared = true;
                out.empty_result = true;
                return true;
            }
            if (base_table.row_count < kMinDictLiftRows) {
                return false;
            }
        }
    }

    std::vector<DeviceColumn> lifted_cols(num_keys);
    std::vector<LiftedDictKeyRestore> lifted_restores(num_keys);
    std::vector<uint8_t> lifted_ok(num_keys, 0u);
    std::unordered_map<size_t, size_t> lifted_slot_owner;
    bool any_lifted = false;

    for (size_t k = 0u; k < num_keys; ++k) {
        if (cand_key[k] == 0u || !composed_keys[k]) {
            continue;
        }
        if (has_projs && key_top_slot[k] >= 0) {
            const size_t ps = static_cast<size_t>(key_top_slot[k]);
            std::unordered_map<size_t, size_t>::const_iterator oit = lifted_slot_owner.find(ps);
            if (oit != lifted_slot_owner.end()) {
                lifted_cols[k] = ShareColumn(lifted_cols[oit->second]);
                lifted_restores[k] = ShareLiftedRestore(lifted_restores[oit->second]);
                lifted_ok[k] = 1u;
                any_lifted = true;
                continue;
            }
        }
        CheckNonBinaryCollationOrThrow(*composed_keys[k]);
        DeviceColumn kcol;
        LiftedDictKeyRestore rest;
        if (TryLiftDictGroupKeyFastOnGpu(state, agg_node, base_table, *composed_keys[k], kcol,
                                         rest.dict_values, rest.dict_card, rest.active)) {
            lifted_cols[k] = std::move(kcol);
            lifted_restores[k] = std::move(rest);
            lifted_ok[k] = 1u;
            any_lifted = true;
            if (has_projs && key_top_slot[k] >= 0) {
                lifted_slot_owner[static_cast<size_t>(key_top_slot[k])] = k;
            }
        }
    }
    if (!any_lifted) {
        return false;
    }

    // Re-check proactive chunking with the exact set of keys that actually succeeded.
    std::vector<uint8_t> actual_skipped_top_slot(top_nslots, 0u);
    std::vector<int32_t> slot_lifted_key_owner(top_nslots, -1);
    if (has_projs) {
        for (size_t k = 0u; k < num_keys; ++k) {
            if (lifted_ok[k] != 0u && key_top_slot[k] >= 0) {
                const size_t ps = static_cast<size_t>(key_top_slot[k]);
                if (blocked_top_slot[ps] == 0u) {
                    actual_skipped_top_slot[ps] = 1u;
                    if (slot_lifted_key_owner[ps] < 0) {
                        slot_lifted_key_owner[ps] = static_cast<int32_t>(k);
                    }
                }
            }
        }
    }
    if (HasAnyRemainingProactiveVarcharWork(agg_node, peeled_projs, lifted_ok,
                                            actual_skipped_top_slot, top_slot_composed,
                                            base_table)) {
        return false;
    }

    out.lifted_input_slot_for_key.assign(num_keys, -1);
    out.lifted_restore_for_key.clear();
    out.lifted_restore_for_key.resize(num_keys);

    if (!has_projs) {
        input_out = ShareTable(base_table);
        for (size_t k = 0u; k < num_keys; ++k) {
            if (lifted_ok[k] == 0u) {
                continue;
            }
            const int32_t slot = static_cast<int32_t>(input_out.columns.size());
            input_out.columns.push_back(std::move(lifted_cols[k]));
            input_out.bindings.push_back(
                ColumnBinding(std::numeric_limits<idx_t>::max(), static_cast<idx_t>(slot)));
            out.lifted_input_slot_for_key[k] = slot;
            out.lifted_restore_for_key[k] = std::move(lifted_restores[k]);
        }
        out.prepared = true;
        return true;
    }

    DeviceTable proj_tbl;
    proj_tbl.row_count = base_table.row_count;
    proj_tbl.device_id = state.device_id;
    proj_tbl.bindings = top_proj->output_bindings;
    ShareFilterBitmaskMeta(base_table, proj_tbl);
    proj_tbl.columns.reserve(top_nslots + num_keys);

    std::unordered_map<const Expression *, size_t, CseExprKeyHash, CseExprKeyEqual> cse_cache;
    cse_cache.reserve(top_nslots);

    for (size_t s = 0u; s < top_nslots; ++s) {
        if (actual_skipped_top_slot[s] != 0u && slot_lifted_key_owner[s] >= 0) {
            proj_tbl.columns.push_back(
                ShareColumn(lifted_cols[static_cast<size_t>(slot_lifted_key_owner[s])]));
            continue;
        }
        const Expression &e = *top_slot_composed[s];
        const ExpressionClass ecls = e.GetExpressionClass();
        if (ecls == ExpressionClass::BOUND_COLUMN_REF) {
            const BoundColumnRefExpression &cr = e.Cast<BoundColumnRefExpression>();
            idx_t col_idx = 0;
            if (base_table.FindColumnByBinding(cr.binding, col_idx) &&
                col_idx < base_table.columns.size() &&
                base_table.columns[col_idx].logical_type == cr.return_type) {
                CheckNonBinaryCollationOrThrow(e);
                DeviceColumn shared = ShareColumn(base_table.columns[col_idx]);
                shared.logical_type = cr.return_type;
                proj_tbl.columns.push_back(std::move(shared));
                continue;
            }
        } else if (ecls == ExpressionClass::BOUND_REF) {
            const BoundReferenceExpression &br = e.Cast<BoundReferenceExpression>();
            if (br.index < base_table.columns.size() &&
                base_table.columns[br.index].logical_type == br.return_type) {
                CheckNonBinaryCollationOrThrow(e);
                DeviceColumn shared = ShareColumn(base_table.columns[br.index]);
                shared.logical_type = br.return_type;
                proj_tbl.columns.push_back(std::move(shared));
                continue;
            }
        }
        const bool cse_ok = IsExprEligibleForCse(e);
        if (cse_ok) {
            std::unordered_map<const Expression *, size_t, CseExprKeyHash,
                               CseExprKeyEqual>::const_iterator cit = cse_cache.find(&e);
            if (cit != cse_cache.end()) {
                proj_tbl.columns.push_back(ShareColumn(proj_tbl.columns[cit->second]));
                continue;
            }
        }
        try {
            const size_t out_idx = proj_tbl.columns.size();
            proj_tbl.columns.push_back(
                EvaluateExprOnGpu(state, base_table, e, ExprLoweringSite::PROJECTION));
            if (cse_ok) {
                cse_cache[&e] = out_idx;
            }
        } catch (const OutOfRangeException &) {
            if (base_table.has_filter_bitmask) {
                return false;
            }
            throw;
        } catch (const ConversionException &) {
            if (base_table.has_filter_bitmask) {
                return false;
            }
            throw;
        }
    }

    for (size_t k = 0u; k < num_keys; ++k) {
        if (lifted_ok[k] == 0u) {
            continue;
        }
        if (key_top_slot[k] >= 0 &&
            actual_skipped_top_slot[static_cast<size_t>(key_top_slot[k])] != 0u) {
            out.lifted_input_slot_for_key[k] = key_top_slot[k];
        } else {
            const int32_t slot = static_cast<int32_t>(proj_tbl.columns.size());
            proj_tbl.columns.push_back(std::move(lifted_cols[k]));
            proj_tbl.bindings.push_back(
                ColumnBinding(std::numeric_limits<idx_t>::max(), static_cast<idx_t>(slot)));
            out.lifted_input_slot_for_key[k] = slot;
        }
        out.lifted_restore_for_key[k] = std::move(lifted_restores[k]);
    }

    input_out = std::move(proj_tbl);
    out.prepared = true;
    return true;
}

bool TryPrepareDictLiftedAggInput(ExecRuntimeState &state, const ExecNode &agg_node,
                                  const GroupedAggExecOptions *override_opts,
                                  const std::vector<const ExecNode *> &peeled_projs,
                                  const ExecNode *base_child, DeviceTable &input_out,
                                  PreparedDictLiftedAgg &out) {
    out = PreparedDictLiftedAgg();
    if (state.disable_specializations || !state.forced_variant.empty() ||
        agg_node.groups.empty() || base_child == nullptr) {
        return false;
    }
    if (!StaticHasDictLiftCandidate(agg_node, override_opts, peeled_projs, *base_child)) {
        return false;
    }

    DeviceTable base_tbl = ExecuteExecNode(state, *base_child);
    EnsureHostTableUploadedToGpu(state, base_tbl);
    if (TryPrepareDictLiftedAggInputOnBase(state, agg_node, override_opts, peeled_projs, base_tbl,
                                           input_out, out)) {
        return true;
    }
    out.has_base_table = true;
    out.base_table = std::move(base_tbl);
    return false;
}

DeviceColumn RestoreLiftedDictKeyColumnOnGpu(ExecRuntimeState &state, DeviceColumn key_u32_col,
                                             const LiftedDictKeyRestore &restore,
                                             uint64_t out_num_groups) {
    if (!restore.active) {
        return key_u32_col;
    }
    if (out_num_groups == 0ULL) {
        return AllocateDeviceColumn(restore.dict_values.logical_type, TENZZA_DTYPE_VARCHAR, 0ULL,
                                    0ULL, true, state.device_id);
    }
    if (!key_u32_col.has_nulls) {
        return GatherColumn(restore.dict_values, key_u32_col.data.As<int32_t>(), out_num_groups,
                            false, state.device_id);
    }
    DeviceColumn idx_i32 =
        BuildMappedDictCodesOnGpu(state, key_u32_col, restore.dict_card, -1, true);
    return GatherColumn(restore.dict_values, idx_i32.data.As<int32_t>(), out_num_groups, true,
                        state.device_id);
}

DeviceTable ApplyDeferredDictTopKOnGpu(ExecRuntimeState &state, DeviceTable out_tbl,
                                       const ExecNode &agg_node,
                                       const GroupedAggExecOptions &eff_opts,
                                       size_t num_keys, size_t num_aggs) {
    if (!eff_opts.has_limit) {
        return out_tbl;
    }
    const uint64_t off_m = eff_opts.offset_m;
    const uint64_t lim_k = eff_opts.limit_k;
    if (lim_k == 0ULL || off_m >= out_tbl.row_count) {
        return MakeEmptyTableFromSchema(agg_node.output_types, agg_node.output_bindings,
                                        state.device_id);
    }
    if (eff_opts.order_by_agg_idx < num_aggs) {
        const size_t ord_col = num_keys + static_cast<size_t>(eff_opts.order_by_agg_idx);
        const bool has_sec_tb =
            ((eff_opts.sec_tiebreak_flags & 0x01u) != 0u) &&
            (static_cast<size_t>(eff_opts.sec_tiebreak_key_idx) < num_keys);
        DeviceTable sort_key_tbl;
        sort_key_tbl.row_count = out_tbl.row_count;
        sort_key_tbl.device_id = state.device_id;
        sort_key_tbl.columns.push_back(ShareColumn(out_tbl.columns[ord_col]));
        if (has_sec_tb) {
            sort_key_tbl.columns.push_back(
                ShareColumn(out_tbl.columns[eff_opts.sec_tiebreak_key_idx]));
        }
        std::vector<TenzzaColumnView> key_views;
        const TenzzaTableDesc key_desc =
            BuildSortOrKeyTableDescFlexSafe(sort_key_tbl, state.device_id, key_views);

        TenzzaSortKeySpec ks[2];
        std::memset(ks, 0, sizeof(ks));
        ks[0].col_idx = 0u;
        ks[0].order_flags =
            (eff_opts.order_desc ? TENZZA_ORDER_DESC : TENZZA_ORDER_ASC) | TENZZA_ORDER_NULLS_LAST;
        if (has_sec_tb) {
            ks[1].col_idx = 1u;
            ks[1].order_flags =
                (((eff_opts.sec_tiebreak_flags & 0x02u) != 0u) ? TENZZA_ORDER_DESC
                                                               : TENZZA_ORDER_ASC) |
                (((eff_opts.sec_tiebreak_flags & 0x04u) != 0u) ? TENZZA_ORDER_NULLS_FIRST
                                                               : TENZZA_ORDER_NULLS_LAST);
        }

        TenzzaSortPlanDesc splan;
        std::memset(&splan, 0, sizeof(splan));
        splan.num_keys = has_sec_tb ? 2u : 1u;
        splan.stable_tiebreak = 1u;
        splan.has_limit = 1u;
        splan.limit_k = lim_k;
        splan.offset_m = off_m;
        splan.keys = ks;

        const uint64_t out_cap = std::min<uint64_t>(lim_k, out_tbl.row_count - off_m);
        DeviceBuffer d_order_ids(out_cap * sizeof(uint32_t), state.device_id);
        uint64_t out_cnt = 0ULL;
        DispatchSortMultiKey(key_desc, splan, d_order_ids.As<uint32_t>(), &out_cnt,
                             state.device_id);
        state.RecordKernelLaunch(1ULL);
        return GatherTable(out_tbl, d_order_ids.As<int32_t>(), out_cnt, false, state.device_id);
    }
    const uint64_t take = std::min<uint64_t>(lim_k, out_tbl.row_count - off_m);
    return SliceTable(out_tbl, off_m, take, state.device_id);
}

bool ShouldYieldMorselAggToDictLift(ExecRuntimeState &state, const ExecNode &agg_node,
                                    const std::vector<const ExecNode *> &ops_bottom_up,
                                    const ExecNode &leaf_scan,
                                    const GroupedAggExecOptions *override_opts) {
#ifdef TENZZA_PACKED_VARCHAR_130
    if (state.disable_specializations || !state.forced_variant.empty() ||
        agg_node.groups.empty()) {
        return false;
    }
    const StringExprEngineApiTable &sapi = GetStringExprEngineApi();
    if (!sapi.HasTransientDictApi()) {
        return false;
    }

    StoreScanSource src;
    if (!TryResolveStoreScanSource(state, leaf_scan, src) || src.total_rows < kMinDictLiftRows) {
        return false;
    }
    std::vector<StoreColSpec> scan_specs;
    if (!ResolveScanOutputSpecs(src, leaf_scan, scan_specs) ||
        scan_specs.size() != leaf_scan.output_bindings.size()) {
        return false;
    }

    // Partition ops_bottom_up into [0..filter_end): FILTER nodes above leaf_scan, and
    // [filter_end..N): contiguous PROJECTION nodes directly below agg_node (max 4 layers).
    size_t proj_start = ops_bottom_up.size();
    while (proj_start > 0u && ops_bottom_up[proj_start - 1u] != nullptr &&
           ops_bottom_up[proj_start - 1u]->kind == ExecNodeKind::PROJECTION &&
           (ops_bottom_up.size() - proj_start) < 4u) {
        --proj_start;
    }
    std::vector<const ExecNode *> peeled_projs;
    for (size_t i = ops_bottom_up.size(); i > proj_start; --i) {
        peeled_projs.push_back(ops_bottom_up[i - 1u]);
    }

    // Walk lower ops [0..proj_start): must be FILTER nodes only so base_child preserves direct
    // compressed store column refs. Track column spec propagation through any projection_map.
    std::vector<StoreColSpec> base_specs = scan_specs;
    const ExecNode *base_child = &leaf_scan;
    for (size_t i = 0u; i < proj_start; ++i) {
        const ExecNode *op = ops_bottom_up[i];
        if (!op || op->kind != ExecNodeKind::FILTER) {
            return false;
        }
        // Keep morsel streaming if any filter predicate computes a non-shrinking transform on a
        // high-cardinality VARCHAR column.
        for (size_t f = 0u; f < op->expressions.size(); ++f) {
            if (op->expressions[f] && ExprHasComputedVarcharTransform(*op->expressions[f], true)) {
                return false;
            }
        }
        if (!op->projection_map.empty()) {
            std::vector<StoreColSpec> mapped;
            mapped.reserve(op->projection_map.size());
            for (size_t m = 0u; m < op->projection_map.size(); ++m) {
                if (op->projection_map[m] >= base_specs.size()) {
                    return false;
                }
                mapped.push_back(base_specs[op->projection_map[m]]);
            }
            base_specs.swap(mapped);
        }
        base_child = op;
    }
    if (base_specs.size() != base_child->output_bindings.size()) {
        return false;
    }

    auto is_low_card_store_varchar = [&](const StoreColSpec &sp, bool is_bare) -> bool {
        if (!sp.is_varchar || sp.is_row_id) {
            return false;
        }
        const TenzzaColKey key{src.table_hash, src.total_rows, sp.cidx, 0u};
        const int32_t layout = src.store->has_col(key);
        if (layout == TENZZA_COL_VARCHAR_DICT) {
            return true;
        }
        if (src.tz && sp.cidx < src.tz->num_cols()) {
            return IsTzdbVarcharColLowCardLocalDict(*src.tz, sp.cidx, is_bare);
        }
        return false;
    };

    const size_t num_keys = agg_node.groups.size();
    std::vector<uint8_t> lifted_keys(num_keys, 0u);
    bool any_computed_dict_lift_key = false;
    for (size_t k = 0u; k < num_keys; ++k) {
        if (!IsKeyAllowedForDictLift(agg_node, override_opts, k)) {
            continue;
        }
        unique_ptr<Expression> comp;
        if (!ComposeExprThroughProjections(*agg_node.groups[k], peeled_projs, 0u, comp) || !comp) {
            continue;
        }
        if (comp->IsVolatile() || comp->HasSubquery() || ExprContainsErrorFunction(*comp) ||
            !HasBinaryVarcharCollationLocal(comp->return_type)) {
            continue;
        }
        size_t bslot = 0u;
        if (!ResolveSingleReferencedBindingSlot(base_child->output_bindings, *comp, bslot) ||
            bslot >= base_specs.size()) {
            continue;
        }
        const bool is_bare =
            IsBareColumnOrBoundRef(*comp) && comp->return_type == base_specs[bslot].logical_type;
        if (is_low_card_store_varchar(base_specs[bslot], is_bare)) {
            lifted_keys[k] = 1u;
            if (!is_bare) {
                any_computed_dict_lift_key = true;
            }
        }
    }
    if (!any_computed_dict_lift_key) {
        return false;
    }

    // VRAM safety guard: verify that NO un-lifted group key or aggregate expression references a
    // high-cardinality / non-dictionary VARCHAR column that relies on morsel streaming.
    auto expr_uses_unlifted_high_card_varchar = [&](const Expression &expr) -> bool {
        unique_ptr<Expression> comp;
        if (!ComposeExprThroughProjections(expr, peeled_projs, 0u, comp) || !comp) {
            return true;
        }
        std::unordered_set<uint64_t> binds;
        std::unordered_set<idx_t> refs;
        bool bad = false;
        if (!CollectExprRefsRecursive(*comp, binds, refs, bad) || bad) {
            return true;
        }
        for (std::unordered_set<uint64_t>::const_iterator it = binds.begin(); it != binds.end();
             ++it) {
            for (size_t i = 0u; i < base_child->output_bindings.size() && i < base_specs.size();
                 ++i) {
                if (PackBindingKey(base_child->output_bindings[i]) == *it) {
                    if (base_specs[i].is_varchar && !is_low_card_store_varchar(base_specs[i], false)) {
                        return true;
                    }
                    break;
                }
            }
        }
        for (std::unordered_set<idx_t>::const_iterator it = refs.begin(); it != refs.end(); ++it) {
            if (*it < base_specs.size() && base_specs[*it].is_varchar &&
                !is_low_card_store_varchar(base_specs[*it], false)) {
                return true;
            }
        }
        return false;
    };

    for (size_t k = 0u; k < num_keys; ++k) {
        if (lifted_keys[k] != 0u) {
            continue;
        }
        if (agg_node.groups[k] && expr_uses_unlifted_high_card_varchar(*agg_node.groups[k])) {
            return false;
        }
    }
    for (size_t a = 0u; a < agg_node.expressions.size(); ++a) {
        if (!agg_node.expressions[a] ||
            agg_node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
            return false;
        }
        const BoundAggregateExpression &agg =
            agg_node.expressions[a]->Cast<BoundAggregateExpression>();
        for (size_t c = 0u; c < agg.children.size(); ++c) {
            if (agg.children[c] && expr_uses_unlifted_high_card_varchar(*agg.children[c])) {
                return false;
            }
        }
        if (agg.filter && expr_uses_unlifted_high_card_varchar(*agg.filter)) {
            return false;
        }
    }
    return true;
#else
    (void)state;
    (void)agg_node;
    (void)ops_bottom_up;
    (void)leaf_scan;
    (void)override_opts;
    return false;
#endif
}

bool TryLiftVNativeToCanonicalTransientDictOnGpu(ExecRuntimeState &state,
                                                 const DeviceColumn &src_col,
                                                 uint32_t max_card,
                                                 DeviceColumn &td_out) {
    if (src_col.dtype != TENZZA_DTYPE_VARCHAR ||
        src_col.storage_kind != TENZZA_STORAGE_VARCHAR_NATIVE_REF ||
        src_col.row_count == 0ULL || !HasBinaryVarcharCollationLocal(src_col.logical_type)) {
        return false;
    }
    const StringExprEngineApiTable &sapi = GetStringExprEngineApi();
    if (!sapi.HasTransientDictApi()) {
        return false;
    }
    TenzzaTransientDictOpDesc id_op;
    std::memset(&id_op, 0, sizeof(id_op));
    id_op.op_kind = static_cast<int32_t>(TENZZA_TDICT_OP_IDENTITY);
    const TenzzaColumnView src_view = src_col.MakeViewAllowIndexed();
    TenzzaColumnView dst_view;
    std::memset(&dst_view, 0, sizeof(dst_view));
    uint8_t owns_codes = 0u;
    if (sapi.expr_eval_transient_dict_string(&src_view, &id_op, 1u, 1u, &dst_view, &owns_codes,
                                             state.device_id) != TENZZA_EXPR_OK) {
        return false;
    }
    DeviceColumn dst;
    AdoptTransientDictView(src_col, src_view, dst_view, owns_codes, src_col.logical_type,
                           state.device_id, dst);
    if (!dst.IsTransientDict() || !dst.dict_is_canonical || !dst.dict_valid_bits.Empty() ||
        dst.dict_codes.Empty() || (max_card > 0u && dst.dict_cardinality > max_card)) {
        return false;
    }
    td_out = std::move(dst);
    return true;
}

} // namespace ops_detail
} // namespace tenzza
} // namespace duckdb
