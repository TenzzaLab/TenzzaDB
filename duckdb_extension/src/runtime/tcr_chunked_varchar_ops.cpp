// SPDX-License-Identifier: Apache-2.0
// Morsel/row-chunked Zero-LibTorch GPU execution for large VARCHAR pipelines whose
// intermediate flat VARCHAR bytes could exceed 32-bit offset capacity (0xF0000000) or
// trigger GpuColumnStore VRAM evictions.
// Strict -std=c++11.

#include "runtime/tcr_chunked_varchar_ops.hpp"

#include "planner/expr_cast_policy.hpp"
#include "planner/regexp_literal.hpp"
#include "runtime/string_expr_variants.hpp"
#include "runtime/tcr_expr_eval_ext.hpp"
#include "runtime/tcr_fragment_ops_agg_ext.hpp"
#include "runtime/tcr_primitives_api.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/interval.hpp"
#include "duckdb/common/types/string_type.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_case_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace duckdb {
namespace tqex {

namespace {

const uint64_t kDefaultChunkRows = 4194304ULL;   // 4M rows (~250-380 MiB flat VARCHAR per chunk)
const uint64_t kMinChunkRows = 65536ULL;         // Minimum adaptive chunk size
const uint64_t kProactiveChunkThreshold = 4194304ULL;
const uint64_t kRollingMergeVarcharBytes = 512ULL << 20;

bool IsShrinkingSingleVarcharFn(const std::string &lname) {
    return lname == "substring" || lname == "substr" || lname == "left" || lname == "right" ||
           lname == "split_part" || lname == "regexp_extract";
}

bool ExprRefsAnyVarcharCol(const Expression &expr) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF || cls == ExpressionClass::BOUND_REF) {
        return expr.return_type.id() == LogicalTypeId::VARCHAR;
    }
    bool found = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (!found && ExprRefsAnyVarcharCol(child)) {
            found = true;
        }
    });
    return found;
}

bool ExprRefsAnyVarcharStoreRef(const TcrDeviceTable &input, const Expression &expr) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr.Cast<BoundColumnRefExpression>();
        idx_t col_idx = 0;
        if (input.FindColumnByBinding(cr.binding, col_idx) && col_idx < input.columns.size()) {
            const TcrDeviceColumn &c = input.columns[col_idx];
            return c.dtype == TQEX_TCR_VARCHAR && c.IsStoreRef();
        }
        return false;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        const BoundReferenceExpression &br = expr.Cast<BoundReferenceExpression>();
        if (br.index < input.columns.size()) {
            const TcrDeviceColumn &c = input.columns[br.index];
            return c.dtype == TQEX_TCR_VARCHAR && c.IsStoreRef();
        }
        return false;
    }
    bool found = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (!found && ExprRefsAnyVarcharStoreRef(input, child)) {
            found = true;
        }
    });
    return found;
}

bool ExprRefsAnyIndexedVarcharStoreRef(const TcrDeviceTable &input, const Expression &expr) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr.Cast<BoundColumnRefExpression>();
        idx_t col_idx = 0;
        if (input.FindColumnByBinding(cr.binding, col_idx) && col_idx < input.columns.size()) {
            const TcrDeviceColumn &c = input.columns[col_idx];
            return c.dtype == TQEX_TCR_VARCHAR && c.IsIndexedStoreRef();
        }
        return false;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        const BoundReferenceExpression &br = expr.Cast<BoundReferenceExpression>();
        if (br.index < input.columns.size()) {
            const TcrDeviceColumn &c = input.columns[br.index];
            return c.dtype == TQEX_TCR_VARCHAR && c.IsIndexedStoreRef();
        }
        return false;
    }
    bool found = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (!found && ExprRefsAnyIndexedVarcharStoreRef(input, child)) {
            found = true;
        }
    });
    return found;
}

// Returns true iff `expr` outputs an unshrunk full-width VARCHAR derived from a base VARCHAR
// column, while setting `any_xform` if any computed VARCHAR transform exists and
// `needs_proactive_chunk` if any non-shrinking transform operates directly on an unshrunk VARCHAR
// (or any referenced input column is a large IndexedStoreRef requiring bounded chunk materialization).
bool AnalyzeVarcharTransformShape(const Expression &expr, bool &any_xform,
                                  bool &needs_proactive_chunk,
                                  const TcrDeviceTable *input_opt = nullptr) {
    if (input_opt != nullptr && input_opt->row_count > kProactiveChunkThreshold &&
        ExprRefsAnyIndexedVarcharStoreRef(*input_opt, expr)) {
        any_xform = true;
        needs_proactive_chunk = true;
    }
    // Fused zero-intermediate string chains (LENGTH/STRLEN of TRIM/REPLACE/SUBSTR/LOWER/UPPER/
    // REGEXP_REPLACE, LOWER/UPPER LIKE, or shrinking LEFT(TRIM(s), k)) never allocate a full-width
    // intermediate VARCHAR buffer and run directly on compressed StoreRef without chunking.
    if (IsZeroIntermediateFusedVarcharExpr(expr)) {
        if (expr.return_type.id() == LogicalTypeId::VARCHAR) {
            any_xform = true;
        }
        return false;
    }
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF || cls == ExpressionClass::BOUND_REF) {
        return expr.return_type.id() == LogicalTypeId::VARCHAR;
    }
    bool any_child_unshrunk = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (AnalyzeVarcharTransformShape(child, any_xform, needs_proactive_chunk)) {
            any_child_unshrunk = true;
        }
    });

    const bool is_computed_varchar =
        expr.return_type.id() == LogicalTypeId::VARCHAR &&
        (cls == ExpressionClass::BOUND_FUNCTION || cls == ExpressionClass::BOUND_CAST ||
         cls == ExpressionClass::BOUND_CASE || cls == ExpressionClass::BOUND_OPERATOR) &&
        ExprRefsAnyVarcharCol(expr);

    if (!is_computed_varchar) {
        return false;
    }

    any_xform = true;
    bool is_shrinking = false;
    if (cls == ExpressionClass::BOUND_FUNCTION) {
        const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
        is_shrinking = IsShrinkingSingleVarcharFn(StringUtil::Lower(fn.function.name));
    }
    if (is_shrinking) {
        return false; // Output is now bounded/shrunk (fallback catch still guards extreme rows).
    }
    if (any_child_unshrunk) {
        needs_proactive_chunk = true;
        return true;
    }
    return false;
}

void CollectUsedColsInExpr(const TcrDeviceTable &input, const Expression &expr,
                           std::vector<uint8_t> &used) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr.Cast<BoundColumnRefExpression>();
        idx_t col_idx = 0;
        if (input.FindColumnByBinding(cr.binding, col_idx) && col_idx < used.size()) {
            used[col_idx] = 1u;
        }
        return;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        const BoundReferenceExpression &br = expr.Cast<BoundReferenceExpression>();
        if (br.index < used.size()) {
            used[br.index] = 1u;
        }
        return;
    }
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        CollectUsedColsInExpr(input, child, used);
    });
}

TcrDeviceTable MakeEmptyTableFromSchemaLocal(const vector<LogicalType> &types,
                                             const vector<ColumnBinding> &bindings,
                                             int32_t device_id) {
    TcrDeviceTable out;
    out.row_count = 0ULL;
    out.device_id = device_id;
    out.bindings = bindings;
    out.columns.reserve(types.size());
    for (size_t c = 0u; c < types.size(); ++c) {
        TqexTcrDType dt = TQEX_TCR_I64;
        if (!TryMapLogicalTypeToBridgeDType(types[c], dt)) {
            dt = TQEX_TCR_I64;
        }
        out.columns.push_back(AllocateDeviceColumn(types[c], dt, 0ULL, 0ULL, true, device_id));
    }
    return out;
}

// Slices `[chunk_offset, chunk_offset + chunk_rows_inout)` from `src` (or from `d_active_ids` if
// non-null), gathering ONLY columns marked in `used_cols` and auto-halving `chunk_rows_inout` on
// any 32-bit flat VARCHAR offset overflow.
TcrDeviceTable SliceChunkTableOnGpu(const TcrDeviceTable &src,
                                    const std::vector<uint8_t> &used_cols,
                                    const int32_t *d_active_ids_or_null, uint64_t chunk_offset,
                                    uint64_t &chunk_rows_inout, int32_t device_id) {
    while (true) {
        const uint64_t cur_n = chunk_rows_inout;
        TcrDeviceBuffer d_arange;
        const int32_t *d_ids =
            d_active_ids_or_null ? (d_active_ids_or_null + chunk_offset) : nullptr;
        if (d_ids == nullptr) {
            d_arange = MakeArangeI32OnGpu(static_cast<int64_t>(chunk_offset), cur_n, device_id);
            d_ids = d_arange.As<int32_t>();
        }
        try {
            TcrDeviceTable chunk;
            chunk.row_count = cur_n;
            chunk.device_id = device_id;
            chunk.bindings = src.bindings;
            chunk.columns.reserve(src.columns.size());
            for (size_t c = 0u; c < src.columns.size(); ++c) {
                if (c < used_cols.size() && used_cols[c] != 0u) {
                    TcrDeviceColumn col_chunk =
                        GatherTcrColumn(src.columns[c], d_ids, cur_n, false, device_id);
                    if (col_chunk.IsIndexedStoreRef()) {
                        EnsureFlatOnGpu(col_chunk, device_id);
                    }
                    chunk.columns.push_back(std::move(col_chunk));
                } else {
                    chunk.columns.push_back(AllocateDeviceColumn(
                        src.columns[c].logical_type, src.columns[c].dtype, 0ULL, 0ULL, false,
                        device_id));
                }
            }
            return chunk;
        } catch (const TcrFlatVarcharOverflowException &) {
            if (chunk_rows_inout <= kMinChunkRows) {
                throw;
            }
            chunk_rows_inout = std::max<uint64_t>(kMinChunkRows, chunk_rows_inout / 2ULL);
        }
    }
}

bool HasBinaryVarcharCollationLocal(const LogicalType &t) {
    return t.id() != LogicalTypeId::VARCHAR || StringType::GetCollation(t).empty();
}

bool TryExtractConstStrChunkLocal(ClientContext *client_opt, const Expression &e, bool &is_null,
                                  std::string &out_val) {
    if (expr_lower_detail::TryExtractConstVarchar(e, is_null, out_val)) return true;
    if (client_opt == nullptr || !e.IsFoldable() || !e.IsScalar() || e.IsVolatile()) return false;
    Value v;
    if (!ExpressionExecutor::TryEvaluateScalar(*client_opt, e, v)) return false;
    if (v.IsNull()) {
        is_null = true;
        out_val.clear();
        return true;
    }
    if (v.type().id() != LogicalTypeId::VARCHAR) return false;
    is_null = false;
    out_val = StringValue::Get(v);
    return true;
}

bool TryExtractConstI64ChunkLocal(ClientContext *client_opt, const Expression &e, bool &is_null,
                                  int64_t &out_val) {
    if (expr_lower_detail::IsNullConstExpr(e)) {
        is_null = true;
        out_val = 0LL;
        return true;
    }
    is_null = false;
    if (expr_lower_detail::TryExtractConstInt64(e, out_val)) return true;
    if (client_opt == nullptr || !e.IsFoldable() || !e.IsScalar() || e.IsVolatile()) return false;
    Value v;
    if (!ExpressionExecutor::TryEvaluateScalar(*client_opt, e, v)) return false;
    if (v.IsNull()) {
        is_null = true;
        out_val = 0LL;
        return true;
    }
    if (!v.type().IsIntegral()) return false;
    try {
        out_val = v.DefaultCastAs(LogicalType::BIGINT).GetValue<int64_t>();
        return true;
    } catch (...) {
        return false;
    }
}

bool ResolveDirectStoreVarcharColLocal(const TcrDeviceTable &table, const Expression &expr,
                                       size_t &col_idx_out) {
    idx_t ci = 0;
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        if (!table.FindColumnByBinding(expr.Cast<BoundColumnRefExpression>().binding, ci)) {
            return false;
        }
    } else if (expr.GetExpressionClass() == ExpressionClass::BOUND_REF) {
        ci = expr.Cast<BoundReferenceExpression>().index;
    } else {
        return false;
    }
    if (ci >= table.columns.size()) return false;
    const TcrDeviceColumn &col = table.columns[ci];
    if (col.dtype != TQEX_TCR_VARCHAR || !col.IsDirectStoreRef()) return false;
    col_idx_out = static_cast<size_t>(ci);
    return true;
}

struct SingleOpSliceSpec {
    TqexFusedStringChainDesc desc;
    std::string arg0;
    std::string arg1;
    bool const_null;
    SingleOpSliceSpec() : const_null(false) { std::memset(&desc, 0, sizeof(desc)); }
    void Sync() {
        desc.arg0_bytes = arg0.empty() ? nullptr : reinterpret_cast<const uint8_t *>(arg0.data());
        desc.arg0_len = static_cast<uint32_t>(arg0.size());
        desc.arg1_bytes = arg1.empty() ? nullptr : reinterpret_cast<const uint8_t *>(arg1.data());
        desc.arg1_len = static_cast<uint32_t>(arg1.size());
    }
};

bool MatchSingleOpDirectSlice(ClientContext *client_opt, const BoundFunctionExpression &fn,
                              SingleOpSliceSpec &out) {
    out = SingleOpSliceSpec();
    if (fn.return_type.id() != LogicalTypeId::VARCHAR ||
        !HasBinaryVarcharCollationLocal(fn.return_type) || fn.children.empty() || !fn.children[0] ||
        fn.children[0]->return_type.id() != LogicalTypeId::VARCHAR ||
        !HasBinaryVarcharCollationLocal(fn.children[0]->return_type)) {
        return false;
    }
    const std::string lname = StringUtil::Lower(fn.function.name);
    if ((lname == "lower" || lname == "lcase" || lname == "upper" || lname == "ucase") &&
        fn.children.size() == 1u) {
        out.desc.chain_kind = (lname == "upper" || lname == "ucase") ? TQEX_STR_CHAIN_SLICE_UPPER
                                                                     : TQEX_STR_CHAIN_SLICE_LOWER;
        return true;
    }
    if ((lname == "trim" || lname == "btrim" || lname == "ltrim" || lname == "rtrim") &&
        (fn.children.size() == 1u || fn.children.size() == 2u)) {
        out.desc.trim_side_flags = (lname == "ltrim") ? 1u : ((lname == "rtrim") ? 2u : 3u);
        if (fn.children.size() == 1u) {
            out.desc.chain_kind = TQEX_STR_CHAIN_SLICE_TRIM_WS;
            return true;
        }
        if (fn.children[1] && fn.children[1]->return_type.id() == LogicalTypeId::VARCHAR &&
            HasBinaryVarcharCollationLocal(fn.children[1]->return_type)) {
            bool cn = false;
            if (TryExtractConstStrChunkLocal(client_opt, *fn.children[1], cn, out.arg0)) {
                out.const_null = cn;
                out.desc.chain_kind = TQEX_STR_CHAIN_SLICE_TRIM_CHARS;
                out.Sync();
                return true;
            }
        }
        return false;
    }
    if ((lname == "substring" || lname == "substr") &&
        (fn.children.size() == 2u || fn.children.size() == 3u) && fn.children[1]) {
        bool sn = false, ln = false;
        int64_t sp = 1LL, sl = -1LL;
        const bool ok_s = TryExtractConstI64ChunkLocal(client_opt, *fn.children[1], sn, sp);
        const bool ok_l = (fn.children.size() == 2u) ||
                          (fn.children[2] &&
                           TryExtractConstI64ChunkLocal(client_opt, *fn.children[2], ln, sl));
        if (ok_s && ok_l) {
            out.const_null = sn || ln;
            out.desc.chain_kind = TQEX_STR_CHAIN_SLICE_SUBSTR;
            out.desc.slice_mode = 0u;
            out.desc.start_pos = sp;
            out.desc.slice_len = (fn.children.size() == 2u) ? -1LL : (sl < 0LL ? 0LL : sl);
            return true;
        }
        return false;
    }
    if ((lname == "left" || lname == "right") && fn.children.size() == 2u && fn.children[1]) {
        bool nn = false;
        int64_t nv = 0LL;
        if (TryExtractConstI64ChunkLocal(client_opt, *fn.children[1], nn, nv)) {
            out.const_null = nn;
            out.desc.chain_kind = TQEX_STR_CHAIN_SLICE_SUBSTR;
            out.desc.slice_mode = (lname == "left") ? 1u : 2u;
            out.desc.slice_len = nv;
            return true;
        }
        return false;
    }
    if (lname == "replace" && fn.children.size() == 3u && fn.children[1] && fn.children[2] &&
        fn.children[1]->return_type.id() == LogicalTypeId::VARCHAR &&
        fn.children[2]->return_type.id() == LogicalTypeId::VARCHAR) {
        bool fn_null = false, tn_null = false;
        if (TryExtractConstStrChunkLocal(client_opt, *fn.children[1], fn_null, out.arg0) &&
            TryExtractConstStrChunkLocal(client_opt, *fn.children[2], tn_null, out.arg1)) {
            out.const_null = fn_null || tn_null;
            out.desc.chain_kind = TQEX_STR_CHAIN_SLICE_REPLACE;
            out.Sync();
            return true;
        }
        return false;
    }
    if (lname == "split_part" && fn.children.size() == 3u && fn.children[1] && fn.children[2] &&
        fn.children[1]->return_type.id() == LogicalTypeId::VARCHAR) {
        bool dn = false, in = false;
        int64_t iv = 0LL;
        if (TryExtractConstStrChunkLocal(client_opt, *fn.children[1], dn, out.arg0) &&
            TryExtractConstI64ChunkLocal(client_opt, *fn.children[2], in, iv) &&
            (dn || in || iv != 0LL)) {
            out.const_null = dn || in;
            out.desc.chain_kind = TQEX_STR_CHAIN_SLICE_SPLIT_PART;
            out.desc.start_pos = iv;
            out.Sync();
            return true;
        }
        return false;
    }
    return false;
}

bool MatchRegexpReplaceDirectSlice(ClientContext *client_opt, const BoundFunctionExpression &fn,
                                   std::string &pat, std::string &rew, std::string &opts,
                                   bool &null_res) {
    if (!StringUtil::CIEquals(fn.function.name, "regexp_replace") ||
        (fn.children.size() != 3u && fn.children.size() != 4u) ||
        fn.return_type.id() != LogicalTypeId::VARCHAR ||
        !HasBinaryVarcharCollationLocal(fn.return_type)) {
        return false;
    }
    opts.clear();
    null_res = false;
    for (size_t i = 0u; i < fn.children.size(); ++i) {
        if (!fn.children[i] || fn.children[i]->return_type.id() != LogicalTypeId::VARCHAR ||
            !HasBinaryVarcharCollationLocal(fn.children[i]->return_type)) {
            return false;
        }
        if (i == 0u) continue;
        bool is_n = false;
        std::string &val = (i == 1u) ? pat : ((i == 2u) ? rew : opts);
        if (!TryExtractConstStrChunkLocal(client_opt, *fn.children[i], is_n, val)) return false;
        null_res = null_res || is_n;
    }
    if (null_res) return true;
    std::string fail_reason;
    return ValidateGeneralRegexpReplace(pat, rew, opts, fail_reason);
}

bool CanDirectSliceExprLocal(const TcrDeviceTable &base_table, const Expression &expr) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) return false;
    const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
    size_t col_idx = 0u;
    if (CanEvalFusedStringChainOnStoreRef(base_table, fn, col_idx)) return true;
    if (GetStringFusedChainV1Fn() != nullptr) {
        SingleOpSliceSpec sp;
        if (MatchSingleOpDirectSlice(nullptr, fn, sp) &&
            ResolveDirectStoreVarcharColLocal(base_table, *fn.children[0], col_idx)) {
            return true;
        }
    }
    if (GetStringRegexpReplaceV1Fn() != nullptr && !fn.children.empty() && fn.children[0]) {
        std::string pat, rew, opts;
        bool null_res = false;
        if (MatchRegexpReplaceDirectSlice(nullptr, fn, pat, rew, opts, null_res) &&
            ResolveDirectStoreVarcharColLocal(base_table, *fn.children[0], col_idx)) {
            return true;
        }
    }
    return false;
}

bool TryEvalDirectSliceExprLocal(TcrExecRuntimeState &state, const TcrDeviceTable &base_table,
                                 const Expression &expr, uint64_t row_offset, uint64_t row_count,
                                 TcrDeviceColumn &out_col) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) return false;
    const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
    if (TryEvalFusedStringChainSliceOnGpu(state, base_table, fn, row_offset, row_count, out_col)) {
        return true;
    }
    size_t col_idx = 0u;
    SingleOpSliceSpec sp;
    if (GetStringFusedChainV1Fn() != nullptr &&
        MatchSingleOpDirectSlice(&state.exec_ctx.client, fn, sp) &&
        ResolveDirectStoreVarcharColLocal(base_table, *fn.children[0], col_idx)) {
        if (sp.const_null) {
            out_col = MakeAllNullColumnOnGpu(fn.return_type, row_count, state.device_id);
            return true;
        }
        sp.desc.slice_row_offset = row_offset;
        sp.desc.slice_row_count = row_count;
        return TryRunFusedChainDescOnGpu(state, base_table.columns[col_idx], sp.desc, fn.return_type,
                                         TQEX_TCR_VARCHAR, "str.slice_stream", out_col);
    }
    std::string pat, rew, opts;
    bool null_res = false;
    if (GetStringRegexpReplaceV1Fn() != nullptr && !fn.children.empty() && fn.children[0] &&
        MatchRegexpReplaceDirectSlice(&state.exec_ctx.client, fn, pat, rew, opts, null_res) &&
        ResolveDirectStoreVarcharColLocal(base_table, *fn.children[0], col_idx)) {
        if (null_res) {
            out_col = MakeAllNullColumnOnGpu(fn.return_type, row_count, state.device_id);
            return true;
        }
        return TryRunGeneralRegexpReplaceSliceOnGpu(state, base_table.columns[col_idx], pat, rew,
                                                    opts, row_offset, row_count, fn.return_type,
                                                    out_col);
    }
    return false;
}

// Evaluates bottom projection `bottom_proj` directly over contiguous rows [pos, pos + want) of
// `base_table`: direct-slice StoreRef VARCHAR transforms stream straight from compressed StoreRef
// (ZERO GatherTcrColumn raw unpack!), while any remaining columns are gathered once.
bool EvalBottomProjDirectSliceChunk(TcrExecRuntimeState &state, const TcrDeviceTable &base_table,
                                    const TcrExecNode &bottom_proj,
                                    const std::vector<uint8_t> &direct_expr_mask,
                                    const std::vector<uint8_t> &fallback_used_cols,
                                    bool any_non_direct, uint64_t pos, uint64_t &want_inout,
                                    TcrDeviceTable &proj_out) {
    TcrDeviceTable slice_tbl;
    if (any_non_direct) {
        slice_tbl = SliceChunkTableOnGpu(base_table, fallback_used_cols, nullptr, pos, want_inout,
                                         state.device_id);
    }
    const uint64_t cur_n = want_inout;
    proj_out = TcrDeviceTable();
    proj_out.row_count = cur_n;
    proj_out.device_id = state.device_id;
    proj_out.bindings = bottom_proj.output_bindings;
    proj_out.columns.reserve(bottom_proj.expressions.size());
    for (size_t i = 0u; i < bottom_proj.expressions.size(); ++i) {
        const Expression &e = *bottom_proj.expressions[i];
        if (i < direct_expr_mask.size() && direct_expr_mask[i] != 0u) {
            TcrDeviceColumn col;
            if (TryEvalDirectSliceExprLocal(state, base_table, e, pos, cur_n, col)) {
                proj_out.columns.push_back(std::move(col));
                continue;
            }
            // Rare fallback (e.g. invalid UTF-8 on case op): gather ONLY this expr's columns.
            std::vector<uint8_t> one_used(base_table.columns.size(), 0u);
            CollectUsedColsInExpr(base_table, e, one_used);
            uint64_t tmp_n = cur_n;
            TcrDeviceTable one_slice =
                SliceChunkTableOnGpu(base_table, one_used, nullptr, pos, tmp_n, state.device_id);
            if (tmp_n != cur_n) return false;
            proj_out.columns.push_back(
                EvaluateExprOnGpu(state, one_slice, e, ExprLoweringSite::PROJECTION));
        } else {
            proj_out.columns.push_back(
                EvaluateExprOnGpu(state, slice_tbl, e, ExprLoweringSite::PROJECTION));
        }
    }
    return true;
}

uint64_t TableVarcharBytes(const TcrDeviceTable &tbl) {
    uint64_t total = 0ULL;
    for (size_t c = 0u; c < tbl.columns.size(); ++c) {
        if (tbl.columns[c].dtype == TQEX_TCR_VARCHAR && tbl.columns[c].IsFlat()) {
            total += tbl.columns[c].byte_count;
        }
    }
    return total;
}

bool EvalChunkedFixedExprCore(TcrExecRuntimeState &state, const TcrDeviceTable &input,
                              const Expression &expr, ExprLoweringSite site,
                              TcrDeviceColumn &out_col) {
    if (expr.return_type.id() == LogicalTypeId::VARCHAR) {
        return false;
    }
    TqexTcrDType out_dt = TQEX_TCR_I64;
    if (!TryMapLogicalTypeToBridgeDType(expr.return_type, out_dt)) {
        return false;
    }

    std::vector<uint8_t> used_cols(input.columns.size(), 0u);
    CollectUsedColsInExpr(input, expr, used_cols);
    bool any_used = false;
    for (size_t c = 0u; c < used_cols.size(); ++c) {
        if (used_cols[c] != 0u) {
            any_used = true;
            break;
        }
    }
    if (!any_used) {
        return false;
    }

    const bool direct_expr_slice = CanDirectSliceExprLocal(input, expr);
    std::vector<TcrDeviceTable> chunk_outputs;
    uint64_t pos = 0ULL;
    uint64_t adaptive_chunk = std::min<uint64_t>(kDefaultChunkRows, input.row_count);
    while (pos < input.row_count) {
        CheckQueryCancelled(state.exec_ctx.client);
        uint64_t want = std::min<uint64_t>(adaptive_chunk, input.row_count - pos);
        while (true) {
            try {
                TcrDeviceColumn chunk_col;
                if (!direct_expr_slice ||
                    !TryEvalDirectSliceExprLocal(state, input, expr, pos, want, chunk_col)) {
                    TcrDeviceTable chunk_in =
                        SliceChunkTableOnGpu(input, used_cols, nullptr, pos, want, state.device_id);
                    chunk_col = EvaluateExprOnGpu(state, chunk_in, expr, site);
                }
                TcrDeviceTable one_col;
                one_col.row_count = chunk_col.row_count;
                one_col.device_id = state.device_id;
                one_col.bindings.push_back(ColumnBinding(0, 0));
                one_col.columns.push_back(std::move(chunk_col));
                chunk_outputs.push_back(std::move(one_col));
                pos += want;
                adaptive_chunk = std::min<uint64_t>(adaptive_chunk, want);
                break;
            } catch (const TcrFlatVarcharOverflowException &) {
                if (want <= kMinChunkRows) {
                    throw;
                }
                want = std::max<uint64_t>(kMinChunkRows, want / 2ULL);
                adaptive_chunk = want;
            }
        }
    }

    vector<LogicalType> out_types;
    out_types.push_back(expr.return_type);
    vector<ColumnBinding> out_bindings;
    out_bindings.push_back(ColumnBinding(0, 0));
    TcrDeviceTable merged = ConcatTcrTablesOnGpu(state, chunk_outputs, out_types, out_bindings);
    if (merged.columns.size() != 1u) {
        return false;
    }
    out_col = std::move(merged.columns[0]);
    return true;
}

enum ChunkAggDecompKind {
    CHUNK_AGG_COUNT_LIKE = 0,
    CHUNK_AGG_SUM = 1,
    CHUNK_AGG_MIN = 2,
    CHUNK_AGG_MAX = 3,
    CHUNK_AGG_AVG = 4,
};

struct ChunkAggSpecInfo {
    ChunkAggDecompKind kind;
    LogicalType final_type;
    size_t partial_col_a;
    size_t partial_col_b; // Only used for CHUNK_AGG_AVG (count column)
    ChunkAggSpecInfo()
        : kind(CHUNK_AGG_COUNT_LIKE),
          final_type(LogicalType::BIGINT),
          partial_col_a(0u),
          partial_col_b(0u) {}
};

bool AnalyzeDecomposableAggs(const TcrExecNode &agg_node,
                             std::vector<ChunkAggSpecInfo> &infos_out) {
    infos_out.clear();
    if (agg_node.has_grouping_sets || agg_node.has_extended_aggs) {
        return false;
    }
    infos_out.reserve(agg_node.expressions.size());
    for (size_t a = 0u; a < agg_node.expressions.size(); ++a) {
        if (!agg_node.expressions[a] ||
            agg_node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
            return false;
        }
        const BoundAggregateExpression &agg =
            agg_node.expressions[a]->Cast<BoundAggregateExpression>();
        if (agg.IsDistinct() || (agg.order_bys && !agg.order_bys->orders.empty())) {
            return false;
        }
        const std::string lname = StringUtil::Lower(agg.function.name);
        ChunkAggSpecInfo info;
        info.final_type = agg.return_type;
        if (lname == "count_star" || lname == "count") {
            info.kind = CHUNK_AGG_COUNT_LIKE;
        } else if (lname == "sum" || lname == "sum_no_overflow") {
            info.kind = CHUNK_AGG_SUM;
        } else if (lname == "min") {
            info.kind = CHUNK_AGG_MIN;
        } else if (lname == "max") {
            info.kind = CHUNK_AGG_MAX;
        } else if (lname == "avg") {
            if (agg.children.size() != 1u || !agg.children[0]) {
                return false;
            }
            info.kind = CHUNK_AGG_AVG;
        } else {
            return false;
        }
        infos_out.push_back(info);
    }
    return true;
}

TcrDeviceColumn ComputeSafeAvgDivisionOnGpu(TcrExecRuntimeState &state,
                                            const TcrDeviceColumn &sum_f64,
                                            const TcrDeviceColumn &cnt_i64_or_i128) {
    TcrDeviceColumn cnt_f64 = CastColumnOnGpu(state, cnt_i64_or_i128, LogicalType::DOUBLE);
    TqexExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.num_instructions = 7u;
    prog.output_reg = 6u;
    prog.output_dtype = TQEX_TCR_F64;
    prog.num_inputs = 2u;
    prog.max_live_regs = 7u;

    auto set_ins = [&](uint32_t idx, uint8_t op, uint8_t dst, uint8_t s0, uint8_t s1, uint8_t s2,
                       uint8_t rtype) {
        TqexExprInstr &ins = prog.instructions[idx];
        std::memset(&ins, 0, sizeof(ins));
        ins.opcode = op;
        ins.dst_reg = dst;
        ins.src0_reg = s0;
        ins.src1_reg = s1;
        ins.src2_reg = s2;
        ins.result_type = rtype;
    };

    // r0 = sum_f64 (col 0), r1 = cnt_f64 (col 1)
    set_ins(0u, TQEX_EOP_COLUMN, 0u, 0u, 0u, 0u, TQEX_TCR_F64);
    set_ins(1u, TQEX_EOP_COLUMN, 1u, 1u, 0u, 0u, TQEX_TCR_F64);
    // r2 = 0.0, r3 = 1.0 (bit-cast f64 into imm_i64)
    const double d_zero = 0.0;
    const double d_one = 1.0;
    set_ins(2u, TQEX_EOP_CONSTANT, 2u, 0u, 0u, 0u, TQEX_TCR_F64);
    std::memcpy(&prog.instructions[2].imm_i64, &d_zero, sizeof(d_zero));
    set_ins(3u, TQEX_EOP_CONSTANT, 3u, 0u, 0u, 0u, TQEX_TCR_F64);
    std::memcpy(&prog.instructions[3].imm_i64, &d_one, sizeof(d_one));
    // r4 = (r1 > 0.0)
    set_ins(4u, TQEX_EOP_GREATER_THAN, 4u, 1u, 2u, 0u, TQEX_TCR_BOOL);
    // r5 = CASE WHEN r4 THEN r1 ELSE 1.0 END
    set_ins(5u, TQEX_EOP_CASE_WHEN, 5u, 4u, 1u, 3u, TQEX_TCR_F64);
    // r6 = r0 / r5 (NULL when r0 is NULL, exact sum/cnt when cnt > 0)
    set_ins(6u, TQEX_EOP_DIVIDE, 6u, 0u, 5u, 0u, TQEX_TCR_F64);

    std::vector<const TcrDeviceColumn *> ins;
    ins.push_back(&sum_f64);
    ins.push_back(&cnt_f64);
    return RunCompiledProgramOnGpu(state, prog, ins, LogicalType::DOUBLE);
}

void ExtractActiveIdsOnce(TcrExecRuntimeState &state, const TcrDeviceTable &base_table,
                          TcrDeviceBuffer &owned_ids_out, const int32_t *&ids_ptr_out,
                          uint64_t &active_rows_out) {
    ids_ptr_out = nullptr;
    if (!base_table.has_filter_bitmask) {
        active_rows_out = base_table.row_count;
        return;
    }
    if (base_table.has_filter_surviving_count && base_table.filter_surviving_count == 0ULL) {
        active_rows_out = 0ULL;
        return;
    }
    const bool reuse_cached =
        base_table.device_id == state.device_id && base_table.has_filter_surviving_count &&
        !base_table.filter_surviving_row_ids.Empty() &&
        base_table.filter_surviving_count <= base_table.row_count &&
        base_table.filter_surviving_count * sizeof(uint32_t) <=
            base_table.filter_surviving_row_ids.SizeBytes();
    if (reuse_cached) {
        ids_ptr_out = base_table.filter_surviving_row_ids.As<int32_t>();
        active_rows_out = base_table.filter_surviving_count;
        return;
    }
    const TcrPrimitivesApiTable &papi = GetTcrPrimitivesApi();
    const uint64_t cap =
        (base_table.has_filter_surviving_count &&
         base_table.filter_surviving_count <= base_table.row_count)
            ? std::max<uint64_t>(1ULL, base_table.filter_surviving_count)
            : std::max<uint64_t>(1ULL, base_table.row_count);
    owned_ids_out.Allocate(cap * sizeof(uint32_t), state.device_id);
    uint64_t surv = 0ULL;
    CheckTcrStatus(papi.select_nonzero(nullptr, base_table.filter_bitmask.As<uint64_t>(),
                                       base_table.row_count, owned_ids_out.As<uint32_t>(), &surv,
                                       state.device_id),
                   "ChunkedVarcharOps:select_nonzero");
    state.RecordKernelLaunch(1ULL);
    ids_ptr_out = owned_ids_out.As<int32_t>();
    active_rows_out = surv;
}

} // namespace

bool ExprHasComputedVarcharTransform(const Expression &expr, bool require_non_shrinking_or_nested) {
    bool any_xform = false;
    bool needs_proactive = false;
    (void)AnalyzeVarcharTransformShape(expr, any_xform, needs_proactive);
    return require_non_shrinking_or_nested ? needs_proactive : any_xform;
}

bool TryEvalChunkedFixedExprOnGpu(TcrExecRuntimeState &state, const TcrDeviceTable &input,
                                  const Expression &expr, ExprLoweringSite site,
                                  TcrDeviceColumn &out_col) {
    if (input.row_count <= kProactiveChunkThreshold ||
        expr.return_type.id() == LogicalTypeId::VARCHAR) {
        return false;
    }
    if (!ExprRefsAnyVarcharStoreRef(input, expr)) {
        return false;
    }
    bool any_xform = false;
    bool needs_proactive = false;
    (void)AnalyzeVarcharTransformShape(expr, any_xform, needs_proactive, &input);
    if (!needs_proactive) {
        return false;
    }
    return EvalChunkedFixedExprCore(state, input, expr, site, out_col);
}

bool TryEvalChunkedFixedExprOnGpuFallback(TcrExecRuntimeState &state, const TcrDeviceTable &input,
                                          const Expression &expr, ExprLoweringSite site,
                                          TcrDeviceColumn &out_col) {
    if (input.row_count <= kMinChunkRows || expr.return_type.id() == LogicalTypeId::VARCHAR) {
        return false;
    }
    return EvalChunkedFixedExprCore(state, input, expr, site, out_col);
}

bool IsAggregateEligibleForChunkedVarchar(const TcrExecNode &agg_node,
                                          const std::vector<const TcrExecNode *> &proj_chain,
                                          bool require_non_shrinking_or_nested) {
    std::vector<ChunkAggSpecInfo> infos;
    if (!AnalyzeDecomposableAggs(agg_node, infos)) {
        return false;
    }
    bool found_xform = false;
    for (size_t p = 0u; !found_xform && p < proj_chain.size(); ++p) {
        if (!proj_chain[p]) {
            continue;
        }
        for (size_t i = 0u; i < proj_chain[p]->expressions.size(); ++i) {
            if (proj_chain[p]->expressions[i] &&
                ExprHasComputedVarcharTransform(*proj_chain[p]->expressions[i],
                                                require_non_shrinking_or_nested)) {
                found_xform = true;
                break;
            }
        }
    }
    for (size_t k = 0u; !found_xform && k < agg_node.groups.size(); ++k) {
        if (agg_node.groups[k] &&
            ExprHasComputedVarcharTransform(*agg_node.groups[k], require_non_shrinking_or_nested)) {
            found_xform = true;
        }
    }
    for (size_t a = 0u; !found_xform && a < agg_node.expressions.size(); ++a) {
        if (agg_node.expressions[a] &&
            ExprHasComputedVarcharTransform(*agg_node.expressions[a],
                                            require_non_shrinking_or_nested)) {
            found_xform = true;
        }
    }
    return found_xform;
}

bool TryExecuteChunkedVarcharAggregateOnBase(TcrExecRuntimeState &state,
                                             const TcrExecNode &agg_node,
                                             const std::vector<const TcrExecNode *> &proj_chain,
                                             const TcrDeviceTable &base_table,
                                             TcrDeviceTable &out_table) {
    std::vector<ChunkAggSpecInfo> infos;
    if (!AnalyzeDecomposableAggs(agg_node, infos)) {
        return false;
    }

    const size_t num_keys = agg_node.groups.size();
    const size_t num_aggs = agg_node.expressions.size();

    // Collect base_table columns referenced by the bottom-most projection (or directly by agg_node).
    std::vector<uint8_t> used_cols(base_table.columns.size(), 0u);
    if (!proj_chain.empty()) {
        const TcrExecNode *bottom_proj = proj_chain.back();
        for (size_t i = 0u; i < bottom_proj->expressions.size(); ++i) {
            if (bottom_proj->expressions[i]) {
                CollectUsedColsInExpr(base_table, *bottom_proj->expressions[i], used_cols);
            }
        }
    } else {
        for (size_t k = 0u; k < num_keys; ++k) {
            if (agg_node.groups[k]) {
                CollectUsedColsInExpr(base_table, *agg_node.groups[k], used_cols);
            }
        }
        for (size_t a = 0u; a < num_aggs; ++a) {
            if (agg_node.expressions[a]) {
                CollectUsedColsInExpr(base_table, *agg_node.expressions[a], used_cols);
            }
        }
    }

    // Build synthetic partial_agg_node and merge_agg_node.
    TcrExecNode partial_node;
    partial_node.kind = TcrExecNodeKind::AGGREGATE;
    partial_node.groups.reserve(num_keys);
    for (size_t k = 0u; k < num_keys; ++k) {
        partial_node.groups.push_back(agg_node.groups[k]->Copy());
        partial_node.output_types.push_back(agg_node.output_types[k]);
        partial_node.output_bindings.push_back(ColumnBinding(0, k));
    }

    TcrExecNode merge_node;
    merge_node.kind = TcrExecNodeKind::AGGREGATE;
    merge_node.groups.reserve(num_keys);
    for (size_t k = 0u; k < num_keys; ++k) {
        merge_node.groups.push_back(
            make_uniq<BoundReferenceExpression>(agg_node.output_types[k], k));
        merge_node.output_types.push_back(agg_node.output_types[k]);
        merge_node.output_bindings.push_back(ColumnBinding(0, k));
    }

    size_t next_pcol = num_keys;
    std::vector<uint8_t> merge_cast_to_bigint;
    for (size_t a = 0u; a < num_aggs; ++a) {
        const BoundAggregateExpression &orig =
            agg_node.expressions[a]->Cast<BoundAggregateExpression>();
        ChunkAggSpecInfo &info = infos[a];
        if (info.kind == CHUNK_AGG_AVG) {
            // Partial col A: SUM(CAST(child AS DOUBLE)) -> DOUBLE
            unique_ptr<Expression> psum_u = orig.Copy();
            BoundAggregateExpression &psum = psum_u->Cast<BoundAggregateExpression>();
            psum.function.name = "sum";
            psum.return_type = LogicalType::DOUBLE;
            if (psum.children[0]->return_type.id() != LogicalTypeId::DOUBLE) {
                psum.children[0] = BoundCastExpression::AddCastToType(
                    state.exec_ctx.client, std::move(psum.children[0]), LogicalType::DOUBLE);
            }
            info.partial_col_a = next_pcol++;
            partial_node.expressions.push_back(std::move(psum_u));
            partial_node.output_types.push_back(LogicalType::DOUBLE);
            partial_node.output_bindings.push_back(ColumnBinding(0, info.partial_col_a));

            // Partial col B: COUNT(child) -> BIGINT
            unique_ptr<Expression> pcnt_u = orig.Copy();
            BoundAggregateExpression &pcnt = pcnt_u->Cast<BoundAggregateExpression>();
            pcnt.function.name = "count";
            pcnt.return_type = LogicalType::BIGINT;
            info.partial_col_b = next_pcol++;
            partial_node.expressions.push_back(std::move(pcnt_u));
            partial_node.output_types.push_back(LogicalType::BIGINT);
            partial_node.output_bindings.push_back(ColumnBinding(0, info.partial_col_b));

            // Merge col A: SUM(partial_sum) -> DOUBLE
            unique_ptr<Expression> msum_u = orig.Copy();
            BoundAggregateExpression &msum = msum_u->Cast<BoundAggregateExpression>();
            msum.function.name = "sum";
            msum.return_type = LogicalType::DOUBLE;
            msum.filter.reset();
            msum.children.clear();
            msum.children.push_back(
                make_uniq<BoundReferenceExpression>(LogicalType::DOUBLE, info.partial_col_a));
            merge_node.expressions.push_back(std::move(msum_u));
            merge_node.output_types.push_back(LogicalType::DOUBLE);
            merge_node.output_bindings.push_back(ColumnBinding(0, info.partial_col_a));
            merge_cast_to_bigint.push_back(0u);

            // Merge col B: SUM(partial_cnt) -> HUGEINT (cast back to BIGINT after merge)
            unique_ptr<Expression> mcnt_u = orig.Copy();
            BoundAggregateExpression &mcnt = mcnt_u->Cast<BoundAggregateExpression>();
            mcnt.function.name = "sum";
            mcnt.return_type = LogicalType::HUGEINT;
            mcnt.filter.reset();
            mcnt.children.clear();
            mcnt.children.push_back(
                make_uniq<BoundReferenceExpression>(LogicalType::BIGINT, info.partial_col_b));
            merge_node.expressions.push_back(std::move(mcnt_u));
            merge_node.output_types.push_back(LogicalType::HUGEINT);
            merge_node.output_bindings.push_back(ColumnBinding(0, info.partial_col_b));
            merge_cast_to_bigint.push_back(1u);
        } else {
            info.partial_col_a = next_pcol++;
            partial_node.expressions.push_back(orig.Copy());
            partial_node.output_types.push_back(orig.return_type);
            partial_node.output_bindings.push_back(ColumnBinding(0, info.partial_col_a));

            unique_ptr<Expression> m_u = orig.Copy();
            BoundAggregateExpression &m = m_u->Cast<BoundAggregateExpression>();
            m.filter.reset();
            m.children.clear();
            m.children.push_back(
                make_uniq<BoundReferenceExpression>(orig.return_type, info.partial_col_a));
            if (info.kind == CHUNK_AGG_COUNT_LIKE) {
                m.function.name = "sum";
                m.return_type = LogicalType::HUGEINT;
                merge_node.output_types.push_back(LogicalType::HUGEINT);
                merge_cast_to_bigint.push_back(1u);
            } else if (info.kind == CHUNK_AGG_SUM) {
                m.function.name = "sum";
                m.return_type = orig.return_type;
                merge_node.output_types.push_back(orig.return_type);
                merge_cast_to_bigint.push_back(0u);
            } else if (info.kind == CHUNK_AGG_MIN) {
                m.function.name = "min";
                m.return_type = orig.return_type;
                merge_node.output_types.push_back(orig.return_type);
                merge_cast_to_bigint.push_back(0u);
            } else {
                m.function.name = "max";
                m.return_type = orig.return_type;
                merge_node.output_types.push_back(orig.return_type);
                merge_cast_to_bigint.push_back(0u);
            }
            merge_node.expressions.push_back(std::move(m_u));
            merge_node.output_bindings.push_back(ColumnBinding(0, info.partial_col_a));
        }
    }

    auto normalize_merged_partial = [&](TcrDeviceTable &merged) {
        for (size_t i = 0u; i < merge_cast_to_bigint.size(); ++i) {
            if (merge_cast_to_bigint[i] != 0u) {
                const size_t col_i = num_keys + i;
                merged.columns[col_i] =
                    CastColumnOnGpu(state, merged.columns[col_i], LogicalType::BIGINT);
            }
        }
        merged.bindings = partial_node.output_bindings;
    };

    TcrDeviceBuffer owned_active_ids;
    const int32_t *d_active_ids = nullptr;
    uint64_t active_rows = 0ULL;
    ExtractActiveIdsOnce(state, base_table, owned_active_ids, d_active_ids, active_rows);

    // Handle 0 active rows cleanly (grouped -> 0 rows; ungrouped -> 1 row of SQL empty defaults).
    if (active_rows == 0ULL) {
        if (num_keys > 0u) {
            out_table = MakeEmptyTableFromSchemaLocal(agg_node.output_types,
                                                      agg_node.output_bindings, state.device_id);
            return true;
        }
        TcrDeviceTable empty_in;
        empty_in.row_count = 0ULL;
        empty_in.device_id = state.device_id;
        empty_in.bindings = base_table.bindings;
        empty_in.columns.reserve(base_table.columns.size());
        for (size_t c = 0u; c < base_table.columns.size(); ++c) {
            empty_in.columns.push_back(AllocateDeviceColumn(
                base_table.columns[c].logical_type, base_table.columns[c].dtype, 0ULL, 0ULL, true,
                state.device_id));
        }
        for (size_t p = proj_chain.size(); p > 0u; --p) {
            empty_in = ExecuteProjectionNodeWithInput(state, *proj_chain[p - 1u],
                                                      std::move(empty_in));
        }
        out_table = ExecuteAggregateNodeOnTable(state, agg_node, std::move(empty_in));
        return true;
    }

    // Identify bottom-projection expressions that can stream directly from compressed StoreRef
    // when rows are contiguous (`d_active_ids == nullptr`), eliminating GatherTcrColumn raw unpack.
    bool use_direct_bottom_proj = false;
    bool any_non_direct_bottom = false;
    std::vector<uint8_t> direct_bottom_mask;
    std::vector<uint8_t> non_direct_used_cols(base_table.columns.size(), 0u);
    if (d_active_ids == nullptr && !proj_chain.empty() && proj_chain.back() != nullptr &&
        state.forced_variant.empty()) {
        const TcrExecNode &bp = *proj_chain.back();
        direct_bottom_mask.assign(bp.expressions.size(), 0u);
        for (size_t i = 0u; i < bp.expressions.size(); ++i) {
            if (bp.expressions[i] && CanDirectSliceExprLocal(base_table, *bp.expressions[i])) {
                direct_bottom_mask[i] = 1u;
                use_direct_bottom_proj = true;
            } else {
                any_non_direct_bottom = true;
                if (bp.expressions[i]) {
                    CollectUsedColsInExpr(base_table, *bp.expressions[i], non_direct_used_cols);
                }
            }
        }
    }

    std::vector<TcrDeviceTable> partials;
    uint64_t partials_vbytes = 0ULL;
    uint64_t pos = 0ULL;
    uint64_t adaptive_chunk = std::min<uint64_t>(kDefaultChunkRows, active_rows);

    while (pos < active_rows) {
        CheckQueryCancelled(state.exec_ctx.client);
        uint64_t want = std::min<uint64_t>(adaptive_chunk, active_rows - pos);
        while (true) {
            try {
                TcrDeviceTable chunk;
                size_t start_proj = proj_chain.size();
                if (use_direct_bottom_proj &&
                    EvalBottomProjDirectSliceChunk(state, base_table, *proj_chain.back(),
                                                   direct_bottom_mask, non_direct_used_cols,
                                                   any_non_direct_bottom, pos, want, chunk)) {
                    start_proj = proj_chain.size() - 1u;
                } else {
                    chunk = SliceChunkTableOnGpu(base_table, used_cols, d_active_ids, pos, want,
                                                 state.device_id);
                }
                for (size_t p = start_proj; p > 0u; --p) {
                    chunk = ExecuteProjectionNodeWithInput(state, *proj_chain[p - 1u],
                                                           std::move(chunk));
                }
                TcrDeviceTable p_tbl =
                    ExecuteAggregateNodeOnTable(state, partial_node, std::move(chunk));
                if (p_tbl.row_count > 0ULL) {
                    partials_vbytes += TableVarcharBytes(p_tbl);
                    partials.push_back(std::move(p_tbl));
                }
                pos += want;
                adaptive_chunk = std::min<uint64_t>(adaptive_chunk, want);
                break;
            } catch (const TcrFlatVarcharOverflowException &) {
                if (want <= kMinChunkRows) {
                    throw;
                }
                want = std::max<uint64_t>(kMinChunkRows, want / 2ULL);
                adaptive_chunk = want;
            }
        }

        // Rolling compaction keeps accumulated partial VARCHAR bytes bounded below 512 MiB.
        if (num_keys > 0u && partials.size() >= 4u &&
            (partials_vbytes >= kRollingMergeVarcharBytes || partials.size() >= 16u)) {
            TcrDeviceTable cat = ConcatTcrTablesOnGpu(
                state, partials, partial_node.output_types, partial_node.output_bindings);
            partials.clear();
            TcrDeviceTable compacted =
                ExecuteAggregateNodeOnTable(state, merge_node, std::move(cat));
            normalize_merged_partial(compacted);
            partials_vbytes = TableVarcharBytes(compacted);
            partials.push_back(std::move(compacted));
        }
    }

    if (partials.empty()) {
        out_table = MakeEmptyTableFromSchemaLocal(agg_node.output_types, agg_node.output_bindings,
                                                  state.device_id);
        return true;
    }

    TcrDeviceTable merged;
    if (partials.size() == 1u) {
        merged = std::move(partials[0]);
    } else {
        TcrDeviceTable cat = ConcatTcrTablesOnGpu(
            state, partials, partial_node.output_types, partial_node.output_bindings);
        partials.clear();
        merged = ExecuteAggregateNodeOnTable(state, merge_node, std::move(cat));
        normalize_merged_partial(merged);
    }

    // Assemble final schema matching `agg_node` (recombining decomposed AVG columns if any).
    TcrDeviceTable final_tbl;
    final_tbl.row_count = merged.row_count;
    final_tbl.device_id = state.device_id;
    final_tbl.bindings = agg_node.output_bindings;
    final_tbl.columns.reserve(num_keys + num_aggs);
    for (size_t k = 0u; k < num_keys; ++k) {
        final_tbl.columns.push_back(std::move(merged.columns[k]));
    }
    for (size_t a = 0u; a < num_aggs; ++a) {
        const ChunkAggSpecInfo &info = infos[a];
        if (info.kind == CHUNK_AGG_AVG) {
            TcrDeviceColumn avg_col = ComputeSafeAvgDivisionOnGpu(
                state, merged.columns[info.partial_col_a], merged.columns[info.partial_col_b]);
            if (avg_col.logical_type != info.final_type) {
                avg_col = CastColumnOnGpu(state, avg_col, info.final_type);
            }
            final_tbl.columns.push_back(std::move(avg_col));
        } else {
            TcrDeviceColumn col = std::move(merged.columns[info.partial_col_a]);
            if (col.logical_type != info.final_type) {
                col = CastColumnOnGpu(state, col, info.final_type);
            }
            final_tbl.columns.push_back(std::move(col));
        }
    }

    out_table = std::move(final_tbl);
    return true;
}

bool TryExecuteChunkedVarcharTopNOnBase(TcrExecRuntimeState &state, const TcrExecNode &topn_node,
                                        const std::vector<const TcrExecNode *> &proj_chain,
                                        const TcrDeviceTable &base_table,
                                        TcrDeviceTable &out_table) {
    if (topn_node.kind != TcrExecNodeKind::TOP_N || !topn_node.has_limit ||
        topn_node.limit_val < 0LL) {
        return false;
    }
    const uint64_t off =
        (topn_node.has_offset && topn_node.offset_val > 0LL)
            ? static_cast<uint64_t>(topn_node.offset_val)
            : 0ULL;
    const uint64_t lim = static_cast<uint64_t>(topn_node.limit_val);
    if (lim == 0ULL) {
        out_table = MakeEmptyTableFromSchemaLocal(topn_node.output_types,
                                                  topn_node.output_bindings, state.device_id);
        return true;
    }
    const uint64_t keep_per_chunk =
        (lim <= std::numeric_limits<uint64_t>::max() - off) ? (lim + off) : lim;
    if (keep_per_chunk > 65536ULL) {
        return false;
    }

    std::vector<uint8_t> used_cols(base_table.columns.size(), 0u);
    if (!proj_chain.empty()) {
        const TcrExecNode *bottom_proj = proj_chain.back();
        for (size_t i = 0u; i < bottom_proj->expressions.size(); ++i) {
            if (bottom_proj->expressions[i]) {
                CollectUsedColsInExpr(base_table, *bottom_proj->expressions[i], used_cols);
            }
        }
    } else {
        std::fill(used_cols.begin(), used_cols.end(), 1u);
    }

    TcrExecNode chunk_topn;
    chunk_topn.kind = TcrExecNodeKind::TOP_N;
    chunk_topn.has_limit = true;
    chunk_topn.limit_val = static_cast<int64_t>(keep_per_chunk);
    chunk_topn.has_offset = false;
    chunk_topn.offset_val = 0LL;
    chunk_topn.output_types = topn_node.output_types;
    chunk_topn.output_bindings = topn_node.output_bindings;
    chunk_topn.orders.reserve(topn_node.orders.size());
    for (size_t i = 0u; i < topn_node.orders.size(); ++i) {
        TcrExecOrderSpec os;
        os.type = topn_node.orders[i].type;
        os.null_order = topn_node.orders[i].null_order;
        os.expression =
            topn_node.orders[i].expression ? topn_node.orders[i].expression->Copy() : nullptr;
        chunk_topn.orders.push_back(std::move(os));
    }

    TcrDeviceBuffer owned_active_ids;
    const int32_t *d_active_ids = nullptr;
    uint64_t active_rows = 0ULL;
    ExtractActiveIdsOnce(state, base_table, owned_active_ids, d_active_ids, active_rows);
    if (active_rows == 0ULL) {
        out_table = MakeEmptyTableFromSchemaLocal(topn_node.output_types,
                                                  topn_node.output_bindings, state.device_id);
        return true;
    }

    bool use_direct_bottom_proj = false;
    bool any_non_direct_bottom = false;
    std::vector<uint8_t> direct_bottom_mask;
    std::vector<uint8_t> non_direct_used_cols(base_table.columns.size(), 0u);
    if (d_active_ids == nullptr && !proj_chain.empty() && proj_chain.back() != nullptr &&
        state.forced_variant.empty()) {
        const TcrExecNode &bp = *proj_chain.back();
        direct_bottom_mask.assign(bp.expressions.size(), 0u);
        for (size_t i = 0u; i < bp.expressions.size(); ++i) {
            if (bp.expressions[i] && CanDirectSliceExprLocal(base_table, *bp.expressions[i])) {
                direct_bottom_mask[i] = 1u;
                use_direct_bottom_proj = true;
            } else {
                any_non_direct_bottom = true;
                if (bp.expressions[i]) {
                    CollectUsedColsInExpr(base_table, *bp.expressions[i], non_direct_used_cols);
                }
            }
        }
    }

    std::vector<TcrDeviceTable> partials;
    uint64_t pos = 0ULL;
    uint64_t adaptive_chunk = std::min<uint64_t>(kDefaultChunkRows, active_rows);
    while (pos < active_rows) {
        CheckQueryCancelled(state.exec_ctx.client);
        uint64_t want = std::min<uint64_t>(adaptive_chunk, active_rows - pos);
        while (true) {
            try {
                TcrDeviceTable chunk;
                size_t start_proj = proj_chain.size();
                if (use_direct_bottom_proj &&
                    EvalBottomProjDirectSliceChunk(state, base_table, *proj_chain.back(),
                                                   direct_bottom_mask, non_direct_used_cols,
                                                   any_non_direct_bottom, pos, want, chunk)) {
                    start_proj = proj_chain.size() - 1u;
                } else {
                    chunk = SliceChunkTableOnGpu(base_table, used_cols, d_active_ids, pos, want,
                                                 state.device_id);
                }
                for (size_t p = start_proj; p > 0u; --p) {
                    chunk = ExecuteProjectionNodeWithInput(state, *proj_chain[p - 1u],
                                                           std::move(chunk));
                }
                TcrDeviceTable p_top =
                    ExecuteSortOrTopNNodeOnTable(state, chunk_topn, std::move(chunk));
                if (p_top.row_count > 0ULL) {
                    partials.push_back(std::move(p_top));
                }
                pos += want;
                adaptive_chunk = std::min<uint64_t>(adaptive_chunk, want);
                break;
            } catch (const TcrFlatVarcharOverflowException &) {
                if (want <= kMinChunkRows) {
                    throw;
                }
                want = std::max<uint64_t>(kMinChunkRows, want / 2ULL);
                adaptive_chunk = want;
            }
        }
    }

    if (partials.empty()) {
        out_table = MakeEmptyTableFromSchemaLocal(topn_node.output_types,
                                                  topn_node.output_bindings, state.device_id);
        return true;
    }
    TcrDeviceTable cat = ConcatTcrTablesOnGpu(state, partials, topn_node.output_types,
                                              topn_node.output_bindings);
    out_table = ExecuteSortOrTopNNodeOnTable(state, topn_node, std::move(cat));
    return true;
}

// ============================================================================
// Single-Pass E3 VM Helpers (Zero Constant-Column Allocation)
// ============================================================================

TcrDeviceColumn EvalFusedScaleDecimalF64OnGpu(TcrExecRuntimeState &state,
                                              const TcrDeviceColumn &src_f64, uint8_t scale) {
    if (scale == 0u || src_f64.row_count == 0ULL) return ShareTcrColumn(src_f64);
    const double divisor = std::pow(10.0, static_cast<double>(scale));
    TqexExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.num_instructions = 3u;
    prog.output_reg = 2u;
    prog.output_dtype = TQEX_TCR_F64;
    prog.num_inputs = 1u;
    prog.max_live_regs = 3u;
    prog.instructions[0].opcode = TQEX_EOP_COLUMN;
    prog.instructions[0].dst_reg = 0u;
    prog.instructions[0].src0_reg = 0u;
    prog.instructions[0].result_type = TQEX_TCR_F64;
    prog.instructions[1].opcode = TQEX_EOP_CONSTANT;
    prog.instructions[1].dst_reg = 1u;
    prog.instructions[1].result_type = TQEX_TCR_F64;
    std::memcpy(&prog.instructions[1].imm_i64, &divisor, sizeof(divisor));
    prog.instructions[2].opcode = TQEX_EOP_DIVIDE;
    prog.instructions[2].dst_reg = 2u;
    prog.instructions[2].src0_reg = 0u;
    prog.instructions[2].src1_reg = 1u;
    prog.instructions[2].result_type = TQEX_TCR_F64;
    std::vector<const TcrDeviceColumn *> ins(1u, &src_f64);
    return RunCompiledProgramOnGpu(state, prog, ins, LogicalType::DOUBLE);
}

TcrDeviceColumn EvalFusedDateTruncDayToTsOnGpu(TcrExecRuntimeState &state,
                                               const TcrDeviceColumn &child,
                                               const LogicalType &out_type) {
    uint64_t cast_meta = 0u;
    if (!PlanGpuCast(LogicalType::DATE, LogicalType::TIMESTAMP, cast_meta)) {
        return CastColumnOnGpu(state, child, out_type);
    }
    TqexExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.num_instructions = 3u;
    prog.output_reg = 2u;
    prog.output_dtype = TQEX_TCR_I64;
    prog.num_inputs = 1u;
    prog.max_live_regs = 3u;
    prog.instructions[0].opcode = TQEX_EOP_COLUMN;
    prog.instructions[0].dst_reg = 0u;
    prog.instructions[0].src0_reg = 0u;
    prog.instructions[0].result_type = static_cast<uint8_t>(child.dtype);
    prog.instructions[1].opcode = TQEX_EOP_DATE_TRUNC_DAY;
    prog.instructions[1].dst_reg = 1u;
    prog.instructions[1].src0_reg = 0u;
    prog.instructions[1].result_type = TQEX_TCR_I32;
    prog.instructions[1].aux_u8 = static_cast<uint8_t>(child.dtype);
    prog.instructions[2].opcode = TQEX_EOP_CAST;
    prog.instructions[2].dst_reg = 2u;
    prog.instructions[2].src0_reg = 1u;
    prog.instructions[2].result_type = TQEX_TCR_I64;
    prog.instructions[2].flags = static_cast<uint8_t>(tqex_expr_cast::kLogicalCast |
                                                      TQEX_EXPR_INSTR_FLAG_CHECKED_OVERFLOW);
    prog.instructions[2].imm_u64 = cast_meta;
    std::vector<const TcrDeviceColumn *> ins(1u, &child);
    return RunCompiledProgramOnGpu(state, prog, ins, out_type);
}

TcrDeviceColumn EvalFusedDateIntervalOnGpu(TcrExecRuntimeState &state,
                                           const TcrDeviceColumn &tcol, const interval_t &iv,
                                           bool is_add, const LogicalType &out_type) {
    const TqexTcrDType out_tdt =
        (out_type.id() == LogicalTypeId::DATE) ? TQEX_TCR_I32 : TQEX_TCR_I64;
    const TqexExprOp aop = is_add ? TQEX_EOP_ADD : TQEX_EOP_SUBTRACT;
    const int64_t eff_months =
        is_add ? static_cast<int64_t>(iv.months) : -static_cast<int64_t>(iv.months);

    TqexExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    uint16_t pc = 0u;
    prog.instructions[pc].opcode = TQEX_EOP_COLUMN;
    prog.instructions[pc].dst_reg = 0u;
    prog.instructions[pc].src0_reg = 0u;
    prog.instructions[pc].result_type = static_cast<uint8_t>(tcol.dtype);
    uint8_t cur_reg = 0u;
    ++pc;

    if (eff_months != 0LL) {
        prog.instructions[pc].opcode = TQEX_EOP_ADD_MONTHS_INTERVAL;
        prog.instructions[pc].dst_reg = static_cast<uint8_t>(pc);
        prog.instructions[pc].src0_reg = cur_reg;
        prog.instructions[pc].src1_reg = 0xFFu;
        prog.instructions[pc].result_type = static_cast<uint8_t>(out_tdt);
        prog.instructions[pc].flags = TQEX_EXPR_INSTR_FLAG_CHECKED_OVERFLOW;
        prog.instructions[pc].imm_i64 = eff_months;
        cur_reg = static_cast<uint8_t>(pc++);
    } else if (tcol.dtype != out_tdt) {
        uint64_t cast_meta = 0u;
        if (PlanGpuCast(tcol.logical_type, out_type, cast_meta)) {
            prog.instructions[pc].opcode = TQEX_EOP_CAST;
            prog.instructions[pc].dst_reg = static_cast<uint8_t>(pc);
            prog.instructions[pc].src0_reg = cur_reg;
            prog.instructions[pc].result_type = static_cast<uint8_t>(out_tdt);
            prog.instructions[pc].flags = static_cast<uint8_t>(
                TQEX_EXPR_INSTR_FLAG_CHECKED_OVERFLOW |
                (cast_meta ? tqex_expr_cast::kLogicalCast : 0u));
            prog.instructions[pc].imm_u64 = cast_meta;
            cur_reg = static_cast<uint8_t>(pc++);
        }
    }

    if (out_tdt == TQEX_TCR_I32 && iv.days != 0) {
        const uint8_t creg = static_cast<uint8_t>(pc);
        prog.instructions[pc].opcode = TQEX_EOP_CONSTANT;
        prog.instructions[pc].dst_reg = creg;
        prog.instructions[pc].result_type = TQEX_TCR_I32;
        prog.instructions[pc].imm_i64 = static_cast<int64_t>(iv.days);
        ++pc;
        prog.instructions[pc].opcode = static_cast<uint8_t>(aop);
        prog.instructions[pc].dst_reg = static_cast<uint8_t>(pc);
        prog.instructions[pc].src0_reg = cur_reg;
        prog.instructions[pc].src1_reg = creg;
        prog.instructions[pc].result_type = TQEX_TCR_I32;
        prog.instructions[pc].flags = TQEX_EXPR_INSTR_FLAG_CHECKED_OVERFLOW;
        cur_reg = static_cast<uint8_t>(pc++);
    } else if (out_tdt == TQEX_TCR_I64 && (iv.days != 0 || iv.micros != 0LL)) {
        const int64_t total_us =
            static_cast<int64_t>(iv.days) * Interval::MICROS_PER_DAY + iv.micros;
        const uint8_t creg = static_cast<uint8_t>(pc);
        prog.instructions[pc].opcode = TQEX_EOP_CONSTANT;
        prog.instructions[pc].dst_reg = creg;
        prog.instructions[pc].result_type = TQEX_TCR_I64;
        prog.instructions[pc].imm_i64 = total_us;
        ++pc;
        prog.instructions[pc].opcode = static_cast<uint8_t>(aop);
        prog.instructions[pc].dst_reg = static_cast<uint8_t>(pc);
        prog.instructions[pc].src0_reg = cur_reg;
        prog.instructions[pc].src1_reg = creg;
        prog.instructions[pc].result_type = TQEX_TCR_I64;
        prog.instructions[pc].flags = TQEX_EXPR_INSTR_FLAG_CHECKED_OVERFLOW;
        cur_reg = static_cast<uint8_t>(pc++);
    }

    if (pc == 1u) {
        TcrDeviceColumn out = ShareTcrColumn(tcol);
        out.logical_type = out_type;
        return out;
    }
    prog.num_instructions = pc;
    prog.output_reg = cur_reg;
    prog.output_dtype = static_cast<uint8_t>(out_tdt);
    prog.num_inputs = 1u;
    prog.max_live_regs = static_cast<uint8_t>(pc);
    std::vector<const TcrDeviceColumn *> ins(1u, &tcol);
    return RunCompiledProgramOnGpu(state, prog, ins, out_type);
}

TcrDeviceColumn EvalFusedSelectedBranchIndexOnGpu(TcrExecRuntimeState &state,
                                                  const TcrDeviceColumn &mask,
                                                  const TcrDeviceColumn &rank) {
    TqexExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.num_instructions = 4u;
    prog.output_reg = 3u;
    prog.output_dtype = TQEX_TCR_I32;
    prog.num_inputs = 2u;
    prog.max_live_regs = 4u;
    prog.instructions[0].opcode = TQEX_EOP_COLUMN;
    prog.instructions[0].dst_reg = 0u;
    prog.instructions[0].src0_reg = 0u;
    prog.instructions[0].result_type = TQEX_TCR_BOOL;
    prog.instructions[1].opcode = TQEX_EOP_COLUMN;
    prog.instructions[1].dst_reg = 1u;
    prog.instructions[1].src0_reg = 1u;
    prog.instructions[1].result_type = TQEX_TCR_I32;
    prog.instructions[2].opcode = TQEX_EOP_CONSTANT;
    prog.instructions[2].dst_reg = 2u;
    prog.instructions[2].result_type = TQEX_TCR_I32;
    prog.instructions[2].imm_i64 = -1LL;
    prog.instructions[3].opcode = TQEX_EOP_CASE_WHEN;
    prog.instructions[3].dst_reg = 3u;
    prog.instructions[3].src0_reg = 0u;
    prog.instructions[3].src1_reg = 1u;
    prog.instructions[3].src2_reg = 2u;
    prog.instructions[3].result_type = TQEX_TCR_I32;
    std::vector<const TcrDeviceColumn *> ins;
    ins.push_back(&mask);
    ins.push_back(&rank);
    return RunCompiledProgramOnGpu(state, prog, ins, LogicalType::INTEGER);
}

} // namespace tqex
} // namespace duckdb
