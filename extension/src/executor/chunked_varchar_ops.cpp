// SPDX-License-Identifier: Apache-2.0
// Morsel/row-chunked Native GPU execution for large VARCHAR pipelines whose
// intermediate flat VARCHAR bytes could exceed 32-bit offset capacity (0xF0000000) or
// trigger GpuColumnStore VRAM evictions.
// Strict -std=c++11.

#include "executor/chunked_varchar_ops.hpp"

#include "plan/memory_bounded_policy.hpp"
#include "planner/expr_cast_policy.hpp"
#include "planner/regexp_literal.hpp"
#include "abi/string_expr_loader.hpp"
#include "executor/expr_eval_ext.hpp"
#include "executor/ops_agg_dict_lift.hpp"
#include "executor/ops_agg_ext.hpp"
#include "abi/primitives_loader.hpp"
#include "storage/gpu_column_store_loader_internal.hpp"
#include "tenzza_storage_api.h"
#include "tenzza_string_api.h"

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
namespace tenzza {

namespace {

const uint64_t kDefaultChunkRows = 4194304ULL;   // 4M rows (~250-380 MiB flat VARCHAR per chunk)
const uint64_t kMinChunkRows = 65536ULL;         // Minimum adaptive chunk size
const uint64_t kProactiveChunkThreshold = 4000000ULL;
const uint64_t kGeometricMergeHardBytes = 1024ULL << 20; // 1.0 GiB hard ceiling across buffered tiers
const uint64_t kGeometricMergeMinVBytes = 16ULL << 20;   // Skip tiny geometric churn below 16 MiB
const uint64_t kSlackTrimMinAllocBytes = 16ULL << 20;

thread_local int t_chunked_agg_depth = 0;
thread_local int t_chunked_fixed_depth = 0;

struct ScopedChunkedAggDepth {
    ScopedChunkedAggDepth() { ++t_chunked_agg_depth; }
    ~ScopedChunkedAggDepth() { --t_chunked_agg_depth; }
};

struct ScopedChunkedFixedDepth {
    ScopedChunkedFixedDepth() { ++t_chunked_fixed_depth; }
    ~ScopedChunkedFixedDepth() { --t_chunked_fixed_depth; }
};

struct ScopedStoreRefPinGuard {
    std::vector<std::pair<uint64_t, uint32_t>> pinned_cols;
    const TenzzaColumnStoreAPI *api;

    ScopedStoreRefPinGuard(const DeviceTable &tbl, const std::vector<uint8_t> &used_cols)
        : api(nullptr) {
#ifdef TENZZA_PACKED_VARCHAR_130
        api = NativeEngineBackend::FastGpuColumnStoreAPI();
        if (api == nullptr || api->set_table_pinned == nullptr || api->pinned_bytes == nullptr) {
            api = nullptr;
            return;
        }
        for (size_t c = 0u; c < tbl.columns.size(); ++c) {
            if (c < used_cols.size() && used_cols[c] == 0u) continue;
            const DeviceColumn &col = tbl.columns[c];
            if (!col.IsStoreRef()) continue;
            const uint64_t before = api->pinned_bytes();
            uint64_t after = before;
            const uint32_t cid = col.ref_col_idx;
            if (api->set_table_pinned(col.ref_table_hash, &cid, 1u, 1, &after) == 0 &&
                after > before) {
                pinned_cols.push_back(std::make_pair(col.ref_table_hash, cid));
            }
        }
#else
        (void)tbl;
        (void)used_cols;
#endif
    }

    ~ScopedStoreRefPinGuard() {
        if (api == nullptr || api->set_table_pinned == nullptr) return;
        for (size_t i = 0u; i < pinned_cols.size(); ++i) {
            const uint32_t cid = pinned_cols[i].second;
            (void)api->set_table_pinned(pinned_cols[i].first, &cid, 1u, 0, nullptr);
        }
    }
};

bool ComputeKeyHashMaskModPOnGpu(ExecRuntimeState &state, const DeviceTable &chunk,
                                 const ExecNode &agg_node, uint32_t num_parts, uint32_t part_id,
                                 DeviceColumn &mask_out) {
    const StringExprEngineApiTable &sapi = GetStringExprEngineApi();
    if (!sapi.library_loaded || sapi.string_concat == nullptr) return false;
    const size_t nk = agg_node.groups.size();
    if (nk == 0u || nk > 32u) return false;
    std::vector<DeviceColumn> eval_keys;
    eval_keys.reserve(nk);
    std::vector<DeviceColumn> flat_holders;
    flat_holders.reserve(nk);
    std::vector<TenzzaColumnView> views;
    views.reserve(nk);
    char tags[32];
    for (size_t k = 0u; k < nk; ++k) {
        if (!agg_node.groups[k]) return false;
        eval_keys.push_back(
            EvaluateExprOnGpu(state, chunk, *agg_node.groups[k], ExprLoweringSite::GROUP_BY_KEY));
        const DeviceColumn *c = &eval_keys.back();
        const LogicalTypeId lid = c->logical_type.id();
        uint8_t tag = 0u;
        if (lid == LogicalTypeId::VARCHAR || lid == LogicalTypeId::BLOB) {
            tag = 1u;
        } else if (lid == LogicalTypeId::UHUGEINT) {
            tag = 2u;
        } else if (lid == LogicalTypeId::INTERVAL) {
            tag = 3u;
        } else if (lid == LogicalTypeId::DECIMAL) {
            const uint8_t w = DecimalType::GetWidth(c->logical_type);
            tag = (w <= 4u) ? 5u : ((w <= 9u) ? 6u : 0u);
        }
        tags[k] = static_cast<char>(tag);
        if (c->IsStoreRef() || c->IsTransientDict()) {
            flat_holders.push_back(MaterializeStoreRefToFlatOnGpu(*c, state.device_id));
            c = &flat_holders.back();
        }
        views.push_back(c->MakeView());
    }
    TenzzaColumnView raw_out;
    std::memset(&raw_out, 0, sizeof(raw_out));
    const int32_t rc = sapi.string_concat(
        views.data(), static_cast<uint32_t>(views.size()),
        static_cast<uint8_t>(TENZZA_STR_DYN_HASH_MULTI), tags, static_cast<uint32_t>(nk), 0u,
        &raw_out, state.device_id);
    if (rc != TENZZA_STRING_OK || raw_out.d_data == nullptr) return false;
    DeviceColumn hcol;
    hcol.logical_type = LogicalType::UBIGINT;
    hcol.dtype = TENZZA_DTYPE_U64;
    hcol.row_count = raw_out.row_count;
    hcol.device_id = state.device_id;
    hcol.storage_kind = TENZZA_STORAGE_FLAT;
    hcol.has_nulls = false;
    hcol.data = DeviceBuffer::Adopt(raw_out.d_data, raw_out.row_count * sizeof(uint64_t),
                                    state.device_id);
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (raw_out.d_offs) (void)papi.device_free(raw_out.d_offs, state.device_id);
    if (raw_out.d_lens) (void)papi.device_free(raw_out.d_lens, state.device_id);
    if (raw_out.d_valid_bits) (void)papi.device_free(raw_out.d_valid_bits, state.device_id);

    // Evaluate `(hcol % num_parts) == part_id` in a single compiled GPU VM program.
    TenzzaExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.num_instructions = 5u;
    prog.output_reg = 4u;
    prog.output_dtype = TENZZA_DTYPE_BOOL;
    prog.num_inputs = 1u;
    prog.max_live_regs = 5u;
    prog.instructions[0].opcode = TENZZA_EOP_COLUMN;
    prog.instructions[0].dst_reg = 0u;
    prog.instructions[0].src0_reg = 0u;
    prog.instructions[0].result_type = TENZZA_DTYPE_U64;
    prog.instructions[1].opcode = TENZZA_EOP_CONSTANT;
    prog.instructions[1].dst_reg = 1u;
    prog.instructions[1].result_type = TENZZA_DTYPE_U64;
    prog.instructions[1].imm_i64 = static_cast<int64_t>(num_parts);
    prog.instructions[2].opcode = TENZZA_EOP_MOD;
    prog.instructions[2].dst_reg = 2u;
    prog.instructions[2].src0_reg = 0u;
    prog.instructions[2].src1_reg = 1u;
    prog.instructions[2].result_type = TENZZA_DTYPE_U64;
    prog.instructions[3].opcode = TENZZA_EOP_CONSTANT;
    prog.instructions[3].dst_reg = 3u;
    prog.instructions[3].result_type = TENZZA_DTYPE_U64;
    prog.instructions[3].imm_i64 = static_cast<int64_t>(part_id);
    prog.instructions[4].opcode = TENZZA_EOP_EQUAL;
    prog.instructions[4].dst_reg = 4u;
    prog.instructions[4].src0_reg = 2u;
    prog.instructions[4].src1_reg = 3u;
    prog.instructions[4].result_type = TENZZA_DTYPE_BOOL;
    std::vector<const DeviceColumn *> vm_in(1u, &hcol);
    mask_out = RunCompiledProgramOnGpu(state, prog, vm_in, LogicalType::BOOLEAN);
    return true;
}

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

bool ExprRefsAnyVarcharStoreRef(const DeviceTable &input, const Expression &expr) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr.Cast<BoundColumnRefExpression>();
        idx_t col_idx = 0;
        if (input.FindColumnByBinding(cr.binding, col_idx) && col_idx < input.columns.size()) {
            const DeviceColumn &c = input.columns[col_idx];
            return c.dtype == TENZZA_DTYPE_VARCHAR && c.IsStoreRef();
        }
        return false;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        const BoundReferenceExpression &br = expr.Cast<BoundReferenceExpression>();
        if (br.index < input.columns.size()) {
            const DeviceColumn &c = input.columns[br.index];
            return c.dtype == TENZZA_DTYPE_VARCHAR && c.IsStoreRef();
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

bool ExprRefsAnyIndexedVarcharStoreRef(const DeviceTable &input, const Expression &expr) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr.Cast<BoundColumnRefExpression>();
        idx_t col_idx = 0;
        if (input.FindColumnByBinding(cr.binding, col_idx) && col_idx < input.columns.size()) {
            const DeviceColumn &c = input.columns[col_idx];
            return c.dtype == TENZZA_DTYPE_VARCHAR && c.IsIndexedStoreRef();
        }
        return false;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        const BoundReferenceExpression &br = expr.Cast<BoundReferenceExpression>();
        if (br.index < input.columns.size()) {
            const DeviceColumn &c = input.columns[br.index];
            return c.dtype == TENZZA_DTYPE_VARCHAR && c.IsIndexedStoreRef();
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
                                  const DeviceTable *input_opt = nullptr,
                                  bool disable_specializations = false) {
    if (input_opt != nullptr && input_opt->row_count > kProactiveChunkThreshold &&
        ExprRefsAnyIndexedVarcharStoreRef(*input_opt, expr)) {
        any_xform = true;
        needs_proactive_chunk = true;
    }
    // Fused zero-intermediate string chains (LENGTH/STRLEN of TRIM/REPLACE/SUBSTR/LOWER/UPPER/
    // REGEXP_REPLACE, LOWER/UPPER LIKE, or shrinking LEFT(TRIM(s), k)) never allocate a full-width
    // intermediate VARCHAR buffer when specializations are enabled. Under DS=1 those fused chains
    // are disabled, so they materialize full-width intermediates and must be chunked.
    if (!disable_specializations && IsZeroIntermediateFusedVarcharExpr(expr)) {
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
        if (AnalyzeVarcharTransformShape(child, any_xform, needs_proactive_chunk, nullptr,
                                         disable_specializations)) {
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
    bool is_concat = false;
    if (cls == ExpressionClass::BOUND_FUNCTION) {
        const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
        const std::string ln = StringUtil::Lower(fn.function.name);
        is_shrinking = IsShrinkingSingleVarcharFn(ln);
        is_concat = (ln == "concat" || ln == "concat_ws" || ln == "||");
    }
    if (is_concat || disable_specializations) {
        needs_proactive_chunk = true;
        return true;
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

void CollectUsedColsInExpr(const DeviceTable &input, const Expression &expr,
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

DeviceTable MakeEmptyTableFromSchemaLocal(const vector<LogicalType> &types,
                                             const vector<ColumnBinding> &bindings,
                                             int32_t device_id) {
    DeviceTable out;
    out.row_count = 0ULL;
    out.device_id = device_id;
    out.bindings = bindings;
    out.columns.reserve(types.size());
    for (size_t c = 0u; c < types.size(); ++c) {
        TenzzaDType dt = TENZZA_DTYPE_I64;
        if (!TryMapLogicalTypeToBridgeDType(types[c], dt)) {
            dt = TENZZA_DTYPE_I64;
        }
        out.columns.push_back(AllocateDeviceColumn(types[c], dt, 0ULL, 0ULL, true, device_id));
    }
    return out;
}

// Slices `[chunk_offset, chunk_offset + chunk_rows_inout)` from `src` (or from `d_active_ids` if
// non-null), gathering ONLY columns marked in `used_cols` and auto-halving `chunk_rows_inout` on
// any 32-bit flat VARCHAR offset overflow.
DeviceTable SliceChunkTableOnGpu(const DeviceTable &src,
                                    const std::vector<uint8_t> &used_cols,
                                    const int32_t *d_active_ids_or_null, uint64_t chunk_offset,
                                    uint64_t &chunk_rows_inout, int32_t device_id) {
    while (true) {
        const uint64_t cur_n = chunk_rows_inout;
        DeviceBuffer d_arange;
        const int32_t *d_ids =
            d_active_ids_or_null ? (d_active_ids_or_null + chunk_offset) : nullptr;
        if (d_ids == nullptr) {
            d_arange = MakeArangeI32OnGpu(static_cast<int64_t>(chunk_offset), cur_n, device_id);
            d_ids = d_arange.As<int32_t>();
        }
        try {
            DeviceTable chunk;
            chunk.row_count = cur_n;
            chunk.device_id = device_id;
            chunk.bindings = src.bindings;
            chunk.columns.reserve(src.columns.size());
            for (size_t c = 0u; c < src.columns.size(); ++c) {
                if (c < used_cols.size() && used_cols[c] != 0u) {
                    DeviceColumn col_chunk =
                        GatherColumn(src.columns[c], d_ids, cur_n, false, device_id);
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
        } catch (const FlatVarcharOverflowException &) {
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

bool ResolveDirectStoreVarcharColLocal(const DeviceTable &table, const Expression &expr,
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
    const DeviceColumn &col = table.columns[ci];
    if (col.dtype != TENZZA_DTYPE_VARCHAR || !col.IsDirectStoreRef()) return false;
    col_idx_out = static_cast<size_t>(ci);
    return true;
}

struct SingleOpSliceSpec {
    TenzzaFusedStringChainDesc desc;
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
        out.desc.chain_kind = (lname == "upper" || lname == "ucase") ? TENZZA_STR_CHAIN_SLICE_UPPER
                                                                     : TENZZA_STR_CHAIN_SLICE_LOWER;
        return true;
    }
    if ((lname == "trim" || lname == "btrim" || lname == "ltrim" || lname == "rtrim") &&
        (fn.children.size() == 1u || fn.children.size() == 2u)) {
        out.desc.trim_side_flags = (lname == "ltrim") ? 1u : ((lname == "rtrim") ? 2u : 3u);
        if (fn.children.size() == 1u) {
            out.desc.chain_kind = TENZZA_STR_CHAIN_SLICE_TRIM_WS;
            return true;
        }
        if (fn.children[1] && fn.children[1]->return_type.id() == LogicalTypeId::VARCHAR &&
            HasBinaryVarcharCollationLocal(fn.children[1]->return_type)) {
            bool cn = false;
            if (TryExtractConstStrChunkLocal(client_opt, *fn.children[1], cn, out.arg0)) {
                out.const_null = cn;
                out.desc.chain_kind = TENZZA_STR_CHAIN_SLICE_TRIM_CHARS;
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
            out.desc.chain_kind = TENZZA_STR_CHAIN_SLICE_SUBSTR;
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
            out.desc.chain_kind = TENZZA_STR_CHAIN_SLICE_SUBSTR;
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
            out.desc.chain_kind = TENZZA_STR_CHAIN_SLICE_REPLACE;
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
            out.desc.chain_kind = TENZZA_STR_CHAIN_SLICE_SPLIT_PART;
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

bool MatchSplitPartCoalesceDirectSlice(ClientContext *client_opt, const DeviceTable &base_table,
                                       const Expression &expr, SingleOpSliceSpec &out,
                                       size_t &col_idx_out) {
    const Expression *src_e = nullptr;
    const Expression *delim_e = nullptr;
    const Expression *idx_e = nullptr;
    if (!IsSplitPartCoalescePattern(expr, &src_e, &delim_e, &idx_e) || !src_e || !delim_e ||
        !idx_e) {
        return false;
    }
    if (!ResolveDirectStoreVarcharColLocal(base_table, *src_e, col_idx_out)) {
        return false;
    }
    // COALESCE(..., '') converts NULL inputs to ''; stream directly only when src has no NULLs.
    if (base_table.columns[col_idx_out].has_nulls) {
        return false;
    }
    bool dn = false, in = false;
    int64_t iv = 0LL;
    if (!TryExtractConstStrChunkLocal(client_opt, *delim_e, dn, out.arg0) ||
        !TryExtractConstI64ChunkLocal(client_opt, *idx_e, in, iv)) {
        return false;
    }
    if (dn || in || iv == 0LL) {
        return false;
    }
    out.const_null = false;
    out.desc.chain_kind = TENZZA_STR_CHAIN_SLICE_SPLIT_PART;
    out.desc.start_pos = iv;
    out.Sync();
    return true;
}

bool CanDirectSliceExprLocal(const DeviceTable &base_table, const Expression &expr) {
    if (GetStringFusedChainFn() != nullptr) {
        SingleOpSliceSpec sp;
        size_t sp_col_idx = 0u;
        if (MatchSplitPartCoalesceDirectSlice(nullptr, base_table, expr, sp, sp_col_idx)) {
            return true;
        }
    }
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) return false;
    const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
    size_t col_idx = 0u;
    if (CanEvalFusedStringChainOnStoreRef(base_table, fn, col_idx)) return true;
    if (GetStringFusedChainFn() != nullptr) {
        SingleOpSliceSpec sp;
        if (MatchSingleOpDirectSlice(nullptr, fn, sp) &&
            ResolveDirectStoreVarcharColLocal(base_table, *fn.children[0], col_idx)) {
            return true;
        }
    }
    if (GetStringRegexpReplaceFn() != nullptr && !fn.children.empty() && fn.children[0]) {
        std::string pat, rew, opts;
        bool null_res = false;
        if (MatchRegexpReplaceDirectSlice(nullptr, fn, pat, rew, opts, null_res) &&
            ResolveDirectStoreVarcharColLocal(base_table, *fn.children[0], col_idx)) {
            return true;
        }
    }
    return false;
}

bool TryEvalDirectSliceExprLocal(ExecRuntimeState &state, const DeviceTable &base_table,
                                 const Expression &expr, uint64_t row_offset, uint64_t row_count,
                                 DeviceColumn &out_col) {
    if (GetStringFusedChainFn() != nullptr) {
        SingleOpSliceSpec sp;
        size_t sp_col_idx = 0u;
        if (MatchSplitPartCoalesceDirectSlice(&state.exec_ctx.client, base_table, expr, sp,
                                              sp_col_idx)) {
            sp.desc.slice_row_offset = row_offset;
            sp.desc.slice_row_count = row_count;
            return TryRunFusedChainDescOnGpu(state, base_table.columns[sp_col_idx], sp.desc,
                                             expr.return_type, TENZZA_DTYPE_VARCHAR,
                                             "str.slice_stream", out_col);
        }
    }
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) return false;
    const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
    if (TryEvalFusedStringChainSliceOnGpu(state, base_table, fn, row_offset, row_count, out_col)) {
        return true;
    }
    size_t col_idx = 0u;
    SingleOpSliceSpec sp;
    if (GetStringFusedChainFn() != nullptr &&
        MatchSingleOpDirectSlice(&state.exec_ctx.client, fn, sp) &&
        ResolveDirectStoreVarcharColLocal(base_table, *fn.children[0], col_idx)) {
        if (sp.const_null) {
            out_col = MakeAllNullColumnOnGpu(fn.return_type, row_count, state.device_id);
            return true;
        }
        sp.desc.slice_row_offset = row_offset;
        sp.desc.slice_row_count = row_count;
        return TryRunFusedChainDescOnGpu(state, base_table.columns[col_idx], sp.desc, fn.return_type,
                                         TENZZA_DTYPE_VARCHAR, "str.slice_stream", out_col);
    }
    std::string pat, rew, opts;
    bool null_res = false;
    if (GetStringRegexpReplaceFn() != nullptr && !fn.children.empty() && fn.children[0] &&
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
// (ZERO GatherColumn raw unpack!), while any remaining columns are gathered once.
bool EvalBottomProjDirectSliceChunk(ExecRuntimeState &state, const DeviceTable &base_table,
                                    const ExecNode &bottom_proj,
                                    const std::vector<uint8_t> &direct_expr_mask,
                                    const std::vector<uint8_t> &fallback_used_cols,
                                    bool any_non_direct, uint64_t pos, uint64_t &want_inout,
                                    DeviceTable &proj_out) {
    DeviceTable slice_tbl;
    if (any_non_direct) {
        slice_tbl = SliceChunkTableOnGpu(base_table, fallback_used_cols, nullptr, pos, want_inout,
                                         state.device_id);
    }
    const uint64_t cur_n = want_inout;
    proj_out = DeviceTable();
    proj_out.row_count = cur_n;
    proj_out.device_id = state.device_id;
    proj_out.bindings = bottom_proj.output_bindings;
    proj_out.columns.reserve(bottom_proj.expressions.size());
    for (size_t i = 0u; i < bottom_proj.expressions.size(); ++i) {
        const Expression &e = *bottom_proj.expressions[i];
        if (i < direct_expr_mask.size() && direct_expr_mask[i] != 0u) {
            DeviceColumn col;
            if (TryEvalDirectSliceExprLocal(state, base_table, e, pos, cur_n, col)) {
                proj_out.columns.push_back(std::move(col));
                continue;
            }
            // Rare fallback (e.g. invalid UTF-8 on case op): gather ONLY this expr's columns.
            std::vector<uint8_t> one_used(base_table.columns.size(), 0u);
            CollectUsedColsInExpr(base_table, e, one_used);
            uint64_t tmp_n = cur_n;
            DeviceTable one_slice =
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

uint64_t TableVarcharBytes(const DeviceTable &tbl) {
    uint64_t total = 0ULL;
    for (size_t c = 0u; c < tbl.columns.size(); ++c) {
        if (tbl.columns[c].dtype == TENZZA_DTYPE_VARCHAR && tbl.columns[c].IsFlat()) {
            total += tbl.columns[c].byte_count;
        }
    }
    return total;
}

uint64_t TableAllocatedVramBytes(const DeviceTable &tbl) {
    uint64_t total = 0ULL;
    for (size_t c = 0u; c < tbl.columns.size(); ++c) {
        const DeviceColumn &col = tbl.columns[c];
        total += col.data.SizeBytes() + col.offsets.SizeBytes() + col.lengths.SizeBytes() +
                 col.valid_bits.SizeBytes() + col.indexed_row_ids.SizeBytes();
    }
    return total;
}

// Reclaims oversized pre-allocated VARCHAR output buffers from partial hash aggregates so
// accumulated partial tables cannot hold gigabytes of unused capacity across chunks.
void TrimOversizedFlatVarcharSlack(DeviceTable &tbl, int32_t device_id) {
    if (tbl.row_count == 0ULL) {
        return;
    }
    DeviceBuffer arange;
    bool have_arange = false;
    for (size_t c = 0u; c < tbl.columns.size(); ++c) {
        DeviceColumn &col = tbl.columns[c];
        if (col.dtype == TENZZA_DTYPE_VARCHAR && col.IsFlat() &&
            col.data.SizeBytes() >= kSlackTrimMinAllocBytes &&
            col.byte_count * 2ULL < col.data.SizeBytes()) {
            if (!have_arange) {
                arange = MakeArangeI32OnGpu(0LL, tbl.row_count, device_id);
                have_arange = true;
            }
            col = GatherColumn(col, arange.As<int32_t>(), tbl.row_count, false, device_id);
        }
    }
}

bool EvalChunkedFixedExprCore(ExecRuntimeState &state, const DeviceTable &input,
                              const Expression &expr, ExprLoweringSite site,
                              DeviceColumn &out_col) {
    if (expr.return_type.id() == LogicalTypeId::VARCHAR) {
        return false;
    }
    TenzzaDType out_dt = TENZZA_DTYPE_I64;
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

    ScopedChunkedFixedDepth fixed_depth_guard;
    ScopedStoreRefPinGuard pin_guard(input, used_cols);
    const bool direct_expr_slice =
        !state.disable_specializations && CanDirectSliceExprLocal(input, expr);
    std::vector<DeviceTable> chunk_outputs;
    uint64_t pos = 0ULL;
    const uint64_t live_hr = QueryLiveArbitratorHeadroomBytes(state.device_id);
    uint64_t adaptive_chunk =
        plan::MemoryBoundedPolicy::ComputeVarcharChunkInitRows(live_hr, input.row_count);
    while (pos < input.row_count) {
        CheckQueryCancelled(state.exec_ctx.client);
        uint64_t want = std::min<uint64_t>(adaptive_chunk, input.row_count - pos);
        while (true) {
            try {
                DeviceColumn chunk_col;
                if (!direct_expr_slice ||
                    !TryEvalDirectSliceExprLocal(state, input, expr, pos, want, chunk_col)) {
                    DeviceTable chunk_in =
                        SliceChunkTableOnGpu(input, used_cols, nullptr, pos, want, state.device_id);
                    chunk_col = EvaluateExprOnGpu(state, chunk_in, expr, site);
                }
                DeviceTable one_col;
                one_col.row_count = chunk_col.row_count;
                one_col.device_id = state.device_id;
                one_col.bindings.push_back(ColumnBinding(0, 0));
                one_col.columns.push_back(std::move(chunk_col));
                chunk_outputs.push_back(std::move(one_col));
                pos += want;
                adaptive_chunk = std::min<uint64_t>(adaptive_chunk, want);
                break;
            } catch (const FlatVarcharOverflowException &) {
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
    DeviceTable merged = ConcatDeviceTablesOnGpu(state, chunk_outputs, out_types, out_bindings);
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

bool TryClassifySingleDecomposableAgg(const Expression &expr, ChunkAggSpecInfo &info_out) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
        return false;
    }
    const BoundAggregateExpression &agg = expr.Cast<BoundAggregateExpression>();
    if (agg.IsDistinct() || (agg.order_bys && !agg.order_bys->orders.empty())) {
        return false;
    }
    const std::string lname = StringUtil::Lower(agg.function.name);
    info_out = ChunkAggSpecInfo();
    info_out.final_type = agg.return_type;
    if (lname == "count_star" || lname == "count") {
        info_out.kind = CHUNK_AGG_COUNT_LIKE;
    } else if (lname == "sum" || lname == "sum_no_overflow") {
        info_out.kind = CHUNK_AGG_SUM;
    } else if (lname == "min") {
        info_out.kind = CHUNK_AGG_MIN;
    } else if (lname == "max") {
        info_out.kind = CHUNK_AGG_MAX;
    } else if (lname == "avg") {
        if (agg.children.size() != 1u || !agg.children[0]) {
            return false;
        }
        info_out.kind = CHUNK_AGG_AVG;
    } else {
        return false;
    }
    return true;
}

bool AnalyzeDecomposableAggs(const ExecNode &agg_node,
                             std::vector<ChunkAggSpecInfo> &infos_out) {
    infos_out.clear();
    if (agg_node.has_grouping_sets || agg_node.has_extended_aggs) {
        return false;
    }
    infos_out.reserve(agg_node.expressions.size());
    for (size_t a = 0u; a < agg_node.expressions.size(); ++a) {
        ChunkAggSpecInfo info;
        if (!agg_node.expressions[a] ||
            !TryClassifySingleDecomposableAgg(*agg_node.expressions[a], info)) {
            return false;
        }
        infos_out.push_back(info);
    }
    return true;
}

DeviceColumn ComputeSafeAvgDivisionOnGpu(ExecRuntimeState &state,
                                            const DeviceColumn &sum_f64,
                                            const DeviceColumn &cnt_i64_or_i128) {
    DeviceColumn cnt_f64 = CastColumnOnGpu(state, cnt_i64_or_i128, LogicalType::DOUBLE);
    TenzzaExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.num_instructions = 7u;
    prog.output_reg = 6u;
    prog.output_dtype = TENZZA_DTYPE_F64;
    prog.num_inputs = 2u;
    prog.max_live_regs = 7u;

    auto set_ins = [&](uint32_t idx, uint8_t op, uint8_t dst, uint8_t s0, uint8_t s1, uint8_t s2,
                       uint8_t rtype) {
        TenzzaExprInstr &ins = prog.instructions[idx];
        std::memset(&ins, 0, sizeof(ins));
        ins.opcode = op;
        ins.dst_reg = dst;
        ins.src0_reg = s0;
        ins.src1_reg = s1;
        ins.src2_reg = s2;
        ins.result_type = rtype;
    };

    // r0 = sum_f64 (col 0), r1 = cnt_f64 (col 1)
    set_ins(0u, TENZZA_EOP_COLUMN, 0u, 0u, 0u, 0u, TENZZA_DTYPE_F64);
    set_ins(1u, TENZZA_EOP_COLUMN, 1u, 1u, 0u, 0u, TENZZA_DTYPE_F64);
    // r2 = 0.0, r3 = 1.0 (bit-cast f64 into imm_i64)
    const double d_zero = 0.0;
    const double d_one = 1.0;
    set_ins(2u, TENZZA_EOP_CONSTANT, 2u, 0u, 0u, 0u, TENZZA_DTYPE_F64);
    std::memcpy(&prog.instructions[2].imm_i64, &d_zero, sizeof(d_zero));
    set_ins(3u, TENZZA_EOP_CONSTANT, 3u, 0u, 0u, 0u, TENZZA_DTYPE_F64);
    std::memcpy(&prog.instructions[3].imm_i64, &d_one, sizeof(d_one));
    // r4 = (r1 > 0.0)
    set_ins(4u, TENZZA_EOP_GREATER_THAN, 4u, 1u, 2u, 0u, TENZZA_DTYPE_BOOL);
    // r5 = CASE WHEN r4 THEN r1 ELSE 1.0 END
    set_ins(5u, TENZZA_EOP_CASE_WHEN, 5u, 4u, 1u, 3u, TENZZA_DTYPE_F64);
    // r6 = r0 / r5 (NULL when r0 is NULL, exact sum/cnt when cnt > 0)
    set_ins(6u, TENZZA_EOP_DIVIDE, 6u, 0u, 5u, 0u, TENZZA_DTYPE_F64);

    std::vector<const DeviceColumn *> ins;
    ins.push_back(&sum_f64);
    ins.push_back(&cnt_f64);
    return RunCompiledProgramOnGpu(state, prog, ins, LogicalType::DOUBLE);
}

void ExtractActiveIdsOnce(ExecRuntimeState &state, const DeviceTable &base_table,
                          DeviceBuffer &owned_ids_out, const int32_t *&ids_ptr_out,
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
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    const uint64_t cap =
        (base_table.has_filter_surviving_count &&
         base_table.filter_surviving_count <= base_table.row_count)
            ? std::max<uint64_t>(1ULL, base_table.filter_surviving_count)
            : std::max<uint64_t>(1ULL, base_table.row_count);
    owned_ids_out.Allocate(cap * sizeof(uint32_t), state.device_id);
    uint64_t surv = 0ULL;
    CheckPrimStatus(papi.select_nonzero(nullptr, base_table.filter_bitmask.As<uint64_t>(),
                                       base_table.row_count, owned_ids_out.As<uint32_t>(), &surv,
                                       state.device_id),
                   "ChunkedVarcharOps:select_nonzero");
    state.RecordKernelLaunch(1ULL);
    ids_ptr_out = owned_ids_out.As<int32_t>();
    active_rows_out = surv;
}

} // namespace

uint64_t QueryLiveArbitratorHeadroomBytes(int32_t device_id) {
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (!papi.library_loaded || papi.mem_arbitrator_stats == nullptr) {
        return std::numeric_limits<uint64_t>::max();
    }
    TenzzaMemoryArbitratorStats st;
    std::memset(&st, 0, sizeof(st));
    if (papi.mem_arbitrator_stats(device_id, &st) != TENZZA_OK) {
        return std::numeric_limits<uint64_t>::max();
    }
    const uint64_t budget = st.effective_budget_bytes;
    if (budget == 0ULL) return std::numeric_limits<uint64_t>::max();
    const uint64_t used = st.store_live_bytes + st.query_live_bytes + st.scratch_live_bytes;
    return (budget > used) ? (budget - used) : 0ULL;
}

bool ExprHasComputedVarcharTransform(const Expression &expr, bool require_non_shrinking_or_nested,
                                     bool disable_specializations) {
    bool any_xform = false;
    bool needs_proactive = false;
    (void)AnalyzeVarcharTransformShape(expr, any_xform, needs_proactive, nullptr,
                                       disable_specializations);
    return require_non_shrinking_or_nested ? needs_proactive : any_xform;
}

bool TryEvalChunkedFixedExprOnGpu(ExecRuntimeState &state, const DeviceTable &input,
                                  const Expression &expr, ExprLoweringSite site,
                                  DeviceColumn &out_col) {
    if (t_chunked_fixed_depth > 0 || input.row_count <= kProactiveChunkThreshold ||
        expr.return_type.id() == LogicalTypeId::VARCHAR) {
        return false;
    }
    if (!ExprRefsAnyVarcharStoreRef(input, expr)) {
        return false;
    }
    if (state.disable_specializations) {
        return EvalChunkedFixedExprCore(state, input, expr, site, out_col);
    }
    bool any_xform = false;
    bool needs_proactive = false;
    (void)AnalyzeVarcharTransformShape(expr, any_xform, needs_proactive, &input, false);
    if (!needs_proactive && any_xform &&
        plan::MemoryBoundedPolicy::ShouldForceChunkedFixedExprOverVarchar(
            QueryLiveArbitratorHeadroomBytes(state.device_id),
            /*fused_zero_intermediate_allowed=*/true, any_xform)) {
        needs_proactive = true;
    }
    if (!needs_proactive) {
        return false;
    }
    return EvalChunkedFixedExprCore(state, input, expr, site, out_col);
}

bool TryEvalChunkedFixedExprOnGpuFallback(ExecRuntimeState &state, const DeviceTable &input,
                                          const Expression &expr, ExprLoweringSite site,
                                          DeviceColumn &out_col) {
    if (t_chunked_fixed_depth > 0 || input.row_count <= kMinChunkRows ||
        expr.return_type.id() == LogicalTypeId::VARCHAR) {
        return false;
    }
    return EvalChunkedFixedExprCore(state, input, expr, site, out_col);
}

bool IsAggregateEligibleForChunkedVarchar(const ExecNode &agg_node,
                                          const std::vector<const ExecNode *> &proj_chain,
                                          bool require_non_shrinking_or_nested,
                                          bool disable_specializations) {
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
                (ExprHasComputedVarcharTransform(*proj_chain[p]->expressions[i],
                                                 require_non_shrinking_or_nested,
                                                 disable_specializations) ||
                 (disable_specializations &&
                  ExprRefsAnyVarcharCol(*proj_chain[p]->expressions[i])))) {
                found_xform = true;
                break;
            }
        }
    }
    for (size_t k = 0u; !found_xform && k < agg_node.groups.size(); ++k) {
        if (agg_node.groups[k] &&
            (ExprHasComputedVarcharTransform(*agg_node.groups[k], require_non_shrinking_or_nested,
                                             disable_specializations) ||
             (disable_specializations && ExprRefsAnyVarcharCol(*agg_node.groups[k])))) {
            found_xform = true;
        }
    }
    for (size_t a = 0u; !found_xform && a < agg_node.expressions.size(); ++a) {
        if (agg_node.expressions[a] &&
            (ExprHasComputedVarcharTransform(*agg_node.expressions[a],
                                             require_non_shrinking_or_nested,
                                             disable_specializations) ||
             (disable_specializations && ExprRefsAnyVarcharCol(*agg_node.expressions[a])))) {
            found_xform = true;
        }
    }
    return found_xform;
}

static bool ExecutePureDecomposableChunkedAgg(ExecRuntimeState &state, const ExecNode &agg_node,
                                       const std::vector<const ExecNode *> &proj_chain,
                                       const DeviceTable &base_table,
                                       std::vector<ChunkAggSpecInfo> &infos,
                                       DeviceTable &out_table,
                                       uint32_t hash_num_parts = 1u,
                                       uint32_t hash_part_id = 0u) {
    const size_t num_keys = agg_node.groups.size();
    const size_t num_aggs = agg_node.expressions.size();

    // Collect base_table columns referenced by the bottom-most projection (or directly by agg_node).
    std::vector<uint8_t> used_cols(base_table.columns.size(), 0u);
    if (!proj_chain.empty()) {
        const ExecNode *bottom_proj = proj_chain.back();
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
    ExecNode partial_node;
    partial_node.kind = ExecNodeKind::AGGREGATE;
    partial_node.groups.reserve(num_keys);
    for (size_t k = 0u; k < num_keys; ++k) {
        partial_node.groups.push_back(agg_node.groups[k]->Copy());
        partial_node.output_types.push_back(agg_node.output_types[k]);
        partial_node.output_bindings.push_back(ColumnBinding(0, k));
    }

    ExecNode merge_node;
    merge_node.kind = ExecNodeKind::AGGREGATE;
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

    auto normalize_merged_partial = [&](DeviceTable &merged) {
        for (size_t i = 0u; i < merge_cast_to_bigint.size(); ++i) {
            if (merge_cast_to_bigint[i] != 0u) {
                const size_t col_i = num_keys + i;
                merged.columns[col_i] =
                    CastColumnOnGpu(state, merged.columns[col_i], LogicalType::BIGINT);
            }
        }
        merged.bindings = partial_node.output_bindings;
    };

    DeviceBuffer owned_active_ids;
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
        DeviceTable empty_in;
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
    // when rows are contiguous (`d_active_ids == nullptr`), eliminating GatherColumn raw unpack.
    bool use_direct_bottom_proj = false;
    bool any_non_direct_bottom = false;
    std::vector<uint8_t> direct_bottom_mask;
    std::vector<uint8_t> non_direct_used_cols(base_table.columns.size(), 0u);
    if (d_active_ids == nullptr && !proj_chain.empty() && proj_chain.back() != nullptr &&
        !state.disable_specializations && state.forced_variant.empty()) {
        const ExecNode &bp = *proj_chain.back();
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

    struct PartialTier {
        DeviceTable tbl;
        uint64_t alloc_bytes;
        uint64_t vbytes;
        PartialTier() : alloc_bytes(0ULL), vbytes(0ULL) {}
        PartialTier(PartialTier &&) = default;
        PartialTier &operator=(PartialTier &&) = default;
        PartialTier(const PartialTier &) = delete;
        PartialTier &operator=(const PartialTier &) = delete;
    };
    std::vector<PartialTier> tiers;
    uint64_t tiers_vbytes = 0ULL;
    uint64_t tiers_alloc_bytes = 0ULL;

    auto merge_top_two_tiers = [&]() {
        PartialTier right = std::move(tiers.back());
        tiers.pop_back();
        PartialTier left = std::move(tiers.back());
        tiers.pop_back();
        tiers_alloc_bytes = (tiers_alloc_bytes >= right.alloc_bytes)
                                ? (tiers_alloc_bytes - right.alloc_bytes)
                                : 0ULL;
        tiers_alloc_bytes = (tiers_alloc_bytes >= left.alloc_bytes)
                                ? (tiers_alloc_bytes - left.alloc_bytes)
                                : 0ULL;
        tiers_vbytes = (tiers_vbytes >= right.vbytes) ? (tiers_vbytes - right.vbytes) : 0ULL;
        tiers_vbytes = (tiers_vbytes >= left.vbytes) ? (tiers_vbytes - left.vbytes) : 0ULL;

        std::vector<DeviceTable> pair_vec;
        pair_vec.reserve(2u);
        pair_vec.push_back(std::move(left.tbl));
        pair_vec.push_back(std::move(right.tbl));
        DeviceTable cat = ConcatDeviceTablesOnGpu(
            state, pair_vec, partial_node.output_types, partial_node.output_bindings);
        // Explicitly release both input tiers before launching merge aggregation so peak
        // scratch remains strictly bounded (<= 2.0 GiB).
        pair_vec.clear();
        DeviceTable compacted =
            ExecuteAggregateNodeOnTable(state, merge_node, std::move(cat));
        cat = DeviceTable();
        normalize_merged_partial(compacted);
        TrimOversizedFlatVarcharSlack(compacted, state.device_id);

        PartialTier merged_tier;
        merged_tier.vbytes = TableVarcharBytes(compacted);
        merged_tier.alloc_bytes = TableAllocatedVramBytes(compacted);
        merged_tier.tbl = std::move(compacted);
        tiers_vbytes += merged_tier.vbytes;
        tiers_alloc_bytes += merged_tier.alloc_bytes;
        tiers.push_back(std::move(merged_tier));
    };

    ScopedStoreRefPinGuard pin_guard(base_table, used_cols);
    const uint64_t init_headroom = QueryLiveArbitratorHeadroomBytes(state.device_id);
    uint64_t init_chunk_cap = kDefaultChunkRows;
    uint64_t eff_merge_hard_bytes = kGeometricMergeHardBytes;
    if (init_headroom < (5ULL << 30)) {
        if (init_headroom < (2ULL << 30)) {
            init_chunk_cap = 524288ULL;
        } else if (init_headroom < (3584ULL << 20)) {
            init_chunk_cap = 1048576ULL;
        } else {
            init_chunk_cap = 2097152ULL;
        }
        eff_merge_hard_bytes = std::min<uint64_t>(
            kGeometricMergeHardBytes,
            std::max<uint64_t>(128ULL << 20, init_headroom / 6ULL));
    }

    uint64_t pos = 0ULL;
    uint64_t adaptive_chunk = std::min<uint64_t>(init_chunk_cap, active_rows);

    while (pos < active_rows) {
        CheckQueryCancelled(state.exec_ctx.client);
        uint64_t want = std::min<uint64_t>(adaptive_chunk, active_rows - pos);
        while (true) {
            try {
                DeviceTable chunk;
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
                if (hash_num_parts > 1u && chunk.row_count > 0ULL) {
                    DeviceColumn pmask;
                    if (!ComputeKeyHashMaskModPOnGpu(state, chunk, agg_node, hash_num_parts,
                                                     hash_part_id, pmask)) {
                        return false;
                    }
                    const PrimitivesApiTable &papi = GetPrimitivesApi();
                    if (!papi.library_loaded || papi.select_nonzero == nullptr) return false;
                    DeviceBuffer d_pids(chunk.row_count * sizeof(uint32_t), state.device_id);
                    uint64_t pcnt = 0ULL;
                    if (papi.select_nonzero(pmask.data.As<uint8_t>(), nullptr, chunk.row_count,
                                            d_pids.As<uint32_t>(), &pcnt, state.device_id) !=
                        TENZZA_PRIM_OK) {
                        return false;
                    }
                    if (pcnt == 0ULL) {
                        pos += want;
                        adaptive_chunk = std::min<uint64_t>(adaptive_chunk, want);
                        break;
                    }
                    if (pcnt < chunk.row_count) {
                        chunk = GatherTable(chunk, d_pids.As<int32_t>(), pcnt, false,
                                            state.device_id);
                    }
                }
                DeviceTable p_tbl =
                    ExecuteAggregateNodeOnTable(state, partial_node, std::move(chunk));
                if (p_tbl.row_count > 0ULL) {
                    TrimOversizedFlatVarcharSlack(p_tbl, state.device_id);
                    PartialTier tier;
                    tier.vbytes = TableVarcharBytes(p_tbl);
                    tier.alloc_bytes = TableAllocatedVramBytes(p_tbl);
                    tier.tbl = std::move(p_tbl);
                    tiers_vbytes += tier.vbytes;
                    tiers_alloc_bytes += tier.alloc_bytes;
                    tiers.push_back(std::move(tier));
                }
                pos += want;
                adaptive_chunk = std::min<uint64_t>(adaptive_chunk, want);
                break;
            } catch (const FlatVarcharOverflowException &) {
                if (want <= kMinChunkRows) {
                    throw;
                }
                want = std::max<uint64_t>(kMinChunkRows, want / 2ULL);
                adaptive_chunk = want;
            }
        }

        // Geometric / binary-tree merge: only coalesce top two tiers when their sizes are
        // within 2x (O(C log C) total work) or when buffered tiers reach the hard memory cap,
        // freeing intermediates explicitly so peak scratch stays <= 2.0 GiB.
        if (num_keys > 0u) {
            while (tiers.size() >= 2u) {
                const PartialTier &prev = tiers[tiers.size() - 2u];
                const PartialTier &top = tiers[tiers.size() - 1u];
                const bool size_balanced =
                    (top.alloc_bytes * 2ULL >= prev.alloc_bytes) &&
                    (top.alloc_bytes >= kGeometricMergeMinVBytes ||
                     top.vbytes >= kGeometricMergeMinVBytes || tiers.size() >= 4u);
                const bool over_cap = (tiers_alloc_bytes >= eff_merge_hard_bytes) ||
                                      (tiers_vbytes >= eff_merge_hard_bytes) ||
                                      (tiers.size() >= 10u);
                if (!size_balanced && !over_cap) {
                    break;
                }
                merge_top_two_tiers();
            }
        } else if (tiers.size() >= 16u) {
            while (tiers.size() >= 2u) {
                merge_top_two_tiers();
            }
        }
    }

    if (tiers.empty()) {
        out_table = MakeEmptyTableFromSchemaLocal(agg_node.output_types, agg_node.output_bindings,
                                                  state.device_id);
        return true;
    }

    while (tiers.size() >= 2u) {
        merge_top_two_tiers();
    }
    DeviceTable merged = std::move(tiers[0].tbl);
    tiers.clear();

    // Assemble final schema matching `agg_node` (recombining decomposed AVG columns if any).
    DeviceTable final_tbl;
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
            DeviceColumn avg_col = ComputeSafeAvgDivisionOnGpu(
                state, merged.columns[info.partial_col_a], merged.columns[info.partial_col_b]);
            if (avg_col.logical_type != info.final_type) {
                avg_col = CastColumnOnGpu(state, avg_col, info.final_type);
            }
            final_tbl.columns.push_back(std::move(avg_col));
        } else {
            DeviceColumn col = std::move(merged.columns[info.partial_col_a]);
            if (col.logical_type != info.final_type) {
                col = CastColumnOnGpu(state, col, info.final_type);
            }
            final_tbl.columns.push_back(std::move(col));
        }
    }

    out_table = std::move(final_tbl);
    return true;
}

bool TryExecuteChunkedVarcharAggregateOnBase(ExecRuntimeState &state,
                                             const ExecNode &agg_node,
                                             const std::vector<const ExecNode *> &proj_chain,
                                             const DeviceTable &base_table,
                                             DeviceTable &out_table) {
    if (t_chunked_agg_depth > 0) {
        return false;
    }
    ScopedChunkedAggDepth depth_guard;

    std::vector<ChunkAggSpecInfo> infos;
    if (AnalyzeDecomposableAggs(agg_node, infos)) {
        return ExecutePureDecomposableChunkedAgg(state, agg_node, proj_chain, base_table, infos,
                                                 out_table);
    }

    // Mixed decomposable + non-decomposable split (e.g. non-VARCHAR COUNT(DISTINCT) alongside
    // wide-VARCHAR MIN/MAX): run non-decomposable fixed-width aggs without materializing wide
    // VARCHAR inputs, run decomposable aggs in bounded chunks, and align groups on GPU by key.
    if (!proj_chain.empty() || agg_node.has_grouping_sets || agg_node.has_extended_aggs ||
        agg_node.expressions.empty()) {
        return false;
    }
    const size_t num_keys = agg_node.groups.size();
    const size_t num_aggs = agg_node.expressions.size();
    std::vector<size_t> decomp_idx;
    std::vector<size_t> non_decomp_idx;
    std::vector<ChunkAggSpecInfo> decomp_infos;
    for (size_t a = 0u; a < num_aggs; ++a) {
        if (!agg_node.expressions[a] ||
            agg_node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
            return false;
        }
        ChunkAggSpecInfo info;
        if (TryClassifySingleDecomposableAgg(*agg_node.expressions[a], info)) {
            decomp_idx.push_back(a);
            decomp_infos.push_back(info);
        } else {
            const BoundAggregateExpression &agg =
                agg_node.expressions[a]->Cast<BoundAggregateExpression>();
            if (ExprRefsAnyVarcharCol(agg) || (agg.filter && ExprRefsAnyVarcharCol(*agg.filter))) {
                return false;
            }
            non_decomp_idx.push_back(a);
        }
    }
    if (decomp_idx.empty() || non_decomp_idx.empty()) {
        return false;
    }

    auto build_sub_agg = [&](const std::vector<size_t> &indices) -> ExecNode {
        ExecNode sub;
        sub.kind = ExecNodeKind::AGGREGATE;
        sub.groups.reserve(num_keys);
        sub.expressions.reserve(indices.size());
        sub.output_types.reserve(num_keys + indices.size());
        sub.output_bindings.reserve(num_keys + indices.size());
        for (size_t k = 0u; k < num_keys; ++k) {
            sub.groups.push_back(agg_node.groups[k]->Copy());
            sub.output_types.push_back(agg_node.output_types[k]);
            sub.output_bindings.push_back(ColumnBinding(0, k));
        }
        for (size_t i = 0u; i < indices.size(); ++i) {
            const size_t a = indices[i];
            sub.expressions.push_back(agg_node.expressions[a]->Copy());
            sub.output_types.push_back(agg_node.output_types[num_keys + a]);
            sub.output_bindings.push_back(ColumnBinding(0, num_keys + i));
        }
        return sub;
    };

    ExecNode non_decomp_node = build_sub_agg(non_decomp_idx);
    ExecNode decomp_node = build_sub_agg(decomp_idx);

    DeviceTable res_non_decomp;
    try {
        res_non_decomp =
            ExecuteAggregateNodeOnTable(state, non_decomp_node, ShareTable(base_table));
    } catch (const FlatVarcharOverflowException &) {
        return false;
    }

    DeviceTable res_decomp;
    std::vector<const ExecNode *> empty_projs;
    if (!ExecutePureDecomposableChunkedAgg(state, decomp_node, empty_projs, base_table,
                                           decomp_infos, res_decomp)) {
        return false;
    }
    if (res_non_decomp.row_count != res_decomp.row_count) {
        throw InternalException("Mixed chunked aggregate group count mismatch");
    }

    if (num_keys > 0u && res_decomp.row_count > 1ULL) {
        auto sort_by_keys = [&](const ExecNode &sub_node, DeviceTable tbl) -> DeviceTable {
            ExecNode ord;
            ord.kind = ExecNodeKind::ORDER_BY;
            ord.output_types = sub_node.output_types;
            ord.output_bindings = sub_node.output_bindings;
            ord.orders.reserve(num_keys);
            for (size_t k = 0u; k < num_keys; ++k) {
                ExecOrderSpec os;
                os.type = OrderType::ASCENDING;
                os.null_order = OrderByNullType::NULLS_FIRST;
                os.expression = make_uniq<BoundReferenceExpression>(agg_node.output_types[k], k);
                ord.orders.push_back(std::move(os));
            }
            return ExecuteSortOrTopNNodeOnTable(state, ord, std::move(tbl));
        };
        res_non_decomp = sort_by_keys(non_decomp_node, std::move(res_non_decomp));
        res_decomp = sort_by_keys(decomp_node, std::move(res_decomp));
    }

    std::vector<uint8_t> is_decomp_agg(num_aggs, 0u);
    std::vector<size_t> sub_slot(num_aggs, 0u);
    for (size_t i = 0u; i < decomp_idx.size(); ++i) {
        is_decomp_agg[decomp_idx[i]] = 1u;
        sub_slot[decomp_idx[i]] = num_keys + i;
    }
    for (size_t i = 0u; i < non_decomp_idx.size(); ++i) {
        is_decomp_agg[non_decomp_idx[i]] = 0u;
        sub_slot[non_decomp_idx[i]] = num_keys + i;
    }

    DeviceTable combined;
    combined.row_count = res_decomp.row_count;
    combined.device_id = state.device_id;
    combined.bindings = agg_node.output_bindings;
    combined.columns.reserve(num_keys + num_aggs);
    for (size_t k = 0u; k < num_keys; ++k) {
        combined.columns.push_back(std::move(res_decomp.columns[k]));
    }
    for (size_t a = 0u; a < num_aggs; ++a) {
        if (is_decomp_agg[a] != 0u) {
            combined.columns.push_back(std::move(res_decomp.columns[sub_slot[a]]));
        } else {
            combined.columns.push_back(std::move(res_non_decomp.columns[sub_slot[a]]));
        }
    }
    out_table = std::move(combined);
    return true;
}

bool AggExprNeedsFlatVarcharMaterialization(const DeviceTable &input, const Expression &expr) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
        return ExprRefsAnyIndexedVarcharStoreRef(input, expr) &&
               (expr.return_type.id() == LogicalTypeId::VARCHAR ||
                ExprHasComputedVarcharTransform(expr, false));
    }
    const BoundAggregateExpression &agg = expr.Cast<BoundAggregateExpression>();
    if (agg.filter && ExprRefsAnyIndexedVarcharStoreRef(input, *agg.filter) &&
        ExprHasComputedVarcharTransform(*agg.filter, false)) {
        return true;
    }
    const std::string fname = StringUtil::Lower(agg.function.name);
    const bool is_count_only =
        (fname == "count" || fname == "count_star" || fname == "count_distinct");
    for (size_t c = 0u; c < agg.children.size(); ++c) {
        if (!agg.children[c] || !ExprRefsAnyIndexedVarcharStoreRef(input, *agg.children[c])) {
            continue;
        }
        if (ExprHasComputedVarcharTransform(*agg.children[c], false)) {
            return true;
        }
        if (!is_count_only && agg.children[c]->return_type.id() == LogicalTypeId::VARCHAR) {
            return true;
        }
    }
    return false;
}

bool IsInsideChunkedVarcharAgg() { return t_chunked_agg_depth > 0; }

bool ShouldProactivelyChunkAggInput(const ExecNode &agg_node, const DeviceTable &input) {
    if (t_chunked_agg_depth > 0 || input.row_count <= kProactiveChunkThreshold) {
        return false;
    }
    for (size_t a = 0u; a < agg_node.expressions.size(); ++a) {
        if (agg_node.expressions[a] &&
            AggExprNeedsFlatVarcharMaterialization(input, *agg_node.expressions[a])) {
            return true;
        }
    }
    for (size_t k = 0u; k < agg_node.groups.size(); ++k) {
        if (agg_node.groups[k] &&
            ExprHasComputedVarcharTransform(*agg_node.groups[k], false) &&
            ExprRefsAnyIndexedVarcharStoreRef(input, *agg_node.groups[k])) {
            return true;
        }
    }
    return false;
}

bool TryExecuteChunkedVarcharAggWithLimitOpts(
    ExecRuntimeState &state, const ExecNode &agg_node,
    const std::vector<const ExecNode *> &proj_chain, const DeviceTable &base_table,
    const ops_detail::GroupedAggExecOptions *override_opts, DeviceTable &out_table) {
    if (t_chunked_agg_depth > 0) {
        return false;
    }
    const bool has_limit =
        (override_opts != nullptr && override_opts->has_limit && !state.disable_specializations);
    if (has_limit && override_opts->min_group_count > 1ULL) {
        throw FlatVarcharOverflowException(
            "NATIVE_PLAN_UNAVAILABLE: chunked_varchar_agg: defer TopN-over-Agg fusion");
    }
    DeviceTable chunked_out;
    if (!TryExecuteChunkedVarcharAggregateOnBase(state, agg_node, proj_chain, base_table,
                                                 chunked_out)) {
        return false;
    }
    if (has_limit) {
        chunked_out = ops_detail::ApplyDeferredDictTopKOnGpu(
            state, std::move(chunked_out), agg_node, *override_opts, agg_node.groups.size(),
            agg_node.expressions.size());
    }
    out_table = std::move(chunked_out);
    return true;
}

bool TryExecuteChunkedVarcharTopNOnBase(ExecRuntimeState &state, const ExecNode &topn_node,
                                        const std::vector<const ExecNode *> &proj_chain,
                                        const DeviceTable &base_table,
                                        DeviceTable &out_table) {
    if (topn_node.kind != ExecNodeKind::TOP_N || !topn_node.has_limit ||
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
        const ExecNode *bottom_proj = proj_chain.back();
        for (size_t i = 0u; i < bottom_proj->expressions.size(); ++i) {
            if (bottom_proj->expressions[i]) {
                CollectUsedColsInExpr(base_table, *bottom_proj->expressions[i], used_cols);
            }
        }
    } else {
        std::fill(used_cols.begin(), used_cols.end(), 1u);
    }

    ExecNode chunk_topn;
    chunk_topn.kind = ExecNodeKind::TOP_N;
    chunk_topn.has_limit = true;
    chunk_topn.limit_val = static_cast<int64_t>(keep_per_chunk);
    chunk_topn.has_offset = false;
    chunk_topn.offset_val = 0LL;
    chunk_topn.output_types = topn_node.output_types;
    chunk_topn.output_bindings = topn_node.output_bindings;
    chunk_topn.orders.reserve(topn_node.orders.size());
    for (size_t i = 0u; i < topn_node.orders.size(); ++i) {
        ExecOrderSpec os;
        os.type = topn_node.orders[i].type;
        os.null_order = topn_node.orders[i].null_order;
        os.expression =
            topn_node.orders[i].expression ? topn_node.orders[i].expression->Copy() : nullptr;
        chunk_topn.orders.push_back(std::move(os));
    }

    DeviceBuffer owned_active_ids;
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
        !state.disable_specializations && state.forced_variant.empty()) {
        const ExecNode &bp = *proj_chain.back();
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

    std::vector<DeviceTable> partials;
    uint64_t pos = 0ULL;
    uint64_t adaptive_chunk = std::min<uint64_t>(kDefaultChunkRows, active_rows);
    while (pos < active_rows) {
        CheckQueryCancelled(state.exec_ctx.client);
        uint64_t want = std::min<uint64_t>(adaptive_chunk, active_rows - pos);
        while (true) {
            try {
                DeviceTable chunk;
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
                DeviceTable p_top =
                    ExecuteSortOrTopNNodeOnTable(state, chunk_topn, std::move(chunk));
                if (p_top.row_count > 0ULL) {
                    partials.push_back(std::move(p_top));
                }
                pos += want;
                adaptive_chunk = std::min<uint64_t>(adaptive_chunk, want);
                break;
            } catch (const FlatVarcharOverflowException &) {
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
    DeviceTable cat = ConcatDeviceTablesOnGpu(state, partials, topn_node.output_types,
                                              topn_node.output_bindings);
    out_table = ExecuteSortOrTopNNodeOnTable(state, topn_node, std::move(cat));
    return true;
}

// ============================================================================
// Single-Pass E3 VM Helpers (Zero Constant-Column Allocation)
// ============================================================================

DeviceColumn EvalFusedScaleDecimalF64OnGpu(ExecRuntimeState &state,
                                              const DeviceColumn &src_f64, uint8_t scale) {
    if (scale == 0u || src_f64.row_count == 0ULL) return ShareColumn(src_f64);
    const double divisor = std::pow(10.0, static_cast<double>(scale));
    TenzzaExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.num_instructions = 3u;
    prog.output_reg = 2u;
    prog.output_dtype = TENZZA_DTYPE_F64;
    prog.num_inputs = 1u;
    prog.max_live_regs = 3u;
    prog.instructions[0].opcode = TENZZA_EOP_COLUMN;
    prog.instructions[0].dst_reg = 0u;
    prog.instructions[0].src0_reg = 0u;
    prog.instructions[0].result_type = TENZZA_DTYPE_F64;
    prog.instructions[1].opcode = TENZZA_EOP_CONSTANT;
    prog.instructions[1].dst_reg = 1u;
    prog.instructions[1].result_type = TENZZA_DTYPE_F64;
    std::memcpy(&prog.instructions[1].imm_i64, &divisor, sizeof(divisor));
    prog.instructions[2].opcode = TENZZA_EOP_DIVIDE;
    prog.instructions[2].dst_reg = 2u;
    prog.instructions[2].src0_reg = 0u;
    prog.instructions[2].src1_reg = 1u;
    prog.instructions[2].result_type = TENZZA_DTYPE_F64;
    std::vector<const DeviceColumn *> ins(1u, &src_f64);
    return RunCompiledProgramOnGpu(state, prog, ins, LogicalType::DOUBLE);
}

DeviceColumn EvalFusedDateTruncDayToTsOnGpu(ExecRuntimeState &state,
                                               const DeviceColumn &child,
                                               const LogicalType &out_type) {
    uint64_t cast_meta = 0u;
    if (!PlanGpuCast(LogicalType::DATE, LogicalType::TIMESTAMP, cast_meta)) {
        return CastColumnOnGpu(state, child, out_type);
    }
    TenzzaExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.num_instructions = 3u;
    prog.output_reg = 2u;
    prog.output_dtype = TENZZA_DTYPE_I64;
    prog.num_inputs = 1u;
    prog.max_live_regs = 3u;
    prog.instructions[0].opcode = TENZZA_EOP_COLUMN;
    prog.instructions[0].dst_reg = 0u;
    prog.instructions[0].src0_reg = 0u;
    prog.instructions[0].result_type = static_cast<uint8_t>(child.dtype);
    prog.instructions[1].opcode = TENZZA_EOP_DATE_TRUNC_DAY;
    prog.instructions[1].dst_reg = 1u;
    prog.instructions[1].src0_reg = 0u;
    prog.instructions[1].result_type = TENZZA_DTYPE_I32;
    prog.instructions[1].aux_u8 = static_cast<uint8_t>(child.dtype);
    prog.instructions[2].opcode = TENZZA_EOP_CAST;
    prog.instructions[2].dst_reg = 2u;
    prog.instructions[2].src0_reg = 1u;
    prog.instructions[2].result_type = TENZZA_DTYPE_I64;
    prog.instructions[2].flags = static_cast<uint8_t>(expr_cast::kLogicalCast |
                                                      TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW);
    prog.instructions[2].imm_u64 = cast_meta;
    std::vector<const DeviceColumn *> ins(1u, &child);
    return RunCompiledProgramOnGpu(state, prog, ins, out_type);
}

DeviceColumn EvalFusedDateIntervalOnGpu(ExecRuntimeState &state,
                                           const DeviceColumn &tcol, const interval_t &iv,
                                           bool is_add, const LogicalType &out_type) {
    const TenzzaDType out_tdt =
        (out_type.id() == LogicalTypeId::DATE) ? TENZZA_DTYPE_I32 : TENZZA_DTYPE_I64;
    const TenzzaExprOp aop = is_add ? TENZZA_EOP_ADD : TENZZA_EOP_SUBTRACT;
    const int64_t eff_months =
        is_add ? static_cast<int64_t>(iv.months) : -static_cast<int64_t>(iv.months);

    TenzzaExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    uint16_t pc = 0u;
    auto emit = [&](uint8_t op, uint8_t dst, uint8_t s0, uint8_t s1, uint8_t s2, uint8_t rtype,
                    uint8_t flags, int64_t imm_i64, uint64_t imm_u64) {
        TenzzaExprInstr &ins = prog.instructions[pc++];
        ins.opcode = op;
        ins.dst_reg = dst;
        ins.src0_reg = s0;
        ins.src1_reg = s1;
        ins.src2_reg = s2;
        ins.result_type = rtype;
        ins.flags = flags;
        ins.imm_i64 = imm_i64;
        ins.imm_u64 = imm_u64;
    };

    emit(TENZZA_EOP_COLUMN, 0u, 0u, 0u, 0u, static_cast<uint8_t>(tcol.dtype), 0u, 0LL, 0ULL);
    uint8_t cur_reg = 0u;
    uint8_t max_reg = 1u;

    if (eff_months != 0LL) {
        emit(TENZZA_EOP_ADD_MONTHS_INTERVAL, 1u, cur_reg, 0xFFu, 0u, static_cast<uint8_t>(out_tdt),
             TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW, eff_months, 0ULL);
        cur_reg = 1u;
        max_reg = 2u;
    } else if (tcol.dtype != out_tdt) {
        uint64_t cast_meta = 0u;
        if (PlanGpuCast(tcol.logical_type, out_type, cast_meta)) {
            emit(TENZZA_EOP_CAST, 1u, cur_reg, 0u, 0u, static_cast<uint8_t>(out_tdt),
                 static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW |
                                      (cast_meta ? expr_cast::kLogicalCast : 0u)),
                 0LL, cast_meta);
            cur_reg = 1u;
            max_reg = 2u;
        }
    }

    const bool has_day_or_us =
        (out_tdt == TENZZA_DTYPE_I32) ? (iv.days != 0) : (iv.days != 0 || iv.micros != 0LL);
    if (has_day_or_us) {
        bool host_delta_overflow = false;
        int64_t delta_val = 0LL;
        if (out_tdt == TENZZA_DTYPE_I32) {
            delta_val = static_cast<int64_t>(iv.days);
        } else {
            const int64_t max_d = std::numeric_limits<int64_t>::max() / Interval::MICROS_PER_DAY;
            const int64_t min_d = std::numeric_limits<int64_t>::min() / Interval::MICROS_PER_DAY;
            const int64_t iv_d = static_cast<int64_t>(iv.days);
            if (iv_d > max_d || iv_d < min_d) {
                host_delta_overflow = true;
            } else {
                const int64_t day_us = iv_d * Interval::MICROS_PER_DAY;
                if ((iv.micros > 0LL &&
                     day_us > std::numeric_limits<int64_t>::max() - iv.micros) ||
                    (iv.micros < 0LL &&
                     day_us < std::numeric_limits<int64_t>::min() - iv.micros)) {
                    host_delta_overflow = true;
                } else {
                    delta_val = day_us + iv.micros;
                }
            }
        }
        if (host_delta_overflow || delta_val != 0LL) {
            // Preserve +/-infinity sentinels (+/-INT32_MAX for DATE, +/-INT64_MAX for TIMESTAMP)
            // without speculative overflow, and reject finite results landing on +/-infinity.
            const uint8_t dt = static_cast<uint8_t>(out_tdt);
            const int64_t k_pos_inf =
                (out_tdt == TENZZA_DTYPE_I32)
                    ? static_cast<int64_t>(std::numeric_limits<int32_t>::max())
                    : std::numeric_limits<int64_t>::max();
            const int64_t k_neg_inf = -k_pos_inf;
            const uint8_t r_pinf = 2u;
            const uint8_t r_ninf = 3u;
            const uint8_t r_zero = 4u;
            const uint8_t r_b0 = 5u;
            const uint8_t r_b1 = 6u;
            const uint8_t r_b2 = 7u;
            const uint8_t r_fin_b = 8u;
            const uint8_t r_one = 9u;
            const uint8_t r_t0 = 10u;
            const uint8_t r_t1 = 11u;
            const uint8_t r_t2 = 12u;
            const uint8_t r_sum = 13u;
            const uint8_t r_out = 14u;

            emit(TENZZA_EOP_CONSTANT, r_pinf, 0u, 0u, 0u, dt, 0u, k_pos_inf, 0ULL);
            emit(TENZZA_EOP_CONSTANT, r_ninf, 0u, 0u, 0u, dt, 0u, k_neg_inf, 0ULL);
            emit(TENZZA_EOP_CONSTANT, r_zero, 0u, 0u, 0u, dt, 0u, 0LL, 0ULL);
            emit(TENZZA_EOP_EQUAL, r_b0, cur_reg, r_pinf, 0u, TENZZA_DTYPE_BOOL, 0u, 0LL, 0ULL);
            emit(TENZZA_EOP_LESS_THAN_OR_EQUAL, r_b1, cur_reg, r_ninf, 0u, TENZZA_DTYPE_BOOL, 0u,
                 0LL, 0ULL);
            emit(TENZZA_EOP_OR, r_b2, r_b0, r_b1, 0u, TENZZA_DTYPE_BOOL, 0u, 0LL, 0ULL);
            emit(TENZZA_EOP_NOT, r_fin_b, r_b2, 0u, 0u, TENZZA_DTYPE_BOOL, 0u, 0LL, 0ULL);
            emit(TENZZA_EOP_CONSTANT, r_one, 0u, 0u, 0u, dt, 0u, 1LL, 0ULL);

            if (host_delta_overflow) {
                emit(TENZZA_EOP_CASE_WHEN, r_t0, r_fin_b, r_pinf, r_zero, dt, 0u, 0LL, 0ULL);
                emit(TENZZA_EOP_CASE_WHEN, r_t1, r_fin_b, r_one, r_zero, dt, 0u, 0LL, 0ULL);
                emit(TENZZA_EOP_ADD, r_sum, r_t0, r_t1, 0u, dt,
                     TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW, 0LL, 0ULL);
                emit(TENZZA_EOP_CASE_WHEN, r_out, r_fin_b, r_sum, cur_reg, dt, 0u, 0LL, 0ULL);
            } else {
                emit(TENZZA_EOP_CONSTANT, r_t0, 0u, 0u, 0u, dt, 0u, delta_val, 0ULL);
                emit(TENZZA_EOP_CASE_WHEN, r_t1, r_fin_b, cur_reg, r_zero, dt, 0u, 0LL, 0ULL);
                emit(TENZZA_EOP_CASE_WHEN, r_t2, r_fin_b, r_t0, r_zero, dt, 0u, 0LL, 0ULL);
                emit(static_cast<uint8_t>(aop), r_sum, r_t1, r_t2, 0u, dt,
                     TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW, 0LL, 0ULL);
                // Reject finite sums landing on +/-infinity sentinel:
                // r_sum == k_pos_inf -> +1 overflows; r_sum <= k_neg_inf -> -2 overflows.
                emit(TENZZA_EOP_EQUAL, r_b0, r_sum, r_pinf, 0u, TENZZA_DTYPE_BOOL, 0u, 0LL, 0ULL);
                emit(TENZZA_EOP_LESS_THAN_OR_EQUAL, r_b1, r_sum, r_ninf, 0u, TENZZA_DTYPE_BOOL, 0u,
                     0LL, 0ULL);
                emit(TENZZA_EOP_CONSTANT, r_t0, 0u, 0u, 0u, dt, 0u, -2LL, 0ULL);
                emit(TENZZA_EOP_CASE_WHEN, r_t1, r_b1, r_t0, r_zero, dt, 0u, 0LL, 0ULL);
                emit(TENZZA_EOP_CASE_WHEN, r_t2, r_b0, r_one, r_t1, dt, 0u, 0LL, 0ULL);
                emit(TENZZA_EOP_ADD, r_t0, r_sum, r_t2, 0u, dt,
                     TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW, 0LL, 0ULL);
                emit(TENZZA_EOP_CASE_WHEN, r_out, r_fin_b, r_t0, cur_reg, dt, 0u, 0LL, 0ULL);
            }
            cur_reg = r_out;
            max_reg = 15u;
        }
    }

    if (pc == 1u) {
        DeviceColumn out = ShareColumn(tcol);
        out.logical_type = out_type;
        return out;
    }
    prog.num_instructions = pc;
    prog.output_reg = cur_reg;
    prog.output_dtype = static_cast<uint8_t>(out_tdt);
    prog.num_inputs = 1u;
    prog.max_live_regs = max_reg;
    std::vector<const DeviceColumn *> ins(1u, &tcol);
    return RunCompiledProgramOnGpu(state, prog, ins, out_type);
}

DeviceColumn EvalFusedSelectedBranchIndexOnGpu(ExecRuntimeState &state,
                                                  const DeviceColumn &mask,
                                                  const DeviceColumn &rank) {
    TenzzaExprProgramDesc prog;
    std::memset(&prog, 0, sizeof(prog));
    prog.num_instructions = 4u;
    prog.output_reg = 3u;
    prog.output_dtype = TENZZA_DTYPE_I32;
    prog.num_inputs = 2u;
    prog.max_live_regs = 4u;
    prog.instructions[0].opcode = TENZZA_EOP_COLUMN;
    prog.instructions[0].dst_reg = 0u;
    prog.instructions[0].src0_reg = 0u;
    prog.instructions[0].result_type = TENZZA_DTYPE_BOOL;
    prog.instructions[1].opcode = TENZZA_EOP_COLUMN;
    prog.instructions[1].dst_reg = 1u;
    prog.instructions[1].src0_reg = 1u;
    prog.instructions[1].result_type = TENZZA_DTYPE_I32;
    prog.instructions[2].opcode = TENZZA_EOP_CONSTANT;
    prog.instructions[2].dst_reg = 2u;
    prog.instructions[2].result_type = TENZZA_DTYPE_I32;
    prog.instructions[2].imm_i64 = -1LL;
    prog.instructions[3].opcode = TENZZA_EOP_CASE_WHEN;
    prog.instructions[3].dst_reg = 3u;
    prog.instructions[3].src0_reg = 0u;
    prog.instructions[3].src1_reg = 1u;
    prog.instructions[3].src2_reg = 2u;
    prog.instructions[3].result_type = TENZZA_DTYPE_I32;
    std::vector<const DeviceColumn *> ins;
    ins.push_back(&mask);
    ins.push_back(&rank);
    return RunCompiledProgramOnGpu(state, prog, ins, LogicalType::INTEGER);
}

bool TryExecutePartitionedChunkedTopNOverAgg(ExecRuntimeState &state, const ExecNode &topn_node,
                                             DeviceTable &out_table) {
    if (t_chunked_agg_depth > 0 || topn_node.kind != ExecNodeKind::TOP_N ||
        !topn_node.has_limit || topn_node.limit_val < 0LL ||
        (topn_node.has_offset && topn_node.offset_val < 0LL) ||
        topn_node.orders.empty() || topn_node.children.size() != 1u || !topn_node.children[0]) {
        return false;
    }
    const uint64_t headroom = QueryLiveArbitratorHeadroomBytes(state.device_id);
    const bool tier2_bloom_topk_allowed = !state.disable_specializations;
    if (!plan::MemoryBoundedPolicy::ShouldConsiderPartitionedTopNOverAgg(
            headroom, tier2_bloom_topk_allowed)) {
        return false;
    }

    std::vector<const ExecNode *> above_projs;
    const ExecNode *cur = topn_node.children[0].get();
    while (cur != nullptr && cur->kind == ExecNodeKind::PROJECTION && above_projs.size() < 4u &&
           cur->children.size() == 1u && cur->children[0]) {
        above_projs.push_back(cur);
        cur = cur->children[0].get();
    }
    if (cur == nullptr || cur->kind != ExecNodeKind::AGGREGATE || cur->groups.empty() ||
        cur->groups.size() > 32u || cur->children.size() != 1u || !cur->children[0]) {
        return false;
    }
    const ExecNode &agg_node = *cur;
    std::vector<ChunkAggSpecInfo> infos;
    if (!AnalyzeDecomposableAggs(agg_node, infos)) {
        return false;
    }

    std::vector<const ExecNode *> below_projs;
    const ExecNode *base_child = agg_node.children[0].get();
    while (base_child != nullptr && base_child->kind == ExecNodeKind::PROJECTION &&
           below_projs.size() < 4u && base_child->children.size() == 1u &&
           base_child->children[0]) {
        below_projs.push_back(base_child);
        base_child = base_child->children[0].get();
    }
    if (base_child == nullptr) return false;
    bool has_varchar_group_key = false;
    for (size_t k = 0u; k < agg_node.groups.size(); ++k) {
        if (agg_node.groups[k] &&
            (agg_node.groups[k]->return_type.id() == LogicalTypeId::VARCHAR ||
             ExprRefsAnyVarcharCol(*agg_node.groups[k]))) {
            has_varchar_group_key = true;
            break;
        }
    }
    const bool tight_or_ds =
        plan::MemoryBoundedPolicy::ShouldForceVarcharGroupKeyTopNPartition(
            headroom, tier2_bloom_topk_allowed);
    if (!IsAggregateEligibleForChunkedVarchar(agg_node, below_projs, false,
                                              state.disable_specializations) &&
        !(tight_or_ds && has_varchar_group_key)) {
        return false;
    }

    const uint64_t off = (topn_node.has_offset && topn_node.offset_val > 0LL)
                             ? static_cast<uint64_t>(topn_node.offset_val)
                             : 0ULL;
    const uint64_t lim = static_cast<uint64_t>(topn_node.limit_val);
    if (lim == 0ULL) {
        out_table = MakeEmptyTableFromSchemaLocal(topn_node.output_types,
                                                  topn_node.output_bindings, state.device_id);
        return true;
    }
    if (lim > (1ULL << 20) || off > (1ULL << 20)) return false;

    DeviceTable base_table = ExecuteExecNode(state, *base_child);
    EnsureHostTableUploadedToGpu(state, base_table);
    if (base_table.row_count <= kProactiveChunkThreshold) {
        return false;
    }
    const uint64_t post_scan_headroom = QueryLiveArbitratorHeadroomBytes(state.device_id);
    if (!plan::MemoryBoundedPolicy::ShouldConsiderPartitionedTopNOverAgg(
            post_scan_headroom, tier2_bloom_topk_allowed)) {
        return false;
    }

    const uint32_t num_parts = plan::MemoryBoundedPolicy::ComputeTopNOverAggPartitions(
        post_scan_headroom, tier2_bloom_topk_allowed);
    const uint64_t keep_per_part = lim + off;

    ExecNode part_topn;
    part_topn.kind = ExecNodeKind::TOP_N;
    part_topn.has_limit = true;
    part_topn.limit_val = static_cast<int64_t>(keep_per_part);
    part_topn.has_offset = false;
    part_topn.offset_val = 0LL;
    part_topn.output_types = topn_node.output_types;
    part_topn.output_bindings = topn_node.output_bindings;
    part_topn.orders.reserve(topn_node.orders.size());
    for (size_t i = 0u; i < topn_node.orders.size(); ++i) {
        ExecOrderSpec os;
        os.type = topn_node.orders[i].type;
        os.null_order = topn_node.orders[i].null_order;
        os.expression =
            topn_node.orders[i].expression ? topn_node.orders[i].expression->Copy() : nullptr;
        part_topn.orders.push_back(std::move(os));
    }

    ScopedChunkedAggDepth depth_guard;
    std::vector<DeviceTable> part_topks;
    part_topks.reserve(num_parts);
    for (uint32_t p = 0u; p < num_parts; ++p) {
        CheckQueryCancelled(state.exec_ctx.client);
        std::vector<ChunkAggSpecInfo> p_infos = infos;
        DeviceTable agg_part;
        if (!ExecutePureDecomposableChunkedAgg(state, agg_node, below_projs, base_table, p_infos,
                                               agg_part, num_parts, p)) {
            return false;
        }
        if (agg_part.row_count == 0ULL) continue;
        DeviceTable stage = std::move(agg_part);
        for (size_t ap = above_projs.size(); ap > 0u; --ap) {
            stage = ExecuteProjectionNodeWithInput(state, *above_projs[ap - 1u], std::move(stage));
        }
        DeviceTable ptop = ExecuteSortOrTopNNodeOnTable(state, part_topn, std::move(stage));
        if (ptop.row_count > 0ULL) {
            part_topks.push_back(std::move(ptop));
        }
    }

    if (part_topks.empty()) {
        out_table = MakeEmptyTableFromSchemaLocal(topn_node.output_types,
                                                  topn_node.output_bindings, state.device_id);
        return true;
    }
    DeviceTable merged = ConcatDeviceTablesOnGpu(
        state, part_topks, topn_node.output_types, topn_node.output_bindings);
    part_topks.clear();
    out_table = ExecuteSortOrTopNNodeOnTable(state, topn_node, std::move(merged));
    return true;
}

} // namespace tenzza
} // namespace duckdb
