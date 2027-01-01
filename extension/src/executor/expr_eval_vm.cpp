// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// Checked bytecode diagnostics: MITNAR-1.0, TenzzaLab 2026.
// Native GPU expression VM, string op runners, runtime state helpers,
// cast/decimal scaling, and join residual lowering. Strict -std=c++11.

#include "../../../engine/common/try_evaluation.hpp"
#include "abi/nested_column_bridge.hpp"
#include "abi/primitives_loader.hpp"
#include "abi/string_expr_loader.hpp"
#include "abi/table_concat_bridge.hpp"
#include "executor/chunked_varchar_ops.hpp"
#include "executor/dict_propagation.hpp"
#include "abi/explain_analyze.hpp"
#include "executor/expr_eval.hpp"
#include "executor/expr_eval_dyn_dispatch.hpp"
#include "executor/expr_eval_ext.hpp"
#include "executor/expr_eval_internal.hpp"
#include "executor/operators/fused_stage_op.hpp"

#include "plan/func_alias_canonical.hpp"
#include "plan/gpu_capability_contract.hpp"
#include "planner/expr_cast_policy.hpp"
#include "planner/expr_text_format.hpp"
#include "planner/fd_strip_and_rewriters.hpp"
#include "planner/fragment_tpch_ops.hpp"

#include "duckdb/common/allocator.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/exception/conversion_exception.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "duckdb/common/types/vector.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/planner/expression/bound_between_expression.hpp"
#include "duckdb/planner/expression/bound_case_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <unordered_map>

namespace duckdb {
namespace tenzza {

void ExecRuntimeState::RecordVariant(const std::string &vid, const std::string &fam) {
    if (vid.empty()) return;
    stats.executed_on_gpu = true;
    if (std::find(stats.executed_variants.begin(), stats.executed_variants.end(), vid) == stats.executed_variants.end()) stats.executed_variants.push_back(vid);
    if (stats.primary_variant.empty()) { stats.primary_variant = vid; stats.primary_operator_family = fam; }
    if (profiler) profiler->RecordVariantOnActiveNode(vid);
}
void ExecRuntimeState::RecordKernelLaunch(uint64_t c) { stats.gpu_kernel_launches += c; if (c) stats.executed_on_gpu = true; }
void CheckNonBinaryCollationInTypeOrThrow(const LogicalType &t) {
    std::string col; if (HasNonBinaryVarcharCollationInType(t, col)) throw NotImplementedException("NON_BINARY_COLLATION: " + col);
}
void CheckNonBinaryCollationOrThrow(const Expression &e) {
    std::string col; if (ExprProgramLowerer::HasNonBinaryVarcharCollation(e, col)) throw NotImplementedException("NON_BINARY_COLLATION: " + col);
}

namespace dyn_dispatch {

// DuckDB 1.3.0 replays failed TRY children into a one-row vector at the
// original selection index. COALESCE scatters to that index, and CASE can
// forward its result vector directly to an arm. Rebase only those replays.
static bool NeedsRebasedTryReplay(const Expression &expr, bool replay_output = false) {
    if (replay_output && expr.GetExpressionType() == ExpressionType::OPERATOR_COALESCE) return true;
    const bool forwards = expr.GetExpressionType() == ExpressionType::OPERATOR_TRY ||
        (replay_output && expr.GetExpressionClass() == ExpressionClass::BOUND_CASE);
    bool needed = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (!needed) needed = NeedsRebasedTryReplay(child, forwards);
    });
    return needed;
}

DeviceColumn ExecuteHostExprSlabsOnDuckDb(ExecRuntimeState &state, const Expression &leaf_expr,
                                          const std::vector<const DeviceColumn *> &child_cols,
                                          const std::vector<LogicalType> &child_types,
                                          uint64_t total_rows, bool throw_only_repro) {
    ExpressionExecutor executor(state.exec_ctx.client);
    executor.AddExpression(leaf_expr);
    vector<LogicalType> in_types(child_types.begin(), child_types.end());
    vector<LogicalType> out_types(1, leaf_expr.return_type);
    ColumnDataCollection out_coll(state.exec_ctx.client, out_types);
    ColumnDataAppendState append_state;
    out_coll.InitializeAppend(append_state);

    DataChunk in_chunk, out_chunk;
    if (!in_types.empty()) in_chunk.Initialize(Allocator::Get(state.exec_ctx.client), in_types);
    out_chunk.Initialize(Allocator::Get(state.exec_ctx.client), out_types);

    const uint64_t slab_cap = static_cast<uint64_t>(STANDARD_VECTOR_SIZE) * 64ULL;
    const bool rebase = leaf_expr.GetExpressionType() == ExpressionType::OPERATOR_TRY && NeedsRebasedTryReplay(leaf_expr);
    const uint64_t batch_cap = rebase ? 1ULL : static_cast<uint64_t>(STANDARD_VECTOR_SIZE);
    std::vector<HostColumnSlab> slabs(child_cols.size());
    for (uint64_t soff = 0ULL; soff < total_rows; soff += slab_cap) {
        const uint64_t srows = std::min<uint64_t>(slab_cap, total_rows - soff);
        for (size_t c = 0u; !in_types.empty() && c < child_cols.size(); ++c) {
            DownloadColumnSlabToHost(*child_cols[c], soff, srows, state.device_id, slabs[c]);
        }
        for (uint64_t loff = 0ULL; loff < srows; loff += batch_cap) {
            const uint64_t batch = std::min<uint64_t>(batch_cap, srows - loff);
            if (!in_types.empty()) {
                in_chunk.Reset();
                for (size_t c = 0u; c < child_cols.size(); ++c) CopyHostSlabToVector(slabs[c], loff, batch, in_chunk.data[c]);
            }
            in_chunk.SetCardinality(static_cast<idx_t>(batch));
            out_chunk.Reset(); executor.Execute(in_chunk, out_chunk);
            if (!throw_only_repro) out_coll.Append(append_state, out_chunk);
        }
    }
    if (throw_only_repro) {
        throw InternalException("[TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR] NATIVE_GPU leaf silently succeeded on host CPU: " + leaf_expr.ToString());
    }
    vector<ColumnBinding> sb(1, ColumnBinding(0, 0));
    return std::move(UploadCollectionToTable(out_coll, sb, state.device_id).columns[0]);
}

} // namespace dyn_dispatch

namespace expr_eval_detail {

namespace {

bool NameInList(const std::string &name, const char *const *list, size_t count) {
    for (size_t i = 0u; i < count; ++i) if (name == list[i]) return true;
    return false;
}

bool IsUnconditionallyRecursiveFunc(const std::string &lname) {
    static const char *const kNames[] = {
        "substring", "left", "right", "lower", "upper", "trim", "ltrim", "rtrim", "strpos",
        "reverse", "repeat", "strftime", "concat", "||", "concat_ws", "replace", "split_part",
        "regexp_matches", "regexp_full_match", "regexp_extract",
        "__internal_compress_string_utinyint", "__internal_compress_string_usmallint",
        "__internal_compress_string_uinteger", "__internal_compress_string_ubigint",
        "__internal_compress_string_hugeint",
        "__internal_decompress_string", "length_grapheme", "left_grapheme", "right_grapheme",
        "substring_grapheme", "substr_grapheme", "hash", "md5", "md5_number", "md5_number_lower",
        "md5_number_upper", "sha256", "hex", "to_hex", "from_hex", "base64", "from_base64", "bin",
        "url_encode", "url_decode", "encode", "decode", "bit_length", "glob", "~~~", "!~~~",
        "similar_to", "not_similar_to", "printf", "format", "dayname", "monthname", "parse_dirname",
        "parse_dirpath", "parse_filename", "strip_accents", "strptime", "try_strptime", "sinh",
        "cosh", "tanh", "asinh", "acosh", "atanh", "cot", "even", "factorial", "gamma", "lgamma",
        "gcd", "lcm", "nextafter", "signbit", "fdiv", "list_extract", "array_extract",
        "array_length", "list_count", "list_contains", "array_contains", "list_has"};
    return NameInList(lname, kNames, sizeof(kNames) / sizeof(kNames[0]));
}

bool IsTzDependentExtractPartName(const std::string &lname) {
    static const char *const kParts[] = {
        "year", "quarter", "month", "day", "dayofmonth", "hour", "minute", "second", "millisecond",
        "milliseconds", "microsecond", "microseconds", "dow", "dayofweek", "weekday", "isodow",
        "doy", "dayofyear", "week", "weekofyear", "isoyear", "yearweek", "decade", "century",
        "millennium", "julian", "era"};
    return NameInList(lname, kParts, sizeof(kParts) / sizeof(kParts[0]));
}

bool TypesMatchNonVarcharVmDType(const LogicalType &a, const LogicalType &b) {
    TenzzaDType adt = TENZZA_DTYPE_I64, bdt = TENZZA_DTYPE_I64;
    uint8_t aw = 0u, as = 0u, bw = 0u, bs = 0u;
    if (a.id() == LogicalTypeId::VARCHAR || b.id() == LogicalTypeId::VARCHAR ||
        !ExprProgramLowerer::TryMapLogicalTypeToDType(a, adt, aw, as) ||
        !ExprProgramLowerer::TryMapLogicalTypeToDType(b, bdt, bw, bs) || adt != bdt) return false;
    return a.id() != LogicalTypeId::DECIMAL || (b.id() == LogicalTypeId::DECIMAL && as == bs);
}

DeviceColumn MakeFlatDictEntriesViewCol(const DeviceColumn &td, int32_t dev) {
    DeviceColumn d; d.logical_type = td.logical_type; d.dtype = TENZZA_DTYPE_VARCHAR; d.row_count = td.dict_cardinality;
    d.byte_count = td.byte_count; d.has_nulls = !td.dict_valid_bits.Empty(); d.device_id = dev; d.storage_kind = TENZZA_STORAGE_FLAT;
    d.data = td.data.Share(); d.offsets = td.offsets.Share(); d.lengths = td.lengths.Share();
    if (!td.dict_valid_bits.Empty()) d.valid_bits = td.dict_valid_bits.Share();
    if (d.row_count > 0ULL && d.lengths.Empty() && !d.offsets.Empty()) EnsureVarcharLengthsOnGpu(d, dev);
    return d;
}
DeviceColumn RewrapTransientDict(const DeviceColumn &dict_tpl, DeviceBuffer codes, const uint32_t *bcodes,
                                 DeviceBuffer vbits, const uint64_t *bvbits, uint64_t rc, bool row_hn, const LogicalType &out_lt) {
    DeviceColumn o; o.logical_type = out_lt; o.dtype = TENZZA_DTYPE_VARCHAR; o.row_count = rc;
    o.byte_count = dict_tpl.byte_count; o.device_id = dict_tpl.device_id; o.storage_kind = TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT;
    o.data = dict_tpl.data.Share(); o.offsets = dict_tpl.offsets.Share(); o.lengths = dict_tpl.lengths.Share();
    o.dict_valid_bits = dict_tpl.IsTransientDict() ? dict_tpl.dict_valid_bits.Share() : dict_tpl.valid_bits.Share();
    o.dict_cardinality = dict_tpl.dict_cardinality; o.dict_codes = std::move(codes); o.borrowed_dict_codes = bcodes;
    o.valid_bits = std::move(vbits); o.borrowed_valid_bits = bvbits; o.dict_is_canonical = false; o.dict_is_sorted_lex = false;
    o.has_nulls = row_hn || !o.dict_valid_bits.Empty(); return o;
}
DeviceColumn GatherDictLutWithRowValidity(ExecRuntimeState &state, const DeviceColumn &lut, const DeviceColumn &td, const LogicalType &out_lt) {
    DeviceColumn out = GatherColumn(lut, reinterpret_cast<const int32_t *>(td.DictCodesPtr()), td.row_count, true, state.device_id);
    state.RecordKernelLaunch(1ULL); out.logical_type = out_lt;
    if (td.has_nulls && !td.valid_bits.Empty()) {
        out.valid_bits = (out.has_nulls && !out.valid_bits.Empty()) ? IntersectBitmasksOnGpu(out.valid_bits, td.valid_bits, td.row_count, state.device_id) : td.valid_bits.Share();
        out.has_nulls = true;
    }
    return out;
}
bool CanRunDictUnaryInClosure(const fused_stage_op::StringExecPolicy &sp, const DeviceColumn &c) {
    return !sp.force_flat_str && c.IsTransientDict() && c.DictCodesPtr() != nullptr && (c.borrowed_valid_bits == nullptr || !c.valid_bits.Empty()) && c.dict_cardinality <= c.row_count && c.dict_cardinality <= 262144u;
}
DeviceColumn WrapCodesAsU32Col(const DeviceColumn &td) {
    DeviceColumn c; c.logical_type = LogicalType::UINTEGER; c.dtype = TENZZA_DTYPE_U32; c.row_count = td.row_count; c.device_id = td.device_id;
    c.storage_kind = TENZZA_STORAGE_FLAT; c.data = td.dict_codes.Share(); c.valid_bits = td.valid_bits.Share(); c.has_nulls = td.has_nulls && !td.valid_bits.Empty(); return c;
}
bool SameOwnedTransientDict(const DeviceColumn &a, const DeviceColumn &b, const LogicalType &out_lt) {
    return a.IsTransientDict() && b.IsTransientDict() && a.logical_type == out_lt && b.logical_type == out_lt &&
           !a.dict_codes.Empty() && !b.dict_codes.Empty() && (a.borrowed_valid_bits == nullptr || !a.valid_bits.Empty()) &&
           (b.borrowed_valid_bits == nullptr || !b.valid_bits.Empty()) && a.data.AllocId() != 0ULL && a.data.AllocId() == b.data.AllocId() &&
           a.offsets.AllocId() == b.offsets.AllocId() && a.dict_cardinality == b.dict_cardinality && a.dict_valid_bits.AllocId() == b.dict_valid_bits.AllocId();
}

const DeviceColumn *PrepareStringOpSource(ExecRuntimeState &state, const fused_stage_op::StringExecPolicy &sp,
                                          const DeviceColumn &src_col, DeviceColumn &flat_holder, bool &is_comp) {
    const DeviceColumn *eff = &src_col;
    if ((sp.force_flat_str && src_col.IsStoreRef()) || src_col.IsIndexedStoreRef() || src_col.IsTransientDict()) {
        flat_holder = MaterializeStoreRefToFlatOnGpu(src_col, state.device_id);
        eff = &flat_holder;
    }
    is_comp = eff->IsDirectStoreRef() &&
              (eff->storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF ||
               eff->storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF);
    return eff;
}

uint64_t ComputeInitialStringOutCap(const DeviceColumn &eff_src, bool is_comp, TenzzaDType out_dt, uint64_t per_row) {
    if (out_dt != TENZZA_DTYPE_VARCHAR) return 0ULL;
    if (is_comp && eff_src.byte_count == 0ULL) {
        return std::min<uint64_t>(1024ULL << 20, std::max<uint64_t>(4096ULL, eff_src.row_count * per_row));
    }
    return std::max<uint64_t>(16ULL, eff_src.byte_count);
}

bool IsAssertZeroUnexpectedHostScalarEnabled() {
    const char *env = std::getenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR");
    return env && env[0] != '\0' && env[0] != '0';
}

bool IsThrowOnlyNativeGpuHostReproLeaf(const Expression &expr) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_CAST) return !expr.Cast<BoundCastExpression>().try_cast;
    if (cls == ExpressionClass::BOUND_FUNCTION) {
        static const char *const kThrowNames[] = {
            "error", "format", "printf", "timezone", "make_timestamptz", "strptime", "chr", "lpad",
            "rpad", "from_hex", "from_base64", "unbin", "decode", "url_decode", "to_base",
            "make_date", "make_timestamp", "make_timestamp_ns", "make_time", "like_escape",
            "not_like_escape", "ilike_escape", "not_ilike_escape", "regexp_matches",
            "regexp_full_match", "regexp_extract", "regexp_replace"};
        return NameInList(CanonicalFuncName(expr.Cast<BoundFunctionExpression>()), kThrowNames,
                          sizeof(kThrowNames) / sizeof(kThrowNames[0]));
    }
    return false;
}

uint32_t ComputeVmProgFlags(TenzzaDType d0, TenzzaDType d1, TenzzaDType out_dt) {
    return ((d0 == TENZZA_DTYPE_I128 || d1 == TENZZA_DTYPE_I128 || out_dt == TENZZA_DTYPE_I128)
                ? static_cast<uint32_t>(TENZZA_EXPR_PROG_FLAG_USES_INT128) : 0u) |
           ((out_dt == TENZZA_DTYPE_VARCHAR) ? static_cast<uint32_t>(TENZZA_EXPR_PROG_FLAG_PRODUCES_VARCHAR) : 0u);
}

} // namespace

const StringExprEngineApiTable &RequireStringExprApi() {
    const StringExprEngineApiTable &api = GetStringExprEngineApi();
    if (!api.library_loaded || !api.expr_eval_vm || !api.expr_eval_microtile || !api.string_eval_flat) {
        throw NotImplementedException("Native GPU expr/string engine symbols unavailable in libtenzza_engine.so");
    }
    return api;
}

void SetInstr(TenzzaExprInstr &ins, uint8_t opcode, uint8_t dst, uint8_t s0, uint8_t s1, uint8_t s2,
              uint8_t rtype, uint8_t flags, uint8_t aux_u8, int64_t imm_i64, uint64_t imm_u64) {
    std::memset(&ins, 0, sizeof(ins));
    ins.opcode = opcode; ins.dst_reg = dst; ins.src0_reg = s0; ins.src1_reg = s1; ins.src2_reg = s2;
    ins.result_type = rtype; ins.flags = flags; ins.aux_u8 = aux_u8; ins.imm_i64 = imm_i64; ins.imm_u64 = imm_u64;
}

bool IsSignedIntOrDecimalType(const LogicalType &t) {
    const LogicalTypeId id = t.id();
    return id == LogicalTypeId::TINYINT || id == LogicalTypeId::SMALLINT || id == LogicalTypeId::INTEGER ||
           id == LogicalTypeId::BIGINT || id == LogicalTypeId::HUGEINT || id == LogicalTypeId::DECIMAL;
}

bool IsAnyIntOrDecimalType(const LogicalType &t) {
    const LogicalTypeId id = t.id();
    return IsSignedIntOrDecimalType(t) || id == LogicalTypeId::UTINYINT ||
           id == LogicalTypeId::USMALLINT || id == LogicalTypeId::UINTEGER || id == LogicalTypeId::UBIGINT;
}

bool RequiresRecursiveGpuEval(const Expression &expr) {
    if (expr.return_type.id() == LogicalTypeId::SQLNULL || expr.return_type.IsNested()) return true;
    auto any_child = [](const Expression &e) {
        bool found = false;
        ExpressionIterator::EnumerateChildren(e, [&](const Expression &ch) {
            if (!found && RequiresRecursiveGpuEval(ch)) found = true;
        });
        return found;
    };
    switch (expr.GetExpressionClass()) {
    case ExpressionClass::BOUND_CAST: {
        const BoundCastExpression &ce = expr.Cast<BoundCastExpression>();
        if (!ce.child) return true;
        if (ce.child->return_type.id() == LogicalTypeId::SQLNULL &&
            ce.child->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
            ResolveColumnType(ce.return_type).Supported()) return false;
        uint64_t meta = 0u;
        return !PlanGpuCast(ce.child->return_type, ce.return_type, meta) || RequiresRecursiveGpuEval(*ce.child);
    }
    case ExpressionClass::BOUND_FUNCTION: {
        const BoundFunctionExpression &fn = expr.Cast<BoundFunctionExpression>();
        const std::string lname = CanonicalFuncName(fn);
        if (IsUnconditionallyRecursiveFunc(lname)) return true;
        if ((lname == "greatest" || lname == "least") &&
            (fn.return_type.id() == LogicalTypeId::VARCHAR || fn.return_type.id() == LogicalTypeId::HUGEINT ||
             (fn.return_type.id() == LogicalTypeId::DECIMAL && DecimalType::GetWidth(fn.return_type) > 18u))) return true;
        if (lname == "length" && !fn.children.empty() && fn.children[0] &&
            fn.children[0]->return_type.id() == LogicalTypeId::LIST) return true;
        if ((lname == "floor" || lname == "ceil" || lname == "trunc" || lname == "round" || lname == "sign") &&
            !fn.children.empty() && fn.children[0] &&
            (fn.children[0]->return_type.id() == LogicalTypeId::DECIMAL ||
             fn.children[0]->return_type.id() == LogicalTypeId::HUGEINT ||
             fn.children[0]->return_type.id() == LogicalTypeId::UHUGEINT ||
             fn.children[0]->return_type.IsIntegral() ||
             (lname == "round" && fn.children.size() == 2u && fn.children[1] &&
              fn.children[1]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT))) return true;
        if (((lname == "+" || lname == "-") && fn.children.size() == 2u && fn.children[0] && fn.children[1] &&
             (fn.children[0]->return_type.id() == LogicalTypeId::INTERVAL ||
              fn.children[1]->return_type.id() == LogicalTypeId::INTERVAL)) ||
            (!fn.children.empty() && fn.children.back() &&
             fn.children.back()->return_type.id() == LogicalTypeId::INTERVAL)) return true;
        if (lname == "regexp_replace") {
            bool pn = false, rn = false; std::string p, r; TenzzaDelimitedCaptureSpec cs;
            if (!(fn.children.size() == 3u && fn.children[0] && fn.children[1] && fn.children[2] &&
                  (fn.children[0]->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF ||
                   fn.children[0]->GetExpressionClass() == ExpressionClass::BOUND_REF) &&
                  ExtractConstVarcharValue(*fn.children[1], pn, p) && ExtractConstVarcharValue(*fn.children[2], rn, r) &&
                  !pn && !rn && ParseAnchoredDelimitedCapture(p, r, cs))) return true;
        }
        if ((lname == "~~*" || lname == "!~~*" || lname == "ilike_escape" || lname == "not_ilike_escape") &&
            fn.children.size() >= 2u && fn.children[1]) {
            bool pn = false; std::string pat;
            if (ExtractConstVarcharValue(*fn.children[1], pn, pat) && !pn && PatternHasNonAsciiBytes(pat)) return true;
        }
        if ((lname == "prefix" || lname == "suffix" || lname == "contains") && fn.children.size() == 2u &&
            fn.children[0] && fn.children[1] && fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
            fn.children[1]->return_type.id() == LogicalTypeId::VARCHAR) {
            bool rn = false; std::string rlit;
            if (!ExtractConstVarcharValue(*fn.children[1], rn, rlit)) return true;
        }
        if ((lname == "~~" || lname == "!~~" || lname == "~~*" || lname == "!~~*" || lname == "like_escape" ||
             lname == "not_like_escape" || lname == "ilike_escape" || lname == "not_ilike_escape" ||
             lname == "prefix" || lname == "suffix" || lname == "contains" || lname == "strlen" ||
             lname == "octet_length" || lname == "length") && !fn.children.empty() && fn.children[0] &&
            fn.children[0]->return_type.id() == LogicalTypeId::VARCHAR) {
            const ExpressionClass c0 = fn.children[0]->GetExpressionClass();
            if (c0 != ExpressionClass::BOUND_COLUMN_REF && c0 != ExpressionClass::BOUND_REF) return true;
        }
        if (fn.return_type.id() == LogicalTypeId::HUGEINT && lname != "__internal_decompress_integral_hugeint") {
            const bool u_ok = fn.children.size() == 1u && fn.children[0] &&
                              fn.children[0]->return_type.id() == LogicalTypeId::HUGEINT && (lname == "-" || lname == "abs");
            const bool b_ok = fn.children.size() == 2u && fn.children[0] && fn.children[1] &&
                              fn.children[0]->return_type.id() == LogicalTypeId::HUGEINT &&
                              fn.children[1]->return_type.id() == LogicalTypeId::HUGEINT &&
                              (lname == "+" || lname == "-" || lname == "*");
            if (!u_ok && !b_ok) return true;
        }
        if ((lname == "date_trunc" || lname == "datetrunc" || lname == "date_part" ||
             lname == "datepart" || lname == "extract") && fn.children.size() == 2u && fn.children[0] &&
            fn.children[1] && fn.children[1]->return_type.id() == LogicalTypeId::TIMESTAMP_TZ) {
            bool un = false; std::string us;
            if (!ExtractConstVarcharValue(*fn.children[0], un, us) || un) return true;
            const std::string nu = expr_lower_detail::NormalizeDatePartUnit(us);
            if (!((lname == "date_trunc" || lname == "datetrunc") ? (nu == "millisecond" || nu == "microsecond")
                                                                  : (nu == "epoch"))) return true;
        }
        if (fn.children.size() == 1u && fn.children[0] &&
            fn.children[0]->return_type.id() == LogicalTypeId::TIMESTAMP_TZ && IsTzDependentExtractPartName(lname)) {
            return true;
        }
        return any_child(expr);
    }
    case ExpressionClass::BOUND_COMPARISON: {
        const BoundComparisonExpression &cmp = expr.Cast<BoundComparisonExpression>();
        if ((cmp.GetExpressionType() == ExpressionType::COMPARE_DISTINCT_FROM ||
             cmp.GetExpressionType() == ExpressionType::COMPARE_NOT_DISTINCT_FROM) &&
            (!cmp.left || !cmp.right || cmp.left->return_type.id() == LogicalTypeId::SQLNULL ||
             cmp.right->return_type.id() == LogicalTypeId::SQLNULL ||
             !TypesMatchNonVarcharVmDType(cmp.left->return_type, cmp.right->return_type))) return true;
        return any_child(expr);
    }
    case ExpressionClass::BOUND_OPERATOR: {
        const BoundOperatorExpression &op = expr.Cast<BoundOperatorExpression>();
        if (op.GetExpressionType() == ExpressionType::OPERATOR_COALESCE && IsSplitPartCoalescePattern(op)) return true;
        if (op.GetExpressionType() == ExpressionType::COMPARE_IN ||
            op.GetExpressionType() == ExpressionType::COMPARE_NOT_IN) {
            bool fuse = op.children.size() >= 2u && op.children.size() <= 9u && op.children[0] &&
                        op.children[0]->return_type.id() != LogicalTypeId::SQLNULL &&
                        TypesMatchNonVarcharVmDType(op.children[0]->return_type, op.children[0]->return_type);
            for (size_t i = 1u; fuse && i < op.children.size(); ++i) {
                if (!op.children[i] || (op.children[i]->return_type.id() != LogicalTypeId::SQLNULL &&
                                        !TypesMatchNonVarcharVmDType(op.children[0]->return_type, op.children[i]->return_type))) {
                    fuse = false;
                }
            }
            if (!fuse) return true;
        }
        return any_child(expr);
    }
    case ExpressionClass::BOUND_CASE: {
        const BoundCaseExpression &ce = expr.Cast<BoundCaseExpression>();
        if (ce.return_type.id() == LogicalTypeId::VARCHAR) {
            bool ok = !ce.IsVolatile(); size_t cnt = 0u, bytes = 0u;
            auto chk = [&](const Expression &arm) {
                if (arm.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) return false;
                const Value &v = arm.Cast<BoundConstantExpression>().value;
                if (v.IsNull()) return true;
                if (v.type().id() != LogicalTypeId::VARCHAR) return false;
                return (++cnt <= TENZZA_EXPR_MAX_CONST_STRINGS) &&
                       ((bytes += StringValue::Get(v).size()) <= TENZZA_EXPR_CONST_STRING_POOL_BYTES);
            };
            for (size_t i = 0u; ok && i < ce.case_checks.size(); ++i) {
                if (!ce.case_checks[i].then_expr || !chk(*ce.case_checks[i].then_expr)) ok = false;
            }
            if (ok && ce.else_expr && !chk(*ce.else_expr)) ok = false;
            if (!ok) return true;
        }
        return any_child(expr);
    }
    case ExpressionClass::BOUND_CONJUNCTION:
    case ExpressionClass::BOUND_BETWEEN:
        return any_child(expr);
    default: return false;
    }
}

DeviceColumn EvaluateStringOpOnGpu(ExecRuntimeState &state, const LoweredStringOp &op, const DeviceColumn &src_col) {
    if (op.like_desc.collation_is_non_binary || op.slice_desc.collation_is_non_binary) throw NotImplementedException("NON_BINARY_COLLATION in string operation");
    if (src_col.dtype != TENZZA_DTYPE_VARCHAR) throw InternalException("EvaluateStringOpOnGpu requires VARCHAR input column");
    const StringExprEngineApiTable &api = RequireStringExprApi();
    const bool is_len = (op.op_kind == TENZZA_STR_OP_STRLEN_BYTES || op.op_kind == TENZZA_STR_OP_LENGTH_UTF8);
    const bool is_str = (op.op_kind == TENZZA_STR_OP_SUBSTRING_UTF8 || op.op_kind == TENZZA_STR_OP_HOST_EXTRACT);
    const LogicalType out_lt = is_len ? LogicalType::BIGINT : (is_str ? LogicalType::VARCHAR : LogicalType::BOOLEAN);
    const TenzzaDType out_dt = is_len ? TENZZA_DTYPE_I64 : (is_str ? TENZZA_DTYPE_VARCHAR : TENZZA_DTYPE_BOOL);
    if (src_col.row_count == 0ULL) return AllocateDeviceColumn(out_lt, out_dt, 0ULL, 0ULL, true, state.device_id);
    TenzzaLikePatternDesc ld = op.BuildLikeDesc();
    if (op.op_kind == TENZZA_STR_OP_NEQ) ld.negated = 0u;
    const TenzzaLikePatternDesc *pp = op.has_like_desc ? &ld : nullptr;
    const TenzzaStringSliceDesc *sp_ptr = op.has_slice_desc ? &op.slice_desc : nullptr;
    DeviceColumn fast_res;
    if (op.has_like_desc && op.like_desc.case_insensitive && PatternHasNonAsciiBytes(op.pattern_storage) &&
        EvalNonAsciiIlikeLoweredOpOnGpu(state, src_col, op, fast_res)) return fast_res;
    const fused_stage_op::FusedStageExecContext sc(state);
    const fused_stage_op::StringExecPolicy sp = fused_stage_op::ResolveStringExecPolicy(sc);
    if (CanRunDictUnaryInClosure(sp, src_col)) {
        if (src_col.dict_cardinality == 0u) return MakeAllNullColumnOnGpu(out_lt, src_col.row_count, state.device_id);
        DeviceColumn dict_flat = MakeFlatDictEntriesViewCol(src_col, state.device_id);
        DeviceColumn dict_res = EvaluateStringOpOnGpu(state, op, dict_flat);
        if (!is_str) return GatherDictLutWithRowValidity(state, dict_res, src_col, out_lt);
        dict_res.dict_cardinality = src_col.dict_cardinality;
        return RewrapTransientDict(dict_res, src_col.dict_codes.Share(), src_col.borrowed_dict_codes, src_col.valid_bits.Share(), src_col.borrowed_valid_bits, src_col.row_count, src_col.has_nulls || dict_res.has_nulls, out_lt);
    }
    DeviceColumn flat_h, out_col; bool is_comp = false;
    const DeviceColumn *eff = PrepareStringOpSource(state, sp, src_col, flat_h, is_comp);
    const uint64_t pr = (op.op_kind == TENZZA_STR_OP_SUBSTRING_UTF8 && op.has_slice_desc && op.slice_desc.slice_len >= 0LL)
                            ? std::min<uint64_t>(256ULL, static_cast<uint64_t>(op.slice_desc.slice_len) * 4ULL) : 16ULL;
    const bool want_cap = (op.op_kind == TENZZA_STR_OP_HOST_EXTRACT && op.has_capture_spec);
    const int32_t rc = fused_stage_op::RunStringOpWithResizeLoop(
        state, *eff, is_comp, out_lt, out_dt, ComputeInitialStringOutCap(*eff, is_comp, out_dt, pr),
        "EvaluateStringOpOnGpu", [&](const TenzzaColumnView &sv, TenzzaColumnView &dv) -> int32_t {
            if (is_comp) {
                if (want_cap) { if (!api.string_eval_compressed_capture) throw NotImplementedException("tenzza_string_eval_compressed_capture unavailable");
                                return api.string_eval_compressed_capture(&sv, op.op_kind, pp, sp_ptr, &op.capture_spec, &dv, state.device_id); }
                if (!api.string_eval_compressed) throw NotImplementedException("tenzza_string_eval_compressed unavailable");
                return api.string_eval_compressed(&sv, op.op_kind, pp, sp_ptr, &dv, state.device_id);
            }
            if (want_cap) { if (!api.string_eval_flat_capture) throw NotImplementedException("tenzza_string_eval_flat_capture unavailable");
                            return api.string_eval_flat_capture(&sv, op.op_kind, pp, sp_ptr, &op.capture_spec, &dv, state.device_id); }
            return api.string_eval_flat(&sv, op.op_kind, pp, sp_ptr, &dv, state.device_id);
        }, out_col);
    if (rc == TENZZA_STRING_ERR_UNSUPPORTED_OP) MapStringEngineStatusToDuckDBException(rc, "EvaluateStringOpOnGpu");
    if (rc != TENZZA_STRING_OK) throw InternalException("EvaluateStringOpOnGpu failed after resize");
    return out_col;
}

bool EvalExtendedStringOpOnGpu(ExecRuntimeState &state, int32_t op_code, const DeviceColumn &src_col,
                                      const TenzzaLikePatternDesc *pat_ptr, const LogicalType &out_ltype,
                                      TenzzaDType out_dtype, DeviceColumn &out_col) {
    CheckNonBinaryCollationInTypeOrThrow(src_col.logical_type); CheckNonBinaryCollationInTypeOrThrow(out_ltype);
    if (pat_ptr && pat_ptr->collation_is_non_binary) throw NotImplementedException("NON_BINARY_COLLATION in string operation");
    if (src_col.dtype != TENZZA_DTYPE_VARCHAR) throw InternalException("EvalExtendedStringOpOnGpu requires VARCHAR input column");
    const StringExprEngineApiTable &api = RequireStringExprApi();
    if (src_col.row_count == 0ULL) { out_col = AllocateDeviceColumn(out_ltype, out_dtype, 0ULL, 0ULL, true, state.device_id); return true; }
    const fused_stage_op::FusedStageExecContext sc(state);
    const fused_stage_op::StringExecPolicy sp = fused_stage_op::ResolveStringExecPolicy(sc);
    if (CanRunDictUnaryInClosure(sp, src_col)) {
        if (src_col.dict_cardinality == 0u) { out_col = MakeAllNullColumnOnGpu(out_ltype, src_col.row_count, state.device_id); return true; }
        DeviceColumn dict_flat = MakeFlatDictEntriesViewCol(src_col, state.device_id), dict_res;
        if (EvalExtendedStringOpOnGpu(state, op_code, dict_flat, pat_ptr, out_ltype, out_dtype, dict_res)) {
            if (out_dtype == TENZZA_DTYPE_VARCHAR) {
                dict_res.dict_cardinality = src_col.dict_cardinality;
                out_col = RewrapTransientDict(dict_res, src_col.dict_codes.Share(), src_col.borrowed_dict_codes, src_col.valid_bits.Share(), src_col.borrowed_valid_bits, src_col.row_count, src_col.has_nulls || dict_res.has_nulls, out_ltype);
            } else out_col = GatherDictLutWithRowValidity(state, dict_res, src_col, out_ltype);
            return true;
        }
    }
    DeviceColumn flat_h; bool is_comp = false;
    const DeviceColumn *eff = PrepareStringOpSource(state, sp, src_col, flat_h, is_comp);
    return fused_stage_op::RunStringOpWithResizeLoop(
               state, *eff, is_comp, out_ltype, out_dtype, ComputeInitialStringOutCap(*eff, is_comp, out_dtype, 16ULL),
               "EvalExtendedStringOpOnGpu", [&](const TenzzaColumnView &sv, TenzzaColumnView &dv) -> int32_t {
                   return is_comp ? (api.string_eval_compressed ? api.string_eval_compressed(&sv, op_code, pat_ptr, nullptr, &dv, state.device_id)
                                                                : TENZZA_STRING_ERR_UNSUPPORTED_OP)
                                  : api.string_eval_flat(&sv, op_code, pat_ptr, nullptr, &dv, state.device_id);
               }, out_col) == TENZZA_STRING_OK;
}

DeviceColumn EvaluateLeafNodeViaDuckDB(ExecRuntimeState &state, const Expression &orig_expr,
                                       const std::vector<const DeviceColumn *> &child_cols,
                                       const std::vector<LogicalType> &child_types, uint64_t row_count_hint) {
    const bool azh = IsAssertZeroUnexpectedHostScalarEnabled();
    const uint64_t total_rows = child_cols.empty() ? row_count_hint : child_cols[0]->row_count;
    TenzzaDType out_dt = TENZZA_DTYPE_I64;
    if (!TryMapLogicalTypeToBridgeDType(orig_expr.return_type, out_dt)) {
        if (azh) throw InternalException("[TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR] Unsupported expression return type: " + orig_expr.return_type.ToString() + " (" + orig_expr.ToString() + ")");
        throw NotImplementedException("Unsupported expression return type: " + orig_expr.return_type.ToString());
    }
    if (total_rows == 0ULL) return AllocateDeviceColumn(orig_expr.return_type, out_dt, 0ULL, 0ULL, true, state.device_id);

    bool throw_repro = false;
    if (azh) {
        plan::ExprCapabilityOptions co; co.reject_volatile = false; std::string rsn;
        const plan::ExprGpuCapability cap = plan::ClassifyExprLeafCapability(orig_expr, &rsn, co);
        if (cap == plan::ExprGpuCapability::ALLOWED_MASKED_HOST ||
            (cap == plan::ExprGpuCapability::UNSUPPORTED && dyn_dispatch::IsInsideAllowedMaskedTryHostScope(state))) {
        } else if (cap == plan::ExprGpuCapability::NATIVE_GPU && IsThrowOnlyNativeGpuHostReproLeaf(orig_expr)) {
            throw_repro = true;
        } else {
            throw InternalException("[TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR] Unexpected host scalar evaluation of " +
                                    std::string(cap == plan::ExprGpuCapability::NATIVE_GPU ? "NATIVE_GPU" : "UNSUPPORTED") +
                                    " leaf: " + orig_expr.ToString() + (rsn.empty() ? "" : (" (" + rsn + ")")));
        }
    }
    if (!throw_repro) state.stats.host_scalar_rows += total_rows;
    unique_ptr<Expression> leaf = orig_expr.Copy();
    if (leaf->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
        leaf->Cast<BoundCastExpression>().child = make_uniq<BoundReferenceExpression>(child_types[0], 0);
    } else if (leaf->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
        BoundFunctionExpression &fn = leaf->Cast<BoundFunctionExpression>();
        for (size_t i = 0u; i < fn.children.size() && i < child_types.size(); ++i) {
            fn.children[i] = make_uniq<BoundReferenceExpression>(child_types[i], i);
        }
    } else {
        if (azh) throw InternalException("[TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR] Unsupported leaf expression class: " + orig_expr.ToString());
        throw NotImplementedException("Unsupported leaf expression class: " + orig_expr.ToString());
    }
    return dyn_dispatch::ExecuteHostExprSlabsOnDuckDb(state, *leaf, child_cols, child_types, total_rows, throw_repro);
}

bool ResolveFilterSurvivingRowsOnGpu(ExecRuntimeState &state, const DeviceTable &input, DeviceBuffer &owned_ids,
                                     const uint32_t *&ids_ptr, uint64_t &surviving_out) {
    return fused_stage_op::ResolveActiveFilterRowIdsOnGpu(state, input, owned_ids, ids_ptr, surviving_out,
                                                          "masked fallback row selection");
}

DeviceColumn ScatterCompactedColumnToMaskOnGpu(ExecRuntimeState &state, const DeviceColumn &compacted,
                                               const DeviceBuffer &filter_bitmask, uint64_t total_rows) {
    const int32_t dev = state.device_id;
    if (total_rows == 0ULL) return AllocateDeviceColumn(compacted.logical_type, compacted.dtype, 0ULL, 0ULL, true, dev);
    if (total_rows > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        throw OutOfRangeException("Masked scatter exceeds 32-bit row index range");
    }
    DeviceColumn bh = AllocateDeviceColumn(LogicalType::UTINYINT, TENZZA_DTYPE_U8, total_rows, 0ULL, false, dev);
    bh.data.Memset(0, total_rows); bh.valid_bits = filter_bitmask.Share(); bh.has_nulls = true;
    DeviceColumn mask = EvalUnaryVmOp(state, TENZZA_EOP_IS_NOT_NULL, bh, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL);
    DeviceColumn flags = CastColumnOnGpu(state, mask, LogicalType::INTEGER);
    DeviceColumn rank = AllocateDeviceColumn(LogicalType::INTEGER, TENZZA_DTYPE_I32, total_rows, 0ULL, false, dev);
    TenzzaColumnView iv = flags.MakeView(), ov = rank.MakeMutableView();
    CheckPrimStatus(GetPrimitivesApi().prefix_sum(&iv, nullptr, 1u, &ov, dev), "masked fallback scatter ranks");
    state.RecordKernelLaunch(1ULL); rank.has_nulls = false;
    DeviceColumn idx = EvalFusedSelectedBranchIndexOnGpu(state, mask, rank);
    DeviceColumn out = GatherColumn(compacted, idx.data.As<int32_t>(), total_rows, true, dev);
    state.RecordKernelLaunch(1ULL);
    return out;
}

DeviceColumn EvaluateLeafNodeViaDuckDBMasked(ExecRuntimeState &state, const DeviceTable &input,
                                             const Expression &orig_expr,
                                             const std::vector<const DeviceColumn *> &child_cols,
                                             const std::vector<LogicalType> &child_types) {
    if (!child_cols.empty() && child_cols[0]->row_count != input.row_count) {
        return EvaluateLeafNodeViaDuckDB(state, orig_expr, child_cols, child_types);
    }
    DeviceBuffer owned_ids; const uint32_t *ids_ptr = nullptr; uint64_t surv = input.row_count;
    if (!ResolveFilterSurvivingRowsOnGpu(state, input, owned_ids, ids_ptr, surv) || surv >= input.row_count) {
        return EvaluateLeafNodeViaDuckDB(state, orig_expr, child_cols, child_types, input.row_count);
    }
    if (surv == 0ULL) return MakeAllNullColumnOnGpu(orig_expr.return_type, input.row_count, state.device_id);
    std::vector<DeviceColumn> cc; std::vector<const DeviceColumn *> cp;
    cc.reserve(child_cols.size()); cp.reserve(child_cols.size());
    for (size_t c = 0u; c < child_cols.size(); ++c) {
        cc.push_back(GatherColumn(*child_cols[c], reinterpret_cast<const int32_t *>(ids_ptr), surv, false, state.device_id));
        state.RecordKernelLaunch(1ULL); cp.push_back(&cc.back());
    }
    owned_ids.Reset();
    DeviceColumn cr = EvaluateLeafNodeViaDuckDB(state, orig_expr, cp, child_types, surv);
    return ScatterCompactedColumnToMaskOnGpu(state, cr, input.filter_bitmask, input.row_count);
}

DeviceColumn EvalBinaryVmOp(ExecRuntimeState &state, TenzzaExprOp op, const DeviceColumn &lhs,
                            const DeviceColumn &rhs, const LogicalType &out_ltype, TenzzaDType out_dtype,
                            uint8_t flags, uint8_t aux_u8, uint64_t imm_u64, int64_t imm_i64) {
    if (op == TENZZA_EOP_COALESCE && SameOwnedTransientDict(lhs, rhs, out_ltype) && lhs.dict_valid_bits.Empty()) {
        if (!lhs.has_nulls && lhs.valid_bits.Empty()) return ShareColumn(lhs);
        DeviceColumn lu = WrapCodesAsU32Col(lhs), ru = WrapCodesAsU32Col(rhs);
        DeviceColumn lim = MakeConstantColumnOnGpu(Value::UINTEGER(lhs.dict_cardinality), LogicalType::UINTEGER, lhs.row_count, state.device_id);
        DeviceColumn mux = EvalCaseWhenVmOp(state, EvalBinaryVmOp(state, TENZZA_EOP_LESS_THAN, lu, lim, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL), lu, ru, LogicalType::UINTEGER);
        return RewrapTransientDict(lhs, std::move(mux.data), nullptr, std::move(mux.valid_bits), nullptr, mux.row_count, mux.has_nulls || rhs.has_nulls, out_ltype);
    }
    if (lhs.IsNativeNested() || rhs.IsNativeNested()) {
        if (op == TENZZA_EOP_COALESCE) {
            return MuxNativeNestedColumnsOnGpu(
                EvalUnaryVmOp(state, TENZZA_EOP_IS_NOT_NULL, lhs, LogicalType::BOOLEAN, TENZZA_DTYPE_BOOL),
                lhs, rhs, state.device_id);
        }
        DeviceColumn lk = lhs.IsNativeNested() ? EncodeNativeNestedSortKeyOnGpu(lhs, state.device_id) : ShareColumn(lhs);
        DeviceColumn rk = rhs.IsNativeNested() ? EncodeNativeNestedSortKeyOnGpu(rhs, state.device_id) : ShareColumn(rhs);
        return EvalBinaryVmOp(state, op, lk, rk, out_ltype, out_dtype, flags, aux_u8, imm_u64, imm_i64);
    }
    fused_stage_op::ExprProgBuilder b(2u, out_dtype, ComputeVmProgFlags(lhs.dtype, rhs.dtype, out_dtype));
    b.Col(0u, 0u, static_cast<uint8_t>(lhs.dtype)); b.Col(1u, 1u, static_cast<uint8_t>(rhs.dtype));
    b.Emit(static_cast<uint8_t>(op), 2u, 0u, 1u, 0u, static_cast<uint8_t>(out_dtype), flags, aux_u8, imm_i64, imm_u64);
    return RunCompiledProgramOnGpu(state, b.prog, {&lhs, &rhs}, out_ltype);
}

DeviceColumn EvalUnaryVmOp(ExecRuntimeState &state, TenzzaExprOp op, const DeviceColumn &src,
                           const LogicalType &out_ltype, TenzzaDType out_dtype, uint8_t flags,
                           uint8_t aux_u8, uint64_t imm_u64) {
    if (src.IsNativeNested() && (op == TENZZA_EOP_IS_NULL || op == TENZZA_EOP_IS_NOT_NULL)) {
        if (!src.has_nulls || !src.ValidBitsPtr()) {
            return MakeConstantColumnOnGpu(Value::BOOLEAN(op == TENZZA_EOP_IS_NOT_NULL), out_ltype, src.row_count, state.device_id);
        }
        DeviceColumn p = AllocateDeviceColumn(LogicalType::UTINYINT, TENZZA_DTYPE_U8, src.row_count, 0ULL, false, state.device_id);
        p.valid_bits = src.valid_bits.Share(); p.borrowed_valid_bits = src.borrowed_valid_bits; p.has_nulls = true;
        return EvalUnaryVmOp(state, op, p, out_ltype, out_dtype, flags, aux_u8, imm_u64);
    }
    fused_stage_op::ExprProgBuilder b(1u, out_dtype, ComputeVmProgFlags(src.dtype, src.dtype, out_dtype));
    b.Col(0u, 0u, static_cast<uint8_t>(src.dtype));
    b.Emit(static_cast<uint8_t>(op), 1u, 0u, 0u, 0u, static_cast<uint8_t>(out_dtype), flags, aux_u8, 0LL, imm_u64);
    return RunCompiledProgramOnGpu(state, b.prog, {&src}, out_ltype);
}

DeviceColumn EvalCaseWhenVmOp(ExecRuntimeState &state, const DeviceColumn &cond_col, const DeviceColumn &then_col,
                              const DeviceColumn &else_col, const LogicalType &out_ltype) {
    if (then_col.IsNativeNested() || else_col.IsNativeNested()) {
        return MuxNativeNestedColumnsOnGpu(cond_col, then_col, else_col, state.device_id);
    }
    if (SameOwnedTransientDict(then_col, else_col, out_ltype)) {
        DeviceColumn tu = WrapCodesAsU32Col(then_col), eu = WrapCodesAsU32Col(else_col);
        DeviceColumn mux = EvalCaseWhenVmOp(state, cond_col, tu, eu, LogicalType::UINTEGER);
        return RewrapTransientDict(then_col, std::move(mux.data), nullptr, std::move(mux.valid_bits), nullptr, mux.row_count, mux.has_nulls || then_col.has_nulls || else_col.has_nulls, out_ltype);
    }
    fused_stage_op::ExprProgBuilder b(3u, then_col.dtype, ComputeVmProgFlags(then_col.dtype, else_col.dtype, then_col.dtype));
    b.Col(0u, 0u, TENZZA_DTYPE_BOOL);
    b.Col(1u, 1u, static_cast<uint8_t>(then_col.dtype));
    b.Col(2u, 2u, static_cast<uint8_t>(else_col.dtype));
    b.Emit(TENZZA_EOP_CASE_WHEN, 3u, 0u, 1u, 2u, static_cast<uint8_t>(then_col.dtype));
    return RunCompiledProgramOnGpu(state, b.prog, {&cond_col, &then_col, &else_col}, out_ltype);
}

DeviceColumn EvalCaseWhenVarcharLitVmOp(ExecRuntimeState &state, const DeviceColumn &cond_col,
                                        const DeviceColumn *col_branch_or_null, bool lit_on_then,
                                        bool lit_is_null, const std::string &lit_str, bool other_is_lit,
                                        bool other_lit_is_null, const std::string &other_lit_str,
                                        const LogicalType &out_ltype) {
    if (!other_is_lit && col_branch_or_null && col_branch_or_null->IsTransientDict() && !col_branch_or_null->dict_codes.Empty() &&
        (col_branch_or_null->borrowed_valid_bits == nullptr || !col_branch_or_null->valid_bits.Empty()) &&
        col_branch_or_null->logical_type == out_ltype && col_branch_or_null->dict_cardinality > 0u && col_branch_or_null->dict_cardinality < 262144u) {
        const DeviceColumn &td = *col_branch_or_null;
        DeviceColumn col_u32 = WrapCodesAsU32Col(td);
        if (lit_is_null) {
            DeviceColumn nu = MakeAllNullColumnOnGpu(LogicalType::UINTEGER, td.row_count, state.device_id);
            DeviceColumn mux = EvalCaseWhenVmOp(state, cond_col, lit_on_then ? nu : col_u32, lit_on_then ? col_u32 : nu, LogicalType::UINTEGER);
            return RewrapTransientDict(td, std::move(mux.data), nullptr, std::move(mux.valid_bits), nullptr, mux.row_count, mux.has_nulls || td.has_nulls, out_ltype);
        }
        DeviceTable dt, lt_tbl; dt.row_count = td.dict_cardinality; dt.device_id = state.device_id; dt.columns.push_back(MakeFlatDictEntriesViewCol(td, state.device_id));
        lt_tbl.row_count = 1ULL; lt_tbl.device_id = state.device_id; lt_tbl.columns.push_back(MakeConstantColumnOnGpu(Value(lit_str), out_ltype, 1ULL, state.device_id));
        auto noop_cast = [](const DeviceColumn &c, const LogicalType &) -> DeviceColumn { return ShareColumn(c); };
        DeviceTable ext = table_concat_bridge::ConcatTwoTablesOnGpu(state.device_id, dt, lt_tbl, vector<LogicalType>(1u, out_ltype), vector<ColumnBinding>(1u, ColumnBinding(0, 0)), noop_cast);
        DeviceColumn lc = MakeConstantColumnOnGpu(Value::UINTEGER(td.dict_cardinality), LogicalType::UINTEGER, td.row_count, state.device_id);
        DeviceColumn mux = EvalCaseWhenVmOp(state, cond_col, lit_on_then ? lc : col_u32, lit_on_then ? col_u32 : lc, LogicalType::UINTEGER);
        DeviceColumn tpl = std::move(ext.columns[0]); tpl.dict_cardinality = td.dict_cardinality + 1u;
        return RewrapTransientDict(tpl, std::move(mux.data), nullptr, std::move(mux.valid_bits), nullptr, mux.row_count, mux.has_nulls || td.has_nulls, out_ltype);
    }
    fused_stage_op::ExprProgBuilder b(1u, TENZZA_DTYPE_VARCHAR, TENZZA_EXPR_PROG_FLAG_PRODUCES_VARCHAR);
    b.Col(0u, 0u, TENZZA_DTYPE_BOOL);
    std::vector<const DeviceColumn *> ins = {&cond_col};
    auto emit_lit = [&](uint8_t reg, bool is_null, const std::string &s) {
        if (is_null) {
            b.Emit(TENZZA_EOP_STRING_SLICE_LIT, reg, 0u, 0u, 0u, TENZZA_DTYPE_VARCHAR, TENZZA_EXPR_INSTR_FLAG_CONST_NULL);
            return;
        }
        const uint8_t lidx = b.prog.num_string_lits++;
        const uint16_t loff = static_cast<uint16_t>(b.prog.string_pool_bytes), llen = static_cast<uint16_t>(s.size());
        if (llen > 0u) std::memcpy(&b.prog.string_pool[loff], s.data(), llen);
        b.prog.string_lits[lidx].offset = loff; b.prog.string_lits[lidx].length = llen;
        b.prog.string_pool_bytes += llen;
        b.Emit(TENZZA_EOP_STRING_SLICE_LIT, reg, lidx, 0u, 0u, TENZZA_DTYPE_VARCHAR, 0u, 0u, loff, llen);
    };
    if (other_is_lit) {
        emit_lit(1u, lit_on_then ? lit_is_null : other_lit_is_null, lit_on_then ? lit_str : other_lit_str);
        emit_lit(2u, lit_on_then ? other_lit_is_null : lit_is_null, lit_on_then ? other_lit_str : lit_str);
    } else if (lit_on_then) {
        emit_lit(1u, lit_is_null, lit_str); b.Col(2u, 1u, TENZZA_DTYPE_VARCHAR); ins.push_back(col_branch_or_null);
    } else {
        b.Col(1u, 1u, TENZZA_DTYPE_VARCHAR); ins.push_back(col_branch_or_null); emit_lit(2u, lit_is_null, lit_str);
    }
    b.Emit(TENZZA_EOP_CASE_WHEN, 3u, 0u, 1u, 2u, TENZZA_DTYPE_VARCHAR);
    b.prog.num_inputs = static_cast<uint8_t>(ins.size());
    return RunCompiledProgramOnGpu(state, b.prog, ins, out_ltype);
}

DeviceColumn SelectiveGatherStoreRefVarcharForCase(ExecRuntimeState &state, const DeviceColumn &src_col,
                                                   const DeviceColumn &cond_col, bool invert_cond,
                                                   const DeviceTable &table) {
    const uint64_t n = src_col.row_count;
    if (n == 0ULL || !src_col.IsStoreRef() || src_col.dtype != TENZZA_DTYPE_VARCHAR) return ShareColumn(src_col);
    DeviceColumn arange, fcond = cond_col.IsStoreRef() ? MaterializeStoreRefToFlatOnGpu(cond_col, state.device_id) : ShareColumn(cond_col);
    arange.logical_type = LogicalType::INTEGER; arange.dtype = TENZZA_DTYPE_I32; arange.row_count = n;
    arange.device_id = state.device_id; arange.data = MakeArangeI32OnGpu(0LL, n, state.device_id);
    fused_stage_op::ExprProgBuilder b(2u, TENZZA_DTYPE_I32);
    b.Col(0u, 0u, TENZZA_DTYPE_I32); b.Col(1u, 1u, TENZZA_DTYPE_BOOL); b.ConstI64(2u, TENZZA_DTYPE_I32, -1LL);
    b.Emit(TENZZA_EOP_CASE_WHEN, 3u, 1u, invert_cond ? 2u : 0u, invert_cond ? 0u : 2u, TENZZA_DTYPE_I32);
    std::vector<const DeviceColumn *> ins = {&arange, &fcond};
    DeviceColumn mh;
    if (table.has_filter_bitmask && !table.filter_bitmask.Empty()) {
        mh.logical_type = LogicalType::UTINYINT; mh.dtype = TENZZA_DTYPE_U8; mh.row_count = n; mh.has_nulls = true;
        mh.device_id = state.device_id; mh.data = fcond.data.Share(); mh.valid_bits = table.filter_bitmask.Share();
        ins.push_back(&mh); b.Col(4u, 2u, TENZZA_DTYPE_U8); b.Emit(TENZZA_EOP_IS_NOT_NULL, 5u, 4u, 0u, 0u, TENZZA_DTYPE_BOOL);
        b.Emit(TENZZA_EOP_CASE_WHEN, 6u, 5u, 3u, 2u, TENZZA_DTYPE_I32); b.prog.num_inputs = 3u;
    }
    DeviceColumn gidx = RunCompiledProgramOnGpu(state, b.prog, ins, LogicalType::INTEGER);
    return GatherColumn(src_col, gidx.data.As<int32_t>(), n, true, state.device_id);
}

bool ExecuteLoweredProgramOnGpu(ExecRuntimeState &state, const DeviceTable &input, const LoweredExprProgram &lowered,
                                const LogicalType &out_logical_type, DeviceColumn &out_col) {
    std::vector<const DeviceColumn *> in_ptrs;
    in_ptrs.reserve(lowered.inputs.size() + lowered.string_ops.size());
    for (size_t i = 0u; i < lowered.inputs.size(); ++i) {
        const ExprInputColumn &ic = lowered.inputs[i]; idx_t ci = 0;
        if (ic.is_bound_ref) {
            ci = ic.ref_index;
            if (ci >= input.columns.size()) throw InternalException("BoundReferenceExpression index out of range");
        } else if (!input.FindColumnByBinding(ic.binding, ci)) {
            throw InternalException("ColumnBinding not found in GPU input table");
        }
        in_ptrs.push_back(&input.columns[ci]);
    }
    TenzzaExprProgramDesc prog = lowered.program;
    std::vector<DeviceColumn> str_res; str_res.reserve(lowered.string_ops.size());
    std::unordered_map<uint8_t, uint8_t> sp_map;
    for (uint16_t pc = 0u; pc < prog.num_instructions; ++pc) {
        TenzzaExprInstr &ins = prog.instructions[pc];
        if (ins.opcode != TENZZA_EOP_STRING_PRED_REF) continue;
        const uint8_t pidx = ins.src0_reg;
        if (pidx >= lowered.string_ops.size()) return false;
        auto it = sp_map.find(pidx); uint8_t mapped = 0u;
        if (it != sp_map.end()) mapped = it->second;
        else {
            const LoweredStringOp &sop = lowered.string_ops[pidx];
            if (sop.input_col_index >= in_ptrs.size() || in_ptrs.size() >= 64u) return false;
            str_res.push_back(EvaluateStringOpOnGpu(state, sop, *in_ptrs[sop.input_col_index]));
            mapped = static_cast<uint8_t>(in_ptrs.size());
            in_ptrs.push_back(&str_res.back()); sp_map[pidx] = mapped;
        }
        SetInstr(ins, TENZZA_EOP_COLUMN, ins.dst_reg, mapped, 0u, 0u, ins.result_type);
    }
    prog.num_inputs = static_cast<uint8_t>(in_ptrs.size());
    if (prog.num_instructions == 1u && prog.instructions[0].opcode == TENZZA_EOP_COLUMN &&
        prog.instructions[0].src0_reg >= lowered.inputs.size()) {
        const size_t slot = static_cast<size_t>(prog.instructions[0].src0_reg) - lowered.inputs.size();
        if (slot < str_res.size()) { out_col = std::move(str_res[slot]); out_col.logical_type = out_logical_type; return true; }
    }
    if (in_ptrs.empty()) return false;
    out_col = RunCompiledProgramOnGpu(state, prog, in_ptrs, out_logical_type, lowered.recommended_expr_variant);
    return true;
}

bool EvalViaExprProgramLowerer(ExecRuntimeState &state, const DeviceTable &input, const Expression &expr,
                                  ExprLoweringSite site, DeviceColumn &out_col, bool isolate_errors) {
    if (RequiresRecursiveGpuEval(expr)) return false;
    ExprLoweringOptions opts; opts.site = site;
    for (size_t c = 0u; c < input.columns.size(); ++c) opts.external_input_types.push_back(input.columns[c].logical_type);
    LoweredExprProgram lowered = ExprProgramLowerer::LowerExpression(expr, opts);
    if (!lowered.ok) {
        if (lowered.fail_code == TENZZA_EXPR_ERR_NON_BINARY_COLLATION) throw NotImplementedException("NON_BINARY_COLLATION: " + lowered.error);
        return false;
    }
    if (isolate_errors) {
        if (lowered.produces_varchar || lowered.inputs.empty() || !lowered.string_ops.empty()) return false;
        lowered.program.flags |= ::tenzza::try_evaluation::kExprNullOnError;
    }
    return ExecuteLoweredProgramOnGpu(state, input, lowered, expr.return_type, out_col);
}

bool ExprContainsColumnOrBoundRef(const Expression &expr) { return fused_stage_op::ExprHasRuntimeRef(expr); }

bool ContainsErrorFunction(const Expression &expr) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION &&
        CanonicalFuncName(expr.Cast<BoundFunctionExpression>()) == "error") return true;
    bool found = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &c) { if (!found && ContainsErrorFunction(c)) found = true; });
    return found;
}

bool FormatTextDirectOnGpu(ExecRuntimeState &state, const DeviceColumn &src,
                              const LogicalType &target, const TenzzaTextFormat &fmt,
                              const StringExprEngineApiTable &api, bool typed, DeviceColumn &out) {
    const int32_t dev = state.device_id;
    DeviceColumn flat = src.IsStoreRef() ? MaterializeStoreRefToFlatOnGpu(src, dev) : ShareColumn(src);
    const TenzzaColumnView sv = flat.MakeView();
    uint64_t cap = (!typed && flat.row_count <= (256ULL << 20) / 20u) ? flat.row_count * 20u : 0ULL;
    for (int pass = 0; pass < 2; ++pass) {
        DeviceColumn res = AllocateDeviceColumn(target, TENZZA_DTYPE_VARCHAR, flat.row_count, cap, !typed && flat.has_nulls, dev);
        TenzzaColumnView dv = res.MakeMutableView();
        if (!cap) dv.d_data = nullptr;
        const int32_t rc = typed ? api.string_cast_typed_to_varchar(&sv, &fmt, &dv, dev)
                                 : api.string_cast_int_to_varchar(&sv, &dv, dev);
        if (rc == TENZZA_STRING_ERR_BUFFER_TOO_SMALL) {
            if (typed || pass || dv.byte_count <= cap || dv.byte_count > 0xF0000000ULL) {
                throw FlatVarcharOverflowException(
                    "NATIVE_PLAN_UNAVAILABLE: FormatTextOnGpu: materialized flat VARCHAR output exceeds 32-bit offset limit");
            }
            cap = dv.byte_count; continue;
        }
        if (rc == TENZZA_STRING_ERR_UNSUPPORTED_OP) return false;
        if (rc != TENZZA_STRING_OK) MapStringEngineStatusToDuckDBException(rc, "typed text conversion");
        if (typed && dv.d_data) {
            try { res.data = DeviceBuffer::Adopt(dv.d_data, dv.byte_count, dev); }
            catch (...) { GetPrimitivesApi().device_free(dv.d_data, dev); throw; }
        }
        res.byte_count = dv.byte_count; res.has_nulls = dv.has_nulls != 0u;
        if (typed && res.has_nulls) res.valid_bits = flat.valid_bits.Share();
        state.RecordVariant("str.s2_flat", "string_flat"); state.RecordKernelLaunch(2ULL);
        out = std::move(res); return true;
    }
    return false;
}

bool FormatTextOnGpu(ExecRuntimeState &state, const DeviceColumn &src, const LogicalType &target, DeviceColumn &out) {
    TenzzaTextFormat fmt = {};
    if (target.id() != LogicalTypeId::VARCHAR || src.dtype != ResolveColumnType(src.logical_type).dtype) return false;
    if (!ResolveTextFormat(src.logical_type, fmt)) {
        int32_t om = 0; uint8_t ti = 0u; std::string tn;
        if (src.logical_type.id() != LogicalTypeId::TIMESTAMP_TZ ||
            !dyn_dispatch::QueryFixedSessionTz(state.exec_ctx.client, om, ti, tn) ||
            !ResolveTextFormatWithTz(src.logical_type, om, fmt)) return false;
    }
    const StringExprEngineApiTable &api = GetStringExprEngineApi();
    const bool typed = api.string_cast_typed_to_varchar != nullptr;
    if (!typed && (fmt.domain != TENZZA_TEXT_INT_OR_BOOL || !api.string_cast_int_to_varchar)) return false;
    const int32_t dev = state.device_id;
    const DeviceTable *act = dyn_dispatch::GetActiveFilterMaskTable(state);
    const bool has_mask = (act != nullptr && act->has_filter_bitmask && !act->filter_bitmask.Empty() &&
                           act->row_count == src.row_count && src.row_count > 0ULL);
    auto format_compacted_active = [&](bool &handled_out) -> bool {
        handled_out = false;
        if (!has_mask) return false;
        DeviceBuffer owned_ids; const uint32_t *ids_ptr = nullptr; uint64_t surv = src.row_count;
        if (!ResolveFilterSurvivingRowsOnGpu(state, *act, owned_ids, ids_ptr, surv) || surv >= src.row_count) {
            return false;
        }
        handled_out = true;
        if (surv == 0ULL) {
            out = MakeAllNullColumnOnGpu(target, src.row_count, dev);
            return true;
        }
        DeviceColumn compact_src = GatherColumn(src, reinterpret_cast<const int32_t *>(ids_ptr), surv, false, dev);
        state.RecordKernelLaunch(1ULL);
        owned_ids.Reset();
        DeviceColumn compact_out;
        if (!FormatTextDirectOnGpu(state, compact_src, target, fmt, api, typed, compact_out)) return false;
        out = ScatterCompactedColumnToMaskOnGpu(state, compact_out, act->filter_bitmask, src.row_count);
        return true;
    };
    if (has_mask && act->has_filter_surviving_count && act->filter_surviving_count * 2ULL < src.row_count) {
        bool handled = false;
        const bool ok = format_compacted_active(handled);
        if (handled) return ok;
    }
    try {
        return FormatTextDirectOnGpu(state, src, target, fmt, api, typed, out);
    } catch (const FlatVarcharOverflowException &) {
        if (has_mask) {
            bool handled = false;
            const bool ok = format_compacted_active(handled);
            if (handled) return ok;
        }
        throw;
    }
}

void CollectReferencedInputCols(const Expression &expr, const DeviceTable &input,
                                std::vector<uint8_t> &col_needed, bool &all_resolved) {
    fused_stage_op::CollectExprColRefs(input, expr, col_needed, &all_resolved);
}

bool ProgramProvenNonNull(const TenzzaExprProgramDesc &eff, const std::vector<const DeviceColumn *> &cins, TenzzaDType out_dt) {
    if (out_dt == TENZZA_DTYPE_VARCHAR || (eff.flags & (TENZZA_EXPR_FLAG_PRODUCES_VARCHAR | ::tenzza::try_evaluation::kExprNullOnError)) != 0u || !eff.num_instructions) return false;
    for (size_t i = 0u; i < cins.size(); ++i) if (!cins[i] || cins[i]->has_nulls || cins[i]->ValidBitsPtr() != nullptr) return false;
    for (uint16_t pc = 0u; pc < eff.num_instructions; ++pc) {
        const TenzzaExprInstr &ins = eff.instructions[pc];
        switch (ins.opcode) {
        case TENZZA_EOP_COLUMN: case TENZZA_EOP_REFERENCE: case TENZZA_EOP_ADD: case TENZZA_EOP_SUBTRACT: case TENZZA_EOP_MULTIPLY: case TENZZA_EOP_NEG: case TENZZA_EOP_ABS:
        case TENZZA_EOP_DECIMAL_ADD: case TENZZA_EOP_DECIMAL_SUBTRACT: case TENZZA_EOP_DECIMAL_MULTIPLY: case TENZZA_EOP_DECIMAL128_ADD: case TENZZA_EOP_DECIMAL128_SUB: case TENZZA_EOP_DECIMAL128_MUL:
        case TENZZA_EOP_EQUAL: case TENZZA_EOP_NOT_EQUAL: case TENZZA_EOP_LESS_THAN: case TENZZA_EOP_LESS_THAN_OR_EQUAL: case TENZZA_EOP_GREATER_THAN: case TENZZA_EOP_GREATER_THAN_OR_EQUAL:
        case TENZZA_EOP_AND: case TENZZA_EOP_OR: case TENZZA_EOP_NOT: case TENZZA_EOP_IS_NULL: case TENZZA_EOP_IS_NOT_NULL: case TENZZA_EOP_IS_DISTINCT_FROM: case TENZZA_EOP_IS_NOT_DISTINCT_FROM:
        case TENZZA_EOP_IS_TRUE: case TENZZA_EOP_IS_FALSE: case TENZZA_EOP_IS_NOT_TRUE: case TENZZA_EOP_IS_NOT_FALSE:
        case TENZZA_EOP_GREATEST: case TENZZA_EOP_LEAST: case TENZZA_EOP_BIT_AND: case TENZZA_EOP_BIT_OR: case TENZZA_EOP_BIT_XOR: case TENZZA_EOP_BIT_NOT: break;
        case TENZZA_EOP_CONSTANT: if ((ins.flags & 1u) != 0u) return false; break;
        case TENZZA_EOP_CAST: if ((ins.flags & expr_cast::kLogicalCast) != 0u || ins.aux_u8 > TENZZA_DTYPE_BOOL || ins.result_type > TENZZA_DTYPE_BOOL) return false; break;
        case TENZZA_EOP_CASE_WHEN: if (ins.src2_reg == 0xFFu) return false; break;
        default: return false;
        }
    }
    return true;
}

} // namespace expr_eval_detail

using namespace expr_eval_detail;

bool ExprContainsErrorFunction(const Expression &expr) { return ContainsErrorFunction(expr); }

DeviceColumn RunCompiledProgramOnGpu(ExecRuntimeState &state, const TenzzaExprProgramDesc &prog,
                                     const std::vector<const DeviceColumn *> &inputs,
                                     const LogicalType &out_logical_type, TenzzaExprVariantHint hint) {
    if (prog.collation_is_non_binary != 0u) throw NotImplementedException("NON_BINARY_COLLATION in compiled GPU expr program");
    const StringExprEngineApiTable &api = RequireStringExprApi();
    const uint64_t n = inputs.empty() ? 0ULL : inputs[0]->row_count;
    const TenzzaDType out_dt = static_cast<TenzzaDType>(prog.output_dtype);
    if (n == 0ULL) return AllocateDeviceColumn(out_logical_type, out_dt, 0ULL, 0ULL, true, state.device_id);

    std::vector<uint8_t> col_used(inputs.size(), 0u), remap(inputs.size(), 0u);
    for (uint16_t pc = 0u; pc < prog.num_instructions; ++pc) {
        if (prog.instructions[pc].opcode == TENZZA_EOP_COLUMN && prog.instructions[pc].src0_reg < inputs.size()) {
            col_used[prog.instructions[pc].src0_reg] = 1u;
        }
    }
    TenzzaExprProgramDesc eff = prog;
    std::vector<DeviceColumn> mats; mats.reserve(inputs.size());
    std::vector<const DeviceColumn *> cins; cins.reserve(inputs.size());
    bool any_fx_ref = false;
    for (size_t i = 0u; i < inputs.size(); ++i) {
        if (!col_used[i]) continue;
        remap[i] = static_cast<uint8_t>(cins.size());
        if (inputs[i]->IsDirectStoreRef() && inputs[i]->storage_kind == TENZZA_STORAGE_FIXED_COMP_REF &&
            inputs[i]->dtype != TENZZA_DTYPE_VARCHAR && inputs[i]->dtype != TENZZA_DTYPE_I128) {
            any_fx_ref = true; cins.push_back(inputs[i]);
        } else if (inputs[i]->IsStoreRef()) {
            mats.push_back(MaterializeStoreRefToFlatOnGpu(*inputs[i], state.device_id)); cins.push_back(&mats.back());
        } else cins.push_back(inputs[i]);
    }
    for (uint16_t pc = 0u; pc < eff.num_instructions; ++pc) {
        if (eff.instructions[pc].opcode == TENZZA_EOP_COLUMN && eff.instructions[pc].src0_reg < remap.size()) {
            eff.instructions[pc].src0_reg = remap[eff.instructions[pc].src0_reg];
        }
    }
    eff.num_inputs = static_cast<uint8_t>(cins.size());

    std::vector<TenzzaColumnView> ivs; ivs.reserve(cins.size());
    bool any_i128 = false, tiny_ok = (cins.size() <= 8u);
    uint64_t max_vc = 0ULL;
    for (size_t i = 0u; i < cins.size(); ++i) {
        ivs.push_back(cins[i]->MakeView());
        if (ivs.back().dtype > TENZZA_DTYPE_BOOL) tiny_ok = false;
        if (cins[i]->dtype == TENZZA_DTYPE_I128) any_i128 = true;
        if (cins[i]->dtype == TENZZA_DTYPE_VARCHAR) max_vc += cins[i]->byte_count;
    }
    if (out_dt == TENZZA_DTYPE_VARCHAR) {
        uint64_t ml = 0ULL;
        for (uint8_t k = 0u; k < eff.num_string_lits; ++k) ml = std::max<uint64_t>(ml, eff.string_lits[k].length);
        max_vc = std::max<uint64_t>(16ULL, max_vc + n * ml);
    }
    const bool wide = ((eff.flags & (TENZZA_EXPR_PROG_FLAG_USES_INT128 | TENZZA_EXPR_PROG_FLAG_PRODUCES_VARCHAR)) != 0u) ||
                      (eff.max_live_regs > TENZZA_EXPR_MAX_REGISTERS) || out_dt == TENZZA_DTYPE_I128 ||
                      out_dt == TENZZA_DTYPE_VARCHAR || any_i128;
    const bool allow_e5 = out_dt != TENZZA_DTYPE_VARCHAR && !(eff.flags & TENZZA_EXPR_PROG_FLAG_PRODUCES_VARCHAR) &&
                          (state.forced_variant == "expr.e5_jit" || !any_fx_ref);
    const bool alloc_valid_bits = !ProgramProvenNonNull(eff, cins, out_dt);
    DeviceColumn dst = AllocateDeviceColumn(out_logical_type, out_dt, n, max_vc, alloc_valid_bits, state.device_id);
    TenzzaColumnView dv = dst.MakeMutableView();
    const fused_stage_op::FusedStageExecContext sc(state);
    auto dp = fused_stage_op::ResolveRuntimeExprDispatchPlan(
        sc, eff, wide, fused_stage_op::HasScaledDecimalToF64Cast(eff), allow_e5, tiny_ok, n, hint);
    if (eff.flags & ::tenzza::try_evaluation::kExprNullOnError) {
        // Only E4 publishes a complete bitmap for checked failures. Keep the
        // tier flag, input remapping and compressed-column retry of this stage.
        dp.expr_tier = ExprExecTier::E3BytecodeVM;
        dp.use_e4_microtile = true;
    }
    const fused_stage_op::CompiledExprStageResult sr =
        fused_stage_op::ExecuteCompiledExprStage(sc, dp, api, eff, cins, ivs, any_fx_ref, dst, dv);

    if (sr.rc == TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE) {
        // E4 carries checked errors through the selected CASE/COALESCE
        // arms. Limit where a new error may originate, never truncate the
        // program: later instructions can discard an unselected failure.
        auto is_cast = [](const TenzzaExprInstr &ins) {
            return ins.opcode == TENZZA_EOP_CAST ||
                   (ins.opcode == TENZZA_EOP_TRY_CAST && (ins.flags & expr_cast::kLogicalCast));
        };
        bool mixed = false;
        const TenzzaExprInstr *failed = nullptr;
        for (uint16_t pc = 0u; pc < eff.num_instructions; ++pc) {
            const auto &ins = eff.instructions[pc];
            if (is_cast(ins)) {
                if (failed) mixed = true;
                failed = &ins;
            } else if (ins.flags & TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW) mixed = true;
        }
        if (failed && mixed) {
            dp.expr_tier = ExprExecTier::E3BytecodeVM;
            dp.use_e4_microtile = true;
            uint16_t lo = 0u, hi = eff.num_instructions - 1u;
            while (lo < hi) {
                const uint16_t mid = lo + (hi - lo) / 2u;
                auto diagnostic = eff;
                diagnostic.flags |= (mid + 1u) << ::tenzza::try_evaluation::kExprErrorLimitShift;
                // A compressed-input dispatch may substitute temporary
                // flat views. Always start from the live owning columns.
                std::vector<TenzzaColumnView> probe_inputs;
                probe_inputs.reserve(cins.size());
                for (const auto *col : cins) probe_inputs.push_back(col->MakeView());
                auto view = dst.MakeMutableView();
                const auto probe = fused_stage_op::ExecuteCompiledExprStage(
                    sc, dp, api, diagnostic, cins, probe_inputs, any_fx_ref, dst, view);
                state.RecordKernelLaunch(1ULL);
                if (probe.rc == TENZZA_EXPR_OVERFLOW_OUT_OF_RANGE) hi = mid;
                else if (probe.rc == TENZZA_EXPR_OK) lo = mid + 1u;
                else MapExprEngineStatusToDuckDBException(probe.rc, probe.variant_id);
            }
            failed = &eff.instructions[lo];
        }
        if (failed && is_cast(*failed)) {
            if (failed->flags & expr_cast::kLogicalCast) {
                const auto sp = expr_cast::Decode(failed->imm_u64);
                if (sp.src == expr_cast::MICROS && sp.dst == expr_cast::TIME)
                    throw InvalidInputException("Cannot cast an infinite timestamp to TIME");
            }
            throw ConversionException("Value cannot be converted to the requested SQL type");
        }
    }
    if (sr.rc != TENZZA_EXPR_OK) MapExprEngineStatusToDuckDBException(sr.rc, sr.variant_id);
    state.RecordVariant(sr.variant_id, sr.operator_family); state.RecordKernelLaunch(1ULL);
    dst.row_count = dv.row_count; dst.byte_count = dv.byte_count; dst.has_nulls = alloc_valid_bits && (dv.has_nulls != 0u);
    if (dst.dtype == TENZZA_DTYPE_VARCHAR) EnsureVarcharLengthsOnGpu(dst, state.device_id);
    return dst;
}

DeviceColumn ScaleDecimalF64OnGpu(ExecRuntimeState &state, const DeviceColumn &src_f64, uint8_t scale) {
    return EvalFusedScaleDecimalF64OnGpu(state, src_f64, scale);
}

DeviceColumn CastColumnOnGpu(ExecRuntimeState &state, const DeviceColumn &src, const LogicalType &target_type) {
    CheckNonBinaryCollationInTypeOrThrow(target_type);
    if (src.logical_type == target_type) return ShareColumn(src);
    TenzzaDType dst_dt = TENZZA_DTYPE_I64;
    if (!TryMapLogicalTypeToBridgeDType(target_type, dst_dt)) {
        throw NotImplementedException("Unsupported GPU cast target type: " + target_type.ToString());
    }
    if (src.row_count == 0ULL) return AllocateDeviceColumn(target_type, dst_dt, 0ULL, 0ULL, true, state.device_id);
    if (src.logical_type.id() == LogicalTypeId::SQLNULL) return MakeAllNullColumnOnGpu(target_type, src.row_count, state.device_id);
    const LogicalType &src_t = src.logical_type;
    DeviceTable dummy; dummy.row_count = src.row_count; dummy.device_id = state.device_id;
    const DeviceTable *act = dyn_dispatch::GetActiveFilterMaskTable(state);
    const DeviceTable &ctbl = (act && act->row_count == src.row_count) ? *act : dummy;
    DeviceColumn fast_out;
    if ((target_type.id() == LogicalTypeId::VARCHAR && FormatTextOnGpu(state, src, target_type, fast_out)) ||
        (src_t.id() == LogicalTypeId::VARCHAR && dyn_dispatch::EvalCastOrTryCastVarcharOnGpu(state, ctbl, src, target_type, false, fast_out)) ||
        dyn_dispatch::EvalExtendedCastOnGpu(state, ctbl, src, target_type, false, fast_out)) return fast_out;
    uint64_t meta = 0u;
    if (PlanGpuCast(src_t, target_type, meta)) {
        return EvalUnaryVmOp(state, TENZZA_EOP_CAST, src, target_type, dst_dt,
                             TENZZA_EXPR_INSTR_FLAG_CHECKED_OVERFLOW | (meta ? expr_cast::kLogicalCast : 0u), 0u, meta);
    }
    unique_ptr<Expression> cast = BoundCastExpression::AddCastToType(state.exec_ctx.client, make_uniq<BoundReferenceExpression>(src_t, 0), target_type);
    return (ctbl.has_filter_bitmask && !ctbl.filter_bitmask.Empty())
               ? EvaluateLeafNodeViaDuckDBMasked(state, ctbl, *cast, {&src}, {src_t})
               : EvaluateLeafNodeViaDuckDB(state, *cast, {&src}, {src_t});
}

bool LowerJoinResidualProgram(const Expression &predicate, const DeviceTable &build_table,
                                 const DeviceTable &probe_table, TenzzaExprProgramDesc &prog_out) {
    const size_t total_cols = build_table.columns.size() + probe_table.columns.size();
    if (total_cols > 32u || RequiresRecursiveGpuEval(predicate)) return false;
    ExprLoweringOptions opts; opts.site = ExprLoweringSite::JOIN_RESIDUAL;
    LoweredExprProgram lowered = ExprProgramLowerer::LowerExpression(predicate, opts);
    if (!lowered.ok || !lowered.string_ops.empty() || lowered.uses_int128 || lowered.produces_varchar ||
        lowered.program.output_dtype != TENZZA_DTYPE_BOOL || lowered.program.max_live_regs > TENZZA_EXPR_MAX_REGISTERS) return false;
    std::vector<uint8_t> remap(lowered.inputs.size(), 0u);
    for (size_t i = 0u; i < lowered.inputs.size(); ++i) {
        const ExprInputColumn &ic = lowered.inputs[i]; idx_t fi = 0;
        if (ic.is_bound_ref) return false;
        if (build_table.FindColumnByBinding(ic.binding, fi)) remap[i] = static_cast<uint8_t>(fi);
        else if (probe_table.FindColumnByBinding(ic.binding, fi)) remap[i] = static_cast<uint8_t>(build_table.columns.size() + fi);
        else return false;
    }
    prog_out = lowered.program;
    for (uint16_t pc = 0u; pc < prog_out.num_instructions; ++pc) {
        TenzzaExprInstr &ins = prog_out.instructions[pc];
        if (ins.opcode == TENZZA_EOP_STRING_PRED_REF) return false;
        if (ins.opcode == TENZZA_EOP_COLUMN) { if (ins.src0_reg >= remap.size()) return false; ins.src0_reg = remap[ins.src0_reg]; }
    }
    prog_out.num_inputs = static_cast<uint8_t>(total_cols);
    return true;
}

} // namespace tenzza
} // namespace duckdb
