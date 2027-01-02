// SPDX-License-Identifier: Apache-2.0
// Stateless AST/filter/chunk/agg/join lowerer, SIP host Bloom+HT builder, descriptor
// filler, and DuckDB result emitter for GPU-Based Scheduler ([OWNER:PLANNER_LOWER]).
// Strict -std=c++11; ZERO executor/ or optimizer/ includes; ZERO SC-07/SC-08 violations.

#include "planner/gpu_scheduler_lowerer.hpp"

#include "compat/duckdb_host_cast.hpp"
#include "plan/func_alias_canonical.hpp"
#include "planner/expr_program_lowerer.hpp"
#include "storage/row_group_pruner.hpp"
#include "storage/tzdb_rg_tristate_prune.hpp"
#include "storage/tzdb_subpage.hpp"
#include "storage/tzdb_table_function.hpp"

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/common/types/vector.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/function/table/table_scan.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_between_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/filter/optional_filter.hpp"
#include "duckdb/transaction/local_storage.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <unordered_map>

namespace duckdb {
namespace tenzza {

namespace {

static const uint32_t kPredFlagFloat = 1u << 0u, kPredFlagUnsigned = 1u << 1u, kNoE3IdxVal = 0xFFFFFFFFu;
static const uint32_t kWaveStageBlobMagic = 0x57535A54u; // "TZSW"
static const uint64_t kMaxSipBuildRows = 8000000ULL, kSipDefaultHashSeed = 0x517CC1B727220A95ULL;
struct WaveStageBlobHeader { uint32_t magic, version, has_computed_expr, has_having_expr; };

bool FailLower(std::string &e, const std::string &m) { e = std::string(OwnerTag(OwnerComponent::PlannerLower)) + " " + m; return false; }
uint64_t PackBindKey(const ColumnBinding &b) { return (static_cast<uint64_t>(b.table_index) << 32u) ^ static_cast<uint64_t>(b.column_index); }
uint64_t NextPow2U64(uint64_t v) { if (v <= 1ULL) return 1ULL; --v; v |= v >> 1u; v |= v >> 2u; v |= v >> 4u; v |= v >> 8u; v |= v >> 16u; v |= v >> 32u; return v + 1ULL; }
uint64_t SipMix64Host(uint64_t x) { x ^= x >> 30u; x *= 0xBF58476D1CE4E5B9ULL; x ^= x >> 27u; x *= 0x94D049BB133111EBULL; return x ^ (x >> 31u); }
bool IsFloatSqlType(const LogicalType &lt) { return lt.id() == LogicalTypeId::FLOAT || lt.id() == LogicalTypeId::DOUBLE; }
bool IsUnsignedSqlType(const LogicalType &lt) { const auto id = lt.id(); return id == LogicalTypeId::BOOLEAN || id == LogicalTypeId::UTINYINT || id == LogicalTypeId::USMALLINT || id == LogicalTypeId::UINTEGER || id == LogicalTypeId::UBIGINT; }
bool IsFixedScalarType(const LogicalType &lt) {
    switch (lt.id()) {
    case LogicalTypeId::BOOLEAN: case LogicalTypeId::TINYINT: case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER: case LogicalTypeId::BIGINT: case LogicalTypeId::UTINYINT:
    case LogicalTypeId::USMALLINT: case LogicalTypeId::UINTEGER: case LogicalTypeId::UBIGINT:
    case LogicalTypeId::FLOAT: case LogicalTypeId::DOUBLE: case LogicalTypeId::DATE:
    case LogicalTypeId::TIMESTAMP: case LogicalTypeId::TIMESTAMP_SEC:
    case LogicalTypeId::TIMESTAMP_MS: case LogicalTypeId::TIMESTAMP_NS: return true;
    case LogicalTypeId::DECIMAL: return lt.InternalType() == PhysicalType::INT16 || lt.InternalType() == PhysicalType::INT32 || lt.InternalType() == PhysicalType::INT64;
    default: return false;
    }
}
bool HasNonBinaryCollation(const LogicalType &lt) {
    if (lt.id() != LogicalTypeId::VARCHAR) return false;
    const std::string c = StringUtil::Lower(StringType::GetCollation(lt));
    return !c.empty() && c != "binary" && c != "posix" && c != "c";
}
bool IsTzdbVarcharDictEligible(const TzdbTableHandle &tz, uint32_t cidx) {
    if (cidx >= tz.num_cols() || tz.rg_count() == 0u || tz.ColumnHasRefChunks(cidx)) return false;
    const LogicalType &lt = tz.duckdb_types()[cidx];
    if (lt.id() != LogicalTypeId::VARCHAR || HasNonBinaryCollation(lt)) return false;
    uint64_t sum_ents = 0ULL, total_uncomp = 0ULL;
    for (uint32_t rg = 0u; rg < tz.rg_count(); ++rg) {
        const auto &ch = tz.chunk(cidx, rg);
        if (ch.row_count == 0u || ch.validity_mode == TZDB_VAL_ALL_NULL) continue;
        if (ch.inner_codec != TZDB_INNER_VARCHAR_DICT_SUBSTREAM &&
            ch.inner_codec != TZDB_INNER_VARCHAR_SORTED_FC_DICT &&
            ch.inner_codec != TZDB_INNER_VARCHAR_CONSTANT) return false;
        uint64_t de = (ch.zone_map.distinct_count > 0ULL) ? ch.zone_map.distinct_count
                                                          : static_cast<uint64_t>(ch.extra_u32_0);
        if (de == 0ULL) de = (ch.inner_codec == TZDB_INNER_VARCHAR_CONSTANT) ? 1ULL : static_cast<uint64_t>(ch.row_count);
        if (de > 65536ULL) return false;
        sum_ents += de;
        total_uncomp += ch.uncompressed_bytes;
        if (sum_ents > 524288ULL || total_uncomp > (256ULL << 20)) return false;
    }
    return true;
}
bool IsCompressShellName(const std::string &c, bool &is_comp) {
    if (c.compare(0u, 29u, "__internal_compress_integral_") == 0) { is_comp = true; return true; }
    if (c.compare(0u, 31u, "__internal_decompress_integral_") == 0) { is_comp = false; return true; }
    return false;
}
hugeint_t MakeHugeintFromI128(__int128 v) {
    const unsigned __int128 u = static_cast<unsigned __int128>(v);
    hugeint_t h; h.lower = static_cast<uint64_t>(u); h.upper = static_cast<int64_t>(u >> 64u); return h;
}
__int128 MakeI128FromLoHi(uint64_t lo, int64_t hi) {
    return static_cast<__int128>((static_cast<unsigned __int128>(static_cast<uint64_t>(hi)) << 64u) | static_cast<unsigned __int128>(lo));
}
uint32_t InternColSlot(std::vector<uint32_t> &cols, uint32_t cidx) {
    for (size_t i = 0u; i < cols.size(); ++i) if (cols[i] == cidx) return static_cast<uint32_t>(i);
    cols.push_back(cidx); return static_cast<uint32_t>(cols.size() - 1u);
}
bool RemapE3ColRegs(TenzzaExprProgramDesc &prog, const std::vector<uint32_t> &slot_map, uint32_t num_inputs) {
    for (uint16_t pc = 0u; pc < prog.num_instructions; ++pc) {
        auto &ins = prog.instructions[pc];
        if (ins.opcode == TENZZA_EOP_COLUMN) {
            if (ins.src0_reg >= slot_map.size()) return false;
            ins.src0_reg = static_cast<uint8_t>(slot_map[ins.src0_reg]);
        }
    }
    prog.num_inputs = static_cast<uint8_t>(num_inputs);
    return true;
}

bool ExtractFixedI128(const Value &v, const LogicalType &lt, __int128 &out) {
    if (v.IsNull()) return false;
    switch (lt.id()) {
    case LogicalTypeId::BOOLEAN: out = v.GetValue<bool>() ? 1 : 0; return true;
    case LogicalTypeId::TINYINT: out = v.GetValue<int8_t>(); return true;
    case LogicalTypeId::SMALLINT: out = v.GetValue<int16_t>(); return true;
    case LogicalTypeId::INTEGER: case LogicalTypeId::DATE: out = v.GetValueUnsafe<int32_t>(); return true;
    case LogicalTypeId::BIGINT: case LogicalTypeId::TIMESTAMP: case LogicalTypeId::TIMESTAMP_SEC:
    case LogicalTypeId::TIMESTAMP_MS: case LogicalTypeId::TIMESTAMP_NS: out = v.GetValueUnsafe<int64_t>(); return true;
    case LogicalTypeId::UTINYINT: out = v.GetValue<uint8_t>(); return true;
    case LogicalTypeId::USMALLINT: out = v.GetValue<uint16_t>(); return true;
    case LogicalTypeId::UINTEGER: out = v.GetValue<uint32_t>(); return true;
    case LogicalTypeId::UBIGINT: out = v.GetValue<uint64_t>(); return true;
    case LogicalTypeId::HUGEINT: { const hugeint_t h = v.GetValueUnsafe<hugeint_t>(); out = MakeI128FromLoHi(h.lower, h.upper); return true; }
    case LogicalTypeId::DECIMAL:
        if (lt.InternalType() == PhysicalType::INT16) { out = v.GetValueUnsafe<int16_t>(); return true; }
        if (lt.InternalType() == PhysicalType::INT32) { out = v.GetValueUnsafe<int32_t>(); return true; }
        if (lt.InternalType() == PhysicalType::INT64) { out = v.GetValueUnsafe<int64_t>(); return true; }
        if (lt.InternalType() == PhysicalType::INT128) { const hugeint_t h = v.GetValueUnsafe<hugeint_t>(); out = MakeI128FromLoHi(h.lower, h.upper); return true; }
        return false;
    default: return false;
    }
}

bool ExtractFixedValueForPred(const Value &raw, const LogicalType &ct, int64_t &i64_out, double &f64_out, uint32_t &flg) {
    i64_out = 0LL; f64_out = 0.0;
    const bool is_f = IsFloatSqlType(ct), is_u = IsUnsignedSqlType(ct);
    flg = (is_f ? kPredFlagFloat : 0u) | (is_u ? kPredFlagUnsigned : 0u);
    if (raw.IsNull()) return false;
    Value val = raw;
    if (val.type() != ct) { Value cv; std::string ce; if (!val.DefaultTryCastAs(ct, cv, &ce, false) || cv.IsNull()) return false; val = std::move(cv); }
    if (is_f) { f64_out = (ct.id() == LogicalTypeId::FLOAT) ? static_cast<double>(val.GetValue<float>()) : val.GetValue<double>(); return true; }
    __int128 vi = 0;
    if (!ExtractFixedI128(val, ct, vi)) return false;
    i64_out = is_u ? static_cast<int64_t>(static_cast<uint64_t>(vi)) : static_cast<int64_t>(vi);
    return true;
}

std::shared_ptr<TzdbTableHandle> ResolveTzdbHandle(ClientContext &ctx, const ExecNode &scan) {
    if (scan.kind == ExecNodeKind::DIRECT_STORAGE_SCAN) {
        auto tz = scan.direct_storage.bind_data ? GetTzdbHandleFromBindData(scan.direct_storage.bind_data.get()) : std::shared_ptr<TzdbTableHandle>();
        return tz ? tz : (scan.bind_data ? GetTzdbHandleFromBindData(scan.bind_data.get()) : tz);
    }
    if (scan.kind != ExecNodeKind::SEQ_SCAN || !scan.bind_data) return {};
    if (auto tz = GetTzdbHandleFromBindData(scan.bind_data.get())) return tz;
    const auto *ts = TryAsTableScanBindData(scan.table_function, scan.bind_data.get());
    auto *dt = ts ? TryAsDuckTableEntry(&const_cast<TableCatalogEntry &>(ts->table)) : nullptr;
    if (!dt) return {};
    try {
        if (ctx.transaction.HasActiveTransaction() && LocalStorage::Get(ctx, dt->catalog).Find(dt->GetStorage())) return {};
        return ctx.transaction.HasActiveTransaction() ? TzdbRegistry::Instance().FindForDuckTable(ctx, *dt)
                                                      : TzdbRegistry::Instance().FindForDuckTable(*dt);
    } catch (...) { return {}; }
}

struct ResolvedColSource {
    bool is_probe_tzdb = true, has_shell_delta = false;
    uint32_t tzdb_col_idx = 0u;
    size_t build_col_idx = 0u;
    LogicalType src_type = LogicalType::INVALID;
    __int128 shell_delta = 0;
};

bool UnwrapExprToColRefAndDelta(const Expression &expr, const Expression *&leaf_out, __int128 &delta, int depth = 0) {
    if (depth > 8) return false;
    const auto cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) { if (expr.Cast<BoundColumnRefExpression>().depth != 0) return false; leaf_out = &expr; return true; }
    if (cls == ExpressionClass::BOUND_REF) { leaf_out = &expr; return true; }
    if (cls == ExpressionClass::BOUND_FUNCTION) {
        const auto &fn = expr.Cast<BoundFunctionExpression>(); bool is_comp = false; __int128 cv = 0;
        if (!IsCompressShellName(CanonicalFuncName(fn), is_comp) || fn.children.size() != 2u || !fn.children[0] || !fn.children[1] ||
            fn.children[1]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) return false;
        const Value &v = fn.children[1]->Cast<BoundConstantExpression>().value;
        if (!ExtractFixedI128(v, v.type(), cv) || !UnwrapExprToColRefAndDelta(*fn.children[0], leaf_out, delta, depth + 1)) return false;
        delta += is_comp ? (-cv) : cv; return true;
    }
    return false;
}

bool ResolveExprToColSource(const Expression &expr, const std::unordered_map<uint64_t, ResolvedColSource> &bmap,
                            const vector<ColumnBinding> &cur_binds, ResolvedColSource &out) {
    const Expression *leaf = nullptr; __int128 d = 0;
    if (!UnwrapExprToColRefAndDelta(expr, leaf, d) || !leaf) return false;
    ColumnBinding cb;
    if (leaf->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) cb = leaf->Cast<BoundColumnRefExpression>().binding;
    else { const idx_t i = leaf->Cast<BoundReferenceExpression>().index; if (i >= cur_binds.size()) return false; cb = cur_binds[i]; }
    const auto it = bmap.find(PackBindKey(cb));
    if (it == bmap.end()) return false;
    out = it->second; out.shell_delta += d; out.has_shell_delta = (out.shell_delta != 0);
    return true;
}

bool MapCompOp(ExpressionType et, bool flip, TenzzaGpuSchedPredOp &out) {
    switch (et) {
    case ExpressionType::COMPARE_EQUAL: out = TENZZA_GPUSCHED_PRED_EQ; return true;
    case ExpressionType::COMPARE_NOTEQUAL: out = TENZZA_GPUSCHED_PRED_NE; return true;
    case ExpressionType::COMPARE_LESSTHAN: out = flip ? TENZZA_GPUSCHED_PRED_GT : TENZZA_GPUSCHED_PRED_LT; return true;
    case ExpressionType::COMPARE_LESSTHANOREQUALTO: out = flip ? TENZZA_GPUSCHED_PRED_GE : TENZZA_GPUSCHED_PRED_LE; return true;
    case ExpressionType::COMPARE_GREATERTHAN: out = flip ? TENZZA_GPUSCHED_PRED_LT : TENZZA_GPUSCHED_PRED_GT; return true;
    case ExpressionType::COMPARE_GREATERTHANOREQUALTO: out = flip ? TENZZA_GPUSCHED_PRED_LE : TENZZA_GPUSCHED_PRED_GE; return true;
    default: return false;
    }
}

void PackWaveStageIrBlob(bool has_comp, const TenzzaExprProgramDesc &comp_prog,
                         bool has_having, const TenzzaExprProgramDesc &having_prog, std::vector<uint8_t> &blob_out) {
    blob_out.clear();
    if (!has_comp && !has_having) return;
    WaveStageBlobHeader hdr{kWaveStageBlobMagic, 1u, has_comp ? 1u : 0u, has_having ? 1u : 0u};
    blob_out.resize(sizeof(hdr) + (has_comp ? sizeof(TenzzaExprProgramDesc) : 0u) + (has_having ? sizeof(TenzzaExprProgramDesc) : 0u));
    uint8_t *p = blob_out.data();
    std::memcpy(p, &hdr, sizeof(hdr)); p += sizeof(hdr);
    if (has_comp) { std::memcpy(p, &comp_prog, sizeof(comp_prog)); p += sizeof(comp_prog); }
    if (has_having) std::memcpy(p, &having_prog, sizeof(having_prog));
}

bool ExpandComputedExprToTzdb(const Expression &expr, const std::unordered_map<uint64_t, ResolvedColSource> &bmap,
                              const std::unordered_map<uint64_t, unique_ptr<Expression>> &expr_map,
                              const vector<ColumnBinding> &cur_binds, unique_ptr<Expression> &out_expr, int depth = 0) {
    if (depth > 32) return false;
    const auto cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF || cls == ExpressionClass::BOUND_REF) {
        ColumnBinding cb;
        if (cls == ExpressionClass::BOUND_COLUMN_REF) {
            const auto &cr = expr.Cast<BoundColumnRefExpression>(); if (cr.depth != 0) return false; cb = cr.binding;
        } else {
            const idx_t i = expr.Cast<BoundReferenceExpression>().index; if (i >= cur_binds.size()) return false; cb = cur_binds[i];
        }
        auto eit = expr_map.find(PackBindKey(cb));
        if (eit != expr_map.end() && eit->second) { out_expr = eit->second->Copy(); return true; }
        auto bit = bmap.find(PackBindKey(cb));
        if (bit == bmap.end() || !bit->second.is_probe_tzdb || bit->second.has_shell_delta || !IsFixedScalarType(bit->second.src_type)) return false;
        out_expr = make_uniq<BoundColumnRefExpression>(bit->second.src_type, ColumnBinding(0xFFFFFFFDu, bit->second.tzdb_col_idx));
        return true;
    }
    out_expr = expr.Copy(); bool ok = true;
    ExpressionIterator::EnumerateChildren(*out_expr, [&](unique_ptr<Expression> &ch) {
        unique_ptr<Expression> repl;
        if (!ok || !ch || !ExpandComputedExprToTzdb(*ch, bmap, expr_map, cur_binds, repl, depth + 1)) { ok = false; return; }
        ch = std::move(repl);
    });
    return ok;
}

bool StepProjectionMaps(const ExecNode &proj, const vector<ColumnBinding> &child_binds, bool allow_computed,
                        std::unordered_map<uint64_t, ResolvedColSource> &bmap,
                        std::unordered_map<uint64_t, unique_ptr<Expression>> &cmap, std::string &err_out) {
    std::unordered_map<uint64_t, ResolvedColSource> nb;
    std::unordered_map<uint64_t, unique_ptr<Expression>> nc;
    for (size_t e = 0u; e < proj.expressions.size() && e < proj.output_bindings.size(); ++e) {
        if (!proj.expressions[e]) return FailLower(err_out, "pre_proj_null");
        ResolvedColSource rs;
        if (ResolveExprToColSource(*proj.expressions[e], bmap, child_binds, rs)) {
            nb[PackBindKey(proj.output_bindings[e])] = rs;
        } else if (allow_computed && IsFixedScalarType(proj.expressions[e]->return_type)) {
            unique_ptr<Expression> exp;
            if (!ExpandComputedExprToTzdb(*proj.expressions[e], bmap, cmap, child_binds, exp)) return FailLower(err_out, "pre_proj_computed");
            nc[PackBindKey(proj.output_bindings[e])] = std::move(exp);
        } else return FailLower(err_out, "pre_proj");
    }
    bmap.swap(nb); cmap.swap(nc); return true;
}

struct PredLowerCtx {
    GpuSchedulerLoweredPlan &plan;
    bool always_false = false;
    explicit PredLowerCtx(GpuSchedulerLoweredPlan &p) : plan(p) {}

    bool AddPred(const TenzzaGpuSchedPredSpec &ps, uint32_t in_off, uint32_t e3_idx) {
        if (plan.preds.size() >= 32u) return false;
        plan.preds.push_back(ps); plan.pred_in_offsets.push_back(in_off); plan.pred_e3_indices.push_back(e3_idx);
        return true;
    }
    bool AddColPred(uint32_t cidx, uint32_t op, int64_t loi, int64_t hii, double lof, double hif,
                    uint32_t flg, uint32_t in_off = 0u, uint32_t in_cnt = 0u) {
        const uint32_t fs = InternColSlot(plan.filter_tzdb_cols, cidx);
        if (plan.filter_tzdb_cols.size() > 16u) return false;
        TenzzaGpuSchedPredSpec ps{};
        ps.col_slot = fs; ps.op = op; ps.lo_i64 = loi; ps.hi_i64 = hii; ps.lo_f64 = lof; ps.hi_f64 = hif;
        ps.in_set_count = in_cnt; ps.flags = flg;
        return AddPred(ps, in_off, kNoE3IdxVal);
    }
    bool LowerViaE3(const Expression &expr, const std::unordered_map<uint64_t, ResolvedColSource> &bmap,
                    const vector<ColumnBinding> &cur_binds) {
        ExprLoweringOptions lopts; lopts.site = ExprLoweringSite::WHERE_FILTER;
        LoweredExprProgram prog = ExprProgramLowerer::LowerExpression(expr, lopts);
        if (!prog.ok || prog.produces_varchar || prog.uses_int128 || !prog.string_ops.empty() ||
            prog.program.output_dtype != TENZZA_DTYPE_BOOL) return false;
        std::vector<uint32_t> in2f(prog.inputs.size(), 0u);
        for (size_t i = 0u; i < prog.inputs.size(); ++i) {
            if (prog.inputs[i].is_bound_ref && prog.inputs[i].ref_index >= cur_binds.size()) return false;
            const ColumnBinding cb = prog.inputs[i].is_bound_ref ? cur_binds[prog.inputs[i].ref_index] : prog.inputs[i].binding;
            const auto it = bmap.find(PackBindKey(cb));
            if (it == bmap.end() || !it->second.is_probe_tzdb || it->second.has_shell_delta) return false;
            in2f[i] = InternColSlot(plan.filter_tzdb_cols, it->second.tzdb_col_idx);
            if (plan.filter_tzdb_cols.size() > 16u) return false;
        }
        if (!RemapE3ColRegs(prog.program, in2f, static_cast<uint32_t>(plan.filter_tzdb_cols.size()))) return false;
        const uint32_t e3_idx = static_cast<uint32_t>(plan.e3_progs.size());
        plan.e3_progs.push_back(prog.program);
        TenzzaGpuSchedPredSpec ps{}; return AddPred(ps, 0u, e3_idx);
    }
    bool LowerBoundFilter(const Expression &expr, const std::unordered_map<uint64_t, ResolvedColSource> &bmap,
                          const vector<ColumnBinding> &cur_binds) {
        const auto cls = expr.GetExpressionClass();
        if (cls == ExpressionClass::BOUND_CONSTANT) {
            const Value &v = expr.Cast<BoundConstantExpression>().value;
            if (v.IsNull() || (v.type().id() == LogicalTypeId::BOOLEAN && !v.GetValue<bool>())) always_false = true;
            return true;
        }
        if (cls == ExpressionClass::BOUND_CONJUNCTION && expr.GetExpressionType() == ExpressionType::CONJUNCTION_AND) {
            const auto &c = expr.Cast<BoundConjunctionExpression>();
            for (size_t i = 0u; i < c.children.size(); ++i)
                if (c.children[i] && !LowerBoundFilter(*c.children[i], bmap, cur_binds)) return false;
            return true;
        }
        ResolvedColSource rs;
        if (cls == ExpressionClass::BOUND_OPERATOR) {
            const auto &op = expr.Cast<BoundOperatorExpression>(); const auto et = op.GetExpressionType();
            if ((et == ExpressionType::OPERATOR_IS_NULL || et == ExpressionType::OPERATOR_IS_NOT_NULL) &&
                op.children.size() == 1u && op.children[0] && ResolveExprToColSource(*op.children[0], bmap, cur_binds, rs) && rs.is_probe_tzdb) {
                return AddColPred(rs.tzdb_col_idx, et == ExpressionType::OPERATOR_IS_NULL ? TENZZA_GPUSCHED_PRED_IS_NULL : TENZZA_GPUSCHED_PRED_IS_NOT_NULL, 0, 0, 0.0, 0.0, 0u);
            }
            if (et == ExpressionType::COMPARE_IN && op.children.size() >= 2u && op.children[0] && !IsFloatSqlType(op.children[0]->return_type) &&
                ResolveExprToColSource(*op.children[0], bmap, cur_binds, rs) && rs.is_probe_tzdb && !rs.has_shell_delta) {
                const uint32_t off = static_cast<uint32_t>(plan.in_set_pool.size()); bool ok_in = true;
                for (size_t i = 1u; i < op.children.size() && ok_in; ++i) {
                    if (!op.children[i] || op.children[i]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) { ok_in = false; break; }
                    const Value &cv = op.children[i]->Cast<BoundConstantExpression>().value;
                    if (cv.IsNull()) continue;
                    int64_t iv = 0LL; double fv = 0.0; uint32_t flg = 0u;
                    if (!ExtractFixedValueForPred(cv, rs.src_type, iv, fv, flg)) { ok_in = false; break; }
                    plan.in_set_pool.push_back(iv);
                }
                if (ok_in) {
                    const uint32_t cnt = static_cast<uint32_t>(plan.in_set_pool.size()) - off;
                    if (cnt == 0u) { always_false = true; return true; }
                    return AddColPred(rs.tzdb_col_idx, TENZZA_GPUSCHED_PRED_IN_SET, 0, 0, 0.0, 0.0, IsUnsignedSqlType(rs.src_type) ? kPredFlagUnsigned : 0u, off, cnt);
                }
                plan.in_set_pool.resize(off);
            }
        } else if (cls == ExpressionClass::BOUND_COMPARISON) {
            const auto &cmp = expr.Cast<BoundComparisonExpression>();
            if (cmp.left && cmp.right) {
                const bool lc = cmp.left->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT, rc = cmp.right->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT;
                TenzzaGpuSchedPredOp pop = TENZZA_GPUSCHED_PRED_EQ; int64_t iv = 0LL; double fv = 0.0; uint32_t flg = 0u;
                if (lc != rc && ResolveExprToColSource(rc ? *cmp.left : *cmp.right, bmap, cur_binds, rs) && rs.is_probe_tzdb && !rs.has_shell_delta && MapCompOp(cmp.GetExpressionType(), lc, pop)) {
                    const Value &cv = (rc ? *cmp.right : *cmp.left).Cast<BoundConstantExpression>().value;
                    if (cv.IsNull()) { always_false = true; return true; }
                    if (ExtractFixedValueForPred(cv, rs.src_type, iv, fv, flg)) return AddColPred(rs.tzdb_col_idx, pop, iv, 0, fv, 0.0, flg);
                }
            }
        } else if (cls == ExpressionClass::BOUND_BETWEEN) {
            const auto &bt = expr.Cast<BoundBetweenExpression>();
            if (bt.input && bt.lower && bt.upper && bt.lower->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
                bt.upper->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT && ResolveExprToColSource(*bt.input, bmap, cur_binds, rs) && rs.is_probe_tzdb && !rs.has_shell_delta) {
                const Value &lv = bt.lower->Cast<BoundConstantExpression>().value, &uv = bt.upper->Cast<BoundConstantExpression>().value;
                if (lv.IsNull() || uv.IsNull()) { always_false = true; return true; }
                int64_t loi = 0, hii = 0; double lof = 0.0, hif = 0.0; uint32_t f1 = 0u, f2 = 0u;
                if (ExtractFixedValueForPred(lv, rs.src_type, loi, lof, f1) && ExtractFixedValueForPred(uv, rs.src_type, hii, hif, f2)) {
                    if (bt.lower_inclusive && bt.upper_inclusive) return AddColPred(rs.tzdb_col_idx, TENZZA_GPUSCHED_PRED_BETWEEN, loi, hii, lof, hif, f1);
                    return AddColPred(rs.tzdb_col_idx, bt.lower_inclusive ? TENZZA_GPUSCHED_PRED_GE : TENZZA_GPUSCHED_PRED_GT, loi, 0, lof, 0.0, f1) &&
                           AddColPred(rs.tzdb_col_idx, bt.upper_inclusive ? TENZZA_GPUSCHED_PRED_LE : TENZZA_GPUSCHED_PRED_LT, hii, 0, hif, 0.0, f1);
                }
            }
        }
        return LowerViaE3(expr, bmap, cur_binds);
    }
};

bool LowerTzdbScanChain(ClientContext &ctx, const ExecNode &subroot, PredLowerCtx *pctx,
                        std::shared_ptr<TzdbTableHandle> &tz_out,
                        std::unordered_map<uint64_t, ResolvedColSource> &bmap_out,
                        std::unordered_map<uint64_t, unique_ptr<Expression>> *comp_exprs_out,
                        std::vector<uint32_t> *touched_out, bool *has_preds_out, std::string &err_out) {
    if (has_preds_out) *has_preds_out = false;
    std::vector<const ExecNode *> chain; const ExecNode *cur = &subroot;
    for (int s = 0; cur && s < 128; ++s) {
        chain.push_back(cur);
        if (cur->kind == ExecNodeKind::SEQ_SCAN || cur->kind == ExecNodeKind::DIRECT_STORAGE_SCAN) break;
        if ((cur->kind == ExecNodeKind::PROJECTION || cur->kind == ExecNodeKind::FILTER) && cur->children.size() == 1u && cur->children[0]) { cur = cur->children[0].get(); continue; }
        return FailLower(err_out, "unexpected_scan_chain_node");
    }
    if (chain.empty() || (chain.back()->kind != ExecNodeKind::SEQ_SCAN && chain.back()->kind != ExecNodeKind::DIRECT_STORAGE_SCAN))
        return FailLower(err_out, "missing_tzdb_scan");
    const ExecNode &scan = *chain.back();
    tz_out = ResolveTzdbHandle(ctx, scan);
    if (!tz_out) return FailLower(err_out, "tzdb_handle_not_found");

    const bool ds = (scan.kind == ExecNodeKind::DIRECT_STORAGE_SCAN);
    const auto &cids = (ds && !scan.direct_storage.column_ids.empty()) ? scan.direct_storage.column_ids : scan.column_ids;
    const auto &pids = (ds && !scan.direct_storage.projection_ids.empty()) ? scan.direct_storage.projection_ids : scan.projection_ids;
    const TableFilterSet *tfs = (ds && scan.direct_storage.table_filters) ? scan.direct_storage.table_filters.get() : scan.table_filters.get();
    const bool use_proj = !pids.empty() && (scan.table_function.projection_pushdown || pids.size() == scan.output_bindings.size());

    bmap_out.clear(); if (comp_exprs_out) comp_exprs_out->clear();
    for (size_t i = 0u; i < scan.output_bindings.size(); ++i) {
        const idx_t rel = use_proj ? (i < pids.size() ? pids[i] : DConstants::INVALID_INDEX) : static_cast<idx_t>(i);
        if (rel >= cids.size()) return FailLower(err_out, "scan_col_oob");
        if (cids[rel].IsEmptyColumn()) continue;
        if (cids[rel].IsRowIdColumn() || cids[rel].IsVirtualColumn()) return FailLower(err_out, "virtual_col");
        const uint32_t cidx = static_cast<uint32_t>(cids[rel].GetPrimaryIndex());
        if (cidx >= tz_out->num_cols() || tz_out->ColumnHasRefChunks(cidx)) return FailLower(err_out, "invalid_or_ref_col");
        ResolvedColSource rs; rs.tzdb_col_idx = cidx; rs.src_type = tz_out->duckdb_types()[cidx];
        bmap_out[PackBindKey(scan.output_bindings[i])] = rs;
        if (touched_out) (void)InternColSlot(*touched_out, cidx);
    }
    if (tfs) {
        for (auto it = tfs->filters.begin(); it != tfs->filters.end(); ++it) {
            if (!it->second) continue;
            if (it->first >= cids.size() || cids[it->first].IsRowIdColumn() || cids[it->first].IsVirtualColumn() || cids[it->first].IsEmptyColumn()) return FailLower(err_out, "invalid_tf_col");
            const uint32_t cidx = static_cast<uint32_t>(cids[it->first].GetPrimaryIndex());
            if (cidx >= tz_out->num_cols()) return FailLower(err_out, "tf_col_oob");
            if (touched_out) (void)InternColSlot(*touched_out, cidx);
            if (has_preds_out) *has_preds_out = true;
            if (pctx) {
                const TableFilter *tfp = it->second.get();
                while (tfp && tfp->filter_type == TableFilterType::OPTIONAL_FILTER) tfp = tfp->Cast<OptionalFilter>().child_filter.get();
                if (!tfp) continue;
                const LogicalType &ct = tz_out->duckdb_types()[cidx];
                auto tf_expr = tfp->ToExpression(BoundReferenceExpression(ct, 0u));
                if (!tf_expr) return FailLower(err_out, "tf_to_expr_null");
                std::unordered_map<uint64_t, ResolvedColSource> smap; ResolvedColSource rs; rs.tzdb_col_idx = cidx; rs.src_type = ct;
                const ColumnBinding sb(0xFFFFFFFEu, 0u); smap[PackBindKey(sb)] = rs; vector<ColumnBinding> sbinds(1u, sb);
                if (!pctx->LowerBoundFilter(*tf_expr, smap, sbinds)) return FailLower(err_out, "tf_lower_failed");
            }
        }
    }
    if (!scan.expressions.empty() && has_preds_out) *has_preds_out = true;
    if (pctx) for (size_t i = 0u; i < scan.expressions.size(); ++i)
        if (scan.expressions[i] && !pctx->LowerBoundFilter(*scan.expressions[i], bmap_out, scan.output_bindings)) return FailLower(err_out, "scan_expr_failed");

    std::unordered_map<uint64_t, unique_ptr<Expression>> local_comp;
    for (size_t idx = chain.size() - 1u; idx > 0u; --idx) {
        const ExecNode &node = *chain[idx - 1u], &child = *chain[idx];
        if (node.kind == ExecNodeKind::FILTER) {
            if (!node.expressions.empty() && has_preds_out) *has_preds_out = true;
            if (pctx) for (size_t e = 0u; e < node.expressions.size(); ++e)
                if (node.expressions[e] && !pctx->LowerBoundFilter(*node.expressions[e], bmap_out, child.output_bindings)) return FailLower(err_out, "filter_expr_failed");
            if (!node.projection_map.empty()) {
                std::unordered_map<uint64_t, ResolvedColSource> nb; std::unordered_map<uint64_t, unique_ptr<Expression>> nc;
                for (size_t p = 0u; p < node.projection_map.size() && p < node.output_bindings.size(); ++p) {
                    const idx_t si = node.projection_map[p];
                    if (si < child.output_bindings.size()) {
                        const uint64_t ok = PackBindKey(child.output_bindings[si]), nk = PackBindKey(node.output_bindings[p]);
                        auto it = bmap_out.find(ok); if (it != bmap_out.end()) nb[nk] = it->second;
                        auto cit = local_comp.find(ok); if (cit != local_comp.end() && cit->second) nc[nk] = cit->second->Copy();
                    }
                }
                bmap_out.swap(nb); local_comp.swap(nc);
            }
        } else if (node.kind == ExecNodeKind::PROJECTION) {
            if (!StepProjectionMaps(node, child.output_bindings, comp_exprs_out != nullptr, bmap_out, local_comp, err_out)) return false;
        }
    }
    if (comp_exprs_out) *comp_exprs_out = std::move(local_comp);
    return true;
}

uint32_t PickSmallestNonRefTzdbCol(const TzdbTableHandle &tz) {
    uint32_t best = 0u; uint64_t best_b = std::numeric_limits<uint64_t>::max();
    for (uint32_t c = 0u; c < tz.num_cols(); ++c)
        if (!tz.ColumnHasRefChunks(c) && IsFixedScalarType(tz.duckdb_types()[c]) && tz.ColumnCompressedBytes(c) < best_b) { best_b = tz.ColumnCompressedBytes(c); best = c; }
    return best;
}

bool RewriteExprToPosRefs(unique_ptr<Expression> &expr, const std::unordered_map<uint64_t, size_t> &b2p, const vector<LogicalType> &in_types) {
    if (!expr) return false;
    if (expr->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const auto &cr = expr->Cast<BoundColumnRefExpression>(); if (cr.depth != 0) return false;
        auto it = b2p.find(PackBindKey(cr.binding)); if (it == b2p.end() || it->second >= in_types.size()) return false;
        expr = make_uniq<BoundReferenceExpression>(in_types[it->second], static_cast<storage_t>(it->second)); return true;
    }
    if (expr->GetExpressionClass() == ExpressionClass::BOUND_REF) return expr->Cast<BoundReferenceExpression>().index < in_types.size();
    bool ok = true;
    ExpressionIterator::EnumerateChildren(*expr, [&](unique_ptr<Expression> &ch) { if (ok && !RewriteExprToPosRefs(ch, b2p, in_types)) ok = false; });
    return ok;
}

bool ApplyPostOps(ClientContext &ctx, const std::vector<const ExecNode *> &ops, ColumnDataCollection &src,
                  const vector<ColumnBinding> &src_binds, ColumnDataCollection &dst, std::string &err_out) {
    ColumnDataCollection *cur = &src; vector<ColumnBinding> cbinds = src_binds; unique_ptr<ColumnDataCollection> mid_owner;
    for (size_t step = 0u; step < ops.size(); ++step) {
        const ExecNode &op = *ops[step]; const bool last = (step + 1u == ops.size());
        unique_ptr<ColumnDataCollection> next_owner;
        ColumnDataCollection *out_p = last ? &dst : (next_owner = make_uniq<ColumnDataCollection>(ctx, op.output_types)).get();
        ColumnDataScanState ss; cur->InitializeScan(ss); DataChunk ic, oc; cur->InitializeScanChunk(ic);
        ColumnDataAppendState as; out_p->InitializeAppend(as);
        if (op.kind == ExecNodeKind::ORDER_BY || op.kind == ExecNodeKind::FILTER) {
            oc.InitializeEmpty(out_p->Types());
            while (cur->Scan(ss, ic)) {
                if (ic.size() == 0u) continue;
                for (size_t c = 0u; c < oc.ColumnCount(); ++c) {
                    const idx_t sc = (!op.projection_map.empty() && c < op.projection_map.size()) ? op.projection_map[c] : static_cast<idx_t>(c);
                    if (sc >= ic.ColumnCount()) return FailLower(err_out, "post_proj_map_oob");
                    oc.data[c].Reference(ic.data[sc]);
                }
                oc.SetCardinality(ic.size()); out_p->Append(as, oc);
            }
        } else if (op.kind == ExecNodeKind::PROJECTION) {
            if (op.expressions.size() != out_p->ColumnCount()) return FailLower(err_out, "post_proj_arity");
            std::unordered_map<uint64_t, size_t> b2p; for (size_t i = 0u; i < cbinds.size(); ++i) b2p[PackBindKey(cbinds[i])] = i;
            ExpressionExecutor ex(ctx); vector<unique_ptr<Expression>> rw;
            for (size_t i = 0u; i < op.expressions.size(); ++i) {
                if (!op.expressions[i]) return FailLower(err_out, "null_post_proj");
                auto cp = op.expressions[i]->Copy();
                if (!RewriteExprToPosRefs(cp, b2p, cur->Types())) return FailLower(err_out, "post_proj_rewrite");
                ex.AddExpression(*cp); rw.push_back(std::move(cp));
            }
            oc.Initialize(ctx, out_p->Types());
            while (cur->Scan(ss, ic)) { if (ic.size() == 0u) continue; oc.Reset(); ex.Execute(ic, oc); oc.Flatten(); out_p->Append(as, oc); }
        } else return FailLower(err_out, "unexpected_post_op");
        cbinds = op.output_bindings; if (!last) { mid_owner = std::move(next_owner); cur = mid_owner.get(); }
    }
    return true;
}

bool WriteScalarI128ToVector(Vector &vec, idx_t r, __int128 v, const LogicalType &lt) {
    switch (lt.id()) {
    case LogicalTypeId::BOOLEAN: FlatVector::GetData<bool>(vec)[r] = (v != 0); return true;
    case LogicalTypeId::TINYINT: FlatVector::GetData<int8_t>(vec)[r] = static_cast<int8_t>(v); return true;
    case LogicalTypeId::SMALLINT: FlatVector::GetData<int16_t>(vec)[r] = static_cast<int16_t>(v); return true;
    case LogicalTypeId::INTEGER: case LogicalTypeId::DATE: FlatVector::GetData<int32_t>(vec)[r] = static_cast<int32_t>(v); return true;
    case LogicalTypeId::BIGINT: case LogicalTypeId::TIMESTAMP: case LogicalTypeId::TIMESTAMP_SEC:
    case LogicalTypeId::TIMESTAMP_MS: case LogicalTypeId::TIMESTAMP_NS: FlatVector::GetData<int64_t>(vec)[r] = static_cast<int64_t>(v); return true;
    case LogicalTypeId::UTINYINT: FlatVector::GetData<uint8_t>(vec)[r] = static_cast<uint8_t>(v); return true;
    case LogicalTypeId::USMALLINT: FlatVector::GetData<uint16_t>(vec)[r] = static_cast<uint16_t>(v); return true;
    case LogicalTypeId::UINTEGER: FlatVector::GetData<uint32_t>(vec)[r] = static_cast<uint32_t>(v); return true;
    case LogicalTypeId::UBIGINT: FlatVector::GetData<uint64_t>(vec)[r] = static_cast<uint64_t>(v); return true;
    case LogicalTypeId::HUGEINT: FlatVector::GetData<hugeint_t>(vec)[r] = MakeHugeintFromI128(v); return true;
    case LogicalTypeId::UHUGEINT: { const unsigned __int128 u = static_cast<unsigned __int128>(v); FlatVector::GetData<uhugeint_t>(vec)[r] = uhugeint_t{static_cast<uint64_t>(u), static_cast<uint64_t>(u >> 64u)}; return true; }
    case LogicalTypeId::DOUBLE: FlatVector::GetData<double>(vec)[r] = static_cast<double>(v); return true;
    case LogicalTypeId::FLOAT: FlatVector::GetData<float>(vec)[r] = static_cast<float>(v); return true;
    case LogicalTypeId::DECIMAL:
        if (lt.InternalType() == PhysicalType::INT16) { FlatVector::GetData<int16_t>(vec)[r] = static_cast<int16_t>(v); return true; }
        if (lt.InternalType() == PhysicalType::INT32) { FlatVector::GetData<int32_t>(vec)[r] = static_cast<int32_t>(v); return true; }
        if (lt.InternalType() == PhysicalType::INT64) { FlatVector::GetData<int64_t>(vec)[r] = static_cast<int64_t>(v); return true; }
        if (lt.InternalType() == PhysicalType::INT128) { FlatVector::GetData<hugeint_t>(vec)[r] = MakeHugeintFromI128(v); return true; }
        return false;
    default: return false;
    }
}

bool ExtractBuildKeyOrPayload(const DataChunk &ch, size_t ci, idx_t r, const LogicalType &lt, bool is_key, int64_t &out_i64, bool &is_null) {
    const Value v = ch.data[ci].GetValue(r);
    if (v.IsNull()) { is_null = true; out_i64 = 0LL; return true; }
    is_null = false;
    if (is_key && lt.id() == LogicalTypeId::FLOAT) {
        const float f = v.GetValue<float>(); uint32_t b = 0u;
        if (std::isnan(f)) b = 0x7FC00000u; else if (f != 0.0f) std::memcpy(&b, &f, 4u);
        out_i64 = static_cast<int64_t>(static_cast<uint64_t>(b)); return true;
    }
    if (is_key && lt.id() == LogicalTypeId::DOUBLE) {
        const double d = v.GetValue<double>(); uint64_t b = 0ULL;
        if (std::isnan(d)) b = 0x7FF8000000000000ULL; else if (d != 0.0) std::memcpy(&b, &d, 8u);
        out_i64 = static_cast<int64_t>(b); return true;
    }
    if (!is_key && lt.id() == LogicalTypeId::UBIGINT) return false;
    __int128 vi = 0; if (!ExtractFixedI128(v, lt, vi)) return false;
    out_i64 = (lt.id() == LogicalTypeId::UBIGINT) ? static_cast<int64_t>(static_cast<uint64_t>(vi)) : static_cast<int64_t>(vi);
    return true;
}

bool PeelTopSpine(const ExecNode &root, std::vector<const ExecNode *> &op, const ExecNode *&lim,
                  const ExecNode *&ord, std::vector<const ExecNode *> &mp, const ExecNode *&having_flt, const ExecNode *&core) {
    op.clear(); mp.clear(); lim = ord = having_flt = core = nullptr; const ExecNode *cur = &root;
    for (int s = 0; cur && cur->kind == ExecNodeKind::PROJECTION && s < 16; ++s) { op.push_back(cur); cur = (cur->children.size() == 1u) ? cur->children[0].get() : nullptr; }
    if (!cur) return false;
    if (cur->kind == ExecNodeKind::TOP_N) { lim = ord = cur; cur = (cur->children.size() == 1u) ? cur->children[0].get() : nullptr; }
    else if (cur->kind == ExecNodeKind::LIMIT) { lim = cur; cur = (cur->children.size() == 1u) ? cur->children[0].get() : nullptr; if (cur && cur->kind == ExecNodeKind::ORDER_BY) { ord = cur; cur = (cur->children.size() == 1u) ? cur->children[0].get() : nullptr; } }
    for (int s = 0; cur && cur->kind == ExecNodeKind::PROJECTION && s < 16; ++s) { mp.push_back(cur); cur = (cur->children.size() == 1u) ? cur->children[0].get() : nullptr; }
    if (cur && cur->kind == ExecNodeKind::FILTER && cur->children.size() == 1u && cur->children[0] && cur->children[0]->kind == ExecNodeKind::AGGREGATE) {
        having_flt = cur; cur = cur->children[0].get();
    }
    core = cur; return core != nullptr;
}

void PinProbeKeyToSlot0(GpuSchedulerLoweredPlan &out, uint32_t pk_cidx) {
    auto it = std::find(out.filter_tzdb_cols.begin(), out.filter_tzdb_cols.end(), pk_cidx);
    const bool was_absent = (it == out.filter_tzdb_cols.end());
    const uint32_t old_pos = was_absent ? 0u : static_cast<uint32_t>(it - out.filter_tzdb_cols.begin());
    const size_t old_sz = out.filter_tzdb_cols.size();
    if (was_absent) out.filter_tzdb_cols.insert(out.filter_tzdb_cols.begin(), pk_cidx);
    else if (old_pos != 0u) std::swap(out.filter_tzdb_cols[0], out.filter_tzdb_cols[old_pos]);
    else return;
    std::vector<uint32_t> smap(old_sz, 0u);
    for (size_t i = 0u; i < old_sz; ++i) smap[i] = was_absent ? static_cast<uint32_t>(i + 1u) : ((i == 0u) ? old_pos : ((i == old_pos) ? 0u : static_cast<uint32_t>(i)));
    for (size_t p = 0u; p < out.preds.size(); ++p) if (out.pred_e3_indices[p] == kNoE3IdxVal && out.preds[p].col_slot < smap.size()) out.preds[p].col_slot = smap[out.preds[p].col_slot];
    for (size_t e = 0u; e < out.e3_progs.size(); ++e) (void)RemapE3ColRegs(out.e3_progs[e], smap, static_cast<uint32_t>(out.filter_tzdb_cols.size()));
}

bool TryMakeFixedI64Val(const Value &v, const LogicalType &src_t, bool is_unsigned, Value &out_v) {
    __int128 vi = 0;
    if (!ExtractFixedI128(v, src_t, vi)) return false;
    if (is_unsigned) {
        if (vi < 0 || vi > static_cast<__int128>(std::numeric_limits<uint64_t>::max())) return false;
        out_v = Value::UBIGINT(static_cast<uint64_t>(vi)); return true;
    }
    if (vi < static_cast<__int128>(std::numeric_limits<int64_t>::min()) || vi > static_cast<__int128>(std::numeric_limits<int64_t>::max())) return false;
    out_v = Value::BIGINT(static_cast<int64_t>(vi)); return true;
}

bool AlignHavingConstToType(unique_ptr<Expression> &expr, const LogicalType &target) {
    if (!expr || expr->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) return true;
    const Value &v = expr->Cast<BoundConstantExpression>().value;
    if (v.IsNull()) { expr = make_uniq<BoundConstantExpression>(Value(target)); return true; }
    if (expr->return_type == target) return true;
    if (target.id() == LogicalTypeId::BIGINT || target.id() == LogicalTypeId::UBIGINT) {
        Value nv; if (!TryMakeFixedI64Val(v, v.type(), target.id() == LogicalTypeId::UBIGINT, nv)) return false;
        expr = make_uniq<BoundConstantExpression>(std::move(nv)); return true;
    }
    if (IsFloatSqlType(target)) {
        Value cv; std::string ce; if (!v.DefaultTryCastAs(target, cv, &ce, false) || cv.IsNull()) return false;
        expr = make_uniq<BoundConstantExpression>(std::move(cv)); return true;
    }
    return false;
}

bool HaveMatchingHavingScale(const LogicalType &a, const LogicalType &b) {
    if (a.id() == LogicalTypeId::SQLNULL || b.id() == LogicalTypeId::SQLNULL) return true;
    const bool ad = (a.id() == LogicalTypeId::DECIMAL), bd = (b.id() == LogicalTypeId::DECIMAL);
    return ad == bd && (!ad || DecimalType::GetScale(a) == DecimalType::GetScale(b));
}

bool RewriteHavingExprRec(ClientContext &ctx, const Expression &expr, const ExecNode &agg, const GpuSchedulerLoweredPlan &plan,
                          const std::unordered_map<uint64_t, size_t> &agg_b2pos, unique_ptr<Expression> &out, int depth = 0) {
    if (depth > 32) return false;
    const uint32_t K = static_cast<uint32_t>(plan.group_key_outs.size());
    const auto cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF || cls == ExpressionClass::BOUND_REF) {
        size_t pos = std::numeric_limits<size_t>::max();
        if (cls == ExpressionClass::BOUND_COLUMN_REF) {
            const auto &cr = expr.Cast<BoundColumnRefExpression>(); if (cr.depth != 0) return false;
            auto it = agg_b2pos.find(PackBindKey(cr.binding));
            if (it != agg_b2pos.end()) pos = it->second;
            else if (cr.binding.table_index == agg.group_index && cr.binding.column_index < K) pos = cr.binding.column_index;
            else if (cr.binding.table_index == agg.aggregate_index && cr.binding.column_index < plan.agg_outs.size()) pos = K + cr.binding.column_index;
        } else pos = expr.Cast<BoundReferenceExpression>().index;
        if (pos < K) {
            const auto &gk = plan.group_key_outs[pos];
            if (gk.has_shell_delta || gk.is_varchar_dict) return false;
            const LogicalType ht = IsFloatSqlType(gk.tzdb_type) ? gk.tzdb_type : (IsUnsignedSqlType(gk.tzdb_type) ? LogicalType::UBIGINT : LogicalType::BIGINT);
            out = make_uniq<BoundReferenceExpression>(ht, static_cast<storage_t>(pos)); return true;
        }
        if (pos >= K && (pos - K) < plan.agg_outs.size()) {
            const auto &ao = plan.agg_outs[pos - K];
            if (ao.has_shell_delta || ao.kind == GpuSchedAggOutKind::AVG_I128 || ao.kind == GpuSchedAggOutKind::AVG_F64) return false;
            const bool is_f = (ao.kind == GpuSchedAggOutKind::SUM_F64 || ao.kind == GpuSchedAggOutKind::MIN_F64 || ao.kind == GpuSchedAggOutKind::MAX_F64);
            const bool is_cnt = (ao.kind == GpuSchedAggOutKind::COUNT_STAR || ao.kind == GpuSchedAggOutKind::COUNT_COL);
            const LogicalType ht = is_f ? LogicalType::DOUBLE : ((!is_cnt && ao.input_is_unsigned_u64) ? LogicalType::UBIGINT : LogicalType::BIGINT);
            out = make_uniq<BoundReferenceExpression>(ht, static_cast<storage_t>((K > 0u) ? (K + ao.primary_slot) : ao.primary_slot)); return true;
        }
        return false;
    }
    if (cls == ExpressionClass::BOUND_CONSTANT) {
        const Value &v = expr.Cast<BoundConstantExpression>().value;
        if (!v.IsNull() && (expr.return_type.id() == LogicalTypeId::HUGEINT || expr.return_type.id() == LogicalTypeId::DECIMAL)) {
            Value nv; if (!TryMakeFixedI64Val(v, expr.return_type, false, nv)) return false;
            out = make_uniq<BoundConstantExpression>(std::move(nv)); return true;
        }
        out = expr.Copy(); return true;
    }
    if (cls == ExpressionClass::BOUND_CAST) {
        const auto &bc = expr.Cast<BoundCastExpression>();
        if (bc.try_cast || !bc.child || !HaveMatchingHavingScale(bc.child->return_type, bc.return_type)) return false;
        const LogicalType &st = bc.child->return_type, &dt = bc.return_type;
        unique_ptr<Expression> ch;
        if (!RewriteHavingExprRec(ctx, *bc.child, agg, plan, agg_b2pos, ch, depth + 1)) return false;
        const auto tid = dt.id(), cid = ch->return_type.id();
        if ((((tid == LogicalTypeId::HUGEINT || tid == LogicalTypeId::DECIMAL || tid == LogicalTypeId::BIGINT) && cid == LogicalTypeId::BIGINT && !IsUnsignedSqlType(st) && !IsFloatSqlType(st)) ||
             (tid == LogicalTypeId::UBIGINT && cid == LogicalTypeId::UBIGINT && IsUnsignedSqlType(st)) ||
             (tid == LogicalTypeId::DOUBLE && cid == LogicalTypeId::DOUBLE && IsFloatSqlType(st)))) {
            out = std::move(ch); return true;
        }
        if (st.id() == LogicalTypeId::DECIMAL || dt.id() == LogicalTypeId::DECIMAL || !IsFixedScalarType(dt)) return false;
        out = BoundCastExpression::AddCastToType(ctx, std::move(ch), dt); return out != nullptr;
    }
    if (cls == ExpressionClass::BOUND_COMPARISON) {
        const auto &cmp = expr.Cast<BoundComparisonExpression>(); unique_ptr<Expression> nl, nr;
        if (!cmp.left || !cmp.right || !HaveMatchingHavingScale(cmp.left->return_type, cmp.right->return_type) ||
            !RewriteHavingExprRec(ctx, *cmp.left, agg, plan, agg_b2pos, nl, depth + 1) ||
            !RewriteHavingExprRec(ctx, *cmp.right, agg, plan, agg_b2pos, nr, depth + 1)) return false;
        if (nl->return_type != nr->return_type &&
            !(nr->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT && AlignHavingConstToType(nr, nl->return_type)) &&
            !(nl->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT && AlignHavingConstToType(nl, nr->return_type))) return false;
        out = make_uniq<BoundComparisonExpression>(cmp.GetExpressionType(), std::move(nl), std::move(nr)); return true;
    }
    if (cls == ExpressionClass::BOUND_BETWEEN) {
        const auto &bt = expr.Cast<BoundBetweenExpression>(); unique_ptr<Expression> ni, nl, nu;
        if (!bt.input || !bt.lower || !bt.upper ||
            !HaveMatchingHavingScale(bt.input->return_type, bt.lower->return_type) ||
            !HaveMatchingHavingScale(bt.input->return_type, bt.upper->return_type) ||
            !RewriteHavingExprRec(ctx, *bt.input, agg, plan, agg_b2pos, ni, depth + 1) ||
            !RewriteHavingExprRec(ctx, *bt.lower, agg, plan, agg_b2pos, nl, depth + 1) ||
            !RewriteHavingExprRec(ctx, *bt.upper, agg, plan, agg_b2pos, nu, depth + 1) ||
            !AlignHavingConstToType(nl, ni->return_type) || !AlignHavingConstToType(nu, ni->return_type)) return false;
        out = make_uniq<BoundBetweenExpression>(std::move(ni), std::move(nl), std::move(nu), bt.lower_inclusive, bt.upper_inclusive); return true;
    }
    if (cls == ExpressionClass::BOUND_CONJUNCTION || cls == ExpressionClass::BOUND_OPERATOR) {
        const bool is_cj = (cls == ExpressionClass::BOUND_CONJUNCTION);
        const auto &kids = is_cj ? expr.Cast<BoundConjunctionExpression>().children : expr.Cast<BoundOperatorExpression>().children;
        const auto et = expr.GetExpressionType();
        auto nc = is_cj ? make_uniq<BoundConjunctionExpression>(et) : unique_ptr<BoundConjunctionExpression>();
        auto no = is_cj ? unique_ptr<BoundOperatorExpression>() : make_uniq<BoundOperatorExpression>(et, expr.return_type);
        for (size_t i = 0u; i < kids.size(); ++i) {
            unique_ptr<Expression> ch;
            if (!kids[i] || !RewriteHavingExprRec(ctx, *kids[i], agg, plan, agg_b2pos, ch, depth + 1)) return false;
            if (!is_cj && i > 0u && (et == ExpressionType::COMPARE_IN || et == ExpressionType::COMPARE_NOT_IN) &&
                (!HaveMatchingHavingScale(kids[0]->return_type, kids[i]->return_type) || !AlignHavingConstToType(ch, no->children[0]->return_type))) return false;
            (is_cj ? nc->children : no->children).push_back(std::move(ch));
        }
        out = is_cj ? unique_ptr<Expression>(std::move(nc)) : unique_ptr<Expression>(std::move(no)); return true;
    }
    return false;
}

bool LowerHavingFilterForPlan(ClientContext &ctx, const ExecNode &having_flt, const ExecNode &agg, GpuSchedulerLoweredPlan &out) {
    if (having_flt.expressions.empty()) return false;
    std::unordered_map<uint64_t, size_t> agg_b2pos;
    for (size_t i = 0u; i < agg.output_bindings.size(); ++i) agg_b2pos[PackBindKey(agg.output_bindings[i])] = i;
    unique_ptr<Expression> combined;
    if (having_flt.expressions.size() == 1u) {
        if (!having_flt.expressions[0] || !RewriteHavingExprRec(ctx, *having_flt.expressions[0], agg, out, agg_b2pos, combined)) return false;
    } else {
        auto conj = make_uniq<BoundConjunctionExpression>(ExpressionType::CONJUNCTION_AND);
        for (size_t i = 0u; i < having_flt.expressions.size(); ++i) {
            unique_ptr<Expression> ch;
            if (!having_flt.expressions[i] || !RewriteHavingExprRec(ctx, *having_flt.expressions[i], agg, out, agg_b2pos, ch)) return false;
            conj->children.push_back(std::move(ch));
        }
        combined = std::move(conj);
    }
    ExprLoweringOptions lopts; lopts.site = ExprLoweringSite::WHERE_FILTER;
    LoweredExprProgram prog = ExprProgramLowerer::LowerExpression(*combined, lopts);
    if (!prog.ok || prog.uses_int128 || prog.produces_varchar || !prog.string_ops.empty() || prog.program.output_dtype != TENZZA_DTYPE_BOOL) return false;
    const uint32_t K = static_cast<uint32_t>(out.group_key_outs.size()), A = static_cast<uint32_t>(out.agg_specs.size());
    const uint32_t view_cnt = (K > 0u) ? (K + A) : A;
    std::vector<uint32_t> in2slot(prog.inputs.size(), 0u);
    for (size_t i = 0u; i < prog.inputs.size(); ++i) {
        if (!prog.inputs[i].is_bound_ref || prog.inputs[i].ref_index >= view_cnt) return false;
        in2slot[i] = static_cast<uint32_t>(prog.inputs[i].ref_index);
    }
    if (!RemapE3ColRegs(prog.program, in2slot, view_cnt)) return false;
    out.having_expr = prog.program; out.has_having_expr = true; return true;
}

void BuildWarmUnifiedViewPlan(GpuSchedulerLoweredPlan &out) {
    out.warm_plan_valid = false;
    out.warm_tzdb_cols.clear(); out.warm_preds.clear(); out.warm_pred_in_offsets.clear();
    out.warm_pred_e3_indices.clear(); out.warm_e3_progs.clear();
    out.warm_group_key_slots.clear(); out.warm_agg_specs.clear(); out.warm_stage_ir_blob.clear();
    if (!out.tz_handle || out.sip_pair_mode || out.sip_join_node != nullptr) return;
    std::vector<uint32_t> f2w(out.filter_tzdb_cols.size(), 0u), p2w(out.payload_tzdb_cols.size(), 0u);
    for (size_t i = 0u; i < out.filter_tzdb_cols.size(); ++i) f2w[i] = InternColSlot(out.warm_tzdb_cols, out.filter_tzdb_cols[i]);
    for (size_t i = 0u; i < out.payload_tzdb_cols.size(); ++i) p2w[i] = InternColSlot(out.warm_tzdb_cols, out.payload_tzdb_cols[i]);
    if (out.warm_tzdb_cols.empty()) out.warm_tzdb_cols.push_back(PickSmallestNonRefTzdbCol(*out.tz_handle));
    if (out.warm_tzdb_cols.size() > (out.has_computed_agg_expr ? 15u : 16u)) return;
    const uint32_t wn = static_cast<uint32_t>(out.warm_tzdb_cols.size());
    out.warm_preds = out.preds; out.warm_pred_in_offsets = out.pred_in_offsets;
    out.warm_pred_e3_indices = out.pred_e3_indices; out.warm_e3_progs = out.e3_progs;
    for (size_t p = 0u; p < out.warm_preds.size(); ++p)
        if (out.warm_pred_e3_indices[p] == kNoE3IdxVal) { if (out.warm_preds[p].col_slot >= f2w.size()) return; out.warm_preds[p].col_slot = f2w[out.warm_preds[p].col_slot]; }
    for (size_t e = 0u; e < out.warm_e3_progs.size(); ++e) if (!RemapE3ColRegs(out.warm_e3_progs[e], f2w, wn)) return;
    out.warm_group_key_slots.resize(out.group_key_payload_slots.size(), 0u);
    for (size_t k = 0u; k < out.group_key_payload_slots.size(); ++k) { if (out.group_key_payload_slots[k] >= p2w.size()) return; out.warm_group_key_slots[k] = p2w[out.group_key_payload_slots[k]]; }
    out.warm_agg_specs = out.agg_specs;
    for (size_t a = 0u; a < out.warm_agg_specs.size(); ++a) {
        auto &sp = out.warm_agg_specs[a];
        if (sp.agg_op != TENZZA_GPUSCHED_AGG_COUNT_STAR && sp.payload_col_slot != TENZZA_NO_COL) { if (sp.payload_col_slot >= p2w.size()) return; sp.payload_col_slot = p2w[sp.payload_col_slot]; }
    }
    if (out.has_computed_agg_expr) { out.warm_computed_agg_expr = out.computed_agg_expr; if (!RemapE3ColRegs(out.warm_computed_agg_expr, p2w, wn)) return; }
    PackWaveStageIrBlob(out.has_computed_agg_expr, out.warm_computed_agg_expr, out.has_having_expr, out.having_expr, out.warm_stage_ir_blob);
    out.warm_plan_valid = true;
}

void FillScanAggDescImpl(const GpuSchedulerLoweredPlan &p, uint64_t qid, uint64_t ctok, uint32_t mg,
                         GpuSchedAggHostBufs &b, bool warm, TenzzaGpuSchedScanAggDesc &d) {
    std::memset(&d, 0, sizeof(d));
    const auto &preds = warm ? p.warm_preds : p.preds;
    const auto &gslots = warm ? p.warm_group_key_slots : p.group_key_payload_slots;
    const auto &aggs = warm ? p.warm_agg_specs : p.agg_specs;
    d.query_id = qid; d.cancel_token_handle = ctok; d.num_rgs = p.num_rgs; d.max_groups = mg;
    d.num_filter_cols = static_cast<uint32_t>(warm ? p.warm_tzdb_cols.size() : p.filter_tzdb_cols.size());
    d.num_payload_cols = static_cast<uint32_t>(warm ? p.warm_tzdb_cols.size() : p.payload_tzdb_cols.size());
    d.num_preds = static_cast<uint32_t>(preds.size()); d.num_group_keys = static_cast<uint32_t>(p.group_key_outs.size());
    d.num_aggs = static_cast<uint32_t>(aggs.size()); d.limit_k = p.limit_k; d.order_desc = p.order_desc; d.order_agg_slot = p.order_agg_slot;
    if (!warm) { d.filter_chunks = p.filter_chunks.empty() ? nullptr : p.filter_chunks.data(); d.payload_chunks = p.payload_chunks.empty() ? nullptr : p.payload_chunks.data(); }
    d.preds = preds.empty() ? nullptr : preds.data(); d.group_key_payload_slots = gslots.empty() ? nullptr : gslots.data();
    d.aggs = aggs.data(); d.out_group_keys = b.gkp.empty() ? nullptr : b.gkp.data(); d.out_group_key_valid = b.gvp.empty() ? nullptr : b.gvp.data();
    d.out_agg_lo = b.alop.data(); d.out_agg_hi = b.ahip.data(); d.out_agg_valid = b.avp.data();
}

} // namespace

void GpuSchedAggHostBufs::Allocate(uint32_t ng, uint32_t na, uint32_t mg) {
    gk.assign(ng, std::vector<int64_t>(mg, 0LL)); gv.assign(ng, std::vector<uint8_t>(mg, 0u));
    alo.assign(na, std::vector<uint64_t>(mg, 0ULL)); ahi.assign(na, std::vector<int64_t>(mg, 0LL)); av.assign(na, std::vector<uint8_t>(mg, 0u));
    gkp.resize(ng); gvp.resize(ng); alop.resize(na); ahip.resize(na); avp.resize(na);
    for (uint32_t k = 0u; k < ng; ++k) { gkp[k] = gk[k].data(); gvp[k] = gv[k].data(); }
    for (uint32_t a = 0u; a < na; ++a) { alop[a] = alo[a].data(); ahip[a] = ahi[a].data(); avp[a] = av[a].data(); }
}

void GpuSchedulerLoweredPlan::FinalizePredPointers() {
    auto fix = [&](std::vector<TenzzaGpuSchedPredSpec> &ps, const std::vector<uint32_t> &ioff,
                   const std::vector<uint32_t> &e3i, std::vector<TenzzaExprProgramDesc> &e3p) {
        for (size_t i = 0u; i < ps.size(); ++i) {
            ps[i].in_set_vals = (ps[i].op == TENZZA_GPUSCHED_PRED_IN_SET && ps[i].in_set_count > 0u) ? &in_set_pool[ioff[i]] : nullptr;
            ps[i].e3_prog_or_null = (i < e3i.size() && e3i[i] < e3p.size()) ? &e3p[e3i[i]] : nullptr;
        }
    };
    fix(preds, pred_in_offsets, pred_e3_indices, e3_progs);
    fix(warm_preds, warm_pred_in_offsets, warm_pred_e3_indices, warm_e3_progs);
}

uint64_t ComputeTzdbColMeasuredBytes(const TzdbTableHandle &tz, uint32_t cidx) {
    if (cidx >= tz.num_cols()) return 0ULL;
    const uint64_t comp = tz.ColumnCompressedBytes(cidx), rows = tz.total_rows(), w = static_cast<uint64_t>(tz.col_schema(cidx).type_width), mx = std::numeric_limits<uint64_t>::max();
    return std::max<uint64_t>(comp, (w > 0ULL && rows > 0ULL) ? ((rows > mx / w) ? mx : rows * w) : ((comp > mx / 2ULL) ? mx : comp * 2ULL));
}
uint32_t ComputeSafeScanAggMaxGroups(uint64_t rows, uint32_t ng, uint32_t na, uint64_t budget) {
    if (ng == 0u) return 1u;
    const uint64_t pool = (budget > 0ULL) ? std::min<uint64_t>(budget / 2ULL, 256ULL << 20) : (128ULL << 20);
    const uint64_t fit = std::max<uint64_t>(64ULL, (pool / 3ULL) / ((40ULL + static_cast<uint64_t>(na) * 20ULL) * 2ULL));
    return static_cast<uint32_t>(std::min<uint64_t>(std::max<uint64_t>(64ULL, rows), std::min<uint64_t>(fit, 1048576ULL)));
}
uint32_t ComputeSafeSpillAggMaxGroups(uint64_t rows) { return static_cast<uint32_t>(std::min<uint64_t>(std::max<uint64_t>(1024ULL, rows), 4194304ULL)); }

void FillGpuSchedScanAggDesc(const GpuSchedulerLoweredPlan &p, uint64_t qid, uint64_t ctok, uint32_t mg, GpuSchedAggHostBufs &b, TenzzaGpuSchedScanAggDesc &d) {
    FillScanAggDescImpl(p, qid, ctok, mg, b, false, d);
}
void FillGpuSchedWarmScanAggDesc(const GpuSchedulerLoweredPlan &p, uint64_t qid, uint64_t ctok, uint32_t mg, GpuSchedAggHostBufs &b, TenzzaGpuSchedScanAggDesc &d) {
    FillScanAggDescImpl(p, qid, ctok, mg, b, true, d);
}
void FillGpuSchedSpillAggDesc(const GpuSchedulerLoweredPlan &p, uint64_t qid, uint64_t ctok, uint64_t budget, uint32_t mg, GpuSchedAggHostBufs &b, TenzzaGpuSchedSpillAggDesc &d) {
    std::memset(&d, 0, sizeof(d));
    d.query_id = qid; d.cancel_token_handle = ctok; d.num_rgs = p.num_rgs; d.max_groups = mg;
    d.vram_budget_bytes = (budget > 0ULL) ? std::min<uint64_t>(budget / 2ULL, 256ULL << 20) : (128ULL << 20);
    d.num_input_cols = static_cast<uint32_t>(p.spill_input_tzdb_cols.size()); d.num_group_keys = static_cast<uint32_t>(p.group_key_outs.size());
    d.num_aggs = static_cast<uint32_t>(p.spill_agg_specs.size()); d.num_radix_partitions = (mg > 262144u) ? 64u : 32u;
    d.input_chunks = p.spill_input_chunks.empty() ? nullptr : p.spill_input_chunks.data();
    d.group_key_col_slots = p.spill_group_key_slots.empty() ? nullptr : p.spill_group_key_slots.data();
    d.aggs = p.spill_agg_specs.data(); d.out_group_keys = b.gkp.empty() ? nullptr : b.gkp.data(); d.out_group_key_valid = b.gvp.empty() ? nullptr : b.gvp.data();
    d.out_agg_lo = b.alop.data(); d.out_agg_hi = b.ahip.data(); d.out_agg_valid = b.avp.data();
}
void FillGpuSchedSipProbeDesc(const GpuSchedulerLoweredPlan &p, uint64_t qid, uint64_t ctok, const GpuSchedSipHostTables &st,
                              const uint64_t *d_bloom, const int64_t *d_keys, const uint8_t *d_occ, const int64_t *d_pay,
                              uint32_t mg, GpuSchedAggHostBufs *ab, int64_t **pr, uint64_t **pb, uint8_t **pv, TenzzaGpuSchedSipProbeDesc &d) {
    std::memset(&d, 0, sizeof(d));
    d.query_id = qid; d.cancel_token_handle = ctok; d.join_kind = p.sip_join_kind; d.num_rgs = p.num_rgs; d.max_groups = mg;
    d.d_bloom_bits = d_bloom; d.bloom_num_bits = st.bloom_num_bits; d.bloom_hash_seed = st.bloom_hash_seed;
    d.d_ht_keys = d_keys; d.d_ht_occupied = d_occ; d.d_ht_payloads = d_pay; d.ht_slot_count = st.ht_slot_count;
    d.num_probe_key_cols = static_cast<uint32_t>(p.filter_tzdb_cols.size()); d.num_probe_payload_cols = static_cast<uint32_t>(p.payload_tzdb_cols.size());
    d.num_probe_preds = static_cast<uint32_t>(p.preds.size()); d.probe_key_chunks = p.filter_chunks.data();
    d.probe_payload_chunks = p.payload_chunks.empty() ? nullptr : p.payload_chunks.data(); d.probe_preds = p.preds.empty() ? nullptr : p.preds.data();
    if (p.sip_pair_mode) { d.out_group_keys = pr; d.out_agg_lo = pb; d.out_agg_valid = pv; }
    else if (ab) {
        d.num_group_keys = static_cast<uint32_t>(p.group_key_outs.size()); d.num_aggs = static_cast<uint32_t>(p.agg_specs.size());
        d.group_key_payload_slots = p.group_key_payload_slots.empty() ? nullptr : p.group_key_payload_slots.data();
        d.aggs = p.agg_specs.data(); d.out_group_keys = ab->gkp.empty() ? nullptr : ab->gkp.data();
        d.out_group_key_valid = ab->gvp.empty() ? nullptr : ab->gvp.data();
        d.out_agg_lo = ab->alop.data(); d.out_agg_hi = ab->ahip.data(); d.out_agg_valid = ab->avp.data();
    }
}

bool ProbeGpuSchedulerTzdbFootprint(ClientContext &ctx, const ExecNode &root, GpuSchedulerQuickProbe &out) {
    out = GpuSchedulerQuickProbe();
    std::vector<const ExecNode *> op, mp; const ExecNode *lim = nullptr, *ord = nullptr, *having = nullptr, *core = nullptr;
    if (!PeelTopSpine(root, op, lim, ord, mp, having, core) || !core) return false;
    std::unordered_map<uint64_t, ResolvedColSource> bm; std::unordered_map<uint64_t, unique_ptr<Expression>> comp_map;
    auto probe_chain = [&](const ExecNode &n) -> bool {
        bm.clear(); comp_map.clear(); std::string err; out.required_tzdb_cols.clear(); bool hp = false;
        if (!LowerTzdbScanChain(ctx, n, nullptr, out.tz_handle, bm, &comp_map, &out.required_tzdb_cols, &hp, err)) return false;
        out.total_rows = out.tz_handle->total_rows(); out.has_preds = hp; return true;
    };
    auto probe_join = [&](const ExecNode &jn) -> bool {
        return jn.children.size() == 2u && jn.children[0] && jn.children[1] &&
               (probe_chain(*jn.children[0]) || (jn.join_type == JoinType::INNER && probe_chain(*jn.children[1])));
    };
    if (core->kind == ExecNodeKind::COMPARISON_JOIN) {
        if (!probe_join(*core)) return false;
        out.candidate_route = GpuSchedulerRouteKind::GpuSipProbe; return true;
    }
    if (core->kind != ExecNodeKind::AGGREGATE || core->children.size() != 1u || !core->children[0]) return false;
    const ExecNode &agg = *core;
    if (agg.has_grouping_sets || agg.grouping_sets.size() > 1u || !agg.grouping_functions.empty() ||
        (agg.grouping_sets.size() == 1u && agg.grouping_sets[0].size() != agg.groups.size()) ||
        agg.has_agg_filters || agg.is_scalar_subquery_error_guard || agg.groups.size() > 4u || agg.expressions.empty()) return false;
    for (size_t i = 0u; i < agg.extended_agg_specs.size(); ++i) {
        const auto &es = agg.extended_agg_specs[i];
        if (es.is_distinct || es.has_filter || es.is_quantile || es.is_m4_general_agg || es.has_order_arg) return false;
    }
    const ExecNode *b = agg.children[0].get();
    for (int s = 0; b && b->kind == ExecNodeKind::PROJECTION && s < 16; ++s) b = (b->children.size() == 1u) ? b->children[0].get() : nullptr;
    if (!b) return false;
    const bool is_join = (b->kind == ExecNodeKind::COMPARISON_JOIN);
    if (!(is_join ? probe_join(*b) : probe_chain(*agg.children[0]))) return false;

    auto col_has_zm_minmax = [&](uint32_t cidx) -> bool {
        const TzdbTableHandle &tz = *out.tz_handle;
        for (uint32_t rg = 0u; rg < tz.rg_count(); ++rg) {
            const uint32_t rc = tz.row_count(rg);
            if (rc == 0u) continue;
            const TzdbRgZoneMap &zm = tz.chunk(cidx, rg).zone_map;
            if (!zm.has_min_max && zm.null_count < rc) return false;
        }
        return true;
    };
    auto preds_all_metadata_only = [&](const ExecNode &subroot, bool allow_filtered_count_star) -> bool {
        const TzdbTableHandle &tz = *out.tz_handle;
        std::vector<const ExecNode *> chain; const ExecNode *cur = &subroot;
        for (int s = 0; cur && s < 128; ++s) {
            chain.push_back(cur);
            if (cur->kind == ExecNodeKind::SEQ_SCAN || cur->kind == ExecNodeKind::DIRECT_STORAGE_SCAN) break;
            if ((cur->kind == ExecNodeKind::PROJECTION || cur->kind == ExecNodeKind::FILTER) && cur->children.size() == 1u && cur->children[0]) { cur = cur->children[0].get(); continue; }
            return false;
        }
        if (chain.empty() || (chain.back()->kind != ExecNodeKind::SEQ_SCAN && chain.back()->kind != ExecNodeKind::DIRECT_STORAGE_SCAN)) return false;
        const ExecNode &scan = *chain.back();
        const bool ds = (scan.kind == ExecNodeKind::DIRECT_STORAGE_SCAN);
        const auto &cids = (ds && !scan.direct_storage.column_ids.empty()) ? scan.direct_storage.column_ids : scan.column_ids;
        const auto &pids = (ds && !scan.direct_storage.projection_ids.empty()) ? scan.direct_storage.projection_ids : scan.projection_ids;
        const TableFilterSet *tfs = (ds && scan.direct_storage.table_filters) ? scan.direct_storage.table_filters.get() : scan.table_filters.get();
        const bool use_proj = !pids.empty() && (scan.table_function.projection_pushdown || pids.size() == scan.output_bindings.size());
        constexpr idx_t kSynthTbl = 0xFFFFFFFDu;
        std::vector<StoreColSpec> specs(tz.num_cols()); vector<ColumnBinding> sbinds; sbinds.reserve(tz.num_cols());
        for (uint32_t c = 0u; c < tz.num_cols(); ++c) {
            specs[c].cidx = c; specs[c].logical_type = tz.duckdb_types()[c];
            specs[c].is_varchar = (tz.duckdb_types()[c].id() == LogicalTypeId::VARCHAR);
            sbinds.push_back(ColumnBinding(kSynthTbl, c));
        }
        std::unordered_map<uint64_t, uint32_t> b2c;
        for (size_t i = 0u; i < scan.output_bindings.size(); ++i) {
            const idx_t rel = use_proj ? (i < pids.size() ? pids[i] : DConstants::INVALID_INDEX) : static_cast<idx_t>(i);
            if (rel >= cids.size() || cids[rel].IsEmptyColumn() || cids[rel].IsRowIdColumn() || cids[rel].IsVirtualColumn()) continue;
            const uint32_t cidx = static_cast<uint32_t>(cids[rel].GetPrimaryIndex());
            if (cidx < tz.num_cols()) b2c[PackBindKey(scan.output_bindings[i])] = cidx;
        }
        std::function<bool(unique_ptr<Expression> &, const vector<ColumnBinding> &)> rw_to_synth =
            [&](unique_ptr<Expression> &e, const vector<ColumnBinding> &cb) -> bool {
                if (!e) return false;
                const auto cls = e->GetExpressionClass();
                if (cls == ExpressionClass::BOUND_COLUMN_REF || cls == ExpressionClass::BOUND_REF) {
                    ColumnBinding b;
                    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
                        const auto &cr = e->Cast<BoundColumnRefExpression>();
                        if (cr.depth != 0) return false;
                        b = cr.binding;
                    } else {
                        const idx_t idx = e->Cast<BoundReferenceExpression>().index;
                        if (idx >= cb.size()) return false;
                        b = cb[idx];
                    }
                    auto it = b2c.find(PackBindKey(b));
                    if (it == b2c.end()) return false;
                    e = make_uniq<BoundColumnRefExpression>(tz.duckdb_types()[it->second], ColumnBinding(kSynthTbl, it->second));
                    return true;
                }
                bool ok = true;
                ExpressionIterator::EnumerateChildren(*e, [&](unique_ptr<Expression> &ch) { if (ok && !rw_to_synth(ch, cb)) ok = false; });
                return ok;
            };
        vector<unique_ptr<Expression>> preds;
        if (tfs) {
            for (auto it = tfs->filters.begin(); it != tfs->filters.end(); ++it) {
                if (!it->second || it->first >= cids.size() || cids[it->first].IsRowIdColumn() || cids[it->first].IsVirtualColumn() || cids[it->first].IsEmptyColumn()) return false;
                const uint32_t cidx = static_cast<uint32_t>(cids[it->first].GetPrimaryIndex());
                if (cidx >= tz.num_cols()) return false;
                const TableFilter *tfp = it->second.get();
                while (tfp && tfp->filter_type == TableFilterType::OPTIONAL_FILTER) tfp = tfp->Cast<OptionalFilter>().child_filter.get();
                if (!tfp) continue;
                auto fe = tfp->ToExpression(BoundColumnRefExpression(tz.duckdb_types()[cidx], ColumnBinding(kSynthTbl, cidx)));
                if (!fe) return false;
                preds.push_back(std::move(fe));
            }
        }
        for (size_t e = 0u; e < scan.expressions.size(); ++e) {
            if (!scan.expressions[e]) continue;
            auto cp = scan.expressions[e]->Copy();
            if (!rw_to_synth(cp, scan.output_bindings)) return false;
            preds.push_back(std::move(cp));
        }
        for (size_t idx = chain.size() - 1u; idx > 0u; --idx) {
            const ExecNode &node = *chain[idx - 1u], &child = *chain[idx];
            if (node.kind == ExecNodeKind::FILTER) {
                for (size_t e = 0u; e < node.expressions.size(); ++e) {
                    if (!node.expressions[e]) continue;
                    auto cp = node.expressions[e]->Copy();
                    if (!rw_to_synth(cp, child.output_bindings)) return false;
                    preds.push_back(std::move(cp));
                }
                if (!node.projection_map.empty()) {
                    std::unordered_map<uint64_t, uint32_t> nb;
                    for (size_t p = 0u; p < node.projection_map.size() && p < node.output_bindings.size(); ++p) {
                        const idx_t si = node.projection_map[p];
                        if (si < child.output_bindings.size()) {
                            auto it = b2c.find(PackBindKey(child.output_bindings[si]));
                            if (it != b2c.end()) nb[PackBindKey(node.output_bindings[p])] = it->second;
                        }
                    }
                    b2c.swap(nb);
                }
            } else if (node.kind == ExecNodeKind::PROJECTION) {
                std::unordered_map<uint64_t, uint32_t> nb;
                for (size_t p = 0u; p < node.expressions.size() && p < node.output_bindings.size(); ++p) {
                    if (!node.expressions[p]) continue;
                    const auto cls = node.expressions[p]->GetExpressionClass();
                    if (cls == ExpressionClass::BOUND_COLUMN_REF || cls == ExpressionClass::BOUND_REF) {
                        ColumnBinding b;
                        if (cls == ExpressionClass::BOUND_COLUMN_REF) {
                            const auto &cr = node.expressions[p]->Cast<BoundColumnRefExpression>();
                            if (cr.depth != 0) continue;
                            b = cr.binding;
                        } else {
                            const idx_t si = node.expressions[p]->Cast<BoundReferenceExpression>().index;
                            if (si >= child.output_bindings.size()) continue;
                            b = child.output_bindings[si];
                        }
                        auto it = b2c.find(PackBindKey(b));
                        if (it != b2c.end()) nb[PackBindKey(node.output_bindings[p])] = it->second;
                    }
                }
                b2c.swap(nb);
            }
        }
        if (preds.empty()) return true;
        TzdbRgTriStateResult ts;
        if (ClassifyTzdbRgsTriStateStoreExprs(tz, specs, sbinds, preds, ts) && ts.all_surviving_match()) return true;
        if (allow_filtered_count_star && tz.has_agg_stats() && preds.size() == 1u && preds[0] &&
            preds[0]->GetExpressionClass() == ExpressionClass::BOUND_COMPARISON) {
            const auto &cmp = preds[0]->Cast<BoundComparisonExpression>();
            const Expression *lhs = cmp.left.get(), *rhs = cmp.right.get();
            bool flip = false;
            if (lhs && rhs && lhs->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
                rhs->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
                std::swap(lhs, rhs); flip = true;
            }
            if (lhs && rhs && lhs->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF &&
                rhs->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
                const auto &cr = lhs->Cast<BoundColumnRefExpression>();
                const Value &cv = rhs->Cast<BoundConstantExpression>().value;
                const uint32_t cidx = static_cast<uint32_t>(cr.binding.column_index);
                int64_t cval = 0LL; double dfv = 0.0; uint32_t flg = 0u;
                if (cr.binding.table_index == kSynthTbl && cidx < tz.num_cols() && !cv.IsNull() &&
                    !IsFloatSqlType(tz.duckdb_types()[cidx]) &&
                    ExtractFixedValueForPred(cv, tz.duckdb_types()[cidx], cval, dfv, flg)) {
                    RgPredOp rop = RG_PRED_UNKNOWN_KEEP;
                    const ExpressionType et = cmp.GetExpressionType();
                    if (et == ExpressionType::COMPARE_EQUAL) rop = RG_PRED_EQ;
                    else if (et == ExpressionType::COMPARE_NOTEQUAL) rop = RG_PRED_NE;
                    else if (et == ExpressionType::COMPARE_LESSTHAN) rop = flip ? RG_PRED_GT : RG_PRED_LT;
                    else if (et == ExpressionType::COMPARE_LESSTHANOREQUALTO) rop = flip ? RG_PRED_GE : RG_PRED_LE;
                    else if (et == ExpressionType::COMPARE_GREATERTHAN) rop = flip ? RG_PRED_LT : RG_PRED_GT;
                    else if (et == ExpressionType::COMPARE_GREATERTHANOREQUALTO) rop = flip ? RG_PRED_LE : RG_PRED_GE;
                    uint64_t matched = 0ULL; uint32_t pruned_rgs = 0u;
                    if (rop != RG_PRED_UNKNOWN_KEEP &&
                        RowGroupPruner::ComputeFilteredCountTzdb(tz, cidx, tz.duckdb_types()[cidx], rop, cval, matched, pruned_rgs)) {
                        return true;
                    }
                }
            }
        }
        return false;
    };

    bool all_zm = (!is_join && agg.groups.empty() && !having && !lim && !ord);
    bool all_count_star = true;
    bool has_ext = (having != nullptr) || (lim && lim->has_offset && lim->offset_val > 0);
    const Expression *first_comp = nullptr; bool stage_ok = !((ord && ord->orders.size() != 1u) || (is_join && (ord || lim)));
    for (size_t g = 0u; g < agg.groups.size() && stage_ok; ++g) {
        if (!agg.groups[g]) { stage_ok = false; break; }
        if (agg.groups[g]->return_type.id() == LogicalTypeId::VARCHAR) {
            ResolvedColSource rs;
            if (is_join || !ResolveExprToColSource(*agg.groups[g], bm, agg.children[0]->output_bindings, rs) || !IsTzdbVarcharDictEligible(*out.tz_handle, rs.tzdb_col_idx)) stage_ok = false;
            else { out.has_varchar_dict_group_key = true; has_ext = true; }
        } else if (!IsFixedScalarType(agg.groups[g]->return_type)) stage_ok = false;
    }
    for (size_t i = 0u; i < agg.expressions.size(); ++i) {
        if (!agg.expressions[i] || agg.expressions[i]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) { all_zm = stage_ok = false; break; }
        const auto &ba = agg.expressions[i]->Cast<BoundAggregateExpression>(); const std::string cn = CanonicalFuncName(ba);
        if (ba.IsDistinct() || ba.filter || (ba.order_bys && !ba.order_bys->orders.empty())) { all_zm = stage_ok = false; }
        if (cn == "count_star" || (cn == "count" && ba.children.empty())) continue;
        all_count_star = false;
        const bool is_ref = (ba.children.size() == 1u && ba.children[0] && (ba.children[0]->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF || ba.children[0]->GetExpressionClass() == ExpressionClass::BOUND_REF));
        if (all_zm) {
            ResolvedColSource zrs;
            const bool ref_ok = is_ref && ResolveExprToColSource(*ba.children[0], bm, agg.children[0]->output_bindings, zrs) && !zrs.has_shell_delta;
            if (!ref_ok) {
                all_zm = false;
            } else if (cn == "count") {
                // ZoneMap null_count always resolves COUNT(col) without chunk reads.
            } else if (cn == "min" || cn == "max") {
                if (!col_has_zm_minmax(zrs.tzdb_col_idx)) all_zm = false;
            } else if ((cn == "sum" || cn == "sum_no_overflow" || cn == "avg") && out.tz_handle->has_agg_stats() &&
                       !IsFloatSqlType(zrs.src_type) && zrs.src_type.id() != LogicalTypeId::VARCHAR) {
                // Opt-in AGG_STATS resolves SUM/AVG over fixed non-float types without chunk reads.
            } else {
                all_zm = false;
            }
        }
        if (!stage_ok) continue;
        if ((cn != "count" && cn != "sum" && cn != "sum_no_overflow" && cn != "min" && cn != "max" && cn != "avg") || ba.children.size() != 1u || !ba.children[0]) { stage_ok = false; continue; }
        if (!is_join) {
            ResolvedColSource rs;
            if (!ResolveExprToColSource(*ba.children[0], bm, agg.children[0]->output_bindings, rs)) {
                unique_ptr<Expression> exp;
                if (cn == "count" || !IsFixedScalarType(ba.children[0]->return_type) || !ExpandComputedExprToTzdb(*ba.children[0], bm, comp_map, agg.children[0]->output_bindings, exp) ||
                    (first_comp && !first_comp->Equals(*ba.children[0]))) stage_ok = false;
                else { first_comp = ba.children[0].get(); has_ext = true; }
            } else if (cn != "count" && !IsFixedScalarType(rs.src_type)) stage_ok = false;
        }
    }
    if (all_zm && (!out.has_preds || preds_all_metadata_only(*agg.children[0], all_count_star))) out.is_metadata_only_agg = true;
    if (stage_ok) { out.has_stage_ir_ext = has_ext; out.candidate_route = is_join ? GpuSchedulerRouteKind::GpuSipProbe : GpuSchedulerRouteKind::GpuScanAgg; }
    return true;
}

bool LowerExecTreeForGpuScheduler(ClientContext &ctx, const ExecNode &root, GpuSchedulerRouteKind target_route,
                                  bool supports_spill, bool prefer_direct_fd, GpuSchedulerLoweredPlan &out,
                                  std::string &err_out, bool allow_tier2_specializations) {
    out = GpuSchedulerLoweredPlan(); out.route = target_route; out.supports_spill = supports_spill; out.root_output_types = root.output_types;
    std::vector<const ExecNode *> outer_projs, mid_projs;
    const ExecNode *lim_node = nullptr, *ord_node = nullptr, *having_flt = nullptr, *core = nullptr;
    if (!PeelTopSpine(root, outer_projs, lim_node, ord_node, mid_projs, having_flt, core) || !core) return FailLower(err_out, "peel_spine");
    out.core_node = core; out.core_output_bindings = core->output_bindings; out.core_output_types = core->output_types;
    if (having_flt && !having_flt->projection_map.empty()) out.post_ops_bottom_up.push_back(having_flt);
    for (size_t i = mid_projs.size(); i > 0u; --i) out.post_ops_bottom_up.push_back(mid_projs[i - 1u]);
    if (ord_node && ord_node->kind == ExecNodeKind::ORDER_BY && !ord_node->projection_map.empty()) out.post_ops_bottom_up.push_back(ord_node);
    for (size_t i = outer_projs.size(); i > 0u; --i) out.post_ops_bottom_up.push_back(outer_projs[i - 1u]);
    if (lim_node) {
        if (lim_node->has_limit) {
            if (lim_node->limit_val <= 0 || lim_node->limit_val > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) return FailLower(err_out, "unsupported_limit");
            out.limit_k = static_cast<uint32_t>(lim_node->limit_val);
        }
        if (lim_node->has_offset) { if (lim_node->offset_val < 0) return FailLower(err_out, "negative_offset"); out.offset_m = static_cast<uint64_t>(lim_node->offset_val); }
    }

    auto resolve_sip_join = [&](const ExecNode &join, PredLowerCtx &pctx, std::unordered_map<uint64_t, ResolvedColSource> &jb) -> bool {
        if (join.kind != ExecNodeKind::COMPARISON_JOIN || join.children.size() != 2u || !join.children[0] || !join.children[1] || join.join_conditions.size() != 1u) return FailLower(err_out, "malformed_sip_join");
        if (join.join_type == JoinType::INNER) out.sip_join_kind = TENZZA_GPUSCHED_JOIN_INNER;
        else if (join.join_type == JoinType::SEMI) out.sip_join_kind = TENZZA_GPUSCHED_JOIN_SEMI;
        else if (join.join_type == JoinType::ANTI) out.sip_join_kind = TENZZA_GPUSCHED_JOIN_ANTI;
        else if (join.join_type == JoinType::LEFT) out.sip_join_kind = TENZZA_GPUSCHED_JOIN_LEFT;
        else return FailLower(err_out, "unsupported_sip_join_type");
        out.sip_join_node = &join; size_t pidx = 0u; std::unordered_map<uint64_t, ResolvedColSource> pb; std::string perr;
        if (!LowerTzdbScanChain(ctx, *join.children[0], &pctx, out.tz_handle, pb, nullptr, nullptr, nullptr, perr)) {
            if (join.join_type != JoinType::INNER) return FailLower(err_out, "sip_probe: " + perr);
            out.filter_tzdb_cols.clear(); out.preds.clear(); out.pred_in_offsets.clear();
            out.in_set_pool.clear(); out.pred_e3_indices.clear(); out.e3_progs.clear(); pctx.always_false = false;
            if (!LowerTzdbScanChain(ctx, *join.children[1], &pctx, out.tz_handle, pb, nullptr, nullptr, nullptr, perr)) return FailLower(err_out, "sip_probe: " + perr);
            pidx = 1u;
        }
        const ExecNode &pc = *join.children[pidx], &bc = *join.children[1u - pidx]; out.sip_build_child = &bc;
        const auto &jc = join.join_conditions[0]; ResolvedColSource pks, bks;
        if (!ResolveExprToColSource(pidx == 0u ? *jc.left : *jc.right, pb, pc.output_bindings, pks) || !pks.is_probe_tzdb) return FailLower(err_out, "sip_pkey");
        PinProbeKeyToSlot0(out, pks.tzdb_col_idx); if (out.filter_tzdb_cols.size() > 16u) return FailLower(err_out, "sip_pcols_16");
        std::unordered_map<uint64_t, ResolvedColSource> bb;
        for (size_t bi = 0u; bi < bc.output_bindings.size() && bi < bc.output_types.size(); ++bi) {
            ResolvedColSource bs; bs.is_probe_tzdb = false; bs.build_col_idx = bi; bs.src_type = bc.output_types[bi]; bb[PackBindKey(bc.output_bindings[bi])] = bs;
        }
        if (!ResolveExprToColSource(pidx == 0u ? *jc.right : *jc.left, bb, bc.output_bindings, bks) || bks.is_probe_tzdb || pks.src_type != bks.src_type) return FailLower(err_out, "sip_bkey");
        out.sip_build_key_col_idx = bks.build_col_idx; out.sip_join_key_type = pks.src_type;
        out.sip_build_to_probe_key_delta = bks.shell_delta - pks.shell_delta; out.sip_key_has_delta = (out.sip_build_to_probe_key_delta != 0);
        jb = pb; for (auto it = bb.begin(); it != bb.end(); ++it) jb[it->first] = it->second;
        return true;
    };

    PredLowerCtx pctx(out);
    if (core->kind == ExecNodeKind::COMPARISON_JOIN) {
        if (target_route != GpuSchedulerRouteKind::GpuSipProbe || lim_node || ord_node || having_flt) return FailLower(err_out, "bare_join_shape");
        std::unordered_map<uint64_t, ResolvedColSource> jb; if (!resolve_sip_join(*core, pctx, jb)) return false;
        out.sip_pair_mode = true;
        for (size_t i = 0u; i < core->output_bindings.size() && i < core->output_types.size(); ++i) {
            auto it = jb.find(PackBindKey(core->output_bindings[i])); if (it == jb.end()) return FailLower(err_out, "sip_pair_bind");
            GpuSchedSipPairOutColSpec cs; cs.from_probe = it->second.is_probe_tzdb; cs.tzdb_col_idx = it->second.tzdb_col_idx; cs.build_col_idx = it->second.build_col_idx;
            cs.src_type = it->second.src_type; cs.out_type = core->output_types[i]; cs.has_shell_delta = it->second.has_shell_delta; cs.shell_delta = it->second.shell_delta;
            out.sip_pair_outs.push_back(cs);
        }
        if (pctx.always_false && (!pctx.AddColPred(out.filter_tzdb_cols[0], TENZZA_GPUSCHED_PRED_IS_NULL, 0, 0, 0, 0, 0) ||
                                  !pctx.AddColPred(out.filter_tzdb_cols[0], TENZZA_GPUSCHED_PRED_IS_NOT_NULL, 0, 0, 0, 0, 0))) return FailLower(err_out, "af_ovf");
        out.num_rgs = out.tz_handle->rg_count(); std::string merr;
        if (!BuildTzdbGpuSchedColChunkMetas(*out.tz_handle, out.filter_tzdb_cols, prefer_direct_fd, out.filter_chunks, merr)) return FailLower(err_out, "sip_chunks: " + merr);
        out.FinalizePredPointers(); return true;
    }

    if (core->kind != ExecNodeKind::AGGREGATE || core->children.size() != 1u || !core->children[0]) return FailLower(err_out, "unsupported_core");
    const ExecNode &agg = *core;
    std::vector<const ExecNode *> pre_projs; const ExecNode *below = agg.children[0].get();
    for (int s = 0; below && below->kind == ExecNodeKind::PROJECTION && s < 16; ++s) { pre_projs.push_back(below); below = (below->children.size() == 1u) ? below->children[0].get() : nullptr; }
    if (!below) return FailLower(err_out, "null_agg_child");

    std::unordered_map<uint64_t, ResolvedColSource> cur_bmap; std::unordered_map<uint64_t, unique_ptr<Expression>> cur_expr_map;
    const bool is_sip_agg = (below->kind == ExecNodeKind::COMPARISON_JOIN);
    if (is_sip_agg) {
        if (target_route != GpuSchedulerRouteKind::GpuSipProbe || !resolve_sip_join(*below, pctx, cur_bmap)) return err_out.empty() ? FailLower(err_out, "sip_agg_route") : false;
    } else if (!LowerTzdbScanChain(ctx, *below, &pctx, out.tz_handle, cur_bmap, &cur_expr_map, nullptr, nullptr, err_out)) return false;

    const ExecNode *cur_child = below;
    for (size_t i = pre_projs.size(); i > 0u; --i) {
        if (!StepProjectionMaps(*pre_projs[i - 1u], cur_child->output_bindings, !is_sip_agg, cur_bmap, cur_expr_map, err_out)) return false;
        cur_child = pre_projs[i - 1u];
    }

    const bool build_spill = (out.supports_spill || target_route == GpuSchedulerRouteKind::GpuSpillAgg) && !having_flt && out.offset_m == 0ULL;
    auto intern_pay = [&](const ResolvedColSource &rs, uint32_t &ps, uint32_t &ss) -> bool {
        if (!rs.is_probe_tzdb) {
            if (!is_sip_agg) return FailLower(err_out, "non_tzdb");
            if (!out.sip_has_build_payload) { out.sip_has_build_payload = true; out.sip_build_payload_col_idx = rs.build_col_idx; out.sip_build_payload_type = rs.src_type; }
            else if (out.sip_build_payload_col_idx != rs.build_col_idx) return FailLower(err_out, "multi_build_pay");
            ps = ss = TENZZA_NO_COL; return true;
        }
        ps = InternColSlot(out.payload_tzdb_cols, rs.tzdb_col_idx); if (out.payload_tzdb_cols.size() > 16u) return FailLower(err_out, "pay_16");
        if (build_spill) { ss = InternColSlot(out.spill_input_tzdb_cols, rs.tzdb_col_idx); if (out.spill_input_tzdb_cols.size() > 16u) return FailLower(err_out, "spill_16"); }
        return true;
    };

    for (size_t g = 0u; g < agg.groups.size(); ++g) {
        ResolvedColSource rs; uint32_t ps = 0u, ss = 0u;
        if (!agg.groups[g] || !ResolveExprToColSource(*agg.groups[g], cur_bmap, cur_child->output_bindings, rs)) return FailLower(err_out, "gkey_resolve");
        const bool is_vdict = (rs.is_probe_tzdb && rs.src_type.id() == LogicalTypeId::VARCHAR);
        if (is_vdict) {
            if (is_sip_agg || !IsTzdbVarcharDictEligible(*out.tz_handle, rs.tzdb_col_idx)) return FailLower(err_out, "gkey_varchar_ineligible");
            out.has_varchar_dict_group_key = true; out.supports_spill = false;
        } else if (!IsFixedScalarType(rs.src_type)) return FailLower(err_out, "gkey_non_fixed");
        if (!intern_pay(rs, ps, ss)) return false;
        out.group_key_payload_slots.push_back(ps); if (build_spill) out.spill_group_key_slots.push_back(ss);
        GpuSchedGroupKeyOutSpec gk;
        gk.payload_slot = ps; gk.spill_col_slot = ss; gk.tzdb_col_idx = rs.tzdb_col_idx; gk.tzdb_type = rs.src_type; gk.output_type = agg.groups[g]->return_type;
        gk.has_shell_delta = rs.has_shell_delta; gk.shell_delta = rs.shell_delta; gk.is_from_build = !rs.is_probe_tzdb; gk.is_varchar_dict = is_vdict;
        out.group_key_outs.push_back(gk);
    }

    if (allow_tier2_specializations && out.group_key_outs.size() >= 2u) {
        uint32_t seen_mask = 0u;
        if (!agg.phys_plan.fd_stripped_group_indices.empty()) {
            for (size_t i = 0u; i < agg.phys_plan.fd_stripped_group_indices.size(); ++i) {
                const uint32_t idx = agg.phys_plan.fd_stripped_group_indices[i];
                if (idx < out.group_key_outs.size() && !((seen_mask >> idx) & 1u) && out.fd_stripped_group_indices.size() + 1u < out.group_key_outs.size()) {
                    seen_mask |= (1u << idx); out.fd_stripped_group_indices.push_back(idx);
                }
            }
        } else {
            for (size_t g = 1u; g < out.group_key_outs.size(); ++g)
                for (size_t prev = 0u; prev < g; ++prev)
                    if (out.group_key_outs[g].is_from_build == out.group_key_outs[prev].is_from_build &&
                        out.group_key_outs[g].payload_slot == out.group_key_outs[prev].payload_slot &&
                        out.group_key_outs[g].tzdb_col_idx == out.group_key_outs[prev].tzdb_col_idx &&
                        out.group_key_outs[g].shell_delta == out.group_key_outs[prev].shell_delta &&
                        out.fd_stripped_group_indices.size() + 1u < out.group_key_outs.size()) {
                        out.fd_stripped_group_indices.push_back(static_cast<uint32_t>(g)); break;
                    }
        }
    }

    auto push_agg = [&](uint32_t op, uint32_t ps, uint32_t ss, uint32_t &slot_out) -> bool {
        if (out.agg_specs.size() >= 16u) return FailLower(err_out, "agg_16");
        slot_out = static_cast<uint32_t>(out.agg_specs.size());
        TenzzaGpuSchedAggSpec sp{}; sp.agg_op = op; sp.payload_col_slot = ps; sp.dst_slot = slot_out;
        out.agg_specs.push_back(sp); if (build_spill) { sp.payload_col_slot = ss; out.spill_agg_specs.push_back(sp); }
        return true;
    };

    unique_ptr<Expression> first_computed_expanded;
    auto lower_computed_agg_arg = [&](const Expression &arg, LogicalType &src_type_out) -> bool {
        if (is_sip_agg || !IsFixedScalarType(arg.return_type)) return FailLower(err_out, "computed_agg_ineligible");
        unique_ptr<Expression> expanded;
        if (!ExpandComputedExprToTzdb(arg, cur_bmap, cur_expr_map, cur_child->output_bindings, expanded) || !expanded) return FailLower(err_out, "computed_agg_expand");
        if (out.has_computed_agg_expr) {
            if (!first_computed_expanded || !first_computed_expanded->Equals(*expanded)) return FailLower(err_out, "multi_computed_agg_expr");
            src_type_out = expanded->return_type; return true;
        }
        ExprLoweringOptions lopts; lopts.site = ExprLoweringSite::PROJECTION;
        LoweredExprProgram prog = ExprProgramLowerer::LowerExpression(*expanded, lopts);
        if (!prog.ok || prog.uses_int128 || prog.produces_varchar || !prog.string_ops.empty()) return FailLower(err_out, "computed_agg_e3_lower");
        std::vector<uint32_t> in2p(prog.inputs.size(), 0u);
        for (size_t i = 0u; i < prog.inputs.size(); ++i) {
            if (prog.inputs[i].is_bound_ref || prog.inputs[i].binding.table_index != 0xFFFFFFFDu) return FailLower(err_out, "computed_agg_input_bind");
            in2p[i] = InternColSlot(out.payload_tzdb_cols, static_cast<uint32_t>(prog.inputs[i].binding.column_index));
            if (out.payload_tzdb_cols.size() > 16u) return FailLower(err_out, "pay_16");
        }
        if (!RemapE3ColRegs(prog.program, in2p, static_cast<uint32_t>(out.payload_tzdb_cols.size()))) return FailLower(err_out, "computed_agg_reg_oob");
        out.computed_agg_expr = prog.program; out.has_computed_agg_expr = true; out.supports_spill = false;
        first_computed_expanded = std::move(expanded); src_type_out = first_computed_expanded->return_type; return true;
    };

    std::vector<uint32_t> agg_to_slot(agg.expressions.size(), 0u);
    for (size_t i = 0u; i < agg.expressions.size(); ++i) {
        if (!agg.expressions[i] || agg.expressions[i]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) return FailLower(err_out, "non_agg");
        const auto &ba = agg.expressions[i]->Cast<BoundAggregateExpression>(); const std::string cname = CanonicalFuncName(ba);
        GpuSchedAggOutSpec ao; ao.output_type = ba.return_type;
        if (cname == "count_star" || (cname == "count" && ba.children.empty())) {
            if (!push_agg(TENZZA_GPUSCHED_AGG_COUNT_STAR, 0u, 0u, ao.primary_slot)) return false;
            ao.kind = GpuSchedAggOutKind::COUNT_STAR;
        } else {
            if (ba.children.size() != 1u || !ba.children[0]) return FailLower(err_out, "agg_arity");
            ResolvedColSource rs; uint32_t ps = 0u, ss = 0u; LogicalType src_type = LogicalType::INVALID; bool has_delta = false; __int128 delta = 0;
            if (ResolveExprToColSource(*ba.children[0], cur_bmap, cur_child->output_bindings, rs)) {
                if (!intern_pay(rs, ps, ss)) return false;
                src_type = rs.src_type; has_delta = rs.has_shell_delta; delta = rs.shell_delta;
            } else {
                if (cname == "count" || !lower_computed_agg_arg(*ba.children[0], src_type)) return err_out.empty() ? FailLower(err_out, "agg_arg") : false;
                ps = ss = TENZZA_NO_COL;
            }
            const bool is_f = IsFloatSqlType(src_type);
            ao.input_type = src_type; ao.has_shell_delta = has_delta; ao.shell_delta = delta; ao.input_is_unsigned_u64 = (src_type.id() == LogicalTypeId::UBIGINT);
            if (cname == "count") { if (!push_agg(TENZZA_GPUSCHED_AGG_COUNT_COL, ps, ss, ao.primary_slot)) return false; ao.kind = GpuSchedAggOutKind::COUNT_COL; }
            else if (cname == "sum" || cname == "sum_no_overflow") {
                if (!push_agg(is_f ? TENZZA_GPUSCHED_AGG_SUM_F64 : TENZZA_GPUSCHED_AGG_SUM_I128, ps, ss, ao.primary_slot)) return false;
                ao.kind = is_f ? GpuSchedAggOutKind::SUM_F64 : GpuSchedAggOutKind::SUM_I128;
                if (has_delta && (is_f || !push_agg(TENZZA_GPUSCHED_AGG_COUNT_COL, ps, ss, ao.aux_count_slot))) return err_out.empty() ? FailLower(err_out, "flt_delta") : false;
            } else if (cname == "min" || cname == "max") {
                const bool mx = (cname == "max");
                if (!push_agg(is_f ? (mx ? TENZZA_GPUSCHED_AGG_MAX_F64 : TENZZA_GPUSCHED_AGG_MIN_F64) : (mx ? TENZZA_GPUSCHED_AGG_MAX_I64 : TENZZA_GPUSCHED_AGG_MIN_I64), ps, ss, ao.primary_slot)) return false;
                ao.kind = is_f ? (mx ? GpuSchedAggOutKind::MAX_F64 : GpuSchedAggOutKind::MIN_F64) : (mx ? GpuSchedAggOutKind::MAX_I64 : GpuSchedAggOutKind::MIN_I64);
            } else if (cname == "avg") {
                if (!push_agg(is_f ? TENZZA_GPUSCHED_AGG_SUM_F64 : TENZZA_GPUSCHED_AGG_SUM_I128, ps, ss, ao.primary_slot) || !push_agg(TENZZA_GPUSCHED_AGG_COUNT_COL, ps, ss, ao.aux_count_slot)) return false;
                ao.kind = is_f ? GpuSchedAggOutKind::AVG_F64 : GpuSchedAggOutKind::AVG_I128;
                ao.decimal_scale = (src_type.id() == LogicalTypeId::DECIMAL) ? DecimalType::GetScale(src_type) : 0u;
            } else return FailLower(err_out, "unsupported_agg_" + cname);
        }
        agg_to_slot[i] = ao.primary_slot; out.agg_outs.push_back(ao);
    }
    if (out.agg_specs.empty()) { uint32_t d = 0u; if (!push_agg(TENZZA_GPUSCHED_AGG_COUNT_STAR, 0u, 0u, d)) return false; }
    if (having_flt && !LowerHavingFilterForPlan(ctx, *having_flt, agg, out)) return FailLower(err_out, "having_lower_failed");

    if (ord_node) {
        if (ord_node->orders.size() != 1u || !ord_node->orders[0].expression) return FailLower(err_out, "topn_multi_order");
        const auto &ord = ord_node->orders[0];
        out.order_desc = (ord.type == OrderType::DESCENDING || (ord.type == OrderType::ORDER_DEFAULT && DBConfig::GetConfig(ctx).options.default_order_type == OrderType::DESCENDING)) ? 1u : 0u;
        const Expression *oe = ord.expression.get();
        for (size_t i = 0u; i < mid_projs.size() && oe; ++i) {
            const ExecNode *mp = mid_projs[i];
            if (oe->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
                const auto &cr = oe->Cast<BoundColumnRefExpression>();
                if (cr.binding.table_index == mp->table_index && cr.binding.column_index < mp->expressions.size()) oe = mp->expressions[cr.binding.column_index].get();
            } else if (oe->GetExpressionClass() == ExpressionClass::BOUND_REF) { const idx_t r = oe->Cast<BoundReferenceExpression>().index; oe = (r < mp->expressions.size()) ? mp->expressions[r].get() : nullptr; }
        }
        bool matched = false; size_t aidx = 0u;
        if (oe && oe->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            const auto &cr = oe->Cast<BoundColumnRefExpression>();
            if (cr.binding.table_index == agg.aggregate_index && cr.binding.column_index < agg.expressions.size()) { aidx = cr.binding.column_index; matched = true; }
            else for (size_t p = agg.groups.size(); p < agg.output_bindings.size(); ++p) if (agg.output_bindings[p] == cr.binding) { aidx = p - agg.groups.size(); matched = (aidx < agg.expressions.size()); break; }
            if (!matched && having_flt) {
                for (size_t p = 0u; p < having_flt->output_bindings.size(); ++p) if (having_flt->output_bindings[p] == cr.binding) {
                    const size_t sp = (!having_flt->projection_map.empty() && p < having_flt->projection_map.size()) ? having_flt->projection_map[p] : p;
                    if (sp >= agg.groups.size() && (sp - agg.groups.size()) < agg.expressions.size()) { aidx = sp - agg.groups.size(); matched = true; }
                    break;
                }
            }
        } else if (oe && oe->GetExpressionClass() == ExpressionClass::BOUND_REF) {
            const idx_t r = oe->Cast<BoundReferenceExpression>().index;
            const idx_t sr = (having_flt && !having_flt->projection_map.empty() && r < having_flt->projection_map.size()) ? having_flt->projection_map[r] : r;
            if (sr >= agg.groups.size() && (sr - agg.groups.size()) < agg.expressions.size()) { aidx = sr - agg.groups.size(); matched = true; }
        }
        if (!matched || (aidx < out.agg_outs.size() && out.agg_outs[aidx].has_shell_delta && out.agg_outs[aidx].kind == GpuSchedAggOutKind::SUM_I128)) return FailLower(err_out, "topn_order");
        out.order_agg_slot = agg_to_slot[aidx]; out.has_topn_order = true;
    }

    if (pctx.always_false) {
        if (out.filter_tzdb_cols.empty()) out.filter_tzdb_cols.push_back(PickSmallestNonRefTzdbCol(*out.tz_handle));
        if (!pctx.AddColPred(out.filter_tzdb_cols[0], TENZZA_GPUSCHED_PRED_IS_NULL, 0, 0, 0, 0, 0) ||
            !pctx.AddColPred(out.filter_tzdb_cols[0], TENZZA_GPUSCHED_PRED_IS_NOT_NULL, 0, 0, 0, 0, 0)) return FailLower(err_out, "af_ovf");
    } else if (!is_sip_agg && out.filter_tzdb_cols.empty() && out.payload_tzdb_cols.empty()) {
        out.filter_tzdb_cols.push_back(PickSmallestNonRefTzdbCol(*out.tz_handle));
    }

    if (out.has_computed_agg_expr) out.computed_agg_expr.num_inputs = static_cast<uint8_t>(out.payload_tzdb_cols.size());
    PackWaveStageIrBlob(out.has_computed_agg_expr, out.computed_agg_expr, out.has_having_expr, out.having_expr, out.stage_ir_blob);
    BuildWarmUnifiedViewPlan(out);

    out.num_rgs = out.tz_handle->rg_count(); std::string merr;
    if (!out.has_varchar_dict_group_key) {
        if ((!out.filter_tzdb_cols.empty() && !BuildTzdbGpuSchedColChunkMetas(*out.tz_handle, out.filter_tzdb_cols, prefer_direct_fd, out.filter_chunks, merr)) ||
            (!out.payload_tzdb_cols.empty() && !BuildTzdbGpuSchedColChunkMetas(*out.tz_handle, out.payload_tzdb_cols, prefer_direct_fd, out.payload_chunks, merr)) ||
            (build_spill && !out.spill_input_tzdb_cols.empty() && !BuildTzdbGpuSchedColChunkMetas(*out.tz_handle, out.spill_input_tzdb_cols, prefer_direct_fd, out.spill_input_chunks, merr)))
            return FailLower(err_out, "chunk_metas: " + merr);
    } else if (!out.warm_plan_valid) return FailLower(err_out, "vdict_requires_warm_plan");
    out.FinalizePredPointers(); return true;
}

bool BuildSipHostTables(const GpuSchedulerLoweredPlan &plan, const ColumnDataCollection &build_coll,
                        GpuSchedSipHostTables &t, bool &has_null_bp, std::string &err_out) {
    t = GpuSchedSipHostTables(); has_null_bp = false;
    const uint64_t total = static_cast<uint64_t>(build_coll.Count());
    if (total > kMaxSipBuildRows || plan.sip_build_key_col_idx >= build_coll.ColumnCount() ||
        (!plan.sip_pair_mode && plan.sip_has_build_payload && plan.sip_build_payload_col_idx >= build_coll.ColumnCount())) return FailLower(err_out, "sip_bounds");
    std::vector<int64_t> keys, pays; keys.reserve(static_cast<size_t>(total)); pays.reserve(static_cast<size_t>(total));
    ColumnDataScanState ss; build_coll.InitializeScan(ss); DataChunk ch; build_coll.InitializeScanChunk(ch); uint64_t grow = 0ULL;
    while (build_coll.Scan(ss, ch)) {
        for (idx_t r = 0u; r < ch.size(); ++r, ++grow) {
            int64_t kv = 0LL, pv = 0LL; bool kn = false, pn = false;
            if (!ExtractBuildKeyOrPayload(ch, plan.sip_build_key_col_idx, r, plan.sip_join_key_type, true, kv, kn)) return FailLower(err_out, "sip_bkey_ext");
            if (kn) continue;
            if (plan.sip_key_has_delta) {
                const bool is_u = (plan.sip_join_key_type.id() == LogicalTypeId::UBIGINT);
                const __int128 adj = (is_u ? static_cast<__int128>(static_cast<unsigned __int128>(static_cast<uint64_t>(kv))) : static_cast<__int128>(kv)) + plan.sip_build_to_probe_key_delta;
                if (is_u ? (adj < 0 || adj > static_cast<__int128>(std::numeric_limits<uint64_t>::max()))
                         : (adj < static_cast<__int128>(std::numeric_limits<int64_t>::min()) || adj > static_cast<__int128>(std::numeric_limits<int64_t>::max()))) return FailLower(err_out, "sip_kdelta_ovf");
                kv = is_u ? static_cast<int64_t>(static_cast<uint64_t>(adj)) : static_cast<int64_t>(adj);
            }
            if (plan.sip_pair_mode) pv = static_cast<int64_t>(grow);
            else if (plan.sip_has_build_payload) {
                if (!ExtractBuildKeyOrPayload(ch, plan.sip_build_payload_col_idx, r, plan.sip_build_payload_type, false, pv, pn)) return FailLower(err_out, "sip_bpay_ext");
                if (pn) { has_null_bp = true; return FailLower(err_out, "sip_null_build_payload"); }
            }
            keys.push_back(kv); pays.push_back(pv);
        }
    }
    const uint64_t nn = static_cast<uint64_t>(keys.size()); t.build_non_null_rows = nn; t.bloom_hash_seed = kSipDefaultHashSeed;
    if (nn == 0ULL) { t.bloom_num_bits = 64ULL; t.bloom_bits.assign(1u, 0ULL); t.ht_slot_count = 1ULL; t.ht_keys.assign(1u, 0LL); t.ht_occupied.assign(1u, 0u); t.ht_payloads.assign(1u, 0LL); return true; }
    t.ht_slot_count = NextPow2U64(std::max<uint64_t>(2ULL, nn * 2ULL));
    t.bloom_num_bits = std::min<uint64_t>(64ULL << 20, NextPow2U64(std::max<uint64_t>(64ULL, nn * 16ULL)));
    t.bloom_bits.assign(static_cast<size_t>(t.bloom_num_bits >> 6u), 0ULL); t.ht_keys.assign(static_cast<size_t>(t.ht_slot_count), 0LL);
    t.ht_occupied.assign(static_cast<size_t>(t.ht_slot_count), 0u); t.ht_payloads.assign(static_cast<size_t>(t.ht_slot_count), 0LL);
    const uint64_t bm = t.bloom_num_bits - 1ULL, hm = t.ht_slot_count - 1ULL;
    for (size_t i = 0u; i < keys.size(); ++i) {
        const uint64_t h1 = SipMix64Host(static_cast<uint64_t>(keys[i]) ^ kSipDefaultHashSeed), h2 = SipMix64Host(h1 ^ 0x9E3779B97F4A7C15ULL);
        const uint64_t b0 = h1 & bm, b1 = h2 & bm, b2 = (h1 + h2) & bm;
        t.bloom_bits[b0 >> 6u] |= (1ULL << (b0 & 63u)); t.bloom_bits[b1 >> 6u] |= (1ULL << (b1 & 63u)); t.bloom_bits[b2 >> 6u] |= (1ULL << (b2 & 63u));
        uint64_t slot = h1 & hm; while (t.ht_occupied[slot] != 0u) slot = (slot + 1ULL) & hm;
        t.ht_occupied[slot] = 1u; t.ht_keys[slot] = keys[i]; t.ht_payloads[slot] = pays[i];
    }
    return true;
}

bool EmitGpuSchedAggResultToCollection(ClientContext &ctx, const GpuSchedulerLoweredPlan &plan, uint64_t out_rows,
                                       const GpuSchedAggHostBufs &b, ColumnDataCollection &out_collection, std::string &err_out) {
    const bool has_post = !plan.post_ops_bottom_up.empty(); unique_ptr<ColumnDataCollection> mid;
    ColumnDataCollection *target = has_post ? (mid = make_uniq<ColumnDataCollection>(ctx, plan.core_output_types)).get() : &out_collection;
    if (target->ColumnCount() != plan.group_key_outs.size() + plan.agg_outs.size()) return FailLower(err_out, "agg_cols");
    DataChunk ch; ch.Initialize(ctx, target->Types()); ColumnDataAppendState as; target->InitializeAppend(as);
    for (uint64_t base = 0ULL; base < out_rows; base += STANDARD_VECTOR_SIZE) {
        const idx_t cnt = static_cast<idx_t>(std::min<uint64_t>(STANDARD_VECTOR_SIZE, out_rows - base)); ch.Reset();
        for (size_t k = 0u; k < plan.group_key_outs.size(); ++k) {
            const auto &gk = plan.group_key_outs[k]; Vector &vec = ch.data[k];
            for (idx_t r = 0u; r < cnt; ++r) {
                const size_t idx = static_cast<size_t>(base + r);
                if (!b.gv[k][idx]) { FlatVector::Validity(vec).SetInvalid(r); continue; }
                const int64_t raw = b.gk[k][idx];
                if (gk.is_varchar_dict) {
                    const uint32_t code = static_cast<uint32_t>(static_cast<uint64_t>(raw));
                    if (code >= gk.varchar_dict_strings.size()) return FailLower(err_out, "vdict_code_oob");
                    FlatVector::GetData<string_t>(vec)[r] = StringVector::AddString(vec, gk.varchar_dict_strings[code]);
                } else if (gk.output_type.id() == LogicalTypeId::FLOAT) {
                    const uint32_t b32 = static_cast<uint32_t>(static_cast<uint64_t>(raw)); std::memcpy(&FlatVector::GetData<float>(vec)[r], &b32, 4u);
                } else if (gk.output_type.id() == LogicalTypeId::DOUBLE) {
                    const uint64_t b64 = static_cast<uint64_t>(raw); std::memcpy(&FlatVector::GetData<double>(vec)[r], &b64, 8u);
                } else if (!WriteScalarI128ToVector(vec, r, (gk.tzdb_type.id() == LogicalTypeId::UBIGINT ? static_cast<__int128>(static_cast<unsigned __int128>(static_cast<uint64_t>(raw))) : static_cast<__int128>(raw)) + gk.shell_delta, gk.output_type))
                    return FailLower(err_out, "gkey_emit");
            }
        }
        const size_t ng = plan.group_key_outs.size();
        for (size_t a = 0u; a < plan.agg_outs.size(); ++a) {
            const auto &ao = plan.agg_outs[a]; Vector &vec = ch.data[ng + a]; const uint32_t ps = ao.primary_slot;
            for (idx_t r = 0u; r < cnt; ++r) {
                const size_t idx = static_cast<size_t>(base + r);
                if (!b.av[ps][idx]) { FlatVector::Validity(vec).SetInvalid(r); continue; }
                const uint64_t lo = b.alo[ps][idx]; const int64_t hi = b.ahi[ps][idx];
                if (ao.kind == GpuSchedAggOutKind::COUNT_STAR || ao.kind == GpuSchedAggOutKind::COUNT_COL) {
                    if (!WriteScalarI128ToVector(vec, r, static_cast<__int128>(lo), ao.output_type)) return FailLower(err_out, "cnt_emit");
                } else if (ao.kind == GpuSchedAggOutKind::SUM_I128) {
                    __int128 s = MakeI128FromLoHi(lo, hi);
                    if (ao.has_shell_delta && ao.aux_count_slot < b.alo.size()) s += static_cast<__int128>(b.alo[ao.aux_count_slot][idx]) * ao.shell_delta;
                    if (!WriteScalarI128ToVector(vec, r, s, ao.output_type)) return FailLower(err_out, "sum_emit");
                } else if (ao.kind == GpuSchedAggOutKind::MIN_I64 || ao.kind == GpuSchedAggOutKind::MAX_I64) {
                    if (!WriteScalarI128ToVector(vec, r, (ao.input_is_unsigned_u64 ? static_cast<__int128>(static_cast<unsigned __int128>(lo)) : static_cast<__int128>(static_cast<int64_t>(lo))) + ao.shell_delta, ao.output_type)) return FailLower(err_out, "mm_emit");
                } else {
                    double dv = 0.0;
                    if (ao.kind == GpuSchedAggOutKind::AVG_I128) {
                        const uint64_t c = b.alo[ao.aux_count_slot][idx]; if (c == 0ULL) { FlatVector::Validity(vec).SetInvalid(r); continue; }
                        __int128 s = MakeI128FromLoHi(lo, hi); if (ao.has_shell_delta) s += static_cast<__int128>(c) * ao.shell_delta;
                        long double p10 = 1.0L; for (uint8_t k = 0u; k < ao.decimal_scale; ++k) p10 *= 10.0L;
                        dv = static_cast<double>((ao.input_is_unsigned_u64 ? static_cast<long double>(static_cast<unsigned __int128>(s)) : static_cast<long double>(s)) / (static_cast<long double>(c) * p10));
                    } else {
                        std::memcpy(&dv, &lo, 8u);
                        if (ao.kind == GpuSchedAggOutKind::AVG_F64) { const uint64_t c = b.alo[ao.aux_count_slot][idx]; if (c == 0ULL) { FlatVector::Validity(vec).SetInvalid(r); continue; } dv /= static_cast<double>(c); }
                    }
                    if (ao.output_type.id() == LogicalTypeId::DOUBLE) FlatVector::GetData<double>(vec)[r] = dv;
                    else if (ao.output_type.id() == LogicalTypeId::FLOAT) FlatVector::GetData<float>(vec)[r] = static_cast<float>(dv);
                    else return FailLower(err_out, "flt_emit");
                }
            }
        }
        ch.SetCardinality(cnt); target->Append(as, ch);
    }
    return has_post ? ApplyPostOps(ctx, plan.post_ops_bottom_up, *mid, plan.core_output_bindings, out_collection, err_out) : true;
}

bool EmitGpuSchedSipPairsToCollection(ClientContext &ctx, const GpuSchedulerLoweredPlan &plan, const ColumnDataCollection &build_coll,
                                      uint64_t out_rows, const std::vector<int64_t> &probe_row_ids, const std::vector<uint64_t> &build_row_idxs,
                                      const std::vector<uint8_t> &build_valid, ColumnDataCollection &out_collection, std::string &err_out) {
    if (out_rows == 0ULL) return true;
    std::vector<uint32_t> pcidxs; std::vector<LogicalType> ptypes; std::vector<size_t> out_to_p(plan.sip_pair_outs.size(), 0u);
    for (size_t i = 0u; i < plan.sip_pair_outs.size(); ++i) if (plan.sip_pair_outs[i].from_probe) { out_to_p[i] = pcidxs.size(); pcidxs.push_back(plan.sip_pair_outs[i].tzdb_col_idx); ptypes.push_back(plan.sip_pair_outs[i].src_type); }
    ColumnDataCollection pcoll(ctx, ptypes.empty() ? vector<LogicalType>{LogicalType::BIGINT} : ptypes);
    if (!pcidxs.empty()) {
        std::vector<uint64_t> rids(static_cast<size_t>(out_rows)); for (uint64_t i = 0ULL; i < out_rows; ++i) rids[i] = static_cast<uint64_t>(probe_row_ids[i]);
        std::string rerr; if (!plan.tz_handle->ReadRowsByRowIds(pcidxs, ptypes, rids, pcoll, rerr)) return FailLower(err_out, "sip_read: " + rerr);
    }
    std::vector<unique_ptr<DataChunk>> bchunks; std::vector<uint64_t> bstarts;
    if (build_coll.Count() > 0u) {
        ColumnDataScanState bss; build_coll.InitializeScan(bss); uint64_t off = 0ULL;
        while (true) { auto bc = make_uniq<DataChunk>(); build_coll.InitializeScanChunk(*bc); if (!build_coll.Scan(bss, *bc) || bc->size() == 0u) break; bc->Flatten(); bstarts.push_back(off); off += bc->size(); bchunks.push_back(std::move(bc)); }
    }
    const bool has_post = !plan.post_ops_bottom_up.empty(); unique_ptr<ColumnDataCollection> mid;
    ColumnDataCollection *target = has_post ? (mid = make_uniq<ColumnDataCollection>(ctx, plan.core_output_types)).get() : &out_collection;
    ColumnDataScanState pss; DataChunk pch; if (!pcidxs.empty()) { pcoll.InitializeScan(pss); pcoll.InitializeScanChunk(pch); }
    idx_t ppos = 0u, plen = 0u; DataChunk och; och.Initialize(ctx, target->Types()); ColumnDataAppendState as; target->InitializeAppend(as);
    for (uint64_t base = 0ULL; base < out_rows; base += STANDARD_VECTOR_SIZE) {
        const idx_t cnt = static_cast<idx_t>(std::min<uint64_t>(STANDARD_VECTOR_SIZE, out_rows - base)); och.Reset();
        for (idx_t r = 0u; r < cnt; ++r) {
            const uint64_t gi = base + r;
            if (!pcidxs.empty() && ppos >= plen) { if (!pcoll.Scan(pss, pch) || pch.size() == 0u) return FailLower(err_out, "sip_pshort"); pch.Flatten(); ppos = 0u; plen = pch.size(); }
            for (size_t c = 0u; c < plan.sip_pair_outs.size(); ++c) {
                const auto &cs = plan.sip_pair_outs[c]; Value v;
                if (cs.from_probe) v = pch.GetValue(out_to_p[c], ppos);
                else if (!build_valid[gi]) { och.SetValue(c, r, Value(cs.out_type)); continue; }
                else {
                    const uint64_t br = build_row_idxs[gi]; auto it = std::upper_bound(bstarts.begin(), bstarts.end(), br);
                    if (it == bstarts.begin()) return FailLower(err_out, "sip_brow_oob");
                    const size_t ci = static_cast<size_t>((it - bstarts.begin()) - 1); v = bchunks[ci]->GetValue(cs.build_col_idx, static_cast<idx_t>(br - bstarts[ci]));
                }
                if (v.IsNull()) och.SetValue(c, r, Value(cs.out_type));
                else if (cs.has_shell_delta) { __int128 vi = 0; if (!ExtractFixedI128(v, v.type(), vi) || !WriteScalarI128ToVector(och.data[c], r, vi + cs.shell_delta, cs.out_type)) return FailLower(err_out, "sip_pdelta"); }
                else och.SetValue(c, r, v);
            }
            if (!pcidxs.empty()) ++ppos;
        }
        och.SetCardinality(cnt); target->Append(as, och);
    }
    return has_post ? ApplyPostOps(ctx, plan.post_ops_bottom_up, *mid, plan.core_output_bindings, out_collection, err_out) : true;
}

} // namespace tenzza
} // namespace duckdb
