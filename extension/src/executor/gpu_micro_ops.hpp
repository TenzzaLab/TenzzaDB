// SPDX-License-Identifier: Apache-2.0
// Aggregate semantics and ranking changes are licensed under LicenseRef-MITNAR-1.0.
// Header-only fluent GPU micro-op builders, dense-GID batched aggregate runner,
// compaction/sort/RLE/TZDB helpers shared across executor TUs.
// Strict -std=c++11; zero optimizer/ includes; all helpers inline in gpu_micro.
#pragma once

#include "../../../engine/common/semantics/quantile_rank.hpp"
#include "../../../engine/common/semantics/ordered_float.hpp"
#include "abi/column_bridge.hpp"
#include "abi/m6_longtail_loader.hpp"
#include "abi/nested_column_bridge.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "executor/cancel_bridge.hpp"
#include "executor/expr_eval.hpp"
#include "planner/column_type.hpp"
#include "tenzza_agg_api.h"
#include "tenzza_expr_api.h"
#include "tenzza_sort_api.h"
#include "duckdb/common/enums/order_type.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/types/value.hpp"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {

DeviceColumn AlignColumnByDenseGroupIdOnGpu(ExecRuntimeState &state, const DeviceColumn &sub_gid_col,
                                            const DeviceColumn &sub_val_col, uint64_t total_groups,
                                            const LogicalType &target_type, bool fill_zero_if_missing);

namespace gpu_micro {

inline int64_t DoubleBits(double v) { int64_t b = 0LL; std::memcpy(&b, &v, sizeof(b)); return b; }
inline void EnsureFlatIfRef(DeviceColumn &c, int32_t dev) { if (c.IsStoreRef() || c.IsTransientDict()) EnsureFlatOnGpu(c, dev); }
inline void EnsureFlatNonNested(DeviceColumn &c, int32_t dev) { if (!c.IsNativeNested() && (c.IsStoreRef() || c.IsTransientDict())) EnsureFlatOnGpu(c, dev); }
inline void EnsureFlatForAgg(DeviceColumn &c, int32_t dev) {
    if (c.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF || c.IsIndexedStoreRef() || c.IsTransientDict()) EnsureFlatOnGpu(c, dev);
}
inline uint32_t EncodeSortFlags(bool desc, bool nulls_first) {
    return (desc ? static_cast<uint32_t>(TENZZA_ORDER_DESC) : static_cast<uint32_t>(TENZZA_ORDER_ASC)) |
           (nulls_first ? static_cast<uint32_t>(TENZZA_ORDER_NULLS_FIRST) : static_cast<uint32_t>(TENZZA_ORDER_NULLS_LAST));
}
inline uint32_t EncodeOrderFlags(OrderType ot, OrderByNullType nt) {
    return EncodeSortFlags(ot == OrderType::DESCENDING, nt == OrderByNullType::NULLS_FIRST);
}
inline DeviceColumn WrapI32Buf(DeviceBuffer &&buf, uint64_t n, int32_t dev) {
    DeviceColumn c; c.logical_type = LogicalType::INTEGER; c.dtype = TENZZA_DTYPE_I32;
    c.row_count = n; c.byte_count = n * sizeof(int32_t); c.has_nulls = false; c.device_id = dev; c.data = std::move(buf);
    return c;
}
inline DeviceColumn MakeArangeI32(ExecRuntimeState &st, uint64_t n, int64_t start = 0LL) {
    DeviceBuffer buf;
    if (n > 0ULL) { buf = MakeArangeI32OnGpu(start, n, st.device_id); st.RecordKernelLaunch(1ULL); }
    return WrapI32Buf(std::move(buf), n, st.device_id);
}
inline DeviceColumn MakeEmptyColumn(const LogicalType &ltype, int32_t dev, bool throw_unsup = false) {
    TenzzaDType dt = TENZZA_DTYPE_I64;
    if (TryMapLogicalTypeToBridgeDType(ltype, dt) && IsNativeNestedDType(dt)) return AllocateEmptyNativeNestedColumn(ltype, dt, 0ULL, true, dev);
    if (ltype.IsNested()) return MakeAllNullColumnOnGpu(ltype, 0ULL, dev);
    if (!TryMapLogicalTypeToBridgeDType(ltype, dt)) {
        if (throw_unsup) throw NotImplementedException("Unsupported column type: " + ltype.ToString());
        dt = TENZZA_DTYPE_I64;
    }
    return AllocateDeviceColumn(ltype, dt, 0ULL, 0ULL, true, dev);
}
inline DeviceTable MakeEmptySchemaTable(const vector<LogicalType> &types, const vector<ColumnBinding> &bindings,
                                        int32_t dev, bool throw_unsup = false) {
    DeviceTable t; t.row_count = 0ULL; t.device_id = dev; t.bindings = bindings; t.columns.reserve(types.size());
    for (size_t i = 0u; i < types.size(); ++i) t.columns.push_back(MakeEmptyColumn(types[i], dev, throw_unsup));
    return t;
}
inline DeviceColumn MakeZeroFillColumn(const LogicalType &lt, uint64_t rows, int32_t dev) {
    const Value zv = (lt.id() == LogicalTypeId::DOUBLE) ? Value::DOUBLE(0.0)
                   : ((lt.id() == LogicalTypeId::UINTEGER) ? Value::UINTEGER(0u) : Value::BIGINT(0LL));
    return MakeConstantColumnOnGpu(zv, lt, rows, dev);
}

struct GpuProg {
    TenzzaExprProgramDesc d;
    std::vector<const DeviceColumn *> ins;
    GpuProg() { std::memset(&d, 0, sizeof(d)); }
    uint8_t Emit(uint8_t op, uint8_t dst, uint8_t s0, uint8_t s1, uint8_t s2, uint8_t dt,
                 int64_t imm = 0LL, uint8_t fl = 0u, uint8_t aux = 0u, uint64_t uimm = 0ULL) {
        if (dst == 0xFFu) dst = d.max_live_regs;
        if (dst + 1u > d.max_live_regs) d.max_live_regs = static_cast<uint8_t>(dst + 1u);
        TenzzaExprInstr &x = d.instructions[d.num_instructions++];
        std::memset(&x, 0, sizeof(x));
        x.opcode = op; x.dst_reg = dst; x.src0_reg = s0; x.src1_reg = s1; x.src2_reg = s2;
        x.result_type = dt; x.flags = fl; x.aux_u8 = aux; x.imm_i64 = imm; x.imm_u64 = uimm;
        if (dt == TENZZA_DTYPE_I128) d.flags |= TENZZA_EXPR_PROG_FLAG_USES_INT128;
        if (dt == TENZZA_DTYPE_VARCHAR) d.flags |= TENZZA_EXPR_PROG_FLAG_PRODUCES_VARCHAR;
        return dst;
    }
    uint8_t In(const DeviceColumn &c) { ins.push_back(&c); return Emit(TENZZA_EOP_COLUMN, 0xFFu, d.num_inputs++, 0u, 0u, static_cast<uint8_t>(c.dtype)); }
    uint8_t Const(uint8_t dt, int64_t imm, uint8_t fl = 0u, uint8_t dst = 0xFFu) { return Emit(TENZZA_EOP_CONSTANT, dst, 0u, 0u, 0u, dt, imm, fl); }
    uint8_t ConstNull(uint8_t dt, uint8_t dst = 0xFFu) { return Const(dt, 0LL, static_cast<uint8_t>(TENZZA_EXPR_INSTR_FLAG_CONST_NULL), dst); }
    uint8_t F64(double v, uint8_t dst = 0xFFu) { return Const(TENZZA_DTYPE_F64, DoubleBits(v), 0u, dst); }
    uint8_t I64(int64_t v, uint8_t dst = 0xFFu) { return Const(TENZZA_DTYPE_I64, v, 0u, dst); }
    uint8_t I32(int32_t v, uint8_t dst = 0xFFu) { return Const(TENZZA_DTYPE_I32, static_cast<int64_t>(v), 0u, dst); }
    uint8_t U64(uint64_t v, uint8_t dst = 0xFFu) { return Const(TENZZA_DTYPE_U64, static_cast<int64_t>(v), 0u, dst); }
    uint8_t Un(uint8_t op, uint8_t s0, uint8_t dt, int64_t imm = 0LL, uint8_t fl = 0u, uint8_t dst = 0xFFu) { return Emit(op, dst, s0, 0u, 0u, dt, imm, fl); }
    uint8_t Bin(uint8_t op, uint8_t s0, uint8_t s1, uint8_t dt, uint8_t fl = 0u, uint8_t aux = 0u, uint8_t dst = 0xFFu) { return Emit(op, dst, s0, s1, 0u, dt, 0LL, fl, aux); }
    uint8_t Sel(uint8_t cond, uint8_t t, uint8_t f, uint8_t dt, uint8_t dst = 0xFFu) { return Emit(TENZZA_EOP_CASE_WHEN, dst, cond, t, f, dt); }
    uint8_t Cast(uint8_t s0, uint8_t dt, uint8_t fl = 0u, uint64_t uimm = 0ULL, uint8_t dst = 0xFFu) { return Emit(TENZZA_EOP_CAST, dst, s0, 0u, 0u, dt, 0LL, fl, 0u, uimm); }
    DeviceColumn Run(ExecRuntimeState &st, uint8_t out_reg, uint8_t out_dt, const LogicalType &lt, bool clear_nulls = false) {
        d.output_reg = out_reg; d.output_dtype = out_dt;
        if (out_dt == TENZZA_DTYPE_I128) d.flags |= TENZZA_EXPR_PROG_FLAG_USES_INT128;
        if (out_dt == TENZZA_DTYPE_VARCHAR) d.flags |= TENZZA_EXPR_PROG_FLAG_PRODUCES_VARCHAR;
        DeviceColumn out = RunCompiledProgramOnGpu(st, d, ins, lt);
        if (clear_nulls) out.has_nulls = false;
        return out;
    }
};

inline DeviceColumn EvalUnaryOp(ExecRuntimeState &st, const DeviceColumn &a, uint8_t op, uint8_t dt, const LogicalType &lt, int64_t imm = 0LL, uint8_t fl = 0u, bool clr = false) {
    GpuProg p; const uint8_t r0 = p.In(a); return p.Run(st, p.Un(op, r0, dt, imm, fl), dt, lt, clr);
}
inline DeviceColumn EvalBinaryOp(ExecRuntimeState &st, const DeviceColumn &a, const DeviceColumn &b, uint8_t op, uint8_t dt, const LogicalType &lt, uint8_t fl = 0u, bool clr = false) {
    GpuProg p; const uint8_t r0 = p.In(a), r1 = p.In(b); return p.Run(st, p.Bin(op, r0, r1, dt, fl), dt, lt, clr);
}
inline DeviceColumn EvalConstOrCastOp(ExecRuntimeState &st, const DeviceColumn &a, uint8_t op, uint8_t imm_dt, int64_t imm, uint8_t dt, const LogicalType &lt, bool clr = false) {
    GpuProg p; const uint8_t r0 = p.In(a), c = p.Const(imm_dt, imm); return p.Run(st, p.Bin(op, r0, c, dt), dt, lt, clr);
}
inline DeviceColumn EvalCmpOp(ExecRuntimeState &st, const DeviceColumn &a, const DeviceColumn &b, uint8_t cmp_op) {
    return EvalBinaryOp(st, a, b, cmp_op, TENZZA_DTYPE_BOOL, LogicalType::BOOLEAN);
}
inline DeviceColumn EvalSelectOp(ExecRuntimeState &st, const DeviceColumn &cond, const DeviceColumn &t, const DeviceColumn &f, const LogicalType &lt, bool clr = false) {
    GpuProg p; const uint8_t rc = p.In(cond), rt = p.In(t), rf = p.In(f), dt = static_cast<uint8_t>(t.dtype);
    return p.Run(st, p.Sel(rc, rt, rf, dt), dt, lt, clr);
}
inline DeviceColumn CoalesceNullToNegOneI32(ExecRuntimeState &st, const DeviceColumn &col) {
    return col.has_nulls ? EvalConstOrCastOp(st, col, TENZZA_EOP_COALESCE, TENZZA_DTYPE_I32, -1LL, TENZZA_DTYPE_I32, LogicalType::INTEGER, true) : ShareColumn(col);
}

inline bool AnyTrueOnGpu(ExecRuntimeState &st, const DeviceColumn &cond_bool) {
    if (cond_bool.row_count == 0ULL) return false;
    DeviceColumn fl = ShareColumn(cond_bool); EnsureFlatIfRef(fl, st.device_id);
    DeviceBuffer tmp(fl.row_count * sizeof(uint32_t), st.device_id); uint64_t cnt = 0ULL;
    CheckPrimStatus(GetPrimitivesApi().select_nonzero(fl.data.As<uint8_t>(), fl.has_nulls ? fl.valid_bits.As<uint64_t>() : nullptr,
                                                      fl.row_count, tmp.As<uint32_t>(), &cnt, st.device_id), "AnyTrueOnGpu");
    st.RecordKernelLaunch(1ULL); return cnt > 0ULL;
}
inline void CompactBySelection(ExecRuntimeState &st, const uint8_t *vals, const uint64_t *bits,
                               std::vector<DeviceColumn *> &cols, uint64_t &n_io, const char *tag) {
    if (n_io == 0ULL) return;
    DeviceBuffer d_ids(n_io * sizeof(uint32_t), st.device_id); uint64_t nxt = 0ULL;
    CheckPrimStatus(GetPrimitivesApi().select_nonzero(vals, bits, n_io, d_ids.As<uint32_t>(), &nxt, st.device_id), tag);
    st.RecordKernelLaunch(1ULL);
    if (nxt >= n_io) return;
    for (size_t i = 0u; i < cols.size(); ++i)
        if (cols[i] && cols[i]->row_count == n_io)
            *cols[i] = (nxt == 0ULL) ? MakeAllNullColumnOnGpu(cols[i]->logical_type, 0ULL, st.device_id)
                                     : GatherColumn(*cols[i], d_ids.As<int32_t>(), nxt, false, st.device_id);
    n_io = nxt;
}
inline void CompactByMask(ExecRuntimeState &st, const DeviceColumn &mask, std::vector<DeviceColumn *> &cols, uint64_t &n_io) {
    if (n_io == 0ULL) return;
    DeviceColumn fl = ShareColumn(mask); EnsureFlatIfRef(fl, st.device_id);
    CompactBySelection(st, fl.data.As<uint8_t>(), fl.has_nulls ? fl.valid_bits.As<uint64_t>() : nullptr, cols, n_io, "CompactByMask");
}
inline void CompactByNotNull(ExecRuntimeState &st, DeviceColumn &chk, std::vector<DeviceColumn *> &cols, uint64_t &n_io) {
    if (n_io == 0ULL || !chk.has_nulls) return;
    EnsureFlatNonNested(chk, st.device_id);
    if (!chk.has_nulls || chk.valid_bits.Empty()) return;
    CompactBySelection(st, nullptr, chk.valid_bits.As<uint64_t>(), cols, n_io, "CompactByNotNull");
    chk.has_nulls = false;
}
inline void ApplyFilterMaskIfPresent(ExecRuntimeState &st, const DeviceTable &in, const Expression *flt,
                                     std::vector<DeviceColumn *> &cols, uint64_t &n_io) {
    if (!flt || n_io == 0ULL) return;
    CheckNonBinaryCollationOrThrow(*flt);
    DeviceColumn f = EvaluateExprOnGpu(st, in, *flt, ExprLoweringSite::AGG_FILTER);
    if (f.dtype != TENZZA_DTYPE_BOOL) f = CastColumnOnGpu(st, f, LogicalType::BOOLEAN);
    CompactByMask(st, f, cols, n_io);
}
inline void SortKeysToPerm(ExecRuntimeState &st, const std::vector<DeviceColumn> &cols, const std::vector<uint32_t> &flags,
                           uint64_t n, uint32_t *d_perm, uint64_t &sorted_n) {
    std::vector<TenzzaColumnView> views; std::vector<TenzzaSortKeySpec> specs(cols.size()); views.reserve(cols.size());
    for (size_t i = 0u; i < cols.size(); ++i) {
        views.push_back(cols[i].MakeView()); specs[i] = TenzzaSortKeySpec{};
        specs[i].col_idx = static_cast<uint32_t>(i); specs[i].order_flags = flags[i];
    }
    TenzzaTableDesc tbl{}; tbl.num_cols = static_cast<uint32_t>(views.size()); tbl.row_count = n; tbl.cols = views.data();
    TenzzaSortPlanDesc pl{}; pl.num_keys = static_cast<uint32_t>(specs.size()); pl.stable_tiebreak = 1u; pl.keys = specs.data();
    DispatchSortMultiKey(tbl, pl, d_perm, &sorted_n, st.device_id); st.RecordKernelLaunch(1ULL);
}
inline void ComputeRleRuns(ExecRuntimeState &st, const DeviceColumn &sorted_i64, DeviceColumn &ukeys,
                           DeviceColumn &lens, DeviceColumn &starts, uint64_t &num_runs, DeviceColumn *ends = nullptr) {
    const PrimitivesApiTable &papi = GetPrimitivesApi(); const uint64_t n = sorted_i64.row_count;
    ukeys = AllocateDeviceColumn(LogicalType::BIGINT, TENZZA_DTYPE_I64, n, 0ULL, false, st.device_id);
    DeviceBuffer dl(n * sizeof(uint32_t), st.device_id); num_runs = 0ULL;
    TenzzaColumnView iv = sorted_i64.MakeView(), uv = ukeys.MakeMutableView();
    CheckPrimStatus(papi.rle_unique(&iv, &uv, dl.As<uint32_t>(), &num_runs, st.device_id), "ComputeRleRuns:rle");
    ukeys.row_count = num_runs; lens = WrapI32Buf(std::move(dl), num_runs, st.device_id);
    starts = AllocateDeviceColumn(LogicalType::INTEGER, TENZZA_DTYPE_I32, num_runs, 0ULL, false, st.device_id);
    TenzzaColumnView lv = lens.MakeView(), sv = starts.MakeMutableView();
    CheckPrimStatus(papi.prefix_sum(&lv, nullptr, 1u, &sv, st.device_id), "ComputeRleRuns:starts"); starts.has_nulls = false;
    if (ends) {
        *ends = AllocateDeviceColumn(LogicalType::INTEGER, TENZZA_DTYPE_I32, num_runs, 0ULL, false, st.device_id);
        TenzzaColumnView ev = ends->MakeMutableView();
        CheckPrimStatus(papi.prefix_sum(&lv, nullptr, 0u, &ev, st.device_id), "ComputeRleRuns:ends"); ends->has_nulls = false;
    }
    st.RecordKernelLaunch(ends ? 3ULL : 2ULL);
}
inline DeviceColumn BroadcastGroupCol(ExecRuntimeState &st, const DeviceColumn &grp_col, const DeviceColumn &gid, uint64_t n, bool ungrp) {
    DeviceColumn idx = ungrp ? MakeConstantColumnOnGpu(Value::INTEGER(0), LogicalType::INTEGER, n, st.device_id)
                             : CastColumnOnGpu(st, gid, LogicalType::INTEGER);
    EnsureFlatOnGpu(idx, st.device_id);
    return GatherColumn(grp_col, idx.data.As<int32_t>(), n, false, st.device_id);
}

struct BatchedDenseGidAgg {
    struct Item { int32_t op; const DeviceColumn *val, *ord; const uint64_t *fmask; TenzzaAggExtSpec ext; LogicalType lt; TenzzaDType dt; bool zero; };
    std::vector<Item> items;
    BatchedDenseGidAgg &Add(TenzzaAggOpKind op, const DeviceColumn *v, const LogicalType &lt, TenzzaDType dt,
                            bool zero = false, const DeviceColumn *o = nullptr, const uint64_t *fm = nullptr, const TenzzaAggExtSpec *ex = nullptr) {
        Item it{static_cast<int32_t>(op), v, o, fm, TenzzaAggExtSpec{}, lt, dt, zero}; if (ex) it.ext = *ex;
        items.push_back(std::move(it)); return *this;
    }
    BatchedDenseGidAgg &AddOrderedFloat(::tenzza::common::ordered_float::Kind op, const DeviceColumn &v,
                                         const DeviceColumn *x = nullptr) {
        items.push_back(Item{op, &v, x, nullptr, TenzzaAggExtSpec{}, LogicalType::DOUBLE, TENZZA_DTYPE_F64, false});
        return *this;
    }
    std::vector<DeviceColumn> Run(ExecRuntimeState &st, const DeviceColumn &gid, uint64_t total_groups, bool ungrp, const char *tag = nullptr) const {
        const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
        if (!api.HasGroupedAggExt()) throw NotImplementedException("tenzza_agg_eval_ext unavailable");
        const size_t A = items.size();
        const uint64_t cur_rows = (gid.row_count > 0ULL || !ungrp || A == 0u || !items[0].val) ? gid.row_count : items[0].val->row_count;
        std::vector<DeviceColumn> aligned; aligned.reserve(A);
        if (cur_rows == 0ULL) {
            for (size_t a = 0u; a < A; ++a) aligned.push_back(items[a].zero ? MakeZeroFillColumn(items[a].lt, total_groups, st.device_id) : MakeAllNullColumnOnGpu(items[a].lt, total_groups, st.device_id));
            return aligned;
        }
        std::vector<DeviceColumn> mat; mat.reserve(1u + A * 2u); std::vector<TenzzaColumnView> views;
        auto push_c = [&](const DeviceColumn &c) -> uint32_t {
            DeviceColumn m = ShareColumn(c); EnsureFlatForAgg(m, st.device_id);
            mat.push_back(std::move(m)); views.push_back(mat.back().MakeViewAllowIndexed());
            return static_cast<uint32_t>(views.size() - 1u);
        };
        if (!ungrp) (void)push_c(gid);
        std::vector<TenzzaAggSpec> as(A); std::vector<TenzzaAggExtSpec> es(A);
        for (size_t a = 0u; a < A; ++a) {
            as[a] = TenzzaAggSpec{}; as[a].agg_op = items[a].op; es[a] = items[a].ext;
            if (items[a].val) as[a].value_col_idx = push_c(*items[a].val);
            if (items[a].ord) es[a].order_col_idx = push_c(*items[a].ord);
            if (items[a].fmask) { as[a].has_filter_mask = 1u; as[a].d_filter_bitmask_or_null = items[a].fmask; }
        }
        TenzzaTableDesc td{}; td.num_cols = static_cast<uint32_t>(views.size()); td.row_count = cur_rows; td.cols = views.data();
        TenzzaAggKeySpec ks{}; TenzzaAggPlanDesc pl{}; pl.variant_hint = TENZZA_AGG_VARIANT_AUTO;
        pl.num_keys = ungrp ? 0u : 1u; pl.num_aggs = static_cast<uint32_t>(A);
        pl.order_by_agg_idx = std::numeric_limits<uint32_t>::max(); pl.ndv_hint = total_groups;
        pl.keys = ungrp ? nullptr : &ks; pl.aggs = as.data();
        uint64_t cap = ungrp ? 1ULL : std::max<uint64_t>(1ULL, total_groups);
        for (int att = 0; att < 8; ++att) {
            CheckQueryCancelled(st.exec_ctx.client);
            DeviceColumn sg; TenzzaColumnView okv{};
            if (!ungrp) { sg = AllocateDeviceColumn(LogicalType::BIGINT, TENZZA_DTYPE_I64, cap, 0ULL, true, st.device_id); okv = sg.MakeMutableView(); }
            std::vector<DeviceColumn> sv; std::vector<TenzzaColumnView> oav(A); sv.reserve(A);
            for (size_t a = 0u; a < A; ++a) { sv.push_back(AllocateDeviceColumn(items[a].lt, items[a].dt, cap, 0ULL, true, st.device_id)); oav[a] = sv.back().MakeMutableView(); }
            TenzzaAggResultDesc res{}; res.capacity_groups = cap; res.out_key_cols = ungrp ? nullptr : &okv; res.out_agg_cols = oav.data();
            const int32_t rc = api.agg_eval_ext(&td, &pl, es.data(), &res, st.device_id);
            if (rc == TENZZA_ERR_CANCELLED) throw InterruptException();
            if (rc == TENZZA_AGG_ERR_BUFFER_TOO_SMALL && res.out_num_groups > cap) { cap = res.out_num_groups; continue; }
            if (rc == TENZZA_AGG_ERR_OVERFLOW) throw OutOfRangeException("GPU extended aggregate out of range");
            if (rc == TENZZA_AGG_ERR_INVALID_ARG && !es.empty() &&
                std::all_of(es.begin(), es.end(), [](const TenzzaAggExtSpec &spec) {
                    return ::tenzza::common::quantile::IsDate(spec);
                })) throw InvalidInputException("[OWNER:ENGINE_KERNEL] DATE quantile endpoint exceeds TIMESTAMP range");
            if (rc != TENZZA_AGG_OK) throw NotImplementedException("GPU extended agg batch failed (status=" + std::to_string(rc) + ")");
            if (tag) st.RecordVariant(tag, "grouped_agg_ext");
            st.RecordKernelLaunch(1ULL);
            if (!ungrp) { sg.row_count = res.out_num_groups; sg.has_nulls = (okv.has_nulls != 0u); }
            for (size_t a = 0u; a < A; ++a) {
                sv[a].row_count = res.out_num_groups; sv[a].has_nulls = (oav[a].has_nulls != 0u);
                if (ungrp) aligned.push_back(res.out_num_groups == 0ULL ? (items[a].zero ? MakeZeroFillColumn(items[a].lt, 1ULL, st.device_id) : MakeAllNullColumnOnGpu(items[a].lt, 1ULL, st.device_id))
                                                                        : ((sv[a].logical_type != items[a].lt) ? CastColumnOnGpu(st, sv[a], items[a].lt) : std::move(sv[a])));
                else aligned.push_back(AlignColumnByDenseGroupIdOnGpu(st, sg, sv[a], total_groups, items[a].lt, items[a].zero));
            }
            return aligned;
        }
        throw NotImplementedException("GPU extended agg batch exceeded resize attempts");
    }
    DeviceColumn RunOne(ExecRuntimeState &st, const DeviceColumn &gid, uint64_t tg, bool ungrp, const char *tag = nullptr) {
        std::vector<DeviceColumn> r = Run(st, gid, tg, ungrp, tag); return std::move(r[0]);
    }
};

inline std::vector<DeviceColumn> RunBatchedScalarAggsByDenseGid(
    ExecRuntimeState &st, const DeviceColumn &gid, uint64_t total_groups, bool ungrp,
    const std::vector<const DeviceColumn *> &vals, const std::vector<const DeviceColumn *> &ords,
    const std::vector<TenzzaAggOpKind> &ops, const std::vector<TenzzaAggExtSpec> &exts,
    const std::vector<LogicalType> &types, const std::vector<TenzzaDType> &dtypes, const std::vector<bool> &zf) {
    BatchedDenseGidAgg b;
    for (size_t a = 0u; a < ops.size(); ++a) b.Add(ops[a], vals[a], types[a], dtypes[a], zf[a], (a < ords.size()) ? ords[a] : nullptr, nullptr, &exts[a]);
    return b.Run(st, gid, total_groups, ungrp);
}

inline bool RunTzdbConvertOnGpu(ExecRuntimeState &st, const DeviceColumn &src_i64, const std::string &zone,
                                int32_t op_kind, const LogicalType &out_lt, DeviceColumn &out_col) {
    const M6LongTailApi &m6 = GetM6LongTailApi();
    if (!m6.eval_tzdb_zone || !GetPrimitivesApi().device_free) return false;
    DeviceColumn fl = ShareColumn(src_i64); EnsureFlatIfRef(fl, st.device_id);
    TenzzaTzdbEvalSpec sp{}; sp.op_kind = op_kind; sp.h_tz_name = zone.c_str(); sp.tz_name_len = static_cast<uint32_t>(zone.size());
    const TenzzaColumnView iv = fl.MakeView();
    DeviceColumn out = AllocateDeviceColumn(out_lt, TENZZA_DTYPE_I64, fl.row_count, 0ULL, iv.d_valid_bits != nullptr, st.device_id);
    TenzzaColumnView ov = out.MakeMutableView();
    const int32_t rc = m6.eval_tzdb_zone(&iv, &sp, &ov, st.device_id);
    if (rc == TENZZA_EXPR_ERR_UNSUPPORTED) return false;
    if (rc != 0) { if (st.exec_ctx.client.interrupted) throw InterruptException();
        throw ExecutorException("GPU TZDB conversion failed for timezone '" + zone + "' (status=" + std::to_string(rc) + ")"); }
    st.RecordKernelLaunch(1ULL); out.has_nulls = (ov.has_nulls != 0u); out_col = std::move(out); return true;
}

} // namespace gpu_micro
} // namespace tenzza
} // namespace duckdb
