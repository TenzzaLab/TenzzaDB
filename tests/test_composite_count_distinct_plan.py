# SPDX-License-Identifier: LicenseRef-MITNAR-1.0
"""Regression tests for prebound CompositeCountDistinct routing and parity.

Covers:
  1. Static SC-19a invariants: zero `kTriedComposite`, zero runtime
     `TryMatchCompositeCountDistinctAggPlan` / `AnyCompositeExprContainsError` /
     `retry_where` / try-catch retries in `ops_agg_special.cpp`, prebound
     `requires_active_rows` (via `condition_policy::NeedsActiveRows`),
     `agg_zero_on_empty`, `ordinary_dispatch`, and `NormalizedDenseIdSinglePass`,
     zero recursive re-dispatch or candidate-chain fallback in stamped
     `AggDispatchKind::CompositeCountDistinct`, and zero throwaway
     `PackTwoFieldStructToU64OnGpu` pack-then-retry.
  2. Plain `COUNT(DISTINCT ...)` never stamps `CompositeCountDistinct`.
  3. Eligible `row(...)` / `struct_pack(...)` composite `COUNT(DISTINCT)`
     across DS=0 and DS=1, nullable keys, negative integers / pre-1970 DATE,
     projected subqueries, nested STRUCTs, temporal keys/fields, mixed
     temporal + cancellation-sensitive floating-point siblings (GPU-only
     normalized dense group IDs), FILTER, WHERE vs strict FILTER error
     semantics, empty inputs, caller overrides (LIMIT, HAVING, TopN-over-Agg),
     and DECIMAL SUM scale preservation.
  4. Ineligible composite shapes choose ordinary routes from the outset and
     match DuckDB 1.3.0 under DS=0, DS=1, and `TENZZA_DISABLE_POST_OPT=1`.
"""

from __future__ import annotations

import datetime
from decimal import Decimal
import json
import math
import os
from pathlib import Path
import re
from typing import Any

import duckdb
import pytest

import tenzza
from tenzza._probe import detect_gpu_device

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _detect_gpu() -> str | None:
    raw = os.environ.get("TENZZA_TEST_DEVICE", "").strip().lower()
    if raw == "cpu":
        return None
    if raw:
        m = re.fullmatch(r"(?:cuda|gpu|rocm|hip):(\d+)", raw)
        if m:
            return f"cuda:{m.group(1)}" if raw.startswith("cuda:") else f"gpu:{m.group(1)}"
    return detect_gpu_device()


def _values_equal(av: Any, ev: Any) -> bool:
    if av is None or ev is None:
        return av is None and ev is None
    if isinstance(av, (tuple, list)) and isinstance(ev, (tuple, list)):
        return len(av) == len(ev) and all(_values_equal(x, y) for x, y in zip(av, ev))
    if isinstance(av, dict) and isinstance(ev, dict):
        return av.keys() == ev.keys() and all(_values_equal(av[k], ev[k]) for k in av)
    if isinstance(av, float) and isinstance(ev, float):
        if math.isnan(av) and math.isnan(ev):
            return True
        if math.isinf(av) and math.isinf(ev):
            return (av > 0) == (ev > 0)
        return math.isclose(av, ev, rel_tol=1e-9, abs_tol=1e-9)
    if isinstance(av, Decimal) and isinstance(ev, Decimal):
        return av == ev
    if isinstance(av, (datetime.date, datetime.datetime, datetime.time, datetime.timedelta)):
        return type(av) is type(ev) and av == ev
    return av == ev


def _assert_rows_equal(actual: list[tuple[Any, ...]], expected: list[tuple[Any, ...]], ctx: str) -> None:
    assert len(actual) == len(expected), f"{ctx}: len {len(actual)} != {len(expected)}"
    for idx, (ar, er) in enumerate(zip(actual, expected)):
        assert len(ar) == len(er), f"{ctx}: row {idx} arity {len(ar)} != {len(er)}"
        for col, (av, ev) in enumerate(zip(ar, er)):
            assert _values_equal(av, ev), f"{ctx}: row {idx} col {col}: got {av!r}, expected {ev!r}"


def _assert_native_zero_host(con: duckdb.DuckDBPyConnection, ctx: str) -> None:
    st = tenzza.status(con)
    assert st.get("selected_engine") == "tenzza", (ctx, st)
    assert st.get("support_code") == "SUPPORTED", (ctx, st)
    assert int(st.get("cpu_fallback_executions", 0)) == 0, (ctx, st)
    msg = str(st.get("support_message") or "")
    assert not re.search(r"host_scalar_rows=[1-9]", msg), (ctx, st)


def _last_profile(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    raw = con.execute("SELECT tenzza_last_profile_json()").fetchone()[0]
    prof = json.loads(str(raw))
    assert isinstance(prof, dict), prof
    return prof


def _profile_node_ops(prof: dict[str, Any]) -> set[str]:
    nodes = prof.get("nodes") or []
    return {str(n.get("op_name") or "") for n in nodes if isinstance(n, dict)}


def _extract_agg_dispatch(prof: dict[str, Any]) -> str:
    if prof.get("agg_dispatch"):
        return str(prof["agg_dispatch"])

    def _find(node: Any) -> str | None:
        if isinstance(node, dict):
            if node.get("agg_dispatch"):
                return str(node["agg_dispatch"])
            for v in node.values():
                hit = _find(v)
                if hit:
                    return hit
        elif isinstance(node, list):
            for item in node:
                hit = _find(item)
                if hit:
                    return hit
        return None

    return _find(prof) or ""


def _last_agg_dispatch(con: duckdb.DuckDBPyConnection) -> str:
    return _extract_agg_dispatch(_last_profile(con))


def test_composite_count_distinct_zero_retry_invariants() -> None:
    """Pure-CPU SC-19a structural guard: zero retry / throwaway pack / executor AST match."""
    agg_sink = (PROJECT_ROOT / "extension/src/executor/operators/agg_sink.cpp").read_text(encoding="utf-8")
    ops_special = (PROJECT_ROOT / "extension/src/executor/ops_agg_special.cpp").read_text(encoding="utf-8")
    comp_keys = (PROJECT_ROOT / "extension/src/executor/composite_keys.hpp").read_text(encoding="utf-8")
    exec_ir = (PROJECT_ROOT / "extension/src/plan/exec_ir.hpp").read_text(encoding="utf-8")
    fd_hpp = (PROJECT_ROOT / "extension/src/planner/fd_strip_and_rewriters.hpp").read_text(encoding="utf-8")
    fd_cpp = (PROJECT_ROOT / "extension/src/planner/fd_strip_and_rewriters.cpp").read_text(encoding="utf-8")
    selectors = (
        PROJECT_ROOT / "extension/src/optimizer/physical/cost_selectors/agg_and_fusion_selectors.cpp"
    ).read_text(encoding="utf-8")
    post_opt = (PROJECT_ROOT / "extension/src/planner/gpu_post_optimizer.cpp").read_text(encoding="utf-8")

    assert '#include "executor/ops_window_partitioned.hpp"' in ops_special
    assert "kTriedComposite" not in agg_sink
    assert "NodeHasAnyDistinctAgg" not in agg_sink
    assert "TryMatchCompositeCountDistinctAggPlan" not in ops_special
    assert "PackTwoFieldStructToU64OnGpu" not in ops_special
    assert "AnyCompositeExprContainsError" not in ops_special
    assert "retry_where" not in ops_special

    m_exec = re.search(
        r"DeviceTable ExecuteStampedCompositeCountDistinctAgg\(.*?\n\}\n",
        ops_special,
        re.S,
    )
    assert m_exec is not None, "Missing ExecuteStampedCompositeCountDistinctAgg in ops_agg_special.cpp"
    assert not re.search(r"\b(?:try|catch)\b", m_exec.group(0)), m_exec.group(0)
    assert "CanonicalFuncName" not in m_exec.group(0), m_exec.group(0)

    m_case = re.search(r"case AggDispatchKind::CompositeCountDistinct:(.*?)case AggDispatchKind::", agg_sink, re.S)
    assert m_case is not None, "Missing CompositeCountDistinct switch case in agg_sink.cpp"
    assert "ExecuteDirectByDispatch" not in m_case.group(1), m_case.group(1)

    m_resolve = re.search(
        r"AggDispatchKind ResolveAggDispatch\(.*?\n\}\n",
        agg_sink,
        re.S,
    )
    assert m_resolve is not None, "Missing ResolveAggDispatch in agg_sink.cpp"
    assert "comp_dist_ok" not in m_resolve.group(0), m_resolve.group(0)
    assert re.search(
        r"if\s*\(\s*phys_plan\.agg_dispatch\s*==\s*AggDispatchKind::CompositeCountDistinct\s*\)\s*\{\s*return\s+AggDispatchKind::CompositeCountDistinct;",
        m_resolve.group(0),
        re.S,
    ), "ResolveAggDispatch must route stamped CompositeCountDistinct directly without candidate-chain fallthrough"
    pos_comp_disp = m_resolve.group(0).find("phys_plan.agg_dispatch == AggDispatchKind::CompositeCountDistinct")
    pos_has_fv = m_resolve.group(0).find("if (has_fv)")
    assert pos_comp_disp != -1 and pos_has_fv != -1 and pos_comp_disp < pos_has_fv, (
        "ResolveAggDispatch must dispatch stamped mandatory CompositeCountDistinct before forced_variant branching"
    )

    m_build_prebuilt = re.search(
        r"BuildPrebuiltCompositeCountDistinctPlan\(const ExecNode &node\)\s*\{.*?\n\}\n",
        fd_cpp,
        re.S,
    )
    assert m_build_prebuilt is not None, "Missing BuildPrebuiltCompositeCountDistinctPlan in fd_strip_and_rewriters.cpp"
    assert not re.search(r"\b(?:try|catch)\b", m_build_prebuilt.group(0)), (
        "BuildPrebuiltCompositeCountDistinctPlan must not swallow exceptions via try/catch"
    )
    assert re.search(
        r"if\s*\(\s*!TryMatchCompositeCountDistinctAggPlan\(node,\s*false,\s*\*direct\)\s*\)\s*\{\s*return\s+nullptr;\s*\}",
        m_build_prebuilt.group(0),
        re.S,
    ), "BuildPrebuiltCompositeCountDistinctPlan must never publish a bundle without a valid direct plan"

    assert "eval_struct_expr" in fd_hpp and "eval_struct_expr" in fd_cpp and "eval_struct_expr" in agg_sink
    assert (
        "normalized_comp_indices" in fd_hpp
        and "normalized_comp_indices" in fd_cpp
        and "normalized_comp_indices" in agg_sink
    )
    assert "IsForcedVariantCompatibleWithMandatoryComposite" in fd_hpp
    assert "IsForcedVariantCompatibleWithMandatoryComposite" in fd_cpp
    assert "IsForcedVariantCompatibleWithMandatoryComposite" in selectors
    assert "IsForcedVariantCompatibleWithMandatoryComposite" in post_opt
    assert "IsForcedVariantCompatibleWithMandatoryComposite" in agg_sink

    assert re.search(
        r"prebuilt_scalar_dict_plan;\s*(?://[^\n]*\n\s*)*std::shared_ptr<const void>\s+prebuilt_composite_distinct_plan;",
        exec_ir,
    ), "prebuilt_composite_distinct_plan must sit directly beside prebuilt_scalar_dict_plan"

    assert "BuildPrebuiltCompositeCountDistinctPlan" in selectors
    assert "ordinary_dispatch" in fd_hpp and "ordinary_dispatch" in agg_sink
    assert "condition_policy::NeedsActiveRows" in fd_cpp
    assert "requires_active_rows" in fd_hpp and "requires_active_rows" in fd_cpp
    assert "agg_zero_on_empty" in fd_hpp and "agg_zero_on_empty" in fd_cpp
    assert "NormalizedDenseIdSinglePass" in fd_hpp and "NormalizedDenseIdSinglePass" in fd_cpp
    assert "NormalizedDenseIdSinglePass" in agg_sink
    assert "has_temporal_group_key" in fd_hpp and "has_temporal_group_key" in fd_cpp
    assert "has_temporal_comp_field" in fd_hpp and "has_temporal_comp_field" in fd_cpp
    assert "requires_key_normalization" in fd_hpp and "requires_key_normalization" in fd_cpp
    assert "BuildMandatoryCompositeCountDistinctPlan" in fd_hpp
    assert "BuildMandatoryCompositeCountDistinctPlan" in fd_cpp
    assert "BuildMandatoryCompositeCountDistinctPlan" in post_opt

    m_post_off = re.search(
        r"if\s*\(\s*IsPostOptDisabledByEnv\(\)\s*\)\s*\{(.*?)\n\s*\}",
        post_opt,
        re.S,
    )
    assert m_post_off is not None, "Missing IsPostOptDisabledByEnv branch in gpu_post_optimizer.cpp"
    post_off_body = m_post_off.group(1)
    p_clear = post_off_body.find("ClearPrebuiltAggRewritesRecursive")
    p_mand = post_off_body.find("AttachMandatoryCompositeDistinctPlansRecursive")
    p_comp = post_off_body.find("CompilePhysicalExprPlansForTree")
    assert p_clear != -1 and p_mand != -1 and p_comp != -1 and p_clear < p_mand < p_comp, (
        "Post-opt disabled path must bind mandatory composite normalization after clearing optional rewrites and before compiling expressions"
    )

    m_norm_struct = re.search(
        r"EncodeNormalizedStructDistinctKeyOnGpu\(.*?\n\}\n",
        comp_keys,
        re.S,
    )
    assert m_norm_struct is not None, "Missing EncodeNormalizedStructDistinctKeyOnGpu in composite_keys.hpp"
    assert "RankCompositeKeys" in m_norm_struct.group(0), m_norm_struct.group(0)
    assert "AssignCompositeGroupIdsHash" not in m_norm_struct.group(0), m_norm_struct.group(0)

    m_norm_agg = re.search(
        r"else\s+if\s*\(\s*single_pass_cp->mode\s*==\s*CompositeCountDistinctMode::NormalizedDenseIdSinglePass\s*\)\s*\{(.*?)Unexpected CompositeCountDistinctMode",
        agg_sink,
        re.S,
    )
    assert m_norm_agg is not None, "Missing NormalizedDenseIdSinglePass branch in agg_sink.cpp"
    assert "EncodeNormalizedStructDistinctKeyOnGpu" in m_norm_agg.group(1), m_norm_agg.group(1)
    assert "RankCompositeKeys" in m_norm_agg.group(1), m_norm_agg.group(1)
    assert "AssignCompositeGroupIdsHash" not in m_norm_agg.group(1), m_norm_agg.group(1)

    m_fmask = re.search(
        r"if\s*\(\s*input\.has_filter_bitmask\s*\)\s*\{\s*bool\s+need_compact\s*=\s*false;\s*if\s*\(\s*single_pass_cp\s*!=\s*nullptr\s*\)\s*\{\s*need_compact\s*=\s*single_pass_cp->requires_active_rows;\s*\}\s*else\s*\{",
        agg_sink,
        re.S,
    )
    assert m_fmask is not None, "agg_sink.cpp must skip AST scan under input.has_filter_bitmask when single_pass_cp is stamped"

    m_match = re.search(
        r"bool TryMatchCompositeCountDistinctAggPlan\(.*?\n\}\n",
        fd_cpp,
        re.S,
    )
    assert m_match is not None, "Missing TryMatchCompositeCountDistinctAggPlan in fd_strip_and_rewriters.cpp"
    match_body = m_match.group(0)
    pos_needs = match_body.find("NeedsActiveRows(*comp_fields[i])")
    pos_temp = match_body.find("HasTemporalKeyLeafLocal(comp_fields[i]->return_type)")
    pos_move = match_body.find("std::move(comp_fields)")
    assert pos_needs != -1 and pos_temp != -1 and pos_move != -1 and pos_needs < pos_move and pos_temp < pos_move, (
        "requires_active_rows and temporal-leaf checks must inspect comp_fields before any std::move(comp_fields)"
    )


_SETUP_SQL = """
CREATE TABLE comp_t AS
SELECT
    i::INTEGER AS id,
    (i % 5)::INTEGER AS g,
    CASE WHEN i % 7 = 0 THEN NULL
         WHEN i % 7 = 1 THEN (-32768)::SMALLINT
         WHEN i % 7 = 2 THEN (-1)::SMALLINT
         ELSE ((i % 9) - 4)::SMALLINT END AS s16_a,
    CASE WHEN i % 5 = 0 THEN NULL
         WHEN i % 5 = 1 THEN (-32768)::SMALLINT
         ELSE ((i % 7) - 3)::SMALLINT END AS s16_b,
    CASE WHEN i % 6 = 0 THEN NULL
         WHEN i % 6 = 1 THEN (-2147483648)::INTEGER
         ELSE ((i % 13) - 6)::INTEGER END AS i32_a,
    CASE WHEN i % 4 = 0 THEN NULL
         ELSE ((i % 11) - 5)::INTEGER END AS i32_b,
    CASE WHEN i % 8 = 0 THEN NULL
         WHEN i % 3 = 0 THEN DATE '1960-01-01' + (i % 10)::INTEGER
         ELSE DATE '2024-06-01' + (i % 10)::INTEGER END AS dt,
    CASE WHEN i % 9 = 0 THEN NULL ELSE (i % 2 = 0) END AS flag,
    CASE i % 5 WHEN 0 THEN NULL WHEN 1 THEN '' WHEN 2 THEN 'alpha' WHEN 3 THEN 'beta' ELSE 'gamma' END AS txt,
    ((i % 23) - 10)::BIGINT * 1000000000::BIGINT AS big_v,
    (((i % 19) - 9)::DECIMAL(10, 2) / 4::DECIMAL(10, 2))::DECIMAL(10, 2) AS dec_v,
    ((i % 29) - 14)::DOUBLE * 1024.0::DOUBLE + 0.125::DOUBLE AS flt_v,
    CASE WHEN i % 3 = 0 THEN 1000000000000.0::DOUBLE
         WHEN i % 3 = 1 THEN -1000000000000.0::DOUBLE
         ELSE 0.125::DOUBLE END AS flt_cancel,
    CASE WHEN i % 8 = 0 THEN NULL
         WHEN i % 4 = 1 THEN CAST('-0.0' AS DOUBLE)
         WHEN i % 4 = 2 THEN CAST('0.0' AS DOUBLE)
         WHEN i % 8 = 3 THEN CAST('NaN' AS DOUBLE)
         ELSE ((i % 5) - 2)::DOUBLE END AS flt_zero,
    CASE WHEN i % 10 = 0 THEN NULL
         WHEN i % 2 = 0 THEN INTERVAL '1 day'
         ELSE INTERVAL '24 hours' END AS iv,
    CASE WHEN i % 10 = 0 THEN NULL
         WHEN i % 2 = 0 THEN INTERVAL '1 day'
         ELSE INTERVAL '2 days' END AS iv_k,
    CASE WHEN i % 11 = 0 THEN NULL
         WHEN i % 2 = 0 THEN TIMETZ '12:00:00+02:00'
         ELSE TIMETZ '10:00:00+00:00' END AS ttz,
    CASE WHEN i % 11 = 0 THEN NULL
         WHEN i % 2 = 0 THEN TIMETZ '08:30:00+02:00'
         ELSE TIMETZ '14:15:00-03:00' END AS ttz_k,
    CASE WHEN i % 4 = 0 THEN 0::INTEGER ELSE (i % 4)::INTEGER END AS nz,
    struct_pack(x := CASE WHEN i % 5 = 0 THEN NULL ELSE (i % 7)::INTEGER END,
                y := CASE WHEN i % 3 = 0 THEN NULL ELSE (i % 4)::INTEGER END) AS stored_s
FROM range(257) AS t(i);
CREATE TABLE comp_allow AS
SELECT id FROM comp_t WHERE i32_a IS NULL OR i32_a > -1000;
CREATE TABLE comp_allow_s16 AS
SELECT id FROM comp_t WHERE s16_a IS NULL OR s16_a > -32768;
"""


# (name, sql, expected_dispatch):
#   - str: exact expected `agg_dispatch` in `tenzza_last_profile_json()`
#   - dict: structured profile check when another operator (e.g. SEMI JOIN) is primary
#   - None: must NOT dispatch to `CompositeCountDistinct` (ordinary route)
_CASES: list[tuple[str, str, str | dict[str, Any] | None]] = [
    # Plain DISTINCT must NEVER stamp CompositeCountDistinct
    ("plain_ungrouped", "SELECT count(DISTINCT i32_a) FROM comp_t", None),
    ("plain_grouped_mixed", "SELECT g, count(DISTINCT i32_a), sum(big_v), min(txt) FROM comp_t GROUP BY g ORDER BY g", None),
    ("plain_filter", "SELECT g, count(DISTINCT txt) FILTER (WHERE nz <> 0) FROM comp_t GROUP BY g ORDER BY g", None),

    # Ungrouped composite (UngroupedSingleStage)
    ("comp_ungrouped_row", "SELECT count(DISTINCT row(s16_a, s16_b)) FROM comp_t", "CompositeCountDistinct"),
    ("comp_ungrouped_struct_pack", "SELECT count(DISTINCT struct_pack(a := i32_a, b := txt, c := dt)) FROM comp_t", "CompositeCountDistinct"),
    ("comp_ungrouped_filter",
     "SELECT count(DISTINCT row(s16_a, s16_b)) FILTER (WHERE nz <> 0) FROM comp_t", "CompositeCountDistinct"),
    ("comp_ungrouped_where_error_guard",
     "SELECT count(DISTINCT row(CAST(CASE WHEN nz = 0 THEN 'bad' ELSE nz::VARCHAR END AS SMALLINT), s16_a)) FROM comp_t WHERE nz <> 0", "CompositeCountDistinct"),
    ("comp_ungrouped_empty", "SELECT count(DISTINCT row(s16_a, s16_b)) FROM comp_t WHERE id < 0", "CompositeCountDistinct"),
    ("comp_ungrouped_proj", "SELECT count(DISTINCT p) FILTER (WHERE nz <> 0) FROM (SELECT row(i32_a, txt) AS p, nz FROM comp_t) sub", "CompositeCountDistinct"),
    ("comp_ungrouped_temporal", "SELECT count(DISTINCT row(iv, ttz)) FROM comp_t", "CompositeCountDistinct"),
    ("comp_ungrouped_nested_temporal", "SELECT count(DISTINCT row(row(iv, flt_zero), ttz)) FROM comp_t", "CompositeCountDistinct"),
    ("comp_ungrouped_proj_temporal", "SELECT count(DISTINCT p) FROM (SELECT row(iv, ttz) AS p FROM comp_t) sub", "CompositeCountDistinct"),
    ("comp_ungrouped_nested_struct", "SELECT count(DISTINCT row(row(s16_a, txt), dt)) FROM comp_t", "CompositeCountDistinct"),

    # Statically packable 2-field composite (PackedTwoFieldSinglePass)
    ("comp_pack_16_16_grouped_float_sum",
     "SELECT g, count(DISTINCT row(s16_a, s16_b)), sum(flt_v), avg(flt_v), count(*) FROM comp_t GROUP BY g ORDER BY g", "CompositeCountDistinct"),
    ("comp_pack_32_16_filter_and_sib_distinct",
     "SELECT g, count(DISTINCT row(i32_a, s16_b)) FILTER (WHERE nz <> 0), count(DISTINCT txt) FROM comp_t GROUP BY g ORDER BY g", "CompositeCountDistinct"),
    ("comp_pack_date_bool_float_sum",
     "SELECT g, count(DISTINCT row(dt, flag)), sum(flt_v) FROM comp_t GROUP BY g ORDER BY g", "CompositeCountDistinct"),
    ("comp_pack_date_bool_with_struct_min",
     "SELECT g, count(DISTINCT row(dt, flag)), min(row(dt, flag)) FROM comp_t GROUP BY g ORDER BY g", "CompositeCountDistinct"),
    ("comp_pack_ungrouped_multi_empty",
     "SELECT count(DISTINCT row(s16_a, flag)), sum(flt_v) FROM comp_t WHERE id < 0", "CompositeCountDistinct"),
    ("comp_pack_where_error_guard",
     "SELECT g, count(DISTINCT row(CAST(CASE WHEN nz = 0 THEN 'bad' ELSE nz::VARCHAR END AS SMALLINT), s16_b)), sum(flt_v) FROM comp_t WHERE nz <> 0 GROUP BY g ORDER BY g", "CompositeCountDistinct"),

    # GPU-only normalized dense-GID single-pass (mixed temporal + floating/filter siblings)
    ("comp_norm_dense_iv_float_sum",
     "SELECT g, count(DISTINCT row(iv, i32_a)), sum(flt_v) FROM comp_t GROUP BY g ORDER BY g", "CompositeCountDistinct"),
    ("comp_norm_dense_ttz_float_sum",
     "SELECT g, count(DISTINCT row(ttz, i32_a)), sum(flt_v), avg(flt_v) FROM comp_t GROUP BY g ORDER BY g", "CompositeCountDistinct"),
    ("comp_norm_dense_iv_ttz_cancel_float",
     "SELECT g, count(DISTINCT row(iv, ttz)), sum(flt_cancel), sum(flt_v) FROM comp_t GROUP BY g ORDER BY g", "CompositeCountDistinct"),
    ("comp_norm_dense_iv_filter_float",
     "SELECT g, count(DISTINCT row(iv, i32_a)) FILTER (WHERE nz <> 0), sum(flt_cancel) FROM comp_t GROUP BY g ORDER BY g", "CompositeCountDistinct"),
    ("comp_norm_dense_iv_proj_float",
     "SELECT g, count(DISTINCT p), sum(flt_cancel) FROM (SELECT g, row(iv, i32_a) AS p, flt_cancel FROM comp_t) sub GROUP BY g ORDER BY g", "CompositeCountDistinct"),
    ("comp_norm_dense_nested_iv_float",
     "SELECT g, count(DISTINCT row(row(iv, s16_a), i32_a)), sum(flt_cancel) FROM comp_t GROUP BY g ORDER BY g", "CompositeCountDistinct"),
    ("comp_norm_dense_iv_empty_float",
     "SELECT g, count(DISTINCT row(iv, i32_a)), sum(flt_v) FROM comp_t WHERE id < 0 GROUP BY g ORDER BY g", "CompositeCountDistinct"),
    ("comp_norm_dense_ungrouped_iv_float",
     "SELECT count(DISTINCT row(iv, i32_a)), sum(flt_cancel) FROM comp_t", "CompositeCountDistinct"),
    ("comp_norm_dense_where_error_guard",
     "SELECT g, count(DISTINCT row(iv, CAST(CASE WHEN nz = 0 THEN 'bad' ELSE nz::VARCHAR END AS INTEGER))), sum(flt_cancel) FROM comp_t WHERE nz <> 0 GROUP BY g ORDER BY g", "CompositeCountDistinct"),
    # Rank-key semantic preservation: NULLs, signed zeros (-0.0 == +0.0), NaN == NaN, temporal equivalences
    ("comp_norm_dense_nulls_signed_zero_nan",
     "SELECT g, count(DISTINCT row(iv, flt_zero)), sum(flt_cancel) FROM comp_t GROUP BY g ORDER BY g", "CompositeCountDistinct"),
    ("comp_norm_dense_nested_signed_zero_nan",
     "SELECT g, count(DISTINCT row(row(iv, flt_zero), ttz)), sum(flt_cancel) FROM comp_t GROUP BY g ORDER BY g", "CompositeCountDistinct"),
    # Mixed temporal group key + temporal composite field + floating SUM (original order, normalized group key, deterministic GPU composite IDs)
    ("comp_norm_dense_iv_group_ttz_float_sum",
     "SELECT count(DISTINCT row(ttz, i32_a)), sum(flt_v) FROM comp_t GROUP BY iv ORDER BY 1, 2", "CompositeCountDistinct"),
    ("comp_norm_dense_ttz_group_iv_cancel_float",
     "SELECT count(DISTINCT row(iv, i32_a)), sum(flt_cancel), avg(flt_v) FROM comp_t GROUP BY ttz ORDER BY 1, 2, 3", "CompositeCountDistinct"),
    ("comp_norm_dense_mixed_group_iv_nested_ttz_float",
     "SELECT g, count(DISTINCT row(row(ttz, flt_zero), i32_a)), sum(flt_cancel) FROM comp_t GROUP BY g, iv ORDER BY 1, 2, 3", "CompositeCountDistinct"),
    ("comp_norm_dense_iv_group_ttz_filter_float",
     "SELECT count(DISTINCT row(ttz, i32_a)) FILTER (WHERE nz <> 0), sum(flt_v) FROM comp_t GROUP BY iv ORDER BY 1, 2", "CompositeCountDistinct"),
    ("comp_norm_dense_iv_group_ttz_topn",
     "SELECT count(DISTINCT row(ttz, i32_a)) AS c, sum(flt_v) AS s FROM comp_t GROUP BY iv ORDER BY s DESC, c DESC LIMIT 2", "CompositeCountDistinct"),
    # Multi-distinct-struct pairs (temporal + ordinary non-temporal sibling, and multi-temporal)
    ("comp_norm_dense_mixed_pair_direct",
     "SELECT g, count(DISTINCT row(iv, i32_a)), count(DISTINCT row(i32_a, i32_b)) FROM comp_t GROUP BY g ORDER BY g", "CompositeCountDistinct"),
    ("comp_norm_dense_mixed_pair_proj",
     "SELECT g, count(DISTINCT p), count(DISTINCT q) FROM (SELECT g, row(iv, i32_a) AS p, row(i32_a, i32_b) AS q FROM comp_t) s GROUP BY g ORDER BY g", "CompositeCountDistinct"),
    ("comp_norm_dense_mixed_pair_reversed_float",
     "SELECT g, count(DISTINCT q), count(DISTINCT p), sum(flt_cancel) FROM (SELECT g, row(iv, i32_a) AS p, row(i32_a, i32_b) AS q, flt_cancel FROM comp_t) s GROUP BY g ORDER BY g", "CompositeCountDistinct"),
    ("comp_norm_dense_multi_temporal_direct",
     "SELECT g, count(DISTINCT row(iv, i32_a)), count(DISTINCT row(ttz, i32_b)), sum(flt_cancel) FROM comp_t GROUP BY g ORDER BY g", "CompositeCountDistinct"),
    ("comp_norm_dense_multi_temporal_proj_chain2_and_ordinary",
     "SELECT g, count(DISTINCT p), count(DISTINCT r), count(DISTINCT q), sum(flt_cancel) FROM (SELECT g, p, r, q, flt_cancel FROM (SELECT g, row(iv, i32_a) AS p, row(ttz, flt_zero) AS r, row(i32_a, i32_b) AS q, flt_cancel FROM comp_t) s1) s2 GROUP BY g ORDER BY g", "CompositeCountDistinct"),
    ("comp_norm_dense_multi_temporal_dup_filter_nullable_typed_null",
     "SELECT g, count(DISTINCT row(iv, i32_a)), count(DISTINCT row(iv, i32_a)) FILTER (WHERE nz <> 0), count(DISTINCT CASE WHEN nz = 0 THEN NULL ELSE row(ttz, flt_zero) END), count(DISTINCT CAST(NULL AS STRUCT(a INTERVAL, b INTEGER))), count(DISTINCT row(i32_a, i32_b)) FILTER (WHERE nz <> 0), sum(flt_cancel) FROM comp_t GROUP BY g ORDER BY g", "CompositeCountDistinct"),
    ("comp_norm_dense_multi_temporal_group_iv_float",
     "SELECT count(DISTINCT row(iv, i32_a)), count(DISTINCT row(ttz, i32_b)), count(DISTINCT row(i32_a, i32_b)), sum(flt_cancel) FROM comp_t GROUP BY iv ORDER BY 1, 2, 3, 4", "CompositeCountDistinct"),
    ("comp_norm_dense_ungrouped_multi_temporal_pair",
     "SELECT count(DISTINCT row(iv, i32_a)), count(DISTINCT row(ttz, i32_b)), count(DISTINCT row(i32_a, i32_b)), sum(flt_cancel) FROM comp_t", "CompositeCountDistinct"),
    ("comp_norm_dense_multi_temporal_where_error_guard",
     "SELECT g, count(DISTINCT row(iv, i32_a)), count(DISTINCT row(ttz, CAST(CASE WHEN nz = 0 THEN 'bad' ELSE nz::VARCHAR END AS INTEGER))), sum(flt_cancel) FROM comp_t WHERE nz <> 0 GROUP BY g ORDER BY g", "CompositeCountDistinct"),
    ("comp_norm_dense_iv_k_proj_ttz_float",
     "SELECT iv_k, count(DISTINCT row(ttz, i32_a)), sum(flt_v) FROM comp_t GROUP BY iv_k ORDER BY iv_k NULLS LAST", "ExtendedOrGroupingSets"),
    # WHERE-filtered fallible composite field with lazy filter_bitmask (SEMI JOIN) while all other expressions are safe.
    # For the ungrouped SEMI JOIN shape, COMPARISON_JOIN is the primary cost-scored operator in profile JSON
    # (so profile exposes join_dispatch and both AGGREGATE + COMPARISON_JOIN nodes rather than top-level agg_dispatch).
    ("comp_ungrouped_masked_fallible_field_only",
     "SELECT count(DISTINCT row(abs(s16_a), s16_b)) FROM comp_t WHERE id IN (SELECT id FROM comp_allow_s16)",
     {"nodes": ("AGGREGATE", "COMPARISON_JOIN"), "require_join_dispatch": True}),
    ("comp_pack_masked_fallible_field_only",
     "SELECT g, count(DISTINCT row(CAST(i32_a AS SMALLINT), s16_b)), sum(flt_v) FROM comp_t WHERE id IN (SELECT id FROM comp_allow) GROUP BY g ORDER BY g", "CompositeCountDistinct"),
    ("comp_norm_dense_masked_fallible_field_only",
     "SELECT g, count(DISTINCT row(iv, CAST(i32_a AS SMALLINT))), sum(flt_cancel) FROM comp_t WHERE id IN (SELECT id FROM comp_allow) GROUP BY g ORDER BY g", "CompositeCountDistinct"),
    ("comp_rollup_masked_fallible_field_only",
     "SELECT g, count(DISTINCT row(CAST(i32_a AS SMALLINT), i32_b, txt)), count(*) FROM comp_t WHERE id IN (SELECT id FROM comp_allow) GROUP BY g ORDER BY g", "CompositeCountDistinct"),
    ("comp_rollup_peeled_masked_fallible_field_only",
     "SELECT g, count(DISTINCT p), count(*) FROM (SELECT g, row(CAST(i32_a AS SMALLINT), i32_b, txt) AS p FROM comp_t WHERE id IN (SELECT id FROM comp_allow)) sub GROUP BY g ORDER BY g", "CompositeCountDistinct"),
    # Independent simple filtered scans (no join) with fallible composite fields verifying active-row compaction + CompositeCountDistinct dispatch
    ("comp_ungrouped_filtered_scan_fallible_field_only",
     "SELECT count(DISTINCT row(abs(s16_a), s16_b)) FROM comp_t WHERE (id % 7) <> 1",
     {"agg_dispatch": "CompositeCountDistinct", "nodes": ("AGGREGATE",), "forbid_nodes": ("COMPARISON_JOIN",)}),
    ("comp_pack_filtered_scan_fallible_field_only",
     "SELECT g, count(DISTINCT row(CAST(i32_a AS SMALLINT), s16_b)), sum(flt_v) FROM comp_t WHERE (id % 6) <> 1 GROUP BY g ORDER BY g",
     {"agg_dispatch": "CompositeCountDistinct", "nodes": ("AGGREGATE",), "forbid_nodes": ("COMPARISON_JOIN",)}),
    ("comp_norm_dense_filtered_scan_fallible_field_only",
     "SELECT g, count(DISTINCT row(iv, CAST(i32_a AS SMALLINT))), sum(flt_cancel) FROM comp_t WHERE (id % 6) <> 1 GROUP BY g ORDER BY g",
     {"agg_dispatch": "CompositeCountDistinct", "nodes": ("AGGREGATE",), "forbid_nodes": ("COMPARISON_JOIN",)}),
    ("comp_rollup_filtered_scan_fallible_field_only",
     "SELECT g, count(DISTINCT row(CAST(i32_a AS SMALLINT), i32_b, txt)), count(*) FROM comp_t WHERE (id % 6) <> 1 GROUP BY g ORDER BY g",
     {"agg_dispatch": "CompositeCountDistinct", "nodes": ("AGGREGATE",), "forbid_nodes": ("COMPARISON_JOIN",)}),
    ("comp_rollup_peeled_filtered_scan_fallible_field_only",
     "SELECT g, count(DISTINCT p), count(*) FROM (SELECT g, row(CAST(i32_a AS SMALLINT), i32_b, txt) AS p FROM comp_t WHERE (id % 6) <> 1) sub GROUP BY g ORDER BY g",
     {"agg_dispatch": "CompositeCountDistinct", "nodes": ("AGGREGATE",), "forbid_nodes": ("COMPARISON_JOIN",)}),

    # TwoStageRollup (non-packable 2-field / 3-field with order-safe exact siblings)
    ("comp_rollup_32_32_dec_sum",
     "SELECT g, count(DISTINCT row(i32_a, i32_b)), sum(dec_v), sum(big_v), min(txt), max(i32_a), count(*) FROM comp_t GROUP BY g ORDER BY g", "CompositeCountDistinct"),
    ("comp_rollup_ungrouped_multi_exact",
     "SELECT count(DISTINCT row(i32_a, txt, big_v)), sum(dec_v), count(txt) FROM comp_t", "CompositeCountDistinct"),
    ("comp_rollup_proj_keep_other_struct",
     "SELECT g, count(DISTINCT p), min(other_s) FROM (SELECT g, row(i32_a, i32_b) AS p, row(s16_a, txt) AS other_s FROM comp_t) sub GROUP BY g ORDER BY g", "CompositeCountDistinct"),
    ("comp_rollup_proj_shared_slot",
     "SELECT g, count(DISTINCT p), min(p) FROM (SELECT g, row(i32_a, i32_b) AS p FROM comp_t) sub GROUP BY g ORDER BY g", "CompositeCountDistinct"),
    ("comp_rollup_temporal_norm_group",
     "SELECT count(DISTINCT row(i32_a, i32_b)), count(*) FROM comp_t GROUP BY iv ORDER BY 1, 2", "CompositeCountDistinct"),
    ("comp_rollup_timetz_norm_group",
     "SELECT count(DISTINCT row(i32_a, i32_b)), sum(big_v) FROM comp_t GROUP BY ttz ORDER BY 1, 2", "CompositeCountDistinct"),
    # Temporal group OUTPUT uses ExtendedOrGroupingSets in both DS=0 and DS=1
    ("comp_rollup_temporal_group_key",
     "SELECT iv_k, count(DISTINCT row(i32_a, i32_b)), count(*) FROM comp_t GROUP BY iv_k ORDER BY iv_k NULLS LAST", "ExtendedOrGroupingSets"),
    ("comp_rollup_timetz_group_key",
     "SELECT ttz_k, count(DISTINCT row(i32_a, i32_b)), sum(big_v) FROM comp_t GROUP BY ttz_k ORDER BY ttz_k NULLS LAST", "ExtendedOrGroupingSets"),
    ("comp_rollup_grouped_empty",
     "SELECT g, count(DISTINCT row(i32_a, i32_b)), sum(dec_v) FROM comp_t WHERE id < 0 GROUP BY g ORDER BY g", "CompositeCountDistinct"),

    # Caller override / HAVING min_group_count / TopN-over-Agg / peeled-proj TopN paths
    ("comp_pack_having_min_cnt",
     "SELECT g, count(DISTINCT row(s16_a, s16_b)), count(*) FROM comp_t GROUP BY g HAVING count(*) >= 50 ORDER BY g", "CompositeCountDistinct"),
    ("comp_rollup_having_min_cnt",
     "SELECT g, count(DISTINCT row(i32_a, i32_b)), count(*) FROM comp_t GROUP BY g HAVING count(*) >= 50 ORDER BY g", "CompositeCountDistinct"),
    ("comp_norm_dense_having_min_cnt",
     "SELECT g, count(DISTINCT row(iv, i32_a)), count(*), sum(flt_cancel) FROM comp_t GROUP BY g HAVING count(*) >= 50 ORDER BY g", "CompositeCountDistinct"),
    ("comp_pack_topn_over_agg",
     "SELECT g, count(DISTINCT row(s16_a, s16_b)) AS c, count(*) AS n FROM comp_t GROUP BY g ORDER BY n DESC, g ASC LIMIT 3", "CompositeCountDistinct"),
    ("comp_rollup_topn_over_agg",
     "SELECT g, count(DISTINCT row(i32_a, i32_b)) AS c, count(*) AS n FROM comp_t GROUP BY g ORDER BY n DESC, g ASC LIMIT 3", "CompositeCountDistinct"),
    ("comp_rollup_proj_topn_over_agg",
     "SELECT g, count(DISTINCT p) AS c, count(*) AS n FROM (SELECT g, row(i32_a, i32_b) AS p FROM comp_t) sub GROUP BY g ORDER BY n DESC, g ASC LIMIT 3", "CompositeCountDistinct"),

    # Ineligible composite shapes must route to ordinary implementation from outset
    ("inelig_32_32_float_sum",
     "SELECT g, count(DISTINCT row(i32_a, i32_b)), sum(flt_v) FROM comp_t GROUP BY g ORDER BY g", None),
    ("inelig_32_32_grouped_filter",
     "SELECT g, count(DISTINCT row(i32_a, i32_b)) FILTER (WHERE nz <> 0) FROM comp_t GROUP BY g ORDER BY g", None),
    ("inelig_two_composites",
     "SELECT g, count(DISTINCT row(s16_a, s16_b)), count(DISTINCT row(i32_a, i32_b)) FROM comp_t GROUP BY g ORDER BY g", None),
    ("inelig_two_composites_proj",
     "SELECT g, count(DISTINCT p), count(DISTINCT q) FROM (SELECT g, row(s16_a, s16_b) AS p, row(i32_a, i32_b) AS q FROM comp_t) s GROUP BY g ORDER BY g", None),
    ("inelig_stored_struct_col",
     "SELECT g, count(DISTINCT stored_s), sum(big_v) FROM comp_t GROUP BY g ORDER BY g", None),
]

# Unordered LIMIT-over-Agg cases (reach window_sort_setop_sink.cpp:535 with override_opts)
_UNORDERED_LIMIT_CASES: list[tuple[str, str, str]] = [
    (
        "comp_pack_unordered_limit",
        "SELECT g, count(DISTINCT row(s16_a, s16_b)), sum(flt_v) FROM comp_t GROUP BY g LIMIT 3",
        "SELECT g, count(DISTINCT row(s16_a, s16_b)), sum(flt_v) FROM comp_t GROUP BY g",
    ),
    (
        "comp_rollup_unordered_limit",
        "SELECT g, count(DISTINCT row(i32_a, i32_b)), sum(dec_v) FROM comp_t GROUP BY g LIMIT 3",
        "SELECT g, count(DISTINCT row(i32_a, i32_b)), sum(dec_v) FROM comp_t GROUP BY g",
    ),
    (
        "comp_norm_dense_unordered_limit",
        "SELECT g, count(DISTINCT row(iv, i32_a)), sum(flt_cancel) FROM comp_t GROUP BY g LIMIT 3",
        "SELECT g, count(DISTINCT row(iv, i32_a)), sum(flt_cancel) FROM comp_t GROUP BY g",
    ),
]

# Strict SQL aggregate FILTER negative regressions: argument conversion errors must throw
# ConversionException under FILTER (unlike WHERE which excludes rows before argument eval).
_STRICT_FILTER_ERROR_CASES: list[tuple[str, str]] = [
    (
        "strict_filter_ungrouped_bad_cast",
        "SELECT count(DISTINCT row(CAST(CASE WHEN nz = 0 THEN 'bad' ELSE nz::VARCHAR END AS SMALLINT), s16_a)) FILTER (WHERE nz <> 0) FROM comp_t",
    ),
    (
        "strict_filter_with_passing_where_bad_cast",
        "SELECT count(DISTINCT row(CAST(CASE WHEN nz = 0 THEN 'bad' ELSE nz::VARCHAR END AS SMALLINT), s16_a)) FILTER (WHERE nz <> 0) FROM comp_t WHERE id >= 0",
    ),
    (
        "strict_filter_packed_grouped_bad_cast",
        "SELECT g, count(DISTINCT row(CAST(CASE WHEN nz = 0 THEN 'bad' ELSE nz::VARCHAR END AS SMALLINT), s16_b)) FILTER (WHERE nz <> 0), sum(flt_v) FROM comp_t GROUP BY g ORDER BY g",
    ),
    (
        "strict_filter_norm_dense_grouped_bad_cast",
        "SELECT g, count(DISTINCT row(iv, CAST(CASE WHEN nz = 0 THEN 'bad' ELSE nz::VARCHAR END AS INTEGER))) FILTER (WHERE nz <> 0), sum(flt_cancel) FROM comp_t GROUP BY g ORDER BY g",
    ),
    (
        "strict_filter_multi_temporal_bad_cast",
        "SELECT g, count(DISTINCT row(iv, i32_a)), count(DISTINCT row(ttz, CAST(CASE WHEN nz = 0 THEN 'bad' ELSE nz::VARCHAR END AS INTEGER))) FILTER (WHERE nz <> 0), sum(flt_cancel) FROM comp_t GROUP BY g ORDER BY g",
    ),
]


@pytest.mark.parametrize("disable_spec", [False, True])
def test_composite_count_distinct_parity_and_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, disable_spec: bool
) -> None:
    device = _detect_gpu()
    if not device:
        pytest.skip("GPU required")

    db = str(tmp_path / "comp_distinct.duckdb")
    with duckdb.connect(db, config={"threads": 2}) as writer:
        writer.execute(_SETUP_SQL)
    with duckdb.connect(db, read_only=True, config={"threads": 2}) as cpu:
        expected = {name: cpu.execute(sql).fetchall() for name, sql, _ in _CASES}
        expected_full_maps = {
            name: {row[0]: row for row in cpu.execute(full_sql).fetchall()}
            for name, _, full_sql in _UNORDERED_LIMIT_CASES
        }

    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1" if disable_spec else "0")
    monkeypatch.setenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", "1")
    monkeypatch.delenv("TENZZA_DISABLE_POST_OPT", raising=False)

    with tenzza.connect(db, mode="gpu", device=device, require_native=True, read_only=True, cpu_threads=2) as con:
        con.execute("SET tenzza_profile = true")
        con.execute(f"SET tenzza_disable_specializations = {'true' if disable_spec else 'false'}")
        for name, sql, expect_disp in _CASES:
            ctx = f"ds={int(disable_spec)}/{name}"
            got = con.execute(sql).fetchall()
            _assert_native_zero_host(con, ctx)
            _assert_rows_equal(got, expected[name], ctx)
            prof = _last_profile(con)
            if isinstance(expect_disp, dict):
                ops = _profile_node_ops(prof)
                for req_op in expect_disp.get("nodes", ()):
                    assert req_op in ops, f"{ctx}: missing node {req_op!r} in {sorted(ops)}"
                for bad_op in expect_disp.get("forbid_nodes", ()):
                    assert bad_op not in ops, f"{ctx}: unexpected node {bad_op!r} in {sorted(ops)}"
                if expect_disp.get("require_join_dispatch"):
                    jdisp = str(prof.get("join_dispatch") or "")
                    assert jdisp, f"{ctx}: expected non-empty join_dispatch, got {prof}"
                if "agg_dispatch" in expect_disp:
                    disp = _extract_agg_dispatch(prof)
                    assert disp == expect_disp["agg_dispatch"], (
                        f"{ctx}: expected {expect_disp['agg_dispatch']!r}, got {disp!r}"
                    )
            elif expect_disp is not None:
                disp = _extract_agg_dispatch(prof)
                assert disp == expect_disp, f"{ctx}: expected {expect_disp!r}, got {disp!r}"
            else:
                disp = _extract_agg_dispatch(prof)
                assert disp and disp != "CompositeCountDistinct", (
                    f"{ctx}: unexpected dispatch {disp!r}"
                )

        for name, lim_sql, _ in _UNORDERED_LIMIT_CASES:
            ctx = f"ds={int(disable_spec)}/{name}"
            got = con.execute(lim_sql).fetchall()
            _assert_native_zero_host(con, ctx)
            assert _last_agg_dispatch(con) == "CompositeCountDistinct", ctx
            assert len(got) == 3, f"{ctx}: expected 3 rows, got {len(got)}"
            seen_keys: set[Any] = set()
            full_map = expected_full_maps[name]
            for row in got:
                key = row[0]
                assert key in full_map, f"{ctx}: unexpected group key {key!r}"
                assert key not in seen_keys, f"{ctx}: duplicate group key {key!r}"
                seen_keys.add(key)
                _assert_rows_equal([row], [full_map[key]], f"{ctx}/key={key}")


@pytest.mark.parametrize("disable_spec", [False, True])
def test_composite_count_distinct_strict_filter_conversion_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, disable_spec: bool
) -> None:
    """Paired negative regression: bad cast rejected by WHERE passes, under agg FILTER throws."""
    device = _detect_gpu()
    if not device:
        pytest.skip("GPU required")

    db = str(tmp_path / "comp_strict_filter.duckdb")
    with duckdb.connect(db, config={"threads": 2}) as writer:
        writer.execute(_SETUP_SQL)

    where_positive_sql = (
        "SELECT count(DISTINCT row(CAST(CASE WHEN nz = 0 THEN 'bad' ELSE nz::VARCHAR END AS SMALLINT), s16_a)) "
        "FROM comp_t WHERE nz <> 0"
    )
    with duckdb.connect(db, read_only=True, config={"threads": 2}) as cpu:
        expected_where = cpu.execute(where_positive_sql).fetchall()
        for name, bad_sql in _STRICT_FILTER_ERROR_CASES:
            with pytest.raises(duckdb.ConversionException):
                cpu.execute(bad_sql).fetchall()

    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1" if disable_spec else "0")
    monkeypatch.setenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", "1")
    monkeypatch.delenv("TENZZA_DISABLE_POST_OPT", raising=False)

    with tenzza.connect(db, mode="gpu", device=device, require_native=True, read_only=True, cpu_threads=2) as con:
        con.execute("SET tenzza_profile = true")
        con.execute(f"SET tenzza_disable_specializations = {'true' if disable_spec else 'false'}")

        # Same bad input excluded by WHERE must pass on GPU with CompositeCountDistinct.
        got_where = con.execute(where_positive_sql).fetchall()
        _assert_native_zero_host(con, f"ds={int(disable_spec)}/where_positive")
        _assert_rows_equal(got_where, expected_where, f"ds={int(disable_spec)}/where_positive")
        assert _last_agg_dispatch(con) == "CompositeCountDistinct"

        # Same bad input under SQL aggregate FILTER must throw ConversionException.
        for name, bad_sql in _STRICT_FILTER_ERROR_CASES:
            with pytest.raises(duckdb.ConversionException, match=r".+"):
                con.execute(bad_sql).fetchall()


def test_composite_count_distinct_post_opt_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    device = _detect_gpu()
    if not device:
        pytest.skip("GPU required")

    db = str(tmp_path / "comp_no_post_opt.duckdb")
    with duckdb.connect(db, config={"threads": 2}) as writer:
        writer.execute(_SETUP_SQL)
    case_sql = {name: sql for name, sql, _ in _CASES}
    # Ordinary non-temporal cases must NOT activate optional CompositeCountDistinct rewrites when post-opt is disabled.
    ordinary_cases = (
        "plain_grouped_mixed",
        "comp_ungrouped_row",
        "comp_pack_16_16_grouped_float_sum",
        "comp_rollup_32_32_dec_sum",
        "inelig_32_32_float_sum",
        "inelig_two_composites",
        "inelig_two_composites_proj",
        "comp_norm_dense_iv_k_proj_ttz_float",
    )
    # Normalized temporal composite cases (scalar, nested, projected, filtered, mixed float, signed-zero/NaN, TopN, HAVING, semi-join)
    # REQUIRE deterministic physical key normalization even when optional post-optimization is disabled.
    mandatory_temporal_cases = (
        "comp_ungrouped_temporal",
        "comp_ungrouped_nested_temporal",
        "comp_ungrouped_proj_temporal",
        "comp_norm_dense_iv_float_sum",
        "comp_norm_dense_ttz_float_sum",
        "comp_norm_dense_iv_ttz_cancel_float",
        "comp_norm_dense_iv_filter_float",
        "comp_norm_dense_iv_proj_float",
        "comp_norm_dense_nested_iv_float",
        "comp_norm_dense_iv_empty_float",
        "comp_norm_dense_ungrouped_iv_float",
        "comp_norm_dense_where_error_guard",
        "comp_norm_dense_nulls_signed_zero_nan",
        "comp_norm_dense_nested_signed_zero_nan",
        "comp_norm_dense_iv_group_ttz_float_sum",
        "comp_norm_dense_ttz_group_iv_cancel_float",
        "comp_norm_dense_mixed_group_iv_nested_ttz_float",
        "comp_norm_dense_iv_group_ttz_filter_float",
        "comp_norm_dense_iv_group_ttz_topn",
        "comp_norm_dense_mixed_pair_direct",
        "comp_norm_dense_mixed_pair_proj",
        "comp_norm_dense_mixed_pair_reversed_float",
        "comp_norm_dense_multi_temporal_direct",
        "comp_norm_dense_multi_temporal_proj_chain2_and_ordinary",
        "comp_norm_dense_multi_temporal_dup_filter_nullable_typed_null",
        "comp_norm_dense_multi_temporal_group_iv_float",
        "comp_norm_dense_ungrouped_multi_temporal_pair",
        "comp_norm_dense_multi_temporal_where_error_guard",
        "comp_norm_dense_masked_fallible_field_only",
        "comp_norm_dense_filtered_scan_fallible_field_only",
        "comp_norm_dense_having_min_cnt",
    )
    # Temporal group-key rollup cases must also preserve exact parity under post-opt off.
    parity_only_temporal_group_cases = (
        "comp_rollup_temporal_norm_group",
        "comp_rollup_timetz_norm_group",
    )
    all_post_off = ordinary_cases + mandatory_temporal_cases + parity_only_temporal_group_cases
    norm_limit_case = next(c for c in _UNORDERED_LIMIT_CASES if c[0] == "comp_norm_dense_unordered_limit")
    with duckdb.connect(db, read_only=True, config={"threads": 2}) as cpu:
        expected = {name: cpu.execute(case_sql[name]).fetchall() for name in all_post_off}
        expected_norm_lim_map = {row[0]: row for row in cpu.execute(norm_limit_case[2]).fetchall()}

    monkeypatch.setenv("TENZZA_DISABLE_POST_OPT", "1")
    monkeypatch.setenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", "1")
    with tenzza.connect(db, mode="gpu", device=device, require_native=True, read_only=True, cpu_threads=2) as con:
        con.execute("SET tenzza_profile = true")
        for name in ordinary_cases:
            ctx = f"post_opt_disabled/ordinary/{name}"
            got = con.execute(case_sql[name]).fetchall()
            _assert_native_zero_host(con, ctx)
            _assert_rows_equal(got, expected[name], ctx)
            assert _last_agg_dispatch(con) != "CompositeCountDistinct", ctx

        for name in mandatory_temporal_cases:
            ctx = f"post_opt_disabled/mandatory_temporal/{name}"
            got = con.execute(case_sql[name]).fetchall()
            _assert_native_zero_host(con, ctx)
            _assert_rows_equal(got, expected[name], ctx)
            prof = _last_profile(con)
            assert _extract_agg_dispatch(prof) == "CompositeCountDistinct", (ctx, prof)
            assert prof.get("aot_gate_class") == "ShapeOrEncodingOnly", (ctx, prof)

        for name in parity_only_temporal_group_cases:
            ctx = f"post_opt_disabled/temporal_group/{name}"
            got = con.execute(case_sql[name]).fetchall()
            _assert_native_zero_host(con, ctx)
            _assert_rows_equal(got, expected[name], ctx)

        lim_ctx = f"post_opt_disabled/mandatory_temporal/{norm_limit_case[0]}"
        got_lim = con.execute(norm_limit_case[1]).fetchall()
        _assert_native_zero_host(con, lim_ctx)
        prof_lim = _last_profile(con)
        assert _extract_agg_dispatch(prof_lim) == "CompositeCountDistinct", (lim_ctx, prof_lim)
        assert prof_lim.get("aot_gate_class") == "ShapeOrEncodingOnly", (lim_ctx, prof_lim)
        assert len(got_lim) == 3, f"{lim_ctx}: expected 3 rows, got {len(got_lim)}"
        seen_keys: set[Any] = set()
        for row in got_lim:
            key = row[0]
            assert key in expected_norm_lim_map, f"{lim_ctx}: unexpected group key {key!r}"
            assert key not in seen_keys, f"{lim_ctx}: duplicate group key {key!r}"
            seen_keys.add(key)
            _assert_rows_equal([row], [expected_norm_lim_map[key]], f"{lim_ctx}/key={key}")


_PROJ_CHAIN_AND_TYPED_NULL_CASES: list[tuple[str, str]] = [
    (
        "comp_norm_dense_iv_proj_float",
        "SELECT g, count(DISTINCT p), sum(flt_cancel) FROM (SELECT g, row(iv, i32_a) AS p, flt_cancel FROM comp_t) sub GROUP BY g ORDER BY g",
    ),
    (
        "comp_norm_dense_iv_proj_chain2_float",
        "SELECT g, count(DISTINCT p), sum(flt_cancel) FROM (SELECT g, p, flt_cancel FROM (SELECT g, row(iv, i32_a) AS p, flt_cancel FROM comp_t) s1) s2 GROUP BY g ORDER BY g",
    ),
    (
        "comp_norm_dense_ungrouped_proj_chain2_temporal",
        "SELECT count(DISTINCT p) FROM (SELECT p FROM (SELECT row(iv, ttz) AS p FROM comp_t) s1) s2",
    ),
    (
        "comp_norm_dense_nullable_struct_float",
        "SELECT g, count(DISTINCT CASE WHEN nz = 0 THEN NULL ELSE row(iv, i32_a) END), sum(flt_cancel) FROM comp_t GROUP BY g ORDER BY g",
    ),
    (
        "comp_norm_dense_proj_chain2_nullable_struct_float",
        "SELECT g, count(DISTINCT p), sum(flt_cancel) FROM (SELECT g, p, flt_cancel FROM (SELECT g, CASE WHEN nz = 0 THEN NULL ELSE row(iv, i32_a) END AS p, flt_cancel FROM comp_t) s1) s2 GROUP BY g ORDER BY g",
    ),
    (
        "comp_norm_dense_typed_null_struct_float",
        "SELECT g, count(DISTINCT CAST(NULL AS STRUCT(a INTERVAL, b INTEGER))), sum(flt_cancel) FROM comp_t GROUP BY g ORDER BY g",
    ),
]


@pytest.mark.parametrize("disable_spec", [False, True])
@pytest.mark.parametrize("disable_post_opt", [False, True])
def test_composite_count_distinct_proj_chain_and_typed_null_struct(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    disable_spec: bool,
    disable_post_opt: bool,
) -> None:
    """Multi-hop passthrough projections & nullable/typed-NULL temporal STRUCT parity."""
    device = _detect_gpu()
    if not device:
        pytest.skip("GPU required")

    db = str(tmp_path / "comp_proj_chain_null.duckdb")
    with duckdb.connect(db, config={"threads": 2}) as writer:
        writer.execute(_SETUP_SQL)
    with duckdb.connect(db, read_only=True, config={"threads": 2}) as cpu:
        expected = {name: cpu.execute(sql).fetchall() for name, sql in _PROJ_CHAIN_AND_TYPED_NULL_CASES}

    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1" if disable_spec else "0")
    monkeypatch.setenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", "1")
    monkeypatch.delenv("TENZZA_FORCE_VARIANT", raising=False)
    if disable_post_opt:
        monkeypatch.setenv("TENZZA_DISABLE_POST_OPT", "1")
    else:
        monkeypatch.delenv("TENZZA_DISABLE_POST_OPT", raising=False)

    with tenzza.connect(db, mode="gpu", device=device, require_native=True, read_only=True, cpu_threads=2) as con:
        con.execute("SET tenzza_profile = true")
        con.execute(f"SET tenzza_disable_specializations = {'true' if disable_spec else 'false'}")
        for name, sql in _PROJ_CHAIN_AND_TYPED_NULL_CASES:
            ctx = f"ds={int(disable_spec)}/post_opt_off={int(disable_post_opt)}/{name}"
            got = con.execute(sql).fetchall()
            _assert_native_zero_host(con, ctx)
            _assert_rows_equal(got, expected[name], ctx)
            prof = _last_profile(con)
            assert _extract_agg_dispatch(prof) == "CompositeCountDistinct", (ctx, prof)


@pytest.mark.parametrize("disable_spec", [False, True])
@pytest.mark.parametrize("disable_post_opt", [False, True])
def test_composite_count_distinct_multi_struct_matrix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    disable_spec: bool,
    disable_post_opt: bool,
) -> None:
    """Direct/projected mixed pairs, multi-temporal, order-sensitive, FILTER/nullable across DS0/1 x POST_OPT x A4."""
    device = _detect_gpu()
    if not device:
        pytest.skip("GPU required")

    db = str(tmp_path / "comp_multi_struct.duckdb")
    with duckdb.connect(db, config={"threads": 2}) as writer:
        writer.execute(_SETUP_SQL)

    case_sql = {name: sql for name, sql, _ in _CASES}
    grouped_multi_cases = (
        "comp_norm_dense_mixed_pair_direct",
        "comp_norm_dense_mixed_pair_proj",
        "comp_norm_dense_mixed_pair_reversed_float",
        "comp_norm_dense_multi_temporal_direct",
        "comp_norm_dense_multi_temporal_proj_chain2_and_ordinary",
        "comp_norm_dense_multi_temporal_dup_filter_nullable_typed_null",
        "comp_norm_dense_multi_temporal_group_iv_float",
        "comp_norm_dense_multi_temporal_where_error_guard",
    )
    ungrouped_multi_cases = ("comp_norm_dense_ungrouped_multi_temporal_pair",)
    ordinary_pair_cases = ("inelig_two_composites", "inelig_two_composites_proj")
    all_cases = grouped_multi_cases + ungrouped_multi_cases + ordinary_pair_cases

    with duckdb.connect(db, read_only=True, config={"threads": 2}) as cpu:
        expected = {name: cpu.execute(case_sql[name]).fetchall() for name in all_cases}

    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1" if disable_spec else "0")
    monkeypatch.setenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", "1")
    monkeypatch.delenv("TENZZA_FORCE_VARIANT", raising=False)
    if disable_post_opt:
        monkeypatch.setenv("TENZZA_DISABLE_POST_OPT", "1")
    else:
        monkeypatch.delenv("TENZZA_DISABLE_POST_OPT", raising=False)

    with tenzza.connect(db, mode="gpu", device=device, require_native=True, read_only=True, cpu_threads=2) as con:
        con.execute("SET tenzza_profile = true")
        con.execute(f"SET tenzza_disable_specializations = {'true' if disable_spec else 'false'}")

        # Unforced parity across all 4 DS/post-opt combinations.
        for name in grouped_multi_cases + ungrouped_multi_cases:
            ctx = f"unforced/ds={int(disable_spec)}/post_opt_off={int(disable_post_opt)}/{name}"
            got = con.execute(case_sql[name]).fetchall()
            _assert_native_zero_host(con, ctx)
            _assert_rows_equal(got, expected[name], ctx)
            prof = _last_profile(con)
            assert _extract_agg_dispatch(prof) == "CompositeCountDistinct", (ctx, prof)

        # Ordinary non-temporal pairs must preserve non-composite dispatch and exact parity.
        for name in ordinary_pair_cases:
            ctx = f"ordinary_pair/ds={int(disable_spec)}/post_opt_off={int(disable_post_opt)}/{name}"
            got = con.execute(case_sql[name]).fetchall()
            _assert_native_zero_host(con, ctx)
            _assert_rows_equal(got, expected[name], ctx)
            assert _last_agg_dispatch(con) != "CompositeCountDistinct", ctx

        # Forced A4 on grouped multi-distinct-struct / multi-temporal shapes must run actual A4
        # with mandatory CompositeCountDistinct normalization across all 4 DS/post-opt combinations.
        monkeypatch.setenv("TENZZA_FORCE_VARIANT", "agg.a4_global_hash")
        for name in grouped_multi_cases:
            ctx = f"force=a4/ds={int(disable_spec)}/post_opt_off={int(disable_post_opt)}/{name}"
            got = con.execute(case_sql[name]).fetchall()
            _assert_native_zero_host(con, ctx)
            _assert_rows_equal(got, expected[name], ctx)
            st = tenzza.status(con)
            assert st.get("physical_variant") == "agg.a4_global_hash", (ctx, st)
            prof = _last_profile(con)
            assert _extract_agg_dispatch(prof) == "CompositeCountDistinct", (ctx, prof)

        # Pure ungrouped multi-temporal has no true A4 in either DS mode.
        for name in ungrouped_multi_cases:
            with pytest.raises(duckdb.NotImplementedException, match="INELIGIBLE_FORCED_VARIANT"):
                con.execute(case_sql[name]).fetchall()


@pytest.mark.parametrize("disable_spec", [False, True])
@pytest.mark.parametrize("disable_post_opt", [False, True])
def test_composite_count_distinct_forced_a4_matrix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    disable_spec: bool,
    disable_post_opt: bool,
) -> None:
    """Mandatory temporal normalization + honest A4 identity across DS0/1 x POST_OPT on/off."""
    device = _detect_gpu()
    if not device:
        pytest.skip("GPU required")

    db = str(tmp_path / "comp_forced_a4.duckdb")
    with duckdb.connect(db, config={"threads": 2}) as writer:
        writer.execute(_SETUP_SQL)

    case_sql = {name: sql for name, sql, _ in _CASES}
    a4_composite_cases: list[tuple[str, str]] = [
        ("comp_norm_dense_iv_float_sum", case_sql["comp_norm_dense_iv_float_sum"]),
        ("comp_norm_dense_iv_ttz_cancel_float", case_sql["comp_norm_dense_iv_ttz_cancel_float"]),
        ("comp_norm_dense_iv_proj_float", case_sql["comp_norm_dense_iv_proj_float"]),
        (
            "comp_norm_dense_iv_proj_chain2_float",
            "SELECT g, count(DISTINCT p), sum(flt_cancel) FROM (SELECT g, p, flt_cancel FROM (SELECT g, row(iv, i32_a) AS p, flt_cancel FROM comp_t) s1) s2 GROUP BY g ORDER BY g",
        ),
        (
            "comp_norm_dense_nullable_struct_float",
            "SELECT g, count(DISTINCT CASE WHEN nz = 0 THEN NULL ELSE row(iv, i32_a) END), sum(flt_cancel) FROM comp_t GROUP BY g ORDER BY g",
        ),
        (
            "comp_norm_dense_typed_null_struct_float",
            "SELECT g, count(DISTINCT CAST(NULL AS STRUCT(a INTERVAL, b INTEGER))), sum(flt_cancel) FROM comp_t GROUP BY g ORDER BY g",
        ),
        ("comp_norm_dense_iv_group_ttz_float_sum", case_sql["comp_norm_dense_iv_group_ttz_float_sum"]),
    ]
    ordinary_norm_group_sql = case_sql["comp_rollup_temporal_norm_group"]
    a4_inelig_cases: list[tuple[str, str]] = [
        ("comp_norm_dense_iv_empty_float", case_sql["comp_norm_dense_iv_empty_float"]),
        ("comp_norm_dense_ungrouped_iv_float", case_sql["comp_norm_dense_ungrouped_iv_float"]),
    ]

    with duckdb.connect(db, read_only=True, config={"threads": 2}) as cpu:
        expected = {name: cpu.execute(sql).fetchall() for name, sql in a4_composite_cases}
        expected_ordinary_norm_group = cpu.execute(ordinary_norm_group_sql).fetchall()
        expected_inelig = {name: cpu.execute(sql).fetchall() for name, sql in a4_inelig_cases}

    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", "1" if disable_spec else "0")
    monkeypatch.setenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", "1")
    if disable_post_opt:
        monkeypatch.setenv("TENZZA_DISABLE_POST_OPT", "1")
    else:
        monkeypatch.delenv("TENZZA_DISABLE_POST_OPT", raising=False)

    monkeypatch.setenv("TENZZA_FORCE_VARIANT", "agg.a4_global_hash")
    with tenzza.connect(db, mode="gpu", device=device, require_native=True, read_only=True, cpu_threads=2) as con:
        con.execute("SET tenzza_profile = true")
        con.execute(f"SET tenzza_disable_specializations = {'true' if disable_spec else 'false'}")
        for name, sql in a4_composite_cases:
            ctx = f"force=a4/ds={int(disable_spec)}/post_opt_off={int(disable_post_opt)}/{name}"
            got = con.execute(sql).fetchall()
            _assert_native_zero_host(con, ctx)
            _assert_rows_equal(got, expected[name], ctx)
            st = tenzza.status(con)
            assert st.get("physical_variant") == "agg.a4_global_hash", (ctx, st)
            prof = _last_profile(con)
            assert _extract_agg_dispatch(prof) == "CompositeCountDistinct", (ctx, prof)

        # Ordinary DuckDB-normalized temporal group key with non-temporal tuple has no mandatory
        # composite normalization: forced A4 succeeds on ordinary dispatch (FusedExprAgg on DS0,
        # StandardAgg on DS1, no agg_dispatch with post-opt off), never CompositeCountDistinct.
        ord_ctx = f"force=a4/ds={int(disable_spec)}/post_opt_off={int(disable_post_opt)}/comp_rollup_temporal_norm_group"
        got_ord = con.execute(ordinary_norm_group_sql).fetchall()
        _assert_native_zero_host(con, ord_ctx)
        _assert_rows_equal(got_ord, expected_ordinary_norm_group, ord_ctx)
        st_ord = tenzza.status(con)
        assert st_ord.get("physical_variant") == "agg.a4_global_hash", (ord_ctx, st_ord)
        prof_ord = _last_profile(con)
        disp_ord = _extract_agg_dispatch(prof_ord)
        expected_ord_disp = "" if disable_post_opt else ("StandardAgg" if disable_spec else "FusedExprAgg")
        assert disp_ord == expected_ord_disp, (ord_ctx, disp_ord, prof_ord)
        assert disp_ord != "CompositeCountDistinct", (ord_ctx, prof_ord)

        # Empty input (no kernel launch) and pure ungrouped (no true A4 in either DS mode) must
        # honestly fail closed with INELIGIBLE_FORCED_VARIANT across all 4 DS/post-opt modes.
        for name, sql in a4_inelig_cases:
            with pytest.raises(duckdb.NotImplementedException, match="INELIGIBLE_FORCED_VARIANT"):
                con.execute(sql).fetchall()

        # Retain unforced parity for empty & ungrouped temporal composite cases across all 4 modes.
        monkeypatch.delenv("TENZZA_FORCE_VARIANT", raising=False)
        for name, sql in a4_inelig_cases:
            ctx = f"unforced/ds={int(disable_spec)}/post_opt_off={int(disable_post_opt)}/{name}"
            got = con.execute(sql).fetchall()
            _assert_native_zero_host(con, ctx)
            _assert_rows_equal(got, expected_inelig[name], ctx)
            prof = _last_profile(con)
            assert _extract_agg_dispatch(prof) == "CompositeCountDistinct", (ctx, prof)

        # Incompatible forced aggregate variants (all registered in kernel_registry/ops_dispatch)
        # must fail closed via INELIGIBLE_FORCED_VARIANT instead of bypassing mandatory normalization.
        inelig_variants = (
            ("agg.string_list_t1", "agg.multi_quantile_mode_t1")
            if disable_spec
            else (
                "agg.string_list_t1",
                "agg.multi_quantile_mode_t1",
                "agg.a3_compressed_preagg",
                "agg.l2_radix_bitmask_distinct",
                "agg.a2_subtree_multi",
                "join.partitioned_zeromat",
            )
        )
        for bad_var in inelig_variants:
            monkeypatch.setenv("TENZZA_FORCE_VARIANT", bad_var)
            with pytest.raises(duckdb.NotImplementedException, match="INELIGIBLE_FORCED_VARIANT"):
                con.execute(case_sql["comp_norm_dense_iv_float_sum"]).fetchall()
