# SPDX-License-Identifier: Apache-2.0
"""Regression tests for planner-owned SQL TRY dispatch and error isolation."""

from __future__ import annotations

import os
import re
from pathlib import Path

import duckdb
import pytest

import tenzza
from tenzza._probe import detect_gpu_device

REPO_ROOT = Path(__file__).resolve().parents[1]
TRY_EXEC_HDR = REPO_ROOT / "extension/src/executor/expr_eval_try_op.hpp"
SCALAR_EXT_CPP = REPO_ROOT / "extension/src/executor/expr_eval_scalar_ext.cpp"
EXPR_PLAN_HDR = REPO_ROOT / "extension/src/plan/expr_exec_plan.hpp"
EXPR_PLANNER_CPP = REPO_ROOT / "extension/src/planner/expr_compiler/physical_expr_planner.cpp"

_COMMENT_OR_STRING_RE = re.compile(
    r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|//[^\n]*|/\*.*?\*/',
    re.DOTALL,
)


def _strip_comments(text: str) -> str:
    def _repl(match: re.Match[str]) -> str:
        tok = match.group(0)
        if tok.startswith("/"):
            return " " + ("\n" * tok.count("\n"))
        return tok

    return _COMMENT_OR_STRING_RE.sub(_repl, text)


def test_try_executor_has_zero_capability_ast_rewrite_or_speculative_probing() -> None:
    """SC-19a/b/c: expr_eval_try_op.hpp consumes pre-bound CompiledSqlTryPlan only."""
    raw = TRY_EXEC_HDR.read_text(encoding="utf-8")
    code = _strip_comments(raw)

    assert "gpu_capability_contract.hpp" not in raw
    assert "ClassifyExprGpuCapability" not in code
    assert "ClassifyExprLeafCapability" not in code
    assert "RewriteExprRefsToDense" not in code
    assert "EvalViaExprProgramLowerer" not in code
    assert "splits_left" not in code
    assert ".Copy(" not in code
    assert "->Copy(" not in code
    assert "make_uniq<" not in code
    assert "ExpressionIterator" not in code
    assert not re.search(r"\bTry[A-Z][A-Za-z0-9_]*\s*\(", code)

    # Exactly one catch block for SQL execution-error semantics (no new catches).
    catches = re.findall(r"\bcatch\s*\(", code)
    assert len(catches) == 1, f"Expected single SQL TRY catch boundary, found {len(catches)}"

    # Explicit exhaustive switches over planner-stamped modes, fail-closed active mask check,
    # and attributed owner diagnostics.
    assert "switch (try_plan.exec_mode)" in code
    assert "switch (try_plan.error_isolation_mode)" in code
    assert "ValidateActiveFilterMaskOrThrow" in code
    assert "[OWNER:PLANNER_LOWER]" in raw
    assert "[OWNER:PLAN_ADMIT]" in raw
    assert "[OWNER:EXECUTOR_EXEC]" in raw

    # Deterministic nullable temporal dispatch in expr_eval_scalar_ext.cpp (zero || probing).
    scalar_code = _strip_comments(SCALAR_EXT_CPP.read_text(encoding="utf-8"))
    m = re.search(
        r"bool\s+EvalNullableTemporalOnGpu\s*\([^)]*\)\s*\{(?P<body>.*?)\n\}",
        scalar_code,
        re.DOTALL,
    )
    assert m is not None, "Missing EvalNullableTemporalOnGpu definition"
    body = m.group("body")
    assert "switch (handler)" in body
    assert "SqlTryTemporalHandler::DynScalarSpec" in body
    assert "SqlTryTemporalHandler::TemporalExt" in body
    assert not re.search(
        r"DispatchDynScalarOpOnGpu\s*\([^;]*\)\s*\|\|\s*EvalTemporalExtOnGpu",
        body,
        re.DOTALL,
    ), "EvalNullableTemporalOnGpu must dispatch uniquely without runtime || probing"
    assert not re.search(
        r"EvalTemporalExtOnGpu\s*\([^;]*\)\s*\|\|\s*DispatchDynScalarOpOnGpu",
        body,
        re.DOTALL,
    ), "EvalNullableTemporalOnGpu must dispatch uniquely without runtime || probing"
    assert "return DispatchDynScalarOpOnGpu(" in body
    assert "return EvalTemporalExtOnGpu(" in body


def test_try_ir_and_planner_prebind_modes_bindings_and_budget() -> None:
    """Verify expression IR and planner pre-bind modes, temporal handler, bindings, and budget."""
    ir_code = _strip_comments(EXPR_PLAN_HDR.read_text(encoding="utf-8"))
    for symbol in (
        "enum class SqlTryExecMode",
        "enum class SqlTryErrorIsolationMode",
        "enum class SqlTryTemporalHandler",
        "struct SqlTryInputBinding",
        "struct CompiledSqlTryPlan",
        "std::shared_ptr<const CompiledSqlTryPlan> sql_try_plan",
    ):
        assert symbol in ir_code, f"Missing IR symbol {symbol}"
    for legacy in (
        "nullable_first",
        "nullable_input",
        "nullable_retry",
        "nullable_cast_spec",
        "alternate_expr",
        "alternate_node",
    ):
        assert legacy not in ir_code, f"Legacy/duplicate field {legacy} must not exist in expr_exec_plan.hpp"

    planner_code = _strip_comments(EXPR_PLANNER_CPP.read_text(encoding="utf-8"))
    for symbol in (
        "CompileSqlTryOperator",
        "CollectSqlTryInputBindings",
        "RebindExprRefsToPositional",
        "ResolveTemporalNullOnErrorHandler",
        "kMaxTryAlternateDepth",
        "kMaxTryAlternateNodes",
        "__tenzza_try_op_strptime",
    ):
        assert symbol in planner_code, f"Missing planner symbol {symbol}"


_GPU_SETUP = """
CREATE TABLE try_dispatch_tbl AS
SELECT i::INTEGER AS id,
       CASE WHEN i % 7 = 0 THEN NULL
            WHEN i % 5 = 0 THEN 9223372036854775807
            ELSE i END::BIGINT AS a,
       CASE WHEN i % 7 = 0 THEN NULL
            WHEN i % 5 = 0 THEN '2147483647'
            WHEN i % 3 = 0 THEN 'bad'
            ELSE '42' END AS s,
       CASE WHEN i % 6 = 0 THEN NULL
            WHEN i % 4 = 0 THEN '2024-02-30'
            ELSE '2024-03-15' END AS ds,
       CASE WHEN i % 5 = 0 THEN TIMESTAMP 'infinity'
            WHEN i % 7 = 0 THEN NULL
            ELSE TIMESTAMP '2024-03-15 12:34:56' END AS ts,
       CASE WHEN i % 4 = 0 THEN 2147483648
            WHEN i % 7 = 0 THEN NULL
            ELSE 2 END::BIGINT AS n,
       CASE WHEN i % 6 = 0 THEN NULL
            ELSE INTERVAL '1 day' END AS iv,
       CASE WHEN i % 5 = 0 THEN NULL
            ELSE DATE '2020-01-01' END AS d,
       CASE WHEN i % 4 = 0 THEN 'bad_iv'
            WHEN i % 6 = 0 THEN NULL
            ELSE '2 days' END AS iv_s
FROM range(1025) r(i)
"""


def _build_nested_try_case(levels: int) -> str:
    expr = "id"
    for k in range(levels):
        mod = k + 2
        expr = f"TRY(CASE WHEN id % {mod} <> 0 THEN {expr} ELSE CAST(s AS INTEGER) END)"
    return expr


def _duckdb_oracle(cpu: duckdb.DuckDBPyConnection, expr: str, where_pred: str, rowwise: bool):
    if not rowwise:
        return cpu.execute(
            f"SELECT id, {expr} FROM try_dispatch_tbl WHERE {where_pred} ORDER BY id"
        ).fetchall()
    # Evaluate DuckDB 1.3.0 rowwise for nested TRY / CASE / COALESCE expressions to
    # avoid DuckDB's vectorized TRY CSE/replay bugs while preserving exact row semantics.
    ids = [
        r[0]
        for r in cpu.execute(
            f"SELECT id FROM try_dispatch_tbl WHERE {where_pred} ORDER BY id"
        ).fetchall()
    ]
    return [
        cpu.execute(f"SELECT id, {expr} FROM try_dispatch_tbl WHERE id = ?", [row_id]).fetchone()
        for row_id in ids
    ]


def _assert_gpu_native(con, allow_host: bool = False) -> None:
    status = tenzza.status(con)
    assert status["selected_engine"] == "tenzza", status
    assert status["cpu_fallback_executions"] == 0, status
    if not allow_host:
        assert not re.search(r"host_scalar_rows=[1-9]", status.get("support_message") or ""), status


@pytest.mark.parametrize("disabled", [0, 1], ids=["DS0", "DS1"])
def test_try_plan_dispatch_gpu_semantics(tmp_path, monkeypatch, disabled: int) -> None:
    """End-to-end GPU parity across all SqlTryExecMode and SqlTryTemporalHandler paths."""
    device = os.environ.get("TENZZA_TEST_DEVICE") or detect_gpu_device()
    if not device or device == "cpu":
        pytest.skip("Native GPU required")

    monkeypatch.setenv("TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR", "1")
    monkeypatch.setenv("TENZZA_DISABLE_SPECIALIZATIONS", str(disabled))
    db = str(tmp_path / "try_dispatch.duckdb")

    # (expr, where_pred, allow_host, rowwise_oracle)
    # Each TRY expression is isolated in its own query so DuckDB CSE cannot hoist
    # shared fallible subexpressions outside TRY(...).
    cases = (
        # CheckedCast on plain column and fallible expression under WHERE filter
        ("TRY(CAST(ts AS TIME))", "id % 3 <> 1", False, False),
        ("TRY(TRY_CAST(d + n * iv AS TIMESTAMP_NS))", "id % 2 = 0", False, False),
        # Mixed parse failure + arithmetic overflow (single primary TRY_CAST + 10 + same-plan split)
        ("TRY(s::INTEGER + 10)", "id % 4 <> 3", False, False),
        # Nullable-first strptime primary
        ("TRY(strptime(ds, '%Y-%m-%d'))", "id % 3 <> 2", False, False),
        # Nested TRY + strict filter masking out failing rows
        ("TRY(TRY(a + 1))", "id % 5 <> 0", False, False),
        ("TRY(TRY(a + 1))", "id % 2 = 0", False, False),
        # ConstantNullOnError under filter
        ("TRY(9223372036854775807::BIGINT + 1)", "id < 32", False, False),
        # Interval text & arithmetic isolated in separate queries (avoids DuckDB CSE on iv_s::INTERVAL)
        ("TRY(iv_s::INTERVAL)::VARCHAR", "id % 3 <> 1", False, False),
        ("TRY((d + iv_s::INTERVAL) IS NULL)", "id % 3 <> 1", False, True),
        # Conjunctions isolated in separate queries
        ("TRY((a + 1 > 0) AND (id % 2 = 0))", "id % 4 <> 1", False, False),
        ("TRY((a + 1 > 0) OR (id % 3 = 0))", "id % 4 <> 1", False, False),
        # Direct VmNullOnError preserving genuine NULL vs error and lazy CASE
        ("TRY(coalesce(a + 1, -7))", "id < 64", False, True),
        ("TRY(CASE WHEN id % 2 = 0 THEN 3 ELSE a + 1 END)", "id < 64", False, True),
        ("TRY((a + 1) IS NULL)", "id < 64", False, True),
        # Deterministic TemporalNullOnError: ICU make_timestamptz(TemporalExt),
        # core make_time(DynScalarSpec) with plain & strict child, to_seconds(TemporalExt),
        # and nested d + n * iv (TemporalExt + DynScalarSpec)
        ("TRY(make_timestamptz(2024, 2, (id % 32) + 1, 0, 0, 0, 'UTC'))", "id < 64", False, False),
        ("TRY(make_time(id % 30, 0, 0))", "id < 64", False, False),
        ("TRY(make_time(a + 1, 0, 0))", "id < 64", False, True),
        ("TRY(to_seconds(CASE WHEN id % 4 = 0 THEN 1e20 ELSE 5.0 END))", "id < 64", False, False),
        ("TRY(d + n * iv)", "id % 3 <> 1", False, True),
        # Deep nested TRY(CASE WHEN ... THEN E(n) ELSE CAST(s AS INTEGER) END)
        (_build_nested_try_case(6), "id < 64", False, True),
        # Lazy CASE with host-only arm must stay 0 host_scalar_rows when arm is unselected
        ("TRY(CASE WHEN id % 2 = 3 THEN damerau_levenshtein(s, '42') ELSE 4 END)", "id < 64", False, True),
        # Authorized masked-host leaf (MaskedHostSlab) under selective filter
        ("TRY(damerau_levenshtein(s, '42'))", "id < 16", True, False),
        # Red-Team calibration sentinel (levenshtein) remains ALLOWED_MASKED_HOST
        ("TRY(levenshtein(s, '42'))", "id < 8", True, False),
    )

    with duckdb.connect(db, config={"threads": 2}) as cpu:
        cpu.execute("SET TimeZone='UTC'")
        cpu.execute(_GPU_SETUP)
        expected = [
            _duckdb_oracle(cpu, expr, pred, rowwise) for expr, pred, _, rowwise in cases
        ]

    with tenzza.connect(
        db, mode="gpu", read_only=True, device=device, require_native=True, cpu_threads=2
    ) as gpu:
        gpu.execute("SET TimeZone='UTC'")
        gpu.execute(f"SET tenzza_disable_specializations={disabled}")
        for (expr, pred, allow_host, _), exp in zip(cases, expected):
            sql = f"SELECT id, {expr} FROM try_dispatch_tbl WHERE {pred} ORDER BY id"
            actual = gpu.execute(sql).fetchall()
            _assert_gpu_native(gpu, allow_host=allow_host)
            assert actual == exp, sql
