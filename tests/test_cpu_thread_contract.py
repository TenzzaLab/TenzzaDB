# SPDX-License-Identifier: Apache-2.0
"""Contract tests for explicit DuckDB CPU thread configuration and dynamic host cores."""

from __future__ import annotations

import ast
import os
from pathlib import Path

from tenzza._probe import default_cpu_threads


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOTS = ("python/tenzza", "tests", "verification", "benchmarks")
IGNORED_PARTS = {".venv", "__pycache__", "build", "metadata", "storage", "third_party"}
TRUSTED_VALIDATED_THREAD_EXPRESSIONS = {
    ("python/tenzza/connection.py", "thread_text"),
}
TRUSTED_VALIDATED_CONFIG_EXPRESSIONS = {
    ("python/tenzza/connection.py", "connection_config"),
    ("python/tenzza/connection.py", "merged_config"),
}
TRUSTED_VALIDATED_CONFIG_BUILDERS = {
    ("verification/workloads/clickbench/verify_clickbench.py", "_duckdb_config"),
}


def _max_allowed_static_threads() -> int:
    return max(8, int(os.cpu_count() or 1))


def _python_sources():
    for root_name in SOURCE_ROOTS:
        root = PROJECT_ROOT / root_name
        if not root.exists():
            continue
        for path in root.rglob("*.py"):
            rel_parts = path.relative_to(PROJECT_ROOT).parts
            if any(part.endswith("_sealed") for part in rel_parts):
                continue
            if not IGNORED_PARTS.intersection(rel_parts):
                yield path


def _duckdb_imports(tree: ast.Module) -> tuple[set[str], set[str]]:
    module_names = set()
    connect_names = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for imported in node.names:
                if imported.name == "duckdb":
                    module_names.add(imported.asname or "duckdb")
        elif isinstance(node, ast.ImportFrom) and node.module == "duckdb":
            for imported in node.names:
                if imported.name == "connect":
                    connect_names.add(imported.asname or "connect")
    return module_names, connect_names


def _is_duckdb_connect(
    call: ast.Call, module_names: set[str], connect_names: set[str]
) -> bool:
    function = call.func
    return bool(
        isinstance(function, ast.Name)
        and function.id in connect_names
    ) or (
        isinstance(function, ast.Attribute)
        and function.attr == "connect"
        and isinstance(function.value, ast.Name)
        and function.value.id in module_names
    )


def _module_integer_constants(tree: ast.Module) -> dict[str, int]:
    constants = {}
    for node in tree.body:
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        value = node.value
        if (
            isinstance(value, ast.Constant)
            and isinstance(value.value, int)
            and not isinstance(value.value, bool)
        ):
            for target in targets:
                if isinstance(target, ast.Name):
                    constants[target.id] = value.value
    return constants


def _thread_expression_is_bounded(
    expression: ast.expr,
    constants: dict[str, int],
    relative_path: str,
) -> bool:
    cap = _max_allowed_static_threads()
    if isinstance(expression, ast.Constant):
        if isinstance(expression.value, bool):
            return False
        try:
            value = int(expression.value)
        except (TypeError, ValueError):
            return False
        return 1 <= value <= cap
    if isinstance(expression, ast.Name):
        if expression.id in constants:
            return 1 <= constants[expression.id] <= cap
        return (relative_path, expression.id) in TRUSTED_VALIDATED_THREAD_EXPRESSIONS
    if isinstance(expression, ast.Call) and isinstance(expression.func, ast.Name):
        if expression.func.id == "str" and len(expression.args) == 1:
            return _thread_expression_is_bounded(expression.args[0], constants, relative_path)
        if expression.func.id in ("_validated_cpu_threads", "default_cpu_threads"):
            return True
    return False


def _has_bounded_thread_config(
    call: ast.Call,
    constants: dict[str, int],
    relative_path: str,
) -> bool:
    config = next((item.value for item in call.keywords if item.arg == "config"), None)
    if isinstance(config, ast.Name):
        return (relative_path, config.id) in TRUSTED_VALIDATED_CONFIG_EXPRESSIONS
    if isinstance(config, ast.Call) and isinstance(config.func, ast.Name):
        return (relative_path, config.func.id) in TRUSTED_VALIDATED_CONFIG_BUILDERS
    if not isinstance(config, ast.Dict):
        return False
    for key, value in zip(config.keys, config.values):
        if isinstance(key, ast.Constant) and key.value == "threads":
            return _thread_expression_is_bounded(value, constants, relative_path)
    return False


def test_default_cpu_threads_tracks_dynamic_host_cores(monkeypatch):
    monkeypatch.delenv("TENZZA_MAX_CPU_THREADS", raising=False)
    expected = max(1, int(os.cpu_count() or 1))
    assert default_cpu_threads() == expected

    monkeypatch.setenv("TENZZA_MAX_CPU_THREADS", "3")
    assert default_cpu_threads() == 3


def test_every_direct_duckdb_connection_declares_a_cpu_thread_cap():
    uncapped = []
    for path in _python_sources():
        source = path.read_text(encoding="utf-8")
        if "duckdb" not in source:
            continue
        tree = ast.parse(source, filename=str(path))
        relative_path = path.relative_to(PROJECT_ROOT).as_posix()
        module_names, connect_names = _duckdb_imports(tree)
        constants = _module_integer_constants(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and _is_duckdb_connect(
                node, module_names, connect_names
            ):
                if not _has_bounded_thread_config(node, constants, relative_path):
                    uncapped.append(f"{path.relative_to(PROJECT_ROOT)}:{node.lineno}")

    assert not uncapped, (
        "direct DuckDB connections must use a statically bounded or explicitly validated "
        "config['threads'] value:\n" + "\n".join(uncapped)
    )
