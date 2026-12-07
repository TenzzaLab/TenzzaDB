"""Collect table scan requirements from a plan tree.

This module is intentionally pure Python so it can be imported without the
runtime dependencies used by the execution path.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Any

__all__ = ["DUCKDB_ROWID_SENTINEL", "ScanRequirement", "collect_scan_requirements"]

_SCAN_OPS = {"TABLE_SCAN", "SEQ_SCAN", "READ"}
_TABLE_NAME_KEYS = ("table_name", "table")
_COLUMN_ID_KEYS = ("column_ids", "projection_ids", "columns")
_CHILD_KEYS = ("children", "child", "input", "inputs", "left", "right")
DUCKDB_ROWID_SENTINEL = 18446744073709551615


@dataclass(frozen=True, slots=True)
class ScanRequirement:
    table_name: str
    source_column_ids: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        table_name = _normalize_table_name(self.table_name)
        column_ids = _normalize_column_ids(self.source_column_ids)
        object.__setattr__(self, "table_name", table_name)
        object.__setattr__(self, "source_column_ids", column_ids)

    @property
    def column_ids(self) -> tuple[int, ...]:
        return self.source_column_ids


def collect_scan_requirements(plan: Any) -> tuple[ScanRequirement, ...]:
    requirements: list[ScanRequirement] = []

    def visit(node: Any) -> None:
        if isinstance(node, dict):
            requirement = _extract_requirement(node)
            if requirement is not None:
                requirements.append(requirement)
            for key in _CHILD_KEYS:
                child = node.get(key)
                if child is not None:
                    visit(child)
            return
        if isinstance(node, (list, tuple)):
            for item in node:
                visit(item)

    visit(plan)
    return tuple(requirements)


def _extract_requirement(node: dict[str, Any]) -> ScanRequirement | None:
    op = node.get("op") or node.get("tqex_op")
    if op is not None and str(op).upper() not in _SCAN_OPS:
        scan_spec = _extract_scan_spec(node.get("params"))
        if scan_spec is None:
            scan_spec = _extract_scan_spec(node.get("scan"))
        if scan_spec is None:
            return None
        return scan_spec

    scan_spec = _extract_scan_spec(node)
    if scan_spec is not None:
        return scan_spec
    scan_spec = _extract_scan_spec(node.get("params"))
    if scan_spec is not None:
        return scan_spec
    return _extract_scan_spec(node.get("scan"))


def _extract_scan_spec(candidate: Any) -> ScanRequirement | None:
    if not isinstance(candidate, dict):
        return None

    table_name = None
    for key in _TABLE_NAME_KEYS:
        value = candidate.get(key)
        if value is not None:
            table_name = value
            break

    raw_ids = None
    for key in _COLUMN_ID_KEYS:
        if key in candidate:
            raw_ids = candidate.get(key)
            break

    if table_name is None and raw_ids is None:
        return None
    if table_name is None:
        raise ValueError("scan requirement is missing table name")

    return ScanRequirement(table_name=table_name, source_column_ids=_normalize_column_ids(raw_ids))


def _normalize_table_name(table_name: Any) -> str:
    if not isinstance(table_name, str):
        raise ValueError("scan table name must be a non-empty string")
    normalized = table_name.strip()
    if not normalized:
        raise ValueError("scan table name must be a non-empty string")
    return normalized.upper()


def _normalize_column_ids(column_ids: Any) -> tuple[int, ...]:
    if column_ids is None:
        return ()
    if isinstance(column_ids, (str, bytes)):
        raise ValueError("scan column ids must be an iterable of non-negative integers")

    normalized: list[int] = []
    try:
        iterator = iter(column_ids)
    except TypeError as exc:  # pragma: no cover - defensive guard
        raise ValueError("scan column ids must be an iterable of non-negative integers") from exc

    for column_id in iterator:
        if isinstance(column_id, bool) or not isinstance(column_id, Integral):
            raise ValueError("scan column ids must be an iterable of non-negative integers")
        value = int(column_id)
        if value < 0:
            raise ValueError("scan column ids must be an iterable of non-negative integers")
        if value == DUCKDB_ROWID_SENTINEL:
            continue
        normalized.append(value)
    return tuple(normalized)
