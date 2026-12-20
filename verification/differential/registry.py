# SPDX-License-Identifier: Apache-2.0
"""Read-only inventory of declarations in the candidate and the running generator.

Registration, reachability, selection and execution are different observations.
This module only reports declarations. A changed C++ initializer fails closed
and its source location appears in unresolved instead of shrinking a denominator
silently. No extension or native library is loaded.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import re

from .cases import FAMILIES, OPTIONAL
from .data import PROFILES
from .type_matrix import _primary, _types


_SRC = "extension/src/"
_REGISTRARS = ("planner/kernel_registry.cpp", "abi/ops_dispatch.cpp", "abi/string_expr_loader.cpp")
_ENUMS = {
    "LogicalOpClass", "KernelTierKind", "ValueEncoding", "ResidentLayout",
    "TenzzaExprOp", "TenzzaAggOpKind", "TenzzaJoinKind", "TenzzaJoinRangeOp",
    "TenzzaStringOpKind", "TenzzaWindowFunc", "TenzzaWindowFrameKind",
    "TenzzaWindowBoundKind", "TenzzaSetOpKind", "TenzzaDType", "TenzzaPrimAggKind",
}
_ENUM = re.compile(r"\benum\s+(?:class\s+)?(\w+)\s*(?::\s*\w+\s*)?\{([^{}]*)\}")
_LIMIT = re.compile(
    r"(?:#define\s+|constexpr\s+\w+\s+)(TENZZA_\w+_MAX_\w+)\s+(?:=\s*)?(\d+)[uUlL]*\s*(?:;|$)",
    re.M,
)
_JOIN = re.compile(r'\{\s*(TENZZA_JOIN_VARIANT_\w+)\s*,\s*"([^"]+)"\s*,\s*"([^"]+)"')
_CALL = re.compile(r"\b(?:MakeDesc|MakeVariantDescriptor)\s*\((?!\s*const\s+char)")
_DESCRIPTOR = re.compile(
    r'\s*(?:"([^"]+)"|JoinVariantToRegistryId\((\w+)\))\s*,\s*LogicalOpClass::(\w+)\s*,\s*'
    r'(?:"([^"]+)"|JoinVariantToFamily\((\w+)\))\s*,\s*KernelTierKind::(\w+)\s*,\s*'
    r'(\d+)\s*,\s*(true|false)\s*,\s*(true|false)\s*,\s*(\w+)\s*,\s*(\w+)',
)


def _source(text):
    # Keep newlines for auditable source locations.
    return re.sub(r"//[^\n]*|/\*.*?\*/", lambda m: " " + "\n" * m[0].count("\n"), text, flags=re.S)


def _location(name, text, match):
    return f"{name}:{text.count(chr(10), 0, match.start()) + 1}"


def build_registry(root: Path) -> dict:
    """Inventory this checkout, also supporting sparse sources and older builds."""
    root = Path(root)
    hashes, enums, limits, variants = {}, {}, {}, {}
    missing, unresolved = [], []

    def read(name):
        path = root / name
        if not path.is_file():
            missing.append(name)
            return ""
        raw = path.read_bytes()
        hashes[name] = hashlib.sha256(raw).hexdigest()
        source = _source(raw.decode("utf8", errors="replace"))
        for m in _ENUM.finditer(source):
            if m[1] in _ENUMS:
                names = re.findall(r"(?:^|,)\s*([A-Z][A-Z_0-9]*)\b", m[2])
                enums[m[1]] = dict(values=names, source=_location(name, source, m))
        for m in _LIMIT.finditer(source):
            limits[m[1]] = dict(value=int(m[2]), source=_location(name, source, m))
        return source

    read(_SRC + "planner/kernel_registry.hpp")
    type_source = _SRC + "planner/column_type.hpp"
    type_src = read(type_source)
    marker = "ResolveColumnType("
    if not type_src or marker not in type_src:
        type_source = _SRC + "planner/expr_program_lowerer.cpp"
        type_src = read(type_source)
        marker = "TryMapLogicalType"
    body = type_src.partition(marker)[2].partition("\n}")[0]
    types = sorted(set(re.findall(r"case\s+LogicalTypeId::(\w+)\s*:", body)))
    if type_src and not types:
        unresolved.append(type_source)
    join_src = read(_SRC + "planner/fragment_tpch_ops.cpp")
    joins = {m[1]: (m[2], m[3]) for m in _JOIN.finditer(join_src)}
    for filename in _REGISTRARS:
        name = _SRC + filename
        src = read(name)
        calls = list(_CALL.finditer(src))
        if src and not calls:
            unresolved.append(name)
        for call in calls:
            location = _location(name, src, call)
            m = _DESCRIPTOR.match(src, call.end())
            if not m:
                unresolved.append(location)
                continue
            variant, join, op, family, family_key, tier, priority, cpu, compressed, pred, cost = m.groups()
            if join:
                if family_key != join or join not in joins:
                    unresolved.append(location)
                    continue
                variant, family = joins[join]
            if not variant or not family:
                unresolved.append(location)
                continue
            # EnsureBuiltinRegistered runs before RegisterIfMissing. Keep all
            # declaration sites, count a shared variant ID only once.
            item = variants.setdefault(variant, dict(op_class=op, operator_family=family,
                tier=tier, priority=int(priority), supports_cpu=cpu == "true",
                supports_compressed=compressed == "true", predicate=pred, cost=cost, sources=[]))
            item["sources"].append(location)
            if (op, family, tier) != (item["op_class"], item["operator_family"], item["tier"]):
                unresolved.append(location)
    for path in sorted((root / "engine/include").glob("tenzza_*.h")):
        read(path.relative_to(root).as_posix())
    classes = enums.get("LogicalOpClass", {}).get("values", [])
    status = "unknown" if not variants else "partial" if missing or unresolved or not classes else "declared"
    fixture_types = _types()
    primary_classes = sorted({case.name.removeprefix(t.key + "_").upper()
                              for t in fixture_types for case in _primary(t)})
    return dict(status=status, scope="Source declarations only. ABI limits are per kernel.",
                classes=classes, variants=dict(sorted(variants.items())), type_switch_cases=types,
                type_switch_source=type_source if types else None,
                enums=enums, kernel_limits=limits, sources=hashes, missing=missing,
                unresolved=unresolved, generators=dict(families=list(FAMILIES), optional=list(OPTIONAL),
                profiles=list(PROFILES), type_matrix={t.key: t.sql for t in fixture_types},
                primary_classes=primary_classes))
