from importlib import import_module

__all__ = [
    "TqexPlannerSession",
    "get_tqex_plan_json",
    "get_tqex_plan",
    "get_tqex_plan_with_profile",
    "execute_tqex_plan",
    "DUCKDB_ROWID_SENTINEL",
    "ScanRequirement",
    "collect_scan_requirements",
]

_LAZY_ATTRS = {
    "TqexPlannerSession": (".duckdb_tqex_bridge", "TqexPlannerSession"),
    "get_tqex_plan_json": (".duckdb_tqex_bridge", "get_tqex_plan_json"),
    "get_tqex_plan": (".duckdb_tqex_bridge", "get_tqex_plan"),
    "get_tqex_plan_with_profile": (".duckdb_tqex_bridge", "get_tqex_plan_with_profile"),
    "execute_tqex_plan": (".tqex_node_factory", "execute_tqex_plan"),
    "DUCKDB_ROWID_SENTINEL": (".scan_requirements", "DUCKDB_ROWID_SENTINEL"),
    "ScanRequirement": (".scan_requirements", "ScanRequirement"),
    "collect_scan_requirements": (".scan_requirements", "collect_scan_requirements"),
}


def __getattr__(name):
    if name not in _LAZY_ATTRS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = _LAZY_ATTRS[name]
    module = import_module(module_name, __name__)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
