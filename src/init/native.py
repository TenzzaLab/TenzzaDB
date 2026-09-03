"""Optional native full JSON init frontend."""

from __future__ import annotations

import os
import sys


def _ensure_native_path() -> None:
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
    native_pkg = os.path.join(project_root, "native", "json_init_ext")
    if native_pkg not in sys.path:
        sys.path.insert(0, native_pkg)


def native_status() -> tuple[bool, str | None]:
    """Return whether the compiled parser is callable in this environment."""
    _ensure_native_path()
    try:
        from json_init_ext import parse_jsonl, import_error
    except Exception as exc:
        return False, str(exc)
    return parse_jsonl is not None, None if parse_jsonl is not None else str(import_error)


def native_available() -> bool:
    return native_status()[0]


def parse_jsonl_native(path: str, max_rows: int = 0, emit_scalar_entries: bool = True,
                       emit_string_bytes: bool = False,
                       emit_string_encode: bool = True,
                       emit_string_values: bool = True,
                       num_threads: int = 1,
                       byte_start: int = 0,
                       byte_end: int = 0,
                       materialized_paths=None):
    available, reason = native_status()
    if not available:
        raise RuntimeError(
            'json_init_ext unavailable; install with '
            '`python -m pip install -e native/json_init_ext`: '
            f'{reason}')
    from json_init_ext import parse_jsonl
    return parse_jsonl(path, int(max_rows or 0), bool(emit_scalar_entries),
                       bool(emit_string_bytes), bool(emit_string_encode),
                       bool(emit_string_values), max(1, int(num_threads or 1)),
                       max(0, int(byte_start or 0)), max(0, int(byte_end or 0)),
                       sorted({
                           str(path).strip().upper()
                           for path in (materialized_paths or ())
                           if str(path).strip()
                       }))
