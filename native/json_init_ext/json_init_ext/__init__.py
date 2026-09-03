try:
    from .json_init_ext import parse_jsonl
except Exception as exc:  # pragma: no cover - import-time fallback
    parse_jsonl = None
    import_error = exc
else:
    import_error = None
