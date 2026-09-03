"""Lightweight init-time profiler controlled by TCR_INIT_PROFILE."""

from __future__ import annotations

import atexit
import json
import os
import resource
import threading
import time
from contextlib import contextmanager
from typing import Any

_enabled_value = os.environ.get("TCR_INIT_PROFILE", "")
ENABLED = bool(_enabled_value and _enabled_value != "0")
MEMORY_ENABLED = os.environ.get("TCR_INIT_PROFILE_MEMORY", "").strip().lower() in {
    "1", "true", "yes", "on",
}
_lock = threading.Lock()
_events: list[dict[str, Any]] = []
_counters: dict[str, float] = {}


_MEMORY_EVENT_PREFIXES = (
    "streaming_json_init:",
    "create_json_column:",
    "create_string_column:gpu_",
    "gpu_string_builder:",
    "columnar_save_table:",
    "write_raw_tensor",
)


def _memory_snapshot(name: str) -> dict[str, int]:
    if not MEMORY_ENABLED or not name.startswith(_MEMORY_EVENT_PREFIXES):
        return {}
    rss_pages = 0
    try:
        with open("/proc/self/statm", "r", encoding="ascii") as statm:
            fields = statm.read().split()
        rss_pages = int(fields[1]) if len(fields) > 1 else 0
    except (OSError, ValueError):
        pass
    return {
        "process_rss_bytes": rss_pages * int(os.sysconf("SC_PAGE_SIZE")),
        "process_hwm_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024,
    }


def _profile_path() -> str:
    if _enabled_value and _enabled_value not in {"1", "true", "TRUE", "yes", "YES"}:
        return _enabled_value
    return os.environ.get("TCR_INIT_PROFILE_PATH", "results/init_profile.json")


def record_event(name: str, seconds: float, **extra: Any) -> None:
    if not ENABLED:
        return
    event = {"name": name, "seconds": seconds}
    event.update(extra)
    with _lock:
        _events.append(event)


def add_counter(name: str, value: float) -> None:
    if not ENABLED:
        return
    with _lock:
        _counters[name] = _counters.get(name, 0.0) + float(value)


@contextmanager
def profile_span(name: str, **extra: Any):
    if not ENABLED:
        yield
        return
    start = time.perf_counter()
    try:
        yield
    finally:
        end = time.perf_counter()
        record_event(
            name, end - start, start_perf=start, end_perf=end,
            **_memory_snapshot(name), **extra,
        )


def flush_profile() -> None:
    if not ENABLED:
        return
    path = _profile_path()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with _lock:
        events = list(_events)
        counters = dict(_counters)
    total_by_name: dict[str, float] = {}
    count_by_name: dict[str, int] = {}
    for event in events:
        name = str(event.get("name", ""))
        total_by_name[name] = total_by_name.get(name, 0.0) + float(event.get("seconds", 0.0))
        count_by_name[name] = count_by_name.get(name, 0) + 1
    payload = {
        "events": events,
        "summary": {
            name: {"seconds": seconds, "count": count_by_name[name]}
            for name, seconds in sorted(total_by_name.items(), key=lambda item: item[1], reverse=True)
        },
        "counters": counters,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def reset_profile() -> None:
    """Clear accumulated events after an untimed benchmark warmup."""
    if not ENABLED:
        return
    with _lock:
        _events.clear()
        _counters.clear()


def snapshot_profile() -> dict[str, Any]:
    """Return the same payload shape as flush_profile without writing it."""
    if not ENABLED:
        return {"events": [], "summary": {}, "counters": {}}
    with _lock:
        events = list(_events)
        counters = dict(_counters)
    total_by_name: dict[str, float] = {}
    count_by_name: dict[str, int] = {}
    for event in events:
        name = str(event.get("name", ""))
        total_by_name[name] = total_by_name.get(name, 0.0) + float(event.get("seconds", 0.0))
        count_by_name[name] = count_by_name.get(name, 0) + 1
    return {
        "events": events,
        "summary": {
            name: {"seconds": seconds, "count": count_by_name[name]}
            for name, seconds in sorted(total_by_name.items(), key=lambda item: item[1], reverse=True)
        },
        "counters": counters,
    }


atexit.register(flush_profile)
