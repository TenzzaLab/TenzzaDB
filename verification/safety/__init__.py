# SPDX-License-Identifier: Apache-2.0
"""Instrumented GPU hazard sentinel suite (Compute Sanitizer + ObligationTracker)."""

from __future__ import annotations

from typing import Any

__all__ = [
    "REQUIRED_MANIFEST_PATH",
    "TRIGGER_SPECS",
    "TriggerSpec",
    "load_required_manifest",
    "prepare_trigger_fixture",
    "run_safety_campaign",
    "run_trigger_workload",
]


def __getattr__(name: str) -> Any:
    if name in (
        "REQUIRED_MANIFEST_PATH",
        "TRIGGER_SPECS",
        "TriggerSpec",
        "load_required_manifest",
        "prepare_trigger_fixture",
        "run_trigger_workload",
    ):
        from . import triggers

        return getattr(triggers, name)
    if name == "run_safety_campaign":
        from . import run

        return run.run_safety_campaign
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
