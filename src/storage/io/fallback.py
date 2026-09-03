"""Auditable physical-I/O fallback handling."""

from __future__ import annotations

import warnings

import config
from src.utils.init_profiler import add_counter


class ExactFallbackError(RuntimeError):
    """Raised when a component-specific strict policy forbids fallback."""


class PhysicalIOFallbackError(ExactFallbackError):
    """Raised when strict execution forbids a physical-path fallback."""


def _normalized_component(component: str) -> str:
    return ''.join(
        char if char.isalnum() else '_' for char in component.lower()
    ).strip('_')


def record_exact_fallback(
    component: str,
    exc: Exception,
    *,
    strict: bool = False,
    category: str = 'execution',
) -> None:
    """Record one exact fallback and optionally reject it.

    A fallback is exact when the replacement path preserves the same logical
    values and only changes the physical implementation.
    """
    normalized = _normalized_component(component)
    normalized_category = _normalized_component(category)
    add_counter('exact_fallbacks', 1)
    add_counter(f'exact_fallback_{normalized}', 1)
    add_counter(f'exact_fallback_category_{normalized_category}', 1)
    if strict:
        raise ExactFallbackError(
            f'exact fallback is forbidden for {component}: {exc}'
        ) from exc
    if bool(getattr(config, 'columnar_verbose', False)):
        warnings.warn(
            f'{component} fell back to its exact replacement: {exc}',
            RuntimeWarning,
            stacklevel=2,
        )


def record_physical_fallback(component: str, exc: Exception) -> None:
    """Record a physical-I/O fallback and optionally reject it."""
    normalized = _normalized_component(component)
    record_exact_fallback(
        component,
        exc,
        strict=False,
        category='physical_io',
    )
    add_counter('physical_io_fallbacks', 1)
    add_counter(f'physical_io_fallback_{normalized}', 1)
    if bool(getattr(config, 'physical_io_strict', False)):
        raise PhysicalIOFallbackError(
            f'physical I/O fallback is forbidden for {component}: {exc}'
        ) from exc
