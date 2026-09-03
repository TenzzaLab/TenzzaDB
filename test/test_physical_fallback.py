import pytest

import config
from src.storage.io.fallback import (
    ExactFallbackError,
    PhysicalIOFallbackError,
    record_exact_fallback,
    record_physical_fallback,
)


def test_physical_fallback_is_rejected_in_strict_mode(monkeypatch):
    monkeypatch.setattr(config, 'physical_io_strict', True)
    with pytest.raises(PhysicalIOFallbackError, match='raw_tensor_arena.gds_range'):
        record_physical_fallback(
            'raw_tensor_arena.gds_range', RuntimeError('injected failure'))


def test_physical_fallback_remains_exact_in_compatibility_mode(monkeypatch):
    monkeypatch.setattr(config, 'physical_io_strict', False)
    monkeypatch.setattr(config, 'columnar_verbose', False)
    record_physical_fallback(
        'packed_tensor_arena.gds_range', RuntimeError('unavailable'))


def test_component_strict_policy_rejects_exact_fallback(monkeypatch):
    monkeypatch.setattr(config, 'columnar_verbose', False)
    with pytest.raises(ExactFallbackError, match='init.gpu_string_builder'):
        record_exact_fallback(
            'init.gpu_string_builder',
            RuntimeError('injected failure'),
            strict=True,
            category='init_builder',
        )
