import os
import sys
from types import SimpleNamespace

import pytest
import torch

import config
from src.storage.io import gds_loader


def test_kvikio_range_eligibility_requires_planned_packed_range(
        tmp_path, monkeypatch):
    arena = tmp_path / '_tensors.arena'
    arena.write_bytes(b'01234567')
    monkeypatch.setattr(config, 'use_kvikio', True)
    monkeypatch.setattr(config, 'gds_threshold', 4)
    monkeypatch.setattr(gds_loader, '_transport_ready', True)

    assert not gds_loader.should_use_gds_range(str(arena), 8)
    assert gds_loader.should_use_gds_range(
        str(arena), 4, allow_compat=True)
    assert not gds_loader.should_use_gds_range(
        str(arena), 3, allow_compat=True)
    assert not gds_loader.should_use_gds_range(
        str(tmp_path / 'missing'), 8, allow_compat=True)

    monkeypatch.setattr(config, 'use_kvikio', False)
    assert not gds_loader.should_use_gds_range(
        str(arena), 8, allow_compat=True)


def test_gds_backend_is_resolved_lazily(monkeypatch):
    gds_loader._kvikio_module.cache_clear()
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    with pytest.raises(RuntimeError, match='requires a CUDA device'):
        gds_loader._kvikio_module()
    gds_loader._kvikio_module.cache_clear()


def test_gds_backend_configures_transport_threads_once(monkeypatch):
    calls = []
    fake_kvikio = SimpleNamespace(
        defaults=SimpleNamespace(set=lambda options: calls.append(options)))
    monkeypatch.setitem(sys.modules, 'kvikio', fake_kvikio)
    monkeypatch.setitem(sys.modules, 'kvikio.defaults', fake_kvikio.defaults)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(config, 'gds_num_threads', 6)
    gds_loader._kvikio_module.cache_clear()
    assert gds_loader._kvikio_module() is fake_kvikio
    assert gds_loader._kvikio_module() is fake_kvikio
    assert calls == [{'num_threads': 6}]
    gds_loader._kvikio_module.cache_clear()


def test_gds_prewarm_respects_transport_policy(monkeypatch):
    monkeypatch.setattr(gds_loader, '_transport_ready', None)
    monkeypatch.setattr(config, 'use_kvikio', False)
    assert not gds_loader.prewarm_gds_transport()


def test_gds_prewarm_initializes_enabled_transport_once(tmp_path, monkeypatch):
    calls = []

    class FakeCuFile:
        def __init__(self, path, mode):
            calls.append(('open', mode))

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def read(self, _buffer):
            calls.append(('read', 4096))
            return 4096

        def write(self, _buffer):
            calls.append(('write', 4096))
            return 4096

    monkeypatch.setattr(config, 'use_kvikio', True)
    monkeypatch.setattr(config, 'master_device', 'cuda:0')
    monkeypatch.setattr(gds_loader, '_transport_ready', None)
    monkeypatch.setattr(
        gds_loader, '_kvikio_module', lambda: SimpleNamespace(CuFile=FakeCuFile))
    fake_buffer = SimpleNamespace(device=torch.device('cuda:0'))
    monkeypatch.setattr(torch, 'zeros', lambda *_args, **_kwargs: fake_buffer)
    monkeypatch.setattr(torch, 'empty', lambda *_args, **_kwargs: fake_buffer)
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda _device: calls.append(('sync', 0)))

    assert gds_loader.prewarm_gds_transport()
    assert gds_loader.prewarm_gds_transport()
    assert calls == [
        ('open', 'w'), ('write', 4096),
        ('open', 'r'), ('read', 4096), ('sync', 0),
    ]


def test_compat_pool_prewarm_uses_generic_sparse_ranges(
        tmp_path, monkeypatch):
    calls = []

    class FakeCuFile:
        def __init__(self, path, mode):
            calls.append(('open', os.path.basename(path), mode))

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def read(self, _buffer, *, file_offset):
            calls.append(('read', file_offset))
            return 8192

    fake_buffer = SimpleNamespace()
    monkeypatch.setattr(config, 'use_kvikio', True)
    monkeypatch.setattr(config, 'gds_compat_prewarm_requests', 4)
    monkeypatch.setattr(config, 'gds_compat_prewarm_bytes', 8192)
    monkeypatch.setattr(config, 'gds_num_threads', 8)
    monkeypatch.setattr(config, 'storage_root', str(tmp_path))
    monkeypatch.setattr(config, 'master_device', 'cuda:0')
    monkeypatch.setattr(gds_loader, '_transport_ready', True)
    monkeypatch.setattr(gds_loader, '_compat_pool_ready', None)
    monkeypatch.setattr(
        gds_loader, '_kvikio_module', lambda: SimpleNamespace(CuFile=FakeCuFile))
    monkeypatch.setattr(torch, 'empty', lambda *_args, **_kwargs: fake_buffer)
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda _device: None)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(gds_loader.gc, 'collect', lambda: None)

    assert gds_loader.prewarm_gds_compat_pool()
    assert gds_loader.prewarm_gds_compat_pool()
    assert [call for call in calls if call[0] == 'read'] == [
        ('read', 0), ('read', 8192), ('read', 16384), ('read', 24576),
    ]
    assert not list(tmp_path.glob('.tcr-kvikio-compat-prewarm-*'))


def test_compat_pool_prewarm_is_disabled_in_plain_mode(monkeypatch):
    monkeypatch.setattr(config, 'use_kvikio', False)
    monkeypatch.setattr(gds_loader, '_compat_pool_ready', None)

    assert not gds_loader.prewarm_gds_compat_pool()


def test_failed_gds_prewarm_disables_range_attempts(tmp_path, monkeypatch):
    arena = tmp_path / '_tensors.arena'
    arena.write_bytes(b'01234567')
    monkeypatch.setattr(config, 'use_kvikio', True)
    monkeypatch.setattr(config, 'gds_threshold', 4)
    monkeypatch.setattr(gds_loader, '_transport_ready', None)
    monkeypatch.setattr(
        gds_loader, '_kvikio_module',
        lambda: (_ for _ in ()).throw(RuntimeError('unavailable')))

    assert not gds_loader.prewarm_gds_transport()
    assert not gds_loader.should_use_gds_range(
        str(arena), 8, allow_compat=True)


def test_gds_range_rejects_invalid_metadata_before_allocation(tmp_path):
    arena = tmp_path / '_tensors.arena'
    arena.write_bytes(b'01234567')

    with pytest.raises(ValueError, match='non-negative'):
        gds_loader.load_tensor_gds_range(
            str(arena), torch.int32, nbytes=4, offset=-1, device='cuda:0')
    with pytest.raises(ValueError, match='not divisible'):
        gds_loader.load_tensor_gds_range(
            str(arena), torch.int32, nbytes=3, offset=0, device='cuda:0')
    with pytest.raises(ValueError, match='does not match'):
        gds_loader.load_tensor_gds_range(
            str(arena), torch.int32, nbytes=8, offset=0,
            shape=(3,), device='cuda:0')
    with pytest.raises(ValueError, match='CUDA target'):
        gds_loader.load_tensor_gds_range(
            str(arena), torch.int32, nbytes=8, offset=0, device='cpu')
