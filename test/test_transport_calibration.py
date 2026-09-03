import json

import config

from src.storage.io.transport_calibration import (
    MIB,
    apply_compat_transport_calibration,
    partition_ranges,
    recommend_threshold,
    recommend_thresholds_by_range_count,
)


def test_ranges_cover_the_exact_byte_interval():
    assert partition_ranges(10, 3) == ((0, 4), (4, 3), (7, 3))


def test_recommendation_requires_a_stable_suffix_for_every_shape():
    rows = []
    ratios = {
        (64, 1): 1.10, (64, 2): 1.05,
        (128, 1): 0.90, (128, 2): 0.93,
        (256, 1): 0.80, (256, 2): 0.85,
    }
    for (size, count), ratio in ratios.items():
        rows.append({
            'total_mib': size,
            'range_count': count,
            'paired_ratio_kvikio_over_mmap': ratio,
        })
    assert recommend_threshold(rows, (64, 128, 256), (1, 2), 0.05) == 128


def test_recommendation_rejects_a_larger_regression():
    rows = [
        {'total_mib': 64, 'range_count': 1,
         'paired_ratio_kvikio_over_mmap': 0.80},
        {'total_mib': 128, 'range_count': 1,
         'paired_ratio_kvikio_over_mmap': 1.02},
    ]
    assert recommend_threshold(rows, (64, 128), (1,), 0.0) is None


def test_recommendation_preserves_range_count_specific_crossovers():
    rows = []
    ratios = {
        (4, 1): 1.20, (4, 4): 0.80,
        (8, 1): 1.02, (8, 4): 0.70,
        (16, 1): 0.75, (16, 4): 0.65,
    }
    for (size, count), ratio in ratios.items():
        rows.append({
            'total_mib': size,
            'range_count': count,
            'paired_ratio_kvikio_over_mmap': ratio,
        })
    assert recommend_thresholds_by_range_count(
        rows, (4, 8, 16), (1, 4), 0.05
    ) == {1: 16, 4: 4}


def test_explicit_thresholds_disable_auto_calibration(monkeypatch):
    monkeypatch.setattr(config, 'gds_compat_auto_calibrate', True)
    monkeypatch.setattr(config, 'use_kvikio', True)
    monkeypatch.setattr(config, 'transport_mode', 'auto')
    monkeypatch.setenv('TCR_GDS_THRESHOLD_BYTES', '123')

    assert apply_compat_transport_calibration() is None


def test_calibration_is_cached_and_applies_conservative_thresholds(
        tmp_path, monkeypatch):
    from src.storage.io import transport_calibration as calibration

    monkeypatch.setattr(config, 'gds_compat_auto_calibrate', True)
    monkeypatch.setattr(config, 'use_kvikio', True)
    monkeypatch.setattr(config, 'transport_mode', 'auto')
    monkeypatch.setattr(config, 'storage_root', str(tmp_path))
    monkeypatch.setattr(config, 'master_device', 'cuda:0')
    monkeypatch.setattr(config, 'gds_num_threads', 8)
    monkeypatch.setattr(config, 'gds_threshold', 99 * MIB)
    monkeypatch.setattr(
        config, 'gds_compat_packed_batch_threshold', 99 * MIB)
    monkeypatch.setattr(calibration.torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(
        calibration, '_fingerprint',
        lambda *_args: {'stable': 'fingerprint'},
    )
    calls = []
    result = {
        'recommended_threshold_mib': 16,
        'recommended_single_range_mib': 16,
    }
    monkeypatch.setattr(
        calibration, 'run_calibration',
        lambda *_args, **_kwargs: calls.append(1) or result,
    )
    monkeypatch.setenv(
        'TCR_GDS_COMPAT_CALIBRATION_CACHE_DIR', str(tmp_path / 'cache'))

    assert apply_compat_transport_calibration() == result
    assert config.gds_compat_packed_batch_threshold == 16 * MIB
    assert config.gds_threshold == 16 * MIB
    assert config.gds_compat_calibration_status == 'measured'
    assert apply_compat_transport_calibration() == result
    assert config.gds_compat_calibration_status == 'cache'
    assert calls == [1]
    cache_files = list((tmp_path / 'cache').glob('*.json'))
    assert len(cache_files) == 1
    assert json.loads(cache_files[0].read_text())['result'] == result


def test_corrupt_cache_is_replaced(tmp_path, monkeypatch):
    from src.storage.io import transport_calibration as calibration

    monkeypatch.setattr(config, 'gds_compat_auto_calibrate', True)
    monkeypatch.setattr(config, 'use_kvikio', True)
    monkeypatch.setattr(config, 'transport_mode', 'auto')
    monkeypatch.setattr(config, 'storage_root', str(tmp_path))
    monkeypatch.setattr(config, 'master_device', 'cuda:0')
    monkeypatch.setattr(config, 'gds_num_threads', 8)
    monkeypatch.setattr(calibration.torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(
        calibration, '_fingerprint', lambda *_args: {'same': 'fingerprint'})
    result = {
        'recommended_threshold_mib': 16,
        'recommended_single_range_mib': 16,
    }
    calls = []
    monkeypatch.setattr(
        calibration, 'run_calibration',
        lambda *_args, **_kwargs: calls.append(1) or result,
    )
    cache_root = tmp_path / 'cache'
    monkeypatch.setenv(
        'TCR_GDS_COMPAT_CALIBRATION_CACHE_DIR', str(cache_root))
    assert apply_compat_transport_calibration() == result
    cache_file = next(cache_root.glob('*.json'))
    cache_file.write_text('{bad')
    assert apply_compat_transport_calibration() == result
    assert calls == [1, 1]
    assert config.gds_compat_calibration_status == 'measured'
