import builtins

import config
from src.storage.io.columnar_storage import ColumnarStorage


def test_storage_constructor_does_not_import_gds_backend(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "use_kvikio", True)
    real_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "src.storage.io.gds_loader":
            raise AssertionError("compat-only startup must not import gds_loader")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    storage = ColumnarStorage(str(tmp_path))
    assert storage.base_path == str(tmp_path)


def _packed_char_entry(name, nbytes):
    return {
        'format': 'char_column',
        'resource': f'{name}.char',
        'column_meta': {
            'encode_raw': {
                'format': 'raw_tensor_arena',
                'resource': '../../_tensors.arena',
                'encoding': 'unsigned_bitpack_v1',
                'nbytes': nbytes,
            },
        },
    }


def _packed_raw_entry(name, nbytes):
    return {
        'format': 'raw_column',
        'resource': f'{name}.raw',
        'data': {
            'format': 'raw_tensor_arena',
            'resource': '../../_tensors.arena',
            'encoding': 'frame_bitpack_int64_v1',
            'nbytes': nbytes,
        },
    }


def _compile_paths(storage, tmp_path, path_entries, paths):
    return storage._compile_json_path_plans(
        table_dir=str(tmp_path),
        col_name='J',
        json_meta={'path_entries': path_entries},
        paths_filter=paths,
        eager_string_paths=[],
        array_metadata_paths=[],
        variant_type_paths=[],
        array_element_kinds={},
    )


def test_exact_quoted_path_wins_over_case_folded_candidates(tmp_path):
    storage = ColumnarStorage(str(tmp_path))
    entries = {
        'commit.record.Langs': _packed_char_entry('mixed', 100),
        'commit.record.langs': _packed_char_entry('lower', 100),
    }

    plans = _compile_paths(
        storage, tmp_path, entries, ['commit.record.Langs'])

    assert [plan.path_str for plan in plans] == ['commit.record.Langs']


def test_canonical_unquoted_path_wins_over_case_folded_candidates(tmp_path):
    storage = ColumnarStorage(str(tmp_path))
    entries = {
        'commit.record.Langs': _packed_char_entry('mixed', 100),
        'commit.record.langs': _packed_char_entry('lower', 100),
    }

    plans = _compile_paths(
        storage, tmp_path, entries, ['commit.record.langs'])

    assert [plan.path_str for plan in plans] == ['commit.record.langs']


def test_large_packed_path_batch_enables_compat_transport(tmp_path, monkeypatch):
    monkeypatch.setattr(config, 'gds_compat_packed_batch_threshold', 256)
    storage = ColumnarStorage(str(tmp_path))
    entries = {
        'a': _packed_char_entry('a', 100),
        'b': _packed_char_entry('b', 100),
        'c': _packed_char_entry('c', 100),
    }

    plans = _compile_paths(storage, tmp_path, entries, ['a', 'b', 'c'])

    assert all(plan.allow_compat_packed_transport for plan in plans)


def test_small_packed_path_batch_keeps_mmap_transport(tmp_path, monkeypatch):
    monkeypatch.setattr(config, 'gds_compat_packed_batch_threshold', 256)
    storage = ColumnarStorage(str(tmp_path))
    entries = {'a': _packed_char_entry('a', 100)}

    plans = _compile_paths(storage, tmp_path, entries, ['a'])

    assert not plans[0].allow_compat_packed_transport


def test_numeric_packed_ranges_contribute_to_transport_batch(
        tmp_path, monkeypatch):
    monkeypatch.setattr(config, 'gds_compat_packed_batch_threshold', 256)
    storage = ColumnarStorage(str(tmp_path))
    entries = {
        'a': _packed_char_entry('a', 100),
        'time': _packed_raw_entry('time', 200),
    }

    plans = _compile_paths(storage, tmp_path, entries, ['a', 'time'])

    assert all(plan.allow_compat_packed_transport for plan in plans)


def test_literal_lookup_keeps_enum_payload_deferred(tmp_path):
    storage = ColumnarStorage(str(tmp_path))
    entry = _packed_char_entry('kind', 100)
    entry['column_meta'].update({
        'has_data': True,
        'has_encode': True,
        'enum': True,
        'enum_values_inline': ['commit', 'other'],
    })

    plans = storage._compile_json_path_plans(
        table_dir=str(tmp_path),
        col_name='J',
        json_meta={'path_entries': {'kind': entry}},
        paths_filter=['kind'],
        eager_string_paths=[],
        array_metadata_paths=[],
        variant_type_paths=[],
        array_element_kinds={},
        string_literal_paths=['kind'],
    )

    assert plans[0].load_string_data is False


def test_literal_lookup_restores_non_enum_payload(tmp_path):
    storage = ColumnarStorage(str(tmp_path))
    entry = _packed_char_entry('author', 100)
    entry['column_meta'].update({
        'has_data': True,
        'has_encode': True,
        'enum': False,
    })

    plans = storage._compile_json_path_plans(
        table_dir=str(tmp_path),
        col_name='J',
        json_meta={'path_entries': {'author': entry}},
        paths_filter=['author'],
        eager_string_paths=[],
        array_metadata_paths=[],
        variant_type_paths=[],
        array_element_kinds={},
        string_literal_paths=['author'],
    )

    assert plans[0].load_string_data is True
