import torch
from types import SimpleNamespace

from src.compile import compile_json_query
from src.context import Table_Manager
from src.storage.columns.array_column import ArrayColumn
from src.storage.columns.column import Column
from src.storage.io.columnar_storage import ColumnarStorage
from src.storage.datatype import DataType
from src.storage.io.raw_tensor import write_raw_tensor
from src.storage.io import raw_tensor


class _RecordingStorage:
    def __init__(self):
        self.kwargs = None

    def load_table(self, **kwargs):
        self.kwargs = kwargs
        return object()


def test_force_full_path_load_is_explicit_and_complete(monkeypatch):
    manager = Table_Manager.__new__(Table_Manager)
    manager.columnar_storage = _RecordingStorage()
    manager.metadata_controller = SimpleNamespace(
        list_tables=lambda database: ['BLUESKY'])
    manager.db = 'JSON_TEST'
    monkeypatch.setenv("TCR_EXPERIMENT_FORCE_FULL_PATH_LOAD", "1")

    plan = compile_json_query("""
        SELECT j.kind AS kind, COUNT(*) AS count
        FROM bluesky GROUP BY kind
    """)
    manager.create_new_context_from_plan(
        plan, device='cpu',
    )

    assert manager.columnar_storage.kwargs["selected_columns"] is None
    assert manager.columnar_storage.kwargs["json_paths"] is None
    assert manager.columnar_storage.kwargs["array_metadata_paths"] is None
    assert manager.columnar_storage.kwargs["variant_type_paths"] is None
    assert manager.columnar_storage.kwargs["array_element_kinds"] is None
    assert manager.columnar_storage.kwargs["string_literal_paths"] is None
    assert manager.columnar_storage.kwargs["validity_only_columns"] is None
    assert manager.columnar_storage.kwargs["validity_only_paths"] is None
    assert manager.columnar_storage.kwargs["eager_string_paths"] is None


def test_plan_defers_json_string_payload_without_runner_hints():
    manager = Table_Manager.__new__(Table_Manager)
    manager.columnar_storage = _RecordingStorage()
    manager.metadata_controller = SimpleNamespace(
        list_tables=lambda database: ['BLUESKY'])
    manager.db = 'JSON_TEST'

    plan = compile_json_query("""
        SELECT j.kind AS kind, COUNT(*) AS count
        FROM bluesky GROUP BY kind
    """)
    manager.create_new_context_from_plan(plan, device='cpu')

    assert plan.requirement_maps()['eager_string_paths'] == {'J': []}
    assert manager.columnar_storage.kwargs['eager_string_paths'] == {'J': []}


def test_force_full_component_load_preserves_selected_paths(monkeypatch):
    manager = Table_Manager.__new__(Table_Manager)
    manager.columnar_storage = _RecordingStorage()
    manager.metadata_controller = SimpleNamespace(
        list_tables=lambda database: ['BLUESKY'])
    manager.db = 'JSON_TEST'
    monkeypatch.setenv("TCR_EXPERIMENT_FORCE_FULL_COMPONENT_LOAD", "1")

    plan = compile_json_query("""
        SELECT ARRAY_LENGTH(j.record.images) AS image_count,
               COUNT(*) AS count
        FROM bluesky GROUP BY image_count
    """)
    manager.create_new_context_from_plan(plan, device='cpu')
    kwargs = manager.columnar_storage.kwargs

    assert kwargs['selected_columns'] == ['J']
    assert kwargs['json_paths'] == {'J': ['record.images']}
    assert kwargs['array_metadata_paths'] is None
    assert kwargs['eager_string_paths'] is None


def test_array_length_only_path_is_metadata_only():
    plan = compile_json_query("""
        SELECT ARRAY_LENGTH(j.record.images) AS image_count,
               COUNT(*) AS count
        FROM bluesky GROUP BY image_count
    """)
    assert plan.requirement_maps()['array_metadata_paths'] == {
        "J": ["record.images"]
    }


def test_array_path_used_elsewhere_keeps_elements():
    plan = compile_json_query("""
        SELECT ARRAY_LENGTH(j.record.langs) AS lang_count,
               COUNT(*) AS count
        FROM bluesky
        WHERE ARRAY_CONTAINS(j.record.langs, 'en')
        GROUP BY lang_count
    """)
    assert plan.requirement_maps()['array_metadata_paths'] is None


def test_array_value_projection_keeps_array_elements():
    plan = compile_json_query("""
        SELECT j.record.images AS images, COUNT(*) AS count
        FROM bluesky GROUP BY images
    """)
    requirements = plan.requirement_maps()
    assert requirements['array_metadata_paths'] is None
    assert requirements['json_paths'] == {'J': ['record.images']}


def test_json_type_only_path_uses_variant_type_projection():
    plan = compile_json_query("""
        SELECT JSON_TYPE(j.record.subject) AS subject_type, COUNT(*) AS count
        FROM bluesky WHERE j.record.subject IS NOT NULL
        GROUP BY subject_type
    """)
    assert plan.requirement_maps()['variant_type_paths'] == {
        "J": ["record.subject"]
    }


def test_scalar_is_not_null_loads_only_validity():
    plan = compile_json_query("""
        SELECT j.record.height IS NOT NULL AS has_height, COUNT(*) AS count
        FROM bluesky GROUP BY has_height
    """)
    requirements = plan.requirement_maps()
    assert requirements['validity_only_paths'] == {
        "J": ["record.height"]
    }


def test_validity_plus_value_keeps_value_payload():
    plan = compile_json_query("""
        SELECT j.record.height AS height, COUNT(*) AS count
        FROM bluesky WHERE j.record.height IS NOT NULL GROUP BY height
    """)
    assert plan.requirement_maps()['validity_only_paths'] is None


def test_json_type_path_used_as_value_keeps_full_variant():
    plan = compile_json_query("""
        SELECT j.record.subject AS subject, COUNT(*) AS count
        FROM bluesky GROUP BY subject
    """)
    assert plan.requirement_maps()['variant_type_paths'] is None


def test_array_contains_string_literal_selects_string_elements():
    plan = compile_json_query("""
        SELECT j.kind AS kind, COUNT(*) AS count
        FROM bluesky WHERE ARRAY_CONTAINS(j.record.langs, 'en')
        GROUP BY kind
    """)
    assert plan.requirement_maps()['array_element_kinds'] == {
        "J": {"record.langs": "string"}
    }
    assert plan.requirement_maps()['string_literal_paths'] == {
        "J": ["record.langs"]
    }


def test_string_comparison_declares_literal_lookup_requirement():
    plan = compile_json_query("""
        SELECT j.kind AS kind, COUNT(*) AS count
        FROM bluesky WHERE j.author = 'alice' GROUP BY kind
    """)
    assert plan.requirement_maps()['string_literal_paths'] == {
        'J': ['author']
    }


def test_array_contains_path_used_elsewhere_keeps_all_element_types():
    plan = compile_json_query("""
        SELECT j.record.langs AS langs, COUNT(*) AS count
        FROM bluesky WHERE ARRAY_CONTAINS(j.record.langs, 'en')
        GROUP BY langs
    """)
    assert plan.requirement_maps()['array_element_kinds'] is None


def test_array_physical_lengths_do_not_force_prefix_offsets():
    calls = []

    def load_offsets():
        calls.append(True)
        return torch.tensor([0, 2, 2, 5], dtype=torch.int64)

    column = ArrayColumn(
        None,
        Column(
            torch.empty(0, dtype=torch.int64),
            dtype=DataType.int,
            device="cpu",
        ),
        device="cpu",
        row_lengths=torch.tensor([2, 0, 3], dtype=torch.uint8),
        row_offsets_loader=load_offsets,
        row_count=3,
    )

    assert column.get_array_lengths_slice(1, 3).tolist() == [0, 3]
    assert column.row_offsets_loaded() is False
    assert calls == []
    assert column.row_offsets.tolist() == [0, 2, 2, 5]
    assert calls == [True]


def test_direct_array_lengths_use_compatible_range_transport(monkeypatch):
    calls = []
    expected = torch.tensor([2, 0, 3], dtype=torch.uint8)

    def load_range(base_dir, meta, **kwargs):
        calls.append((base_dir, meta, kwargs))
        return expected

    monkeypatch.setattr(raw_tensor, '_load_packed_storage_range_cuda', load_range)
    meta = {
        'format': 'raw_tensor_arena',
        'resource': '_tensors.arena',
        'encoding': 'delta_prefix_sum',
        'storage_dtype': 'uint8',
        'numel': 4,
        'encoded_numel': 3,
        'nbytes': 3,
        'offset': 16,
    }

    result = raw_tensor.load_delta_prefix_lengths(
        '/arena', meta, device='cuda:0', allow_compat=True)

    assert result is expected
    assert calls[0][2]['allow_compat'] is True
    assert calls[0][2]['count'] == 3


def test_raw_validity_only_load_skips_value_resource(tmp_path):
    isnull_meta = write_raw_tensor(
        torch.tensor([False, True, False]),
        str(tmp_path / 'isnull.bin'),
        role='isnull',
    )
    entry = {
        'format': 'raw_column',
        'resource': 'missing-data.bin',
        'data': {
            'format': 'raw_tensor',
            'resource': 'missing-data.bin',
            'dtype': 'int64',
            'numel': 3,
            'shape': [3],
        },
        'isnull': isnull_meta,
        'dtype': DataType.int,
    }
    storage = ColumnarStorage(str(tmp_path))

    column = storage._load_column(
        str(tmp_path / 'missing-data.bin'),
        device='cpu',
        load_value=False,
        preferred_entry=entry,
    )

    assert column.data is None
    assert column.get_length() == 3
    assert column.isnull.tolist() == [False, True, False]


def test_array_metadata_load_skips_element_resource(tmp_path):
    array_dir = tmp_path / "values.array"
    array_dir.mkdir()
    offsets_meta = write_raw_tensor(
        torch.tensor([0, 2, 2, 5], dtype=torch.int64),
        str(array_dir / "row_offsets.bin"),
        role="array_row_offsets",
    )
    entry = {
        "format": "array_column",
        "resource": "values.array",
        "row_offsets": offsets_meta,
        "isnull": None,
        "elements": {
            "format": "raw_column",
            "resource": "missing-elements.bin",
            "dtype": 0,
        },
        "dtype": 0,
    }

    storage = ColumnarStorage(str(tmp_path))
    column = storage._load_array_column(
        str(array_dir),
        device="cpu",
        load_array_elements=False,
        preferred_entry=entry,
    )

    assert column.elements_loaded is False
    assert column.get_array_lengths().tolist() == [2, 0, 3]
    assert column.elements.get_length() == 0
