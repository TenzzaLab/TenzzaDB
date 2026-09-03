from pathlib import Path
import gc
import weakref

import pytest

from scripts.experiments.jsonbench.experiment_5090_v3.common import (
    remove_tensda_storage,
)
from src.init.streaming import _stream_spool_dir
from src.storage.io.columnar_storage import ColumnarStorage


def test_remove_tensda_storage_removes_external_arenas(tmp_path, monkeypatch):
    storage = tmp_path / 'storage'
    table = storage / 'JSON_TEST' / 'BLUESKY'
    arena_root = tmp_path / 'arenas'
    target = arena_root / 'BLUESKY-test.arena'
    table.mkdir(parents=True)
    arena_root.mkdir()
    target.write_bytes(b'arena')
    (table / '_tensors.arena').symlink_to(target)
    (table / '_manifest.json').write_text('{}', encoding='utf-8')
    monkeypatch.setenv('TCR_PACKED_STORAGE_ARENA_DIR', str(arena_root))

    remove_tensda_storage(storage)

    assert not storage.exists()
    assert not target.exists()


def test_remove_tensda_storage_rejects_external_target_escape(tmp_path, monkeypatch):
    storage = tmp_path / 'storage'
    table = storage / 'JSON_TEST' / 'BLUESKY'
    arena_root = tmp_path / 'arenas'
    target = tmp_path / 'outside.arena'
    table.mkdir(parents=True)
    arena_root.mkdir()
    target.write_bytes(b'keep')
    (table / '_tensors.arena').symlink_to(target)
    monkeypatch.setenv('TCR_PACKED_STORAGE_ARENA_DIR', str(arena_root))

    with pytest.raises(RuntimeError, match='outside'):
        remove_tensda_storage(storage)

    assert storage.exists()
    assert target.read_bytes() == b'keep'


def test_stream_spool_dir_can_use_external_volume(tmp_path, monkeypatch):
    table = tmp_path / 'storage' / 'JSON_TEST' / 'BLUESKY'
    spool_root = tmp_path / 'spool-volume'
    monkeypatch.setenv('TCR_JSON_STREAM_SPOOL_DIR', str(spool_root))

    spool = _stream_spool_dir(table)

    assert spool.parent == spool_root
    assert spool.name.startswith('.BLUESKY-')
    assert spool.name.endswith('.json-init-spool')


def test_stream_spool_dir_defaults_next_to_table(tmp_path, monkeypatch):
    table = tmp_path / 'storage' / 'JSON_TEST' / 'BLUESKY'
    monkeypatch.delenv('TCR_JSON_STREAM_SPOOL_DIR', raising=False)

    assert _stream_spool_dir(table) == (
        table.parent / '.BLUESKY.json-init-spool'
    )


def test_streamed_json_releases_path_before_requesting_next(tmp_path, monkeypatch):
    released_before_next = []
    saved_ref = [None]

    class PathColumn:
        pass

    class TestStorage(ColumnarStorage):
        def _save_column(self, column, file_path):
            saved_ref[0] = weakref.ref(column)
            return {
                'format': 'char_column',
                'resource': Path(file_path).with_suffix('.char').name,
                'column_meta': {},
            }

    def path_columns():
        yield 'FIRST', PathColumn()
        gc.collect()
        released_before_next.append(saved_ref[0]() is None)
        yield 'SECOND', PathColumn()

    storage = TestStorage(str(tmp_path))
    storage.save_streamed_json_table(
        'BLUESKY', 'J', 1, path_columns(), device='cpu')

    assert released_before_next == [True]
