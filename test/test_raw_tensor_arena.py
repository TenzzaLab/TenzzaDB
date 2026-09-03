import os

import numpy as np
import pytest
import torch

from src.storage.io.raw_tensor import (
    load_packed_unsigned_tensor,
    load_packed_int64_frames,
    load_raw_tensor,
    raw_tensor_arena,
    write_raw_array_chunks,
    write_raw_tensor,
)


def test_raw_tensor_arena_round_trip(tmp_path):
    nested = tmp_path / "nested"
    nested.mkdir()

    with raw_tensor_arena(str(tmp_path)) as arena_meta:
        ints_meta = write_raw_tensor(
            torch.tensor([1, 2, 3], dtype=torch.int64),
            str(tmp_path / "ints.bin"),
            role="ints",
        )
        bools_meta = write_raw_tensor(
            torch.tensor([True, False, True]),
            str(nested / "bools.bin"),
            role="bools",
        )

    assert arena_meta["resource_count"] == 2
    assert os.path.exists(tmp_path / "_tensors.arena")
    assert not os.path.exists(tmp_path / "ints.bin")
    assert not os.path.exists(nested / "bools.bin")
    assert torch.equal(
        load_raw_tensor(str(tmp_path), ints_meta),
        torch.tensor([1, 2, 3], dtype=torch.int64),
    )
    assert torch.equal(
        load_raw_tensor(str(nested), bools_meta),
        torch.tensor([True, False, True]),
    )


def test_raw_tensor_arena_chunked_array_round_trip(tmp_path):
    with raw_tensor_arena(str(tmp_path)) as arena_meta:
        ints_meta = write_raw_array_chunks(
            [np.array([1, 2], dtype=np.int32), np.array([3, 4], dtype=np.int32)],
            str(tmp_path / 'ints.bin'),
            dtype=np.int32,
            shape=(4,),
            role='ints',
        )
        bools_meta = write_raw_array_chunks(
            [np.array([1, 0]), np.array([1], dtype=np.uint8)],
            str(tmp_path / 'bools.bin'),
            dtype=np.uint8,
            shape=(3,),
            role='bools',
            logical_dtype=torch.bool,
        )

    assert arena_meta['resource_count'] == 2
    assert torch.equal(
        load_raw_tensor(str(tmp_path), ints_meta),
        torch.tensor([1, 2, 3, 4], dtype=torch.int32),
    )
    assert torch.equal(
        load_raw_tensor(str(tmp_path), bools_meta),
        torch.tensor([True, False, True]),
    )


def test_raw_tensor_arena_bitpacks_bool_round_trip(tmp_path, monkeypatch):
    monkeypatch.setenv('TCR_PACKED_BOOL_BITS', '1')
    monkeypatch.setenv('TCR_PACKED_STORAGE_ALIGNMENT', '1')
    expected = torch.tensor(
        [True, False, True, True, False, False, True, False, True],
        dtype=torch.bool,
    )

    with raw_tensor_arena(str(tmp_path)) as arena_meta:
        bools_meta = write_raw_tensor(
            expected,
            str(tmp_path / 'bools.bin'),
            role='bools',
        )

    assert bools_meta['encoding'] == 'bitpack_little'
    assert bools_meta['logical_dtype'] == 'bool'
    assert bools_meta['storage_dtype'] == 'uint8'
    assert bools_meta['numel'] == 9
    assert bools_meta['nbytes'] == 2
    assert arena_meta['nbytes'] == 2
    assert torch.equal(load_raw_tensor(str(tmp_path), bools_meta), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('count', [0, 1, 9, 31, 32, 33, 1000003])
def test_raw_tensor_arena_bitpacked_bool_cuda_round_trip(
    tmp_path, monkeypatch, count
):
    monkeypatch.setenv('TCR_PACKED_BOOL_BITS', '1')
    expected = (torch.arange(count, dtype=torch.int64) % 3 == 0)
    with raw_tensor_arena(str(tmp_path), enabled=True):
        metadata = write_raw_tensor(
            expected,
            str(tmp_path / 'bools.bin'),
            role='bools',
        )

    restored = load_raw_tensor(str(tmp_path), metadata, device='cuda:0')
    assert restored.dtype == torch.bool
    assert torch.equal(restored.cpu(), expected)


def test_raw_tensor_arena_compacts_safe_int64_offsets(tmp_path, monkeypatch):
    monkeypatch.setenv('TCR_PACKED_OFFSET_INT32', '1')
    monkeypatch.setenv('TCR_PACKED_STORAGE_ALIGNMENT', '1')
    expected = torch.tensor([0, 7, 2**31 - 1], dtype=torch.int64)

    with raw_tensor_arena(str(tmp_path)) as arena_meta:
        offsets_meta = write_raw_tensor(
            expected,
            str(tmp_path / 'offsets.bin'),
            role='array_row_offsets',
        )

    assert offsets_meta['storage_dtype'] == 'int32'
    assert offsets_meta['logical_dtype'] == 'int64'
    assert offsets_meta['nbytes'] == 12
    assert arena_meta['nbytes'] == 12
    assert torch.equal(load_raw_tensor(str(tmp_path), offsets_meta), expected)


def test_raw_tensor_arena_delta_encodes_array_offsets(tmp_path, monkeypatch):
    monkeypatch.setenv('TCR_PACKED_ARRAY_OFFSET_DELTA', '1')
    monkeypatch.setenv('TCR_PACKED_STORAGE_ALIGNMENT', '1')
    expected = torch.tensor([0, 2, 5, 5, 9], dtype=torch.int32)

    with raw_tensor_arena(str(tmp_path)):
        offsets_meta = write_raw_tensor(
            expected,
            str(tmp_path / 'offsets.bin'),
            role='array_row_offsets',
        )

    assert offsets_meta['encoding'] == 'delta_prefix_sum'
    assert offsets_meta['storage_dtype'] == 'uint8'
    assert offsets_meta['encoded_numel'] == 4
    assert offsets_meta['nbytes'] == 4
    assert torch.equal(load_raw_tensor(str(tmp_path), offsets_meta), expected)
    restored_int64 = load_raw_tensor(
        str(tmp_path),
        offsets_meta,
        target_dtype=torch.int64,
    )
    assert restored_int64.dtype == torch.int64
    assert torch.equal(restored_int64, expected.to(torch.int64))


def test_raw_tensor_arena_delta_offsets_uses_int32_for_wide_delta(
    tmp_path, monkeypatch
):
    monkeypatch.setenv('TCR_PACKED_ARRAY_OFFSET_DELTA', '1')
    monkeypatch.setenv('TCR_PACKED_STORAGE_ALIGNMENT', '1')
    expected = torch.tensor([7, 307, 700], dtype=torch.int64)

    with raw_tensor_arena(str(tmp_path)):
        offsets_meta = write_raw_tensor(
            expected,
            str(tmp_path / 'offsets.bin'),
            role='array_row_offsets',
        )

    assert offsets_meta['storage_dtype'] == 'int32'
    assert offsets_meta['base_value'] == 7
    assert torch.equal(load_raw_tensor(str(tmp_path), offsets_meta), expected)


def test_raw_tensor_arena_delta_offsets_falls_back_if_not_monotonic(
    tmp_path, monkeypatch
):
    monkeypatch.setenv('TCR_PACKED_ARRAY_OFFSET_DELTA', '1')
    expected = torch.tensor([0, 4, 3], dtype=torch.int32)

    with raw_tensor_arena(str(tmp_path)):
        offsets_meta = write_raw_tensor(
            expected,
            str(tmp_path / 'offsets.bin'),
            role='array_row_offsets',
        )

    assert offsets_meta.get('encoding') is None
    assert torch.equal(load_raw_tensor(str(tmp_path), offsets_meta), expected)


def test_raw_tensor_arena_delta_offsets_cuda_round_trip(tmp_path, monkeypatch):
    if not torch.cuda.is_available():
        return
    monkeypatch.setenv('TCR_PACKED_ARRAY_OFFSET_DELTA', '1')
    monkeypatch.setenv('TCR_PACKED_STORAGE_ALIGNMENT', '1')
    expected = torch.tensor([0, 2, 5, 5, 9], dtype=torch.int32)

    with raw_tensor_arena(str(tmp_path)):
        offsets_meta = write_raw_tensor(
            expected,
            str(tmp_path / 'offsets.bin'),
            role='array_row_offsets',
        )

    actual = load_raw_tensor(str(tmp_path), offsets_meta, device='cuda')

    assert actual.is_cuda
    assert actual.dtype == torch.int32
    assert torch.equal(actual.cpu(), expected)


def test_raw_tensor_arena_block_delta_int64_round_trip(
    tmp_path, monkeypatch
):
    monkeypatch.setenv('TCR_PACKED_INT64_BLOCK_DELTA', '1')
    monkeypatch.setenv('TCR_PACKED_INT64_BLOCK_ELEMENTS', '3')
    monkeypatch.setenv('TCR_PACKED_STORAGE_ALIGNMENT', '1')
    expected = torch.tensor(
        [
            -10,
            -8,
            -9,
            4,
            4 + 2**32 - 1,
            9,
            -5,
        ],
        dtype=torch.int64,
    )
    with raw_tensor_arena(str(tmp_path)):
        metadata = write_raw_tensor(
            expected,
            str(tmp_path / 'values.bin'),
            role='column_data',
        )

    assert metadata['encoding'] == 'block_delta_unsigned'
    assert metadata['nbytes'] == expected.numel() * 4 + 3 * 8
    assert torch.equal(
        load_raw_tensor(str(tmp_path), metadata),
        expected,
    )
    if torch.cuda.is_available():
        actual = load_raw_tensor(
            str(tmp_path), metadata, device='cuda'
        )
        assert torch.equal(actual.cpu(), expected)


def test_raw_tensor_arena_block_delta_int64_wide_block_falls_back(
    tmp_path, monkeypatch
):
    monkeypatch.setenv('TCR_PACKED_INT64_BLOCK_DELTA', '1')
    monkeypatch.setenv('TCR_PACKED_INT64_BLOCK_ELEMENTS', '2')
    expected = torch.tensor([0, 2**32], dtype=torch.int64)
    with raw_tensor_arena(str(tmp_path)):
        metadata = write_raw_tensor(
            expected,
            str(tmp_path / 'values.bin'),
            role='column_data',
        )
    assert metadata.get('encoding') is None
    assert torch.equal(
        load_raw_tensor(str(tmp_path), metadata),
        expected,
    )


def test_raw_tensor_arena_frame_bitpack_int64_round_trip(
    tmp_path, monkeypatch
):
    monkeypatch.setenv('TCR_PACKED_INT64_FRAME_BITPACK', '1')
    monkeypatch.setenv('TCR_PACKED_INT64_FRAME_ELEMENTS', '4')
    monkeypatch.setenv('TCR_PACKED_STORAGE_ALIGNMENT', '1')
    expected = torch.tensor(
        [
            base + delta
            for base in range(-10_000, 10_000, 200)
            for delta in (-10, -8, -9, 4)
        ],
        dtype=torch.int64,
    )
    with raw_tensor_arena(str(tmp_path)):
        metadata = write_raw_tensor(
            expected,
            str(tmp_path / 'values.bin'),
            role='column_data',
        )

    assert metadata['encoding'] == 'frame_bitpack_int64_v1'
    assert metadata['frame_elements'] == 4
    assert torch.equal(
        load_raw_tensor(str(tmp_path), metadata),
        expected,
    )
    if torch.cuda.is_available():
        actual = load_raw_tensor(
            str(tmp_path), metadata, device='cuda'
        )
        assert torch.equal(actual.cpu(), expected)


def test_raw_tensor_arena_selects_smaller_delta_frames(
    tmp_path, monkeypatch
):
    monkeypatch.setenv('TCR_PACKED_INT64_FRAME_BITPACK', '1')
    monkeypatch.setenv('TCR_PACKED_INT64_FRAME_ELEMENTS', '4096')
    monkeypatch.setenv('TCR_PACKED_INT64_DELTA_FRAME', '1')
    monkeypatch.setenv('TCR_PACKED_INT64_DELTA_FRAME_ELEMENTS', '128')
    monkeypatch.setenv('TCR_PACKED_STORAGE_ALIGNMENT', '1')
    expected = torch.cumsum(
        torch.arange(1, 2049, dtype=torch.int64) % 17,
        dim=0,
    ) - 10**15
    with raw_tensor_arena(str(tmp_path)):
        metadata = write_raw_tensor(
            expected,
            str(tmp_path / 'values.bin'),
            role='column_data',
        )

    assert metadata['encoding'] == 'delta_frame_bitpack_int64_v1'
    assert metadata['offsets_dtype'] == 'int32'
    assert metadata['frame_elements'] == 128
    assert torch.equal(
        load_raw_tensor(str(tmp_path), metadata),
        expected,
    )
    if torch.cuda.is_available():
        physical = load_packed_int64_frames(
            str(tmp_path), metadata, device='cuda'
        )
        assert physical.__class__.__name__ == 'PackedInt64DeltaFrames'
        assert torch.equal(physical.decode().cpu(), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA is unavailable')
def test_packed_block_delta_tensor_decodes_arbitrary_slices():
    from src.storage.encoding.block_delta import PackedBlockDeltaTensor

    block_elements = 4
    values = torch.tensor(
        [100, 102, 101, 109, -5, 0, 7, -1, 2**40, 2**40 + 9],
        dtype=torch.int64,
    )
    bases = torch.tensor([100, -5, 2**40], dtype=torch.int64)
    encoded = torch.empty(values.numel(), dtype=torch.int32)
    for block_index, start in enumerate(range(0, values.numel(), block_elements)):
        end = min(values.numel(), start + block_elements)
        deltas = (
            values[start:end].numpy() - int(bases[block_index])
        ).astype(np.uint32, copy=False)
        encoded[start:end] = torch.from_numpy(deltas.view(np.int32))

    packed = PackedBlockDeltaTensor(
        encoded=encoded.cuda(),
        bases=bases.cuda(),
        count=values.numel(),
        block_elements=block_elements,
    )

    assert torch.equal(packed.decode().cpu(), values)
    assert torch.equal(packed.decode_slice(2, 9).cpu(), values[2:9])
    assert packed.decode_slice(4, 4).numel() == 0
    with pytest.raises(IndexError):
        packed.decode_slice(-1, 1)
    with pytest.raises(IndexError):
        packed.decode_slice(0, values.numel() + 1)


@pytest.mark.parametrize('bit_width', [1, 2, 5, 7, 16, 22, 31])
def test_raw_tensor_arena_unsigned_bitpack_round_trip(
    tmp_path, monkeypatch, bit_width
):
    monkeypatch.setenv('TCR_PACKED_UNSIGNED_BITPACK', '1')
    monkeypatch.setenv('TCR_PACKED_UNSIGNED_MIN_ELEMENTS', '1')
    monkeypatch.setenv('TCR_PACKED_STORAGE_ALIGNMENT', '1')
    maximum = (1 << bit_width) - 1
    expected = torch.tensor(
        [0, maximum, 1, maximum // 2, 0, maximum] * 20,
        dtype=torch.int32,
    )
    with raw_tensor_arena(str(tmp_path)):
        metadata = write_raw_tensor(
            expected,
            str(tmp_path / 'values.bin'),
            role='encode',
        )
    assert metadata['encoding'] == 'unsigned_bitpack_v1'
    assert metadata['bit_width'] == bit_width
    assert torch.equal(
        load_raw_tensor(str(tmp_path), metadata),
        expected,
    )
    if torch.cuda.is_available():
        packed = load_packed_unsigned_tensor(
            str(tmp_path), metadata, device='cuda'
        )
        assert torch.equal(packed.decode().cpu(), expected)
        actual = load_raw_tensor(
            str(tmp_path), metadata, device='cuda'
        )
        assert torch.equal(actual.cpu(), expected)


@pytest.mark.parametrize('role', ['variant_which', 'variant_offsets'])
def test_raw_tensor_arena_bitpacks_variant_mappings(
    tmp_path, monkeypatch, role
):
    monkeypatch.setenv('TCR_PACKED_UNSIGNED_BITPACK', '1')
    monkeypatch.setenv('TCR_PACKED_UNSIGNED_MIN_ELEMENTS', '1')
    monkeypatch.setenv('TCR_PACKED_STORAGE_ALIGNMENT', '1')
    values = [-1, 0, 1, 0]
    expected = torch.tensor(values * 32, dtype=torch.int32)
    with raw_tensor_arena(str(tmp_path)):
        metadata = write_raw_tensor(
            expected,
            str(tmp_path / 'mapping.bin'),
            role=role,
        )
    assert metadata['encoding'] == 'unsigned_bitpack_v1'
    assert metadata['bit_width'] == 2
    assert metadata['value_base'] == -1
    assert metadata['nbytes'] < expected.numel() * expected.element_size()
    assert torch.equal(load_raw_tensor(str(tmp_path), metadata), expected)
    if torch.cuda.is_available():
        packed = load_packed_unsigned_tensor(
            str(tmp_path), metadata, device='cuda'
        )
        assert torch.equal(packed.decode().cpu(), expected)
        actual = load_raw_tensor(str(tmp_path), metadata, device='cuda')
        assert torch.equal(actual.cpu(), expected)


def test_raw_tensor_arena_unsigned_bitpack_fallbacks(
    tmp_path, monkeypatch
):
    monkeypatch.setenv('TCR_PACKED_UNSIGNED_BITPACK', '1')
    monkeypatch.setenv('TCR_PACKED_UNSIGNED_MIN_ELEMENTS', '1')
    for index, expected in enumerate((
        torch.tensor([-1, 0, 1], dtype=torch.int32),
        torch.tensor([0, 2**31], dtype=torch.int64),
    )):
        with raw_tensor_arena(str(tmp_path / str(index))):
            metadata = write_raw_tensor(
                expected,
                str(tmp_path / str(index) / 'values.bin'),
                role='encode',
            )
        assert metadata.get('encoding') is None
        assert torch.equal(
            load_raw_tensor(str(tmp_path / str(index)), metadata),
            expected,
        )


@pytest.mark.parametrize('bit_width', [1, 2, 5, 22, 31])
def test_standalone_raw_tensor_unsigned_bitpack_round_trip(
    tmp_path, monkeypatch, bit_width
):
    monkeypatch.setenv('TCR_PACKED_UNSIGNED_BITPACK', '1')
    monkeypatch.setenv('TCR_PACKED_UNSIGNED_MIN_ELEMENTS', '1')
    maximum = (1 << bit_width) - 1
    expected = torch.tensor(
        [0, maximum, 1, maximum // 2, 0, maximum] * 20,
        dtype=torch.int32,
    )
    metadata = write_raw_tensor(
        expected,
        str(tmp_path / 'values.bin'),
        role='encode',
        pack_into_arena=False,
    )
    assert metadata['format'] == 'raw_tensor'
    assert metadata['encoding'] == 'unsigned_bitpack_v1'
    assert metadata['bit_width'] == bit_width
    assert metadata['nbytes'] == (metadata['word_count'] * 4)
    assert torch.equal(
        load_raw_tensor(str(tmp_path), metadata),
        expected,
    )
    if torch.cuda.is_available():
        actual = load_raw_tensor(
            str(tmp_path), metadata, device='cuda'
        )
        assert torch.equal(actual.cpu(), expected)


def test_unsigned_bitpack_keeps_string_payload_random_access(
    tmp_path, monkeypatch
):
    monkeypatch.setenv('TCR_PACKED_UNSIGNED_BITPACK', '1')
    monkeypatch.setenv('TCR_PACKED_UNSIGNED_MIN_ELEMENTS', '1')
    expected = torch.arange(128, dtype=torch.uint8)
    for role in ('char_arr', 'str_start', 'str_length', 'offsets'):
        metadata = write_raw_tensor(
            expected,
            str(tmp_path / f'{role}.bin'),
            role=role,
            pack_into_arena=False,
        )
        assert metadata.get('encoding') is None
        assert torch.equal(
            load_raw_tensor(str(tmp_path), metadata),
            expected,
        )


def test_packed_unsigned_tensor_preserves_signed_value_base():
    from src.storage.encoding.unsigned_bitpack import (
        PackedUnsignedTensor,
        pack_unsigned_words,
    )

    expected = torch.tensor([-1, 0, 1, 0] * 17, dtype=torch.int8)
    words = pack_unsigned_words(
        expected.numpy().astype(np.int64) + 1,
        bit_width=2,
    ).view(np.int32)
    packed = PackedUnsignedTensor(
        torch.from_numpy(words),
        expected.numel(),
        2,
        expected.dtype,
        value_base=-1,
    )
    assert torch.equal(packed.decode(), expected)
    assert torch.equal(packed.decode_slice(3, 11), expected[3:11])
    assert torch.equal(
        packed.equals_slice(0, expected.numel(), -1),
        expected == -1,
    )
    assert not packed.equals_slice(0, expected.numel(), 2).any()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('bit_width', [1, 2, 5, 22, 31])
def test_packed_unsigned_tensor_slice_and_equals(bit_width):
    from src.storage.encoding.unsigned_bitpack import (
        PackedUnsignedTensor,
        pack_unsigned_words,
    )

    maximum = (1 << bit_width) - 1
    expected = torch.tensor(
        [0, maximum, min(1, maximum), maximum // 2,
         min(3, maximum), maximum] * 1003,
        dtype=torch.int32,
    )
    words = pack_unsigned_words(
        expected.numpy(), bit_width
    ).view(np.int32)
    packed = PackedUnsignedTensor(
        torch.from_numpy(words).to('cuda'),
        expected.numel(),
        bit_width,
        expected.dtype,
    )
    start, end = 7, expected.numel() - 11
    assert torch.equal(
        packed.decode_slice(start, end).cpu(),
        expected[start:end],
    )
    target = int(expected[19])
    assert torch.equal(
        packed.equals_slice(start, end, target).cpu(),
        expected[start:end] == target,
    )
    assert not packed.equals_slice(start, end, maximum + 1).any()


def test_raw_tensor_arena_keeps_wide_int64_offsets(tmp_path, monkeypatch):
    monkeypatch.setenv('TCR_PACKED_OFFSET_INT32', '1')
    monkeypatch.setenv('TCR_PACKED_STORAGE_ALIGNMENT', '1')
    expected = torch.tensor([0, 2**31], dtype=torch.int64)

    with raw_tensor_arena(str(tmp_path)) as arena_meta:
        offsets_meta = write_raw_tensor(
            expected,
            str(tmp_path / 'offsets.bin'),
            role='str_start',
        )

    assert offsets_meta['storage_dtype'] == 'int64'
    assert offsets_meta['logical_dtype'] == 'int64'
    assert offsets_meta['nbytes'] == 16
    assert arena_meta['nbytes'] == 16
    assert torch.equal(load_raw_tensor(str(tmp_path), offsets_meta), expected)


def test_raw_tensor_arena_external_storage_round_trip(tmp_path, monkeypatch):
    table_dir = tmp_path / 'storage' / 'JSON_TEST' / 'BLUESKY'
    external_dir = tmp_path / 'arena-volume'
    monkeypatch.setenv('TCR_PACKED_STORAGE_ARENA_DIR', str(external_dir))

    with raw_tensor_arena(str(table_dir)) as arena_meta:
        values_meta = write_raw_tensor(
            torch.tensor([10, 20, 30], dtype=torch.int32),
            str(table_dir / 'values.bin'),
            role='values',
        )

    arena_link = table_dir / '_tensors.arena'
    external_files = list(external_dir.glob('*.arena'))
    assert arena_link.is_symlink()
    assert len(external_files) == 1
    assert arena_link.resolve() == external_files[0]
    assert arena_meta['resource'] == '_tensors.arena'
    assert values_meta['resource'] == '_tensors.arena'
    assert not (table_dir / 'values.bin').exists()
    assert torch.equal(
        load_raw_tensor(str(table_dir), values_meta),
        torch.tensor([10, 20, 30], dtype=torch.int32),
    )


def test_raw_tensor_arena_external_storage_reuses_target(tmp_path, monkeypatch):
    table_dir = tmp_path / 'storage' / 'BLUESKY'
    external_dir = tmp_path / 'arena-volume'
    monkeypatch.setenv('TCR_PACKED_STORAGE_ARENA_DIR', str(external_dir))

    with raw_tensor_arena(str(table_dir)):
        write_raw_tensor(
            torch.arange(1024, dtype=torch.int64),
            str(table_dir / 'first.bin'),
        )
    first_target = (table_dir / '_tensors.arena').resolve()
    first_size = first_target.stat().st_size

    with raw_tensor_arena(str(table_dir)) as arena_meta:
        write_raw_tensor(
            torch.tensor([7], dtype=torch.int64),
            str(table_dir / 'second.bin'),
        )

    assert (table_dir / '_tensors.arena').resolve() == first_target
    assert len(list(external_dir.glob('*.arena'))) == 1
    assert first_target.stat().st_size < first_size
    assert arena_meta['nbytes'] == 8
