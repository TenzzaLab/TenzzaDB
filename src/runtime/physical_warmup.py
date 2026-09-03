"""Query-independent warmup for packed physical operator capabilities."""

from __future__ import annotations

import numpy as np
import torch
import config

from src.compile import compile_json_query
from src.runtime.executor import execute_json_plan
from src.runtime.domain_aggregate import group_count_by_domain
from src.runtime.result_labels import make_label_column
from src.storage import Column, DataType, Table
from src.storage.columns.array_column import ArrayColumn
from src.storage.columns.column import CharColumn
from src.storage.columns.json_column import JsonColumn
from src.storage.columns.variant_column import VariantColumn
from src.storage.encoding.unsigned_bitpack import PackedUnsignedTensor, pack_unsigned_words


def _int32_bits(values: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(values.view(np.int32))


def _packed_delta_column(values: np.ndarray, device) -> Column:
    """Build a synthetic packed int64 column using the storage policy."""
    from src.storage.encoding.delta_frame_bitpack import (
        PackedInt64DeltaFrames,
        pack_int64_delta_frames,
    )

    values = np.asarray(values, dtype=np.int64).reshape(-1)
    frame_elements = (
        config.packed_storage_config().int64_delta_frame_elements
    )
    packed = pack_int64_delta_frames(values, frame_elements)
    if packed is None:
        raise RuntimeError("synthetic int64 warmup values are not packable")
    words, first, widths, offsets = packed
    physical = PackedInt64DeltaFrames(
        _int32_bits(words).to(device),
        torch.from_numpy(first).to(device),
        torch.from_numpy(widths).to(device),
        torch.from_numpy(offsets).to(device),
        int(values.size),
        frame_elements,
    )
    bounds = (
        [int(values.min()), int(values.max())]
        if values.size
        else None
    )
    return Column(
        physical,
        dtype=DataType.int,
        device=device,
        raw_min_max=bounds,
        logical_length=int(values.size),
    )


def _warmup_packed_int64_codecs(device) -> None:
    """Compile every query-independent int64 physical decoder capability."""
    from src.storage.encoding.delta_frame_bitpack import (
        PackedInt64DeltaFrames,
        pack_int64_delta_frames,
    )
    from src.storage.encoding.frame_bitpack import (
        DEFAULT_FRAME_CANDIDATES,
        PackedInt64Frames,
        pack_int64_frames,
    )

    # Triton specializes these kernels by the physical frame size selected at
    # Init, so compile the complete storage-policy domain before Cold timing.
    for frame_elements in DEFAULT_FRAME_CANDIDATES:
        count = frame_elements * 2 + 3
        values = np.arange(count, dtype=np.int64) * 17 - np.int64(1 << 40)
        words, bases, widths, offsets = pack_int64_frames(
            values, frame_elements
        )
        physical = PackedInt64Frames(
            _int32_bits(words).to(device),
            torch.from_numpy(bases).to(device),
            torch.from_numpy(widths).to(device),
            torch.from_numpy(offsets).to(device),
            count,
            frame_elements,
        )
        physical.decode_slice(1, count - 1)

    delta_frame_elements = (
        config.packed_storage_config().int64_delta_frame_elements
    )
    count = delta_frame_elements * 2 + 3
    values = np.cumsum(
        ((np.arange(count, dtype=np.int64) % 7) - 3),
        dtype=np.int64,
    ) + np.int64(1 << 42)
    words, first, widths, offsets = pack_int64_delta_frames(
        values, delta_frame_elements
    )
    physical = PackedInt64DeltaFrames(
        _int32_bits(words).to(device),
        torch.from_numpy(first).to(device),
        torch.from_numpy(widths).to(device),
        torch.from_numpy(offsets).to(device),
        count,
        delta_frame_elements,
    )
    physical.decode_slice(1, count - 1)
    physical.decode()


def _warmup_delta_prefix_offsets(device, count: int) -> torch.Tensor:
    """Initialize compact array-length expansion used by Arena loading."""
    encoded = torch.from_numpy(
        ((np.arange(count, dtype=np.uint32) % 4) + 1).astype(np.uint8)
    ).to(device)
    offsets = torch.empty(count + 1, dtype=torch.int64, device=device)
    offsets[0] = 0
    torch.cumsum(encoded, dim=0, dtype=torch.int64, out=offsets[1:])
    return offsets


def _packed(values: np.ndarray, bit_width: int, dtype, device):
    words = pack_unsigned_words(values, bit_width).view(np.int32)
    return PackedUnsignedTensor(
        torch.from_numpy(words).to(device),
        int(values.size),
        bit_width,
        dtype,
    )


def _enum(values: np.ndarray, domain: int, device) -> CharColumn:
    bit_width = max(1, int(domain - 1).bit_length())
    dtype = torch.int8 if bit_width <= 7 else torch.int16
    return CharColumn(
        dtype=DataType.enum,
        data=None,
        device=device,
        enum=True,
        packed_encode=_packed(
            values.astype(np.uint32, copy=False), bit_width, dtype, device
        ),
        display_values=[f"v{index}" for index in range(domain)],
        raw_min_max=[0, domain - 1],
    )


def _warmup_plan_executor(device, count: int) -> None:
    """Exercise generic grouped-plan capabilities on synthetic columns."""
    row_ids = np.arange(count, dtype=np.int32)
    packed_time_values = (
        np.int64(1_732_206_349_000_167)
        + np.arange(count, dtype=np.int64) * np.int64(1_000_003)
    )
    lengths = torch.from_numpy((row_ids % 4).astype(np.int64)).to(device)
    offsets = torch.empty(count + 1, dtype=torch.int64, device=device)
    offsets[0] = 0
    offsets[1:] = lengths.cumsum(0)
    element_count = int(offsets[-1].item())
    variant_which = torch.from_numpy((row_ids % 2).astype(np.int8)).to(device)
    variant_offsets = torch.div(
        torch.arange(count, dtype=torch.int32, device=device),
        2,
        rounding_mode="floor",
    )
    paths = {
        "PREDICATE": _enum(row_ids % 2, 2, device),
        "GROUP_KEY": _enum(row_ids % 32, 32, device),
        "DISTINCT_KEY": _enum(row_ids % 257, 257, device),
        "MEASURE": Column(
            torch.from_numpy((row_ids * 17).astype(np.int64)).to(device),
            dtype=DataType.int,
            device=device,
            raw_min_max=[0, int((count - 1) * 17)],
        ),
        "PACKED_TIME": _packed_delta_column(packed_time_values, device),
        "ARRAY_VALUE": ArrayColumn(
            offsets,
            Column(
                torch.arange(element_count, dtype=torch.int32, device=device),
                dtype=DataType.int,
                device=device,
            ),
            dtype=DataType.array,
            device=device,
        ),
        "STRING_ARRAY": ArrayColumn(
            offsets,
            _enum(np.arange(element_count, dtype=np.int32) % 8, 8, device),
            dtype=DataType.array,
            device=device,
        ),
        "VARIANT_VALUE": VariantColumn(
            {
                0: _enum(np.arange((count + 1) // 2) % 7, 7, device),
                1: Column(
                    torch.arange(count // 2, dtype=torch.int32, device=device),
                    dtype=DataType.object,
                    device=device,
                ),
            },
            variant_which,
            variant_offsets,
            dtype=DataType.variant,
            device=device,
            isnull=torch.zeros(count, dtype=torch.bool, device=device),
        ),
    }
    table = Table(
        ["J"],
        [JsonColumn(paths, device=device, use_fst=False)],
        length=count,
        device=device,
    )
    statements = (
        """SELECT j.group_key AS k, COUNT(*) AS n FROM synthetic
           WHERE j.predicate = 'v1' GROUP BY k ORDER BY n DESC""",
        """SELECT j.group_key AS k, COUNT(DISTINCT j.distinct_key) AS n
           FROM synthetic WHERE j.predicate = 'v1'
           GROUP BY k ORDER BY n DESC""",
        """SELECT j.group_key AS k, MIN(j.measure) AS lo, MAX(j.measure) AS hi
           FROM synthetic WHERE j.predicate = 'v1'
           GROUP BY k ORDER BY k""",
        """SELECT j.group_key AS k,
                  EXTRACT(HOUR FROM j.packed_time) AS h, COUNT(*) AS n
           FROM synthetic WHERE j.predicate IN ('v0', 'v1')
           GROUP BY k, h ORDER BY h, k""",
        """SELECT j.group_key AS k, MIN(j.packed_time) AS lo,
                  MAX(j.packed_time) AS hi
           FROM synthetic WHERE j.predicate = 'v1'
           GROUP BY k ORDER BY k""",
        """SELECT ARRAY_LENGTH(j.array_value) AS k, COUNT(*) AS n
           FROM synthetic WHERE j.predicate = 'v1'
           GROUP BY k ORDER BY n DESC""",
        """SELECT j.group_key AS k, COUNT(*) AS n FROM synthetic
           WHERE j.predicate = 'v1'
             AND ARRAY_CONTAINS(j.string_array, 'v1')
           GROUP BY k ORDER BY n DESC""",
        """SELECT JSON_TYPE(j.variant_value) AS k, COUNT(*) AS n
           FROM synthetic WHERE j.variant_value IS NOT NULL
           GROUP BY k ORDER BY n DESC""",
    )
    for statement in statements:
        execute_json_plan(table, compile_json_query(statement), compact=True)


def warmup_packed_domain_operators(device) -> None:
    """Initialize kernels used by packed predicates and bounded aggregation."""
    device = torch.device(device)
    if device.type != "cuda":
        return
    # Initialize generic codec and transport capabilities before a benchmark's
    # Cold boundary without opening or caching any benchmark resource.
    from src.storage.io.gds_loader import (
        prewarm_gds_compat_pool,
        prewarm_gds_transport,
    )
    from src.storage.io import raw_tensor as _raw_tensor  # noqa: F401
    from src.storage.columns import tensor_string as _tensor_string  # noqa: F401
    prewarm_gds_transport()
    from src.storage.io.transport_calibration import (
        apply_compat_transport_calibration,
    )
    apply_compat_transport_calibration()
    count = 1 << 14
    output_types = (
        (1, torch.bool),
        (2, torch.uint8),
        (5, torch.int8),
        (12, torch.int16),
        (24, torch.int32),
        (31, torch.int64),
    )
    packed_values = {}
    for bit_width, dtype in output_types:
        values = (np.arange(count, dtype=np.uint32) % (1 << bit_width))
        packed = _packed(values, bit_width, dtype, device)
        packed.equals_slice(0, count, 1)
        packed.decode_slice(0, count)
        packed_values[bit_width] = packed

    _warmup_packed_int64_codecs(device)
    _warmup_delta_prefix_offsets(device, count)

    predicate = packed_values[2]
    group_key = packed_values[5]

    def selected_keys(start, end):
        selected = predicate.equals_slice(start, end, 1)
        return group_key.decode_slice(start, end)[selected]

    group_count_by_domain(
        count,
        None,
        None,
        selected_key_source=selected_keys,
        key_domain=32,
        device=device,
    )

    row_count = count // 2
    offsets = torch.arange(
        0, count + 1, 2, dtype=torch.int32, device=device
    )
    elements = CharColumn(
        dtype=DataType.enum,
        data=None,
        device=device,
        enum=True,
        packed_encode=group_key,
        display_values=[f"v{index}" for index in range(32)],
        raw_min_max=[0, 31],
    )
    arrays = ArrayColumn(
        offsets,
        elements,
        device=device,
        isnull=torch.zeros(row_count, dtype=torch.bool, device=device),
    )
    arrays.contains_slice("v1", 0, row_count)
    make_label_column(["v1", "v2"], device=device)
    topk_values = torch.arange(count, dtype=torch.int64, device=device)
    torch.topk(topk_values, k=3, largest=False, sorted=True)
    torch.topk(topk_values, k=3, largest=True, sorted=True)
    _warmup_plan_executor(device, count)
    torch.cuda.synchronize(device)
    # Operator warmup can itself initialize CUDA/KvikIO dependencies. Prime
    # large compatibility reads last so their process state remains ready for
    # the first measured selective load.
    prewarm_gds_compat_pool()
