"""Load and dispatch TQEX tensor primitives implemented with LibTorch."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
_LIBRARY_NAME = (
    "tqex_libtorch.dll"
    if sys.platform == "win32"
    else "libtqex_libtorch.dylib"
    if sys.platform == "darwin"
    else "libtqex_libtorch.so"
)
DEFAULT_LIBRARY_PATH = PROJECT_ROOT / "native" / "build" / _LIBRARY_NAME

_load_attempted = False
_loaded = False
_load_error: Exception | None = None
_attempted_path: Path | None = None


def library_path() -> Path:
    override = os.environ.get("TQEX_LIBTORCH_LIBRARY")
    return Path(override).expanduser().resolve() if override else DEFAULT_LIBRARY_PATH


def _build_hint() -> str:
    return (
        "Build it with: cmake -S native -B native/build "
        "-DCMAKE_PREFIX_PATH=$(.venv/bin/python -c "
        "'import torch; print(torch.utils.cmake_prefix_path)') && "
        "cmake --build native/build --config Release"
    )


def _load_native_library(required: bool = False) -> bool:
    global _load_attempted, _loaded, _load_error, _attempted_path
    required = required or os.environ.get("TQEX_REQUIRE_LIBTORCH") == "1"
    if _loaded:
        return True
    path = library_path()
    missing_library_appeared = isinstance(_load_error, FileNotFoundError) and path.is_file()
    should_attempt = (
        not _load_attempted
        or path != _attempted_path
        or missing_library_appeared
        or required
    )
    if should_attempt:
        _load_attempted = True
        _attempted_path = path
        _load_error = None
        try:
            if not path.is_file():
                raise FileNotFoundError(path)
            torch.ops.load_library(str(path))
            _loaded = True
        except Exception as exc:  # noqa: BLE001 - retained for required-mode diagnostics
            _load_error = exc
    if required and not _loaded:
        raise RuntimeError(
            f"TQEX LibTorch backend is unavailable at {library_path()}: {_load_error}. {_build_hint()}"
        ) from _load_error
    return _loaded


def load(required: bool = False) -> bool:
    return _load_native_library(required=required)


def backend_name() -> str:
    return "libtorch" if _load_native_library() else "python"


def filter_indices(mask: torch.Tensor) -> torch.Tensor:
    if _load_native_library():
        return torch.ops.tqex.filter_indices(mask)
    return torch.nonzero(mask, as_tuple=True)[0]


def filter_values(data: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if _load_native_library():
        return torch.ops.tqex.filter_values(data, mask)
    return torch.masked_select(data, mask)


def gather_rows(data: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    if _load_native_library():
        return torch.ops.tqex.gather_rows(data, index)
    return data[index]


def _grouped_numeric_reduce_impl(
    data: torch.Tensor, group_id: torch.Tensor, group_num: int, reduce: str
) -> torch.Tensor:
    groups = group_id.to(torch.int64)
    result = torch.zeros(group_num, dtype=data.dtype, device=data.device)
    if data.numel() == 0:
        return result
    if reduce == "sum":
        result.scatter_add_(0, groups, data)
    else:
        result.scatter_reduce_(0, groups, data, reduce=reduce, include_self=False)
    return result


def grouped_numeric_reduce(
    data: torch.Tensor, group_id: torch.Tensor, group_num: int, reduce: str
) -> torch.Tensor:
    reduce = reduce.lower()
    if _load_native_library():
        return torch.ops.tqex.grouped_numeric_reduce(data, group_id, group_num, reduce)
    return _grouped_numeric_reduce_impl(data, group_id, group_num, reduce)


def _count_distinct_impl(data: torch.Tensor, group_id: torch.Tensor, group_num: int) -> torch.Tensor:
    groups = group_id.to(torch.int64)
    group_order = torch.argsort(groups, stable=True)
    grouped_data = data[group_order]
    grouped_groups = groups[group_order]
    order = torch.argsort(grouped_data, stable=True)
    sorted_data = grouped_data[order]
    sorted_groups = grouped_groups[order]
    keep = torch.ones(sorted_data.shape[0], dtype=torch.bool, device=data.device)
    if sorted_data.shape[0] > 1:
        keep[1:] = torch.logical_not(
            torch.logical_and(
                sorted_data[1:] == sorted_data[:-1],
                sorted_groups[1:] == sorted_groups[:-1],
            )
        )
    kept_groups = sorted_groups[keep]
    result = torch.zeros(group_num, dtype=torch.int64, device=data.device)
    result.scatter_add_(0, kept_groups, torch.ones_like(kept_groups, dtype=torch.int64))
    return result


def count_distinct(data: torch.Tensor, group_id: torch.Tensor, group_num: int) -> torch.Tensor:
    if _load_native_library():
        return torch.ops.tqex.count_distinct(data, group_id, group_num)
    return _count_distinct_impl(data, group_id, group_num)


def string_minmax_representatives(
    encode: torch.Tensor,
    group_id: torch.Tensor,
    group_num: int,
    *,
    is_enum: bool,
    is_min: bool,
) -> torch.Tensor:
    if _load_native_library():
        return torch.ops.tqex.string_minmax_representatives(
            encode, group_id, group_num, is_enum, is_min
        )
    encode64 = encode.to(torch.int64)
    unique_codes, compact = torch.unique(encode64, return_inverse=True)
    if is_enum:
        first = unique_codes
    else:
        first = torch.full(
            (unique_codes.numel(),), encode64.numel(), dtype=torch.int64, device=encode.device
        )
        rows = torch.arange(encode64.numel(), dtype=torch.int64, device=encode.device)
        first.scatter_reduce_(0, compact, rows, reduce="amin", include_self=False)
    initial = unique_codes.numel() if is_min else -1
    reduced = torch.full((group_num,), initial, dtype=torch.int64, device=encode.device)
    reduced.scatter_reduce_(
        0,
        group_id.to(torch.int64),
        compact,
        reduce="amin" if is_min else "amax",
        include_self=False,
    )
    return first[reduced]
