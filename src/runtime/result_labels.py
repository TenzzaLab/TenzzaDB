"""Materialize encoded grouping keys as exact result columns."""

from __future__ import annotations

import torch

from src.storage.columns.column import CharColumn
from src.storage.datatype import DataType
from src.storage.columns.variant_column import VariantColumn


def make_label_column(labels, device):
    if not labels:
        return CharColumn(
            dtype=DataType.enum,
            data=None,
            device=device,
            enum=True,
            encode=torch.empty(0, dtype=torch.int8, device=device),
            display_values=[],
            raw_min_max=[0, -1],
        )
    from src.init.column_builder import create_string_column

    return create_string_column(labels, device=device)


def labels_from_char_codes(char_column, codes) -> list[str]:
    display = getattr(char_column, "_display_values", None)
    accessor = getattr(char_column, "_string_accessor", None)
    if display is None and getattr(char_column, "enum", False) and accessor is not None:
        raw_codes = codes.detach().cpu().to(torch.int64).tolist()
        valid_codes = [int(code) for code in raw_codes if int(code) >= 0]
        decoded = iter(accessor.take(valid_codes).reshape(-1).tolist())
        return ["" if int(code) < 0 else str(next(decoded)) for code in raw_codes]
    if display is None and getattr(char_column, "data", None) is not None:
        try:
            display = [
                str(value)
                for value in char_column.data.get_pd_string().values.tolist()
            ]
        except Exception:
            display = None
    labels = []
    for raw_code in codes.detach().cpu().tolist():
        code = int(raw_code)
        if code < 0:
            labels.append("")
        elif display is not None and code < len(display):
            labels.append(str(display[code]))
        else:
            labels.append(str(code))
    return labels


def variant_single_char_subcolumn(column):
    if isinstance(column, VariantColumn) and len(column.sub_columns) == 1:
        subtype = next(iter(column.sub_columns.values()))
        if isinstance(subtype, CharColumn):
            return subtype
    return column if isinstance(column, CharColumn) else None
