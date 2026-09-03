"""
Decoder for Table Results

This module provides functionality to decode Table results into SQL-compatible output formats.
It handles special column types including VariantColumn and JsonColumn, converting them
into human-readable values suitable for SQL output display.

The decoder can convert tables to various formats:
- Pandas DataFrame (for display)
- List of dictionaries (for JSON output)
- CSV-compatible strings
- Pretty-printed SQL result sets
"""

from typing import List, Dict, Any, Union
import torch
import pandas as pd
from src.storage.columns.column import CharColumn, AbstractColumn
from src.storage.columns.variant_column import VariantColumn
from src.storage.columns.json_column import JsonColumn
from src.storage.columns.array_column import ArrayColumn
# from src.storage.datatype import DataType  # not used here


class ResultDecodeError(RuntimeError):
    """Persisted result data could not be decoded exactly."""


class TableDecoder:
    """
    Decoder for converting Table objects into SQL output formats.

    This class handles the decoding of various column types including:
    - Regular numeric columns (int, float)
    - Character columns
    - Variant columns (multi-type storage)
    - JSON columns (nested JSON paths)
    """

    def __init__(self, table, strict: bool = True):
        """
        Initialize decoder with a table.

        Args:
            table: Table object to decode
        """
        self.table = table
        self.strict = bool(strict)

    def _decode_failure(self, context: str, exc: Exception) -> None:
        if self.strict:
            raise ResultDecodeError(f'{context}: {exc}') from exc

    def _dict_of_lists_to_list_of_dicts(self, d: Dict[str, List[Any]], length: int) -> List[Dict[str, Any]]:
        """
        Convert a dict-of-lists (path -> list_of_values) into a list-of-dicts
        where each element is {path: value_at_index} for index in [0, length).

        This is used when decoding JsonColumn.elements inside an ArrayColumn:
        decode_column(JsonColumn) returns a dict of lists; array elements expect
        a per-element list.
        """
        result = []
        # Defensive: ensure all lists have at least `length` items; missing entries produce None
        for i in range(length):
            row = {}
            for k, vlist in d.items():
                try:
                    row[k] = vlist[i]
                except Exception as exc:
                    self._decode_failure(f'JSON field {k!r} row {i}', exc)
                    row[k] = None
            result.append(row)
        return result

    def decode_variant_column(self, variant_col: VariantColumn) -> List[Any]:
        """
        Decode a VariantColumn into a list of actual values.

        This method extracts the actual values from sub-columns based on
        the which/offset mappings in the VariantColumn.

        Args:
            variant_col: VariantColumn to decode

        Returns:
            List of decoded values (can be mixed types: int, float, str, None)
        """
        length = variant_col.get_length()
        result = []

        if variant_col.uses_single_subtype_fastpath():
            type_id = variant_col.get_single_subtype_id()
            sub_col = variant_col.sub_columns.get(type_id, None)
            if isinstance(sub_col, CharColumn):
                offsets = variant_col.offsets
                values = sub_col.get_result_cpu_strings_at_indices(offsets)
                if variant_col.isnull is not None:
                    null_mask = variant_col.isnull.cpu().numpy()
                    return [None if bool(is_null) else values[i] for i, is_null in enumerate(null_mask)]
                return list(values)

        # Get the which (type indicator) and offsets arrays
        which = variant_col.data.cpu() if variant_col.data.device != 'cpu' else variant_col.data
        offsets = variant_col.offsets.cpu() if variant_col.offsets.device != 'cpu' else variant_col.offsets

        # Process each logical row
        for i in range(length):
            type_id = which[i].item()
            offset = offsets[i].item()

            # -1 indicates NULL
            if type_id < 0:
                result.append(None)
                continue

            # Get the sub-column for this type
            sub_col = variant_col.sub_columns.get(type_id, None)
            if sub_col is None:
                raise ResultDecodeError(
                    f'variant row {i} references missing subtype {type_id}')

            # If the sub-column is an ArrayColumn, we want the array value at the
            # given offset. decode_array_column returns a list of arrays (one per row)
            # for the sub-column; offset selects which array.
            try:
                if isinstance(sub_col, ArrayColumn):
                    array_values = self.decode_array_column(sub_col)
                    # offset might be out of range; handle gracefully
                    try:
                        value = array_values[offset]
                    except Exception as exc:
                        self._decode_failure(f'variant array offset {offset}', exc)
                        value = None
                    result.append(value)
                    continue

                # If the sub-column is a JsonColumn, decode it and extract the element at offset
                if isinstance(sub_col, JsonColumn):
                    try:
                        decoded = self.decode_json_column(sub_col)
                        if isinstance(decoded, dict):
                            elem_len = sub_col.get_length()
                            if 0 <= offset < elem_len:
                                # Build dict for this offset
                                element = {}
                                for k, vlist in decoded.items():
                                    try:
                                        element[k] = vlist[offset]
                                    except Exception as exc:
                                        self._decode_failure(
                                            f'variant JSON field {k!r} offset {offset}', exc)
                                        element[k] = None

                                # Convert dict to JSON string for better display
                                import json
                                try:
                                    json_str = json.dumps(element, ensure_ascii=False, separators=(',', ':'))
                                    result.append(json_str)
                                except Exception:
                                    result.append(element)
                            else:
                                result.append(None)
                        else:
                            result.append(None)
                    except Exception as exc:
                        self._decode_failure(f'variant JSON offset {offset}', exc)
                        result.append(None)
                    continue

                # If the sub-column exposes direct data (numeric, char, tensor-like),
                # attempt to index into it using offset
                if hasattr(sub_col, 'data'):
                    data = sub_col.data

                    # Character column
                    if isinstance(sub_col, CharColumn):
                        try:
                            value = sub_col.get_result_cpu_strings_at_indices([offset])[0]
                        except Exception as exc:
                            self._decode_failure(f'variant string offset {offset}', exc)
                            value = None
                        result.append(value)
                        continue

                    # Tensor numeric column
                    if isinstance(data, torch.Tensor):
                        try:
                            d_cpu = data.cpu() if data.device != 'cpu' else data
                            value = d_cpu[offset].item() if 0 <= offset < d_cpu.numel() else None
                        except Exception as exc:
                            self._decode_failure(f'variant numeric offset {offset}', exc)
                            value = None
                        result.append(value)
                        continue

                    # JsonColumn or other complex columns that return dict-of-lists when decoded
                    # Try to decode the column; if decoding yields a dict (paths->lists),
                    # pick the element at `offset` across decoded paths and return a dict
                    decoded = None
                    try:
                        decoded = self.decode_column(sub_col)
                    except Exception as exc:
                        self._decode_failure('variant nested column', exc)
                        decoded = None

                    if isinstance(decoded, dict):
                        # determine element count: prefer sub_col.get_length() when available
                        try:
                            elem_len = sub_col.get_length()
                        except Exception as exc:
                            self._decode_failure('variant nested length', exc)
                            # fallback: use length of any value list in decoded
                            any_list = next(iter(decoded.values()), [])
                            elem_len = len(any_list) if hasattr(any_list, '__len__') else 0

                        if 0 <= offset < elem_len:
                            # build dict for this offset
                            element = {}
                            for k, vlist in decoded.items():
                                try:
                                    element[k] = vlist[offset]
                                except Exception as exc:
                                    self._decode_failure(
                                        f'variant nested field {k!r} offset {offset}', exc)
                                    element[k] = None

                            # Convert dict to JSON string for better display
                            import json
                            try:
                                json_str = json.dumps(element, ensure_ascii=False, separators=(',', ':'))
                                result.append(json_str)
                            except Exception:
                                result.append(element)
                        else:
                            result.append(None)
                        continue

                    # Fallback: try to treat `data` as indexable sequence
                    try:
                        value = data[offset]
                    except Exception as exc:
                        self._decode_failure(f'variant fallback offset {offset}', exc)
                        value = None
                    result.append(value)
                    continue

                # Unknown sub-column type
                result.append(None)

            except Exception as exc:
                self._decode_failure(f'variant row {i}', exc)
                result.append(None)

        return result

    def decode_array_column(self, array_col: ArrayColumn) -> List[List[Any]]:
        """
        Decode an ArrayColumn into a list of lists.

        Args:
            array_col: ArrayColumn to decode

        Returns:
            List of arrays (each array is a list of values)
        """
        n_rows = array_col.get_length()
        result = []

        # Decode all elements first
        elements_decoded = self.decode_column(array_col.elements)

        # If decode_column returned a dict-of-lists (e.g. elements are JsonColumn),
        # convert it to a list-of-dicts per element index
        if isinstance(elements_decoded, dict):
            # determine elements count
            try:
                elem_count = array_col.elements.get_length()
            except Exception as exc:
                self._decode_failure('array element length', exc)
                any_list = next(iter(elements_decoded.values()), [])
                elem_count = len(any_list) if hasattr(any_list, '__len__') else 0
            elements_decoded = self._dict_of_lists_to_list_of_dicts(elements_decoded, elem_count)

        # Get offsets
        offsets = array_col.row_offsets.cpu() if array_col.row_offsets.device != 'cpu' else array_col.row_offsets
        isnull = array_col.isnull.cpu() if array_col.isnull.device != 'cpu' else array_col.isnull

        for i in range(n_rows):
            if isnull[i]:
                result.append(None)
            else:
                start = offsets[i].item()
                end = offsets[i + 1].item()
                # Extract elements for this array
                try:
                    array_elements = elements_decoded[start:end]
                except Exception as exc:
                    self._decode_failure(f'array row {i} slice {start}:{end}', exc)
                    # If elements_decoded is not sliceable, try to build manually
                    array_elements = []
                    for idx in range(start, end):
                        try:
                            array_elements.append(elements_decoded[idx])
                        except Exception as exc:
                            self._decode_failure(f'array element {idx}', exc)
                            array_elements.append(None)
                result.append(array_elements)

        return result

    def decode_json_column(self, json_col: JsonColumn, path: str = None) -> Union[List[Any], Dict[str, List[Any]]]:
        """
        Decode a JsonColumn into actual values.

        If path is provided, decode only that sub-column.
        Otherwise, decode all sub-columns into a dictionary.

        Args:
            json_col: JsonColumn to decode
            path: Optional specific path to decode

        Returns:
            List of values (if path specified) or dict of {path: values}
        """
        if path is not None:
            # Decode specific path
            try:
                sub_col = json_col.get_subcolumn_by_path(path)
                return self.decode_column(sub_col)
            except KeyError:
                # Path not found, return None for all rows
                return [None] * json_col.get_length()
        else:
            # Decode all paths using iter_path_columns
            result = {}
            for path_str, sub_col in json_col.iter_path_columns():
                result[path_str] = self.decode_column(sub_col)
            return result

    def decode_column(self, column: AbstractColumn) -> List[Any]:
        """
        Decode any column type into a list of values.

        Args:
            column: Column to decode

        Returns:
            List of decoded values
        """
        if isinstance(column, VariantColumn):
            return self.decode_variant_column(column)
        elif isinstance(column, JsonColumn):
            # For JsonColumn, return a dict of all paths
            return self.decode_json_column(column)
        elif isinstance(column, ArrayColumn):
            return self.decode_array_column(column)
        elif isinstance(column, CharColumn):
            # Ensure a Python list is returned (get_result_cpu_strings may return ndarray)
            try:
                vals = column.get_result_cpu_strings()
                values = list(vals)
            except Exception as exc:
                self._decode_failure('string column', exc)
                # Fallback: coerce by iterating
                try:
                    values = [x for x in column.get_result_cpu_strings()]
                except Exception as nested_exc:
                    self._decode_failure('string column fallback', nested_exc)
                    return []
            if column.contains_null():
                isnull = column.isnull
                if isnull.device != 'cpu':
                    isnull = isnull.cpu()
                for index, missing in enumerate(isnull.tolist()):
                    if missing:
                        values[index] = None
            return values
        else:
            # Regular numeric column
            data = column.data
            if data.device != 'cpu':
                data = data.cpu()

            # Handle null values if present
            if column.contains_null():
                isnull = column.isnull.cpu() if column.isnull.device != 'cpu' else column.isnull
                result = []
                for i in range(data.numel()):
                    if isnull[i]:
                        result.append(None)
                    else:
                        result.append(data[i].item())
                return result
            else:
                return data.numpy().tolist()

    def to_dataframe(self) -> pd.DataFrame:
        """
        Convert table to pandas DataFrame with decoded values.

        This handles all column types including VariantColumn and JsonColumn,
        producing a human-readable DataFrame suitable for SQL output display.

        Returns:
            pd.DataFrame: Decoded table as DataFrame
        """
        import json

        result_data = {}

        for col_name, column in self.table.name_dict.items():
            decoded = self.decode_column(column)

            # Handle JsonColumn special case - flatten nested structure
            if isinstance(decoded, dict):
                # JsonColumn returns dict of paths
                for path, values in decoded.items():
                    result_data[f"{col_name}.{path}"] = values
            else:
                # Convert nested dicts to JSON strings for better display
                processed = []
                for value in decoded:
                    if isinstance(value, dict):
                        # Convert dict to compact JSON string
                        try:
                            json_str = json.dumps(value, ensure_ascii=False, separators=(',', ':'))
                            processed.append(json_str)
                        except Exception:
                            processed.append(str(value))
                    elif isinstance(value, list):
                        # Check if list contains dicts, convert them too
                        list_processed = []
                        for item in value:
                            if isinstance(item, dict):
                                try:
                                    json_str = json.dumps(item, ensure_ascii=False, separators=(',', ':'))
                                    list_processed.append(json_str)
                                except Exception:
                                    list_processed.append(item)
                            else:
                                list_processed.append(item)
                        processed.append(list_processed)
                    else:
                        processed.append(value)
                result_data[col_name] = processed

        return pd.DataFrame(result_data)

    def to_dict_list(self) -> List[Dict[str, Any]]:
        """
        Convert table to list of dictionaries (one per row).

        Returns:
            List of dictionaries, each representing a row
        """
        df = self.to_dataframe()
        return df.to_dict('records')

    def to_sql_result_string(self, max_rows: int = None, max_col_width: int = 50) -> str:
        """
        Convert table to a pretty-printed SQL result string.

        Args:
            max_rows: Maximum number of rows to display (None for all)
            max_col_width: Maximum width for each column

        Returns:
            String representation of SQL result set
        """
        result_data = self._decoded_display_columns()
        total_rows = self.table.length
        display_rows = total_rows if max_rows is None else min(max_rows, total_rows)
        return self._format_result_data(result_data, display_rows, total_rows, max_rows, max_col_width)

    def _decoded_display_columns(self) -> Dict[str, List[Any]]:
        import json

        result_data = {}
        for col_name, column in self.table.name_dict.items():
            decoded = self.decode_column(column)
            if isinstance(decoded, dict):
                for path, values in decoded.items():
                    result_data[f"{col_name}.{path}"] = values
                continue

            processed = []
            for value in decoded:
                if isinstance(value, dict):
                    try:
                        processed.append(json.dumps(value, ensure_ascii=False, separators=(',', ':')))
                    except Exception:
                        processed.append(str(value))
                elif isinstance(value, list):
                    list_processed = []
                    for item in value:
                        if isinstance(item, dict):
                            try:
                                list_processed.append(json.dumps(item, ensure_ascii=False, separators=(',', ':')))
                            except Exception:
                                list_processed.append(item)
                        else:
                            list_processed.append(item)
                    processed.append(list_processed)
                else:
                    processed.append(value)
            result_data[col_name] = processed
        return result_data

    @staticmethod
    def _format_cell(value: Any, max_col_width: int) -> str:
        if value is None:
            text = 'None'
        elif isinstance(value, float):
            text = f"{value:.4f}"
        else:
            text = str(value)
        if max_col_width is not None and len(text) > max_col_width:
            if max_col_width <= 3:
                return text[:max_col_width]
            return text[:max_col_width - 3] + '...'
        return text

    def _format_result_data(
        self,
        result_data: Dict[str, List[Any]],
        display_rows: int,
        total_rows: int,
        max_rows: int | None,
        max_col_width: int,
    ) -> str:
        columns = list(result_data.keys())
        formatted_cols = {
            name: [self._format_cell(v, max_col_width) for v in values[:display_rows]]
            for name, values in result_data.items()
        }
        index_width = max(len(str(display_rows - 1)), 1) if display_rows > 0 else 1
        widths = {}
        for name in columns:
            cell_width = max((len(v) for v in formatted_cols[name]), default=0)
            widths[name] = max(len(name), cell_width)

        header = ' ' * (index_width + 2) + '  '.join(name.rjust(widths[name]) for name in columns)
        lines = [header]
        for row_idx in range(display_rows):
            cells = [formatted_cols[name][row_idx].rjust(widths[name]) for name in columns]
            lines.append(str(row_idx).rjust(index_width) + '  ' + '  '.join(cells))

        if max_rows is not None and total_rows > max_rows:
            lines.append(f"... ({total_rows} rows total, showing first {max_rows})")
        return '\n'.join(lines)

    def print_sql_result(self, max_rows: int = 20, max_col_width: int = 50):
        """
        Print table as SQL result set to console.

        Args:
            max_rows: Maximum number of rows to display
            max_col_width: Maximum width for each column
        """
        print(self.to_sql_result_string(max_rows, max_col_width))
        print(f"\n{self.table.length} row(s) returned")


def decode_table(table, format: str = 'dataframe', **kwargs) -> Union[pd.DataFrame, List[Dict], str]:
    """
    Convenience function to decode a table into specified format.

    Args:
        table: Table object to decode
        format: Output format - 'dataframe', 'dict', or 'string'
        **kwargs: Additional arguments passed to the decoder method

    Returns:
        Decoded table in specified format

    Examples:
        >>> result_table = query(context)
        >>> df = decode_table(result_table, format='dataframe')
        >>> print(df)

        >>> rows = decode_table(result_table, format='dict')
        >>> for row in rows:
        ...     print(row)

        >>> output = decode_table(result_table, format='string', max_rows=10)
        >>> print(output)
    """
    decoder = TableDecoder(table)

    if format == 'dataframe' or format == 'df':
        return decoder.to_dataframe()
    elif format == 'dict' or format == 'list':
        return decoder.to_dict_list()
    elif format == 'string' or format == 'str':
        return decoder.to_sql_result_string(**kwargs)
    else:
        raise ValueError(f"Unknown format: {format}. Use 'dataframe', 'dict', or 'string'")


def print_table(table, max_rows: int = 20, max_col_width: int = 50):
    decoder = TableDecoder(table)
    decoder.print_sql_result(max_rows, max_col_width)
