"""
VariantColumn

A compact implementation of a variant (sum-type) column that stores values
of multiple concrete types in separate sub-columns and uses two per-row
arrays to map logical rows to where the concrete value is stored:

- which: for each logical row, an int indicating which sub-column contains
  the value for that row (0..type_count-1), or -1 for NULL / missing.
- offsets: for each logical row, an int indicating the position inside the
  chosen sub-column where the value is stored.

This file intentionally provides a small, well-tested subset of operations
sufficient for storage/projection and selection (apply_index / apply_mask / merge).
It avoids indexing/merge complexity not required by the user.

Design constraints / assumptions:
- Each sub-column is a numeric-like Column (from src.storage.column.Column)
  or another compatible column object exposing `.data` (a 1-d torch.Tensor)
  and operations used below.
- The VariantColumn itself represents a logical column with length = len(which).
- Sub-column lengths may differ; offsets refer to positions inside the corresponding
  sub-column's data array.

"""

from typing import Callable, List, Dict
import torch
import config
from src.storage.columns.column import AbstractColumn, merge_isnull
from src.storage.datatype import DataType


class GatheredEncodedTensor:
    """Logical encoded view over a subtype payload and per-row offsets."""

    def __init__(
        self,
        source,
        offsets: torch.Tensor,
        isnull: torch.Tensor | None = None,
        normalize_offset: int = 0,
    ):
        self.source = source
        self.offsets = offsets
        self.isnull = isnull
        self.normalize_offset = int(normalize_offset)

    @property
    def device(self):
        return self.offsets.device

    @property
    def dtype(self):
        return getattr(self.source, "dtype", torch.int64)

    def numel(self):
        return self.offsets.numel()

    def decode_slice(self, start: int, end: int):
        if start < 0 or end < start or end > self.numel():
            raise ValueError("invalid gathered encoded row range")
        logical_offsets = self.offsets[start:end].to(torch.long)
        if logical_offsets.numel() == 0:
            return torch.empty(0, dtype=self.dtype, device=self.device)

        nulls = None if self.isnull is None else self.isnull[start:end]
        has_nulls = nulls is not None and bool(nulls.any())
        if has_nulls:
            logical_offsets = logical_offsets.masked_fill(nulls, 0)
            if bool(nulls.all()):
                return torch.full(
                    (end - start,),
                    -1,
                    dtype=self.dtype,
                    device=self.device,
                )

        source_start = int(logical_offsets.min().item())
        source_end = int(logical_offsets.max().item()) + 1
        if source_start < 0 or source_end > self.source.numel():
            raise IndexError("gathered encoded offset falls outside its source")
        decoder = getattr(self.source, "decode_slice", None)
        source_values = (
            decoder(source_start, source_end)
            if decoder is not None
            else self.source[source_start:source_end]
        )
        result = source_values.index_select(
            0, logical_offsets - source_start
        )
        if self.normalize_offset:
            result = result.to(torch.int64) - self.normalize_offset
        if has_nulls:
            result = result.clone()
            result[nulls] = -1
        return result

    def decode(self):
        return self.decode_slice(0, self.numel())

    def equals_slice(self, start: int, end: int, expected: int):
        return self.decode_slice(start, end) == expected



class VariantColumn(AbstractColumn):

    def __init__(self, sub_columns: Dict[int, AbstractColumn], index: torch.Tensor, offset: torch.Tensor,
                 dtype=None, device='cpu', isnull: torch.Tensor = None,
                 raw_min_max=None, offset_loader: Callable[[], torch.Tensor] = None,
                 row_count: int = None):
        """Initialize a VariantColumn.

        Args:
            data: list of sub-columns (one per concrete type)
            index: per-row which-subcolumn tensor (int64). -1 indicates NULL.
            offset: per-row offset into the chosen sub-column (int64).
            dtype: optional dtype (defaults to DataType.variant)
            device: device string
            isnull: optional explicit per-row null mask (torch.bool). If None,
                    nulls are inferred as index < 0.
            raw_min_max: optional metadata forwarded to base class.
        """
        # validate inputs
        # accept either a list (legacy) or a dict mapping type_id -> sub-column
        if index is not None and not isinstance(index, torch.Tensor):
            raise TypeError('index must be torch.Tensor or None')
        if offset is not None and not isinstance(offset, torch.Tensor):
            raise TypeError('offset must be torch.Tensor or None')
        if offset is None and offset_loader is None:
            raise TypeError('offset or offset_loader is required')
        inferred_count = (
            int(offset.numel())
            if offset is not None
            else int(row_count if row_count is not None else index.numel())
        )
        if index is not None and index.numel() != inferred_count:
            raise ValueError('index and offset must have the same length')

        # determine null mask
        if isnull is None:
            if index is not None:
                isnull = index < 0
        # keep sub_columns as a dict mapping type_id -> sub-column
        self.sub_columns: Dict[int, AbstractColumn] = sub_columns
        self._offsets: torch.Tensor | None = offset
        self._offset_loader = offset_loader
        self._row_count = inferred_count
        self._data: torch.Tensor | None = None
        self._which_dtype = index.dtype if index is not None else torch.int64
        self._single_subtype_id = self._detect_single_subtype_fastpath(index, isnull)
        if self._single_subtype_id is None:
            self.data = index  # which sub-column each row belongs to
        # default dtype
        if dtype is None:
            dtype = DataType.variant
        AbstractColumn.__init__(self, index if self._single_subtype_id is None else None, dtype, device, isnull, raw_min_max)

    @property
    def offsets(self):
        if self._offsets is None:
            loaded = self._offset_loader()
            if not isinstance(loaded, torch.Tensor):
                raise TypeError('offset_loader must return a torch.Tensor')
            if loaded.numel() != self._row_count:
                raise ValueError(
                    f'lazy offsets length {loaded.numel()} does not match '
                    f'variant row count {self._row_count}'
                )
            self._offsets = loaded
            self._offset_loader = None
        return self._offsets

    @offsets.setter
    def offsets(self, value):
        self._offsets = value
        self._offset_loader = None
        if value is not None:
            self._row_count = int(value.numel())

    def offsets_loaded(self):
        return self._offsets is not None

    def _detect_single_subtype_fastpath(self, index, isnull):
        if len(self.sub_columns) != 1:
            return None
        subtype_id = next(iter(self.sub_columns.keys()))
        if index is None or index.numel() == 0:
            return subtype_id

        valid_mask = ~isnull if isnull is not None else (index >= 0)
        if not bool(valid_mask.any()):
            return subtype_id
        if bool(torch.all(index[valid_mask] == subtype_id)):
            return subtype_id
        return None

    @property
    def data(self):
        if self._data is None and self._single_subtype_id is not None:
            device = self.offsets.device
            which = torch.full(
                (self.offsets.numel(),),
                self._single_subtype_id,
                dtype=self._which_dtype,
                device=device
            )
            if self.isnull is not None:
                which = which.masked_fill(self.isnull, -1)
            self._data = which
        return self._data

    @data.setter
    def data(self, value):
        self._data = value

    def uses_single_subtype_fastpath(self):
        return self._single_subtype_id is not None

    def get_single_subtype_id(self):
        return self._single_subtype_id

    def _metadata_device(self):
        if self._offsets is not None:
            return self._offsets.device
        if self._data is not None:
            return self._data.device
        if self.isnull is not None:
            return self.isnull.device
        return self.device

    def _nonnull_mask(self):
        if self.isnull is None:
            return torch.ones(self.get_length(), dtype=torch.bool, device=self._metadata_device())
        return ~self.isnull

    def get_type_mask(self, type_id: int):
        if self._single_subtype_id is not None:
            if type_id != self._single_subtype_id:
                return torch.zeros(self.get_length(), dtype=torch.bool, device=self._metadata_device())
            return self._nonnull_mask()
        return self.data == type_id

    def get_memory_occupation(self):
        """Compute memory used by the variant column (sub-columns + index/offsets/isnull)."""
        total = 0
        # memory for data/offsets/isnull
        if self._data is not None:
            total += self._data.element_size() * self._data.numel()
        if self._offsets is not None:
            total += self._offsets.element_size() * self._offsets.numel()
        if self.isnull is not None:
            total += self.isnull.element_size() * self.isnull.numel()
        # sub-columns memory
        for sub in self.sub_columns.values():
            try:
                total += sub.get_memory_occupation()
            except Exception:
                # best-effort: ignore if sub doesn't implement
                pass
        return total

    def get_length(self):
        return self._row_count

    def get_data(self):
        """Return the data tensor (logical mapping) as the primary data."""
        return self.data

    def get_data_for_groupby(self):
        """
        Generate unified encoding values for GROUP BY operations.

        For VariantColumn with single sub-column type (simplified version):
        - Extracts actual values from the single sub-column
        - Handles null values by marking them distinctly

        For multiple sub-column types:
        - Encodes as: type_id * max_value_range + normalized_value
        - Ensures different types map to different encoded values

        Returns:
            torch.Tensor: Encoded values suitable for group-by operations
        """
        from src.storage.columns.column import CharColumn

        device = self._metadata_device()
        n_rows = self.get_length()

        # Check number of sub-column types
        if len(self.sub_columns) == 0:
            # Empty VariantColumn, return all zeros
            return torch.zeros(n_rows, dtype=torch.int64, device=device)

        if len(self.sub_columns) == 1:
            # Single type optimization: directly use sub-column values
            type_id = list(self.sub_columns.keys())[0]
            sub_col = self.sub_columns[type_id]

            # Fast path: in single-subtype variants every non-null row maps through
            # offsets into the same sub-column. Avoid building a full type mask,
            # compressing offsets, and scattering values back to 1M rows.
            if isinstance(sub_col, CharColumn):
                result = sub_col.get_data()[self.offsets].to(torch.int64)
            else:
                result = sub_col.get_data()[self.offsets]
                if sub_col.raw_min_max and sub_col.raw_min_max[0] < 0:
                    result = result - sub_col.raw_min_max[0]
                result = result.to(torch.int64)

            # Handle nulls: mark as -1
            null_mask = self.isnull if self.isnull is not None else None
            if null_mask is not None:
                result = result.clone()
                result[null_mask] = -1

            return result

        else:
            # Multiple types: use type-aware encoding
            result = torch.zeros(n_rows, dtype=torch.int64, device=device)

            # Calculate value range for each type
            # ✅ Optimization: keep range_size as tensor to avoid GPU-CPU sync
            type_range_tensors = []  # Store as tensors for GPU computation

            for type_id, sub_col in self.sub_columns.items():
                if isinstance(sub_col, CharColumn):
                    # String type: use the dictionary encoding, computing it
                    # lazily when init skipped eager encoding.
                    sub_data = sub_col.get_data()
                    range_size_tensor = sub_data.max() + 1 if sub_data.numel() > 0 else torch.tensor(1, device=device)
                    type_range_tensors.append(range_size_tensor)
                elif sub_col.raw_min_max:
                    range_size_tensor = torch.tensor(
                        sub_col.raw_min_max[1] - sub_col.raw_min_max[0] + 1,
                        dtype=torch.int64, device=device
                    )
                    type_range_tensors.append(range_size_tensor)
                else:
                    sub_data = sub_col.get_data()
                    if sub_data.numel() > 0:
                        # Keep as GPU tensor
                        range_size_tensor = sub_data.max() - sub_data.min() + 1
                        type_range_tensors.append(range_size_tensor)
                    else:
                        range_size_tensor = torch.tensor(1, device=device)
                        type_range_tensors.append(range_size_tensor)

            # Use maximum range for encoding (computed on GPU)
            if type_range_tensors:
                max_range = torch.stack(type_range_tensors).max()
            else:
                max_range = torch.tensor(1, device=device)

            # Encode each type
            for type_id, sub_col in self.sub_columns.items():
                type_mask = self.get_type_mask(type_id)
                if not type_mask.any():
                    continue

                offsets = self.offsets[type_mask]

                # Extract values
                if isinstance(sub_col, CharColumn):
                    sub_values = sub_col.get_data()[offsets]
                else:
                    sub_values = sub_col.get_data()[offsets]
                    # Normalize to non-negative
                    if sub_col.raw_min_max and sub_col.raw_min_max[0] < 0:
                        sub_values = sub_values - sub_col.raw_min_max[0]
                sub_values = sub_values.to(torch.int64)

                # Encode: type_id * max_range + value
                # ✅ All operations on GPU tensors, no CPU synchronization
                type_id_tensor = torch.tensor(type_id, dtype=torch.int64, device=device)
                encoded = (type_id_tensor * max_range + sub_values).to(torch.int64)
                result[type_mask] = encoded

            # Handle nulls
            null_mask = self.isnull if self.isnull is not None else None
            if null_mask is not None:
                result[null_mask] = -1

            return result

    def get_physical_codes_for_groupby(self):
        """Return a bounded logical view when a single subtype is encoded."""
        if len(self.sub_columns) != 1:
            return self.get_data_for_groupby()

        from src.storage.columns.column import CharColumn, Column

        sub_col = next(iter(self.sub_columns.values()))
        if isinstance(sub_col, CharColumn):
            source = sub_col.get_physical_codes_for_groupby()
            normalize_offset = 0
        elif isinstance(sub_col, Column):
            source = sub_col.data
            normalize_offset = (
                int(sub_col.raw_min_max[0])
                if sub_col.raw_min_max and sub_col.raw_min_max[0] < 0
                else 0
            )
        else:
            return self.get_data_for_groupby()
        return GatheredEncodedTensor(
            source,
            self.offsets,
            self.isnull,
            normalize_offset=normalize_offset,
        )

    def get_groupby_raw_min_max(self):
        """
        Return the min/max range for encoded group-by values.

        Returns:
            tuple: (min_value, max_value) for the encoded range
        """
        from src.storage.columns.column import CharColumn

        if len(self.sub_columns) == 0:
            return (0, 0)

        if len(self.sub_columns) == 1:
            # Single type: return sub-column range
            sub_col = list(self.sub_columns.values())[0]
            min_bound = -1 if self.isnull is not None else 0
            if isinstance(sub_col, CharColumn):
                if sub_col.raw_min_max is not None:
                    return (min_bound, sub_col.raw_min_max[1])
                sub_data = sub_col.get_data()
                if sub_data.numel() > 0:
                    return (min_bound, sub_data.max().item())
                return (min_bound, 0)
            elif sub_col.raw_min_max:
                min_val, max_val = sub_col.raw_min_max
                if min_val < 0:
                    return (min_bound, max_val - min_val)
                return (min(min_bound, min_val), max_val)
            else:
                sub_data = sub_col.get_data()
                if sub_data.numel() > 0:
                    return (min_bound, sub_data.max().item())
                return (min_bound, 0)

        else:
            # Multiple types: calculate encoded range
            max_type_id = max(self.sub_columns.keys())
            type_ranges = []

            for sub_col in self.sub_columns.values():
                if isinstance(sub_col, CharColumn):
                    sub_data = sub_col.get_data()
                    type_ranges.append(sub_data.max().item() + 1 if sub_data.numel() > 0 else 1)
                elif sub_col.raw_min_max:
                    r = sub_col.raw_min_max[1] - sub_col.raw_min_max[0] + 1
                    type_ranges.append(int(r))
                else:
                    sub_data = sub_col.get_data()
                    if sub_data.numel() > 0:
                        r = sub_data.max().item() - sub_data.min().item() + 1
                        type_ranges.append(int(r))
                    else:
                        type_ranges.append(1)

            max_range = max(type_ranges) if type_ranges else 1
            max_encoded = max_type_id * max_range + max_range - 1
            return (0, int(max_encoded))

    # reorder is an alias for apply_index
    def reorder(self, order):
        return self.apply_index(order)

    def append_null_elements_on_the_tail(self, null_num):
        if null_num <= 0:
            return self
        device = self._metadata_device()
        pad_offsets = torch.zeros(null_num, dtype=self.offsets.dtype, device=device)
        new_offsets = torch.cat([self.offsets, pad_offsets])
        new_which = None
        if not self.uses_single_subtype_fastpath():
            pad_which = -1 * torch.ones(null_num, dtype=self.data.dtype, device=device)
            new_which = torch.cat([self.data, pad_which])
        if self.isnull is None:
            new_isnull = torch.zeros(new_offsets.numel(), dtype=torch.bool, device=device)
            new_isnull[-null_num:] = True
        else:
            new_isnull = torch.cat([self.isnull, torch.ones(null_num, dtype=torch.bool, device=device)])
        # pass dict through
        return VariantColumn(self.sub_columns, new_which, new_offsets, dtype=self.dtype, device=self.device,
                             isnull=new_isnull, raw_min_max=self.raw_min_max)

    def _infer_value_type_id(self, value):
        """
        Infer which sub-column type_id corresponds to the given value.

        Strategy: Check value's Python/tensor type and find matching sub-column.

        Returns:
            (type_id, sub_col) tuple if found, (None, None) otherwise
        """
        from src.storage.columns.column import Column, CharColumn

        # Determine value's expected column type
        if isinstance(value, str):
            # String value -> look for CharColumn
            for type_id, sub_col in self.sub_columns.items():
                if isinstance(sub_col, CharColumn):
                    return type_id, sub_col

        elif isinstance(value, (int, float)):
            # Numeric value -> look for Column with numeric data
            for type_id, sub_col in self.sub_columns.items():
                if isinstance(sub_col, Column):
                    # Check if it's numeric (not char)
                    if sub_col.dtype in [DataType.int, DataType.float]:
                        return type_id, sub_col

        elif isinstance(value, torch.Tensor):
            # Tensor value -> match by dtype
            for type_id, sub_col in self.sub_columns.items():
                if isinstance(sub_col, Column):
                    sub_data = sub_col.get_data()
                    if sub_data.dtype == value.dtype:
                        return type_id, sub_col

        # Fallback: try each sub-column with a test comparison
        for type_id, sub_col in self.sub_columns.items():
            try:
                test_data = sub_col.get_data()
                if len(test_data) > 0:
                    _ = torch.eq(test_data[0:1], value)
                    return type_id, sub_col
            except:
                continue

        return None, None

    # Comparison operations for VariantColumn
    def _compare(self, value, mode):
        """
        Internal comparison method for VariantColumn.

        Optimized Strategy:
        1. Infer value type and directly locate matching sub-column
        2. Only compare rows belonging to that type
        3. Other types return False (or True for 'ne')

        Args:
            value: Value to compare with (scalar or Column)
            mode: Comparison mode ('eq', 'ne', 'gt', 'ge', 'lt', 'le')

        Returns:
            torch.Tensor: Boolean mask of comparison results
        """
        device = self._metadata_device()
        n_rows = self.get_length()

        # Initialize result mask
        result = torch.zeros(n_rows, dtype=torch.bool, device=device)

        # Handle null values
        null_mask = self.isnull

        # Step 1: Directly infer which sub-column matches the value type
        target_type_id, target_sub_col = self._infer_value_type_id(value)

        # Step 2: If we found a matching type, perform comparison
        if target_type_id is not None and target_sub_col is not None:
            if self._single_subtype_id == target_type_id:
                try:
                    if mode == 'eq':
                        result = target_sub_col.eq(value)[self.offsets]
                    elif mode == 'ne':
                        result = target_sub_col.ne(value)[self.offsets]
                    elif mode == 'gt':
                        result = target_sub_col.gt(value)[self.offsets]
                    elif mode == 'ge':
                        result = target_sub_col.ge(value)[self.offsets]
                    elif mode == 'lt':
                        result = target_sub_col.lt(value)[self.offsets]
                    elif mode == 'le':
                        result = target_sub_col.le(value)[self.offsets]
                    else:
                        raise ValueError(f"Unknown comparison mode: {mode}")
                except Exception:
                    result = torch.zeros(n_rows, dtype=torch.bool, device=device)

                if null_mask is not None:
                    result = result.clone()
                    result[null_mask] = mode == 'ne'
                return result

            # Find rows that belong to this type
            type_mask = self.get_type_mask(target_type_id)

            if type_mask.any():
                # Get offsets for this type
                offsets_for_type = self.offsets[type_mask]

                # Extract values from sub-column and perform comparison
                try:
                    # Use the sub-column's comparison method to handle special types
                    # (e.g., CharColumn with TensorString)
                    if mode == 'eq':
                        sub_result = target_sub_col.eq(value)[offsets_for_type]
                    elif mode == 'ne':
                        sub_result = target_sub_col.ne(value)[offsets_for_type]
                    elif mode == 'gt':
                        sub_result = target_sub_col.gt(value)[offsets_for_type]
                    elif mode == 'ge':
                        sub_result = target_sub_col.ge(value)[offsets_for_type]
                    elif mode == 'lt':
                        sub_result = target_sub_col.lt(value)[offsets_for_type]
                    elif mode == 'le':
                        sub_result = target_sub_col.le(value)[offsets_for_type]
                    else:
                        raise ValueError(f"Unknown comparison mode: {mode}")

                    # Map results back to original positions
                    result[type_mask] = sub_result

                except Exception:
                    # Comparison failed, keep as False
                    pass

        # Step 3: Handle 'ne' mode - different types are "not equal"
        if mode == 'ne':
            if target_type_id is not None:
                # Rows with different types are "not equal"
                non_target_mask = self._nonnull_mask() & ~self.get_type_mask(target_type_id)
                result[non_target_mask] = True
            else:
                # No matching type found, all non-null rows are "not equal"
                result[self._nonnull_mask()] = True

        # Step 4: Handle nulls
        if null_mask is not None:
            if mode == 'ne':
                result[null_mask] = True  # NULL != value is True
            else:
                result[null_mask] = False  # NULL (op) value is False

        return result

    def eq(self, value):
        """Check equality with a value."""
        return self._compare(value, 'eq')

    def equals_literal_slice(self, start: int, end: int, value):
        """Compare one logical range through subtype offsets without expansion."""
        if start < 0 or end < start or end > self.get_length():
            raise IndexError("variant slice is outside the column bounds")
        result = torch.zeros(
            end - start, dtype=torch.bool, device=self._metadata_device()
        )
        type_id, sub_column = self._infer_value_type_id(value)
        if type_id is None or sub_column is None or end == start:
            return result
        which = self.data[start:end]
        type_mask = which == type_id
        if self.isnull is not None:
            type_mask &= ~self.isnull[start:end]
        if not bool(type_mask.any()):
            return result
        offsets = self.offsets[start:end][type_mask].to(torch.long)
        from src.storage.columns.column import CharColumn

        if isinstance(sub_column, CharColumn):
            source_result = sub_column.equals_literal_at_indices(offsets, value)
        else:
            data = getattr(sub_column, "data", None)
            decoder = getattr(data, "decode_slice", None)
            if decoder is not None:
                source_start = int(offsets.min().item())
                source_end = int(offsets.max().item()) + 1
                source_values = decoder(source_start, source_end).index_select(
                    0, offsets - source_start
                )
            else:
                source_values = data.index_select(0, offsets)
            source_result = source_values == value
        result[type_mask] = source_result
        return result

    def ne(self, value):
        """Check inequality with a value."""
        return self._compare(value, 'ne')

    def gt(self, value):
        """Check greater than a value."""
        return self._compare(value, 'gt')

    def ge(self, value):
        """Check greater than or equal to a value."""
        return self._compare(value, 'ge')

    def lt(self, value):
        """Check less than a value."""
        return self._compare(value, 'lt')

    def le(self, value):
        """Check less than or equal to a value."""
        return self._compare(value, 'le')

    def between(self, lower_bound, upper_bound):
        """Check if values are between bounds (inclusive)."""
        return self.ge(lower_bound) & self.le(upper_bound)

    def isin(self, pattern):
        """Check if values are in a pattern set.

        Optimized strategy:
        - If a single value is passed, wrap into a list for uniform handling.
        - Infer which sub-column type each pattern value belongs to and group
          pattern values by that type.
        - For each type, call the sub-column's `isin` once to get a boolean mask
          over the sub-column's storage, then map that mask back to the
          VariantColumn rows using `offsets` (vectorized).
        - For any pattern values that cannot be inferred to a specific type,
          or if a sub-column's `isin` raises, fall back to the existing
          per-value `eq` approach for those values only.

        This avoids repeated calls to `eq` across the whole VariantColumn and
        reduces Python looping and GPU-CPU synchronizations.
        """
        if not isinstance(pattern, (list, tuple, set)):
            pattern = [pattern]

        device = self._metadata_device()
        n_rows = self.get_length()
        result = torch.zeros(n_rows, dtype=torch.bool, device=device)

        # Group patterns by inferred sub-column type_id
        from collections import defaultdict
        patterns_by_type = defaultdict(list)
        unmatched_patterns = []

        for val in pattern:
            type_id, _ = self._infer_value_type_id(val)
            if type_id is None:
                unmatched_patterns.append(val)
            else:
                patterns_by_type[type_id].append(val)

        # Null mask (keep consistent behavior with eq/ne)
        null_mask = self.isnull

        # Process each type group using sub-column's vectorized isin where possible
        for type_id, pats in patterns_by_type.items():
            sub_col = self.sub_columns.get(type_id)
            if sub_col is None:
                # No such sub-column, treat as unmatched
                for v in pats:
                    unmatched_patterns.append(v)
                continue

            if self._single_subtype_id == type_id:
                try:
                    sub_mask = sub_col.isin(pats)
                    if not isinstance(sub_mask, torch.Tensor):
                        raise TypeError('sub_col.isin must return a torch.Tensor')
                    result = sub_mask[self.offsets]
                    if null_mask is not None:
                        result = result.clone()
                        result[null_mask] = False
                    continue
                except Exception:
                    for v in pats:
                        result |= self.eq(v)
                    continue

            # Rows that belong to this type
            type_mask = self.get_type_mask(type_id)
            if not type_mask.any():
                # No rows of this type present -> skip
                continue

            offsets_for_type = self.offsets[type_mask]

            try:
                # Let sub-column implement optimized isin (may handle strings/special encodings)
                sub_mask = sub_col.isin(pats)

                # Ensure returned mask is a tensor and indexable
                if not isinstance(sub_mask, torch.Tensor):
                    raise TypeError('sub_col.isin must return a torch.Tensor')

                # Map sub-column mask to VariantColumn rows using offsets
                # Note: offsets_for_type indexes into sub_mask
                result[type_mask] = sub_mask[offsets_for_type]

            except Exception:
                # On any failure, fallback to per-value equality for these patterns
                for v in pats:
                    result |= self.eq(v)

        # Handle any patterns we couldn't infer by type
        for v in unmatched_patterns:
            result |= self.eq(v)

        # Ensure nulls are always False for isin (consistent with eq)
        if null_mask is not None:
            result[null_mask] = False

        return result

    def apply_index(self, index: torch.Tensor):
        """Select logical rows by index (1-d tensor of positions)."""
        new_which = None if self.uses_single_subtype_fastpath() else self.data[index]
        new_offsets = self.offsets[index]
        new_isnull = None if self.isnull is None else self.isnull[index]
        return VariantColumn(self.sub_columns, new_which, new_offsets, dtype=self.dtype, device=self.device,
                             isnull=new_isnull, raw_min_max=self.raw_min_max)

    def apply_index_with_null(self, index: torch.Tensor, null_num: int):
        """Select by index and append nulls at tail."""
        new_which = None if self.uses_single_subtype_fastpath() else self.data[index]
        new_offsets = self.offsets[index]
        device = index.device
        if null_num > 0:
            pad_offsets = torch.zeros(null_num, dtype=new_offsets.dtype, device=device)
            new_offsets = torch.cat([new_offsets, pad_offsets])
            if new_which is not None:
                pad_which = -1 * torch.ones(null_num, dtype=new_which.dtype, device=device)
                new_which = torch.cat([new_which, pad_which])
        if self.isnull is None:
            new_isnull = torch.zeros(new_offsets.numel(), dtype=torch.bool, device=device)
            if null_num > 0:
                new_isnull[-null_num:] = True
        else:
            new_isnull = self.isnull[index]
            if null_num > 0:
                new_isnull = torch.cat([new_isnull, torch.ones(null_num, dtype=torch.bool, device=device)])
        return VariantColumn(self.sub_columns, new_which, new_offsets, dtype=self.dtype, device=self.device,
                             isnull=new_isnull, raw_min_max=self.raw_min_max)

    def apply_mask(self, mask: torch.Tensor):
        """Apply a boolean mask to select logical rows.

        Args:
            mask: Boolean tensor with same length as this column.

        Returns:
            VariantColumn: New column with only the masked rows.
        """
        new_which = None if self.uses_single_subtype_fastpath() else self.data[mask]
        new_offsets = self.offsets[mask]
        if self.contains_null():
            new_isnull = self.isnull[mask]
        else:
            new_isnull = None
        return VariantColumn(self.sub_columns, new_which, new_offsets, dtype=self.dtype, device=self.device,
                             isnull=new_isnull, raw_min_max=self.raw_min_max)

    def top_n(self, n, order=None):
        if order is not None:
            idx = order[:n]
        else:
            idx = torch.arange(min(n, self.get_length()), device=self._metadata_device())
        return self.apply_index(idx)

    def split(self, split: list):
        offsets_chunks = torch.split(self.offsets, split)
        if self.uses_single_subtype_fastpath():
            which_chunks = [None] * len(offsets_chunks)
        else:
            which_chunks = torch.split(self.data, split)
        if self.isnull is not None:
            isnull_chunks = torch.split(self.isnull, split)
        else:
            isnull_chunks = [None] * len(which_chunks)
        res = [VariantColumn(self.sub_columns, w, o, dtype=self.dtype, device=self.device,
                             isnull=isnull, raw_min_max=self.raw_min_max)
               for (w, o, isnull) in zip(which_chunks, offsets_chunks, isnull_chunks)]
        return res

    def clone(self):
        # shallow-copy sub_columns dict
        subs_copy = {k: v for k, v in self.sub_columns.items()}
        which = None if self.uses_single_subtype_fastpath() else self.data.clone()
        offsets = None if self._offsets is None else self._offsets.clone()
        offset_loader = None
        if offsets is None:
            offset_loader = lambda: self.offsets.clone()
        return VariantColumn(
            subs_copy,
            which,
            offsets,
            dtype=self.dtype,
            device=self.device,
            isnull=None if self.isnull is None else self.isnull.clone(),
            raw_min_max=self.raw_min_max,
            offset_loader=offset_loader,
            row_count=self._row_count,
        )

    def pin_memory(self):
        """Pin the variant metadata and sub-columns."""
        if self.device == 'cpu':
            if self._data is not None and not self._data.is_pinned():
                self._data = self._data.pin_memory()
            if self._offsets is not None and not self._offsets.is_pinned():
                self._offsets = self._offsets.pin_memory()
            if self.isnull is not None and not self.isnull.is_pinned():
                self.isnull = self.isnull.pin_memory()
            for col in self.sub_columns.values():
                col.pin_memory()
        return self

    def to_device(self, device, non_blocking=False):
        compact_cuda = bool(
            getattr(config, 'compact_query_variant_metadata',
                    getattr(config, 'compact_query_metadata', False))
            and self.device == 'cpu'
            and isinstance(device, str)
            and 'cuda' in device
        )
        which_dtype = self._which_dtype
        offsets_dtype = None if self._offsets is None else self._offsets.dtype
        if compact_cuda:
            from src.storage.columns.compact_metadata import compact_signed_dtype, offset_dtype

            subtype_ids = list(self.sub_columns)
            which_dtype = compact_signed_dtype(
                min([-1] + subtype_ids), max([-1] + subtype_ids))
            max_subcolumn_length = max(
                (int(sub.get_length()) for sub in self.sub_columns.values()),
                default=0,
            )
            offsets_dtype = offset_dtype(max_subcolumn_length)

        if self._offsets is None:
            which = (
                None
                if self.uses_single_subtype_fastpath()
                else self.data.to(
                    device=device,
                    dtype=which_dtype,
                    non_blocking=non_blocking,
                )
            )
            isnull = (
                None
                if self.isnull is None
                else self.isnull.to(device, non_blocking=non_blocking)
            )
            new_subs_map = {
                type_id: sub.to_device(device, non_blocking=non_blocking)
                for type_id, sub in self.sub_columns.items()
            }

            def load_offsets_on_destination():
                return self.offsets.to(
                    device=device,
                    dtype=offsets_dtype,
                    non_blocking=non_blocking,
                )

            result = VariantColumn(
                new_subs_map,
                which,
                None,
                dtype=self.dtype,
                device=device,
                isnull=isnull,
                raw_min_max=self.raw_min_max,
                offset_loader=load_offsets_on_destination,
                row_count=self._row_count,
            )
            result._which_dtype = which_dtype
            return result

        if self.uses_single_subtype_fastpath():
            which = None
            offsets = self.offsets.to(
                device=device, dtype=offsets_dtype, non_blocking=non_blocking)
            isnull = None if self.isnull is None else self.isnull.to(
                device, non_blocking=non_blocking)
        else:
            which = self.data.to(
                device=device, dtype=which_dtype, non_blocking=non_blocking)
            offsets = self.offsets.to(
                device=device, dtype=offsets_dtype, non_blocking=non_blocking)
            isnull = None if self.isnull is None else self.isnull.to(
                device, non_blocking=non_blocking)
            
        # build a new dict preserving type ids
        new_subs_map: Dict[int, AbstractColumn] = {}
        for t, sub in self.sub_columns.items():
            new_subs_map[t] = sub.to_device(device, non_blocking=non_blocking)
            
        result = VariantColumn(
            new_subs_map, which, offsets, dtype=self.dtype, device=device,
            isnull=isnull, raw_min_max=self.raw_min_max,
        )
        if result.uses_single_subtype_fastpath():
            result._which_dtype = which_dtype
        return result

    @staticmethod
    def merge(col_list: List['VariantColumn']):
        if not col_list:
            raise ValueError('Cannot merge an empty VariantColumn list')
        device = col_list[0].device
        if any(col.device != device for col in col_list):
            raise ValueError('VariantColumn.merge requires one device')

        subtype_ids = sorted({
            type_id for col in col_list for type_id in col.sub_columns
        })
        payload_bases = {type_id: 0 for type_id in subtype_ids}
        adjusted_which = []
        adjusted_offsets = []
        subtype_parts = {type_id: [] for type_id in subtype_ids}

        for col in col_list:
            if col.uses_single_subtype_fastpath():
                type_id = col.get_single_subtype_id()
                which = torch.full(
                    (col.get_length(),), type_id,
                    dtype=col._which_dtype, device=device)
                if col.isnull is not None:
                    which = which.masked_fill(col.isnull, -1)
            else:
                which = col.data
            offsets = col.offsets.clone()
            for type_id in subtype_ids:
                mask = which == type_id
                if bool(mask.any()):
                    offsets[mask] += payload_bases[type_id]
                sub = col.sub_columns.get(type_id)
                if sub is not None:
                    subtype_parts[type_id].append(sub)
                    payload_bases[type_id] += int(sub.get_length())
            adjusted_which.append(which)
            adjusted_offsets.append(offsets)

        merged_subtypes = {}
        for type_id, parts in subtype_parts.items():
            column_type = type(parts[0])
            if any(type(part) is not column_type for part in parts):
                raise TypeError(
                    f'variant subtype {type_id} changes physical column type')
            merged_subtypes[type_id] = column_type.merge(parts)
        isnull = merge_isnull(col_list)
        return VariantColumn(
            merged_subtypes,
            torch.cat(adjusted_which),
            torch.cat(adjusted_offsets),
            dtype=col_list[0].dtype,
            device=device,
            isnull=isnull,
            raw_min_max=col_list[0].raw_min_max,
        )
