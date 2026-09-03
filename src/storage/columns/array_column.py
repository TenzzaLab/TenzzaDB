"""
ArrayColumn

A column type for storing JSON arrays. Uses a two-level structure:
- row_offsets: indicates the start/end position of each row's array in the elements column
- elements: stores all array elements (can be any AbstractColumn, including VariantColumn for mixed types)

Example:
    row 0: [1, 2, 3]       -> offsets[0]=0, offsets[1]=3
    row 1: ["a", "b"]      -> offsets[1]=3, offsets[2]=5
    row 2: []              -> offsets[2]=5, offsets[3]=5
    row 3: null            -> offsets[3]=5, offsets[4]=5 (marked in isnull)

    elements: [1, 2, 3, "a", "b"] (stored as VariantColumn for mixed types)
    row_offsets: [0, 3, 5, 5, 5]
"""

from typing import Callable, List
import torch

from src.storage.columns.column import AbstractColumn, merge_isnull
from src.storage.datatype import DataType


class ArrayColumn(AbstractColumn):
    """
    Column type for storing arrays with potentially mixed-type elements.

    Attributes:
        row_offsets: Tensor of shape [n_rows + 1], indicating array boundaries
        elements: AbstractColumn storing all array elements flattened
    """

    def __init__(self, row_offsets: torch.Tensor, elements: AbstractColumn,
                 dtype=None, device='cpu', isnull: torch.Tensor = None,
                 raw_min_max=None, row_lengths: torch.Tensor = None,
                 row_offsets_loader: Callable[[], torch.Tensor] = None,
                 row_count: int = None):
        """
        Initialize an ArrayColumn.

        Args:
            row_offsets: int64 tensor of length n_rows+1, where row_offsets[i]:row_offsets[i+1]
                        gives the range of elements for row i
            elements: AbstractColumn containing all array elements
            dtype: optional dtype (defaults to DataType.array)
            device: device string
            isnull: optional per-row null mask (bool tensor)
            raw_min_max: optional metadata
        """
        if row_offsets is not None and not isinstance(row_offsets, torch.Tensor):
            raise TypeError('row_offsets must be a torch.Tensor or None')
        if row_lengths is not None and not isinstance(row_lengths, torch.Tensor):
            raise TypeError('row_lengths must be a torch.Tensor or None')
        if row_offsets is None and (row_lengths is None or row_offsets_loader is None):
            raise TypeError(
                'row_offsets or both row_lengths and row_offsets_loader are required'
            )
        if not isinstance(elements, AbstractColumn):
            raise TypeError('elements must be an AbstractColumn')

        self._row_offsets = row_offsets
        self._row_offsets_loader = row_offsets_loader
        self._row_lengths = row_lengths
        self.elements = elements
        self.elements_loaded = True

        # Number of rows is len(offsets) - 1
        n_rows = (
            int(row_offsets.numel()) - 1
            if row_offsets is not None
            else int(row_count if row_count is not None else row_lengths.numel())
        )
        if row_lengths is not None and row_lengths.numel() != n_rows:
            raise ValueError('row_lengths must contain one value per array row')
        self._row_count = n_rows

        # Use row_offsets as the primary data tensor
        if dtype is None:
            dtype = DataType.array if hasattr(DataType, 'array') else None

        # Infer isnull if not provided: rows with zero length could be null or empty
        # We'll rely on explicit isnull mask
        if isnull is None:
            isnull = torch.zeros(n_rows, dtype=torch.bool, device=device)

        AbstractColumn.__init__(self, row_offsets, dtype, device, isnull, raw_min_max)

    @property
    def row_offsets(self):
        if self._row_offsets is None:
            loaded = self._row_offsets_loader()
            if not isinstance(loaded, torch.Tensor):
                raise TypeError('row_offsets_loader must return a torch.Tensor')
            if loaded.numel() != self._row_count + 1:
                raise ValueError(
                    f'lazy row offsets length {loaded.numel()} does not match '
                    f'array row count {self._row_count}'
                )
            self._row_offsets = loaded
            self._row_offsets_loader = None
            self.data = loaded
        return self._row_offsets

    @row_offsets.setter
    def row_offsets(self, value):
        self._row_offsets = value
        self._row_offsets_loader = None
        self.data = value
        if value is not None:
            self._row_count = int(value.numel()) - 1

    def row_offsets_loaded(self):
        return self._row_offsets is not None

    def get_length(self):
        """Return number of rows (arrays)."""
        return self._row_count

    def get_memory_occupation(self):
        """Compute memory used by this array column."""
        total = 0
        if self._row_offsets is not None:
            total += self._row_offsets.element_size() * self._row_offsets.numel()
        if self._row_lengths is not None:
            total += self._row_lengths.element_size() * self._row_lengths.numel()
        if self.isnull is not None:
            total += self.isnull.element_size() * self.isnull.numel()
        # Add elements memory
        try:
            total += self.elements.get_memory_occupation()
        except Exception:
            pass
        return total

    def get_array_lengths(self) -> torch.Tensor:
        """Return a tensor of array lengths for each row."""
        if self._row_lengths is not None:
            return self._row_lengths
        return self.row_offsets[1:] - self.row_offsets[:-1]

    def get_array_lengths_slice(self, start: int, end: int) -> torch.Tensor:
        """Return physical array lengths for the half-open row range."""
        if start < 0 or end < start or end > self._row_count:
            raise IndexError('array length slice is outside the column bounds')
        if self._row_lengths is not None:
            return self._row_lengths[start:end]
        return self.row_offsets[start + 1:end + 1] - self.row_offsets[start:end]

    def apply_index(self, index: torch.Tensor):
        """Select rows by index."""
        if not isinstance(index, torch.Tensor):
            raise TypeError('index must be a torch.Tensor')
        index = index.to(device=self.row_offsets.device, dtype=torch.long)

        starts = self.row_offsets.index_select(0, index)
        ends = self.row_offsets.index_select(0, index + 1)
        lengths = ends - starts
        new_offsets = torch.empty(index.numel() + 1, dtype=self.row_offsets.dtype, device=self.row_offsets.device)
        new_offsets[0] = 0
        if lengths.numel() > 0:
            new_offsets[1:] = torch.cumsum(lengths, dim=0)

        total_elements = int(new_offsets[-1].item()) if new_offsets.numel() > 0 else 0
        if total_elements > 0:
            repeated_starts = torch.repeat_interleave(starts, lengths.to(torch.long))
            local_offsets = torch.arange(total_elements, device=self.row_offsets.device, dtype=self.row_offsets.dtype)
            row_base = torch.repeat_interleave(new_offsets[:-1], lengths.to(torch.long))
            element_idx = (repeated_starts + local_offsets - row_base).to(torch.long)
            new_elements = self.elements.apply_index(element_idx)
        else:
            new_elements = self.elements.apply_index(torch.empty(0, dtype=torch.long, device=self.row_offsets.device))

        # Select isnull
        new_isnull = None if self.isnull is None else self.isnull[index]

        return ArrayColumn(new_offsets, new_elements, dtype=self.dtype, device=self.device,
                          isnull=new_isnull, raw_min_max=self.raw_min_max)

    def apply_mask(self, mask: torch.Tensor):
        """Apply boolean mask to select rows."""
        if not isinstance(mask, torch.Tensor):
            raise TypeError('mask must be a torch.Tensor')
        # Convert mask to indices
        indices = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        return self.apply_index(indices)

    def append_null_elements_on_the_tail(self, null_num: int):
        """Append null_num null arrays at the end."""
        if null_num <= 0:
            return self

        device = self.row_offsets.device
        # Null arrays have zero length, so offset stays the same
        last_offset = self.row_offsets[-1]
        null_offsets = torch.full((null_num,), last_offset, dtype=self.row_offsets.dtype, device=device)
        new_offsets = torch.cat([self.row_offsets, null_offsets])

        # Update isnull
        if self.isnull is None:
            new_isnull = torch.zeros(self.get_length() + null_num, dtype=torch.bool, device=device)
            new_isnull[-null_num:] = True
        else:
            new_isnull = torch.cat([self.isnull, torch.ones(null_num, dtype=torch.bool, device=device)])

        return ArrayColumn(new_offsets, self.elements, dtype=self.dtype, device=self.device,
                          isnull=new_isnull, raw_min_max=self.raw_min_max)

    def pin_memory(self):
        """Pin CPU memory for faster transfer."""
        if self.device == 'cpu':
            if self._row_offsets is not None and not self._row_offsets.is_pinned():
                self._row_offsets = self._row_offsets.pin_memory()
                self.data = self._row_offsets
            if self._row_lengths is not None and not self._row_lengths.is_pinned():
                self._row_lengths = self._row_lengths.pin_memory()
            self.elements.pin_memory()
            if self.isnull is not None and not self.isnull.is_pinned():
                self.isnull = self.isnull.pin_memory()
        return self

    def to_device(self, device, non_blocking=False):
        """Move to specified device."""
        import config

        if self._row_offsets is None:
            new_lengths = self._row_lengths.to(
                device=device, non_blocking=non_blocking
            )
            new_isnull = (
                None
                if self.isnull is None
                else self.isnull.to(device, non_blocking=non_blocking)
            )
            new_elements = self.elements.to_device(
                device, non_blocking=non_blocking
            )

            def load_offsets_on_destination():
                return self.row_offsets.to(
                    device=device, non_blocking=non_blocking
                )

            result = ArrayColumn(
                None,
                new_elements,
                dtype=self.dtype,
                device=device,
                isnull=new_isnull,
                raw_min_max=self.raw_min_max,
                row_lengths=new_lengths,
                row_offsets_loader=load_offsets_on_destination,
                row_count=self._row_count,
            )
            result.elements_loaded = self.elements_loaded
            return result

        compact_cuda = bool(
            getattr(config, 'compact_query_array_metadata',
                    getattr(config, 'compact_query_metadata', False))
            and self.device == 'cpu'
            and isinstance(device, str)
            and 'cuda' in device
        )
        if compact_cuda:
            from src.storage.columns.json_column import JsonColumn

            # Complex JSON elements allocate several nested resources after the
            # offsets. Keeping their original offset width avoids allocator-bin
            # fragmentation; scalar arrays still get the compact representation.
            compact_cuda = (
                self.elements_loaded
                and not isinstance(self.elements, JsonColumn)
            )
        offsets_dtype = self.row_offsets.dtype
        if compact_cuda:
            from src.storage.columns.compact_metadata import offset_dtype

            max_offset = int(self.row_offsets[-1]) if self.row_offsets.numel() else 0
            offsets_dtype = offset_dtype(max_offset)
        
        new_offsets = self.row_offsets.to(
            device=device, dtype=offsets_dtype, non_blocking=non_blocking)
        new_isnull = None if self.isnull is None else self.isnull.to(
            device, non_blocking=non_blocking)

        new_elements = self.elements.to_device(device, non_blocking=non_blocking)

        result = ArrayColumn(
            new_offsets, new_elements, dtype=self.dtype, device=device,
            isnull=new_isnull, raw_min_max=self.raw_min_max,
        )
        result.elements_loaded = self.elements_loaded
        return result

    def get_element_at(self, array_index: int):
        """
        Get the element at array_index for all rows.
        Returns a column with values for valid indices, and marks out-of-bounds as null.

        Args:
            array_index: Index to access (0-based, supports negative indexing)

        Returns:
            AbstractColumn: Column containing elements at the specified index
        """
        n_rows = self.get_length()
        device = self.row_offsets.device

        # Calculate array lengths. Keep the whole path tensorized: the previous
        # implementation built element indices with a Python loop and .item(),
        # which serialized GPU execution for large JSON array columns.
        starts = self.row_offsets[:-1].to(dtype=torch.long, device=device)
        lengths = (self.row_offsets[1:] - self.row_offsets[:-1]).to(dtype=torch.long, device=device)

        # Handle negative indexing
        if array_index < 0:
            actual_indices = lengths + array_index
        else:
            actual_indices = torch.full((n_rows,), array_index, dtype=torch.long, device=device)

        # Check bounds: valid if 0 <= actual_index < length
        valid_mask = (actual_indices >= 0) & (actual_indices < lengths)

        if self.elements.get_length() == 0:
            from src.storage.columns.column import Column
            from src.storage.columns.variant_column import VariantColumn
            if isinstance(self.elements, Column):
                data = torch.zeros(n_rows, dtype=self.elements.data.dtype, device=device)
                result_col = Column(
                    data=data,
                    dtype=self.elements.dtype,
                    device=device,
                    isnull=torch.ones(n_rows, dtype=torch.bool, device=device),
                    raw_min_max=self.elements.raw_min_max,
                )
            elif isinstance(self.elements, VariantColumn):
                result_col = self.elements.append_null_elements_on_the_tail(n_rows)
            else:
                empty_index = torch.zeros(n_rows, dtype=torch.long, device=device)
                result_col = self.elements.apply_index(empty_index)
                result_col.isnull = torch.ones(n_rows, dtype=torch.bool, device=device)
            return result_col

        # Invalid accesses gather element 0 as a placeholder and are nulled below.
        element_indices_tensor = torch.where(
            valid_mask,
            starts + actual_indices,
            torch.zeros(n_rows, dtype=torch.long, device=device)
        )

        # Get elements at these indices
        result_col = self.elements.apply_index(element_indices_tensor)

        # Mark invalid accesses as null
        if result_col.isnull is None:
            result_isnull = ~valid_mask
        else:
            result_isnull = result_col.isnull | ~valid_mask

        # Update null mask
        result_col.isnull = result_isnull

        return result_col

    def length(self):
        """
        Get the length of each array.

        Returns:
            torch.Tensor: Integer tensor with length of each array
        """
        return self.get_array_lengths()

    def contains(self, value):
        """
        Check if each array contains the specified value.

        Vectorized implementation (optimized):
        1. Use elements.eq(value) to build a boolean mask of matching elements.
        2. Only extract positions where match==True (saves memory/time when matches are sparse).
        3. Map those element positions to row ids with torch.searchsorted.
        4. Aggregate with scatter_reduce (preferred) or scatter_add as a robust fallback.

        Args:
            value: Value to search for in arrays

        Returns:
            torch.Tensor: Boolean mask indicating which arrays contain the value
        """
        n_rows = self.get_length()
        device = self.row_offsets.device

        # Handle empty elements case
        if self.elements.get_length() == 0:
            return torch.zeros(n_rows, dtype=torch.bool, device=device)

        # Step 1: Compare all elements with value (vectorized). Use try/except to
        # return all False on failure of comparison.
        try:
            all_matches = self.elements.eq(value)
        except Exception:
            return torch.zeros(n_rows, dtype=torch.bool, device=device)

        # Ensure boolean tensor on correct device
        if not isinstance(all_matches, torch.Tensor):
            all_matches = torch.tensor(all_matches, dtype=torch.bool, device=device)
        else:
            # Critical: ensure both dtype AND device are correct
            all_matches = all_matches.to(dtype=torch.bool, device=device)

        # Step 2: Adaptive strategy - choose between sparse and dense methods
        # Count matches to determine sparsity
        match_count = all_matches.sum()
        if match_count == 0:
            return torch.zeros(n_rows, dtype=torch.bool, device=device)

        total_elements = all_matches.numel()
        match_ratio = match_count.item() / total_elements if total_elements > 0 else 0

        # Threshold: 0.2 (20%) - use cumsum for dense, nonzero for sparse
        # This threshold balances:
        # - Sparse: nonzero + searchsorted is faster (less work on smaller pos array)
        # - Dense: cumsum avoids large pos array and expensive searchsorted on many elements
        USE_CUMSUM_THRESHOLD = 0.2

        if match_ratio > USE_CUMSUM_THRESHOLD:
            # DENSE PATH: Use cumulative sum method (avoids generating large pos array)
            # Convert to long for cumsum
            all_matches_long = all_matches.to(dtype=torch.long)

            prefix = torch.empty(all_matches_long.numel() + 1, dtype=torch.long, device=device)
            prefix[0] = 0
            prefix[1:] = all_matches_long.cumsum(dim=0)
            starts = self.row_offsets[:-1].to(dtype=torch.long, device=device)
            ends = self.row_offsets[1:].to(dtype=torch.long, device=device)
            result = (prefix[ends] - prefix[starts]) > 0

        else:
            # SPARSE PATH: Only keep positions where match is True (original optimization)
            pos = torch.nonzero(all_matches, as_tuple=False).squeeze(-1)

            # Step 3: Map element positions to row indices using searchsorted
            # CRITICAL: Ensure pos is on same device AND dtype as row_offsets
            pos = pos.to(dtype=self.row_offsets.dtype, device=self.row_offsets.device)
            row_ids = torch.searchsorted(self.row_offsets, pos, right=True) - 1

            # Step 4: Aggregate with scatter
            all_matches_long = torch.ones(pos.numel(), dtype=torch.long, device=device)
            result_long = torch.zeros(n_rows, dtype=torch.long, device=device)
            try:
                # Preferred (PyTorch >= 1.12)
                result_long.scatter_reduce_(0, row_ids, all_matches_long, reduce='amax', include_self=False)
            except Exception:
                # Fallback: scatter_add_ is widely available
                result_long.scatter_add_(0, row_ids, all_matches_long)

            result = result_long.bool()

        return result

    def contains_at_indices(self, value, index: torch.Tensor):
        """
        Check containment only for selected logical rows.

        This avoids constructing a full-table result mask when a selective
        predicate has already produced candidate row IDs.
        """
        if not isinstance(index, torch.Tensor):
            raise TypeError('index must be a torch.Tensor')
        device = self.row_offsets.device
        index = index.to(device=device, dtype=torch.long)
        n_selected = int(index.numel())
        if n_selected == 0:
            return torch.empty(0, dtype=torch.bool, device=device)
        if self.elements.get_length() == 0:
            return torch.zeros(n_selected, dtype=torch.bool, device=device)

        starts = self.row_offsets.index_select(0, index)
        ends = self.row_offsets.index_select(0, index + 1)
        lengths = (ends - starts).to(torch.long)
        total_elements = int(lengths.sum().item()) if lengths.numel() > 0 else 0
        if total_elements == 0:
            return torch.zeros(n_selected, dtype=torch.bool, device=device)

        repeated_starts = torch.repeat_interleave(starts, lengths)
        local_offsets = torch.arange(total_elements, device=device, dtype=self.row_offsets.dtype)
        selected_offsets = torch.empty(n_selected + 1, dtype=self.row_offsets.dtype, device=device)
        selected_offsets[0] = 0
        selected_offsets[1:] = torch.cumsum(lengths.to(self.row_offsets.dtype), dim=0)
        row_base = torch.repeat_interleave(selected_offsets[:-1], lengths)
        element_idx = (repeated_starts + local_offsets - row_base).to(torch.long)

        from src.storage.columns.column import CharColumn
        if (
            isinstance(self.elements, CharColumn)
            and self.elements.enum
            and self.elements.encode is not None
        ):
            value_to_code = self.elements._enum_value_to_code_map()
            code = (
                None
                if value_to_code is None
                else value_to_code.get(value)
            )
            if code is None:
                return torch.zeros(
                    n_selected, dtype=torch.bool, device=device
                )
            matches = (
                self.elements.encode.index_select(0, element_idx) == code
            )
            if self.elements.isnull is not None:
                matches = (
                    matches
                    & ~self.elements.isnull.index_select(0, element_idx)
                )
        else:
            matches = self.elements.apply_index(element_idx).eq(value)
        if not isinstance(matches, torch.Tensor):
            matches = torch.tensor(matches, dtype=torch.bool, device=device)
        else:
            matches = matches.to(dtype=torch.bool, device=device)

        prefix = torch.empty(matches.numel() + 1, dtype=torch.int32, device=device)
        prefix[0] = 0
        prefix[1:] = matches.to(torch.int32).cumsum(dim=0)
        return (prefix[selected_offsets[1:].to(torch.long)] - prefix[selected_offsets[:-1].to(torch.long)]) > 0

    def contains_slice(self, value, start: int, end: int,
                       candidate_mask: torch.Tensor = None):
        """
        Check containment for a contiguous logical row range.

        The element range is scanned once and reduced through row offsets. For
        enum strings this consumes packed physical codes directly, avoiding
        both full-column decode and the expanded element-index tensors required
        by ``contains_at_indices``.
        """
        row_count = self.get_length()
        if start < 0 or end < start or end > row_count:
            raise IndexError(
                f"invalid array slice [{start}, {end}) for {row_count} rows"
            )
        device = self.row_offsets.device
        slice_rows = end - start
        if candidate_mask is not None:
            if (
                not isinstance(candidate_mask, torch.Tensor)
                or candidate_mask.dtype != torch.bool
                or candidate_mask.numel() != slice_rows
            ):
                raise ValueError(
                    "candidate_mask must be a boolean tensor matching the slice"
                )
            candidate_mask = candidate_mask.to(device=device)
        if slice_rows == 0:
            return torch.empty(0, dtype=torch.bool, device=device)

        offsets = self.row_offsets[start:end + 1]
        element_start = int(offsets[0].item())
        element_end = int(offsets[-1].item())
        if element_end == element_start:
            return torch.zeros(slice_rows, dtype=torch.bool, device=device)

        from src.storage.columns.column import CharColumn

        if isinstance(self.elements, CharColumn) and self.elements.enum:
            code = self.elements._enum_lookup_code(value)
            if code is None:
                return torch.zeros(
                    slice_rows, dtype=torch.bool, device=device
                )
            codes = (
                self.elements.packed_encode
                if self.elements.packed_encode is not None
                else self.elements.get_data_for_groupby()
            )
            if hasattr(codes, "equals_slice"):
                matches = codes.equals_slice(
                    element_start, element_end, code
                )
            else:
                matches = codes[element_start:element_end] == code
        else:
            data = getattr(self.elements, "data", None)
            decoder = getattr(data, "decode_slice", None)
            if decoder is not None:
                matches = decoder(element_start, element_end) == value
            else:
                element_index = torch.arange(
                    element_start,
                    element_end,
                    dtype=torch.long,
                    device=device,
                )
                matches = self.elements.apply_index(element_index).eq(value)

        if not isinstance(matches, torch.Tensor):
            matches = torch.as_tensor(
                matches, dtype=torch.bool, device=device
            )
        else:
            matches = matches.to(dtype=torch.bool, device=device)
        element_isnull = getattr(self.elements, "isnull", None)
        if element_isnull is not None:
            matches &= ~element_isnull[element_start:element_end]

        relative_offsets = (offsets - element_start).to(torch.long)
        prefix_dtype = (
            torch.int32
            if matches.numel() <= torch.iinfo(torch.int32).max
            else torch.int64
        )
        prefix = torch.empty(
            matches.numel() + 1, dtype=prefix_dtype, device=device
        )
        prefix[0] = 0
        prefix[1:] = matches.to(prefix_dtype).cumsum(
            dim=0, dtype=prefix_dtype
        )
        result = (
            prefix[relative_offsets[1:]]
            - prefix[relative_offsets[:-1]]
        ) > 0
        if self.isnull is not None:
            result &= ~self.isnull[start:end]
        if candidate_mask is not None:
            result &= candidate_mask
        return result

    def contains_any(self, values):
        """
        Check if each array contains any of the specified values.

        Args:
            values: List/set of values to search for

        Returns:
            torch.Tensor: Boolean mask indicating which arrays contain any value
        """
        result = torch.zeros(self.get_length(), dtype=torch.bool, device=self.row_offsets.device)

        for val in values:
            result |= self.contains(val)

        return result

    def contains_all(self, values):
        """
        Check if each array contains all of the specified values.

        Args:
            values: List/set of values that must all be present

        Returns:
            torch.Tensor: Boolean mask indicating which arrays contain all values
        """
        result = torch.ones(self.get_length(), dtype=torch.bool, device=self.row_offsets.device)

        for val in values:
            result &= self.contains(val)

        return result

    # Placeholder implementations for required abstract methods
    def reorder(self, order):
        return self.apply_index(order)

    def eq(self, value):
        """
        Equality comparison for arrays.
        For scalar: check if array contains the value.
        For array: check if arrays are equal (not fully implemented).
        """
        # Treat as "contains" operation for scalar values
        return self.contains(value)

    def ne(self, value):
        """Not equal: array does not contain the value."""
        return ~self.contains(value)

    def gt(self, value):
        """Greater than: check if array length > value."""
        if isinstance(value, int):
            return self.length() > value
        raise NotImplementedError('ArrayColumn: gt only supports integer comparison for length')

    def ge(self, value):
        """Greater than or equal: check if array length >= value."""
        if isinstance(value, int):
            return self.length() >= value
        raise NotImplementedError('ArrayColumn: ge only supports integer comparison for length')

    def lt(self, value):
        """Less than: check if array length < value."""
        if isinstance(value, int):
            return self.length() < value
        raise NotImplementedError('ArrayColumn: lt only supports integer comparison for length')

    def le(self, value):
        """Less than or equal: check if array length <= value."""
        if isinstance(value, int):
            return self.length() <= value
        raise NotImplementedError('ArrayColumn: le only supports integer comparison for length')

    def between(self, lower_bound, upper_bound):
        """Check if array length is between bounds."""
        if isinstance(lower_bound, int) and isinstance(upper_bound, int):
            lengths = self.length()
            return (lengths >= lower_bound) & (lengths <= upper_bound)
        raise NotImplementedError('ArrayColumn: between only supports integer bounds for length')

    def isin(self, pattern):
        """Check if array contains any value from pattern."""
        if isinstance(pattern, (list, tuple, set)):
            return self.contains_any(pattern)
        else:
            return self.contains(pattern)

    def unnest(self):
        """
        Flatten arrays into rows.
        Returns dict with 'row_ids' (which original row) and 'values' (element column).
        """
        lengths = (self.row_offsets[1:] - self.row_offsets[:-1]).to(torch.long)
        row_ids = torch.repeat_interleave(
            torch.arange(self.get_length(), dtype=torch.long, device=self.row_offsets.device),
            lengths
        )
        return {
            'row_ids': row_ids,
            'values': self.elements
        }

    def apply_index_with_null(self, index, null_num):
        result = self.apply_index(index)
        return result.append_null_elements_on_the_tail(null_num)

    def top_n(self, n, order=None):
        if order is not None:
            idx = order[:n]
        else:
            idx = torch.arange(min(n, self.get_length()), device=self.device)
        return self.apply_index(idx)

    def split(self, split: list):
        """Split into multiple ArrayColumns."""
        # Split offsets need special handling
        current_pos = 0
        result = []

        for chunk_size in split:
            # Get offset range for this chunk
            chunk_offsets = self.row_offsets[current_pos:current_pos + chunk_size + 1]

            # Adjust offsets to start at 0
            offset_adjustment = chunk_offsets[0]
            adjusted_offsets = chunk_offsets - offset_adjustment

            # Get element range
            start_elem = offset_adjustment.item()
            end_elem = chunk_offsets[-1].item()

            # Extract elements
            if start_elem < end_elem:
                elem_indices = torch.arange(start_elem, end_elem, device=self.device)
                chunk_elements = self.elements.apply_index(elem_indices)
            else:
                chunk_elements = self.elements.apply_index(torch.tensor([], dtype=torch.long, device=self.device))

            # Extract isnull
            chunk_isnull = None if self.isnull is None else self.isnull[current_pos:current_pos + chunk_size]

            result.append(ArrayColumn(adjusted_offsets, chunk_elements, dtype=self.dtype,
                                     device=self.device, isnull=chunk_isnull, raw_min_max=self.raw_min_max))

            current_pos += chunk_size

        return result

    @staticmethod
    def merge(col_list: List['ArrayColumn']):
        """Merge multiple ArrayColumns into one."""
        if not col_list:
            raise ValueError('Cannot merge empty list')
        device = col_list[0].device
        if any(col.device != device for col in col_list):
            raise ValueError('ArrayColumn.merge requires one device')
        element_type = type(col_list[0].elements)
        if any(type(col.elements) is not element_type for col in col_list):
            raise TypeError('ArrayColumn.merge requires matching element column types')
        merge_elements = getattr(element_type, 'merge', None)
        if merge_elements is None:
            raise TypeError(f'{element_type.__name__} does not support merge')
        elements = merge_elements([col.elements for col in col_list])

        offsets = [torch.zeros(1, dtype=col_list[0].row_offsets.dtype, device=device)]
        element_base = 0
        for col in col_list:
            current = col.row_offsets
            offsets.append(current[1:].to(device=device) + element_base)
            element_base += int(current[-1].item())
        merged_offsets = torch.cat(offsets)
        isnull = merge_isnull(col_list)
        return ArrayColumn(
            merged_offsets, elements, dtype=col_list[0].dtype,
            device=device, isnull=isnull,
            raw_min_max=col_list[0].raw_min_max,
        )
