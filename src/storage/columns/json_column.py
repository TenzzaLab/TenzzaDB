"""
JsonColumn

A lightweight implementation of a JSON virtual column that contains multiple
sub-columns mapped by JSON paths. Sub-columns can be ordinary `Column` objects
(for typed fixed paths like `a.b`, `a.c`) or `VariantColumn` objects for
dynamic/multi-typed paths (like `a.d`, `a.d.e`).

This implementation focuses on storage/projection operations and keeps the
feature set intentionally small: apply_index, apply_mask, append_null_elements_on_the_tail,
get_subcolumn_by_path, to_device, merge, and basic metadata exposure.

Each sub-column must expose a small set of methods: `get_length()`,
`apply_index()`, `apply_mask()`, `append_null_elements_on_the_tail()`, `to_device()`.

FST Integration (NEW):
    - Uses PathFST with marisa-trie for efficient path storage (10x+ memory reduction)
    - Automatically enabled when path count > 50 (configurable)
    - Falls back to dict for small path counts or when marisa-trie unavailable
    - Shared FST across column operations (clone, filter, etc.)
"""
from typing import Dict, List, Optional

import torch
from src.storage.columns.column import AbstractColumn
from src.storage.columns.variant_column import VariantColumn
from src.storage.util import mask2index

# Optional FST support
try:
    from src.storage.columns.path_fst import PathFST
    HAS_FST = True
except ImportError:
    HAS_FST = False
    PathFST = None


class JsonColumn(AbstractColumn):
    """Virtual JSON column composed of named sub-columns.

    Storage Strategy:
        - When FST enabled (default): stores columns by integer path_id, path_fst manages strings
        - When FST disabled: falls back to dict with string keys (for compatibility)

    Attributes:
        path_fst: PathFST instance managing all path strings
        _data_by_id: Dict[int, AbstractColumn] -- PRIMARY storage (path_id -> column)
        _legacy_data: Optional[Dict[str, AbstractColumn]] -- fallback when FST disabled
        dynamic_paths: List[int] -- path IDs of dynamic (VariantColumn) paths
        typed_paths: List[int] -- path IDs of typed (regular Column) paths
    """

    # Always use FST (threshold=0 means always enable)
    FST_THRESHOLD = 0

    def __init__(self, data, dtype=None, device='cpu', isnull: torch.Tensor = None,
                 raw_min_max=None, use_fst: Optional[bool] = None, path_fst: Optional['PathFST'] = None):
        """Create a JsonColumn.

        Args:
            data: mapping from json path (string) to column-like object (Column or VariantColumn)
            dtype, device, isnull, raw_min_max: forwarded to AbstractColumn
            use_fst: explicitly enable/disable FST (default: True if available)
            path_fst: optional pre-existing PathFST instance (for sharing across operations)
        """
        if not isinstance(data, dict):
            raise TypeError('data must be a dict mapping path->column')
        # Validate keys and values
        for k, v in data.items():
            if not isinstance(k, str):
                raise TypeError('path keys must be strings')
            if not isinstance(v, AbstractColumn):
                raise TypeError(f'value for path {k} must be an AbstractColumn')

        # Auto-detect whether to use FST
        if use_fst is None:
            use_fst = HAS_FST and len(data) > self.FST_THRESHOLD

        self.use_fst = use_fst and HAS_FST
        self.path_fst: Optional['PathFST'] = None
        self._data_by_id: Dict[int, AbstractColumn] = {}
        self._legacy_data: Optional[Dict[str, AbstractColumn]] = None

        # Initialize storage based on FST availability
        if self.use_fst:
            # FST mode: store by integer ID, strings go to FST
            if path_fst is None:
                self.path_fst = PathFST()
                for path in data.keys():
                    self.path_fst.add_path(path)
                self.path_fst.finalize()
            else:
                self.path_fst = path_fst

            # Convert string keys to integer IDs
            for path, col in data.items():
                path_id = self.path_fst.get_path_id(path)
                if path_id is not None:
                    self._data_by_id[path_id] = col
        else:
            # Legacy mode: keep string keys (for compatibility when FST unavailable)
            self._legacy_data = data

        # Partition paths into dynamic/typed (store as IDs when FST enabled)
        if self.use_fst:
            self.dynamic_paths: List[int] = []
            self.typed_paths: List[int] = []
            for path, col in data.items():
                path_id = self.path_fst.get_path_id(path)
                if isinstance(col, VariantColumn):
                    self.dynamic_paths.append(path_id)
                else:
                    self.typed_paths.append(path_id)
        else:
            # Legacy: store as strings
            self.dynamic_paths: List = [p for p, c in data.items() if isinstance(c, VariantColumn)]
            self.typed_paths: List = [p for p, c in data.items() if not isinstance(c, VariantColumn)]

        # Compute representative length
        rep_len = 0
        first_col = self._get_first_column()
        if first_col:
            try:
                rep_len = first_col.get_length()
            except Exception:
                if hasattr(first_col, 'data') and isinstance(first_col.data, torch.Tensor):
                    rep_len = first_col.data.numel()

        # Infer isnull if not provided
        if isnull is None:
            for col in self._iter_columns():
                if getattr(col, 'isnull', None) is not None:
                    isnull = col.isnull
                    break

        # Initialize parent class with proper dtype
        if dtype is None:
            from src.storage.datatype import DataType
            dtype = DataType.json

        # Call parent init (JsonColumn doesn't use data tensor, so we skip it)
        self.dtype = dtype
        self.device = device
        self.isnull = isnull
        self.raw_min_max = raw_min_max
        self._length = rep_len


    def _get_first_column(self) -> Optional[AbstractColumn]:
        """Helper: get first column regardless of storage mode"""
        if self.use_fst and self._data_by_id:
            return next(iter(self._data_by_id.values()))
        elif self._legacy_data:
            return next(iter(self._legacy_data.values()))
        return None

    def _iter_columns(self):
        """Helper: iterate over all columns"""
        if self.use_fst:
            return self._data_by_id.values()
        else:
            return self._legacy_data.values() if self._legacy_data else []

    def iter_path_columns(self):
        """Iterate over all (path_string, column) pairs.

        Returns:
            Iterator of (str, AbstractColumn) tuples
        """
        if self.use_fst and self.path_fst:
            # FST mode: convert path IDs back to strings
            for path_id, col in self._data_by_id.items():
                path_str = self.path_fst.get_path_string(path_id)
                if path_str is not None:
                    yield (path_str, col)
        else:
            # Legacy mode: iterate dict
            if self._legacy_data:
                for path_str, col in self._legacy_data.items():
                    yield (path_str, col)

    def get_subcolumn_by_path(self, path: str) -> AbstractColumn:
        """Return the subcolumn for the given JSON path.

        Uses FST-based lookup for efficiency.

        Args:
            path: JSON path string (case-insensitive)

        Returns:
            Sub-column corresponding to the path

        Raises:
            KeyError: if path not present
        """
        if self.use_fst and self.path_fst:
            # FST mode: convert path to ID, then lookup
            path_id = self.path_fst.get_path_id(path)
            if path_id is not None and path_id in self._data_by_id:
                return self._data_by_id[path_id]
            raise KeyError(f"Path not found or case-ambiguous: {path}")
        else:
            # Legacy mode: direct dict lookup
            if self._legacy_data and path in self._legacy_data:
                return self._legacy_data[path]
            matches = [
                key for key in (self._legacy_data or {})
                if key.casefold() == path.casefold()
            ]
            if len(matches) == 1:
                return self._legacy_data[matches[0]]
            raise KeyError(f"Path not found or case-ambiguous: {path}")

    def get_subcolumn_by_path_id(self, path_id: int) -> Optional[AbstractColumn]:
        """Get subcolumn by FST path ID (faster than string lookup).

        Only available when FST is enabled.

        Args:
            path_id: Integer path ID from FST

        Returns:
            Sub-column if found, None otherwise
        """
        if self.use_fst and self._data_by_id is not None:
            return self._data_by_id.get(path_id)
        return None

    def get_length(self):
        return self._length

    def get_memory_occupation(self):
        total = 0

        # isnull tensor memory
        if self.isnull is not None:
            total += self.isnull.element_size() * self.isnull.numel()

        # Sub-columns memory
        for col in self._iter_columns():
            try:
                total += col.get_memory_occupation()
            except Exception:
                try:
                    if hasattr(col, 'data') and isinstance(col.data, torch.Tensor):
                        total += col.data.element_size() * col.data.numel()
                except Exception:
                    pass

        # FST memory (if enabled) - this is the KEY savings!
        if self.use_fst and self.path_fst is not None:
            try:
                fst_stats = self.path_fst.get_memory_usage()
                total += fst_stats['estimated_bytes']
            except Exception:
                pass

        # Legacy dict memory (when FST disabled)
        if not self.use_fst and self._legacy_data:
            # Estimate: ~50 bytes overhead per string key
            for key in self._legacy_data.keys():
                total += len(key.encode('utf-8')) + 50

        return total

    def apply_index(self, index: torch.Tensor):
        """Apply logical row index selection to all sub-columns and return a new JsonColumn."""
        if not isinstance(index, torch.Tensor):
            raise TypeError('index must be a torch.Tensor')

        new_isnull = None if self.isnull is None else self.isnull[index]
        
        # Create new JsonColumn directly with internal storage
        new = JsonColumn.__new__(JsonColumn)
        new.use_fst = self.use_fst
        new.path_fst = self.path_fst  # Share FST
        new.dtype = self.dtype
        new.device = self.device
        new.isnull = new_isnull
        new.raw_min_max = self.raw_min_max
        new._length = index.numel()
        
        # Apply index to all columns (keep ID-based storage)
        if self.use_fst:
            new._data_by_id = {}
            for path_id, col in self._data_by_id.items():
                new._data_by_id[path_id] = col.apply_index(index)
            new._legacy_data = None
            new.dynamic_paths = self.dynamic_paths  # Copy path IDs
            new.typed_paths = self.typed_paths
        else:
            new._legacy_data = {}
            for p, col in self._legacy_data.items():
                new._legacy_data[p] = col.apply_index(index)
            new._data_by_id = {}
            new.dynamic_paths = self.dynamic_paths  # Copy path strings
            new.typed_paths = self.typed_paths
        
        return new

    def apply_mask(self, mask: torch.Tensor):
        idx = mask2index(mask)
        return self.apply_index(idx)

    def append_null_elements_on_the_tail(self, null_num: int):
        if null_num <= 0:
            return self

        # Infer device
        device = None
        if self.isnull is not None:
            device = self.isnull.device
        else:
            first_col = self._get_first_column()
            if first_col and hasattr(first_col, 'data') and isinstance(first_col.data, torch.Tensor):
                device = first_col.data.device
        if device is None:
            device = 'cpu'

        # Update isnull
        if self.isnull is None:
            new_isnull = torch.zeros(self._length + null_num, dtype=torch.bool, device=device)
            new_isnull[-null_num:] = True
        else:
            new_isnull = torch.cat([self.isnull, torch.ones(null_num, dtype=torch.bool, device=device)])

        # Create new JsonColumn directly with internal storage
        new = JsonColumn.__new__(JsonColumn)
        new.use_fst = self.use_fst
        new.path_fst = self.path_fst
        new.dtype = self.dtype
        new.device = self.device
        new.isnull = new_isnull
        new.raw_min_max = self.raw_min_max
        new._length = self._length + null_num

        # Apply to all columns (keep ID-based storage)
        if self.use_fst:
            new._data_by_id = {}
            for path_id, col in self._data_by_id.items():
                try:
                    new._data_by_id[path_id] = col.append_null_elements_on_the_tail(null_num)
                except Exception:
                    new._data_by_id[path_id] = col
            new._legacy_data = None
            new.dynamic_paths = self.dynamic_paths
            new.typed_paths = self.typed_paths
        else:
            new._legacy_data = {}
            for p, col in self._legacy_data.items():
                try:
                    new._legacy_data[p] = col.append_null_elements_on_the_tail(null_num)
                except Exception:
                    new._legacy_data[p] = col
            new._data_by_id = {}
            new.dynamic_paths = self.dynamic_paths
            new.typed_paths = self.typed_paths

        return new

    def pin_memory(self):
        """Pin all sub-columns in the JSON structure."""
        if self.device == 'cpu' and self.isnull is not None and not self.isnull.is_pinned():
            self.isnull = self.isnull.pin_memory()
        if self.use_fst:
            for col in self._data_by_id.values():
                col.pin_memory()
        else:
            for col in self._legacy_data.values():
                col.pin_memory()
        return self

    def to_device(self, device, non_blocking=False):
        new_isnull = None if self.isnull is None else self.isnull.to(
            device, non_blocking=non_blocking)

        # Create new JsonColumn directly with internal storage
        new = JsonColumn.__new__(JsonColumn)
        new.use_fst = self.use_fst
        new.path_fst = self.path_fst
        new.dtype = self.dtype
        new.device = device
        new.isnull = new_isnull
        new.raw_min_max = self.raw_min_max
        new._length = self._length

        # Apply to all columns (keep ID-based storage)
        if self.use_fst:
            new._data_by_id = {}
            for path_id, col in self._data_by_id.items():
                new._data_by_id[path_id] = col.to_device(device, non_blocking=non_blocking)
            new._legacy_data = None
            new.dynamic_paths = self.dynamic_paths
            new.typed_paths = self.typed_paths
        else:
            new._legacy_data = {}
            for p, col in self._legacy_data.items():
                new._legacy_data[p] = col.to_device(device, non_blocking=non_blocking)
            new._data_by_id = {}
            new.dynamic_paths = self.dynamic_paths
            new.typed_paths = self.typed_paths

        return new

    def reorder(self, order):
        pass

    def eq(self, value):
        pass

    def ne(self, value):
        pass

    def path_exists(self, path: str) -> bool:
        """
        Check if a JSON path exists in this column's schema.

        Args:
            path: JSON path string (case-insensitive)

        Returns:
            True if the path exists, False otherwise

        Example:
            >>> json_col.path_exists('studio')  # Check if 'studio' field exists
            True
            >>> json_col.path_exists('nonexistent')
            False
        """
        if self.use_fst and self.path_fst:
            # FST mode: check if path_id exists
            path_id = self.path_fst.get_path_id(path)
            return path_id is not None and path_id in self._data_by_id
        else:
            # Legacy mode: check dict
            if not self._legacy_data:
                return False
            if path in self._legacy_data:
                return True
            return sum(
                key.casefold() == path.casefold()
                for key in self._legacy_data
            ) == 1

    def has_path(self, path: str) -> torch.Tensor:
        """
        Return a boolean mask indicating which rows have a non-null value at the given path.

        **GPU-Accelerated**: This method returns a GPU tensor when the column data is on GPU,
        enabling efficient filtering and boolean operations in WHERE clauses.

        This is useful for queries like:
        - WHERE content->>'$.field' IS NOT NULL
        - WHERE JSON_EXISTS(content, '$.field')

        Args:
            path: JSON path string (case-insensitive)

        Returns:
            torch.Tensor: Boolean mask of shape [n_rows], True where path has non-null value
                         The tensor is on the same device as the column data (CPU/GPU)

        Example:
            >>> # Check which rows have 'categoryPath' field with non-null values
            >>> mask = json_col.has_path('categoryPath')  # GPU tensor if data on GPU
            >>> # Row 0 has categoryPath="aa" -> True
            >>> # Row 1 has categoryPath=3 -> True
            >>> # Row with missing categoryPath -> False
            >>>
            >>> # Combine with other GPU operations (all on GPU, no CPU-GPU transfer)
            >>> combined = mask & (json_col.get_subcolumn_by_path('studio') == 111)

        Performance:
            - Path lookup: O(1) with FST optimization
            - Null check: O(1) tensor inversion on GPU (~isnull)
            - No CPU-GPU data transfer for the mask itself

        Note:
            - Returns all False if path doesn't exist in schema
            - For VariantColumn subcolumns, checks both type validity and null mask
            - The mask creation and inversion are fully GPU-accelerated
        """
        # Infer device from existing data (prefer GPU if available)
        device = self.device if hasattr(self, 'device') else 'cpu'
        n_rows = self.get_length()

        # Path existence check (CPU operation, but minimal overhead)
        if not self.path_exists(path):
            # Return GPU tensor of all False
            return torch.zeros(n_rows, dtype=torch.bool, device=device)

        try:
            # Get the subcolumn for this path
            sub_col = self.get_subcolumn_by_path(path)

            # GPU-accelerated null check
            if hasattr(sub_col, 'isnull') and sub_col.isnull is not None:
                # GPU operation: element-wise NOT on boolean tensor
                # This is fully parallelized on GPU
                return ~sub_col.isnull
            elif hasattr(sub_col, 'is_not_null'):
                # For VariantColumn: use optimized is_not_null method
                return sub_col.is_not_null()
            else:
                # No explicit null tracking, assume all rows are valid
                # Return GPU tensor of all True
                return torch.ones(n_rows, dtype=torch.bool, device=device)

        except Exception:
            # Path exists in schema but error accessing, return all False
            return torch.zeros(n_rows, dtype=torch.bool, device=device)

    def get_all_paths(self) -> List[str]:
        """
        Get list of all available JSON paths in this column.

        Returns:
            List of path strings

        Example:
            >>> json_col.get_all_paths()
            ['STUDIO', 'DEPARTMENTID', 'CATEGORYPATH', 'TYPE']
        """
        if self.use_fst and self.path_fst:
            # FST mode: get all paths from FST
            return [self.path_fst.get_path_string(path_id)
                    for path_id in self._data_by_id.keys()
                    if self.path_fst.get_path_string(path_id) is not None]
        else:
            # Legacy mode: get keys from dict
            return list(self._legacy_data.keys()) if self._legacy_data else []

    def gt(self, value):
        pass

    def ge(self, value):
        pass

    def lt(self, value):
        pass

    def le(self, value):
        pass

    def between(self, lower_bound, upper_bound):
        pass

    def isin(self, pattern):
        pass

    def apply_index_with_null(self, index, null_num):
        pass

    def top_n(self, n, order=None):
        pass

    def split(self, split: list):
        pass

    @staticmethod
    def merge(col_list: List['JsonColumn']):
        if not col_list:
            raise ValueError('Cannot merge an empty JsonColumn list')
        import torch

        device = col_list[0].device
        if any(col.device != device for col in col_list):
            raise ValueError('JsonColumn.merge requires one device')
        maps = [dict(col.iter_path_columns()) for col in col_list]
        paths = sorted({path for mapping in maps for path in mapping})
        merged = {}
        for path in paths:
            prototype = next(mapping[path] for mapping in maps if path in mapping)
            parts = []
            for col, mapping in zip(col_list, maps):
                if path in mapping:
                    parts.append(mapping[path])
                    continue
                empty_index = torch.empty(0, dtype=torch.long, device=device)
                missing = prototype.apply_index(empty_index)
                missing = missing.append_null_elements_on_the_tail(col.get_length())
                parts.append(missing)
            column_type = type(prototype)
            if any(type(part) is not column_type for part in parts):
                raise TypeError(f'JSON path {path} changes physical column type')
            merged[path] = column_type.merge(parts)
        return JsonColumn(
            merged, dtype=col_list[0].dtype, device=device,
            raw_min_max=col_list[0].raw_min_max, use_fst=True)

    # convenience
    def paths(self) -> List[str]:
        """Return list of all path strings"""
        if self.use_fst and self.path_fst:
            return self.path_fst.get_all_paths()
        elif self._legacy_data:
            return list(self._legacy_data.keys())
        return []
