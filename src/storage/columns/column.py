"""
Column Data Storage and Operations

This module provides comprehensive column data storage and manipulation capabilities
for the TQEx system. It includes abstract base classes for columns, concrete
implementations for different data types, and specialized handling for character
data and string operations.

The module supports various operations including filtering, sorting, indexing,
and data type conversions, optimized for both CPU and GPU execution.
"""

from abc import ABC, abstractmethod

import numpy
import os
import torch

import config
from src.storage.datatype import DataType
from src.storage.columns.tensor_string import TensorString
from src.storage.util import mask2index, append_ones_to_the_tail, append_zeros_to_the_tail

_UNSET = object()


class LazyVarcharStringAccessor:
    """Random-access CPU string reader backed by the canonical varchar_string files."""

    def __init__(self, base_dir: str, meta: dict):
        self.base_dir = base_dir
        self.meta = meta
        self._starts = None
        self._lengths = None
        self._values = None

    def _ensure_index(self):
        if self._starts is None or self._lengths is None:
            from src.storage.io.raw_tensor import load_raw_tensor
            starts_meta = self.meta.get('starts_raw')
            if not isinstance(starts_meta, dict):
                starts_meta = {
                    'format': 'raw_tensor',
                    'resource': self.meta.get('starts', 'str_start.bin'),
                    'dtype': self.meta.get('starts_dtype', 'int64'),
                    'shape': [int(self.meta.get('count', 0))],
                }
            lengths_meta = self.meta.get('lengths_raw')
            if not isinstance(lengths_meta, dict):
                lengths_meta = {
                    'format': 'raw_tensor',
                    'resource': self.meta.get('lengths', 'str_length.bin'),
                    'dtype': self.meta.get('lengths_dtype', 'int64'),
                    'shape': [int(self.meta.get('count', 0))],
                }
            starts = load_raw_tensor(self.base_dir, starts_meta, device='cpu')
            lengths = load_raw_tensor(self.base_dir, lengths_meta, device='cpu')
            self._starts = starts.numpy() if isinstance(starts, torch.Tensor) else numpy.asarray(starts)
            self._lengths = lengths.numpy() if isinstance(lengths, torch.Tensor) else numpy.asarray(lengths)
        return self._starts, self._lengths

    def take(self, indices) -> numpy.ndarray:
        starts, lengths = self._ensure_index()
        idx = numpy.asarray(indices, dtype=numpy.int64)
        flat = idx.reshape(-1)
        values_name = self.meta.get('values', 'char_arr.bin')
        values_path = os.path.join(self.base_dir, values_name)
        out = []
        values_meta = self.meta.get('values_raw')
        if isinstance(values_meta, dict) and values_meta.get('format') == 'raw_tensor_arena':
            arena_path = os.path.normpath(os.path.join(
                self.base_dir, values_meta['resource']))
            arena_offset = int(values_meta.get('offset', 0))
            descriptor = os.open(arena_path, os.O_RDONLY)
            try:
                for i in flat:
                    start = int(starts[i])
                    size = int(lengths[i])
                    raw = os.pread(descriptor, size, arena_offset + start)
                    if len(raw) != size:
                        raise IOError(
                            f'short arena payload read: {len(raw)} != {size}')
                    out.append(raw.decode('utf-8'))
            finally:
                os.close(descriptor)
            return numpy.asarray(out, dtype=object).reshape(idx.shape)

        with open(values_path, 'rb') as f:
            for i in flat:
                start = int(starts[i])
                size = int(lengths[i])
                f.seek(start)
                out.append(f.read(size).decode('utf-8'))
        return numpy.asarray(out, dtype=object).reshape(idx.shape)

    def find_sorted(self, value: str):
        """Return the exact code for a sorted string dictionary, or None."""
        target = str(value)
        lo = 0
        hi = int(self.meta.get('count', 0) or 0)
        while lo < hi:
            mid = (lo + hi) // 2
            current = str(self.take([mid])[0])
            if current < target:
                lo = mid + 1
            else:
                hi = mid
        if lo < int(self.meta.get('count', 0) or 0):
            current = str(self.take([lo])[0])
            if current == target:
                return lo
        return None



def merge_isnull(col_list) -> torch.Tensor:
    """
    Merge null masks (is_null) from multiple columns.
    
    Args:
        col_list (list): List of Column objects
        
    Returns:
        torch.Tensor: Combined null mask or None if no columns contain nulls
    """
    contains_null = any([col.contains_null() for col in col_list])
    if contains_null:
        isnull_list = []
        for col in col_list:
            if col.contains_null():
                isnull_list.append(col.isnull)
            else:
                isnull_list.append(torch.zeros(col.get_length(), device=col.device, dtype=torch.bool))
        is_null = torch.cat(isnull_list)
    else:
        is_null = None
    return is_null


def get_tensor_occupation(tensor: torch.Tensor) -> int:
    """
    Calculate memory occupation of a tensor in bytes.
    
    Args:
        tensor (torch.Tensor): Input tensor
        
    Returns:
        int: Memory occupation in bytes
    """
    if tensor is not None:
        if isinstance(tensor, torch.Tensor):
            return tensor.element_size() * tensor.numel()
        packed_tensors = (
            getattr(tensor, name, None)
            for name in (
                "words",
                "encoded",
                "bases",
                "first_values",
                "widths",
                "word_offsets",
            )
        )
        return sum(
            value.element_size() * value.numel()
            for value in packed_tensors
            if isinstance(value, torch.Tensor)
        )
    else:
        return 0


class AbstractColumn(ABC):
    """
    Abstract base class for column data storage and operations.
    
    This class defines the common interface that all column implementations
    must provide. It includes methods for data access, filtering, sorting,
    and various comparison operations.
    
    Attributes:
        data (torch.Tensor): The actual data tensor
        dtype (DataType): Data type of the column
        device (str): Device where the data is stored
        isnull (torch.Tensor): Boolean mask indicating null values
        raw_min_max (tuple): Min and max values for optimization
    """

    def __init__(self, data, dtype, device, isnull: torch.Tensor = None,
                 raw_min_max: (int, int) = None):
        """
        Initialize the abstract column.
        
        Args:
            data (torch.Tensor): Data tensor
            dtype (DataType): Data type
            device (str): Device for storage
            isnull (torch.Tensor): Null value mask
            raw_min_max (tuple): Min/max values for optimization
        """
        self.raw_min_max = raw_min_max
        # Initialize data type
        self.dtype = dtype
        if dtype is None:
            if data is None:
                raise ValueError('dtype must be provided when data is None')
            dtype = data.dtype
            if dtype == torch.int32 or dtype == torch.int64:
                self.dtype = DataType.int
            else:
                self.dtype = DataType.float
        # Initialize data
        self.data = data
        self.device = device
        self.isnull = isnull

    def contains_null(self):
        """
        Check if the column contains null values.
        
        Returns:
            bool: True if column contains nulls
        """
        return self.isnull is not None

    @abstractmethod
    def get_memory_occupation(self):
        """
        Get memory occupation of the column in bytes.
        
        Returns:
            int: Memory occupation in bytes
        """
        pass

    def get_data(self):
        """
        Get the raw data tensor,
        get_data() usually used for numerical comparison or calculation.
        numerical columns directly return data while special columns like charcolumns
        return the encode value.
        
        Returns:
            torch.Tensor: Data tensor
        """
        return self.data

    @abstractmethod
    def reorder(self, order):
        """
        Reorder the column data according to the given order.
        
        Args:
            order (torch.Tensor): Indices for reordering
            
        Returns:
            AbstractColumn: New column with reordered data
        """
        pass

    @abstractmethod
    def append_null_elements_on_the_tail(self, null_num):
        """
        Append null elements to the end of the column.
        
        Args:
            null_num (int): Number of null elements to append
            
        Returns:
            AbstractColumn: New column with null elements appended
        """
        pass

    @abstractmethod
    def eq(self, value):
        """
        Check equality with a value.
        
        Args:
            value: Value to compare with
            
        Returns:
            torch.Tensor: Boolean mask of equal elements
        """
        pass

    @abstractmethod
    def ne(self, value):
        """
        Check inequality with a value.
        
        Args:
            value: Value to compare with
            
        Returns:
            torch.Tensor: Boolean mask of unequal elements
        """
        pass

    @abstractmethod
    def gt(self, value):
        """
        Check greater than a value.
        
        Args:
            value: Value to compare with
            
        Returns:
            torch.Tensor: Boolean mask of greater elements
        """
        pass

    @abstractmethod
    def ge(self, value):
        """
        Check greater than or equal to a value.
        
        Args:
            value: Value to compare with
            
        Returns:
            torch.Tensor: Boolean mask of greater or equal elements
        """
        pass

    @abstractmethod
    def lt(self, value):
        """
        Check less than a value.
        
        Args:
            value: Value to compare with
            
        Returns:
            torch.Tensor: Boolean mask of less elements
        """
        pass

    @abstractmethod
    def le(self, value):
        """
        Check less than or equal to a value.
        
        Args:
            value: Value to compare with
            
        Returns:
            torch.Tensor: Boolean mask of less or equal elements
        """
        pass

    @abstractmethod
    def between(self, lower_bound, upper_bound):
        """
        Check if values are between lower and upper bounds.
        
        Args:
            lower_bound: Lower bound value
            upper_bound: Upper bound value
            
        Returns:
            torch.Tensor: Boolean mask of elements within bounds
        """
        pass

    @abstractmethod
    def isin(self, pattern):
        """
        Check if values are in a pattern set.
        
        Args:
            pattern: Pattern or set of values
            
        Returns:
            torch.Tensor: Boolean mask of elements in pattern
        """
        pass

    def __eq__(self, other):
        return self.eq(other)

    def __ne__(self, other):
        return self.ne(other)

    def __gt__(self, other):
        return self.gt(other)

    def __ge__(self, other):
        return self.ge(other)

    def __lt__(self, other):
        return self.lt(other)

    def __le__(self, other):
        return self.le(other)

    @abstractmethod
    def apply_index(self, index):
        pass


    @abstractmethod
    def apply_index_with_null(self, index, null_num):
        pass

    @abstractmethod
    def apply_mask(self, mask):
        pass

    @abstractmethod
    def top_n(self, n, order=None):
        pass

    @abstractmethod
    def split(self, split: list):
        pass

    @abstractmethod
    def get_length(self):
        pass

    def _append_null_to_isnull(self, null_num, isnull=None):
        if isnull is None:
            isnull = self.isnull
        if isnull is None:
            isnull = torch.zeros(self.get_length() + null_num, dtype=torch.bool, device=self.device)
            if null_num > 0:
                isnull[-null_num:] = True
        else:
            isnull = append_ones_to_the_tail(isnull, null_num)
        return isnull

    def cast(self, new_type):
        pass

    @abstractmethod
    def to_device(self, device, non_blocking=False):
        pass

    def pin_memory(self):
        """Pin the column data in CPU memory for faster H2D transfer."""
        pass

    @staticmethod
    def merge(col_list):
        pass





class Column(AbstractColumn):
    """
    Concrete implementation of AbstractColumn for numeric data types including
    INT, converted DATE, CHAR(1), etc.
    
    This class provides the standard implementation for storing and manipulating
    numeric data (integers and floats) in columnar format. It supports all
    the operations defined in AbstractColumn with optimized implementations
    for numeric data types.
    
    Attributes:
        data (torch.Tensor): The numeric data tensor
        dtype (DataType): Data type (int or float)
        device (str): Device where data is stored
        isnull (torch.Tensor): Null value mask
        raw_min_max (tuple): Min/max values for optimization
    """

    def __init__(self, data, dtype=None, device='cpu', isnull: torch.Tensor = None,
                 raw_min_max=None, logical_length=None):
        """
        Initialize a numeric column.
        
        Args:
            data (torch.Tensor): Numeric data tensor
            dtype (DataType): Data type (int or float)
            device (str): Device for storage
            isnull (torch.Tensor): Null value mask
            raw_min_max (tuple): precomputed min/max values of the original table,
                raw_min_max is used in overflow check to decide whether to enable multi-column encoding optimization
        """
        # Initialize raw_min_max
        AbstractColumn.__init__(self, data, dtype, device, isnull, raw_min_max)
        self._logical_length = (
            None if logical_length is None else int(logical_length)
        )

    def get_memory_occupation(self):
        """
        Calculate total memory occupation of the column.
        
        Returns:
            int: Total memory occupation in bytes
        """
        total_memory_occupation = get_tensor_occupation(self.data)
        total_memory_occupation += get_tensor_occupation(self.isnull)
        return total_memory_occupation

    def get_data(self):
        """
        Get the raw data tensor.
        
        Returns:
            torch.Tensor: Data tensor
        """
        if self.dtype == DataType.string:
            pass
        else:
            if self.data is None:
                raise RuntimeError('column value payload was not loaded')
            decoder = getattr(self.data, "decode", None)
            if decoder is not None:
                self.data = decoder()
            return self.data

    def get_length(self):
        """
        Get the length of the column.
        
        Returns:
            int: Number of elements in the column
        """
        if self._logical_length is not None:
            return self._logical_length
        if self.data is None:
            if self.isnull is not None:
                return self.isnull.numel()
            raise RuntimeError('column has neither values nor a logical length')
        return self.data.numel()

    def reorder(self, order):
        """
        Reorder the column data according to the given order.
        
        Args:
            order (torch.Tensor): Indices for reordering
            
        Returns:
            Column: New column with reordered data
        """
        data = self.data[order]
        isnull = None
        if self.contains_null():
            isnull = self.isnull[order]
        return new_column_like(self, data=data, isnull=isnull)


    def apply_index_with_null(self, index, null_num):
        """
        Apply index with null elements appended.
        
        Args:
            index (torch.Tensor): Indices to select
            null_num (int): Number of null elements to append
            
        Returns:
            Column: New column with indexed data and nulls
        """
        new_data = self.data[index]
        isnull = torch.zeros((index.numel(),), dtype=torch.bool, device=index.device) \
            if self.isnull is None else self.isnull[index]
        if null_num > 0:
            isnull[-null_num:] = True
        return new_column_like(column=self, data=new_data, isnull=isnull)


    def append_null_elements_on_the_tail(self, null_num):
        """
        Append null elements to the end of the column.
        
        Args:
            null_num (int): Number of null elements to append
            
        Returns:
            Column: New column with null elements appended
        """
        zeros = torch.zeros(null_num, dtype=self.data.dtype, device=self.device)
        new_data = torch.cat((self.data, zeros))
        isnull = self._append_null_to_isnull(null_num)

        return new_column_like(column=self, data=new_data, isnull=isnull)


    def compare(self, value, mode):
        """
        Compare column values with a given value using specified mode.
        
        Args:
            value: Value to compare with
            mode (str): Comparison mode ('eq', 'ne', 'gt', 'ge', 'lt', 'le')
            
        Returns:
            torch.Tensor: Boolean mask of comparison results
        """
        if DataType == DataType.string:
            raise Exception('operator erroneously routed, string-based comparison is implemented in CHAR_COLUMN')
            # res =
        # Process input
        if self.dtype == DataType.date and isinstance(value, str):
            value = int(value.replace('-', ''))
        elif self.dtype == DataType.character:
            value = ord(value)
        if isinstance(value, Column):
            value = value.get_data()
        if mode == '=':
            res = torch.eq(self.data, value)
        elif mode == '!=':
            res = torch.ne(self.data, value)
        elif mode == '>':
            res = torch.gt(self.data, value)
        elif mode == '>=':
            res = torch.ge(self.data, value)
        if mode == '<':
            res = torch.lt(self.data, value)
        elif mode == '<=':
            res = torch.le(self.data, value)
        if self.contains_null():
            fill = mode == '!='
            res = torch.masked_fill(res, self.isnull, fill)
        return res

    def eq(self, value):
        return self.compare(value, '=')

    def ne(self, value):
        return self.compare(value, '!=')

    def gt(self, value):
        return self.compare(value, '>')

    def ge(self, value):
        return self.compare(value, '>=')

    def lt(self, value):
        return self.compare(value, '<')

    def le(self, value):
        return self.compare(value, '<=')

    def between(self, lower_bound, upper_bound):
        return torch.logical_and(self.data >= lower_bound, self.data <= upper_bound)

    def __add__(self, other):
        return self.add(other)

    def __radd__(self, other):
        return self.add(other)

    def __sub__(self, other):
        return self.sub(other)

    def __rsub__(self, other):
        return self.subtracted_by(other)

    def __mul__(self, other):
        return self.mul(other)

    def __rmul__(self, other):
        return self.mul(other)

    def __truediv__(self, other):
        return self.div(other)

    def __rtruediv__(self, other):
        pass

    def apply_index(self, index):
        # print(self.data.shape,index.shape)
        # Packed physical tensors deliberately expose decode/decode_slice
        # instead of emulating every torch indexing mode. Generic operators
        # reach this method when no packed-aware implementation is selected,
        # so materialize here as the exact compatibility fallback.
        new_data = self.get_data()[index]
        if self.contains_null():
            isnull = self.isnull[index]
        else:
            isnull = None
        return new_column_like(self, new_data, dtype=self.dtype, isnull=isnull)


    def apply_mask(self, mask):
        # print(self.data.shape,mask_or_idx.shape)
        new_data = torch.masked_select(self.get_data(), mask)
        if self.contains_null():
            isnull = self.isnull[mask]
        else:
            isnull = None
        return new_column_like(self, new_data, dtype=self.dtype, isnull=isnull)

    def __check_null_during_numerical_calculation(self, another):
        if isinstance(another, Column):
            if self.contains_null():
                if another.contains_null():
                    isnull_tensor = torch.logical_or(self.isnull, another.isnull)
                else:
                    isnull_tensor = self.isnull
            else:
                if another.contains_null():
                    isnull_tensor = another.isnull
                else:
                    isnull_tensor = None
            return isnull_tensor
        else:
            return self.isnull

    def add(self, other):
        if isinstance(other, Column):
            other = other.get_data()
        res = self.data + other
        isnull = self.__check_null_during_numerical_calculation(other)
        return new_column_like(self, data=res, isnull=isnull)

    def sub(self, other):
        if isinstance(other, Column):
            other = other.get_data()
        res = self.data - other
        isnull = self.__check_null_during_numerical_calculation(other)
        return new_column_like(self, data=res, isnull=isnull)

    def subtracted_by(self, other):
        if isinstance(other, Column):
            other = other.get_data()
        res = other - self.data
        isnull = self.__check_null_during_numerical_calculation(other)
        return new_column_like(self, data=res, isnull=isnull)

    def mul(self, other):
        if isinstance(other, Column):
            other = other.get_data()
        res = self.data * other
        isnull = self.__check_null_during_numerical_calculation(other)
        return new_column_like(self, data=res, isnull=isnull)

    def div(self, other):
        if isinstance(other, Column):
            other = other.get_data()
        res = self.data / other
        isnull = self.__check_null_during_numerical_calculation(other)
        return new_column_like(self, data=res, isnull=isnull)

    def mod(self, other):
        res = torch.remainder(self.data, other)
        isnull = self.__check_null_during_numerical_calculation(other)
        return new_column_like(self, data=res, isnull=isnull)

    def top_n(self, n, order=None):
        if order is None:
            return self.data[order[:n]]
        return self.data[:n]

    def split(self, split: list):
        # print(split)
        split_data_list = torch.split(self.data, split)
        res = [new_column_like(self, data) for data in split_data_list]
        return res

    def get_year(self):
        if self.dtype != DataType.date:
            raise Exception('invalid func: year')
        res = torch.div(self.data, 10000, rounding_mode='floor')
        min, max = self.raw_min_max
        raw_min_max = (min % 10000, max % 10000)
        new_col = new_column_like(self, data=res, dtype=self.dtype)
        new_col.raw_min_max = raw_min_max
        return new_col

    def clone(self):
        return new_column_like(self, data=self.data)

    def min(self):
        return torch.min(self.data)

    def max(self):
        return torch.max(self.data)

    def avg(self):
        return torch.sum(self.data) / self.get_length()

    def sum(self):
        return torch.sum(self.data)

    def count(self, var):
        #var就是占位符，无意义
        return self.data.shape[0]

    def sum_avg(self):
        sum_res = torch.sum(self.data)
        avg_res = sum_res / self.get_length()
        return sum_res, avg_res

    def pin_memory(self):
        if self.device == 'cpu':
            if isinstance(self.data, torch.Tensor):
                if not self.data.is_pinned():
                    self.data = self.data.pin_memory()
            else:
                pin = getattr(self.data, "pin_memory", None)
                if pin is not None:
                    self.data = pin()
            if self.isnull is not None and not self.isnull.is_pinned():
                self.isnull = self.isnull.pin_memory()
        return self

    def to_device(self, device, non_blocking=False):
        data = self.data.to(device, non_blocking=non_blocking)

        isnull = self.isnull
        if isnull is not None:
            isnull = isnull.to(device, non_blocking=non_blocking)

        return new_column_like(self, data=data, device=device, isnull=isnull)


    @staticmethod
    def merge(col_list):
        demo_col = col_list[0]
        merged_data = torch.cat([col.data for col in col_list], dim=0)
        is_null = merge_isnull(col_list)
        # process null
        return new_column_like(demo_col, data=merged_data, isnull=is_null)

    def isin(self, pattern):
        mask = torch.isin(self.data, torch.tensor(pattern, device=self.device, dtype=self.data.dtype))
        if self.contains_null():
            mask = torch.masked_fill(mask, self.isnull, False)
        return mask


class ObjectMarkerColumn(Column):
    """Lightweight marker for JSON object values at mixed parent paths."""

    def __init__(self, data=None, dtype=None, device='cpu', isnull: torch.Tensor = None, raw_min_max=None):
        if data is None:
            data = torch.empty(0, dtype=torch.int8, device=device)
        if dtype is None:
            dtype = DataType.object
        super().__init__(data=data, dtype=dtype, device=device, isnull=isnull, raw_min_max=raw_min_max or [0, 0])

    @classmethod
    def full(cls, length: int, device='cpu'):
        return cls(
            data=torch.zeros(length, dtype=torch.int8, device=device),
            dtype=DataType.object,
            device=device,
            isnull=None,
            raw_min_max=[0, 0],
        )

    def eq(self, value):
        return torch.zeros(self.get_length(), dtype=torch.bool, device=self.device)

    def ne(self, value):
        return torch.ones(self.get_length(), dtype=torch.bool, device=self.device)


class CharColumn(AbstractColumn):
    """
    Specialized column implementation for string data.
    
    This class extends AbstractColumn to handle string data types
    using TensorString for efficient string operations. It supports both
    fixed-length and variable-length string data, as well as optimizations for enumeration types.
    
    Attributes:
        data (TensorString): String data stored as tensor
        dtype (DataType): Data type (character or string)
        device (str): Device where data is stored
        isnull (torch.Tensor): Null value mask, used to mark the null values in the column.
             isnull = None means no null values in the column.
        enum (bool): Whether this is an enumeration column
        buffer (torch.Tensor): buffer of un-applied selection index
        raw_index (torch.Tensor): Raw indices for string data compared with the original table
        encode (torch.Tensor): Dictionary encode of the string data,
             used to accelerate string sort and grouping.
    
    For enum type char_columns, `_display_values` stores the dictionary and
            `encode` is the dictionary encoding of each element in the column.
            the `self.raw_index` and `buffer` is always `None` because we do not need to do 
            late-materialization for enum-type columns.
            
    For normal char_columns, `TensorString` is the canonical string payload and
            `_string_accessor` is the CPU random-access reader for persisted GDS strings.
            + `buffer` serves as the later-materialize buffer that temporally record the index or mask 
                that need to be applied on the tcr_string. This is because materializing tcr_string in
                selection is very expensive thus we only do this when necessary;
            + 'raw_index' indicates the original string index of each string in `tcr_string` ;
                + raw_index is default None, means the default index 0,1,2.....n;
                + we modify raw_index only when we materialize the tcr_string using current buffer. 
                    in such circumstance, we let `raw_index = buffer` and clear buffer ('buffer = None') 
                + thus `raw_index[buffer]` indicates the original string index of each 
                    row in current column if buffer and raw_index is not None.
                     (see self.get_result_cpu_strings() for details)
                
                
            + 'encode' records the dictionary encode to accelerate string sort.
"""

    def __init__(self, dtype, data: TensorString, device=None, isnull: torch.Tensor = None,
                 enum=False, raw_min_max=None, buffer=None, raw_index=None, encode=None,
                 display_values=None, string_accessor=None, packed_encode=None):
        """
        Initialize a character/string column.
        
        Args:
            dtype (DataType): Data type (character or string)
            data (TensorString): String data tensor
            device (str): Device for storage
            isnull (torch.Tensor): Null value mask
            enum (bool): Whether this is an enumeration column
            raw_min_max (tuple): Min/max values for optimization
            buffer (torch.Tensor): Buffer for string operations
            raw_index (torch.Tensor): Raw indices for string data
            encode (torch.Tensor): Encoded string data
        
        
        """
        AbstractColumn.__init__(self, data, dtype, device, isnull, raw_min_max)
        self.buffer = buffer
        self.enum = enum
        self.raw_index = raw_index
        self.encode = encode
        self.packed_encode = packed_encode
        self._value_to_code = None
        self._display_values = display_values
        self._string_accessor = string_accessor

    def get_memory_occupation(self):
        total_memory_occupation = 0 if self.data is None else self.data.memory_occupation()
        total_memory_occupation += get_tensor_occupation(self.isnull)
        total_memory_occupation += get_tensor_occupation(self.buffer)
        total_memory_occupation += get_tensor_occupation(self.raw_index)
        total_memory_occupation += get_tensor_occupation(self.encode)
        total_memory_occupation += get_tensor_occupation(self.packed_encode)
        return total_memory_occupation

    def pin_memory(self):
        if self.data is not None:
            self.data.pin_memory()
        if self.encode is not None and self.encode.device == 'cpu' and not self.encode.is_pinned():
            self.encode = self.encode.pin_memory()
        if self.buffer is not None and self.buffer.device == 'cpu' and not self.buffer.is_pinned():
            self.buffer = self.buffer.pin_memory()
        if self.raw_index is not None and self.raw_index.device == 'cpu' and not self.raw_index.is_pinned():
            self.raw_index = self.raw_index.pin_memory()
        if self.packed_encode is not None:
            pin = getattr(self.packed_encode, "pin_memory", None)
            if pin is not None:
                self.packed_encode = pin()
        if self.isnull is not None and self.isnull.device == 'cpu' and not self.isnull.is_pinned():
            self.isnull = self.isnull.pin_memory()
        return self

    def drop_buffer_and_tcr_string_(self):
        if not self.enum:
            if self.buffer is not None:
                self.raw_index = self._current_raw_index_tensor()
            self.data = None
            self.buffer = None
        return self

    def get_data(self):
        if self.encode is None and self.packed_encode is not None:
            self.encode = self.packed_encode.decode()
        if self.encode is None and not self.enum:
            self._compute_lazy_encode()
        return self.encode

    def get_data_for_groupby(self):
        """Return eager dictionary codes for grouping-compatible callers."""
        return self.get_data()

    def get_physical_codes_for_groupby(self):
        """Return packed codes when the consumer supports them."""
        return self.packed_encode or self.get_data_for_groupby()

    def select_dictionary_codes(self, codes: torch.Tensor):
        """Build a lazy enum result from selected dictionary codes only."""
        if not self.enum:
            raise TypeError("dictionary-code selection requires an enum column")
        if not isinstance(codes, torch.Tensor) or codes.dim() != 1:
            raise TypeError("dictionary codes must be a one-dimensional tensor")
        return new_char_column_like(
            self,
            isnull=None,
            buffer=None,
            raw_index=None,
            encode=codes.to(device=self.device, dtype=torch.int64),
            packed_encode=None,
        )

    def _compute_lazy_encode(self):
        from src.storage.columns.tensor_string import compute_str_encode
        import pandas as pd
        values = self.get_result_cpu_strings()
        codes, categories = compute_str_encode(pd.Series(values))
        self.encode = torch.tensor(codes, device=self.device, dtype=torch.int32)
        unique_value_num = int(categories.shape[0])
        self.raw_min_max = [0, unique_value_num - 1]
        return self.encode

    def _require_string_data(self, operation: str):
        if self.data is None:
            raise RuntimeError(f"CharColumn string payload not loaded for operation '{operation}'")

    def _enum_value_to_code_map(self):
        if not self.enum:
            return None
        if not getattr(config, 'enum_sidecar_enabled', False):
            self._value_to_code = None
        if self._value_to_code is None and self._display_values is not None:
            self._value_to_code = {str(v): i for i, v in enumerate(self._display_values)}
        if self._value_to_code is None:
            if self.data is not None:
                values = self.data.get_pd_string().values
            elif self._string_accessor is not None:
                count = int(self._string_accessor.meta.get('count', 0) or 0)
                values = self._string_accessor.take(range(count)).reshape(-1)
            else:
                return None
            self._value_to_code = {v: i for i, v in enumerate(values)}
        return self._value_to_code

    def _enum_lookup_code(self, value):
        if self._value_to_code is not None or self._display_values is not None:
            value_to_code = self._enum_value_to_code_map()
            return None if value_to_code is None else value_to_code.get(value)
        if self._string_accessor is not None:
            return self._string_accessor.find_sorted(value)
        value_to_code = self._enum_value_to_code_map()
        return None if value_to_code is None else value_to_code.get(value)

    def _current_raw_index_tensor(self, indices=None):
        """
        Return original string row ids for current logical rows.

        For non-enum strings, `buffer` maps current logical rows to the current
        string payload, while `raw_index` maps that payload to the canonical
        original string rows. Composing them here keeps lazy materialization and
        final decoding consistent after repeated filtering/indexing.
        """
        if self.enum:
            return None

        device = self.device
        if self.buffer is not None:
            logical_to_payload = self.buffer
        elif self.raw_index is not None:
            logical_to_payload = torch.arange(self.raw_index.numel(), device=self.raw_index.device, dtype=torch.long)
        elif self.encode is not None:
            logical_to_payload = torch.arange(self.encode.numel(), device=self.encode.device, dtype=torch.long)
        elif self.data is not None:
            logical_to_payload = torch.arange(self.data.str_num, device=device, dtype=torch.long)
        elif self.isnull is not None:
            logical_to_payload = torch.arange(self.isnull.numel(), device=self.isnull.device, dtype=torch.long)
        else:
            logical_to_payload = torch.empty(0, device=device, dtype=torch.long)

        if indices is not None:
            if not isinstance(indices, torch.Tensor):
                indices = torch.as_tensor(indices, device=logical_to_payload.device, dtype=torch.long)
            else:
                indices = indices.to(device=logical_to_payload.device, dtype=torch.long)
            logical_to_payload = logical_to_payload.index_select(0, indices)

        logical_to_payload = logical_to_payload.to(dtype=torch.long)
        if self.raw_index is not None:
            raw_index = self.raw_index.to(device=logical_to_payload.device, dtype=torch.long)
            return raw_index.index_select(0, logical_to_payload)
        return logical_to_payload

    def _current_payload_index_tensor(self, indices=None):
        """Return row ids into the currently loaded TensorString payload."""
        if self.buffer is not None:
            payload_index = self.buffer
        elif self.data is not None:
            payload_index = torch.arange(self.data.str_num, device=self.device, dtype=torch.long)
        elif self.encode is not None:
            payload_index = torch.arange(self.encode.numel(), device=self.encode.device, dtype=torch.long)
        elif self.raw_index is not None:
            payload_index = torch.arange(self.raw_index.numel(), device=self.raw_index.device, dtype=torch.long)
        elif self.isnull is not None:
            payload_index = torch.arange(self.isnull.numel(), device=self.isnull.device, dtype=torch.long)
        else:
            payload_index = torch.empty(0, device=self.device, dtype=torch.long)

        if indices is not None:
            if not isinstance(indices, torch.Tensor):
                indices = torch.as_tensor(indices, device=payload_index.device, dtype=torch.long)
            else:
                indices = indices.to(device=payload_index.device, dtype=torch.long)
            payload_index = payload_index.index_select(0, indices)
        return payload_index.to(dtype=torch.long)

    def get_result_cpu_strings(self) -> numpy.ndarray:
        if self.enum and self.encode is not None and self._display_values is not None:
            values = numpy.asarray(self._display_values, dtype=object)
            return values[self.encode.cpu().numpy()]

        if self.enum and self.encode is not None and self._string_accessor is not None:
            return self._string_accessor.take(self.encode.cpu().numpy())

        if not self.enum and self._string_accessor is not None:
            return self._string_accessor.take(self._current_raw_index_tensor().cpu().numpy())

        self._require_string_data('get_result_cpu_strings')
        values = self.data.get_pd_string().values
        if self.enum:
            return values[self.encode.cpu().numpy()]
        return values[self._current_payload_index_tensor().cpu().numpy()]

    def get_result_cpu_strings_at_indices(self, indices) -> numpy.ndarray:
        if isinstance(indices, torch.Tensor):
            idx_tensor = indices
            idx_np = indices.cpu().numpy()
        else:
            idx_np = numpy.asarray(indices, dtype=numpy.int64)
            idx_tensor = torch.as_tensor(idx_np, device=self.device, dtype=torch.long)

        if self.enum and self.encode is not None and self._display_values is not None:
            values = numpy.asarray(self._display_values, dtype=object)
            return values[self.encode[idx_tensor].cpu().numpy()]

        if self.enum and self.encode is not None and self._string_accessor is not None:
            return self._string_accessor.take(self.encode[idx_tensor].cpu().numpy())

        if not self.enum and self._string_accessor is not None:
            return self._string_accessor.take(self._current_raw_index_tensor(idx_tensor).cpu().numpy())

        self._require_string_data('get_result_cpu_strings_at_indices')
        values = self.data.get_pd_string().values
        if self.enum:
            return values[self.encode[idx_tensor].cpu().numpy()]
        return values[self._current_payload_index_tensor(idx_tensor).cpu().numpy()]

    def get_length(self):
        if self.buffer is None:
            if self.encode is not None:
                return self.encode.numel()
            if self.packed_encode is not None:
                return self.packed_encode.numel()
            if self.data is not None:
                return self.data.str_num
            if self.raw_index is not None:
                return self.raw_index.numel()
            if self.isnull is not None:
                return self.isnull.numel()
            return 0
        else:
            return self.buffer.numel()

    def reorder(self, order):
        return self.apply_index(index=order)



    def append_null_elements_on_the_tail(self, null_num):
        isnull = self._append_null_to_isnull(null_num)
        buffer = self.buffer
        raw_index = self.raw_index
        encode = self.encode
        if encode is None and self.packed_encode is not None:
            encode = self.packed_encode.decode()
        if buffer is not None:
            buffer = append_zeros_to_the_tail(buffer, null_num)
        if encode is not None:
            encode = append_zeros_to_the_tail(encode, null_num)
        if self.raw_index is not None:
            raw_index = append_zeros_to_the_tail(raw_index,null_num)
        return new_char_column_like(
            self,
            isnull=isnull,
            buffer=buffer,
            encode=encode,
            raw_index=raw_index,
            packed_encode=None,
        )

    def substring(self, start:int, length:int):
        self._require_string_data('substring')
        new_tcr_string, encode = self.data.get_substring_and_recompute_encode(start, length)
        if self.enum:
            encode = encode[self.encode]
        else:
            if self.buffer is not None:
                encode = encode[self.buffer]
        return CharColumn(dtype=self.dtype, enum=True, data=new_tcr_string,
                          device=self.device, isnull=self.isnull, encode=encode,
                          raw_min_max=[0, new_tcr_string.str_num - 1])

    def __process_buffer_and_null(self, res: torch.Tensor, fill = False) -> torch.Tensor:
        if self.enum:
            res = res[self.encode.to(dtype=torch.long)]
        else: # not enum
            if self.buffer is not None:
                res = res[self.buffer]
        if self.contains_null():
            res = torch.masked_fill(res, self.isnull, fill)
        return res

    def eq(self, value):
        if self.enum and self.packed_encode is not None:
            code = self._enum_lookup_code(value)
            res = (
                torch.zeros(
                    self.get_length(), dtype=torch.bool, device=self.device
                )
                if code is None
                else self.packed_encode.equals_slice(
                    0, self.get_length(), code
                )
            )
            if self.contains_null():
                res = torch.masked_fill(res, self.isnull, False)
            return res
        if self.enum and self.encode is not None:
            code = self._enum_lookup_code(value)
            res = torch.zeros(self.get_length(), dtype=torch.bool, device=self.device) if code is None else (self.encode == code)
            if self.contains_null():
                res = torch.masked_fill(res, self.isnull, False)
            return res
        self._require_string_data('eq')
        tmp = self.data.eq(value)
        return self.__process_buffer_and_null(tmp)

    def equals_literal_at_indices(self, indices, value):
        """Compare selected logical rows without evaluating the whole column."""
        if not isinstance(indices, torch.Tensor):
            indices = torch.as_tensor(indices, device=self.device, dtype=torch.long)
        else:
            indices = indices.to(device=self.device, dtype=torch.long)
        if indices.numel() == 0:
            return torch.empty(0, dtype=torch.bool, device=self.device)

        if self.enum:
            code = self._enum_lookup_code(value)
            if code is None:
                result = torch.zeros(
                    indices.numel(), dtype=torch.bool, device=self.device
                )
            else:
                codes = self.get_physical_codes_for_groupby()
                decoder = getattr(codes, "decode_slice", None)
                if decoder is not None:
                    source_start = int(indices.min().item())
                    source_end = int(indices.max().item()) + 1
                    selected_codes = decoder(source_start, source_end).index_select(
                        0, indices - source_start
                    )
                else:
                    selected_codes = codes.index_select(0, indices)
                result = selected_codes == code
        else:
            self._require_string_data('equals_literal_at_indices')
            payload_indices = self._current_payload_index_tensor(indices)
            result = self.data.eq_at_indices(value, payload_indices)

        if self.contains_null():
            result &= ~self.isnull.index_select(0, indices)
        return result

    def ne(self, value):
        if self.enum and self.packed_encode is not None:
            code = self._enum_lookup_code(value)
            res = (
                torch.ones(
                    self.get_length(), dtype=torch.bool, device=self.device
                )
                if code is None
                else ~self.packed_encode.equals_slice(
                    0, self.get_length(), code
                )
            )
            if self.contains_null():
                res = torch.masked_fill(res, self.isnull, True)
            return res
        if self.enum and self.encode is not None:
            code = self._enum_lookup_code(value)
            res = torch.ones(self.get_length(), dtype=torch.bool, device=self.device) if code is None else (self.encode != code)
            if self.contains_null():
                res = torch.masked_fill(res, self.isnull, True)
            return res
        self._require_string_data('ne')
        tmp = self.data.ne(value)
        return self.__process_buffer_and_null(tmp, fill=True)

    def gt(self, value):
        raise Exception('unimplemented Method')

    def ge(self, value):
        raise Exception('unimplemented Method')

    def lt(self, value):
        raise Exception('unimplemented Method')

    def le(self, value):
        raise Exception('unimplemented Method')

    def between(self, lower_bound, upper_bound):
        raise Exception('unimplemented Method')

    def isin(self, patterns):
        if self.enum and self.packed_encode is not None:
            codes = [
                code
                for code in (self._enum_lookup_code(p) for p in patterns)
                if code is not None
            ]
            res = torch.zeros(
                self.get_length(), dtype=torch.bool, device=self.device
            )
            for code in codes:
                res |= self.packed_encode.equals_slice(
                    0, self.get_length(), code
                )
            if self.contains_null():
                res = torch.masked_fill(res, self.isnull, False)
            return res
        if self.enum and self.encode is not None:
            codes = [code for code in (self._enum_lookup_code(p) for p in patterns) if code is not None]
            if len(codes) == 0:
                res = torch.zeros(self.get_length(), dtype=torch.bool, device=self.device)
            else:
                res = torch.isin(self.encode, torch.tensor(codes, device=self.device, dtype=self.encode.dtype))
            if self.contains_null():
                res = torch.masked_fill(res, self.isnull, False)
            return res
        self._require_string_data('isin')
        tmp = self.data.isin(patterns)
        return self.__process_buffer_and_null(tmp)

    def suffix(self, pattern):
        self._require_string_data('suffix')
        tmp = self.data.suffix(pattern)
        return self.__process_buffer_and_null(tmp)

    def prefix(self, pattern):
        self._require_string_data('prefix')
        tmp = self.data.prefix(pattern)
        return self.__process_buffer_and_null(tmp)

    def like(self, pattern):
        self._require_string_data('like')
        # TODO:  when to apply buffer, and if we materialize lazily,
        #   is there any chance to use buffer to reduce the computation amount,
        #   for example if the buffer indicate only n% of rows are still valid...
        tmp = self.data.like(pattern)
        return self.__process_buffer_and_null(tmp)

    def apply_index(self, index: torch.Tensor) :
        source_encode = self.encode
        if source_encode is None and self.packed_encode is not None:
            source_encode = self.packed_encode.decode()
        isnull = None if self.isnull is None else self.isnull[index]
        encode = None if source_encode is None else source_encode[index]
        if not self.enum:
            buffer = index if self.buffer is None else self.buffer[index]
        else:
            buffer = None
        return new_char_column_like(
            self,
            isnull=isnull,
            buffer=buffer,
            encode=encode,
            packed_encode=None,
        )


    def apply_index_with_null(self, index, null_num):
        source_encode = self.encode
        if source_encode is None and self.packed_encode is not None:
            source_encode = self.packed_encode.decode()
        encode = None if source_encode is None else source_encode[index]
        if not self.enum:
            buffer = index if self.buffer is None else self.buffer[index]
        else:
            buffer =  None
        isnull = torch.zeros((index.numel(),), dtype=torch.bool, device=index.device) \
            if self.isnull is None else self.isnull[index]
        if null_num > 0:
            isnull[-null_num:] = True
        return new_char_column_like(
            self,
            isnull=isnull,
            buffer=buffer,
            encode=encode,
            packed_encode=None,
        )

    def apply_mask(self, mask):
        source_encode = self.encode
        if source_encode is None and self.packed_encode is not None:
            source_encode = self.packed_encode.decode()
        isnull = None if self.isnull is None else self.isnull[mask]
        encode = None if source_encode is None else source_encode[mask]
        if not self.enum:
            idx = mask2index(mask)
            buffer = idx if self.buffer is None else self.buffer[mask]
        else:
            buffer = None

        return new_char_column_like(
            self,
            buffer=buffer,
            encode=encode,
            isnull=isnull,
            packed_encode=None,
        )

    def add(self, other):
        raise Exception('unimplemented Method')

    def sub(self, other):
        raise Exception('unimplemented Method')

    def subtracted_by(self, other):
        raise Exception('unimplemented Method')

    def mul(self, other):
        raise Exception('unimplemented Method')

    def div(self, other):
        raise Exception('unimplemented Method')

    def mod(self, other):
        raise Exception('unimplemented Method')

    def top_n(self, n, order=None):
        pass

    def split(self, split: list, drop_buffer_and_tcr_string = False):
        current_raw_index = None
        if not self.enum and self.raw_index is not None and self.buffer is not None:
            current_raw_index = self._current_raw_index_tensor()

        if self.buffer is not None and not drop_buffer_and_tcr_string and current_raw_index is None:
            split_buffer_list = torch.split(self.buffer, split)
        else: split_buffer_list = [None] * len(split)
        if self.contains_null():
            split_isnull_list = torch.split(self.isnull, split)
        else:
            split_isnull_list = [None] * len(split)
        source_encode = self.encode
        if source_encode is None and self.packed_encode is not None:
            source_encode = self.packed_encode.decode()
        if source_encode is not None:
            split_encode_list = torch.split(source_encode, split)
        else:
            split_encode_list = [None] * len(split)
        if current_raw_index is not None:
            split_raw_index_list = torch.split(current_raw_index, split)
        elif self.raw_index is not None:
            split_raw_index_list = torch.split(self.raw_index, split)
        else:
            split_raw_index_list = [None] * len(split)
        res = [CharColumn(dtype=self.dtype, data=None if (self.data is None or drop_buffer_and_tcr_string)
                                        else self.data.clone(),
                           device=self.device, isnull=isnull,
                           enum=self.enum, raw_min_max=self.raw_min_max, buffer=buffer, encode=encode,
                           raw_index=raw_index, display_values=self._display_values,
                           string_accessor=self._string_accessor)
               for buffer, isnull, encode, raw_index
               in zip(split_buffer_list, split_isnull_list, split_encode_list, split_raw_index_list)]
        for c in res:
            c._value_to_code = self._value_to_code
        return res

    def clone(self):
        return new_char_column_like(self)

    def to_device(self, device, non_blocking=False):
        isnull = self.isnull
        if self.contains_null():
            isnull = isnull.to(device, non_blocking=non_blocking)
        buffer = self.buffer
        if self.buffer is not None:
            buffer = buffer.to(device, non_blocking=non_blocking)
        encode = self.encode
        if encode is not None:
            encode = self.encode.to(device, non_blocking=non_blocking)
        packed_encode = self.packed_encode
        if packed_encode is not None:
            packed_encode = packed_encode.to(
                device, non_blocking=non_blocking
            )
        raw_index = None
        if self.raw_index is not None:
            raw_index = self.raw_index.to(device, non_blocking=non_blocking)
        data = None if self.data is None else self.data.to_device(device, non_blocking=non_blocking)
        return new_char_column_like(self, tcr_string=data, isnull=isnull, buffer=buffer, encode=encode,
                                    raw_index=raw_index, packed_encode=packed_encode,
                                    device=device)

    def materialize(self):
        '''only materialize non-enum type string'''
        if not self.enum  and self.buffer is not None:
            raw_index = self._current_raw_index_tensor()
            from src.storage.columns.tensor_string import init_TCR_String
            import pandas as pd
            tcr_string = init_TCR_String(pd.Series(self.get_result_cpu_strings()), self.device)
            return new_char_column_like(self, tcr_string=tcr_string, isnull=self.isnull,
                                        buffer=None, raw_index=raw_index)
        return self




    @staticmethod
    def merge(col_list):
        if not col_list:
            raise ValueError('Cannot merge an empty CharColumn list')
        first = col_list[0]
        if any(type(col) is not CharColumn for col in col_list):
            raise TypeError('CharColumn.merge requires CharColumn inputs')
        if any(col.device != first.device or col.enum != first.enum for col in col_list):
            raise ValueError('CharColumn.merge requires matching devices and encodings')
        isnull = merge_isnull(col_list)
        if first.enum:
            dictionaries = []
            union = []
            union_index = {}
            for col in col_list:
                values = col._display_values
                if values is None and col._string_accessor is not None:
                    count = int(col._string_accessor.meta.get('count', 0) or 0)
                    values = col._string_accessor.take(
                        numpy.arange(count, dtype=numpy.int64))
                values = [] if values is None else list(values)
                if not values:
                    raise ValueError('Cannot merge enum strings without dictionaries')
                dictionaries.append(values)
                for value in values:
                    if value not in union_index:
                        union_index[value] = len(union)
                        union.append(value)
            remapped = []
            for col, values in zip(col_list, dictionaries):
                codes = col.encode
                if codes is None and col.packed_encode is not None:
                    codes = col.packed_encode.decode()
                if codes is None:
                    raise ValueError('Cannot merge enum strings without row codes')
                lookup = torch.tensor(
                    [union_index[value] for value in values],
                    dtype=torch.long, device=col.device)
                remapped.append(lookup[codes.to(torch.long)])
            encode = torch.cat(remapped)
            return CharColumn(
                dtype=first.dtype, data=None, device=first.device,
                isnull=isnull, enum=True, encode=encode,
                display_values=union,
                raw_min_max=[0, max(0, len(union) - 1)],
            )

        import pandas as pd
        from src.storage.columns.tensor_string import init_TCR_String

        values = numpy.concatenate([
            numpy.asarray(col.get_result_cpu_strings(), dtype=object)
            for col in col_list
        ])
        merged_data = init_TCR_String(pd.Series(values), first.device)
        return CharColumn(
            dtype=first.dtype, data=merged_data, device=first.device,
            isnull=isnull, enum=False, raw_min_max=first.raw_min_max,
        )


def new_char_column_like(char_column: CharColumn, tcr_string: TensorString = _UNSET, device=None,
                         isnull: torch.Tensor = _UNSET, enum=None, buffer=_UNSET,
                         raw_index=_UNSET, encode=_UNSET, packed_encode=_UNSET):
    col = CharColumn(dtype=char_column.dtype,
                     data=tcr_string if tcr_string is not _UNSET else char_column.data,
                     device=device if device is not None else char_column.device,
                     isnull=isnull if isnull is not _UNSET else char_column.isnull,
                     enum=enum if enum is not None else char_column.enum,
                     raw_min_max=char_column.raw_min_max,
                     buffer=buffer if buffer is not _UNSET else char_column.buffer,
                     encode=encode if encode is not _UNSET else char_column.encode,
                     raw_index=raw_index if raw_index is not _UNSET else char_column.raw_index,
                     display_values=getattr(char_column, '_display_values', None),
                     string_accessor=getattr(char_column, '_string_accessor', None),
                     packed_encode=(
                         packed_encode
                         if packed_encode is not _UNSET
                         else char_column.packed_encode
                     ),
                     )
    col._value_to_code = getattr(char_column, '_value_to_code', None)
    return col


def new_column_like(column: Column, data: torch.Tensor, dtype=None, isnull=None, device=None):
    """
    Create a new column with the same type as the given column.
    
    Args:
        column (Column): Reference column to copy type from
        data (torch.Tensor): New data tensor
        dtype (DataType): Data type (uses column's dtype if None)
        isnull (torch.Tensor): Null mask (uses column's isnull if None)
        device (str): Device (uses column's device if None)
        
    Returns:
        Column: New column instance with same type as input column
    """
    return column.__class__(data,
                            dtype if dtype is not None else column.dtype,
                            column.device if device is None else device,
                            column.isnull if isnull is None else isnull,
                            raw_min_max=column.raw_min_max)


def calculate_case(mask, then_res, else_res):
    """
    Calculate CASE expression result based on condition mask.
    
    Args:
        mask (torch.Tensor): Boolean condition mask
        then_res: Result when condition is True
        else_res: Result when condition is False
        
    Returns:
        torch.Tensor: Result tensor with conditional values
    """
    device = mask.device

    if isinstance(then_res, Column):
        if then_res.dtype in ['varchar', 'char']:
            raise Exception('unsupported case')
        then_data = then_res.data
    else:
        then_data = then_res
    if isinstance(else_res, Column):
        if else_res.dtype in ['varchar', 'char']:
            raise Exception('unsupported case')
        else_data = else_res.data.clone().detach()
    else:
        # Explanation
        else_data = else_res
        dtype = None
        if isinstance(then_data, float):
            dtype = torch.float32
        elif isinstance(then_data, torch.Tensor) and then_data.dtype in [torch.float32, torch.float64, torch.int64]:
            dtype = then_data.dtype
        else_data = torch.full([mask.shape[0]], else_data, dtype=dtype, device=device)

    if isinstance(then_data, torch.Tensor):
        if then_data.dtype != else_data.dtype:
            then_data, else_data = modify_dtype(else_data, else_data)
        else_data[mask] = then_data[mask]
        res = else_data
    else:
        res = torch.masked_fill(else_data, mask, then_data)

    if res.dtype in [torch.float32, torch.float64]:
        dtype = DataType.float
    else:
        dtype = DataType.int
    return Column(dtype=dtype, data=res, device=device)


def modify_dtype(one, another):
    priority = {torch.float64: 0, torch.float32: 1, torch.int64: 2, torch.int32: 3}
    one_priority = priority[one.dtype]
    another_priority = priority[another.dtype]
    if one_priority < another_priority:
        another = another.type_as(one)
    else:
        one = one.type_as(another)
    return one, another
