"""
Column Data Storage and Operations

This module provides comprehensive column data storage and manipulation capabilities
for the TQEx system. It includes abstract base classes for columns, concrete
implementations for different data types, and specialized handling for character
data and string operations.

The module supports various operations including filtering, sorting, indexing,
and data type conversions, optimized for both CPU and GPU execution.
"""

import time
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
import torch
from src.native import libtorch_backend
from src.storage.datatype import DataType
from src.storage.tensor_string import TensorString, VarChar_String, tcr_string_encode
from src.storage.util import mask2index, merge_buffer, append_ones_to_the_tail, append_zeros_to_the_tail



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
        return tensor.element_size() * tensor.numel()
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

    def __append_null_to_isNull(self, null_num, isnull = None):
        if isnull is None:
            isnull = self.isnull
        if isnull is None:
            isnull = torch.zeros(self.get_length() + null_num, dtype=torch.bool, device=self.device)
            isnull[-null_num:] = True
        else:
            isnull = append_ones_to_the_tail(isnull, null_num)
        return isnull

    def cast(self, new_type):
        pass

    @abstractmethod
    def to_device(self, device, non_blocking=False):
        pass

    @staticmethod
    def merge(col_list):
        pass





class Column(AbstractColumn):
    """
    Concrete implementation of AbstractColumn for numeric data types including
    INT, DECIMAL, coverted DATE, CHAR(1), etc.
    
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
                 raw_min_max=None):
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
            return self.data

    def get_length(self):
        """
        Get the length of the column.
        
        Returns:
            int: Number of elements in the column
        """
        return self.data.numel()

    def reorder(self, order):
        """
        Reorder the column data according to the given order.
        
        Args:
            order (torch.Tensor): Indices for reordering
            
        Returns:
            Column: New column with reordered data
        """
        data = libtorch_backend.gather_rows(self.data, order)
        isnull = None
        if self.contains_null():
            isnull = libtorch_backend.gather_rows(self.isnull, order)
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
        if isnull is not None:
            isnull[:-null_num] = True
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
        isnull = self.__append_null_to_isNull(null_num)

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
        new_data = libtorch_backend.gather_rows(self.data, index)
        if self.contains_null():
            isnull = libtorch_backend.gather_rows(self.isnull, index)
        else:
            isnull = None
        return new_column_like(self, new_data, dtype=self.dtype, isnull=isnull)


    def apply_mask(self, mask):
        # print(self.data.shape,mask_or_idx.shape)
        new_data = libtorch_backend.filter_values(self.data, mask)
        if self.contains_null():
            isnull = libtorch_backend.filter_values(self.isnull, mask)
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
            index = torch.arange(min(int(n), self.get_length()), dtype=torch.long, device=self.device)
        else:
            index = order[:n]
        return self.apply_index(index)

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

    def to_device(self, device, non_blocking=False):
        data = self.data.to(device, non_blocking=non_blocking)
        return new_column_like(self, data=data, device=device)


    @staticmethod
    def merge(col_list):
        demo_col = col_list[0]
        merged_data = torch.cat([col.data for col in col_list], dim=0)
        is_null = merge_isnull(col_list)
        # process null
        return new_column_like(demo_col, data=merged_data, isnull=is_null)

    def isin(self, pattern):
        start = time.time()
        mask = torch.isin(self.data, torch.tensor(pattern, device=self.device, dtype=self.data.dtype))
        if self.contains_null():
            raise Exception("NULL occurs in function 'ISIN'")
        end = time.time()
        # print('***is_in:', end - start)
        return mask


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
        pd_series (pd.Series): Pandas series for string operations, for result exhibition.
        enum (bool): Whether this is an enumeration column
        buffer (torch.Tensor): buffer of un-applied selection index
        raw_index (torch.Tensor): Raw indices for string data compared with the original table
        encode (torch.Tensor): Dictionary encode of the string data,
             used to accelerate string sort and grouping.
    
    For enum type char_columns, the `self.pd_series` we stored is the unique dictionary of the input column, 
            and the `encode` is the dictionary encoding of each element in the column
            the `self.raw_index` and `buffer` is always `None` because we do not need to do 
            late-materialization for enum-type columns.
            
    For normal char_columns, the `self.pd_series` stores the entire original column in the format of 'pd.Series';
            + `buffer` serves as the later-materialize buffer that temporally record the index or mask 
                that need to be applied on the tcr_string. This is because materializing tcr_string in
                selection is very expensive thus we only do this when necessary;
            + 'raw_index' indicates the index of corresponding string in the 'pd_series' of each string in `tcr_string` ;
                + raw_index is default None, means the default index 0,1,2.....n;
                + we modify raw_index only when we materialize the tcr_string using current buffer. 
                    in such circumstance, we let `raw_index = buffer` and clear buffer ('buffer = None') 
                + thus `raw_index[buffer]` indicates the index of corresponding string in the 'pd_series' of each 
                    row in current column if buffer and raw_index is not None.
                     (see self.get_result_cpu_strings() for details)
                
                
            + 'encode' records the dictionary encode to accelerate string sort.
"""

    def __init__(self, dtype, data: TensorString, pd_series: pd.Series, device, isnull: torch.Tensor = None,
                 enum=False, raw_min_max=None, buffer=None, raw_index=None, encode=None,
                 case_mask: torch.Tensor = None, case_value: str = None, case_value_tensor: torch.Tensor = None):
        """
        Initialize a character/string column.
        
        Args:
            dtype (DataType): Data type (character or string)
            data (TensorString): String data tensor
            pd_series (pd.Series): Pandas series for string operations
            device (str): Device for storage
            isnull (torch.Tensor): Null value mask
            enum (bool): Whether this is an enumeration column
            raw_min_max (tuple): Min/max values for optimization
            buffer (torch.Tensor): Buffer for string operations
            raw_index (torch.Tensor): Raw indices for string data
            encode (torch.Tensor): Encoded string data
        
        
        """
        AbstractColumn.__init__(self, data, dtype, device, isnull, raw_min_max)
        self.pd_series = pd_series
        self.buffer = buffer
        self.enum = enum
        self.raw_index = raw_index
        self.encode = encode
        self.case_mask = case_mask
        self.case_value = case_value
        self.case_value_tensor = case_value_tensor

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.__dict__.setdefault('case_mask', None)
        self.__dict__.setdefault('case_value', None)
        self.__dict__.setdefault('case_value_tensor', None)

    def __case_mask(self):
        return getattr(self, 'case_mask', None)

    def __case_value(self):
        return getattr(self, 'case_value', None)

    def __case_value_tensor(self):
        return getattr(self, 'case_value_tensor', None)

    def get_memory_occupation(self):
        total_memory_occupation = self.data.memory_occupation()
        total_memory_occupation += get_tensor_occupation(self.isnull)
        total_memory_occupation += get_tensor_occupation(self.buffer)
        total_memory_occupation += get_tensor_occupation(self.raw_index)
        total_memory_occupation += get_tensor_occupation(self.encode)
        total_memory_occupation += get_tensor_occupation(self.__case_mask())
        total_memory_occupation += get_tensor_occupation(self.__case_value_tensor())
        return total_memory_occupation

    def drop_buffer_and_tcr_string_(self):
        if not self.enum:
            self.data = None
            self.buffer = None
        return self

    def get_data(self):
        return self.encode

    def __safe_encode_for_tcr_lookup(self):
        case_mask = self.__case_mask()
        if case_mask is None:
            return self.encode
        return torch.where(case_mask, torch.zeros_like(self.encode), self.encode)

    def get_result_cpu_strings(self) -> np.ndarray:
        pd_series = self.pd_series
        if isinstance(pd_series, pd.Index):
            pd_series = pd.Series(pd_series)
        values = None if pd_series is None else pd_series.values
        if self.enum:
            encode = self.__safe_encode_for_tcr_lookup()
            if encode.numel() == 0:
                result = np.array([], dtype=object)
            elif values is not None and int(encode.max()) < values.shape[0]:
                result = values[encode.cpu().numpy()]
            else:
                # Derived/aggregated string columns (e.g. string MIN/MAX,
                # REGEXP_REPLACE domain extraction) have no category series.
                # Compact the referenced rows on the device, then decode only
                # those rows instead of the whole TCR buffer.
                result = self.__materialize_from_tcr(encode)
        else:
            if values is not None:
                if self.raw_index is not None :
                    raw_index = self.raw_index.cpu().numpy()
                    if self.buffer is not None :
                        buffer = self.buffer.cpu().numpy()
                        result = values[raw_index[buffer]]
                    else:
                        result = values[raw_index]
                else:
                    if self.buffer is not None :
                        buffer = self.buffer.cpu().numpy()
                        result = values[buffer]
                    else:
                        result = values
            else:
                # No category series: decode only the buffered rows on the
                # device and translate just those rows to host strings.
                result = self.__materialize_from_tcr(self.buffer)
        case_mask = self.__case_mask()
        if case_mask is not None:
            result = result.copy()
            result[case_mask.cpu().numpy()] = self.__case_value()
        return result

    def __materialize_from_tcr(self, index: torch.Tensor) -> np.ndarray:
        if self.data is None or index is None or index.numel() == 0:
            return np.array([], dtype=object)
        # Guard: only compact when the index really addresses TCR rows; legacy
        # hash-encoded derived columns fall back to full-buffer decoding.
        if int(index.max()) < self.data.str_num:
            compact = self.data.apply_index(index)
            return compact.get_pd_string().values
        return self.data.get_pd_string().values

    def get_length(self):
        if self.enum and self.encode is not None:
            return self.encode.numel()
        if self.buffer is None:
            return self.data.str_num
        else:
            return self.buffer.numel()

    def char_length(self):
        tcr = self.data
        # SQL length() counts Unicode characters, while the TCR stores UTF-8
        # bytes. Loaded columns carry precomputed character counts, so this is a
        # table lookup (characters = bytes - continuation bytes 0b10xxxxxx).
        precomputed = getattr(tcr, "str_char_length", None)
        if precomputed is not None:
            char_len = precomputed.to(torch.int64)
        else:
            # Fallback for derived columns built without precomputed counts.
            byte_len = tcr.str_length.to(torch.int64)
            char_len = byte_len.clone()
            if tcr.str_num > 0:
                total = tcr.char_arr.numel()
                cum = torch.cumsum(byte_len, dim=0)
                offset = torch.arange(total, dtype=torch.int64, device=self.device)
                bucket = torch.bucketize(offset, cum, right=True)
                is_cont = (tcr.char_arr & 0xC0) == 0x80
                ones = torch.ones(total, dtype=torch.int64, device=self.device)
                cont = torch.zeros(tcr.str_num, dtype=torch.int64, device=self.device)
                cont.scatter_add_(0, bucket[is_cont], ones[is_cont])
                char_len = char_len - cont
        length = char_len

        if self.enum:
            length = length[self.__safe_encode_for_tcr_lookup()]
        else:
            if self.buffer is not None:
                length = length[self.buffer]

        if self.contains_null():
            length = length.clone()
            length[self.isnull] = 0
        case_mask = self.__case_mask()
        if case_mask is not None:
            length = torch.masked_fill(length, case_mask, len(self.__case_value()))

        return Column(
            data=length.to(torch.int32),
            dtype=DataType.int,
            device=self.device,
            isnull=self.isnull,
            raw_min_max=None,
        )

    def reorder(self, order):
        return self.apply_index(index=order)



    def append_null_elements_on_the_tail(self, null_num):
        isnull = self.__append_null_to_isNull(null_num)
        buffer = self.buffer
        raw_index = self.raw_index
        encode = self.encode
        case_mask = self.__case_mask()
        if buffer is not None:
            buffer = append_zeros_to_the_tail(buffer, null_num)
        if self.encode is not None:
            encode = append_zeros_to_the_tail(encode, null_num)
        if self.raw_index is not None:
            raw_index = append_zeros_to_the_tail(raw_index,null_num)
        if case_mask is not None:
            case_mask = append_zeros_to_the_tail(case_mask, null_num)
        return new_char_column_like(self, isnull=isnull, buffer=buffer,encode = encode, raw_index = raw_index,
                                    case_mask=case_mask)

    def substring(self, start:int, length:int):
        new_tcr_string, encode = self.data.get_substring_and_recompute_encode(start, length)
        if self.enum:
            encode = encode[self.encode]
        else:
            if self.buffer is not None:
                encode = encode[self.buffer]
        return CharColumn(dtype=self.dtype, enum=True, data=new_tcr_string, pd_series=None,
                          device=self.device, isnull=self.isnull, encode=encode,
                          raw_min_max=[0, new_tcr_string.str_num - 1])

    def __process_buffer_and_null(self, res: torch.Tensor, fill = False) -> torch.Tensor:
        if self.enum:
            res = res[self.__safe_encode_for_tcr_lookup()]
        else: # not enum
            if self.buffer is not None:
                res = res[self.buffer]
        if self.contains_null():
            res = torch.masked_fill(res, self.isnull, fill)
        return res

    def __process_case_string_predicate(self, res: torch.Tensor, case_value_res: bool) -> torch.Tensor:
        case_mask = self.__case_mask()
        if case_mask is not None:
            case_res = torch.full_like(res, case_value_res)
            res = torch.where(case_mask, case_res, res)
        return res

    def __current_string_index(self):
        if self.enum:
            return self.encode
        if self.buffer is not None:
            return self.buffer
        return None

    def __compact_distinct_values(self):
        if self.encode is None:
            return None, None, None
        if self.encode.numel() and int(self.encode.min()) < 0:
            return None, None, None
        source_codes, compact = torch.unique(
            self.encode.to(torch.int64), return_inverse=True
        )
        if self.enum:
            representative = source_codes
        else:
            first = torch.full(
                (source_codes.numel(),),
                self.encode.numel(),
                dtype=torch.int64,
                device=self.device,
            )
            current_rows = torch.arange(
                self.encode.numel(), dtype=torch.int64, device=self.device
            )
            first.scatter_reduce_(
                0, compact, current_rows, reduce="amin", include_self=False
            )
            representative = first if self.buffer is None else self.buffer[first]
        return self.data.apply_index(representative.to(torch.int64)), compact, source_codes

    def fixed_timestamp_part(self, part: str) -> torch.Tensor:
        if self.data is None:
            raise NotImplementedError("Timestamp extraction requires the TCR string buffer")
        data = self.data.fixed_timestamp_part(part, index=self.__current_string_index())
        if self.contains_null():
            data = torch.masked_fill(data, self.isnull, 0)
        return data

    def fixed_timestamp_minute_bucket(self) -> torch.Tensor:
        if self.data is None:
            raise NotImplementedError("Timestamp truncation requires the TCR string buffer")
        data = self.data.fixed_timestamp_minute_bucket(index=self.__current_string_index())
        if self.contains_null():
            data = torch.masked_fill(data, self.isnull, 0)
        return data

    def extract_clickbench_referer_domain(self):
        if self.data is None:
            raise NotImplementedError("REGEXP_REPLACE domain extraction requires the TCR string buffer")
        cache = getattr(self.data, "_clickbench_domain_cache", None)
        if cache is not None and self.encode is not None:
            source_to_domain, cached_categories = cache
            source_encode = self.encode.to(torch.int64)
            cache_covers_codes = (
                source_encode.numel() == 0
                or (
                    int(source_encode.min()) >= 0
                    and int(source_encode.max()) < source_to_domain.numel()
                )
            )
            cached_encode = source_to_domain[source_encode] if cache_covers_codes else None
            if cached_encode is not None and not bool((cached_encode < 0).any()):
                return CharColumn(
                    dtype=self.dtype,
                    enum=True,
                    data=cached_categories,
                    pd_series=None,
                    device=self.device,
                    isnull=self.isnull,
                    encode=cached_encode,
                    raw_min_max=[0, max(cached_categories.str_num - 1, 0)],
                )

        compact_source, compact, source_codes = self.__compact_distinct_values()
        if compact_source is not None:
            # Extract once per distinct source string, then map the resulting
            # domain code back to rows. Referer is high-cardinality but still
            # has far fewer distinct values than rows, so this avoids repeating
            # the expensive exact domain dictionary encoding for duplicates.
            tcr_string = compact_source.extract_clickbench_referer_domain()
        else:
            compact = None
            tcr_string = self.data.extract_clickbench_referer_domain(
                index=self.__current_string_index()
            )
        # Re-encode the extracted domains entirely on device: exact dictionary
        # encoding with lexicographic category order (no hashing, no CPU
        # round-trip). The old path decoded every extracted string on the CPU
        # (get_pd_string + pandas/cudf/numpy), which dominated Q29's runtime.
        categories, encode = tcr_string_encode(tcr_string)
        if compact is not None:
            mapping_size = int(source_codes.max()) + 1 if source_codes.numel() else 0
            source_to_domain = torch.full(
                (mapping_size,), -1, dtype=torch.int32, device=self.device
            )
            source_to_domain[source_codes] = encode
            self.data._clickbench_domain_cache = (source_to_domain, categories)
            encode = source_to_domain[self.encode.to(torch.int64)]
        return CharColumn(
            dtype=self.dtype,
            enum=True,
            data=categories,
            pd_series=None,
            device=self.device,
            isnull=self.isnull,
            encode=encode,
            raw_min_max=[0, max(categories.str_num - 1, 0)],
        )

    def case_when_string_constant(self, mask: torch.Tensor, constant: str, use_column_when_mask: bool):
        if self.encode is None:
            raise NotImplementedError("String CASE requires dictionary encode on the source column")
        if self.raw_min_max is None:
            raise NotImplementedError("String CASE requires raw_min_max metadata for dictionary encode")
        case_mask = self.__case_mask()
        case_value = self.__case_value()
        if case_mask is not None and case_value != constant:
            raise NotImplementedError("Nested string CASE with different constants is not supported yet")

        constant = "" if constant is None else str(constant)
        constant_branch_mask = torch.logical_not(mask) if use_column_when_mask else mask
        same_value_mask = self.eq(constant)
        rewrite_mask = torch.logical_or(constant_branch_mask, same_value_mask)
        constant_code = int(self.raw_min_max[1]) + 1
        constant_codes = torch.full_like(self.encode, constant_code)
        encode = torch.where(rewrite_mask, constant_codes, self.encode)
        case_mask = rewrite_mask if case_mask is None else torch.logical_or(case_mask, rewrite_mask)
        case_value_tensor = torch.tensor([ord(char) for char in constant], dtype=torch.uint8, device=self.device)

        return new_char_column_like(
            self,
            encode=encode,
            raw_min_max=[self.raw_min_max[0], constant_code],
            case_mask=case_mask,
            case_value=constant,
            case_value_tensor=case_value_tensor,
        )

    def eq(self, value):
        tmp = self.data.eq(value)
        res = self.__process_buffer_and_null(tmp)
        return self.__process_case_string_predicate(res, self.__case_value() == value)

    def ne(self, value):
        tmp = self.data.ne(value)
        res = self.__process_buffer_and_null(tmp, fill=True)
        return self.__process_case_string_predicate(res, self.__case_value() != value)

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
        tmp = self.data.isin(patterns)
        res = self.__process_buffer_and_null(tmp)
        return self.__process_case_string_predicate(res, self.__case_value() in patterns)

    def suffix(self, pattern):
        tmp = self.data.suffix(pattern)
        res = self.__process_buffer_and_null(tmp)
        case_value = self.__case_value()
        case_value_res = case_value.endswith(pattern) if self.__case_mask() is not None else False
        return self.__process_case_string_predicate(res, case_value_res)

    def prefix(self, pattern):
        tmp = self.data.prefix(pattern)
        res = self.__process_buffer_and_null(tmp)
        case_value = self.__case_value()
        case_value_res = case_value.startswith(pattern) if self.__case_mask() is not None else False
        return self.__process_case_string_predicate(res, case_value_res)

    def contains(self, pattern):
        tmp = self.data.contains(pattern)
        res = self.__process_buffer_and_null(tmp)
        case_value = self.__case_value()
        case_value_res = pattern in case_value if self.__case_mask() is not None else False
        return self.__process_case_string_predicate(res, case_value_res)

    def like(self, pattern):
        # TODO:  when to apply buffer, and if we materialize lazily,
        #   is there any chance to use buffer to reduce the computation amount,
        #   for example if the buffer indicate only n% of rows are still valid...
        tmp = self.data.like(pattern)
        return self.__process_buffer_and_null(tmp)

    def apply_index(self, index: torch.Tensor) :

        isnull = None if self.isnull is None else self.isnull[index]
        encode = None if self.encode is None else self.encode[index]
        case_mask = None if self.__case_mask() is None else self.__case_mask()[index]
        if not self.enum:
            buffer = index if self.buffer is None else self.buffer[index]
        else: buffer = None
        return new_char_column_like(self, isnull=isnull, buffer=buffer, encode = encode, case_mask=case_mask)


    def apply_index_with_null(self, index, null_num):
        encode = None if self.encode is None else self.encode[index]
        case_mask = None if self.__case_mask() is None else self.__case_mask()[index]
        if not self.enum:
            buffer = index if self.buffer is None else self.buffer[index]
        else:
            buffer =  None
        isnull = torch.zeros((index.numel(),), dtype=torch.bool, device=index.device) \
            if self.isnull is None else self.isnull[index]
        isnull[:-null_num] = True
        return new_char_column_like(self, isnull=isnull, buffer=buffer, encode=encode, case_mask=case_mask)

    def apply_mask(self, mask):
        isnull = None if self.isnull is None else self.isnull[mask]
        encode = None if self.encode is None else self.encode[mask]
        case_mask = None if self.__case_mask() is None else self.__case_mask()[mask]
        if not self.enum:
            idx = mask2index(mask)
            buffer = idx if self.buffer is None else self.buffer[mask]
        else:
            buffer = None

        return new_char_column_like(self, buffer=buffer, encode=encode, isnull=isnull, case_mask=case_mask)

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
        if order is None:
            index = torch.arange(min(int(n), self.get_length()), dtype=torch.long, device=self.device)
        else:
            index = order[:n]
        return self.apply_index(index)

    def split(self, split: list, drop_buffer_and_tcr_string = False):
        if self.buffer is not None and not drop_buffer_and_tcr_string:
            split_buffer_list = torch.split(self.buffer, split)
        else: split_buffer_list = [None] * len(split)
        if self.contains_null():
            split_isnull_list = torch.split(self.isnull, split)
        else:
            split_isnull_list = [None] * len(split)
        if self.encode is not None:
            split_encode_list = torch.split(self.encode, split)
        else:
            split_encode_list = [None] * len(split)
        if self.raw_index is not None:
            split_raw_index_list = torch.split(self.raw_index, split)
        else:
            split_raw_index_list = [None] * len(split)
        case_mask = self.__case_mask()
        if case_mask is not None:
            split_case_mask_list = torch.split(case_mask, split)
        else:
            split_case_mask_list = [None] * len(split)
        return [CharColumn(dtype=self.dtype, data=None if (self.data is None or drop_buffer_and_tcr_string)
                                        else self.data.clone(),
                           device=self.device, isnull=isnull,
                           enum=self.enum, raw_min_max=self.raw_min_max, buffer=buffer, encode=encode,
                           raw_index=raw_index, pd_series=self.pd_series,
                           case_mask=case_mask, case_value=self.__case_value(),
                           case_value_tensor=self.__case_value_tensor())
                for buffer, isnull, encode, raw_index, case_mask
                in zip(split_buffer_list, split_isnull_list, split_encode_list, split_raw_index_list,
                       split_case_mask_list)]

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
        raw_index = None
        if self.raw_index is not None:
            raw_index = self.raw_index.to(device, non_blocking=non_blocking)
        case_mask = None
        if self.__case_mask() is not None:
            case_mask = self.__case_mask().to(device, non_blocking=non_blocking)
        case_value_tensor = self.__case_value_tensor()
        if case_value_tensor is not None:
            case_value_tensor = case_value_tensor.to(device, non_blocking=non_blocking)
        data = self.data.to_device(device, non_blocking=non_blocking)
        return new_char_column_like(self, tcr_string=data, isnull=isnull, buffer=buffer, encode=encode,
                                    raw_index=raw_index, device=device, case_mask=case_mask,
                                    case_value_tensor=case_value_tensor)

    def materialize(self):
        '''only materialize non-enum type string'''
        if not self.enum  and self.buffer is not None:
            buffer = self.buffer
            raw_index = self.raw_index
            if raw_index is not None:
                raw_index = raw_index[buffer]
            else: raw_index = buffer
            tcr_string = self.data.apply_index(buffer)
            return new_char_column_like(self, tcr_string=tcr_string, isnull=self.isnull, raw_index=raw_index)
        return self




    @staticmethod
    def merge(col_list):
        if col_list[0].data is not None:
            ID = col_list[0].data.ID
            is_same_tcr_string = True
            for col in col_list:
                if col.data.ID != ID:
                    is_same_tcr_string = False
                    break
            if not is_same_tcr_string:
                raise Exception('merging string from different original column is unimplemented')

        isnull = merge_isnull(col_list)
        buffer_list = []
        encode_list = []
        raw_index_list = []
        case_mask_list = []
        for col in col_list:
            buffer_list.append(col.buffer)
            encode_list.append(col.encode)
            raw_index_list.append(col.raw_index)
            case_mask_list.append(getattr(col, 'case_mask', None))
        if buffer_list[0] is not None:
            buffer = torch.cat(buffer_list)
        else:
            buffer = None
        if encode_list[0] is not None:
            encode = torch.cat(encode_list)
        else:
            encode = None
        if raw_index_list[0] is not None:
            raw_index = torch.cat(raw_index_list)
        else:
            raw_index = None
        if case_mask_list[0] is not None:
            if any(getattr(col, 'case_value', None) != getattr(col_list[0], 'case_value', None)
                   for col in col_list):
                raise NotImplementedError("Merging string CASE columns with different constants is not supported")
            case_mask = torch.cat(case_mask_list)
        else:
            case_mask = None
        return new_char_column_like(col_list[0], isnull=isnull, buffer=buffer, encode=encode, raw_index=raw_index,
                                    case_mask=case_mask)


def new_char_column_like(char_column: CharColumn, tcr_string: TensorString = None, device=None,
                         isnull: torch.Tensor = None, enum=None, buffer=None, raw_index = None, encode = None,
                         raw_min_max=None, case_mask: torch.Tensor = None, case_value: str = None,
                         case_value_tensor: torch.Tensor = None):
    new_col = CharColumn(dtype=char_column.dtype,pd_series=char_column.pd_series,
                         data=tcr_string if tcr_string is not None else char_column.data,
                         device=device if device is not None else char_column.device,
                         isnull=isnull if isnull is not None else char_column.isnull,
                         enum=enum if enum is not None else char_column.enum,
                         raw_min_max=raw_min_max if raw_min_max is not None else char_column.raw_min_max,
                         buffer=buffer if buffer is not None else char_column.buffer,
                         encode=encode if encode is not None else char_column.encode,
                         raw_index=raw_index if raw_index is not None else char_column.raw_index,
                         case_mask=case_mask if case_mask is not None else getattr(char_column, 'case_mask', None),
                         case_value=case_value if case_value is not None else getattr(char_column, 'case_value', None),
                         case_value_tensor=case_value_tensor if case_value_tensor is not None
                         else getattr(char_column, 'case_value_tensor', None),
                         )
    return new_col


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
    end = time.time()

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
