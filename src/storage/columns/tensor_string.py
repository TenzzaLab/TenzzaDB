"""
Tensor String Operations for Efficient String Processing

This module provides comprehensive string processing capabilities optimized for
GPU/CPU execution using tensor operations. It includes implementations for
fixed-length and variable-length string data, supporting various string operations
such as comparison, pattern matching, and substring extraction.

The module is designed to handle large-scale string data efficiently using
PyTorch tensors and CUDA operations when available.
"""
import os
from typing import Optional

import pandas as pd
import abc
import time
import numpy as np
import torch
from src.storage.util import mask2index, index2mask
import cudf
from src.utils.init_profiler import profile_span


def _string_debug_enabled():
    return os.environ.get('TCR_STRING_DEBUG', '0') == '1'


def save_debug_enabled():
    return os.environ.get('TCR_SAVE_DEBUG', '0') == '1'

def get_tensor_occupation(tensor):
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

# os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
ENCODE_LENGTH = 3

class TensorString:
    """
    Abstract base class for tensor-based string operations.
    
    This class defines the common interface for all string implementations
    using tensor operations. It provides methods for string comparison,
    pattern matching, substring extraction, and other string operations
    optimized for GPU/CPU execution.
    
    Attributes:
        ID: Unique identifier to determine the relationship between multiple TensorString instances
        device (str): Device where string data is stored
        dtype (torch.dtype): Data type for character array
        str_len (int/ torch.Tensor): Length of strings
        char_arr (torch.Tensor): Character array tensor
        str_num (int): Number of strings
    """

    def __init__(self, str_num, char_arr, device, str_len, ID=None):
        """
        Initialize a tensor string object.
        
        Args:
            str_num (int): Number of strings
            char_arr (torch.Tensor): Character array tensor
            device (str): Device for storage
            str_len (int): Length of strings
            ID: Unique identifier for string relationships
        """
        # ID represents the relationship between multiple TCR_strings, same ID means same data
        if ID is None:
            self.id = id(self)
        self.ID = ID
        self.device = device
        self.dtype = torch.uint8
        self.str_len = str_len
        if not isinstance(char_arr, torch.Tensor):
            self.char_arr = torch.tensor(char_arr, dtype=self.dtype, device=device)
        else:
            self.char_arr = char_arr
        self.str_num = str_num

    def memory_occupation(self) -> int:
        """
        Calculate memory occupation of the string tensor.
        
        Returns:
            int: Memory occupation in bytes
        """
        return get_tensor_occupation(self.char_arr)

    @abc.abstractmethod
    def to_device(self, device, non_blocking=True) -> 'TensorString':
        """
        Move string tensor to specified device.
        
        Args:
            device (str): Target device
            non_blocking (bool): Whether to use non-blocking transfer
            
        Returns:
            TensorString: String tensor on target device
        """
        pass

    def pin_memory(self):
        """Pin the tensors in CPU memory."""
        pass

    @abc.abstractmethod
    def split(self, split) -> ['TensorString']:
        """
        Split string tensor into multiple parts.
        
        Args:
            split (list): List of sizes for each split
            
        Returns:
            list: List of TensorString objects
        """
        pass

    @abc.abstractmethod
    def eq(self, pattern) -> torch.Tensor:
        """
        Check equality with a pattern(str).
        
        Args:
            pattern (str): Pattern to compare with
            
        Returns:
            torch.Tensor: Boolean mask of equal strings
        """
        pass

    def eq_at_indices(self, pattern, indices: torch.Tensor) -> torch.Tensor:
        """Compare only selected string rows, preserving caller order."""
        indices = indices.to(device=self.char_arr.device, dtype=torch.long)
        return self.eq(pattern).index_select(0, indices)

    @abc.abstractmethod
    def ne(self, pattern) -> torch.Tensor:
        """
        Check inequality with a pattern(str).
        
        Args:
            pattern (str): Pattern to compare with
            
        Returns:
            torch.Tensor: Boolean mask of unequal strings
        """
        pass

    @abc.abstractmethod
    def prefix(self, pattern) -> torch.Tensor:
        """
        Check if strings start with a pattern.
        
        Args:
            pattern: Prefix pattern to check
            
        Returns:
            torch.Tensor: Boolean mask of strings with prefix
        """
        pass

    @abc.abstractmethod
    def suffix(self, pattern) -> torch.Tensor:
        """
        Check if strings end with a pattern.
        
        Args:
            pattern: Suffix pattern to check
            
        Returns:
            torch.Tensor: Boolean mask of strings with suffix
        """
        pass

    @abc.abstractmethod
    def like(self, pattern) -> torch.Tensor:
        """
        Check if strings match a LIKE pattern.
        
        Args:
            pattern: LIKE pattern to match
            
        Returns:
            torch.Tensor: Boolean mask of matching strings
        """
        pass

    @abc.abstractmethod
    def apply_index(self, index) -> 'TensorString':
        """
        Apply index to select specific strings.
        
        Args:
            index (torch.Tensor): Indices to select
            
        Returns:
            TensorString: New string tensor with selected strings
        """
        pass

    @abc.abstractmethod
    def apply_mask(self, mask) -> 'TensorString':
        """
        Apply mask to filter strings.
        
        Args:
            mask (torch.Tensor): Boolean mask for filtering
            
        Returns:
            TensorString: New string tensor with filtered strings
        """
        pass

    @abc.abstractmethod
    def isin(self, patterns) -> torch.Tensor:
        """
        Check if strings are in a set of patterns.
        
        Args:
            patterns: Set of patterns to check against
            
        Returns:
            torch.Tensor: Boolean mask of strings in patterns
        """
        pass

    @abc.abstractmethod
    def clone(self) -> 'TensorString':
        """
        Create a deep copy of the string tensor.
        
        Returns:
            TensorString: Cloned string tensor
        """
        pass

    @staticmethod
    @abc.abstractmethod
    def merge(cols: ['TensorString']) -> 'TensorString':
        """
        Merge multiple TensorString instances into one.
        
        Args:
            cols (list): List of TensorString objects to merge
            
        Returns:
            TensorString: Merged string tensor
        """
        pass

    @abc.abstractmethod
    def fixed_length_substring(self, start, length, buffer) -> 'TensorString':
        """
        Extract fixed-length substring from strings.
        
        Args:
            start (int): Starting position
            length (int): Length of substring
            buffer (torch.Tensor): Buffer for operations
            
        Returns:
            TensorString: New string tensor with substrings
        """
        pass

class TQP_String(TensorString):
    """
    Basic string implementation for TQP system.
    [NOTE!!!] not well tested and debugged, this class is not important and
     can be neglect before ablation study that compare string performance between TQP and TQEx.
    
    This class provides an basic implementation of TensorString specifically
    designed for the TQP using storage padding.
    
    Attributes:
        max_length (int): Maximum length of strings
        str_len (int): Current length of strings
        char_arr (torch.Tensor): Character array tensor
        str_num (int): Number of strings
        device (str): Device where data is stored
        ID: Unique identifier for string relationships
    """

    def __init__(self, max_length, length, char_arr, device, str_num, ID=None):
        """
        Initialize a TQP string object.
        
        Args:
            max_length (int): Maximum length of strings
            length (int): Current length of strings
            char_arr (torch.Tensor): Character array tensor
            device (str): Device for storage
            str_num (int): Number of strings
            ID: Unique identifier for string relationships
        """
        super().__init__(str_num, char_arr, device, length, ID)
        self.max_length = max_length
        self.char_arr = self.char_arr.view(-1, max_length)

    def pin_memory(self):
        if self.device == 'cpu':
            if not self.char_arr.is_pinned():
                self.char_arr = self.char_arr.pin_memory()
            if not self.str_len.is_pinned():
                self.str_len = self.str_len.pin_memory()
        return self

    def to_device(self, device, non_blocking=True) -> 'TensorString':
        char_arr = self.char_arr.to(device, non_blocking=non_blocking)
        str_len = self.str_len.to(device, non_blocking=non_blocking)
            
        return TQP_String(self.max_length, str_len, char_arr, device, self.ID)

    def split(self, split) -> ['TensorString']:
        char_arr_split = torch.split(self.char_arr, split, dim=0)
        str_len_split = torch.split(self.str_len, split)
        return [TQP_String(self.max_length, str_len, char_arr, self.device, str_num) for char_arr, str_len, str_num in
                zip(char_arr_split, str_len_split, split)]

    def apply_index(self, index) -> 'TensorString':
        pass

    def apply_mask(self, mask) -> 'TensorString':
        pass

    @staticmethod
    def merge() -> 'TensorString':
        pass

    def fixed_length_substring(self, start, length, buffer) -> 'TensorString':
        pass

    def eq(self, pattern) -> torch.Tensor:
        str_len = len(pattern)
        str_tensor = torch.zeros(self.max_length, dtype=self.dtype, device=self.device)
        str_tensor[:str_len] = torch.tensor([ord(char) for char in pattern], dtype=self.dtype, device=self.device)
        mask = self.char_arr == str_tensor
        result_mask = torch.all(mask, dim=1)
        return result_mask

    def eq_at_indices(self, pattern, indices: torch.Tensor) -> torch.Tensor:
        indices = indices.to(device=self.char_arr.device, dtype=torch.long)
        str_len = len(pattern)
        pattern_tensor = torch.zeros(
            self.max_length, dtype=self.dtype, device=self.device
        )
        pattern_tensor[:str_len] = torch.tensor(
            [ord(char) for char in pattern],
            dtype=self.dtype,
            device=self.device,
        )
        return torch.all(
            self.char_arr.index_select(0, indices) == pattern_tensor, dim=1
        )

    def ne(self, pattern) -> torch.Tensor:
        return torch.logical_not(self.eq(pattern))
    def prefix(self, pattern) -> torch.Tensor:
        str_len = len(pattern)
        str_tensor = torch.tensor([ord(char) for char in pattern], dtype=self.dtype, device=self.device)
        mask = self.char_arr[:, :str_len] == str_tensor
        result_mask = torch.all(mask, dim=1)
        return result_mask

    def suffix(self, pattern) -> torch.Tensor:
        str_len = len(pattern)
        mask = self.str_len >= str_len
        idx = torch.arange(self.str_num, device=self.device)
        str_tensor = torch.tensor([ord(char) for char in pattern], dtype=self.dtype, device=self.device)
        valid_idx = idx[mask]
        start_idx = valid_idx * self.max_length + self.str_len[mask] - str_len
        row_offset = torch.arange(str_len, device=self.device).view(1, -1)
        idx_matrix = start_idx.view(-1, 1) + row_offset
        data = self.char_arr.view(-1)[idx_matrix].view(-1, str_len)
        char_mask = data == str_tensor
        result_mask = torch.all(char_mask, dim=1)
        mask[idx] = result_mask
        return mask

    def isin(self, patterns) -> torch.Tensor:
        mask_list = [self.eq(pattern) for pattern in patterns]
        res_mask = mask_list[0]
        for mask in mask_list[1:]:
            res_mask = torch.logical_or(res_mask, mask)
        return res_mask

    def clone(self):
        return TQP_String(self.max_length, self.str_len, self.char_arr, self.device, self.str_num,
                          self.ID)

    def parse_pattern(self, pattern):
        split_pattern = pattern.split("%")
        if split_pattern[0] == '':
            split_pattern.pop(0)
        if split_pattern[-1] == '':
            split_pattern.pop()

        next_arr_list = []
        str_tensor_list = []
        for pattern in split_pattern:
            next_array = [-1] * len(pattern)
            i, j = -1, 0
            while j < len(pattern) - 1:
                if i == -1 or pattern[i] == pattern[j]:
                    i += 1
                    j += 1
                    next_array[j] = i
                else:
                    i = next_array[i]
            next_array = torch.tensor(next_array, dtype=torch.int32, device=self.device)
            next_arr_list.append(next_array)
            pattern_str_tensor = torch.tensor([ord(char) for char in pattern], dtype=self.dtype, device=self.device)
            str_tensor_list.append(pattern_str_tensor)
        return next_arr_list, str_tensor_list

    def step_like(self, starts, ends, str_tensor):
        real_starts = starts.clone().detach()
        str_length = str_tensor.shape[0]

        str_num = starts.shape[0]
        char_arr = self.char_arr.view(-1)
        valid_mask = torch.zeros(str_num, dtype=torch.bool, device=self.device)
        active_mask = torch.ones(str_num, dtype=torch.bool, device=self.device)
        pattern_idx = torch.zeros_like(starts, dtype=torch.int32)
        res_start = torch.ones_like(starts)
        while True:
            # source chars
            chars = char_arr[starts]
            # pattern chars
            pattern_chars = str_tensor[pattern_idx]
            # compare
            mask = chars == pattern_chars
            # update success
            starts = torch.where(mask, starts + 1, starts - pattern_idx + 1)
            pattern_idx = torch.where(mask, pattern_idx + 1, 0)
            # update
            success_mask = pattern_idx == str_length
            # print(torch.sum(success_mask))
            res_start = torch.where(success_mask, starts, res_start)
            valid_mask = torch.logical_or(valid_mask, success_mask)
            end_mask = torch.logical_or(starts == ends, success_mask)
            starts = torch.where(end_mask, real_starts, starts)
            pattern_idx = torch.where(end_mask, 0, pattern_idx)
            active_mask = torch.logical_and(active_mask, torch.logical_not(end_mask))
            if torch.sum(active_mask) == 0:
                print(torch.sum(valid_mask))
                return res_start, valid_mask

    def like(self, pattern):
        next_arr_list, str_tensor_list = self.parse_pattern(pattern)
        str_idx = torch.arange(self.str_num, device=self.device)
        starts = str_idx * self.max_length
        ends = starts + self.max_length
        res_start, valid_mask, result_mask = None, None, None
        for str_tensor, next_arr in zip(str_tensor_list, next_arr_list):
            if res_start is not None:
                mask2 = (ends - res_start) >= str_tensor.shape[0]
                valid_mask = torch.logical_and(mask2, valid_mask)
                result_mask[str_idx] = valid_mask
                starts = res_start[valid_mask]
                ends = ends[valid_mask]
                str_idx = str_idx[valid_mask]
            res_start, valid_mask = self.step_like(starts, ends, str_tensor)
            # print(torch.sum(valid_mask))
            if result_mask is None:
                result_mask = valid_mask
            else:
                result_mask[str_idx] = valid_mask
        return result_mask

class VarChar_String(TensorString):
    """
    TQEx tensor string class: This class is the main implementation of TensorString for TQEx.
    It supports efficient string operations including comparison, pattern matching, and substring
    extraction with GPU acceleration.
    
    This class provides an implementation of TensorString for variable-length
    strings, using start positions and lengths to efficiently store and access
    strings of different sizes. It's optimized for memory usage and performance
    when dealing with strings of varying lengths.
    
    Attributes:
        str_length (torch.Tensor): Length of each string
        str_start (torch.Tensor): Start position of each string in char_arr
        char_arr (torch.Tensor): Character array tensor
        str_num (int): Number of strings
        device (str): Device where data is stored
        ID: Unique identifier for string relationships
    """

    def __init__(self, length, str_start, char_arr, device, str_num, ID=None):
        """
        Initialize a variable-length string object.
        
        Args:
            length (torch.Tensor): Length of each string
            str_start (torch.Tensor): Start position of each string
            char_arr (torch.Tensor): Character array tensor
            device (str): Device for storage
            str_num (int): Number of strings
            ID: Unique identifier for string relationships
        """
        super().__init__(str_num, char_arr, device, length, ID)
        self.str_length = length
        self.str_start = str_start

    @staticmethod
    def merge(cols: ['VarChar_String']) -> 'TensorString':
        if not cols:
            raise ValueError('Cannot merge an empty VarChar_String list')
        device = cols[0].device
        if any(type(col) is not VarChar_String or col.device != device for col in cols):
            raise TypeError('VarChar_String.merge requires matching types and devices')
        char_arr_list = []
        str_start_list = []
        str_len_list = []
        char_base = 0
        for col in cols:
            char_arr_list.append(col.char_arr)
            str_start_list.append(col.str_start + char_base)
            str_len_list.append(col.str_length)
            char_base += int(col.char_arr.numel())
        char_arr = torch.cat(char_arr_list, dim=0)
        str_start = torch.cat(str_start_list, dim=0)
        str_len = torch.cat(str_len_list, dim=0)
        total_str_num = sum(col.str_num for col in cols)
        return VarChar_String(str_len, str_start, char_arr, device, str_num=total_str_num)

    def memory_occupation(self) -> int:
        total_memory_occupation = super().memory_occupation()
        total_memory_occupation += get_tensor_occupation(self.str_length)
        total_memory_occupation += get_tensor_occupation(self.str_start)
        return total_memory_occupation

    def pin_memory(self):
        if self.device == 'cpu':
            if not self.char_arr.is_pinned():
                self.char_arr = self.char_arr.pin_memory()
            if not self.str_length.is_pinned():
                self.str_length = self.str_length.pin_memory()
            if not self.str_start.is_pinned():
                self.str_start = self.str_start.pin_memory()
        return self

    def to_device(self, device, non_blocking=True, inplace=False) -> 'TensorString':
        if device != self.device:
            char_arr = self.char_arr.to(device, non_blocking=non_blocking)
            str_length = self.str_length.to(device, non_blocking=non_blocking)
            str_start = self.str_start.to(device, non_blocking=non_blocking)

            if inplace:
                self.device = device
                self.str_length = str_length
                self.char_arr = char_arr
                self.str_start = str_start
                return self
            else:
                return VarChar_String(str_length, str_start, char_arr, device, self.str_num)
        else:
            return self

    def split(self, split: [int]) -> ['VarChar_String']:
        split_length_list = torch.split(self.str_length, split)
        split_start = [torch.cumsum(length, dim=0) for length in split_length_list]
        char_arr_split = [sub_string[-1].item() for sub_string in split_start]
        # print(char_arr_split)
        split_char_arr = torch.split(self.char_arr, char_arr_split)
        split_start = [start - length for start, length in zip(split_start, split_length_list)]
        res = [VarChar_String(length, str_start, char_arr, self.device, str_num)
               for length, char_arr, str_num, str_start
               in zip(split_length_list, split_char_arr, split, split_start)]
        return res

    def apply_index(self, index: torch.Tensor) -> 'VarChar_String':
        str_length = self.str_length[index]
        str_start = self.str_start[index]
        next_str_start, next_char_arr = self.__extract_substrings(str_length, str_start)
        return VarChar_String(str_length, next_str_start, next_char_arr, self.device, index.numel())

    def apply_mask(self, mask) -> 'VarChar_String':
        str_length = self.str_length[mask]
        str_start = self.str_start[mask]
        next_str_start, next_char_arr = self.__extract_substrings(str_length, str_start)
        return VarChar_String(str_length, next_str_start, next_char_arr, self.device, str_start.numel())

    def clone(self) -> 'VarChar_String':
        return VarChar_String(self.str_length, self.str_start, self.char_arr, self.device, self.str_num,
                              self.ID)

    def __get_fixed_length_substring(self, starts: torch.Tensor, str_len: int, char_arr=None):
        valid_candidate_num = starts.shape[0]
        # idx = torch.tile(torch.arange(str_len, device=self.device, dtype=torch.int32), (valid_candidate_num, 1))
        # idx += starts.view(valid_candidate_num, 1)
        idx = starts.view(valid_candidate_num, 1) + torch.arange(str_len, device=self.device, dtype=torch.int32).view(
            1, -1)
        if char_arr is None:
            chars = self.char_arr[idx.view(-1)]
        else:
            chars = char_arr[idx.view(-1)]
        chars = chars.view(valid_candidate_num, str_len)
        return chars

    def isin(self, strings: [str]) -> torch.Tensor:
        mask_list = [self.eq(string) for string in strings]
        res_mask = mask_list[0]
        for mask in mask_list[1:]:
            res_mask = torch.logical_or(res_mask, mask)
        return res_mask

    def eq(self, pattern: str) -> torch.Tensor:
        # parse pattern
        str_len = len(pattern)
        pattern = [ord(char) for char in pattern]
        str_tensor = torch.tensor(pattern, dtype=self.dtype, device=self.device)
        # filter by length
        valid_mask = self.str_length == str_len
        valid_idx = valid_mask.nonzero().view(-1)
        str_start = self.str_start[valid_idx]
        # compare
        chars = self.__get_fixed_length_substring(str_start, str_len)
        mask = (chars == str_tensor)
        result_mask = torch.all(mask, dim=1)
        valid_mask[valid_idx] = result_mask
        return valid_mask

    def eq_at_indices(self, pattern: str, indices: torch.Tensor) -> torch.Tensor:
        indices = indices.to(device=self.str_length.device, dtype=torch.long)
        selected_lengths = self.str_length.index_select(0, indices)
        str_len = len(pattern)
        result = selected_lengths == str_len
        valid_positions = result.nonzero().view(-1)
        if valid_positions.numel() == 0:
            return result
        source_indices = indices.index_select(0, valid_positions)
        starts = self.str_start.index_select(0, source_indices)
        chars = self.__get_fixed_length_substring(starts, str_len)
        pattern_tensor = torch.tensor(
            [ord(char) for char in pattern],
            dtype=self.dtype,
            device=self.device,
        )
        result[valid_positions] = torch.all(chars == pattern_tensor, dim=1)
        return result

    def ne(self, pattern: str) -> torch.Tensor:
        # parse pattern
        str_len = len(pattern)
        pattern = [ord(char) for char in pattern]
        str_tensor = torch.tensor(pattern, dtype=self.dtype, device=self.device)
        # filter by length
        valid_mask = self.str_length == str_len
        valid_idx = valid_mask.nonzero().view(-1)
        str_start = self.str_start[valid_idx]
        # compare
        chars = self.__get_fixed_length_substring(str_start, str_len)
        mask = (chars != str_tensor)
        result_mask = torch.any(mask, dim=1)
        valid_mask[valid_idx] = result_mask
        return valid_mask

    def prefix(self, pattern: str) -> torch.Tensor:
        # parse pattern
        str_len = len(pattern)
        pattern = [ord(char) for char in pattern]
        str_tensor = torch.tensor(pattern, dtype=self.dtype, device=self.device)
        # filter by length
        valid_mask = self.str_length >= str_len
        valid_idx = valid_mask.nonzero().view(-1)
        str_start = self.str_start[valid_idx]
        # compare
        chars = self.__get_fixed_length_substring(str_start, str_len)
        mask = (chars == str_tensor)
        result_mask = torch.all(mask, dim=1)
        valid_mask[valid_idx] = result_mask
        return valid_mask

    def suffix(self, pattern: str) -> torch.Tensor:
        # parse pattern
        str_len = len(pattern)
        pattern = [ord(char) for char in pattern]
        str_tensor = torch.tensor(pattern, dtype=self.dtype, device=self.device)
        # filter by length
        valid_mask = self.str_length >= str_len
        valid_idx = valid_mask.nonzero().view(-1)
        str_start = self.str_start[valid_idx] + self.str_length[valid_idx] - str_len
        # compare
        chars = self.__get_fixed_length_substring(str_start, str_len)
        mask = (chars == str_tensor)
        result_mask = torch.all(mask, dim=1)
        valid_mask[valid_idx] = result_mask
        return valid_mask

    def fixed_length_substring(self, start: int, length: int, index: torch.Tensor = None) -> 'VarChar_String':
        str_start = self.str_start
        if index is None:
            str_start = str_start[index]
        if start > 0:
            str_start = str_start + start
        char_arr = self.__get_fixed_length_substring(str_start, length)
        length = torch.full((self.str_num,), length, dtype=self.str_length.dtype, device=self.device)
        return VarChar_String(length=length, str_start=str_start, char_arr=char_arr, device=self.device,
                              str_num=self.str_num)

    def get_substring_and_recompute_encode(self, start: int, length: int) -> ('VarChar_String', torch.Tensor):
        #TODO we can implement a new tcr_string class to manipulate fixed-length strings to improve performance
        str_start = self.str_start
        if start > 0:
            str_start = str_start + start
        char_arr = self.__get_fixed_length_substring(str_start, length)
        if length <= 8:
            dtype = torch.int32 if length <=4 else torch.int32
            weight = [ 256**i for i in range(length)]
            weight.reverse()
            weight_tensor = torch.tensor(weight, dtype=dtype, device=self.device)
            encode = torch.sum(char_arr * weight_tensor, axis = 1)
            unique_value,inverse = torch.unique(encode, return_inverse=True)
            unique_number = unique_value.numel()
            idx = torch.arange(self.str_num, dtype = torch.int32,device=self.device)
            select_id = torch.zeros(unique_number, dtype=torch.int32, device=self.device).scatter_(dim=0, index=inverse,
                                                                                                src=idx)
            res_char_arr = char_arr[select_id].view(-1)
            res_length = torch.full((unique_number,), length, dtype=self.str_length.dtype, device=self.device)
            res_start = idx[:unique_number] * length
            return  VarChar_String(length=res_length, str_start=res_start, char_arr=res_char_arr, device=self.device,
                              str_num=unique_number), inverse
        else:
            raise Exception('un-implemented for long substrings with length exceeding 8')

    def get_pd_string(self)-> pd.Series:
        length = self.str_length.cpu().numpy()
        res = []
        start = 0
        for i in length:
            char_list = self.char_arr[start:start+i]
            string = ''.join([chr(j) for j in char_list])
            res.append(string)
            start = start + i
        return pd.Series(res)
    def __split_parse_pattern(self, pattern):
        split_pattern = pattern.split("%")
        if split_pattern[0] == '':
            split_pattern.pop(0)
        if split_pattern[-1] == '':
            split_pattern.pop()
        str_tensors = []
        total_length = 0
        for pattern in split_pattern:
            pattern_char_arr = [ord(char) for char in pattern]
            total_length += len(pattern_char_arr)
            str_tensors.append(pattern_char_arr)
        return total_length, str_tensors

    def __prefilter_by_checking_head_and_tail(self, pattern: str, char_arr):
        strip = len(pattern) - 1
        head_char, tail_char = pattern[0], pattern[-1]
        mask = char_arr == torch.tensor([[head_char], [tail_char]], dtype=torch.uint8, device=self.device)
        mask = torch.logical_and(mask[0, :-strip], mask[1, strip:])
        return mask2index(mask)

    def __filter_false_positive(self, valid_start_idx, str_start, str_length, pattern):
        host_idx = torch.bucketize(valid_start_idx, str_start, right=True) - 1
        string_ends = str_start[host_idx] + str_length[host_idx]
        mask = (valid_start_idx + (len(pattern) - 1)) < string_ends
        index = mask2index(mask)
        host_idx = host_idx[index]
        return index, host_idx, string_ends

    def __extract_substrings(self, start: torch.Tensor, length, char_arr=None):
        if isinstance(length, int):
            return self.__get_fixed_length_substring(start, length, char_arr)
        cum_length = torch.cumsum(length, dim=0)
        next_str_start = cum_length - length
        offset = torch.arange(cum_length[-1], device=self.device)
        bucket_id = torch.repeat_interleave(torch.arange(length.numel(), dtype=torch.int32, device=self.device),
                                            length)
        offset = offset - next_str_start[bucket_id] + start[bucket_id]
        next_char_arr = char_arr[offset] if char_arr is not None else self.char_arr[offset]
        return next_str_start, next_char_arr

    def __step_like(self, patterns, str_start, char_arr, str_length, previous_idx=None):
        pattern = patterns.pop(0)
        valid_start_idx = self.__prefilter_by_checking_head_and_tail(pattern, char_arr)
        valid_mid_candidates = self.__get_fixed_length_substring(valid_start_idx + 1, len(pattern) - 2, char_arr)
        mid_pattern = torch.tensor(pattern[1:-1], dtype=self.dtype, device=self.device)
        mask = valid_mid_candidates == mid_pattern
        mask = torch.all(mask, dim=1)
        valid_start_idx = valid_start_idx[mask]
        # self.double_check(valid_start_idx,char_arr)
        index, host_idx, raw_string_ends = self.__filter_false_positive(valid_start_idx, str_start, str_length, pattern)
        if previous_idx is not None:
            host_idx = previous_idx[host_idx]
        if len(patterns) == 0:
            host_idx = torch.unique(host_idx)
            return index2mask(host_idx, mask_length=self.str_num)
        else:
            next_start = valid_start_idx[index] + len(pattern)
            next_end = raw_string_ends[index]
            # get next_length
            next_length = next_end - next_start
            # get next char
            next_str_start, next_char_arr = self.__extract_substrings(next_start, next_length, char_arr)
            return self.__step_like(patterns, next_str_start, next_char_arr, next_length, host_idx)

    def __step_like_debug(self, patterns, str_start, char_arr, str_length, previous_idx=None):
        pattern = patterns.pop(0)
        before = char_arr.numel() - len(pattern) + 1
        start = time.time()
        valid_start_idx = self.__prefilter_by_checking_head_and_tail(pattern, char_arr)
        torch.cuda.synchronize()
        end = time.time()
        after = valid_start_idx.numel()
        print(f'before:{before}; after:{after} ; cost:{end - start}')
        before = after

        start = time.time()
        valid_mid_candidates = self.__get_fixed_length_substring(valid_start_idx + 1, len(pattern) - 2, char_arr)
        mid_pattern = torch.tensor(pattern[1:-1], dtype=self.dtype, device=self.device)
        mask = valid_mid_candidates == mid_pattern
        mask = torch.all(mask, dim=1)
        valid_start_idx = valid_start_idx[mask]
        torch.cuda.synchronize()
        end = time.time()
        after = valid_start_idx.numel()
        print(f'before:{before }; after:{after} ; cost:{end - start}')
        before = after

        # self.double_check(valid_start_idx,char_arr)
        start = time.time()
        index, host_idx, raw_string_ends = self.__filter_false_positive(valid_start_idx, str_start, str_length, pattern)
        if previous_idx is not None:
            host_idx = previous_idx[host_idx]
        if len(patterns) == 0:
            res = index2mask(host_idx, mask_length=self.str_num)
            torch.cuda.synchronize()
            end = time.time()
            print(f'before:{before }; after:{torch.unique_consecutive(host_idx).numel()} ; cost:{end - start}')
            return res
        else:
            host_id, counts = torch.unique_consecutive(host_idx,return_counts=True)
            idx = torch.cumsum(counts, dim =0)-counts
            index = index[idx]
            torch.cuda.synchronize()
            print(f'FFP: before:{before}; after:{index.numel()}; cost:{end - start}; ')
            start = time.time()
            next_start = valid_start_idx[index] + len(pattern)
            next_end = raw_string_ends[index]
            # get next_length
            next_length = next_end - next_start
            # get next char
            next_str_start, next_char_arr = self.__extract_substrings(next_start, next_length, char_arr)
            torch.cuda.synchronize()
            end = time.time()
            print(f'prepare ; cost:{end - start}')
            return self.__step_like_debug(patterns, next_str_start, next_char_arr, next_length, host_idx)

    def like(self, pattern) -> 'VarChar_String':
        total_length, str_tensors = self.__split_parse_pattern(pattern)
        res_mask = self.__step_like(str_tensors, self.str_start, self.char_arr, self.str_length)
        # res_mask = self.chunk_like(str_tensors, self.str_start, self.char_arr, self.str_length)
        return res_mask

def compute_str_encode(column: pd.Series, device='cpu'):
    """
    [preprocessing phase] Compute string dictionary encoding after loading the raw table from disk.

    This function computes encoding for string data to enable efficient
    operations. It uses cuDF acceleration when available for better
    performance on GPU systems.

    Args:
        column (pd.Series): Pandas Series containing string data
        device (str): Device for processing

    Returns:
        tuple: Encoded codes and categories
    """
    start = time.time()
    debug = _string_debug_enabled()
    if torch.cuda.is_available():
        if debug:
            print('cudf accelerated:')
        # cuDF implementation
        with profile_span('compute_str_encode:cudf_from_pandas', rows=len(column)):
            column_cudf = cudf.from_pandas(column)
        with profile_span('compute_str_encode:cudf_category', rows=len(column)):
            cat_col = column_cudf.astype('category')
        with profile_span('compute_str_encode:cudf_to_host', rows=len(column)):
            codes = cat_col.cat.codes.values_host
            categories = cat_col.cat.categories.to_pandas()
    else:
        # pandas实现
        with profile_span('compute_str_encode:pandas_category', rows=len(column)):
            cat_col_pd = column.astype('category')
            codes = cat_col_pd.cat.codes.values
            categories = cat_col_pd.cat.categories
    codes = codes.astype('int32')
    end = time.time()
    if debug:
        print(f'calculate encode:{(end - start) * 1000:.3f}ms')
    return codes, categories

def init_TCR_String(str_col: pd.Series, device, mode=None):
    """
    Initialize a TQP_String from a pandas Series.
    
    This function converts a pandas Series of strings into a TQP_String object
    optimized for tensor operations. It handles encoding and creates the
    necessary tensor structures for efficient string processing.
    
    Args:
        str_col (pd.Series): Pandas Series containing string data
        device (str): Device for storage
        mode (str): Processing mode (optional)
        
    Returns:
        TQP_String: Initialized string tensor object
    """
    str_num = str_col.shape[0]
    debug = _string_debug_enabled()
    start = time.time()
    with profile_span('init_TCR_String:lengths', rows=str_num):
        length_list = [len(i) for i in str_col.str.encode('utf-8')]
    if debug:
        print('get string:', time.time() - start)
    # concat string
    with profile_span('init_TCR_String:concat', rows=str_num):
        concatenated = str_col.str.cat(sep='')
    end1 = time.time()
    if debug:
        print('reduce string:', end1 - start)
    with profile_span('init_TCR_String:ascii_tensor', rows=str_num, bytes=len(concatenated)):
        ascii_array = np.frombuffer(concatenated.encode('utf-8'), dtype=np.uint8)
        ascii_array = torch.tensor(ascii_array, dtype=torch.uint8, device=device)
    end = time.time()
    if debug:
        print(ascii_array.numel())
        print('convert string:', end - end1)
    str_len = torch.tensor(length_list, device=device, dtype=torch.int32)
    assert str_len.sum() == ascii_array.numel()
    max_length = torch.max(str_len).item()
    if debug:
        print('max_length', max_length)
    if max_length < 256:
        str_len = str_len.to(torch.uint8)
    elif max_length < 32768:
        str_len = str_len.to(torch.int16)
    cum_length = torch.cumsum(str_len, dim=0)
    if mode == 'TQP':
        offset = torch.arange(cum_length[-1].item(), dtype=torch.int, device=device)
        bucket_id = torch.bucketize(offset, cum_length, right=True)
        offset -= (cum_length - str_len)[bucket_id]
        offset += bucket_id * max_length
        chars = torch.zeros(len(length_list) * max_length, dtype=torch.uint8, device=device)
        chars[offset] = ascii_array
        chars = chars.reshape(-1, max_length)
        str_string = TQP_String(max_length, char_arr=chars, length=str_len, str_num=str_num,
                                device=device)
    else:
        str_start = cum_length - str_len
        str_string = VarChar_String(str_len, str_start, ascii_array, device=device, str_num=str_num)

    return str_string

def init_TCR_String_test(str_col: pd.Series, device, mode=None):
    start = time.time()
    length_list = [len(i) for i in str_col.str.encode('utf-8')]
    print('get string:', time.time() - start)
    # concat string
    concatenated = str_col.str.cat(sep='')
    end1 = time.time()
    print('reduce string:', end1 - start)
    ascii_array = np.frombuffer(concatenated.encode('utf-8'), dtype=np.uint8)
    ascii_array = torch.tensor(ascii_array, dtype=torch.uint8, device=device)
    end = time.time()
    byte_count = ascii_array.numel()
    INT32_MAX = 2 ** 31
    str_len = torch.tensor(length_list, device=device, dtype=torch.int32)
    print('convert string:', end - end1)
    max_length = torch.max(str_len).item()
    print('=========string info')
    print(f'str_num:{str_col.shape[0]}')
    print(f'byte_counts{byte_count}')
    print(f'max/min/avg_byte_length:{max_length},{torch.min(str_len).item()},{byte_count/str_col.shape[0]}' )
    if max_length < 256:
        str_len = str_len.to(torch.uint8)
    elif max_length < 32768:
        str_len = str_len.to(torch.int16)
    cum_length = torch.cumsum(str_len, dim=0)
    if byte_count >= INT32_MAX:
        bucket_num = int((byte_count + INT32_MAX - 1) / INT32_MAX)
        bucket_size = (byte_count + bucket_num - 1) / bucket_num
        bucket_bound = torch.tensor([int(bucket_size * i) for i in range(1, 1 + bucket_num)], dtype=torch.int64,
                                    device=device)
        split_index = torch.bucketize(bucket_bound, cum_length, right=True).cpu().numpy()
        print(f'###cut:{split_index}')
        char_lb, str_lb = 0,0
        res = []
        for i in split_index:
            str_ub = str_lb + i
            char_ub = cum_length[str_ub]
            res.append(build_tcr_string(ascii_array[char_lb:char_ub], str_len[str_lb,str_ub], cum_length-str_lb, mode, device))
            char_lb, str_lb = char_ub, str_ub
        return res

    else:
        res = build_tcr_string(ascii_array, str_len, cum_length, mode, device)
    return res

def build_tcr_string(ascii_array, str_len, cum_length, mode, device):
    str_num = str_len.numel()
    if mode == 'TQP':
        max_length = str_len.max().item()
        offset = torch.arange(cum_length[-1].item(), dtype=torch.int, device=device)
        bucket_id = torch.bucketize(offset, cum_length, right=True)
        offset -= (cum_length - str_len)[bucket_id]
        offset += bucket_id * max_length
        chars = torch.zeros(str_len.numel() * max_length, dtype=torch.uint8, device=device)
        chars[offset] = ascii_array
        chars = chars.reshape(-1, max_length)
        str_string = TQP_String(max_length, char_arr=chars, length=str_len, str_num=str_num,
                                device=device)
    else:
        str_start = cum_length - str_len
        str_string = VarChar_String(str_len, str_start, ascii_array, device=device, str_num=str_num)
    return str_string


# ============================================================================
# GPUDirect Storage (GDS) 优化支持
# ============================================================================

def save_varchar_string(varchar_str: VarChar_String, base_path: str):
    """Persist a varchar payload as three ranges in the active table Arena."""
    from src.storage.io.raw_tensor import raw_tensor_arena_active, write_raw_tensor
    if not raw_tensor_arena_active():
        raise RuntimeError('varchar persistence requires an active table Arena')

    char_arr_path = os.path.join(base_path, 'char_arr.bin')
    char_arr_raw = write_raw_tensor(
        varchar_str.char_arr,
        char_arr_path,
        role='char_arr',
        source_array=getattr(varchar_str, '_char_arr_source', None),
    )
    str_length_raw_path = os.path.join(base_path, 'str_length.bin')
    str_start_raw_path = os.path.join(base_path, 'str_start.bin')
    str_length_raw = write_raw_tensor(varchar_str.str_length, str_length_raw_path, role='str_length')
    str_start_raw = write_raw_tensor(varchar_str.str_start, str_start_raw_path, role='str_start')
    metadata = {
        'str_num': varchar_str.str_num,
        'device': varchar_str.device,
        'char_arr_size': varchar_str.char_arr.numel(),
        'ID': varchar_str.ID if hasattr(varchar_str, 'ID') else None,
        'format_version': 'varchar_arena_v1',
        'raw_resources': {
            'str_length': str_length_raw,
            'str_start': str_start_raw,
            'char_arr': char_arr_raw,
        },
    }

    if save_debug_enabled():
        print(f'[ARENA] Saved VarChar_String to {base_path}')
    return metadata

def load_varchar_string(base_path: str, device: str = 'cuda:0',
                        metadata: Optional[dict] = None) -> VarChar_String:
    """Load one varchar payload from manifest-addressed Arena ranges."""
    if not isinstance(metadata, dict):
        raise ValueError('varchar Arena metadata must be provided inline')
    if metadata.get('format_version') != 'varchar_arena_v1':
        raise ValueError('unsupported varchar storage format')
    raw_resources = metadata.get('raw_resources')
    if not isinstance(raw_resources, dict):
        raise ValueError('varchar metadata missing raw_resources')

    names = ('str_length', 'str_start', 'char_arr')
    resources = {name: raw_resources.get(name) for name in names}
    for name, resource in resources.items():
        if not isinstance(resource, dict) or resource.get('format') != 'raw_tensor_arena':
            raise ValueError(f'varchar metadata requires Arena resource: {name}')

    from src.storage.io.raw_tensor import load_raw_tensor
    str_length = load_raw_tensor(base_path, resources['str_length'], device=device)
    str_start = load_raw_tensor(base_path, resources['str_start'], device=device)
    char_arr = load_raw_tensor(base_path, resources['char_arr'], device=device)
    expected_chars = int(metadata.get('char_arr_size', -1))
    if expected_chars < 0 or int(char_arr.numel()) != expected_chars:
        raise ValueError('varchar char_arr size does not match metadata')

    return VarChar_String(
        length=str_length,
        str_start=str_start,
        char_arr=char_arr,
        device=device,
        str_num=int(metadata['str_num']),
        ID=metadata.get('ID')
    )
