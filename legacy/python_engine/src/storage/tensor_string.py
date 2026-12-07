"""
Tensor String Operations for Efficient String Processing

This module provides comprehensive string processing capabilities optimized for
GPU/CPU execution using tensor operations. It includes implementations for
fixed-length and variable-length string data, supporting various string operations
such as comparison, pattern matching, and substring extraction.

The module is designed to handle large-scale string data efficiently using
PyTorch tensors and CUDA operations when available.
"""
import pickle

import pandas as pd
import abc
import os
import time
import config
import numpy as np
import torch
from src.storage.util import mask2index, index2mask
try:
    import cudf
except ImportError:
    cudf = None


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


_PROFILE_STRINGS = os.environ.get("TQEX_PROFILE_STRINGS") == "1"


def _phase_time(name: str, t0: float) -> float:
    """Print a phase duration when TQEX_PROFILE_STRINGS=1; always returns now."""
    if _PROFILE_STRINGS:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        print(f"[TQEX-STR] {name}: {(time.perf_counter() - t0) * 1000:.1f} ms", flush=True)
    return time.perf_counter()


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

    def to_device(self, device, non_blocking=True) -> 'TensorString':
        char_arr = self.char_arr.to(device, non_blocking=non_blocking)
        str_len = self.str_len.to(device, non_blocking=non_blocking)
        return TQP_String(self.max_length, str_len, char_arr, self.device, self.ID)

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
        str_idx = torch.arange(str_num, device=self.device)
        char_arr = self.char_arr.view(-1)
        valid_mask = torch.zeros(str_num, dtype=torch.bool, device=self.device)
        active_mask = torch.ones(str_num, dtype=torch.bool, device=self.device)
        pattern_idx = torch.zeros_like(starts, dtype=torch.int32)
        res_start = torch.ones_like(starts)
        i = 0
        total_finish_count = 0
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

    def __init__(self, length, str_start, char_arr, device, str_num, ID=None, char_length=None):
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
        super().__init__(str_num, char_arr, device, ID)
        self.str_length = length
        self.str_start = str_start
        # Optional per-string Unicode character counts (UTF-8 bytes minus
        # continuation bytes), precomputed at load time so char_length() is a
        # table lookup instead of a full-buffer scan.
        self.str_char_length = char_length

    @staticmethod
    def merge(cols: ['VarChar_String']) -> 'TensorString':
        device = cols[0].device
        char_arr_list = []
        str_start_list = []
        str_len_list = []
        for col in cols:
            char_arr_list.append(col.char_arr)
            str_start_list.append(col.str_start)
            str_len_list.append(col.str_len)
        char_arr_length_list = [char_arr.numel() for char_arr in char_arr_list]
        prefix = char_arr_length_list[0]
        for i in range(1, len(str_start_list)):
            char_arr_list[i] += prefix
            prefix += char_arr_length_list[i]
        char_arr = torch.cat(char_arr_list, dim=0)
        str_start = torch.cat(str_start_list, dim=0)
        str_len = torch.cat(str_len_list, dim=0)
        total_str_num = sum([col.str_num for col in cols])
        return VarChar_String(str_len, str_start, char_arr, device, str_num=total_str_num)

    def memory_occupation(self) -> int:
        total_memory_occupation = super().memory_occupation()
        total_memory_occupation += get_tensor_occupation(self.str_length)
        total_memory_occupation += get_tensor_occupation(self.str_start)
        return total_memory_occupation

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
        next_str_start, next_char_arr = self.__extract_substrings(str_start, str_length)
        return VarChar_String(str_length, next_str_start, next_char_arr, self.device, index.numel())

    def apply_mask(self, mask) -> 'VarChar_String':
        str_length = self.str_length[mask]
        str_start = self.str_start[mask]
        next_str_start, next_char_arr = self.__extract_substrings(str_start, str_length)
        return VarChar_String(str_length, next_str_start, next_char_arr, self.device, str_start.numel())

    def clone(self) -> 'VarChar_String':
        return VarChar_String(self.str_length, self.str_start, self.char_arr, self.device, self.str_num,
                              self.ID)

    def fixed_offset_number(self, offsets, weights=None, index: torch.Tensor = None) -> torch.Tensor:
        """
        Read fixed-position ASCII digits and convert them to an integer tensor.

        This is intended for schema-guaranteed fixed timestamp strings such as
        CHAR(19) in the form YYYY-MM-DD HH:MM:SS.
        """
        str_start = self.str_start if index is None else self.str_start[index]
        offsets = torch.tensor(offsets, dtype=str_start.dtype, device=self.device)
        idx = str_start.view(-1, 1) + offsets.view(1, -1)
        digits = self.char_arr[idx].to(torch.int64) - ord("0")
        if weights is None:
            return digits
        weights = torch.tensor(weights, dtype=torch.int64, device=self.device)
        return torch.sum(digits * weights.view(1, -1), dim=1)

    def fixed_timestamp_part(self, part: str, index: torch.Tensor = None) -> torch.Tensor:
        timestamp_fields = {
            "year": ([0, 1, 2, 3], [1000, 100, 10, 1]),
            "month": ([5, 6], [10, 1]),
            "day": ([8, 9], [10, 1]),
            "hour": ([11, 12], [10, 1]),
            "minute": ([14, 15], [10, 1]),
            "second": ([17, 18], [10, 1]),
            "sec": ([17, 18], [10, 1]),
        }
        if part not in timestamp_fields:
            raise NotImplementedError(f"Unsupported timestamp part: {part}")
        offsets, weights = timestamp_fields[part]
        return self.fixed_offset_number(offsets, weights, index=index)

    def fixed_timestamp_minute_bucket(self, index: torch.Tensor = None) -> torch.Tensor:
        return self.fixed_offset_number(
            [0, 1, 2, 3, 5, 6, 8, 9, 11, 12, 14, 15],
            [
                100000000000,
                10000000000,
                1000000000,
                100000000,
                10000000,
                1000000,
                100000,
                10000,
                1000,
                100,
                10,
                1,
            ],
            index=index,
        )

    def hash_encode(self) -> torch.Tensor:
        length = self.str_length.to(torch.int64)
        if self.str_num == 0:
            return torch.empty(0, dtype=torch.int64, device=self.device)
        total_length = torch.sum(length)
        encode = length * 1000003
        cum_length = torch.cumsum(length, dim=0)
        offset = torch.arange(total_length, dtype=torch.int64, device=self.device)
        bucket_id = torch.bucketize(offset, cum_length, right=True)
        string_begin = cum_length - length
        pos = offset - string_begin[bucket_id]
        char_idx = self.str_start.to(torch.int64)[bucket_id] + pos
        chars = self.char_arr[char_idx].to(torch.int64) + 1
        weights = (pos + 1) * 1099511628211
        encode.scatter_add_(dim=0, index=bucket_id, src=chars * weights)
        return encode

    def extract_clickbench_referer_domain(self, index: torch.Tensor = None) -> 'VarChar_String':
        phase = time.perf_counter()
        base_start = self.str_start if index is None else self.str_start[index]
        length = self.str_length if index is None else self.str_length[index]
        base_start = base_start.to(torch.int64)
        length = length.to(torch.int64)
        str_num = length.numel()
        if str_num == 0:
            empty = torch.empty(0, dtype=torch.int32, device=self.device)
            return VarChar_String(empty, empty, torch.empty(0, dtype=self.dtype, device=self.device),
                                  self.device, 0)

        # Grab the first 8 bytes of every row in a single gather (positions past
        # the string end are clamped; the length guards below make the values
        # irrelevant). This replaces eight separate byte_at() gathers, which
        # dominated the extraction cost on 5M-row inputs.
        rel8 = torch.arange(8, dtype=torch.int64, device=self.device).view(1, -1)
        safe_len = torch.clamp(length - 1, min=0).view(-1, 1)
        idx8 = (base_start.view(-1, 1) + torch.minimum(rel8, safe_len)).clamp(max=self.char_arr.numel() - 1)
        if self.char_arr.numel() < 2 ** 31:
            idx8 = idx8.to(torch.int32)
        chars8 = self.char_arr[idx8]

        is_http = (
            (length >= 7)
            & (chars8[:, 0] == ord("h"))
            & (chars8[:, 1] == ord("t"))
            & (chars8[:, 2] == ord("t"))
            & (chars8[:, 3] == ord("p"))
            & (chars8[:, 4] == ord(":"))
            & (chars8[:, 5] == ord("/"))
            & (chars8[:, 6] == ord("/"))
        )
        is_https = (
            (length >= 8)
            & (chars8[:, 0] == ord("h"))
            & (chars8[:, 1] == ord("t"))
            & (chars8[:, 2] == ord("t"))
            & (chars8[:, 3] == ord("p"))
            & (chars8[:, 4] == ord("s"))
            & (chars8[:, 5] == ord(":"))
            & (chars8[:, 6] == ord("/"))
            & (chars8[:, 7] == ord("/"))
        )
        has_scheme = torch.logical_or(is_http, is_https)
        scheme_len = torch.where(is_https, torch.full_like(length, 8), torch.full_like(length, 7))
        domain_start = torch.where(has_scheme, scheme_len, torch.zeros_like(length))
        phase = _phase_time("extract.scheme", phase)

        www_pos = domain_start
        enough_www = length >= (www_pos + 4)
        has_www = (
            enough_www
            & (self.char_arr[base_start + www_pos] == ord("w"))
            & (self.char_arr[base_start + www_pos + 1] == ord("w"))
            & (self.char_arr[base_start + www_pos + 2] == ord("w"))
            & (self.char_arr[base_start + www_pos + 3] == ord("."))
        )
        # First '/' at/after the scheme end bounds the candidate host. Unlike
        # the old code the search starts at domain_start (not after www.),
        # because the regex (?:www\.)?([^/]+) backtracks: for 'http://www./x'
        # the 'www.' prefix is NOT consumed and the capture group yields 'www.'.
        # searchsorted keeps memory O(number of slashes) instead of expanding a
        # full per-byte arange over the whole buffer (which OOMs on large data).
        slash_abs = (self.char_arr == ord("/")).nonzero().view(-1).to(torch.int32)
        ds_abs = (base_start + domain_start).to(torch.int32)
        if slash_abs.numel() > 0:
            idx = torch.searchsorted(slash_abs, ds_abs, right=False)
            valid = idx < slash_abs.numel()
            slash_pos = torch.where(
                valid,
                slash_abs[idx.clamp(max=slash_abs.numel() - 1)] - base_start,
                length,
            )
        else:
            slash_pos = length.clone()
        phase = _phase_time("extract.slash", phase)

        # RE2 (DuckDB) default: '.' does not match '\n' and '$' anchors only at
        # the very end, so any string containing a newline fails `.*$` and the
        # whole regexp (REGEXP_REPLACE then returns the original string).
        has_newline = torch.zeros(str_num, dtype=torch.bool, device=self.device)
        nl_abs = (self.char_arr == ord("\n")).nonzero().view(-1).to(torch.int32)
        if nl_abs.numel() > 0:
            row_of_nl = torch.searchsorted(base_start.to(torch.int32), nl_abs, right=True) - 1
            has_newline[row_of_nl.clamp(min=0)] = True
        phase = _phase_time("extract.newline", phase)

        # Consume 'www.' only when a non-empty host follows it; otherwise the
        # regex captures 'www.' itself as the host.
        skip_www = has_www & (slash_pos > domain_start + 4)
        host_start = torch.where(skip_www, domain_start + 4, domain_start)
        # Regex requires at least one host character before '/' ([^/]+).
        matched = has_scheme & (slash_pos < length) & (slash_pos > host_start) & torch.logical_not(has_newline)
        result_rel_start = torch.where(matched, host_start, torch.zeros_like(length))
        result_length = torch.where(matched, slash_pos - host_start, length)
        # Keep absolute positions into the original buffer instead of compacting
        # 5M substrings into a fresh buffer here; the dictionary encoder compacts
        # only the final category rows, which is orders of magnitude cheaper.
        _phase_time("extract.compact", phase)
        return VarChar_String(result_length.to(torch.int32), base_start + result_rel_start, self.char_arr,
                              self.device, str_num)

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

    def ne(self, pattern: str) -> torch.Tensor:
        # parse pattern
        str_len = len(pattern)
        pattern = [ord(char) for char in pattern]
        str_tensor = torch.tensor(pattern, dtype=self.dtype, device=self.device)
        # Strings whose length differs from the pattern are unequal by definition.
        result = self.str_length != str_len
        # Only same-length strings need a character-wise comparison.
        valid_mask = self.str_length == str_len
        valid_idx = valid_mask.nonzero().view(-1)
        str_start = self.str_start[valid_idx]
        # compare
        chars = self.__get_fixed_length_substring(str_start, str_len)
        mask = (chars != str_tensor)
        result_mask = torch.any(mask, dim=1)
        result[valid_idx] = result_mask
        return result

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
            dtype = torch.int32 if length <= 4 else torch.int64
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

    def get_pd_string(self, index: torch.Tensor = None)-> pd.Series:
        if index is not None:
            length = self.str_length[index]
            str_start = self.str_start[index]
        else:
            length = self.str_length
            str_start = self.str_start
        length = length.cpu().numpy().astype(np.int64)
        str_start = str_start.cpu().numpy().astype(np.int64)
        char_arr = self.char_arr.cpu().numpy()
        res = []
        for start, size in zip(str_start, length):
            string = bytes(char_arr[start:start + size].tolist()).decode('utf-8', errors='replace')
            res.append(string)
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
        # Lengths may be stored as uint8/int16 (compact short strings); promote
        # to int64 so cumsum cannot wrap and repeat_interleave accepts the reps.
        length = length.to(torch.int64)
        cum_length = torch.cumsum(length, dim=0)
        next_str_start = cum_length - length
        total = int(cum_length[-1]) if length.numel() else 0
        # Keep the offset tensor 32-bit whenever the concatenated buffer fits,
        # which halves the index traffic of the compaction gather.
        source_len = (char_arr if char_arr is not None else self.char_arr).numel()
        index_dtype = torch.int32 if total < 2 ** 31 and source_len < 2 ** 31 else torch.int64
        offset = torch.arange(total, dtype=index_dtype, device=self.device)
        bucket_id = torch.repeat_interleave(torch.arange(length.numel(), dtype=torch.int32, device=self.device),
                                            length)
        offset = offset - next_str_start[bucket_id].to(index_dtype) + start[bucket_id].to(index_dtype)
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

    def contains(self, pattern: str) -> torch.Tensor:
        # Match against the UTF-8 byte representation (the TCR buffer stores UTF-8
        # bytes, so per-character ord() would silently corrupt non-ASCII patterns).
        pattern_bytes = pattern.encode("utf-8")
        str_len = len(pattern_bytes)
        if str_len == 0:
            return torch.ones(self.str_num, dtype=torch.bool, device=self.device)
        str_tensor = torch.tensor(list(pattern_bytes), dtype=self.dtype, device=self.device)

        valid_mask = self.str_length >= str_len
        valid_idx = valid_mask.nonzero().view(-1)
        if valid_idx.numel() == 0:
            return torch.zeros(self.str_num, dtype=torch.bool, device=self.device)

        # Enumerate every start position of every sufficiently long string.
        n_starts = self.str_length[valid_idx].to(torch.int64) - str_len + 1
        row_ids = torch.repeat_interleave(valid_idx, n_starts)
        within_row = torch.arange(row_ids.shape[0], dtype=torch.int64, device=self.device)
        within_row = within_row - torch.repeat_interleave(
            torch.cumsum(n_starts, dim=0) - n_starts, n_starts
        )
        abs_starts = self.str_start.to(torch.int64)[row_ids] + within_row

        offsets = abs_starts.view(-1, 1) + torch.arange(str_len, dtype=torch.int64, device=self.device).view(1, -1)
        chars = self.char_arr[offsets.view(-1)].view(-1, str_len)
        matched = torch.all(chars == str_tensor, dim=1)

        found = torch.zeros(self.str_num, dtype=torch.int64, device=self.device)
        found.scatter_add_(0, row_ids, matched.to(torch.int64))
        return found > 0


def tcr_string_encode(tcr: 'VarChar_String') -> ('VarChar_String', torch.Tensor):
    """
    [GPU] Exact dictionary encoding of a compact TCR string column, entirely on device.

    Returns a (categories, encode) pair:
      - categories is a VarChar_String holding the unique strings in byte-wise
        lexicographic order (which equals codepoint order for UTF-8);
      - encode[i] (int32) is the category index of row i.

    This replaces the old CPU path (get_pd_string + pandas/cudf/numpy) used by
    REGEXP_REPLACE domain extraction. It is exact: rows are ordered by their
    bytes through stable radix passes over 7-byte chunks (no hashing), so
    distinct strings never collide, and the category order is truly
    lexicographic (required by encode-based sort / topk / string MIN-MAX).
    """
    device = tcr.device
    phase = time.perf_counter()
    str_num = tcr.str_num
    if str_num == 0:
        empty = torch.empty(0, dtype=torch.int32, device=device)
        return VarChar_String(empty, empty, tcr.char_arr, device, 0), empty
    if str_num == 1:
        ones = torch.zeros(1, dtype=torch.int32, device=device)
        return tcr.clone(), ones

    str_start = tcr.str_start.to(torch.int64)
    str_length = tcr.str_length.to(torch.int64)
    max_len = int(str_length.max())
    buffer_len = tcr.char_arr.numel()
    index_dtype = torch.int32 if buffer_len < 2 ** 31 else torch.int64

    # order: current lexicographic permutation of row ids (original row space).
    order = torch.arange(str_num, dtype=torch.int64, device=device)
    # group: id of the content prefix processed so far (original row space).
    # Ids are not kept dense during the rounds (fresh ids are minted as classes
    # split); a single densification pass at the end restores 0..g-1 in sorted
    # order. Keeping this O(subset) per round is what makes hundreds of rounds
    # cheap when a few very long duplicate strings stay ambiguous.
    group = torch.zeros(str_num, dtype=torch.int64, device=device)

    # 7 bytes per chunk: the byte value is shifted by +1 (sentinel 0 sorts
    # before any byte), and 256 << 48 is still within int64, so byte-wise
    # lexicographic order maps to plain ascending int64 comparison.
    offsets = torch.arange(7, dtype=torch.int64, device=device)
    shifts = torch.tensor([48, 40, 32, 24, 16, 8, 0], dtype=torch.int64, device=device)
    num_chunks = (max_len + 6) // 7

    # Round state: the sub set of rows that are still ambiguous (same content
    # prefix so far). Initially all rows form one block; afterwards only rows
    # inside classes of size > 1 with content extending past the processed
    # prefix are kept, so later rounds sort a rapidly shrinking subset.
    sub_order = order
    block_start = torch.zeros(1, dtype=torch.int64, device=device)  # positions in `order`
    block_len = torch.tensor([str_num], dtype=torch.int64, device=device)
    next_free_id = torch.zeros((), dtype=torch.int64, device=device)
    # Rows whose class has already been checked for exact duplicates (checked
    # classes that were not dropped are mixed and must be resolved by rounds).
    checked = torch.zeros(str_num, dtype=torch.bool, device=device)

    for c in range(num_chunks):
        base = c * 7
        # (m, 7) byte positions of chunk c for the sub rows; positions past the
        # string end use a sentinel (0) that sorts before any real byte.
        sub_len = str_length[sub_order]
        pos = str_start[sub_order].view(-1, 1) + (offsets + base).view(1, -1)
        valid = offsets.view(1, -1) < (sub_len - base).clamp(min=0).view(-1, 1)
        chars = tcr.char_arr[pos.to(index_dtype).clamp(max=buffer_len - 1)]
        word = torch.zeros(sub_order.numel(), dtype=torch.int64, device=device)
        for j in range(7):
            col = chars[:, j].to(torch.int64) + 1
            col = col * valid[:, j].to(torch.int64)
            word |= col << shifts[j]

        # Dense remap of the sub rows' current ids (non-decreasing along order).
        g = group[sub_order]
        dense_g = torch.zeros_like(g)
        if g.numel() > 1:
            dense_g[1:] = torch.cumsum(g[1:] != g[:-1], dim=0)

        # Lexicographic (dense_g, word) order via two stable sorts: least
        # significant key first (chunk word), then the class id.
        k = word
        _, p = torch.sort(k, stable=True)
        sub_order = sub_order[p]
        sub_len = sub_len[p]
        k = k[p]
        dense_g = dense_g[p]
        _, p = torch.sort(dense_g, stable=True)
        sub_order = sub_order[p]
        sub_len = sub_len[p]
        k = k[p]
        dense_g = dense_g[p]

        # Write the sorted sub rows back into their old block ranges (in place;
        # the write positions are disjoint block ranges and the source values
        # were already materialized into sub_order).
        first = torch.cumsum(block_len, dim=0) - block_len
        within = torch.arange(sub_order.numel(), dtype=torch.int64, device=device)
        within = within - torch.repeat_interleave(first, block_len)
        dest = block_start[dense_g] + within
        order[dest] = sub_order

        # Classes are (dense_g, word) runs along the sorted sub arrangement.
        class_boundary = torch.ones(1, dtype=torch.bool, device=device)
        if sub_order.numel() > 1:
            class_boundary = torch.cat(
                [class_boundary, (dense_g[1:] != dense_g[:-1]) | (k[1:] != k[:-1])]
            )
        class_id = torch.cumsum(class_boundary.to(torch.int64), dim=0) - 1

        # Fresh globally-unique ids for every class; densification happens once
        # at the end, so this round stays O(subset).
        group.scatter_(0, sub_order, class_id + next_free_id)
        next_free_id.add_(class_id[-1] + 1)

        # Class sizes and max lengths -> next round's active subset.
        counts = torch.bincount(class_id)
        max_len_per_class = torch.zeros(counts.shape[0], dtype=torch.int64, device=device)
        max_len_per_class.scatter_reduce_(
            0, class_id, sub_len, reduce="amax", include_self=False
        )
        active = (counts > 1) & (max_len_per_class > base + 7)
        # Exact-duplicate classes are present from the very first rounds, so the
        # full-length check only needs to run early and once per class. Only
        # long classes (> 56 bytes) are worth checking; short duplicates are
        # resolved by the rounds within a few chunks anyway. Mixed classes
        # (near duplicates) must still be resolved by the rounds themselves.
        if c < 8 and bool(active.any()):
            first_of_class = torch.cat(
                [torch.zeros(1, dtype=torch.int64, device=device), torch.cumsum(counts, dim=0)]
            )[:-1]
            long_class = max_len_per_class > 56
            sub_mask = active[class_id] & long_class[class_id] & ~checked[sub_order]
            max_active_len = int(max_len_per_class[active & long_class].max()) if bool((active & long_class).any()) else 0
            if max_active_len and int(sub_mask.sum()) * max_active_len <= 300_000_000:
                act_class = class_id[sub_mask]
                act_sub = sub_order[sub_mask]
                act_len = sub_len[sub_mask]
                rep_full = sub_order[first_of_class].repeat_interleave(counts)
                rep_rows = rep_full[sub_mask]
                rep_len = str_length[rep_rows]
                # Chunked full-length comparison against the class
                # representative: a class whose rows are all identical can
                # never split, so finalize it and skip the remaining rounds.
                row_ok = torch.ones(act_sub.numel(), dtype=torch.bool, device=device)
                CHUNK = 64
                for start in range(0, max_active_len, CHUNK):
                    end = min(start + CHUNK, max_active_len)
                    cols = torch.arange(start, end, dtype=torch.int64, device=device).view(1, -1)
                    row_idx = (str_start[act_sub].view(-1, 1) + cols).clamp(max=buffer_len - 1)
                    rep_idx = (str_start[rep_rows].view(-1, 1) + cols).clamp(max=buffer_len - 1)
                    valid_row = cols < act_len.view(-1, 1)
                    valid_rep = cols < rep_len.view(-1, 1)
                    equal = (valid_row == valid_rep) & (tcr.char_arr[row_idx] == tcr.char_arr[rep_idx])
                    row_ok = row_ok & torch.all(equal, dim=1)
                    if not bool(row_ok.any()):
                        break
                checked[act_sub] = True
                nondup = (~row_ok).to(torch.int64)
                class_nondup = torch.zeros(counts.shape[0], dtype=torch.int64, device=device)
                class_nondup.scatter_add_(0, act_class, nondup)
                checked_here = torch.zeros(counts.shape[0], dtype=torch.bool, device=device)
                checked_here[act_class] = True
                # Drop classes where every row matches the representative.
                active = active & ((~checked_here) | (class_nondup > 0))
        if not bool(active.any()):
            break
        sub_mask = active[class_id]
        sub_order = sub_order[sub_mask]
        first_of_class = torch.cat(
            [torch.zeros(1, dtype=torch.int64, device=device), torch.cumsum(counts, dim=0)]
        )[:-1]
        block_start = dest[first_of_class][active]
        block_len = counts[active]
        phase = _phase_time(f"encode.round{c}", phase)

    # Densify the (possibly sparse) ids along the final sorted order.
    g_ord = group[order]
    boundary = torch.ones(1, dtype=torch.bool, device=device)
    if str_num > 1:
        boundary = torch.cat([boundary, g_ord[1:] != g_ord[:-1]])
    dense_seq = torch.cumsum(boundary.to(torch.int64), dim=0) - 1
    group.scatter_(0, order, dense_seq)
    encode = group.to(torch.int32)

    # Representative row of each category = first occurrence in sorted order.
    rep = order[boundary.nonzero().view(-1)]

    # Compact only the category rows into a fresh buffer (the extracted column
    # keeps absolute positions into the source buffer, so materializing a full
    # 5M-row copy is avoided; the category buffer is orders of magnitude smaller).
    rep_len = tcr.str_length[rep].to(tcr.str_length.dtype)
    rep_start = tcr.str_start[rep].to(tcr.str_start.dtype)
    if rep_len.numel():
        cat_start, cat_chars = tcr._VarChar_String__extract_substrings(
            rep_start.to(torch.int64), rep_len.to(torch.int64)
        )
    else:
        cat_start = rep_start
        cat_chars = tcr.char_arr[:0]
    categories = VarChar_String(rep_len, cat_start, cat_chars, device, rep.numel())
    _phase_time("encode.total", phase)
    return categories, encode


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
    if torch.cuda.is_available() and cudf is not None:
        print('cudf accelerated:')
        # cuDF implementation
        column_cudf = cudf.from_pandas(column)
        cat_col = column_cudf.astype('category')
        codes = cat_col.cat.codes.values_host
        categories = cat_col.cat.categories.to_pandas()
    else:
        # pandas实现
        cat_col_pd = column.astype('category')
        codes = cat_col_pd.cat.codes.values
        categories = cat_col_pd.cat.categories
    codes = codes.astype('int32')
    # Sort categories lexicographically so the integer encode order matches the
    # string order. This makes encode-based sort/topk and group MIN/MAX on string
    # columns semantically correct (encode == TCR row index must also hold, which
    # callers guarantee by building the TCR from the returned categories).
    if not isinstance(categories, pd.Index):
        categories = pd.Index(categories)
    order = np.argsort(categories.astype(str).values, kind='stable')
    categories = categories[order]
    remap = np.empty(len(order), dtype=np.int32)
    remap[order] = np.arange(len(order), dtype=np.int32)
    codes = remap[codes]
    end = time.time()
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
    start = time.time()
    length_list = [len(i) for i in str_col.str.encode('utf-8')]
    char_len_list = [len(s) for s in str_col]
    print('get string:', time.time() - start)
    # concat string
    concatenated = str_col.str.cat(sep='')
    end1 = time.time()
    print('reduce string:', end1 - start)
    ascii_array = np.frombuffer(concatenated.encode('utf-8'), dtype=np.uint8)
    ascii_array = torch.tensor(ascii_array, dtype=torch.uint8, device=device)
    end = time.time()
    print(ascii_array.numel())
    print('convert string:', end - end1)
    str_len = torch.tensor(length_list, device=device, dtype=torch.int32)
    assert str_len.sum() == ascii_array.numel()
    max_length = torch.max(str_len).item()
    print('max_length', max_length)
    if max_length < 256:
        str_len = str_len.to(torch.uint8)
    elif max_length < 32768:
        str_len = str_len.to(torch.int16)
    cum_length = torch.cumsum(str_len, dim=0)
    if config.mode == 'TQP' or mode == 'TQP':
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
        str_char_length = torch.tensor(char_len_list, dtype=torch.int32, device=device)
        str_string = VarChar_String(
            str_len,
            str_start,
            ascii_array,
            device=device,
            str_num=str_num,
            char_length=str_char_length,
        )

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
    if config.mode == 'TQP' or mode == 'TQP':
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


if __name__ == '__main__':
    def test_cases(tcr_string, tqp_string):
        assert torch.allclose(tcr_string.eq('special'), tqp_string.eq('special'))
        assert torch.allclose(tcr_string.prefix('special'), tqp_string.prefix('special'))
        assert torch.allclose(tcr_string.suffix('special'), tqp_string.suffix('special'))
        assert torch.allclose(tcr_string.like('%special%deposit%'), tqp_string.like('%special%deposit%'))
        assert torch.allclose(tcr_string.isin(['special', 'deposit']), tqp_string.isin(['special', 'deposit']))


    with open('/tmp/pycharm_project_76/storage/TPCH-1/ORDERS.tt', 'rb') as f:
        tensor_table = pickle.load(f)
    o_comment = tensor_table.get_column_by_id('O_COMMENT')
    for i in range(1):
        start = time.time()
        # mask = str_col == 'LARGE BRUSHED BRASS'
        np_mask = o_comment.pd_series.str.contains('.*special.*deposits.*')
        end = time.time()
        print(end - start)
    print(np.sum(np_mask))
    tensor_str = o_comment.data
    # %special%deposit%
    for i in range(30):
        start = time.time()
        mask = tensor_str.like('%special%deposit%')
        torch.cuda.synchronize()
        end = time.time()
        print(end - start)
    print(torch.sum(mask))
    print('=================================')
    # pd_string = pd.Series(['aspecial','adspecsacc'])
    pd_series = o_comment.pd_series
    TQP_str = init_TCR_String(pd_series, device='cuda', )
    for i in range(10):
        start = time.time()
        mask = TQP_str.like('%special%deposit%')
        torch.cuda.synchronize()
        end = time.time()
        print(end - start)
    print(torch.sum(mask))
    test_cases(tensor_str, TQP_str)
    # pd_string = pd_string[mask.cpu().numpy()][:1]
    #
    # tensor_str = init_TCR_String(pd_string, device='cuda')
    # mask = tensor_str.like('%special%')
    # import cudf
    # series = cudf.Series(str_col.pd_string)
    # for i in range(30):
    #     start = time.time()
    #     mask = series.str.like('%special%deposit%')
    #     end = time.time()
    #     print(end - start)
