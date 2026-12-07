"""
Utility Functions for Data Operations

This module provides utility functions for data manipulation and type conversion
operations used throughout the storage system. It includes functions for
tensor operations, data type detection, and data structure manipulation.
"""

import torch
import pandas as pd
import numpy as np

from src.native import libtorch_backend
from src.storage.datatype import DataType

# Maximum value for int32 to determine appropriate data types
INT32_LIMIT = 2 ^ 32 - 1


def mask2index(mask: torch.Tensor, dtype=None) -> torch.Tensor:
    """
    Convert a boolean mask to indices of True values.
    
    Args:
        mask (torch.Tensor): Boolean tensor mask
        dtype: Data type for indices (not used in current implementation)
        
    Returns:
        torch.Tensor: Indices where mask is True
    """
    # Alternative implementation using arange (commented out for performance)
    # if dtype is None:
    #     dtype = torch.int32 if mask.numel() < INT32_LIMIT else torch.int64
    # tmp = torch.arange(mask.numel(), device=mask.device, dtype=dtype)
    # return tmp[mask]
    return libtorch_backend.filter_indices(mask)


def index2mask(index: torch.Tensor, mask_length: int) -> torch.Tensor:
    """
    Convert indices to a boolean mask.
    
    Args:
        index (torch.Tensor): Indices to mark as True
        mask_length (int): Length of the resulting mask
        
    Returns:
        torch.Tensor: Boolean mask with True at specified indices
    """
    tmp = torch.zeros(mask_length, device=index.device, dtype=torch.bool)
    tmp[index] = True
    return tmp


def split_pd_series(pd_series: pd.Series, split):
    """
    Split a pandas Series into multiple parts based on split sizes.
    
    Args:
        pd_series (pd.Series): Pandas Series to split
        split: List of sizes for each split
        
    Returns:
        list: List of split Series objects
    """
    split_indices = np.cumsum(split)[:-1]  # Exclude the last cumulative sum
    res = [split_indices[:split_indices[0]]]
    for i in range(1, len(split_indices)):
        res.append(pd_series[split_indices[i - 1]:split_indices[i]])
    return res


def merge_buffer(buffer_list: list[(torch.Tensor, int)], length_list: list[int], device) -> torch.Tensor:
    """
    Merge buffer tensors from multiple sources.
    
    This function combines buffer tensors from different sources, handling
    cases where some buffers might be None by creating default indices.
    
    Args:
        buffer_list (list): List of (buffer_tensor, length) tuples
        length_list (list): List of lengths for each buffer
        device: Device where tensors should be created
        
    Returns:
        torch.Tensor: Merged buffer tensor or None if no buffers exist
    """
    contains_buffer = False
    for buffer in buffer_list:
        contains_buffer = (buffer is not None) or contains_buffer
    if contains_buffer:
        buffer_list = []
        for buffer, length in zip(buffer_list, length_list):
            if buffer is not None:
                buffer_list.append(buffer)
            else:
                buffer_list.append(torch.arange(length, device=device, dtype=torch.int32))
        buffer = torch.cat(buffer_list)
    else:
        buffer = None
    return buffer


def append_zeros_to_the_tail(tensor: torch.Tensor, zero_num) -> torch.Tensor:
    """
    Append zeros to the end of a tensor.
    
    Args:
        tensor (torch.Tensor): Input tensor
        zero_num (int): Number of zeros to append
        
    Returns:
        torch.Tensor: Tensor with zeros appended
    """
    return torch.cat((tensor, torch.zeros(zero_num, dtype=tensor.dtype, device=tensor.device)))


def append_ones_to_the_tail(tensor: torch.Tensor, zero_num) -> torch.Tensor:
    """
    Append ones to the end of a tensor.
    
    Args:
        tensor (torch.Tensor): Input tensor
        zero_num (int): Number of ones to append
        
    Returns:
        torch.Tensor: Tensor with ones appended
    """
    return torch.cat((tensor, torch.ones(zero_num, dtype=tensor.dtype, device=tensor.device)))


def get_datatype_from_tensor(tensor: torch.Tensor) -> DataType:
    """
    Determine the DataType enum value from a PyTorch tensor's dtype.
    
    Args:
        tensor (torch.Tensor): Input tensor
        
    Returns:
        DataType: Corresponding DataType enum value
        
    Raises:
        ValueError: If the tensor dtype is not supported
    """
    dtype = tensor.dtype
    if dtype == torch.int64 or dtype == torch.int32:
        return DataType.int
    elif dtype == torch.float32 or dtype == torch.float64:
        return DataType.float
    else:
        raise ValueError(f"Unsupported dtype {dtype}")
