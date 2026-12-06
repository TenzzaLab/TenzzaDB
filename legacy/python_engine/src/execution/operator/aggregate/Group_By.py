"""
Group By Module

This module implements the GROUP BY operation for SQL aggregation queries.
It provides efficient grouping algorithms with support for multi-column keys,
custom sorting orders, and optimized encoding strategies.
"""

from src.storage import Table, Column
import config
import time
import torch
from src.storage.tensor_string import _phase_time


def group_by(table: Table, group_by: [Column], descend_flags: [bool] = None,
             enable_encode: bool = False):
    """
    Perform GROUP BY operation on a table.
    
    This function groups table rows based on the specified columns and returns
    grouping information needed for subsequent aggregation operations. It supports
    two main strategies: radix sort-based grouping and multi-column encoding.
    
    Args:
        table (Table): The table to be grouped
        group_by (List[Column]): List of columns to group by (group keys)
        descend_flags (List[bool], optional): Descending flags for each group key column.
                                            Allows fusion with ORDER BY operations
        enable_encode (bool): Whether to use multi-column encoding optimization.
                            If False, uses radix sort-based approach
                            
    Returns:
        Tuple containing:
        - group_num (int): Total number of distinct groups
        - inverse (Tensor): Group ID (0 to group_num-1) for each row
        - sorted_index (Tensor): Permuted indices of rows after sorting
        - counts (Tensor): Number of rows in each group
        - encode (Tensor): Encoded value representing each group
        - select_id (Tensor): Representative row ID for each group to retrieve
                             original group key values
    """

    # Choose grouping algorithm based on configuration and optimization settings
    if not enable_encode or config.disable_agg_opt or config.mode == 'TQP':
        # Use radix sort-based grouping algorithm
        # TODO: Fix potential bugs in this implementation
        phase = time.perf_counter()
        
        # Convert column names to Column objects if needed
        if isinstance(group_by[0], str):
            group_by = [table.get_column_by_id(name) for name in group_by]
            
        # Sort table rows based on group key columns
        sorted_index = table.radix_sort(group_by, descend_flags)
        phase = _phase_time("groupby.radix_sort", phase)
        
        # Concatenate group key values and apply sorting
        val = torch.cat([column.get_data().view(1, -1) for column in group_by], dim=0)
        sorted_val = torch.index_select(val, dim=1, index=sorted_index)
        
        # Find unique groups and their properties
        unique_val, inverse, counts = torch.unique_consecutive(sorted_val, return_inverse=True,
                                                               return_counts=True, dim=1)
        _phase_time("groupby.unique", phase)
        group_num = unique_val.shape[1].item()
        
        # Select representative row for each group to extract original group keys
        select_id = torch.zeros(group_num, dtype=torch.int64, device=table.device).scatter_(
            dim=0, index=inverse, src=sorted_index)
        encode = unique_val
        
    else:
        overflow_flag = table.check_overflow(cols=group_by)
        # print(f'[INFO] {group_by}, {overflow_flag}')
        # Use optimized multi-column encoding algorithm
        if overflow_flag:
            group_id, group_num, sorted_index, counts =table.radix_sort_group_by_encode(group_by, descend_flags)
            encode = None
        else:
            # Encode multiple columns into single values
            codes, max_code = table.multi_column_encoding(group_by, descend_flags=descend_flags)

            # Sort by encoded values
            sorted_val, sorted_index = torch.sort(codes)

            # Find unique encoded values and their properties
            unique_val, group_id, counts = torch.unique_consecutive(sorted_val, return_inverse=True,
                                                                   return_counts=True)
            group_num = unique_val.numel()
            encode = unique_val

            # Select representative row for each group to extract original group keys
        select_id = torch.zeros(group_num, dtype=torch.int64, device=table.device).scatter_(
                dim=0, index=group_id, src=sorted_index)

        
    return group_num, group_id, sorted_index, counts, encode, select_id
