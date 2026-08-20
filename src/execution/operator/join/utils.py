"""
[]
Join Utility Functions Module

This module provides utility functions for join operations including index probing,
hash map generation, result table construction, and various helper functions
for efficient join processing.
"""

import torch
from src.storage.Table import Table


def do_index_probe(inner_table, outer_table, need_idx=True):
    """
    [Index Probe] Perform index-based lookup for join operation.
    
    This function implements the probe phase of index-based join by using
    binary search (bucketize) to find matching positions in the sorted index.
    
    Args:
        inner_table: Table containing sorted index data (build side)
        outer_table: Table containing probe data (probe side)
        need_idx (bool): Whether to return matched indices. Default: True
        
    Returns:
        Tuple[torch.Tensor, torch.Tensor]: (matched_indices, match_mask)
            - matched_indices: Indices of matches in inner table (None if need_idx=False)
            - match_mask: Boolean mask indicating which probe values have matches
    """
    index = inner_table.data
    probe_data = outer_table.data
    
    # Use binary search to find potential match positions
    idx = torch.bucketize(probe_data, boundaries=index, right=True) - 1
    
    # Verify actual matches (handle duplicates and out-of-bounds)
    mask = (probe_data == index[idx])
    
    if need_idx:
        # Return only valid matched indices
        idx = idx[mask]
    else:
        # Only return mask, no indices needed
        idx = None
        
    return idx, mask
def generate_map_by_scatter(idx, upper_bound):
    """
    [Hash Map Generation] Create hash map for join key lookup.
    
    This function creates a hash map that maps join key values to their
    positions in the build table, enabling O(1) lookup during probe phase.
    
    Args:
        idx (torch.Tensor): Join key values from build table
        upper_bound: Maximum possible key value + 1 (for array sizing)
        
    Returns:
        torch.Tensor: Hash map where map[key] = position, -1 for non-existent keys
    """
    device = idx.device
    
    # Initialize hash map with -1 (indicating no match)
    join_map = torch.full((int(upper_bound),), -1, device=device, dtype=torch.int)
    
    # Map each key to its position in the build table
    join_map[idx] = torch.arange(idx.shape[0], device=device, dtype=torch.int)
    
    return join_map

def get_value_exist_mask(values, upper_bound, anti_flag=False):
    """
    [Existence Mask] Generate boolean mask indicating value existence.
    
    This function creates a boolean mask indicating which values exist
    in the given value set. Used for semi-join and anti-join operations.
    
    Args:
        values (torch.Tensor): Values to mark as existing
        upper_bound (int): Size of the mask array
        anti_flag (bool): If True, create anti-mask (mark non-existing values)
                         If False, create existence mask. Default: False
                         
    Returns:
        torch.Tensor: Boolean mask where True indicates existence/non-existence
                     based on anti_flag
    """
    # Ensure values are in correct dtype for indexing
    if values.dtype != torch.int64:
        values = values.long()
    
    if anti_flag:
        # Anti-join: start with all True, mark existing values as False
        mask = torch.ones(upper_bound, dtype=torch.bool, device=values.device)
        mask.scatter_(dim=0, index=values, src=torch.zeros_like(values, dtype=torch.bool))
    else:
        # Semi-join: start with all False, mark existing values as True
        mask = torch.zeros(upper_bound, dtype=torch.bool, device=values.device)
        mask.scatter_(dim=0, index=values, src=torch.ones_like(values, dtype=torch.bool))
        
    return mask

def check_map(map,outer_table,need_idx = True):
    probe_data = outer_table.data
    mapped_idx = map[probe_data]
    mask =  (map[mapped_idx] == probe_data)
    if need_idx:
        mapped_idx = mapped_idx[mask]
    else:
        mapped_idx = None
    return mapped_idx,mask

def build_result(condition,left_table,left_idx,right_table,right_idx,left_outer_flag = False,right_outer_flag = False,null_idx = None):
    # left_outer_flag , right_outer_flag , null_idx  for outer join
    if null_idx is not None:
        null_num = null_idx.shape[0]
    else: null_num = None
    left_projection = condition.left_projection
    right_projection = condition.right_projection
    res_cols = []
    res_col_names = []
    if len(left_projection)>0:
        if left_outer_flag:
            left_idx = torch.cat((left_idx,null_idx))
        for col_name in left_projection:
            col = left_table.get_column_by_id(col_name).apply_index(left_idx)
            if right_outer_flag:
                col.append_null(null_num)
            res_cols.append(col)
        res_col_names.extend(left_projection)
    if len(right_projection) >0:
        if right_outer_flag:
            right_idx = torch.cat((right_idx,null_idx))
        for col_name in right_projection:
            col = right_table.get_column_by_id(col_name).apply_index(right_idx)
            if left_outer_flag:
                col.append_null(null_num)
            res_cols.append(col)
        res_col_names.extend(right_projection)
    if condition.projection_name is not None:
        res_col_names = condition.projection_name
    return Table(column_names=res_col_names, columns=res_cols, device=left_table.device)


def convert_mask_to_index(mask):
    device = mask.device
    idx = torch.arange(mask.shape[0],dtype=torch.int, device = device)
    return idx[mask]

def get_prefix_bucket_offset(bucket_size, bucket_id_only=False):
    bucket_size_cumsum = torch.cumsum(bucket_size, dim=0)
    total_length = bucket_size_cumsum[-1]
    offset = torch.arange(total_length, device=bucket_size.device)
    bucket_id = torch.bucketize(offset, boundaries=bucket_size_cumsum, right=True)
    if bucket_id_only:
        return bucket_id
    join_prefix = bucket_size_cumsum - bucket_size
    offset -= join_prefix[bucket_id]
    return bucket_id, offset

def single_side_unzip(index, bucket_size,prefix = None):
    if prefix is None:
        prefix = torch.cumsum(bucket_size, dim=0) - bucket_size
    matched_bucket_size = bucket_size[index]
    bucket_id, offset = get_prefix_bucket_offset(matched_bucket_size)
    index = offset + prefix[index][bucket_id]
    return bucket_id, index
