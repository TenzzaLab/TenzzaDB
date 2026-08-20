"""
Virtual Group Scatter Aggregation Module

VG (Virtual Group) scatter aggregate implements an optimized aggregation algorithm
that uses virtual group subdivision to improve performance for large groups.
This optimization is particularly effective when groups are large and uniform.
"""

import torch
from src.execution.operator.aggregate.Aggregate_Methods.Scatter_Aggregate import (
    count_column_not_null, count_distinct, __apply_scatter_aggregate
)
from src.storage import Column


def calculate_virtual_group_factor(group_size):
    """
    Calculate the virtual group subdivision factor.
    
    This function determines how many virtual subgroups to create for each
    original group to optimize aggregation performance(each group share the same subgroup value).
    The factor is chosen to alleviate memory contention.
    
    Args:
        group_size (int): Average size of groups
        
    Returns:
        int: Virtual group subdivision factor
    """
    # Limit factor to reasonable range: at least 1/20 of group size, max 20000
    factor = min(int(group_size / 20), int(2e4))
    return factor

def VG_scatter_aggregate(agg_cols: [Column], aggregate_funcs, sorted_index, group_num,
                        group_id, group_counts, group_size):
    """
    [entry point] Perform Virtual Group (VG) optimized scatter aggregation.
    
    This function implements an optimized aggregation algorithm that subdivides
    large groups into virtual subgroups to alleciate memory contemtion during
    parallel scatter_reduce thus improve performance.

    The algorithm works by:
    1. Creating virtual subgroups within each original group
    2. Performing aggregation on virtual subgroups
    3. reduce virtual subgroup results of each original groups to get final group results
    
    Args:
        agg_cols (List[Column]): Columns to be aggregated
        aggregate_funcs (List[str]): Aggregation functions to apply
        sorted_index (torch.Tensor): Sorted indices from grouping operation
        group_num (int): Total number of original groups
        group_id (torch.Tensor): Group ID for each row
        group_counts (torch.Tensor): Count of rows per group
        group_size (int): Average size of groups
        
    Returns:
        List[Column]: List of aggregated result columns
    """
    # Calculate virtual group subdivision factor
    factor = calculate_virtual_group_factor(group_size)
    
    # Generate the vritual group id( within each original group) randomly.
    virtial_id = torch.randint(low=0, high=factor, size=(group_id.numel(),), 
                        dtype=torch.int32, device=sorted_index.device)
    
    # Compute virtual group parameters
    encode_group_num = group_num * factor
    encode_group_id = group_id * factor + virtial_id
    
    res_list = []
    
    # Process each column with its aggregation function
    for col, agg_func in zip(agg_cols, aggregate_funcs):
        # COUNT_STAR doesn't benefit from virtual grouping
        if agg_func == 'COUNT_STAR':
            res_column = count_column_not_null(None, group_num, group_id, group_counts)
            res_list.append(res_column)
            continue
            
        # premute the column data based in sorted index
        col = col.apply_index(sorted_index)
        
        # COUNT_DISTINCT uses original algorithm (temporally)
        if agg_func == 'COUNT_DISTINCT':
            res_column = count_distinct(col, group_id, group_counts)
        # COUNT_COL with virtual grouping optimization
        elif agg_func == 'COUNT_COL':
            res_column = count_column_not_null(col, group_num, group_id, group_counts)
            # If null doesn't exist, the COUNT_COL is degraded to COUNT_STAR, thus doesn't benefit from virtual grouping
            if res_column.get_length() != group_num:
                res_column.data = torch.sum(res_column.data.view(-1, factor), axis=1)
        else:
            # Standard aggregation functions with virtual grouping (SUM, MIN, MAX, AVG)
            
            # Step 1: Aggregate on virtual subgroups
            res_column = __apply_scatter_aggregate(col.get_data(), encode_group_num, 
                                                 encode_group_id, agg_func)
            
            # Step 2: Combine virtual subgroup results to get final group results
            data = res_column.data.view(-1, factor)
            
            if agg_func == 'SUM':
                res = torch.sum(data, axis=1)
            elif agg_func == 'MIN':
                res = torch.min(data, dim=1).values
            elif agg_func == 'MAX':
                res = torch.max(data, dim=1).values
            elif agg_func == 'AVG':
                # For AVG, sum virtual results and divide by original group counts
                res = torch.sum(data, axis=1) / group_counts
            else:
                raise ValueError(f"Unsupported aggregation function: {agg_func}")
                
            res_column.data = res
            
        res_list.append(res_column)
        
    return res_list
