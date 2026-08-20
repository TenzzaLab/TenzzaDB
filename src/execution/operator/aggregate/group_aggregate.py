"""
Group Aggregation Module

This module implements group aggregation operations that compute aggregate functions
for each group defined by GROUP BY clause. It supports both optimized and standard
aggregation methods, with automatic selection based on group 
characteristics(i.e. the average group size).
"""

import time
import config
import torch

from .Aggregate_Methods.Scatter_Aggregate import count_column_not_null, scatter_aggregate
from .Aggregate_Methods.VG_Scatter_Aggregate import VG_scatter_aggregate
from src.storage.Table import Table, Column, DataType
from .aggregate_condition import Aggregate_Condition
from .Group_By import group_by

# Maximum value for 64-bit signed integer
int64_max = 2**63-1
# Threshold for choosing optimized aggregation method based on average group size
OPTIMIZE_THRESHOLD = int(1e2)


def _normalize_column_lengths(columns, device, label):
    if not columns:
        return columns
    lengths = [c.get_length() for c in columns]
    if len(set(lengths)) == 1:
        return columns
    min_len = min(lengths)
    print(f"[AGG][WARN] {label} length mismatch={lengths}, trim_to={min_len}")
    idx = torch.arange(min_len, dtype=torch.long, device=device)
    return [c.apply_index(idx) for c in columns]

def group_aggregate(condition: Aggregate_Condition, table: Table, mode='single'):
    """
    [entry point] Perform group aggregation on a table.
    
    It automatically selects between optimized and standard aggregation methods based
    on group characteristics and system configuration(in config.py).
    
    Args:
        condition (Aggregate_Condition): The aggregation condition containing GROUP BY columns,
                                       aggregate functions, and other parameters
        table (Table): The input table to be aggregated
        mode (str): Execution mode - 'single', 'parallel-local', or 'parallel-final'
                   
    Returns:
        Table: The aggregated result table with one row per group
    """
    # Get aggregation information based on execution mode
    group_by_columns, column_names, aggregate_funcs = condition.get_aggregate_information(mode=mode)
    
    # Perform GROUP BY
    group_num, group_id, sorted_index, group_counts, group_encode, select_id = \
        group_by(table, group_by=group_by_columns,
                 descend_flags=condition.descend_flag, enable_encode=condition.enable_encode)

    # Calculate average group size to support optimization decision
    group_size = int(table.length / group_num)
    
    # Choose appropriate aggregation method based on group characteristics
    do_optimize = (group_size > OPTIMIZE_THRESHOLD and 
                   config.mode != 'TQP' and 
                   not config.disable_agg_opt)
    
    # Prepare columns for aggregation
    agg_cols: [Column] = condition.apply_prepare(table, mode=mode)

    # Perform aggregation using selected method
    if do_optimize:
        # Use optimized Virtual Group (VG) scatter aggregation for large groups
        res_list = VG_scatter_aggregate(agg_cols, aggregate_funcs,
                                        sorted_index, group_num, group_id, group_counts, group_size)
    else:
        # Use standard scatter aggregation for small groups or when optimization is disabled
        res_list = scatter_aggregate(agg_cols, aggregate_funcs,
                                     sorted_index, group_num, group_id, group_counts, group_size)

    # Apply mode-specific post-processing
    if mode == 'parallel-local':
        # Add encoded value of GROUP BY columns as an auxiliary column for exchange and final aggregation 
        res_list.append(Column(group_encode, dtype=DataType.int, device=table.device))
    elif mode == 'parallel-final':
        # Process results for final phase of parallel aggregation
        res_list = __process_parallel_final(res_list, condition=condition)

    # Add selected columns if specified
    if condition.select_cols is not None:
        select_table = table.projection(condition.select_cols)
        select_table = select_table.apply_index(select_id)
        res_list.extend(_normalize_column_lengths(select_table.columns, table.device, "select_cols"))

    res_list = _normalize_column_lengths(res_list, table.device, "aggregate_result")
    return Table(column_names, columns=res_list, device=table.device)


def __process_parallel_final(columns, condition: Aggregate_Condition):
    """
    Process aggregation results for the final phase of parallel aggregation.
    
    This function handles special processing required for AVG functions in parallel
    final-aggregation.
    
    Args:
        columns (List[Column]): List of aggregated columns from local phases
        condition (Aggregate_Condition): The aggregation condition
        
    Returns:
        List[Column]: Processed columns with correct AVG calculations
    """
    # Check if special processing is needed for AVG functions
    if condition.count_star_idx is None:
        # No AVG function exists, no additional processing required
        return columns
    else:
        # AVG function exists, need to compute final averages
        if condition.count_star_idx == 'NEW':
           # In such case, an auxiliary `COUNT_STAR` was added for parallel `AVG` calculation.
            COUNT_STAR_col = columns.pop()
        else:
            # COUNT_STAR already existed in original functions
            COUNT_STAR_col = columns[condition.count_star_idx]

        # Apply division for AVG functions, keep others as-is
        # Note: aggregate_funcs contains the original functions without modification
        res_columns = [(col / COUNT_STAR_col if agg_func == 'AVG' else col)
                       for col, agg_func in zip(columns, condition.aggregate_funcs)]
        return res_columns
