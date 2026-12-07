"""
Scatter Aggregation Module

This module implements standard scatter-based aggregation operations for group aggregation.
It provides efficient implementations of common aggregate functions (SUM, MAX, MIN, COUNT, etc.)
using PyTorch's scatter operations.
"""

import torch
import config
from src.native import libtorch_backend
from src.storage import CharColumn, Column, DataType, get_datatype_from_tensor
from src.storage.tensor_string import VarChar_String, _phase_time
import time


def __apply_scatter_aggregate(data: torch.Tensor, group_num: int, group_id: torch.Tensor, agg_mode: str):
    """
    Apply scatter-based aggregation operation on grouped data.
    
    This is the core function that performs aggregation using PyTorch's scatter_reduce
    operation. It creates a result tensor with one value per group.
    
    Args:
        data (torch.Tensor): Input data values to be aggregated
        group_num (int): Total number of groups
        group_id (torch.Tensor): Group ID for each data element
        agg_mode (str): Aggregation mode ('SUM', 'MAX', 'MIN', 'AVG')
        
    Returns:
        Column: Result column containing aggregated values for each group
    """
    # Convert AVG to SUM (division by count handled separately later). AVG must
    # accumulate in float64: int64 sums overflow for wide columns (e.g. AVG(UserID)).
    reduce_mode = agg_mode
    if agg_mode == "AVG":
        reduce_mode = "SUM"
        data = data.to(torch.float64)

    res = libtorch_backend.grouped_numeric_reduce(data, group_id, group_num, reduce_mode)
    data_type = get_datatype_from_tensor(res)
    return Column(res, dtype=data_type, device=data.device)

def count_column_not_null(column: Column, group_num: int, group_id: torch.Tensor, group_count: torch.Tensor) -> Column:
    """
    For `COUNT_COL` or `COUNT_STAR`, which count the number of non-null values in each group.
    
    Args:
        column (Column): Input column to count (None for COUNT_STAR)
        group_num (int): Total number of groups
        group_id (torch.Tensor): Group ID for each row
        group_count (torch.Tensor): Pre-computed count per group
        
    Returns:
        Column: Count values for each group
    """
    if column is None or column.isnull is None:
        # COUNT_STAR: count all rows regardless of null values
        res = Column(group_count, dtype=DataType.int, device=group_count.device)
    else:
        # COUNT: count only non-null values
        # Convert null flags to integers to facilitate sumation
        isnull_int = column.isnull.int()
        res = __apply_scatter_aggregate(isnull_int, group_num, group_id, agg_mode='SUM')
    return res
def count_distinct(column: Column, group_id: torch.Tensor, group_count: torch.Tensor):
    """
    Count distinct the number of values in each group.
    
    This function implements the COUNT_DISTINCT aggregation function.
    It supports two algorithms: a simple split-based approach(for TQP) and an
    optimized tensorized encoding-based approach that process all group at once.
    
    Args:
        column (Column): Input column to count distinct values
        group_id (torch.Tensor): Group ID for each row
        group_count (torch.Tensor): Count of rows per group
        
    Returns:
        Column: Count of distinct values for each group
    """
    count_unique = libtorch_backend.count_distinct(
        column.get_data(), group_id, group_count.shape[0]
    )
    return Column(count_unique, dtype=DataType.int, device=column.device)


def __string_min_max(column: CharColumn, group_num: int, group_id: torch.Tensor, agg_mode: str) -> CharColumn:
    """Grouped MIN/MAX over a dictionary-encoded string column.

    The encoder keeps categories lexicographically sorted (compute_str_encode),
    so the min/max encode per group is also the min/max string. For enum columns
    the TCR row id equals the category code; for non-enum columns the TCR holds
    the raw rows, so each code is mapped to its first-occurrence row (pure GPU
    scatter amin). The result is a new CharColumn whose TCR is a slice of the
    original buffer, so no per-group CPU round-trip is needed.
    """
    device = column.device
    phase = time.perf_counter()
    encode = column.encode
    tcr = column.data
    rep = libtorch_backend.string_minmax_representatives(
        encode,
        group_id,
        group_num,
        is_enum=column.enum,
        is_min=agg_mode == 'MIN',
    )
    _phase_time("minmax.native", phase)
    if column.buffer is not None:
        # Current-table row ids must be mapped back to original TCR row ids.
        rep = column.buffer[rep]
    new_tcr = VarChar_String(
        tcr.str_length[rep],
        tcr.str_start[rep],
        tcr.char_arr,
        tcr.device,
        group_num,
    )
    return CharColumn(
        dtype=DataType.string,
        data=new_tcr,
        pd_series=None,
        device=tcr.device,
        enum=True,
        raw_min_max=[0, group_num - 1],
        encode=torch.arange(group_num, dtype=torch.int32, device=tcr.device),
    )


def scatter_aggregate(agg_cols, aggregate_funcs, sorted_index, group_num, group_id, group_counts, group_encode):
    """
    [Entry point]Perform scatter-based aggregation accoridng to all specified aggregate functions
    
    Args:
        agg_cols (List[Column]): Columns to be aggregated
        aggregate_funcs (List[str]): Aggregation functions to apply
        sorted_index (torch.Tensor): Sorted indices from grouping operation
        group_num (int): Total number of groups
        group_id (torch.Tensor): Group ID for each row
        group_counts (torch.Tensor): Count of rows per group
        group_encode (torch.Tensor): Encoded group values (unused in this function)
        
    Returns:
        List[Column]: List of aggregated result columns
    """
    res_list = []
    
    for col, agg_func in zip(agg_cols, aggregate_funcs):
        if agg_func == 'COUNT_STAR':
            # COUNT_STAR doesn't need column data, just group counts
            res_column = count_column_not_null(None, group_num, group_id, group_counts)
            res_list.append(res_column)
            continue
            
        # reorganize the column data according to sorted idx
        col = col.apply_index(sorted_index)
        
        # Apply aggregation
        if agg_func == 'COUNT_COL':
            # Count non-null values in each group
            res_column = count_column_not_null(col, group_num, group_id, group_counts)
        elif agg_func == 'COUNT_DISTINCT':
            # Count distinct values in each group
            res_column = count_distinct(col, group_id, group_counts)
        else:
            if agg_func in ('MIN', 'MAX') and isinstance(col, CharColumn):
                # String MIN/MAX must return the actual strings, not their
                # dictionary codes.
                res_column = __string_min_max(col, group_num, group_id, agg_func)
            else:
                # Standard aggregation functions (SUM, MAX, MIN, AVG)
                res_column = __apply_scatter_aggregate(col.get_data(), group_num, group_id, agg_func)
                if agg_func == 'AVG':
                    # Complete average calculation by dividing sum by count
                    res_column = res_column.div(group_counts)
                
        res_list.append(res_column)
        
    return res_list
