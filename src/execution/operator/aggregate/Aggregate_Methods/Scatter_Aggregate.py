"""
Scatter Aggregation Module

This module implements standard scatter-based aggregation operations for group aggregation.
It provides efficient implementations of common aggregate functions (SUM, MAX, MIN, COUNT, etc.)
using PyTorch's scatter operations.
"""

import torch
import config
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
    if agg_mode == "AVG":
        agg_mode = 'SUM'
        data = data.to(torch.float64)
        res_dtype = torch.float64
    else:
        res_dtype = data.dtype

    # Initialize result tensor
    res = torch.zeros(group_num, dtype=res_dtype, device=data.device)
    
    # Perform scatter-based aggregation
    res.scatter_reduce_(dim=0, index=group_id, src=data, reduce=agg_mode.lower(), include_self=False)
    
    # Determine appropriate data type for result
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
    device = column.device
    data = column.get_data()

    # Sort values so duplicates are adjacent, then keep the first row of every
    # (group_id, value) pair and count one per group. This is overflow-safe for
    # large keys (the previous group_id * upper_bound encoding wrapped int64).
    order = torch.argsort(data, stable=True)
    sorted_data = data[order]
    sorted_group = group_id[order]

    keep = torch.ones(sorted_data.shape[0], dtype=torch.bool, device=device)
    if sorted_data.shape[0] > 1:
        same_value = sorted_data[1:] == sorted_data[:-1]
        same_group = sorted_group[1:] == sorted_group[:-1]
        keep[1:] = torch.logical_not(torch.logical_and(same_value, same_group))

    group_num = group_count.shape[0]
    count_unique = torch.zeros(group_num, dtype=torch.int64, device=device)
    keep_idx = sorted_group[keep]
    count_unique.scatter_add_(
        0,
        keep_idx,
        torch.ones(keep_idx.shape[0], dtype=torch.int64, device=device),
    )
    return Column(count_unique, dtype=DataType.int, device=device)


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
    encode = encode.to(torch.int64)
    # Compact the codes to 0..n-1: category codes are dense, but dynamically
    # generated string columns (e.g. REGEXP_REPLACE) may use arbitrary hashes.
    uniq_codes, compact = torch.unique(encode, return_inverse=True)
    phase = _phase_time("minmax.unique", phase)
    n_codes = uniq_codes.numel()
    tcr = column.data

    if column.enum:
        # Enum TCR row ids equal the original (sorted) category codes, which are
        # NOT contiguous after filtering. uniq_codes maps the compact code back
        # to the original code (= TCR row).
        first = uniq_codes.to(torch.int64)
    else:
        first = torch.full((n_codes,), encode.numel(), dtype=torch.int64, device=device)
        rows = torch.arange(encode.numel(), dtype=torch.int64, device=device)
        first.scatter_reduce_(0, compact, rows, reduce='amin', include_self=False)

    if agg_mode == 'MIN':
        res = torch.full((group_num,), n_codes, dtype=torch.int64, device=device)
        res.scatter_reduce_(0, group_id, compact, reduce='amin', include_self=False)
    else:
        res = torch.full((group_num,), -1, dtype=torch.int64, device=device)
        res.scatter_reduce_(0, group_id, compact, reduce='amax', include_self=False)
    _phase_time("minmax.scatter", phase)

    # Map each group's min/max code back to a string via the representative TCR row.
    rep = first[res]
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
