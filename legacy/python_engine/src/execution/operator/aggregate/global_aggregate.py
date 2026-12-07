"""
Global Aggregation Module

This module implements global aggregation operations that compute aggregate functions
across the entire table without grouping (i.e., SQL queries without GROUP BY clause).
It supports both single-device and parallel execution modes.
"""

from src.storage import Table, new_column_like, DataType, Column
from .aggregate_condition import Aggregate_Condition
import torch

# Maximum value for 64-bit signed integer
int64_max = 2 ** 63 - 1


def global_aggregate(condition: Aggregate_Condition, table: Table, mode='single'):
    columns = condition.apply_prepare(table, mode)
    _, _, aggregate_funcs = condition.get_aggregate_information(mode)

    res_list = []
    for column, aggregate_func in zip(columns, aggregate_funcs):
        dtype = None
        data = column.get_data() if column is not None else None

        if aggregate_func == 'SUM':
            res = torch.sum(data)
        elif aggregate_func == 'MAX':
            res = torch.max(data)
        elif aggregate_func == 'MIN':
            res = torch.min(data)
        elif aggregate_func == 'AVG':
            if mode == 'single':
                # Accumulate in float64: int64 sums wrap for wide columns (AVG(UserID)).
                res = torch.sum(data.to(torch.float64)) / data.shape[0]
                dtype = DataType.float
            else:
                res = torch.sum(data)
        elif aggregate_func == 'COUNT_STAR':
            res = torch.tensor(table.length, device=table.device)
            dtype = DataType.int
        elif aggregate_func == 'COUNT_COL':
            if column is None or column.isnull is None:
                res = torch.tensor(table.length, device=table.device)
            else:
                res = torch.sum(torch.logical_not(column.isnull).int())
            dtype = DataType.int
        elif aggregate_func == 'COUNT_DISTINCT':
            res = torch.tensor(len(torch.unique(data)), device=table.device)
            dtype = DataType.int
        else:
            raise ValueError(f'Unknown aggregate function: {aggregate_func}')

        if mode == 'single':
            res = res.reshape(1)

            result_dtype = dtype if dtype is not None else DataType.int
            # Aggregate outputs are scalar numeric values. If input column is not a numeric
            # `Column` (e.g. CharColumn), or dtype changes, build a plain numeric Column.
            if column is None or not isinstance(column, Column) or (
                dtype is not None and dtype != column.dtype
            ):
                res_list.append(Column(data=res, dtype=result_dtype, device=table.device))
            else:
                res_list.append(new_column_like(column=column, data=res, dtype=dtype))
        else:
            res_list.append(res.item())

    if mode == 'single':
        return Table(column_names=condition.alias, columns=res_list, length=1)
    else:
        return res_list


def final_global_aggregate(local_agg_res_list, condition: Aggregate_Condition):
    """
    [parallel only] Perform final global aggregation by combining local aggregation results.
    
    This function combines the results from multiple local aggregations into the final result. 
    It handles special processing for `AVG` functions that require division by total count.
    
    Args:
        local_agg_res_list (List[List]): List of local aggregation results,
                                        where each inner list contains results
                                        for different aggregate functions
        condition (Aggregate_Condition): The aggregation condition
        
    Returns:
        List[Table]: List of final result tables (replicated for each input)
    """
    res_list = []
    
    # Combine local results for each aggregate function
    for data_list, aggregate_func in zip(local_agg_res_list, condition.final_aggregate_functions):
        if aggregate_func == 'SUM':
            res = sum(data_list)
        elif aggregate_func == 'MAX':
            res = max(data_list)
        elif aggregate_func == 'MIN':
            res = min(data_list)
        else:
            raise NotImplementedError(f"Invalid aggregate function {aggregate_func} in final aggregation")
        res_list.append(res)
    
    # Handle special processing for AVG functions
    if condition.count_star_idx is None:
        # No `AVG` exists, no additional processing required
        res_list = [Column(torch.tensor(data)) for data in res_list]
        res_table = Table(column_names=condition.alias, columns=res_list, length=1)
    else:
        # AVG function exists, need to divide by total count
        if condition.count_star_idx == 'NEW':
            # In such case, an auxiliary `COUNT_STAR` was added for parallel `AVG` calculation.
            COUNT_STAR_value = res_list.pop()
        else:
            # COUNT_STAR already existed in original functions, find idx of the corresponding column
            COUNT_STAR_value = res_list[condition.count_star_idx]

        # Apply division for AVG functions, keep others unchanged
        res_list = [Column(torch.tensor((data / COUNT_STAR_value if agg_func == 'AVG' else data)))
                    for data, agg_func in zip(res_list, condition.aggregate_funcs)]
        res_table = Table(column_names=condition.alias, columns=res_list, length=1)
    
    # Return replicated result for each input table
    return [res_table] * len(local_agg_res_list)
