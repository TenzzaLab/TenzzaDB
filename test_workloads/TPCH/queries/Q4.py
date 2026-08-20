import time
import os
import torch

from src.execution.operator.aggregate.aggregate_condition import Aggregate_Condition
from src.execution.operator.filter.Filter_Condition import Filter_Condition
from src.execution.operator.join.Join_Condition import Join_Condition
from src.storage.Table import Table

def filter1(table: Table, args = None):
    mask = torch.logical_and(
        table.get_column_by_id("o_orderdate") >= 19930701,
        table.get_column_by_id("o_orderdate") < 19931001
    )
    return mask


def filter2(table: Table , args = None):
    mask = table.get_column_by_id('l_commitdate') < table.get_column_by_id('l_receiptdate')
    return mask


def prepare(morsel):
    return [None]


def query4(context):
    tmp = context
    start = time.time()

    filter_condition1 = Filter_Condition(
        input_table_name='orders',
        selected_columns=['o_orderpriority', 'o_orderkey'],
        filter_func=filter1,
        save_old=True
    )
    tmp = tmp.apply_filter(filter_condition1)

    filter_condition2 = Filter_Condition(
        input_table_name='lineitem',
        selected_columns=['l_orderkey'],
        filter_func=filter2,
        save_old=True
    )
    tmp = tmp.apply_filter(filter_condition2)

    condition1 = Join_Condition(
        left_col_names=['o_orderkey'],
        right_col_names=['l_orderkey'],
        left_projection=['o_orderpriority'],
        left_table_name='filter_orders',
        right_table_name='filter_lineitem',
        save_left=False,
        save_right=False,
        left_sorted=True,
        left_unique=True,
        left_flag=True,
        semi_flag=True,
        # mode= Join_Condition.join_modes.index
    )
    tmp = tmp.Join(condition1)
    agg_condition = Aggregate_Condition(
        "TEMP",
        ['count_star'],
        ['o_orderpriority'],
        prepare,
        alias=['order_count'],
        select_cols=['o_orderpriority'],
    )
    tmp = tmp.aggregate(agg_condition)

    res = tmp.order_by('agg', [['o_orderpriority', False]])

    torch.cuda.synchronize()
    end = time.time()
    return end - start, res

