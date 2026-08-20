import time
import os
import torch

from src.execution.operator.aggregate.aggregate_condition import Aggregate_Condition
from src.execution.operator.filter.Filter_Condition import Filter_Condition
from src.execution.operator.join.Join_Condition import Join_Condition
from src.storage.Table import Table
from test_workloads.TPCH import tpch_config
from test_workloads.TPCH.info.sqls import sql3


def filter1(table: Table, args = None):
    mask = table.get_column_by_id('c_mktsegment').eq('BUILDING')
    return mask


def filter2(table: Table, args = None):
    mask = table.get_column_by_id("o_orderdate") < 19950315
    return mask


def filter3(table: Table, args = None):
    mask = table.get_column_by_id('l_shipdate') > 19950315
    return mask


def prepare(morsel):
    return [morsel.get_column_by_id('l_extendedprice') * (1 - morsel.get_column_by_id('l_discount'))]


def query3(context):
    tmp = context
    start = time.time()

    filter_condition1 = Filter_Condition(
        input_table_name='customer',
        selected_columns=['c_custkey'],
        filter_func=filter1,
        save_old=True
    )
    tmp = tmp.apply_filter(filter_condition1)

    filter_condition2 = Filter_Condition(
        input_table_name='orders',
        selected_columns=['o_orderdate', 'o_orderkey', 'o_shippriority', 'o_custkey'],
        filter_func=filter2,
        save_old=True
    )
    tmp = tmp.apply_filter(filter_condition2)


    condition1 = Join_Condition(
        left_col_names=['c_custkey'],
        right_col_names=['o_custkey'],
        right_projection=['o_orderdate', 'o_orderkey', 'o_shippriority'],
        left_table_name='filter_customer',
        right_table_name='filter_orders',
        save_left=True,
        save_right=True,
        left_sorted=True,
        left_unique=True
    )
    tmp = tmp.Join(condition1)

    filter_condition3 = Filter_Condition(
        input_table_name='lineitem',
        selected_columns=['l_orderkey', 'l_extendedprice', 'l_discount'],
        filter_func=filter3,
        save_old=True
    )
    tmp = tmp.apply_filter(filter_condition3)


    condition2 = Join_Condition(
        left_col_names=['o_orderkey'],
        right_col_names=['l_orderkey'],
        left_projection=['o_orderdate', 'o_shippriority'],
        right_projection=['l_orderkey', 'l_extendedprice', 'l_discount'],
        left_table_name='temp',
        right_table_name='filter_lineitem',
        save_left=True,
        save_right=True,
        left_sorted=True,
        left_unique=True
    )
    tmp = tmp.Join(condition2)


    agg_condition = Aggregate_Condition(
        "TEMP",
        ['sum'],
        ['l_orderkey'],
        prepare,
        alias=['revenue'],
        select_cols=['o_orderdate', 'o_shippriority', 'l_orderkey'],
        master_device=0
    )
    tmp = tmp.aggregate(agg_condition)

    res = tmp.order_by('agg', [['revenue', True], ['o_orderdate', True]])

    torch.cuda.synchronize()
    end = time.time()
    return end - start, res



# if __name__ == '__main__':
#
#     home_path = os.getcwd().rsplit('/', maxsplit=3)[0]
#     os.chdir(home_path)
#     print(f"Root path initialized: {home_path}")
#
#     context = init_context_from_SQL(
#         sql=sql3,
#         db=tpch_config.database_name,
#         device='cuda'
#     )
#
#     time_cost, result = query3(context)
#     print(f"\nQuery3 execution finished! Time cost: {time_cost:.2f} seconds")
#     print("\nQuery3 result (first 10 rows):")
#     print(result.get_DataFrame())
#
