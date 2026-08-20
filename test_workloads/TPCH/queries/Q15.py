import time
import torch
import os
import sys

# from src.Query_Context.Query_Context import init_context_from_SQL
from src.execution.operator.aggregate.aggregate_condition import Aggregate_Condition
from src.execution.operator.filter.Filter_Condition import Filter_Condition
from src.execution.operator.join.Join_Condition import Join_Condition
from src.storage.Table import Table
from test_workloads.TPCH import tpch_config


def filter1(table: Table, args = None):
    mask = torch.logical_and(
        table.get_column_by_id('l_shipdate') >= 19930401,
        table.get_column_by_id('l_shipdate') < 19930701
    )
    return mask


def filter2(table: Table, args):
    mask = table.get_column_by_id('total_revenue') == args[0]
    return mask


def project_func(morsel):
    col1 = morsel.get_column_by_id('l_extendedprice') * (1 - morsel.get_column_by_id('l_discount'))
    mask = morsel.get_column_by_id('p_type').apply_inverse()
    col2 = morsel.calculate_case(col1, 0, mask)
    return [col1, col2]


def prepare(morsel):
    col1 = morsel.get_column_by_id('l_extendedprice') * (1 - morsel.get_column_by_id('l_discount'))
    return [col1]


def prepare1(morsel):
    col1 = morsel.get_column_by_id('total_revenue')
    return [col1]


def query15(context):
    tmp = context
    start = time.time()

    filter_condition1 = Filter_Condition(
        input_table_name='lineitem',
        selected_columns=['l_suppkey', 'l_extendedprice', 'l_discount'],
        filter_func=filter1,
        save_old=False,
        output_table_name='filter_lineitem'
    )
    tmp = tmp.apply_filter(filter_condition1)

    agg_condition1 = Aggregate_Condition(
        input_table_name="filter_lineitem",
        aggregate_funcs=['sum'],
        group_by=['l_suppkey'],
        prepare_func=prepare,
        alias=['total_revenue'],
        select_cols=['l_suppkey'],
        master_device=0
    )
    tmp = tmp.aggregate(agg_condition1)

    agg_condition2 = Aggregate_Condition(
        input_table_name="agg",
        aggregate_funcs=['max'],
        group_by=None,
        prepare_func=prepare1,
        alias=['total_revenue'],
        master_device=0,
        save_old=True,
        res_table_name= 'agg_agg'
    )
    tmp = tmp.aggregate(agg_condition2)
    res = tmp.get_table_by_name('agg_agg').get_column_by_id('total_revenue').data.item()

    join_condition = Join_Condition(
        left_col_names=['s_suppkey'],
        right_col_names=['l_suppkey'],
        left_projection=['s_suppkey', 's_name', 's_address', 's_phone'],
        right_projection=['total_revenue'],
        left_table_name='supplier',
        right_table_name='agg',
        left_sorted=True,
        left_unique=True,
        res_table_name='temp'
    )
    tmp = tmp.Join(join_condition)

    filter_condition2 = Filter_Condition(
        input_table_name='temp',
        selected_columns=['s_suppkey', 's_name', 's_address', 's_phone', 'total_revenue'],
        filter_func=filter2,
        save_old=False,
        output_table_name='filter_temp',
        args=[res]
    )
    tmp = tmp.apply_filter(filter_condition2)

    torch.cuda.synchronize()
    end = time.time()
    return end - start, tmp.get_table_by_name('filter_temp')


# if __name__ == '__main__':
#     from test_workloads.TPCH.info.sqls import sql15
#
#     # 调整工作目录，确保src模块可导入
#     home_path = os.getcwd().rsplit('/', maxsplit=3)[0]
#     os.chdir(home_path)
#     print(f"Working Directory: {home_path}")
#
#     context = init_context_from_SQL(sql=sql15, db=tpch_config.database_name, device='cuda')
#
#     elapsed_time, result = query15(context)
#     print(f"\nQuery 15 Execution Time: {elapsed_time:.2f} seconds")
#     print("Query Result:")
#     print(result.get_DataFrame())
