import time
import torch
import os
import sys

# from src.Query_Context.Query_Context import init_context_from_SQL
from src.execution.operator.SQL_Projection.Projection_Condition import Projection_Condition
from src.execution.operator.aggregate.aggregate_condition import Aggregate_Condition
from src.execution.operator.filter.Filter_Condition import Filter_Condition
from src.execution.operator.join.Join_Condition import Join_Condition
from src.storage.Table import Table


def filter1(table: Table, args = None):
    mask = torch.logical_and(
        table.get_column_by_id('l_shipdate') >= 19950901,
        table.get_column_by_id('l_shipdate') < 19951001
    )
    return mask


def project_func(morsel):
    col1 = morsel.get_column_by_id('l_extendedprice') * (1 - morsel.get_column_by_id('l_discount'))
    promo_mask = morsel.get_column_by_id('p_type').prefix('PROMO')
    col2 = morsel.calculate_case(col1, 0, promo_mask)
    return [col1, col2]

def project_func2(morsel):

    total_revenue = morsel.get_column_by_id('revenue')
    promo_revenue = morsel.get_column_by_id('promo_revenue')

    promo_ratio = promo_revenue / total_revenue * 100
    return [promo_ratio]


def prepare(morsel):
    col1 = morsel.get_column_by_id('revenue')
    col2 = morsel.get_column_by_id('promo_revenue')
    return [col1, col2]


def query14(context):
    tmp = context
    start = time.time()

    filter_condition1 = Filter_Condition(
        input_table_name='lineitem',
        selected_columns=['l_extendedprice', 'l_discount', 'l_partkey'],
        filter_func=filter1,
        save_old=False,
        output_table_name='filter_lineitem'
    )
    tmp = tmp.apply_filter(filter_condition1)

    join_condition = Join_Condition(
        left_col_names=['p_partkey'],
        right_col_names=['l_partkey'],
        left_projection=['p_type'],
        right_projection=['l_extendedprice', 'l_discount'],
        left_table_name='part',
        right_table_name='filter_lineitem',
        left_sorted=True,
        left_unique=True,
        res_table_name='temp'
    )
    tmp = tmp.Join(join_condition)

    project_condition = Projection_Condition(
        projection_func=project_func,
        input_table_name='temp',
        output_table_name='project_temp',
        alias=['revenue', 'promo_revenue']
    )
    tmp = tmp.apply_projection(project_condition)

    agg_condition = Aggregate_Condition(
        input_table_name="project_temp",
        aggregate_funcs=['sum', 'sum'],
        group_by=None,
        prepare_func=prepare,
        alias=['revenue', 'promo_revenue'],
        master_device=0
    )
    tmp = tmp.aggregate(agg_condition)

    project_condition = Projection_Condition(
        projection_func=project_func2,
        input_table_name='agg',
        output_table_name='project_agg',
        alias=['promo_ratio']
    )
    tmp = tmp.apply_projection(project_condition)

    torch.cuda.synchronize()
    end = time.time()
    return end - start, tmp.get_table_by_name('project_agg')


# if __name__ == '__main__':
#     from test_workloads.TPCH.info.sqls import sql14
#
#     # 调整工作目录，确保src模块可导入
#     home_path = os.getcwd().rsplit('/', maxsplit=3)[0]
#     os.chdir(home_path)
#     print(f"Working Directory: {home_path}")
#
#     context = init_context_from_SQL(sql=sql14, db=tpch_config.database_name, device='cuda')
#
#     elapsed_time, promo_ratio = query14(context)
#     print(f"\nQuery 14 Execution Time: {elapsed_time:.2f} seconds")
#     print(f"Promotion Revenue Ratio: {promo_ratio}")
