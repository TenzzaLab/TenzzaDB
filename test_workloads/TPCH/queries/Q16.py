import time
import torch
import os
import sys
# from my_debug import collect

# 导入新版本核心模块
from src.execution.operator.aggregate.aggregate_condition import Aggregate_Condition
from src.execution.operator.filter.Filter_Condition import Filter_Condition
from src.execution.operator.join.Join_Condition import Join_Condition
from src.storage.Table import Table
# from test_workloads.TPCH import tpch_config


def filter1(table: Table, args = None):
    mask1 = table.get_column_by_id('p_brand').ne('Brand#32')
    mask2 = torch.logical_not(table.get_column_by_id('p_type').prefix('LARGE BRUSHED BRASS'))
    mask3 = table.get_column_by_id('p_size').isin([1, 4, 8, 13, 37, 45, 35])

    mask = torch.logical_and(
        torch.logical_and(mask1, mask2),
        mask3
    )
    return mask


def filter2(table: Table, args = None):
    mask = table.get_column_by_id('s_comment').like('%Customer%Complaints%')
    return mask


def project_func(morsel):
    col1 = morsel.get_column_by_id('l_extendedprice') * (1 - morsel.get_column_by_id('l_discount'))
    mask = morsel.get_column_by_id('p_type').apply_inverse()
    col2 = morsel.calculate_case(col1, 0, mask)
    return [col1, col2]


def prepare1(morsel):
    col1 = morsel.get_column_by_id('ps_suppkey')
    return [col1]


def query16(context, debug=False):
    tmp = context
    start = time.time()

    # 过滤part表
    filter_condition1 = Filter_Condition(
        input_table_name='part',
        selected_columns=['p_brand', 'p_type', 'p_size', 'p_partkey'],
        filter_func=filter1,
        save_old=False,
        output_table_name='filter_part'
    )
    tmp = tmp.apply_filter(filter_condition1)

    # Join：filter_part → partsupp
    join_condition1 = Join_Condition(
        left_col_names=['p_partkey'],
        right_col_names=['ps_partkey'],
        left_projection=['p_brand', 'p_type', 'p_size'],
        right_projection=['ps_suppkey'],
        left_table_name='filter_part',
        right_table_name='partsupp',
        left_sorted=True,
        left_unique=True,
        res_table_name='temp'
    )
    tmp = tmp.Join(join_condition1)

    # if debug:
    #     collect(tmp.get_table_by_name('temp'))

    # 过滤supplier表
    filter_condition2 = Filter_Condition(
        input_table_name='supplier',
        selected_columns=['s_suppkey'],
        filter_func=filter2,
        save_old=False,
        output_table_name='filter_supplier'
    )
    tmp = tmp.apply_filter(filter_condition2)

    # Join：filter_supplier → temp（反半连接）
    join_condition2 = Join_Condition(
        left_col_names=['s_suppkey'],
        right_col_names=['ps_suppkey'],
        right_projection=['p_brand', 'p_type', 'p_size', 'ps_suppkey'],
        left_table_name='filter_supplier',
        right_table_name='temp',
        left_flag=False,
        semi_flag=True,
        anti_flag=True,
        left_sorted=True,
        left_unique=True,
        res_table_name='temp'
    )
    tmp = tmp.Join(join_condition2)

    # if debug:
    #     collect(tmp.get_table_by_name('temp'))

    # 聚合操作
    agg_condition = Aggregate_Condition(
        input_table_name="temp",
        aggregate_funcs=['count_distinct'],
        group_by=['p_brand', 'p_type', 'p_size'],
        prepare_func=prepare1,
        alias=['supplier_cnt'],
        select_cols=['p_brand', 'p_type', 'p_size'],
        master_device=0
    )
    tmp = tmp.aggregate(agg_condition)

    # if debug:
    #     collect(tmp.get_table_by_name('agg'))

    # 排序操作
    res = tmp.order_by('agg', [['supplier_cnt', True], ['p_brand', False], ['p_type', False], ['p_size', False]])

    torch.cuda.synchronize()
    end = time.time()
    return end - start, res


# if __name__ == '__main__':
#     from test_workloads.TPCH.info.sqls import sql16
#
#     # 调整工作目录，确保src模块可导入
#     home_path = os.getcwd().rsplit('/', maxsplit=3)[0]
#     os.chdir(home_path)
#     print(f"Working Directory: {home_path}")
#
#     # 初始化上下文
#     context = init_context_from_SQL(sql=sql16, db=tpch_config.database_name, device='cuda')
#
#     # 执行查询（可传入debug=True启用调试）
#     for i in range(10):
#         tmp = context.clone()
#         elapsed_time, result = query16(tmp, debug=False)
#         print(f"\nQuery 16 Execution Time: {elapsed_time} seconds")
#     print("Query Result:")
#     print(result.get_DataFrame())