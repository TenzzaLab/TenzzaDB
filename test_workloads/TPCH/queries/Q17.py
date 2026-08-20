import time
import torch
import os
import sys

# 导入新版本模块

from src.execution.operator.SQL_Projection.Projection_Condition import Projection_Condition
from src.execution.operator.aggregate.aggregate_condition import Aggregate_Condition
from src.execution.operator.filter.Filter_Condition import Filter_Condition
from src.execution.operator.join.Join_Condition import Join_Post_Filter, Join_Condition
from src.storage.Table import Table
# from test_workloads.TPCH import tpch_config


# 过滤函数适配：仅接收Table参数，返回mask
def filter2(table: Table, args = None):
    # 保留原业务逻辑：p_brand = 'Brand#13' 且 p_container = 'LG CASE'
    mask = torch.logical_and(
        table.get_column_by_id('p_brand').eq('Brand#13'),
        table.get_column_by_id('p_container').eq('LG CASE')
    )
    return mask


# Join过滤函数适配：移除str_mask和args参数
def filter3(left_table, right_table, left_idx, right_idx):
    # 保留原业务逻辑：left_data > right_data
    left_data = left_table.get_column_by_id('avg_quant').data[left_idx]
    right_data = right_table.get_column_by_id('l_quantity').data[right_idx]
    mask = left_data > right_data
    return mask


# 聚合准备函数：逻辑不变
def prepare(morsel):
    return [morsel.get_column_by_id('l_quantity')]


def prepare1(morsel):
    return [morsel.get_column_by_id('l_extendedprice')]


# 投影函数适配：移除str_mask和args参数，返回列值列表
def projection_func(morsel):
    # 保留原业务逻辑：计算avg_quant*0.2和l_partkey
    cols = [
        morsel.get_column_by_id('avg_quant') * 0.2,
        morsel.get_column_by_id("l_partkey")
    ]
    return cols


def query17(context):
    tmp = context  # 新版本无需clone()
    start = time.time()

    # 初始化Join后置过滤器
    jpf = Join_Post_Filter(filter_function=filter3)

    # 第一个聚合操作：计算lineitem表中l_partkey的平均l_quantity
    agg_condition1 = Aggregate_Condition(
        input_table_name="lineitem",
        aggregate_funcs=['avg'],  # 替代老版本的agg类型列表
        group_by=['l_partkey'],   # 替代老版本的分组列参数
        prepare_func=prepare,     # 替代老版本的prepare参数
        alias=['avg_quant'],      # 替代老版本的agg_column_names
        select_cols=['l_partkey'],
        master_device=0,
        save_old=True            # 保留原表
    )
    tmp = tmp.aggregate(agg_condition1)

    # 投影操作：处理聚合结果
    project_condition = Projection_Condition(
        projection_func=projection_func,
        input_table_name='agg',
        output_table_name='project_agg',
        alias=['avg_quant', 'l_partkey']  # 对应原Table的column_names
    )
    tmp = tmp.apply_projection(project_condition)

    # 过滤part表
    filter_condition = Filter_Condition(
        input_table_name='part',
        selected_columns=['p_partkey'],  # 替代老版本的proj参数
        filter_func=filter2,
        save_old=False,
        output_table_name='filter_part'
    )
    tmp = tmp.apply_filter(filter_condition)

    # 第一个Join：filter_part × lineitem
    join_condition1 = Join_Condition(
        left_col_names=['p_partkey'],
        right_col_names=['l_partkey'],
        right_projection=['l_extendedprice', 'l_partkey', 'l_quantity'],
        left_table_name='filter_part',
        right_table_name='lineitem',
        left_sorted=True,
        left_unique=True,
        res_table_name='temp'
    )
    tmp = tmp.Join(join_condition1)

    # 第二个Join：project_agg × temp（带过滤条件）
    join_condition2 = Join_Condition(
        left_col_names=['l_partkey'],
        right_col_names=['l_partkey'],
        right_projection=['l_extendedprice'],
        left_table_name='project_agg',
        right_table_name='temp',
        filter_func=jpf,  # 应用Join后置过滤
        left_sorted=True,
        left_unique=True,
        res_table_name='temp'
    )
    tmp = tmp.Join(join_condition2)

    # 第二个聚合操作：计算总和
    agg_condition2 = Aggregate_Condition(
        input_table_name="temp",
        aggregate_funcs=['sum'],
        group_by=None,  # 无分组
        prepare_func=prepare1,
        master_device=0,
        alias = ['avg_yearly']
    )
    tmp = tmp.aggregate(agg_condition2)

    # 计算最终结果（总和除以7）
    data = tmp.get_table_by_name('agg').get_column_by_id('avg_yearly').get_data()
    data/=7
    torch.cuda.synchronize()
    end = time.time()
    return end - start, tmp.get_table_by_name('agg')


# if __name__ == '__main__':
#     from test_workloads.TPCH.info.sqls import sql17
#
#     # 设置工作目录
#     home_path = os.getcwd().rsplit('/', maxsplit=3)[0]
#     os.chdir(home_path)
#     sys.path.append(home_path)
#     print(f"Working Directory: {home_path}")
#
#     # 初始化上下文
#     context = init_context_from_SQL(sql=sql17, db=tpch_config.database_name, device='cuda')
#
#     # 执行查询
#     elapsed_time, result = query17(context)
#     print(f"Query Execution Time: {elapsed_time:.2f}s")
#     print(f"Result: {result.get_DataFrame()}")
