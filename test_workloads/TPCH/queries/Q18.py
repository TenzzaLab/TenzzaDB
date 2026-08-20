import time
import torch
import os
import sys

# 导入新版本模块
from src.execution.operator.SQL_Projection.Projection_Condition import Projection_Condition
from src.execution.operator.aggregate.aggregate_condition import Aggregate_Condition
from src.execution.operator.filter.Filter_Condition import Filter_Condition
from src.execution.operator.join.Join_Condition import Join_Condition
from src.storage.Table import Table
# from test_workloads.TPCH import tpch_config


# 过滤函数适配：仅接收Table参数，返回mask
def filter1(table: Table, args = None):
    # 保留原业务逻辑：sum_quantity > 313
    mask = table.get_column_by_id('sum_quantity') > 300
    return mask


# Join过滤函数适配：移除多余参数
def filter3(left_table, right_table, left_idx, right_idx):
    # 保留原业务逻辑：left_data > right_data
    left_data = left_table.get_column_by_id('l_orderkey').data[left_idx]
    right_data = right_table.get_column_by_id('o_orderkey').data[right_idx]
    mask = left_data > right_data
    return mask


# 聚合准备函数：逻辑不变
def prepare(morsel):
    return [morsel.get_column_by_id('l_quantity')]


def prepare1(morsel):
    return [morsel.get_column_by_id('l_quantity')]


# 投影函数适配：移除多余参数，返回列值列表
def projection_func(morsel):
    cols = [
        morsel.get_column_by_id('avg_quant') * 0.2,
        morsel.get_column_by_id("l_partkey")
    ]
    return cols


def query18(context):
    tmp = context  # 新版本无需clone()
    start = time.time()

    # 第一个聚合操作：计算lineitem表中l_orderkey的sum_quantity
    agg_condition1 = Aggregate_Condition(
        input_table_name="lineitem",
        aggregate_funcs=['sum'],  # 替代老版本的聚合类型列表
        group_by=['l_orderkey'],  # 替代老版本的分组列参数
        prepare_func=prepare,  # 替代老版本的prepare参数
        alias=['sum_quantity'],  # 替代老版本的agg_column_names
        select_cols=['l_orderkey'],
        master_device=0,
        save_old=True  # 保留原表
    )
    tmp = tmp.aggregate(agg_condition1)

    # 过滤聚合结果
    filter_condition1 = Filter_Condition(
        input_table_name='agg',
        selected_columns=['l_orderkey'],  # 替代老版本的proj参数
        filter_func=filter1,
        save_old=False,
        output_table_name='filter_agg'  # 显式指定输出表名
    )
    tmp = tmp.apply_filter(filter_condition1)

    # 第一个Join：customer × orders
    join_condition1 = Join_Condition(
        left_col_names=['c_custkey'],
        right_col_names=['o_custkey'],
        left_projection=['c_name', 'c_custkey'],
        right_projection=['o_orderkey', 'o_orderdate', 'o_totalprice'],
        left_table_name='customer',
        right_table_name='orders',
        left_sorted=True,
        left_unique=True,
        res_table_name='temp'  # 指定结果表名
    )
    tmp = tmp.Join(join_condition1)

    # 第二个Join：temp × lineitem
    join_condition2 = Join_Condition(
        left_col_names=['o_orderkey'],
        right_col_names=['l_orderkey'],
        left_projection=['c_name', 'c_custkey', 'o_orderkey', 'o_orderdate', 'o_totalprice'],
        right_projection=['l_quantity'],
        left_table_name='temp',
        right_table_name='lineitem',
        left_sorted=True,
        left_unique=True,
        res_table_name='temp'  # 覆盖原temp表
    )
    tmp = tmp.Join(join_condition2)

    # 第三个Join：filter_agg × temp（保留semi_flag）
    join_condition3 = Join_Condition(
        left_col_names=['l_orderkey'],
        right_col_names=['o_orderkey'],
        right_projection=['c_name', 'c_custkey', 'o_orderkey', 'o_orderdate', 'o_totalprice', 'l_quantity'],
        # left_projection=['l_quantity'],
        left_flag=False,
        semi_flag=True,
        left_table_name='filter_agg',
        right_table_name='temp',
        left_sorted=True,
        left_unique=True,
        res_table_name='temp'
    )
    tmp = tmp.Join(join_condition3)

    # 第二个聚合操作
    agg_condition2 = Aggregate_Condition(
        input_table_name="temp",
        aggregate_funcs=['sum'],
        group_by=['o_orderkey'],
        prepare_func=prepare1,
        alias=['sum_quantity'],
        select_cols=['c_name', 'c_custkey', 'o_orderkey', 'o_orderdate', 'o_totalprice'],
        master_device=0,
    )
    tmp = tmp.aggregate(agg_condition2)

    # 排序操作：使用新版本order_by方法
    res = tmp.order_by(
        table_name='agg',
        order_by=[['o_totalprice', True], ['o_orderdate', False]]
    )

    torch.cuda.synchronize()
    end = time.time()
    return end - start, res


# if __name__ == '__main__':
#     from test_workloads.TPCH.info.sqls import sql18
#
#     # 设置工作目录
#     home_path = os.getcwd().rsplit('/', maxsplit=3)[0]
#     os.chdir(home_path)
#     sys.path.append(home_path)
#     print(f"Working Directory: {home_path}")
#
#     # 初始化上下文
#     context = init_context_from_SQL(sql=sql18, db=tpch_config.database_name, device='cuda')
#
#     # 执行查询
#     elapsed_time, result = query18(context)
#     print(f"Query Execution Time: {elapsed_time}s")
#     print("Result:")
#     print(result.get_DataFrame())
