import time
import torch
import os
import sys

# 导入新版本所需模块
from src.execution.operator.aggregate.aggregate_condition import Aggregate_Condition
from src.execution.operator.filter.Filter_Condition import Filter_Condition
from src.execution.operator.join.Join_Condition import Join_Condition
from src.storage.Table import Table
# from test_workloads.TPCH import tpch_config


# 过滤函数修改：适配新版本，仅接收Table参数，返回mask
def filter1(table: Table,args = None):
    mask = table.get_column_by_id('l_returnflag').eq('R')
    return mask


def filter2(table: Table, args = None):
    mask = torch.logical_and(
        table.get_column_by_id('o_orderdate') >= 19930401,
        table.get_column_by_id('o_orderdate') < 19930701
    )
    return mask


def prepare(morsel):
    # l_extendedprice*(1-l_discount)
    col = morsel.get_column_by_id('l_extendedprice') * (1 - morsel.get_column_by_id('l_discount'))
    return [col]


def query10(context):
    tmp = context  # 新版本无需clone，直接使用上下文
    start = time.time()

    # join nation with customer
    condition = Join_Condition(
        left_col_names=['n_nationkey'],
        right_col_names=['c_nationkey'],
        left_projection=['n_name'],
        right_projection=['c_custkey', 'c_address', 'c_phone', 'c_comment', 'c_name', 'c_acctbal'],
        left_table_name='nation',
        right_table_name='customer',
        left_sorted=True,
        left_unique=True,
        res_table_name='temp'  # 明确指定结果表名
    )
    tmp = tmp.Join(condition)  # 新版本需要将结果赋值给tmp

    # 过滤orders表：使用Filter_Condition封装
    filter_condition2 = Filter_Condition(
        input_table_name='orders',
        selected_columns=['o_custkey', 'o_orderkey'],
        filter_func=filter2,
        save_old=False,
        output_table_name='filter_orders'
    )
    tmp = tmp.apply_filter(filter_condition2)

    # join orders with customer
    condition = Join_Condition(
        left_col_names=['c_custkey'],
        right_col_names=['o_custkey'],
        left_projection=['n_name', 'c_custkey', 'c_address', 'c_phone', 'c_comment', 'c_name', 'c_acctbal'],
        right_projection=['o_orderkey'],
        left_table_name='temp',
        right_table_name='filter_orders',
        left_sorted=True,
        left_unique=True,
        res_table_name='temp'  # 覆盖原temp表
    )
    tmp = tmp.Join(condition)

    # 过滤lineitem表
    filter_condition1 = Filter_Condition(
        input_table_name='lineitem',
        selected_columns=['l_extendedprice', 'l_discount', 'l_orderkey'],
        filter_func=filter1,
        save_old=False,
        output_table_name='filter_lineitem'
    )
    tmp = tmp.apply_filter(filter_condition1)

    # join temp and filter_lineitem
    condition = Join_Condition(
        left_col_names=['o_orderkey'],
        right_col_names=['l_orderkey'],
        left_projection=['n_name', 'c_custkey', 'c_address', 'c_phone', 'c_comment', 'c_name', 'c_acctbal'],
        right_projection=['l_discount', 'L_EXTENDEDPRICE'],
        left_table_name='temp',
        right_table_name='filter_lineitem',
        left_sorted=True,
        left_unique=True,
        res_table_name='temp'  # 覆盖原temp表
    )
    tmp = tmp.Join(condition)

    # 聚合操作：使用新版本Aggregate_Condition
    condition = Aggregate_Condition(
        input_table_name="temp",
        aggregate_funcs=['sum'],
        group_by=['c_custkey'],
        prepare_func=prepare,
        alias=['revenue'],  # 替换老版本的agg_column_names
        select_cols=['n_name', 'c_custkey', 'c_address', 'c_phone', 'c_comment', 'c_name', 'c_acctbal'],
        master_device=0
    )
    tmp = tmp.aggregate(condition)

    # 排序操作：新版本直接调用order_by并赋值
    tmp.order_by('agg', [['revenue', True]])

    # 结果处理
    torch.cuda.synchronize()
    end = time.time()

    return end - start, tmp.get_table_by_name('agg')


# 主函数：新版本上下文初始化
# if __name__ == '__main__':
#     from test_workloads.TPCH.info.sqls import sql10  # 导入对应的SQL
#
#     # 设置工作目录
#     home_path = os.getcwd().rsplit('/', maxsplit=3)[0]
#     os.chdir(home_path)
#     print(f"Working Directory: {home_path}")
#
#     # 初始化上下文
#     context = init_context_from_SQL(sql=sql10, db=tpch_config.database_name, device='cuda')
#
#     # 执行查询
#     elapsed_time, result = query10(context)
#     print(f"Query Execution Time: {elapsed_time:.2f}s")
#     print("Query Result:")
#     print(result.get_DataFrame())
