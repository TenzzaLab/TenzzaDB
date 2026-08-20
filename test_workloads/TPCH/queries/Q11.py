import time
import torch
import os
import sys
from test_workloads.TPCH.tpch_config import SF  # 保留配置导入

# 导入新版本所需模块
# from src.Query_Context.Query_Context import init_context_from_SQL
from src.execution.operator.aggregate.aggregate_condition import Aggregate_Condition
from src.execution.operator.filter.Filter_Condition import Filter_Condition
from src.execution.operator.join.Join_Condition import Join_Condition
from src.storage.Table import Table
# from test_workloads.TPCH import tpch_config


# 过滤函数修改：适配新版本API
def filter1(table: Table, args = None):
    # 仅接收Table参数，返回mask
    mask = table.get_column_by_id('n_name').eq('UNITED KINGDOM')
    return mask


def filter2(table: Table, args):
    # 新版本支持通过args传递参数
    mask = table.get_column_by_id('value') > args[0]
    return mask


def prepare(morsel):
    # ps_supplycost * ps_availqty 计算
    col = morsel.get_column_by_id('ps_supplycost') * morsel.get_column_by_id('ps_availqty') * 0.0001 / SF
    return [col]


def prepare1(morsel):
    # ps_supplycost * ps_availqty 计算
    col = morsel.get_column_by_id('ps_supplycost') * morsel.get_column_by_id('ps_availqty')
    return [col]


def query11(context):
    tmp = context  # 新版本无需clone，直接使用上下文
    start = time.time()

    # 过滤nation表：使用Filter_Condition封装
    filter_condition1 = Filter_Condition(
        input_table_name='nation',
        selected_columns=['N_NATIONKEY'],
        filter_func=filter1,
        save_old=False,
        output_table_name='filter_nation'
    )
    tmp = tmp.apply_filter(filter_condition1)

    # join nation with supplier
    condition = Join_Condition(
        left_col_names=['N_NATIONKEY'],
        right_col_names=['s_nationkey'],
        right_projection=['s_suppkey'],
        left_table_name='filter_nation',
        right_table_name='supplier',
        save_left=True,  # 对应老版本drop_left=False
        save_right=True,  # 对应老版本drop_right=False
        left_sorted=True,
        left_unique=True,
        res_table_name='temp'
    )
    tmp = tmp.Join(condition)

    # join supplier with partsupp
    condition = Join_Condition(
        left_col_names=['s_suppkey'],
        right_col_names=['ps_suppkey'],
        right_projection=['ps_supplycost', 'ps_availqty'],
        left_table_name='temp',
        right_table_name='partsupp',
        save_left=True,  # 对应老版本drop_left=False
        save_right=True,  # 对应老版本drop_right=False
        left_sorted=True,
        left_unique=True,
        res_table_name='temp'
    )
    tmp = tmp.Join(condition)

    # 第一次聚合操作（无分组）
    condition = Aggregate_Condition(
        input_table_name="temp",
        aggregate_funcs=['sum'],
        group_by=None,  # non group-by
        prepare_func=prepare,
        alias=['revenue'],
        master_device=0
    )
    agg_result = tmp.aggregate(condition)
    lower_bound = agg_result.get_table_by_name('agg').get_column_by_id('revenue').get_data()

    # 重新join nation with supplier（第二分支）
    condition = Join_Condition(
        left_col_names=['N_NATIONKEY'],
        right_col_names=['s_nationkey'],
        right_projection=['s_suppkey'],
        left_table_name='filter_nation',
        right_table_name='supplier',
        left_sorted=True,
        left_unique=True,
        res_table_name='temp'
    )
    tmp = tmp.Join(condition)

    # 重新join supplier with partsupp（第二分支）
    condition = Join_Condition(
        left_col_names=['s_suppkey'],
        right_col_names=['ps_suppkey'],
        right_projection=['ps_supplycost', 'ps_availqty', 'ps_partkey'],
        left_table_name='temp',
        right_table_name='partsupp',
        left_sorted=True,
        left_unique=True,
        res_table_name='temp'
    )
    tmp = tmp.Join(condition)

    # 第二次聚合操作（按ps_partkey分组）
    condition = Aggregate_Condition(
        input_table_name="temp",
        aggregate_funcs=['sum'],
        group_by=['ps_partkey'],
        prepare_func=prepare1,
        alias=['value'],
        select_cols=['ps_partkey'],
        master_device=0
    )
    tmp = tmp.aggregate(condition)

    # 过滤聚合结果：传递lower_bound参数
    filter_condition2 = Filter_Condition(
        input_table_name='agg',
        selected_columns=['ps_partkey', 'value'],
        filter_func=filter2,
        save_old=False,
        output_table_name='filter_agg',
        args=[lower_bound]
    )
    tmp = tmp.apply_filter(filter_condition2)

    # 排序操作
    res = tmp.order_by('filter_agg', [['value', True]])

    # 结果处理
    torch.cuda.synchronize()
    end = time.time()

    return end - start, res


# 主函数：新版本上下文初始化
# if __name__ == '__main__':
#     from test_workloads.TPCH.info.sqls import sql11  # 导入对应的SQL
#
#     # 设置工作目录
#     home_path = os.getcwd().rsplit('/', maxsplit=3)[0]
#     os.chdir(home_path)
#     print(f"Working Directory: {home_path}")
#
#     # 初始化上下文
#     context = init_context_from_SQL(sql=sql11, db=tpch_config.database_name, device='cuda')
#
#     # 执行查询
#     elapsed_time, result = query11(context)
#     print(f"Query Execution Time: {elapsed_time:.2f}s")
#     print("Query Result:")
#     print(result.get_DataFrame())
