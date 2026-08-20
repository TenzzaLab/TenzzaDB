import time
import torch
import os
import sys

# 导入新版本所需模块
from src.execution.operator.SQL_Projection.Projection_Condition import Projection_Condition
from src.execution.operator.aggregate.aggregate_condition import Aggregate_Condition
from src.execution.operator.filter.Filter_Condition import Filter_Condition
from src.execution.operator.join.Join_Condition import Join_Condition
from src.storage.Table import Table
# from test_workloads.TPCH import tpch_config


# 过滤函数修改：适配新版本，仅接收Table参数，返回mask
def filter1(table: Table, args = None):
    mask = table.get_column_by_id('p_name').like('%yellow%')
    return mask


def prepare(morsel):
    # l_extendedprice*(1-l_discount) - ps_supplycost*l_quantity
    return [morsel.get_column_by_id('amount')]


def project_func(morsel):
    # 新版本投影函数移除str_mask参数，返回列值列表
    col1 = morsel.get_column_by_id('n_name')
    col2 = morsel.get_column_by_id('o_orderdate').get_year()
    col3 = morsel.get_column_by_id('l_extendedprice') * (1 - morsel.get_column_by_id('l_discount')) - \
           morsel.get_column_by_id('ps_supplycost') * morsel.get_column_by_id('l_quantity')
    return [col1, col2, col3]


def query9(context):
    tmp = context  # 新版本无需clone，直接使用上下文
    start = time.time()

    # join supplier with nation
    condition = Join_Condition(
        left_col_names=['n_nationkey'],
        right_col_names=['s_nationkey'],
        left_projection=['n_name'],
        right_projection=['s_suppkey'],
        left_table_name='nation',
        right_table_name='supplier',
        left_sorted=True,
        left_unique=True,
        res_table_name='temp'  # 明确指定结果表名
    )
    tmp = tmp.Join(condition)  # 新版本需要将结果赋值给tmp

    # 过滤part表：使用Filter_Condition封装
    filter_condition1 = Filter_Condition(
        input_table_name='part',
        selected_columns=['P_PARTKEY'],
        filter_func=filter1,
        save_old=False,
        output_table_name='filter_part'
    )
    tmp = tmp.apply_filter(filter_condition1)

    # join region with nation
    condition = Join_Condition(
        left_col_names=['P_PARTKEY'],
        right_col_names=['PS_PARTKEY'],
        right_projection=['PS_SUPPKEY', 'PS_SUPPLYCOST', 'PS_PARTKEY'],
        left_table_name='filter_part',
        right_table_name='partsupp',
        left_sorted=True,
        left_unique=True,
        res_table_name='temp2'
    )
    tmp = tmp.Join(condition)

    # join temp1 temp2
    condition = Join_Condition(
        left_col_names=['s_suppkey'],
        right_col_names=['ps_suppkey'],
        left_projection=['n_name'],
        right_projection=['PS_SUPPLYCOST', 'PS_SUPPKEY', 'PS_PARTKEY'],
        left_table_name='temp',
        right_table_name='temp2',
        left_sorted=True,
        left_unique=True,
        res_table_name='temp'  # 覆盖原temp表
    )
    tmp = tmp.Join(condition)

    # join orders with customer
    condition = Join_Condition(
        left_col_names=['o_orderkey'],
        right_col_names=['l_orderkey'],
        left_projection=['o_orderdate'],
        right_projection=['L_SUPPKEY', 'L_EXTENDEDPRICE', 'L_DISCOUNT', 'l_partkey', 'l_quantity'],
        left_table_name='orders',
        right_table_name='lineitem',
        left_sorted=True,
        left_unique=True,
        res_table_name='temp2'
    )
    tmp = tmp.Join(condition)

    # join partsupp with lineitem
    condition = Join_Condition(
        left_col_names=['PS_PARTKEY', 'PS_SUPPKEY'],
        right_col_names=['L_PARTKEY', 'L_SUPPKEY'],
        left_projection=['PS_SUPPLYCOST', 'n_name'],
        right_projection=['L_EXTENDEDPRICE', 'L_DISCOUNT', 'l_quantity', 'o_orderdate'],
        left_table_name='temp',
        right_table_name='temp2',
        left_unique=True,
        # mode='index'  # 明确指定连接模式
    )
    tmp = tmp.Join(condition)

    # 投影操作：使用Projection_Condition封装
    project_condition = Projection_Condition(
        projection_func=project_func,
        input_table_name='temp',
        output_table_name='project_temp',
        alias=['n_name', 'o_year', 'amount']
    )
    tmp = tmp.apply_projection(project_condition)

    # 聚合操作：使用新版本Aggregate_Condition
    condition = Aggregate_Condition(
        input_table_name="project_temp",
        aggregate_funcs=['sum'],
        group_by=['o_year', 'n_name'],
        prepare_func=prepare,
        alias=['sum_profit'],
        select_cols=['n_name', 'o_year'],
        master_device=0
    )
    tmp = tmp.aggregate(condition)

    # 排序操作
    res = tmp.order_by('agg', [['n_name', False], ['o_year', True]])

    # 结果处理
    torch.cuda.synchronize()
    end = time.time()

    return end - start, res


# 主函数：新版本上下文初始化
# if __name__ == '__main__':
#     from test_workloads.TPCH.info.sqls import sql9  # 导入对应的SQL
#
#     # 设置工作目录
#     home_path = os.getcwd().rsplit('/', maxsplit=3)[0]
#     os.chdir(home_path)
#     print(f"Working Directory: {home_path}")
#
#     # 初始化上下文
#     context = init_context_from_SQL(sql=sql9, db=tpch_config.database_name, device='cuda')
#
#     # 执行查询
#     elapsed_time, result = query9(context)
#     print(f"Query Execution Time: {elapsed_time:.2f}s")
#     print("Query Result:")
#     print(result.get_DataFrame())
