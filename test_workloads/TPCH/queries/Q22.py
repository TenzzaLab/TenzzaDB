import time
import os
import sys
import torch

# from src.Query_Context.Query_Context import init_context_from_SQL
from src.execution.operator.SQL_Projection.Projection_Condition import Projection_Condition
from src.execution.operator.aggregate.aggregate_condition import Aggregate_Condition
from src.execution.operator.filter.Filter_Condition import Filter_Condition
from src.execution.operator.join.Join_Condition import Join_Condition
from src.storage.Table import Table
from test_workloads.TPCH import tpch_config


def filter1(table: Table, args = None):
    mask = torch.logical_and(
        table.get_column_by_id('cntrycode').isin(['11', '12', '13', '14', '15', '16', '17']),
        table.get_column_by_id('c_acctbal') > args[0]
    )
    return mask


def filter4(table: Table, args = None):
    mask = torch.logical_and(
        table.get_column_by_id('cntrycode').isin(['11', '12', '13', '14', '15', '16', '17']),
        table.get_column_by_id('c_acctbal') > 0
    )
    return mask


def prepare(morsel):
    return [morsel.get_column_by_id('c_acctbal')]


def prepare1(morsel):
    return [None, morsel.get_column_by_id('c_acctbal')]


def project_func(morsel):
    col1 = morsel.get_column_by_id('c_phone').substring(0, 2)
    col2 = morsel.get_column_by_id('C_CUSTKEY')
    col3 = morsel.get_column_by_id('C_ACCTBAL')
    return [col1, col2, col3]


def query22(context):
    tmp = context
    start = time.time()

    # 投影操作：customer表投影
    project_condition = Projection_Condition(
        projection_func=project_func,
        input_table_name='customer',
        output_table_name='project_customer',
        alias=['cntrycode', 'c_custkey', 'C_ACCTBAL']
    )
    tmp = tmp.apply_projection(project_condition)

    # 过滤操作：filter4（反过滤）
    filter_condition4 = Filter_Condition(
        input_table_name='project_customer',
        selected_columns=['C_ACCTBAL'],
        filter_func=filter4,
        save_old=True,
        output_table_name='filter_project_customer',
    )
    tmp = tmp.apply_filter(filter_condition4)

    # 聚合操作1：计算平均值（drop_old=True → save_old=False）
    agg_condition1 = Aggregate_Condition(
        input_table_name="filter_project_customer",
        aggregate_funcs=['avg'],
        group_by=None,
        prepare_func=prepare,
        master_device=0,
        save_old=False,
        alias=['avg_acctbal']
    )
    tmp = tmp.aggregate(agg_condition1)
    res = tmp.get_table_by_name('agg').get_column_by_id('avg_acctbal').get_data().item()
    print(res)

    # 过滤操作：filter1（带参数）
    filter_condition1 = Filter_Condition(
        input_table_name='project_customer',
        selected_columns=['cntrycode', 'c_acctbal', 'c_custkey'],
        filter_func=filter1,
        save_old=True,
        output_table_name='filter_project_customer',
        args=[res]
    )
    tmp = tmp.apply_filter(filter_condition1)

    # 连接操作1（drop_left=False → save_left=True）
    join_condition1 = Join_Condition(
        left_col_names=['c_custkey'],
        right_col_names=['o_custkey'],
        left_projection=['cntrycode', 'C_ACCTBAL'],
        left_table_name='filter_project_customer',
        right_table_name='orders',
        left_flag=True,
        semi_flag=True,
        anti_flag=True,
        left_sorted=True,
        left_unique=True,
        save_left=True,
        res_table_name='temp'
    )
    tmp = tmp.Join(join_condition1)


    agg_condition2 = Aggregate_Condition(
        input_table_name="temp",
        aggregate_funcs=['count_star', 'sum'],
        group_by=['cntrycode'],
        prepare_func=prepare1,
        alias=['numcust', 'totacctbal'],
        select_cols=['cntrycode'],
        master_device=0,
        save_old=False
    )
    tmp = tmp.aggregate(agg_condition2)

    # 排序操作
    tmp.order_by(
        table_name='agg',
        order_by=[['cntrycode', False]]
    )

    torch.cuda.synchronize()
    end = time.time()
    return end - start, tmp.get_table_by_name('agg')


# if __name__ == '__main__':
#     from test_workloads.TPCH.info.sqls import sql22
#
#     home_path = os.getcwd().rsplit('/', maxsplit=3)[0]
#     os.chdir(home_path)
#     sys.path.append(home_path)
#     print(f"Project Root Path: {home_path}")
#
#     context = init_context_from_SQL(
#         sql=sql22,
#         db=tpch_config.database_name,
#         device='cuda'
#     )
#
#     elapsed_time, result = query22(context)
#     print(f"Query Execution Time: {elapsed_time:.2f}s")
#     print("Final Result (sorted agg table):")
#     print(result.get_DataFrame())