import time
import torch
import os
import sys

# 导入新版本所需模块
from src.execution.operator.SQL_Projection.Projection_Condition import Projection_Condition
from src.execution.operator.aggregate.aggregate_condition import Aggregate_Condition
from src.execution.operator.filter.Filter_Condition import Filter_Condition
from src.execution.operator.join.Join_Condition import Join_Post_Filter, Join_Condition
from src.storage.Table import Table
# from test_workloads.TPCH import tpch_config


# 移除老版本未使用的导入


# 过滤函数修改：适配新版本，仅接收Table参数，返回mask
def filter1(table: Table, args = None):
    mask = table.get_column_by_id('r_name').eq('AMERICA')
    return mask


def filter2(table: Table, args = None):
    mask = torch.logical_and(
        table.get_column_by_id('o_orderdate') >= '1995-01-01',
        table.get_column_by_id('o_orderdate') <= '1996-12-31'
    )
    return mask


def filter3(table: Table, args = None):
    mask = table.get_column_by_id('p_type').eq('ECONOMY ANODIZED STEEL')
    return mask


def prepare(morsel):
    # l_extendedprice*(1-l_discount)
    return [morsel.get_column_by_id('volume'), morsel.get_column_by_id('case_volume')]


def project_func(morsel):
    # 新版本投影函数移除str_mask参数
    col1 = morsel.get_column_by_id('n_name')
    col2 = morsel.get_column_by_id('o_orderdate').get_year()
    col3 = morsel.get_column_by_id('l_extendedprice') * (1 - morsel.get_column_by_id('l_discount'))
    col4 = Table.calculate_case(col3, 0.0, col1.eq('BRAZIL'))
    return [col2, col3, col4]


def project_func1(morsel):
    # 新版本投影函数移除str_mask参数
    col1 = morsel.get_column_by_id('o_year')
    col2 = morsel.get_column_by_id('case_revenue') / morsel.get_column_by_id('revenue')
    return [col1, col2]


def query8(context):
    tmp = context
    start = time.time()

    # 初始化Join后置过滤
    jpf = Join_Post_Filter(filter_function=filter3)  # 新版本简化参数

    # 过滤region表：使用Filter_Condition封装
    filter_condition1 = Filter_Condition(
        input_table_name='region',
        selected_columns=['r_regionkey'],
        filter_func=filter1,
        save_old=True,
        output_table_name='filter_region'
    )
    tmp = tmp.apply_filter(filter_condition1)

    #  join region with nation
    condition = Join_Condition(
        left_col_names=['r_regionkey'],
        right_col_names=['n_regionkey'],
        right_projection=['n_nationkey'],
        left_table_name='filter_region',
        right_table_name='nation',
        save_left=False,
        save_right=True,
        left_sorted=True,
        left_unique=True,
        res_table_name='temp'
    )
    tmp = tmp.Join(condition)  # 新版本需要将结果赋值给tmp

    #  join nation with customer
    condition = Join_Condition(
        left_col_names=['n_nationkey'],
        right_col_names=['c_nationkey'],
        right_projection=['c_custkey'],
        left_table_name='temp',
        right_table_name='customer',
        left_sorted=True,
        left_unique=True,
        res_table_name='temp'  # 覆盖原temp表
    )
    tmp = tmp.Join(condition)

    # 过滤orders表
    filter_condition2 = Filter_Condition(
        input_table_name='orders',
        selected_columns=['o_custkey', 'o_orderdate', 'o_orderkey'],
        filter_func=filter2,
        save_old=False,
        output_table_name='filter_orders'
    )
    tmp = tmp.apply_filter(filter_condition2)

    #  join orders with customer
    condition = Join_Condition(
        left_col_names=['c_custkey'],
        right_col_names=['o_custkey'],
        right_projection=['o_orderdate', 'o_orderkey'],
        left_table_name='temp',
        right_table_name='filter_orders',
        left_sorted=True,
        left_unique=True,
        res_table_name='temp'
    )
    tmp = tmp.Join(condition)

    #  join temp and lineitem
    condition = Join_Condition(
        left_col_names=['o_orderkey'],
        right_col_names=['l_orderkey'],
        left_projection=['o_orderdate'],
        right_projection=['L_SUPPKEY', 'L_EXTENDEDPRICE', 'L_DISCOUNT', 'l_partkey'],
        left_table_name='temp',
        right_table_name='lineitem',
        left_sorted=True,
        left_unique=True,
        res_table_name='temp'
    )
    tmp = tmp.Join(condition)

    # 过滤part表
    filter_condition3 = Filter_Condition(
        input_table_name='part',
        selected_columns=['p_partkey'],
        filter_func=filter3,
        save_old=False,
        output_table_name='filter_part'
    )
    tmp = tmp.apply_filter(filter_condition3)

    #  join part and lineitem
    condition = Join_Condition(
        left_col_names=['p_partkey'],
        right_col_names=['l_partkey'],
        right_projection=['L_SUPPKEY', 'L_EXTENDEDPRICE', 'L_DISCOUNT', 'o_orderdate'],
        left_table_name='filter_part',
        right_table_name='temp',
        left_sorted=True,
        left_unique=True,
        res_table_name='temp'
    )
    tmp = tmp.Join(condition)

    #  join supplier with lineitem
    condition = Join_Condition(
        left_col_names=['s_suppkey'],
        right_col_names=['l_suppkey'],
        left_projection=['s_nationkey'],
        right_projection=['L_EXTENDEDPRICE', 'L_DISCOUNT', 'o_orderdate'],
        left_table_name='supplier',
        right_table_name='temp',
        left_sorted=True,
        left_unique=True,
        res_table_name='temp'
    )
    tmp = tmp.Join(condition)

    #  join supplier with nation
    condition = Join_Condition(
        left_col_names=['n_nationkey'],
        right_col_names=['s_nationkey'],
        left_projection=['n_name'],
        right_projection=['L_EXTENDEDPRICE', 'L_DISCOUNT', 'o_orderdate'],
        left_table_name='nation',
        right_table_name='temp',
        left_sorted=True,
        left_unique=True,
        res_table_name='temp'
    )
    tmp = tmp.Join(condition)

    project_condition = Projection_Condition(projection_func=project_func,
        input_table_name='temp',
        output_table_name='project_temp', alias=['o_year', 'volume', 'case_volume'])
    # 投影操作：新版本使用apply_projection，指定输出表名
    tmp = tmp.apply_projection(project_condition)

    # 聚合操作：使用新版本Aggregate_Condition
    condition = Aggregate_Condition(
        input_table_name="project_temp",
        aggregate_funcs=['sum', 'sum'],
        group_by=['o_year'],
        prepare_func=prepare,
        alias=['revenue', 'case_revenue'],  # 替换老版本的agg_column_names
        select_cols=['o_year'],
        master_device=0
    )
    tmp = tmp.aggregate(condition)

    project_condition2 = Projection_Condition(projection_func=project_func1,
                                              input_table_name='agg',
                                              output_table_name='project_AGG',
                                              alias = ['o_year', 'mkt_share'])
    # 投影操作
    tmp = tmp.apply_projection(project_condition2)

    # 结果处理
    torch.cuda.synchronize()
    res = tmp.get_table_by_name('project_AGG')
    torch.cuda.synchronize()
    end = time.time()

    return end - start, res


# 主函数：新版本上下文初始化
# if __name__ == '__main__':
#     from test_workloads.TPCH.info.sqls import sql8  # 导入对应的SQL
#
#     # 设置工作目录
#     home_path = os.getcwd().rsplit('/', maxsplit=3)[0]
#     os.chdir(home_path)
#     print(f"Working Directory: {home_path}")
#
#     # 初始化上下文
#     context = init_context_from_SQL(sql=sql8, db=tpch_config.database_name, device='cuda')
#
#     # 执行查询
#     elapsed_time, result = query8(context)
#     print(f"Query Execution Time: {elapsed_time:.2f}s")
#     print("Query Result:")
#     print(result.get_DataFrame())
