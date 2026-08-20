import time
import torch
import os
import sys

# 1. 新版本模块导入：替换老版本Components/parallel为src下的模块化路径
from src.execution.operator.SQL_Projection.Projection_Condition import Projection_Condition
from src.execution.operator.aggregate.aggregate_condition import Aggregate_Condition
from src.execution.operator.filter.Filter_Condition import Filter_Condition
from src.execution.operator.join.Join_Condition import Join_Post_Filter, Join_Condition
from src.storage.Table import Table
# from test_workloads.TPCH import tpch_config

def filter1(table: Table, args = None):
    mask = torch.logical_and(
        table.get_column_by_id('l_shipdate') >= 19950101,
        table.get_column_by_id('l_shipdate') < 19960101
    )
    return mask


def filter2(table: Table, args = None):
    # 保留原逻辑：p_name以"orange"开头
    mask = table.get_column_by_id('p_name').prefix('orange')
    return mask


def filter4(table: Table, args = None):
    # 保留原逻辑：n_name == 'FRANCE'
    mask = table.get_column_by_id('n_name').eq('FRANCE')
    return mask


# 3. Join过滤函数适配：移除left_projection/right_projection/str_mask参数
def filter3(left_table, right_table, left_idx, right_idx):
    # 保留原逻辑：ps_availqty > sum_quantity
    left_data = left_table.get_column_by_id('sum_quantity').data[left_idx]
    right_data = right_table.get_column_by_id('ps_availqty').data[right_idx]
    return right_data > left_data

def project_func(morsel):
    col1 = morsel.get_column_by_id('sum_quantity') * 0.5
    col2 = morsel.get_column_by_id('l_suppkey')
    col3 = morsel.get_column_by_id('l_partkey')
    return [col1, col2, col3]

def prepare(morsel):
    return [morsel.get_column_by_id('l_quantity')]


def prepare1(morsel):
    return [morsel.get_column_by_id('total_revenue')]


def query20(context):
    tmp = context
    start = time.time()

    # -------------------------- 初始化Join后置过滤器 --------------------------
    # 老版本left_projection/right_projection参数移除，过滤逻辑通过filter3内部列名绑定
    jpf = Join_Post_Filter(filter_function=filter3)

    # -------------------------- 1. 过滤part表 + Join part×partsupp --------------------------

    filter_condition_part = Filter_Condition(
        input_table_name='part',
        selected_columns=['p_partkey'],
        filter_func=filter2,
        save_old=False,
        output_table_name='filter_part'
    )
    tmp = tmp.apply_filter(filter_condition_part)

    # 1.2 Join1：filter_part × partsupp（保留semi_flag=True）
    join1 = Join_Condition(
        left_col_names=['p_partkey'],
        right_col_names=['ps_partkey'],
        right_projection=['ps_availqty', 'ps_partkey', 'ps_suppkey'],
        left_table_name='filter_part',
        right_table_name='partsupp',
        semi_flag=True,  # 保留半连接标记
        left_flag= False,
        left_sorted=True,
        left_unique=True,
        res_table_name='temp'
    )
    tmp = tmp.Join(join1)

    # -------------------------- 2. 过滤lineitem + 聚合 + 投影 --------------------------

    filter_condition_lineitem = Filter_Condition(
        input_table_name='lineitem',
        selected_columns=['l_quantity', 'l_partkey', 'l_suppkey'],
        filter_func=filter1,
        save_old=False,
        output_table_name='filter_lineitem'
    )
    tmp = tmp.apply_filter(filter_condition_lineitem)


    agg_lineitem = Aggregate_Condition(
        input_table_name="filter_lineitem",
        aggregate_funcs=['sum'],
        group_by=['l_partkey', 'l_suppkey'],
        prepare_func=prepare,
        alias=['sum_quantity'],
        select_cols=['l_partkey', 'l_suppkey'],
        master_device=0
    )
    tmp = tmp.aggregate(agg_lineitem)


    project_agg = Projection_Condition(
        projection_func=project_func,
        input_table_name='agg',  # 聚合结果表名
        output_table_name='project_agg',
        alias=['sum_quantity', 'l_suppkey', 'l_partkey']
    )
    tmp = tmp.apply_projection(project_agg)

    # -------------------------- 3. Join2：project_agg × temp（带过滤） --------------------------
    join2 = Join_Condition(
        left_col_names=['l_partkey', 'l_suppkey'],
        right_col_names=['ps_partkey', 'ps_suppkey'],
        right_projection=['ps_suppkey'],
        left_table_name='project_agg',
        right_table_name='temp',
        mode=Join_Condition.join_modes.index,
        filter_func=jpf,  # 应用后置过滤
        semi_flag=True,  # 保留半连接标记
        left_sorted=True,
        left_unique=True,
        left_flag=False,
        res_table_name='temp'  # 覆盖原temp表
    )
    tmp = tmp.Join(join2)

    # -------------------------- 4. 过滤nation + Join3：nation×supplier --------------------------
    # 4.1 过滤nation：老版本apply_filter(filter4, 'nation', None, False)
    filter_condition_nation = Filter_Condition(
        input_table_name='nation',
        selected_columns=['n_nationkey'],
        filter_func=filter4,
        save_old=False,
        output_table_name='filter_nation'
    )
    tmp = tmp.apply_filter(filter_condition_nation)

    # 4.2 Join3：filter_nation × supplier（指定res_table_name='temp2'）
    join3 = Join_Condition(
        left_col_names=['n_nationkey'],
        right_col_names=['s_nationkey'],
        right_projection=['s_name', 's_address', 's_suppkey'],  # 原参数不变
        left_table_name='filter_nation',
        right_table_name='supplier',
        res_table_name='temp2',
        left_sorted=True,
        left_unique=True
    )
    tmp = tmp.Join(join3)

    # -------------------------- 5. Join4：temp2 × temp（保留semi_flag/left_flag） --------------------------
    join4 = Join_Condition(
        left_col_names=['s_suppkey'],
        right_col_names=['ps_suppkey'],
        left_projection=['s_name', 's_address'],  # 原参数不变
        left_table_name='temp2',
        right_table_name='temp',
        semi_flag=True,  # 保留半连接标记
        left_flag=True,  # 保留左表标记
        left_sorted=True,
        left_unique=True,
        res_table_name='temp'  # 覆盖原temp表
    )
    tmp = tmp.Join(join4)

    end = time.time()
    return end - start,  tmp.get_table_by_name('temp')


# if __name__ == '__main__':
#     from test_workloads.TPCH.info.sqls import sql20  # 导入对应SQL
#
#     # 路径适配：与老版本root_path逻辑一致
#     home_path = os.getcwd().rsplit('/', maxsplit=3)[0]
#     os.chdir(home_path)
#     sys.path.append(home_path)
#     print(f"Project Root Path: {home_path}")
#
#     # 初始化上下文（新版本核心：替代老版本DB_Context）
#     context = init_context_from_SQL(
#         sql=sql20,
#         db=tpch_config.database_name,
#         device='cuda'  # 保留老版本CUDA设备
#     )
#
#     # 执行查询
#     elapsed_time, result = query20(context)
#     print(f"Query Execution Time: {elapsed_time:.2f}s")
#     print("Final Result (temp table):")
#     print(result.get_DataFrame())  # 新版本通过get_DataFrame()获取结果