import time
import os
import torch

from src.execution.operator.aggregate.aggregate_condition import Aggregate_Condition
from src.execution.operator.filter.Filter_Condition import Filter_Condition
from src.execution.operator.join.Join_Condition import Join_Condition, Join_Post_Filter
from src.storage.Table import Table


def filter1(table: Table, args = None):
    mask = table.get_column_by_id('r_name').eq('ASIA')
    return mask


def filter2(table: Table, args = None):
    mask = torch.logical_and(
        table.get_column_by_id("o_orderdate") >= 19940101,
        table.get_column_by_id("o_orderdate") < 19950101
    )
    return mask


def filter3(left_table, right_table, left_idx, right_idx):
    left_data = left_table.get_column_by_id('S_NATIONKEY').data
    left_data = left_data[left_idx]
    right_data = right_table.get_column_by_id('C_NATIONKEY').data
    right_data = right_data[right_idx]
    mask = left_data == right_data
    return mask


def prepare(morsel):
    return [morsel.get_column_by_id('l_extendedprice') * (1 - morsel.get_column_by_id('l_discount'))]


def query5(context):
    tmp = context
    start = time.time()

    # 初始化Join_Post_Filter（保留原筛选逻辑）
    jpf = Join_Post_Filter(
        filter_function=filter3
    )

    # 处理filter1：封装为Filter_Condition
    filter_condition1 = Filter_Condition(
        input_table_name='region',
        selected_columns=['r_regionkey'],
        filter_func=filter1,
        save_old=True
    )
    tmp = tmp.apply_filter(filter_condition1)

    # join1：保留原参数，补充save_left/save_right，删除mode
    condition1 = Join_Condition(
        left_col_names=['r_regionkey'],
        right_col_names=['n_regionkey'],
        right_projection=['n_nationkey', 'n_name'],
        left_table_name='filter_region',
        right_table_name='nation',
        save_left=True,
        save_right=True,
        left_sorted=True,
        left_unique=True,
        # 保留semi_flag、outer_flag（原逻辑未设置，默认False，显式写出确保兼容）
        semi_flag=False,
        outer_flag=False,
        left_flag=False  # 原left_flag，无特殊设置则为False
    )
    tmp = tmp.Join(condition1)

    # join2：同上，保留核心标记字段
    condition2 = Join_Condition(
        left_col_names=['n_nationkey'],
        right_col_names=['C_NATIONKEY'],
        left_projection=["n_name"],
        right_projection=['C_NATIONKEY', 'C_CUSTKEY'],
        left_table_name='TEMP',
        right_table_name='customer',
        save_left=True,
        save_right=True,
        left_sorted=True,
        left_unique=True,
        semi_flag=False,
        outer_flag=False,
        left_flag=False
    )
    tmp = tmp.Join(condition2)

    # 处理filter2：封装为Filter_Condition
    filter_condition2 = Filter_Condition(
        input_table_name='orders',
        selected_columns=['o_orderkey', 'O_CUSTKEY'],
        filter_func=filter2,
        save_old=True
    )
    tmp = tmp.apply_filter(filter_condition2)

    # join3：保留标记字段，适配新版本参数
    condition3 = Join_Condition(
        left_col_names=['C_CUSTKEY'],
        right_col_names=['O_CUSTKEY'],
        left_projection=["C_NATIONKEY", 'n_name'],
        right_projection=['o_orderkey'],
        left_table_name='TEMP',
        right_table_name='filter_orders',
        save_left=True,
        save_right=True,
        left_sorted=True,
        left_unique=True,
        semi_flag=False,
        outer_flag=False,
        left_flag=False
    )
    tmp = tmp.Join(condition3)

    # join4：保留标记字段
    condition4 = Join_Condition(
        left_col_names=['o_orderkey'],
        right_col_names=['l_orderkey'],
        left_projection=['C_NATIONKEY', 'n_name'],
        right_projection=['L_SUPPKEY', 'L_EXTENDEDPRICE', 'L_DISCOUNT'],
        left_table_name='temp',
        right_table_name='lineitem',
        save_left=True,
        save_right=True,
        left_sorted=True,
        left_unique=True,
        semi_flag=False,
        outer_flag=False,
        left_flag=False
    )
    tmp = tmp.Join(condition4)

    # join5：保留filter_func=jpf及核心标记字段
    condition5 = Join_Condition(
        left_col_names=['S_SUPPKEY'],
        right_col_names=['L_SUPPKEY'],
        right_projection=['L_EXTENDEDPRICE', 'L_DISCOUNT', 'n_name'],
        left_table_name='supplier',
        right_table_name='temp',
        save_left=True,
        save_right=True,
        left_sorted=True,
        left_unique=True,
        filter_func=jpf,
        semi_flag=False,
        outer_flag=False,
        left_flag=False
    )
    tmp = tmp.Join(condition5)

    # Aggregate：调整agg_column_names为alias
    agg_condition = Aggregate_Condition(
        "TEMP",
        ['sum'],
        ['n_name'],
        prepare,
        alias=['revenue'],
        select_cols=['n_name'],
        master_device=0
    )
    tmp = tmp.aggregate(agg_condition)

    # Order By：保持原逻辑
    res = tmp.order_by('agg', [['revenue', True]])

    torch.cuda.synchronize()
    end = time.time()
    return end - start, res


# if __name__ == '__main__':
#     # 初始化根路径与上下文
#     home_path = os.getcwd().rsplit('/', maxsplit=3)[0]
#     os.chdir(home_path)
#     print(f"Root path initialized: {home_path}")
#
#     context = init_context_from_SQL(
#         sql=sql5,
#         db=tpch_config.database_name,
#         device='cuda'
#     )
#
#     # 执行查询并输出结果
#     time_cost, result = query5(context)
#     print(f"\nQuery5 execution finished! Time cost: {time_cost:.2f} seconds")
#     print("\nQuery5 result:")
#     print(result.get_DataFrame())
#
