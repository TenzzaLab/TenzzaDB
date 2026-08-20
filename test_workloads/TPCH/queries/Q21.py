import time
import os
import sys
import torch.cuda


from src.execution.operator.SQL_Projection.Projection_Condition import Projection_Condition
from src.execution.operator.aggregate.aggregate_condition import Aggregate_Condition
from src.execution.operator.filter.Filter_Condition import Filter_Condition
from src.execution.operator.join.Join_Condition import Join_Post_Filter, Join_Condition
from src.storage.Table import Table
from test_workloads.TPCH import tpch_config


def filter1(table: Table, args = None):
    mask = table.get_column_by_id('l_receiptdate') > table.get_column_by_id('l_commitdate')
    return mask


def filter2(table: Table, args = None):
    mask = table.get_column_by_id('o_orderstatus').eq('F')
    return mask


def filter4(table: Table, args = None):
    mask = table.get_column_by_id('n_name').eq('FRANCE')
    return mask


def filter3(left_table, right_table, left_idx, right_idx):
    left_data = left_table.get_column_by_id('l_suppkey').data[left_idx]
    right_data = right_table.get_column_by_id('l_suppkey').data[right_idx]
    return right_data != left_data


def prepare(morsel):
    return [None]


def query21(context):
    tmp = context
    start = time.time()

    jpf = Join_Post_Filter(filter_function=filter3)

    filter_condition_nation = Filter_Condition(
        input_table_name='nation',
        selected_columns=['n_nationkey'],
        filter_func=filter4,
        output_table_name='filter_nation'
    )
    tmp = tmp.apply_filter(filter_condition_nation)

    join1 = Join_Condition(
        left_col_names=['n_nationkey'],
        right_col_names=['s_nationkey'],
        right_projection=['s_name', 's_suppkey'],
        left_table_name='filter_nation',
        right_table_name='supplier',
        left_sorted=True,
        left_unique=True,
        res_table_name='temp'
    )
    tmp = tmp.Join(join1)

    filter_condition_lineitem1 = Filter_Condition(
        input_table_name='lineitem',
        selected_columns=['l_orderkey', 'l_suppkey'],
        filter_func=filter1,
        save_old=True,
        output_table_name='filter_lineitem',
    )
    tmp = tmp.apply_filter(filter_condition_lineitem1)

    join2 = Join_Condition(
        left_col_names=['s_suppkey'],
        right_col_names=['l_suppkey'],
        left_projection=['s_name'],
        right_projection=['l_orderkey', 'l_suppkey'],
        left_table_name='temp',
        right_table_name='filter_lineitem',
        save_right=True,
        left_sorted=True,
        left_unique=True,
        res_table_name='temp'
    )
    tmp = tmp.Join(join2)

    filter_condition_orders = Filter_Condition(
        input_table_name='orders',
        selected_columns=['o_orderkey'],
        filter_func=filter2,
        output_table_name='filter_orders'
    )
    tmp = tmp.apply_filter(filter_condition_orders)

    join3 = Join_Condition(
        left_col_names=['o_orderkey'],
        right_col_names=['l_orderkey'],
        right_projection=['l_orderkey', 'l_suppkey', 's_name'],
        left_table_name='filter_orders',
        right_table_name='temp',
        left_sorted=True,
        left_unique=True,
        res_table_name='temp'
    )
    tmp = tmp.Join(join3)

    join4 = Join_Condition(
        left_col_names=['l_orderkey'],
        right_col_names=['l_orderkey'],
        right_projection=['l_orderkey', 'l_suppkey', 's_name'],
        left_table_name='lineitem',
        right_table_name='temp',
        semi_flag=True,
        left_flag= False,
        filter_func=jpf,
        save_left=True,
        left_sorted=False,
        left_unique=False,
        res_table_name='temp'
    )
    tmp = tmp.Join(join4)

    filter_condition_lineitem2 = Filter_Condition(
        input_table_name='lineitem',
        selected_columns=['l_orderkey', 'l_suppkey'],
        filter_func=filter1,
        save_old=True,
        output_table_name='filter_lineitem'
    )
    tmp = tmp.apply_filter(filter_condition_lineitem2)

    join6 = Join_Condition(
        left_col_names=['l_orderkey'],
        right_col_names=['l_orderkey'],
        right_projection=['s_name'],
        left_table_name='filter_lineitem',
        right_table_name='temp',
        semi_flag=True,
        left_flag=False,
        filter_func=jpf,
        anti_flag=True,
        left_sorted=False,
        left_unique=False,
        res_table_name='temp'
    )
    tmp = tmp.Join(join6)

    agg_condition = Aggregate_Condition(
        input_table_name="temp",
        aggregate_funcs=['count_star'],
        group_by=['s_name'],
        prepare_func=prepare,
        alias=['numwait'],
        select_cols=['s_name'],
        master_device=0,
        save_old=True
    )
    tmp = tmp.aggregate(agg_condition)

    res = tmp.order_by(
        table_name='agg',
        order_by=[['numwait', True], ['s_name', False]]
    )

    torch.cuda.synchronize()
    end = time.time()
    return end - start, res


# if __name__ == '__main__':
#     from test_workloads.TPCH.info.sqls import sql21
#
#     home_path = os.getcwd().rsplit('/', maxsplit=3)[0]
#     os.chdir(home_path)
#     sys.path.append(home_path)
#     print(f"Project Root Path: {home_path}")
#
#     context = init_context_from_SQL(
#         sql=sql21,
#         db=tpch_config.database_name,
#         device='cuda'
#     )
#
#     elapsed_time, result = query21(context)
#     print(f"Query Execution Time: {elapsed_time:.2f}s")
#     print("Final Result (sorted agg table):")
#     print(result.get_DataFrame())