import time
import os
import torch


from src.execution.operator.aggregate.aggregate_condition import Aggregate_Condition
from src.execution.operator.filter.Filter_Condition import Filter_Condition
from src.execution.operator.join.Join_Condition import Join_Condition, Join_Post_Filter
from src.execution.operator.SQL_Projection.Projection_Condition import Projection_Condition
from src.storage.Table import Table
# from test_workloads.TPCH import tpch_config
# from test_workloads.TPCH.info.sqls import sql7


def filter1(table: Table, args = None):
    mask = torch.logical_or(
        table.get_column_by_id('n_name').eq('FRANCE'),
        table.get_column_by_id('n_name').eq('UNITED STATES')
    )
    return mask


def filter2(table: Table, args = None):
    mask = torch.logical_and(
        table.get_column_by_id('l_shipdate') >= '1995-01-01',
        table.get_column_by_id('l_shipdate') <= '1996-12-31'
    )
    return mask


def filter4(table: Table, args = None):
    mask = torch.logical_or(
        table.get_column_by_id('C_NATIONKEY') == 6,
        table.get_column_by_id('C_NATIONKEY') == 24
    )
    res = table.apply_mask_manual(mask, proj=['c_custkey'])
    print(res.length)
    return res


def filter3(left_table, right_table, left_idx, right_idx):
    left_data = left_table.get_column_by_id('supp_nation').get_data()
    left_data = left_data[left_idx]
    right_data = right_table.get_column_by_id('cust_nation').get_data()
    print(right_data.shape[0], torch.max(right_idx))
    right_data = right_data[right_idx]
    torch.cuda.synchronize()
    mask = left_data != right_data
    return mask


def prepare(morsel):
    return [morsel.get_column_by_id('volume')]


def project_func(morsel):
    col1 = morsel.get_column_by_id('supp_nation')
    col2 = morsel.get_column_by_id('cust_nation')
    col3 = morsel.get_column_by_id('l_shipdate').get_year()
    col4 = morsel.get_column_by_id('l_extendedprice') * (1 - morsel.get_column_by_id('l_discount'))
    return [col1, col2, col3, col4]




def query7(context, debug=False):
    tmp = context
    start = time.time()

    jpf = Join_Post_Filter(
        filter_function=filter3
    )

    filter_condition1 = Filter_Condition(
        input_table_name='nation',
        selected_columns=['N_NATIONKEY', 'N_NAME'],
        filter_func=filter1,
        save_old=True
    )
    tmp = tmp.apply_filter(filter_condition1)

    condition1 = Join_Condition(
        left_col_names=['N_NATIONKEY'],
        right_col_names=['C_NATIONKEY'],
        left_projection=['n_name'],
        right_projection=['c_custkey'],
        left_table_name='filter_nation',
        right_table_name='customer',
        save_left=True,
        save_right=True,
        left_sorted=True,
        left_unique=True,
        alias=["cust_nation", "c_custkey"]
    )
    tmp = tmp.Join(condition1)

    condition2 = Join_Condition(
        left_col_names=['c_custkey'],
        right_col_names=['o_custkey'],
        left_projection=['cust_nation'],
        right_projection=['o_orderkey'],
        left_table_name='temp',
        right_table_name='orders',
        save_left=True,
        save_right=True,
        left_sorted=True,
        left_unique=True
    )
    tmp = tmp.Join(condition2)

    filter_condition2 = Filter_Condition(
        input_table_name='lineitem',
        selected_columns=['L_ORDERKEY', 'L_SUPPKEY', 'L_EXTENDEDPRICE', 'L_DISCOUNT', 'L_SHIPDATE'],
        filter_func=filter2,
        save_old=True
    )
    tmp = tmp.apply_filter(filter_condition2)

    condition3 = Join_Condition(
        left_col_names=['o_orderkey'],
        right_col_names=['l_orderkey'],
        left_projection=['cust_nation'],
        right_projection=['L_SUPPKEY', 'L_EXTENDEDPRICE', 'L_DISCOUNT', 'L_SHIPDATE'],
        left_table_name='temp',
        right_table_name='filter_lineitem',
        save_left=True,
        save_right=True,
        left_sorted=True,
        left_unique=True
    )
    tmp = tmp.Join(condition3)

    condition4 = Join_Condition(
        left_col_names=['N_NATIONKEY'],
        right_col_names=['S_NATIONKEY'],
        left_projection=['n_name'],
        right_projection=['s_suppkey'],
        left_table_name='filter_nation',
        right_table_name='supplier',
        save_left=True,
        save_right=True,
        left_sorted=True,
        left_unique=True,
        res_table_name="temp2",
        alias=["supp_nation", "s_suppkey"]
    )
    tmp = tmp.Join(condition4)

    condition5 = Join_Condition(
        left_col_names=['s_suppkey'],
        right_col_names=['l_suppkey'],
        left_projection=['supp_nation'],
        right_projection=['cust_nation', 'L_EXTENDEDPRICE', 'L_DISCOUNT', 'L_SHIPDATE'],
        left_table_name='temp2',
        right_table_name='temp',
        filter_func=jpf,
        save_left=True,
        save_right=True,
        left_sorted=True,
        left_unique=True
    )
    tmp = tmp.Join(condition5)

    proj_condition = Projection_Condition(projection_func=project_func, alias = ['supp_nation', 'cust_nation', 'l_year', 'volume'],input_table_name='temp')

    tmp.apply_projection(proj_condition)

    if debug:
        debug_info = tmp.get_table_by_name('project_temp').clone()

    agg_condition = Aggregate_Condition(
        "PROJECTION_temp",
        ['sum'],
        ['supp_nation', 'cust_nation', 'l_year'],
        prepare,
        alias=['revenue'],
        master_device=0,
        select_cols=['supp_nation', 'cust_nation', 'l_year']
    )
    tmp = tmp.aggregate(agg_condition)

    torch.cuda.synchronize()
    res = tmp.get_table_by_name('AGG')
    torch.cuda.synchronize()
    end = time.time()

    if debug:
        return [debug_info], end - start, res
    return end - start, res


# if __name__ == '__main__':
#     home_path = os.getcwd().rsplit('/', maxsplit=3)[0]
#     os.chdir(home_path)
#     print(f"Root path initialized: {home_path}")
#
#     context = init_context_from_SQL(
#         sql=sql7,
#         db=tpch_config.database_name,
#         device='cuda'
#     )
#
#     time_cost, result = query7(context, debug=False)
#     print(f"\nQuery7 execution finished! Time cost: {time_cost:.2f} seconds")
#     print("\nQuery7 aggregate result:")
#     print(result.get_DataFrame())

