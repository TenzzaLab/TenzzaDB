import time

import torch
import os
import sys

from src.execution.operator.aggregate.aggregate_condition import Aggregate_Condition
from src.execution.operator.filter.Filter_Condition import Filter_Condition
from src.execution.operator.join.Join_Condition import Join_Post_Filter, Join_Condition
from src.storage.Table import Table


def filter1(table:Table, args = None):
    # .apply_inverse(str_mask[0])
    mask = table.get_column_by_id('r_name').eq('EUROPE')
    return mask

def filter2(table:Table, args = None):
    #p_size = 15 and p_type like '%BRASS'
    mask = torch.logical_and(
        table.get_column_by_id('p_type').suffix('BRASS'),
        table.get_column_by_id('p_size') == 15
    )
    return mask

def filter3(left_table, right_table, left_idx, right_idx):
    left_data = left_table.get_column_by_id('ps_supplycost').data
    left_data = left_data[left_idx]
    right_data =right_table.get_column_by_id('min').data
    right_data  = right_data[right_idx]
    mask = left_data == right_data
    return mask

def prepare(morsel):
    return [morsel.get_column_by_id('ps_supplycost')]




def query2(context):
    tmp = context
    start = time.time()
    # filter
    jpf = Join_Post_Filter(filter_function=filter3)
    # filter
    filter_condition1  = Filter_Condition(input_table_name='region',
                                          selected_columns=['r_regionkey'],
                                          filter_func=filter1, save_old=True)
    tmp = tmp.apply_filter(filter_condition1)
    # join1
    condition = Join_Condition(left_col_names=['r_regionkey'], right_col_names=['n_regionkey'],
                               right_projection=['n_nationkey'],
                               left_table_name='filter_region', right_table_name='nation',
                            save_left=True, save_right=True, left_sorted=True,
                               left_unique=True)
    tmp = tmp.Join(condition)
    # join2
    condition = Join_Condition(left_col_names=['n_nationkey'], right_col_names=['s_nationkey'],
                               right_projection=['s_suppkey'],
                               left_table_name='TEMP', right_table_name='supplier', save_left=False, save_right=True,
                               left_sorted=True, left_unique=True)
    tmp = tmp.Join(condition)
    # join3
    condition = Join_Condition(left_col_names=['s_suppkey'], right_col_names=['ps_suppkey'],
                               right_projection=['ps_partkey', 'ps_supplycost'],
                               left_table_name='TEMP', right_table_name='partsupp', save_left=False, save_right=True,
                               left_sorted=True, left_unique=True)
    tmp = tmp.Join(condition)
    # print(tmp.get_table_by_name('temp').get_DataFrame())
    # aggregate
    condition = Aggregate_Condition("TEMP", ['min'], ['ps_partkey'], prepare, alias=['min'],
                                    select_cols=['ps_partkey'], master_device=0)
    tmp = tmp.aggregate(condition)
    # print(tmp.get_table_by_name('agg').order_by([('PS_PARTKEY',True)]).get_DataFrame())

    # ================================================another way


    # join1
    condition = Join_Condition(left_col_names=['r_regionkey'], right_col_names=['n_regionkey'],
                               right_projection=['n_nationkey', 'n_name'],
                               left_table_name='filter_region', right_table_name='nation', res_table_name='temp1',
                               left_sorted=True, left_unique=True)
    tmp = tmp.Join(condition)

    # join2
    condition = Join_Condition(left_col_names=['n_nationkey'], right_col_names=['s_nationkey'],
                               right_projection=['s_suppkey', 's_acctbal', 's_name', 's_address', 's_phone',
                                                 's_comment'],
                               left_projection=['n_name'],
                               left_table_name='temp1', right_table_name='supplier', res_table_name='temp1',
                               left_sorted=True, left_unique=True)
    tmp = tmp.Join(condition)
    # print(tmp.get_dataframe_by_name('temp1'))
    # print(tmp.get_dataframe_by_name('filter_part'))
    # join3
    filter_condition2 = Filter_Condition(input_table_name='part', selected_columns=['p_partkey', 'p_mfgr'],
                                         output_table_name='filter_part', filter_func=filter2, save_old=False)
    tmp = tmp.apply_filter(filter_condition2)
    condition = Join_Condition(left_col_names=['p_partkey'], right_col_names=['ps_partkey'],
                               right_projection=['ps_suppkey', 'ps_supplycost'],
                               left_projection=['p_partkey', 'p_mfgr'],
                               left_table_name='filter_part', right_table_name='partsupp', res_table_name='temp2',
                               left_sorted=True, left_unique=True)
    tmp = tmp.Join(condition)
    # join 4
    condition = Join_Condition(left_col_names=['s_suppkey'], right_col_names=['ps_suppkey'],
                               right_projection=['ps_suppkey', 'p_partkey', 'p_mfgr', 'ps_supplycost'],
                               left_projection=['s_acctbal', 's_name', 's_address', 's_phone', 's_comment', 'n_name'],
                               left_table_name='temp1', right_table_name='temp2', res_table_name='temp2',
                               left_sorted=True, left_unique=True)
    tmp = tmp.Join(condition)
    # join 5
    condition = Join_Condition(left_col_names=['p_partkey'], right_col_names=['ps_partkey'],
                               left_projection=['s_acctbal', 's_name', 's_address', 's_phone', 's_comment',
                                                'p_partkey', 'p_mfgr', 'n_name'],
                               left_table_name='temp2', right_table_name='agg', filter_func=jpf, res_table_name='temp2')
    tmp = tmp.Join(condition)
    res = tmp.order_by('TEMP2', [['s_acctbal', True], ['n_name', False], ['s_name', False], ['p_partkey', False]])
    # order by
    torch.cuda.synchronize()
    end = time.time()
    return end-start, res
