import os
import time

import pandas as pd
import torch

from src.Query_Context import  DB_Context, to_parallel_context
from src.execution.operator.aggregate.aggregate_condition import Aggregate_Condition
from src.execution.operator.filter.Filter_Condition import Filter_Condition
from src.storage.Table import Table




def filter(table:Table, args = None):
    mask = table.get_column_by_id('L_SHIPDATE') <=19980902
    return mask



def prepare_aggrgegate_data(morsel):
    tmp1 = morsel.get_column_by_id('l_extendedprice')
    tmp2 = morsel.get_column_by_id('l_quantity')
    tmp3 = morsel.get_column_by_id('l_discount')
    tmp4 = morsel.get_column_by_id('l_tax')
    tmp5 = tmp1 * (1 - tmp3)
    tmp6 = tmp5 * (1 + tmp4)
    tmp7 = None
    return [tmp2, tmp1, tmp5, tmp6, tmp2, tmp1, tmp3, tmp7]

def query1(context:DB_Context):
    start = time.time()
    filter_condition = Filter_Condition(input_table_name='lineitem',
                                        selected_columns=['l_extendedprice','l_quantity','l_discount','l_tax','l_returnflag','l_linestatus'],
                                        filter_func=filter)
    context.apply_filter(filter_condition=filter_condition)


    condition = Aggregate_Condition("filter_lineitem", ['sum', 'sum', 'sum', 'sum', 'avg', 'avg', 'avg', 'count_star'],
                                    ['l_linestatus', 'l_returnflag'], prepare_aggrgegate_data,
                                    alias=['sum_qty', 'sum_base_price', 'sum_base_price', 'sum_charge',
                                                      'avg_qty', 'avg_price', 'avg_disc', 'count_order'],
                                    select_cols=['l_linestatus', 'l_returnflag'], master_device=0)
    context.aggregate(condition=condition)
    torch.cuda.synchronize()
    end = time.time()
    return end-start, context.get_table_by_name('agg')


