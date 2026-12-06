import os
import pickle
import pandas as pd

# print(os.getcwd())
home_path = os.getcwd().rsplit('/', maxsplit=5)[0]
os.chdir(home_path)
print(home_path)
from src.execution.operator.aggregate.aggregate_condition import Aggregate_Condition
from src.execution.operator.filter.Filter_Condition import Filter_Condition
from src.storage.Table import Table
from src.Reader.chunked_table_reader import chunk_read_table_from_disk
from src.storage.metadata.tpch_metadata.table_info import table_names,table_info
from src.parser.table_parser import parse_column_data
from src.storage.metadata.tpch_metadata.table_info import table_info

def filter(table:Table):
    mask = table.get_column_by_id('L_SHIPDATE') <=19980921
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

path = '~/tpch-dbgen-master/sf1/'
table_name,column_names,column_types,nullable = parse_column_data(table_info['lineitem'])
table = chunk_read_table_from_disk(path, 'lineitem', 'tbl', column_names, column_types)
with open("lineitem.pkl", "wb") as f:
    pickle.dump(table, f)
# with open("lineitem.pkl", "rb") as f:
#     table = pickle.load(f)
filter_condition = Filter_Condition(input_table_name='lineitem',
                                    selected_columns=['l_extendedprice','l_quantity','l_discount','l_tax','l_returnflag','l_linestatus'],
                                    filter_func=filter)
table = filter_condition.apply(table)
condition = Aggregate_Condition("filter_lineitem", ['sum', 'sum', 'sum', 'sum', 'avg', 'avg', 'avg', 'count_star'],
                                ['l_linestatus', 'l_returnflag'], prepare_aggrgegate_data,
                                alias=['sum_qty', 'sum_base_price', 'sum_base_price', 'sum_charge',
                                                  'avg_qty', 'avg_price', 'avg_disc', 'count_order'],
                                select_cols=['l_linestatus', 'l_returnflag'], master_device=0)
table = condition.apply_aggregate(table)
pd.set_option('display.max_columns', None)
print(table.get_DataFrame())
