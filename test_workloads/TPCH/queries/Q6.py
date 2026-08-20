import time
import os
import torch

from src.execution.operator.aggregate.aggregate_condition import Aggregate_Condition
from src.execution.operator.filter.Filter_Condition import Filter_Condition
from src.storage.Table import Table
# from test_workloads.TPCH import tpch_config
# from test_workloads.TPCH.info.sqls import sql6


def filter1(table: Table, args = None):
    mask = torch.logical_and(
        table.get_column_by_id('l_quantity') < 24,
        torch.logical_and(
            table.get_column_by_id('l_discount').between(0.05, 0.07),
            torch.logical_and(
                table.get_column_by_id('l_shipdate') < '1995-01-01',
                table.get_column_by_id('l_shipdate') >= '1994-01-01'
            )
        )
    )
    return mask


def prepare(morsel):
    return [morsel.get_column_by_id('l_extendedprice') * morsel.get_column_by_id('l_discount')]


def query6(context):
    tmp = context
    start = time.time()


    filter_condition1 = Filter_Condition(
        input_table_name='lineitem',
        selected_columns=['l_extendedprice', 'l_discount'],
        filter_func=filter1,
        save_old=True
    )
    tmp = tmp.apply_filter(filter_condition1)

    agg_condition = Aggregate_Condition(
        "filter_lineitem",
        ['sum'],
        None,
        prepare,
        alias=['revenue'],
        master_device=0
    )
    res = tmp.aggregate(agg_condition)

    torch.cuda.synchronize()
    end = time.time()
    return end - start, res.get_table_by_name('agg')


# if __name__ == '__main__':
#     # 初始化根路径与上下文
#     home_path = os.getcwd().rsplit('/', maxsplit=3)[0]
#     os.chdir(home_path)
#     print(f"Root path initialized: {home_path}")
#
#     context = init_context_from_SQL(
#         sql=sql6,
#         db=tpch_config.database_name,
#         device='cuda'
#     )
#
#     # 执行查询并输出结果
#     time_cost, result = query6(context)
#     print(f"\nQuery6 execution finished! Time cost: {time_cost:.2f} seconds")
#     print("\nQuery6 aggregate result:")
#     print(result.get_table_by_name('agg'))

