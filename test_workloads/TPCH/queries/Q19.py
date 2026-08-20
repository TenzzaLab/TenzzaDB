import time
import torch
import os
import sys
# from my_debug import collect  # 保留调试工具导入

# 导入新版本模块

from src.execution.operator.SQL_Projection.Projection_Condition import Projection_Condition
from src.execution.operator.aggregate.aggregate_condition import Aggregate_Condition
from src.execution.operator.filter.Filter_Condition import Filter_Condition
from src.execution.operator.join.Join_Condition import Join_Post_Filter, Join_Condition
from src.storage.Table import Table
# from test_workloads.TPCH import tpch_config


# 1. 过滤函数适配：移除str_mask和args参数，仅返回mask
def filter1(table: Table, args = None):
    # 保留原业务逻辑：l_shipinstruct='DELIVER IN PERSON' 且 l_shipmode在指定列表中
    mask = torch.logical_and(
        table.get_column_by_id('l_shipinstruct').eq('DELIVER IN PERSON'),
        table.get_column_by_id('l_shipmode').isin(['AIR', 'AIR REG'])
    )
    return mask  # 投影列在Filter_Condition中指定


# 2. Join过滤函数适配：移除多余参数，直接通过列名访问
def filter3(left_table, right_table, left_idx, right_idx):
    # 提取所需数据（保留原业务逻辑的三重条件判断）
    l_quantity = right_table.get_column_by_id('l_quantity').data[right_idx]
    p_size = left_table.get_column_by_id('p_size').data[left_idx]

    # 条件1：小包装+Brand#11+特定数量和尺寸范围
    mask1 = torch.logical_and(
        torch.logical_and(
            torch.logical_and(l_quantity >= 7, l_quantity <= 17),
            torch.logical_and(p_size >= 1, p_size <= 5)
        ),
        torch.logical_and(
            left_table.get_column_by_id('p_container').isin(
                ('SM CASE', 'SM BOX', 'SM PACK', 'SM PKG')
            )[left_idx],
            left_table.get_column_by_id('p_brand').eq('Brand#11')[left_idx]
        )
    )

    # 条件2：中包装+Brand#22+特定数量和尺寸范围
    mask2 = torch.logical_and(
        torch.logical_and(
            torch.logical_and(l_quantity >= 11, l_quantity <= 21),
            torch.logical_and(p_size >= 1, p_size <= 10)
        ),
        torch.logical_and(
            left_table.get_column_by_id('p_container').isin(
                ('MED BAG', 'MED BOX', 'MED PKG', 'MED PACK')
            )[left_idx],
            left_table.get_column_by_id('p_brand').eq('Brand#22')[left_idx]
        )
    )

    # 条件3：大包装+Brand#33+特定数量和尺寸范围
    mask3 = torch.logical_and(
        torch.logical_and(
            torch.logical_and(l_quantity >= 23, l_quantity <= 33),
            torch.logical_and(p_size >= 1, p_size <= 15)
        ),
        torch.logical_and(
            left_table.get_column_by_id('p_container').isin(
                ('LG CASE', 'LG BOX', 'LG PACK', 'LG PKG')
            )[left_idx],
            left_table.get_column_by_id('p_brand').eq('Brand#33')[left_idx]
        )
    )

    # 合并条件：任一满足即可
    return torch.logical_or(torch.logical_or(mask1, mask2), mask3)


# 3. 聚合准备函数：逻辑不变
def prepare1(morsel):
    # 保留原计算逻辑：l_extendedprice*(1-l_discount)
    return [morsel.get_column_by_id('l_extendedprice') * (1 - morsel.get_column_by_id('l_discount'))]


# 4. 投影函数适配：移除多余参数，返回列值列表（虽然本查询未使用，但保持兼容性）
def projection_func(morsel):
    return [
        morsel.get_column_by_id('avg_quant') * 0.2,
        morsel.get_column_by_id("l_partkey")
    ]


def query19(context, debug=False):
    tmp = context  # 新版本无需clone()
    start = time.time()

    # 初始化Join后置过滤器
    jpf = Join_Post_Filter(filter_function=filter3)

    # 过滤lineitem表：使用Filter_Condition封装
    filter_condition1 = Filter_Condition(
        input_table_name='lineitem',
        selected_columns=['l_quantity', 'l_extendedprice', 'l_discount', 'l_partkey'],  # 原proj参数
        filter_func=filter1,
        save_old=False,
        output_table_name='filter_lineitem'  # 显式指定输出表名
    )
    tmp = tmp.apply_filter(filter_condition1)

    # # 调试收集：保留原调试逻辑
    # if debug:
    #     collect(tmp.get_table_by_name('filter_lineitem'))

    # Join操作：part × filter_lineitem（带过滤条件）
    join_condition = Join_Condition(
        left_col_names=['p_partkey'],
        right_col_names=['l_partkey'],
        right_projection=['l_extendedprice', 'l_discount'],  # 保留原右表投影列
        left_table_name='part',
        right_table_name='filter_lineitem',
        filter_func=jpf,  # 应用Join后置过滤
        left_sorted=True,
        left_unique=True,
        res_table_name='temp'  # 指定结果表名
    )
    tmp = tmp.Join(join_condition)

    # # 调试收集：保留原调试逻辑
    # if debug:
    #     collect(tmp.get_table_by_name('temp'))

    # 聚合操作：计算总和
    agg_condition = Aggregate_Condition(
        input_table_name="temp",
        aggregate_funcs=['sum'],  # 替代原agg类型列表
        group_by=None,  # 无分组
        prepare_func=prepare1,  # 替代原prepare参数
        alias=['sum_result'],  # 聚合结果列名
        master_device=0,
    )
    tmp = tmp.aggregate(agg_condition)

    # 结果处理
    torch.cuda.synchronize()
    end = time.time()
    return end - start, tmp.get_table_by_name('agg')


# if __name__ == '__main__':
#     from test_workloads.TPCH.info.sqls import sql19  # 导入对应SQL
#
#     # 路径配置：与老版本保持一致
#     home_path = os.getcwd().rsplit('/', maxsplit=3)[0]
#     os.chdir(home_path)
#     sys.path.append(home_path)
#     print(f"Working Directory: {home_path}")
#
#     # 初始化上下文（新版本方式）
#     context = init_context_from_SQL(
#         sql=sql19,
#         db=tpch_config.database_name,
#         device='cuda'
#     )
#
#     # 执行查询
#     elapsed_time, result = query19(context, debug=False)
#     print(f"Query Execution Time: {elapsed_time}s")
#     print(f"Result: {result.get_DataFrame()}")
