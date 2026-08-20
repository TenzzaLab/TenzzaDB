import time
import torch
import os
import sys


# 导入新版本核心模块
# from src.Query_Context.Query_Context import init_context_from_SQL
from src.execution.operator.filter.Filter_Condition import Filter_Condition
from src.execution.operator.join.Join_Condition import Join_Condition
from src.execution.operator.aggregate.aggregate_condition import Aggregate_Condition
from src.storage.Table import Table
from test_workloads.TPCH import tpch_config


# 1. 过滤函数：适配新版本（仅入参Table，返回mask，列投影由Filter_Condition处理）
def filter1(table: Table, args = None):
    # 逻辑不变：筛选o_comment不包含"special%deposits%"的订单
    mask = table.get_column_by_id('o_comment').like('%special%')
    mask = torch.logical_not(mask)  # 取反：排除包含指定字符串的记录
    return mask


# 2. 聚合准备函数：逻辑不变（与新版本聚合API兼容）
def prepare(morsel):
    # 为第一次聚合准备o_orderkey列（用于计数）
    return [morsel.get_column_by_id('o_orderkey')]


def prepare1(morsel):
    # 为第二次聚合准备空值（仅用于触发计数逻辑）
    return [None]


# 3. 核心查询函数：完全适配新版本API，保留调试逻辑
def query13(context, debug=False):
    tmp = context  # 新版本无需clone，直接使用上下文
    start = time.time()
    debug_info = []  # 保留调试信息收集列表

    # 步骤1：过滤orders表（用Filter_Condition封装老版本逻辑）
    filter_condition1 = Filter_Condition(
        input_table_name='orders',
        selected_columns=['O_ORDERKEY', 'O_CUSTKEY'],  # 老版本proj参数迁移至此
        filter_func=filter1,
        save_old=False,
        output_table_name='filter_orders'  # 与老版本输出表名一致，确保后续Join兼容
    )
    tmp = tmp.apply_filter(filter_condition1)

    # 步骤2：Join：customer → filter_orders（适配新版本Join参数）
    join_condition = Join_Condition(
        left_col_names=['c_custkey'],
        right_col_names=['o_custkey'],
        left_projection=['c_custkey'],    # 左表保留列（老版本一致）
        right_projection=['O_ORDERKEY'],  # 右表保留列（老版本一致）
        left_table_name='customer',
        right_table_name='filter_orders',
        left_flag=True,                   # 保留老版本左表标记
        outer_flag=True,                  # 保留老版本外连接标记
        left_sorted=True,
        left_unique=True,
        res_table_name='TEMP'             # 显式指定结果表名，与老版本一致
    )
    tmp = tmp.Join(join_condition)  # 新版本需显式赋值Join结果

    # 调试：收集Join后表数据（保留老版本调试逻辑）
    # if debug:
    #     collect(tmp.get_table_by_name('TEMP'))
    #     debug_info.append(f"Join后记录数: {tmp.get_table_by_name('TEMP').length}")

    # 步骤3：第一次聚合（按c_custkey分组，计数o_orderkey）
    agg_condition1 = Aggregate_Condition(
        input_table_name="TEMP",
        aggregate_funcs=['count_col'],    # 替代老版本agg_funcs，对应count_col逻辑
        group_by=['c_custkey'],           # 替代老版本分组列参数
        prepare_func=prepare,
        alias=['c_count'],                # 替代老版本agg_column_names，聚合后列名
        master_device=0
    )
    tmp = tmp.aggregate(agg_condition1)

    # 调试：收集第一次聚合后表数据
    # if debug:
    #     collect(tmp.get_table_by_name('agg'))
    #     debug_info.append(f"第一次聚合后记录数: {tmp.get_table_by_name('agg').length}")

    # 步骤4：第二次聚合（按c_count分组，计数客户数量）
    agg_condition2 = Aggregate_Condition(
        input_table_name="agg",           # 输入表为第一次聚合结果表
        aggregate_funcs=['count_star'],        # 替代老版本agg_funcs，对应count逻辑
        group_by=['c_count'],             # 替代老版本分组列参数
        prepare_func=prepare1,
        alias=['custdist'],               # 替代老版本agg_column_names，聚合后列名
        select_cols=['c_count'],          # 保留分组列
        master_device=0
    )


    tmp = tmp.aggregate(agg_condition2)
    res = tmp.order_by('agg', [['custdist', True], ['c_count', True]])
    # tmp = tmp.aggregate(agg_condition2)
    # res = tmp.order_by('agg', [['c_count', True]])

    # 结果处理
    torch.cuda.synchronize()
    end = time.time()

    # 调试模式返回调试信息+时间+结果，非调试模式返回时间+结果
    if debug:
        return debug_info, end - start, res
    return end - start, res


# # 4. 主函数：新版本上下文初始化与查询执行
# if __name__ == '__main__':
#     # 导入TPCH查询13对应的SQL（新版本标准方式）
#     from test_workloads.TPCH.info.sqls import sql13
#
#     # 调整工作目录，确保src模块可导入
#     home_path = os.getcwd().rsplit('/', maxsplit=3)[0]
#     os.chdir(home_path)
#     print(f"Working Directory: {home_path}")
#
#     # 初始化查询上下文（新版本标准方式，支持指定设备）
#     context = init_context_from_SQL(sql=sql13, db=tpch_config.database_name, device='cuda')
#
#     # 执行查询（可选择调试模式）
#     # 调试模式：debug_info, elapsed_time, result = query13(context, debug=True)
#     # 非调试模式：
#     elapsed_time, result = query13(context, debug=False)
#
#     # 打印执行结果
#     print(f"\nQuery 13 Execution Time: {elapsed_time:.2f} seconds")
#     print("\nQuery Result (Sorted by custdist & c_count):")
#     print(result.get_DataFrame())
#
#     # 调试模式打印调试信息
#     # if debug:
#     #     print("\nDebug Info:")
#     #     for info in debug_info:
    #         print(f"- {info}")