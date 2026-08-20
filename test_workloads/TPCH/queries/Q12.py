import time
import torch
import os
import sys

# 导入新版本核心模块
from src.execution.operator.SQL_Projection.Projection_Condition import Projection_Condition
from src.execution.operator.aggregate.aggregate_condition import Aggregate_Condition
from src.execution.operator.filter.Filter_Condition import Filter_Condition
from src.execution.operator.join.Join_Condition import Join_Condition
from src.storage.Table import Table
# from test_workloads.TPCH import tpch_config


# 1. 过滤函数：适配新版本（仅入参Table，返回mask，列投影由Filter_Condition处理）
def filter1(table: Table, args = None):
    # 多条件组合筛选：时间范围+日期逻辑+运输模式
    mask1 = torch.logical_and(
        table.get_column_by_id('l_receiptdate') >= 19950101,
        table.get_column_by_id('l_receiptdate') < 19960101
    )
    mask2 = table.get_column_by_id('l_commitdate') > table.get_column_by_id('l_shipdate')
    mask3 = table.get_column_by_id('l_receiptdate') > table.get_column_by_id('l_commitdate')
    mask4 = table.get_column_by_id('l_shipmode').isin(['MAIL', 'RAIL'])

    # 嵌套组合所有条件
    mask = torch.logical_and(
        torch.logical_and(mask1, mask2),
        torch.logical_and(mask3, mask4)
    )
    return mask


# 2. 投影函数：适配新版本（移除str_mask，返回列值列表，与alias对应）
def project_func(morsel):
    # 筛选高优先级订单（1-URGENT/2-HIGH）
    high_priority_mask = torch.logical_or(
        morsel.get_column_by_id('o_orderpriority').eq('1-URGENT'),
        morsel.get_column_by_id('o_orderpriority').eq('2-HIGH')
    )
    # 生成计数列：满足高优先级为1/0，低优先级为0/1
    col1 = morsel.calculate_case(1, 0, high_priority_mask)  # high_line_count
    col2 = morsel.calculate_case(0, 1, high_priority_mask)  # low_line_count
    col3 = morsel.get_column_by_id('l_shipmode')  # l_shipmode
    return [col1, col2, col3]  # 返回列列表，顺序与Projection_Condition的alias一致


# 3. 聚合准备函数：逻辑不变，与投影后列名对应
def prepare(morsel):
    col1 = morsel.get_column_by_id('high_line_count')
    col2 = morsel.get_column_by_id('low_line_count')
    return [col1, col2]


# 4. 核心查询函数：完全适配新版本API
def query12(context):
    tmp = context  # 新版本无需clone，直接使用上下文
    start = time.time()

    # 步骤1：过滤lineitem表（用Filter_Condition封装）
    filter_condition1 = Filter_Condition(
        input_table_name='lineitem',
        selected_columns=['l_shipmode', 'l_orderkey'],  # 老版本proj参数迁移至此
        filter_func=filter1,
        save_old=False,
        output_table_name='filter_lineitem'
    )
    tmp = tmp.apply_filter(filter_condition1)

    # 步骤2：Join：orders → filter_lineitem（显式指定结果表名）
    join_condition = Join_Condition(
        left_col_names=['o_orderkey'],
        right_col_names=['l_orderkey'],
        left_projection=['o_orderpriority'],
        right_projection=['l_shipmode', 'l_orderkey'],
        left_table_name='orders',
        right_table_name='filter_lineitem',
        left_sorted=True,
        left_unique=True,
        res_table_name='temp'  # 明确结果表名，避免默认名冲突
    )
    tmp = tmp.Join(join_condition)  # 新版本需显式赋值Join结果

    # 步骤3：投影操作（用Projection_Condition封装）
    project_condition = Projection_Condition(
        projection_func=project_func,
        input_table_name='temp',
        output_table_name='project_temp',
        alias=['high_line_count', 'low_line_count', 'l_shipmode']  # 与投影函数返回列顺序对应
    )
    tmp = tmp.apply_projection(project_condition)

    # 步骤4：聚合操作（参数规范化）
    agg_condition = Aggregate_Condition(
        input_table_name="project_temp",
        aggregate_funcs=['sum', 'sum'],  # 替代老版本agg_funcs
        group_by=['l_shipmode'],  # 替代老版本分组列参数
        prepare_func=prepare,
        alias=['high_line_count', 'low_line_count'],  # 替代老版本agg_column_names
        select_cols=['l_shipmode'],
        master_device=0
    )
    tmp = tmp.aggregate(agg_condition)

    # 步骤5：排序操作（保持参数逻辑不变）
    res = tmp.order_by('agg', [['l_shipmode', False]])

    # 结果处理
    torch.cuda.synchronize()
    end = time.time()
    return end - start, res


# # 5. 主函数：新版本上下文初始化与查询执行
# if __name__ == '__main__':
#     # 导入TPCH查询12对应的SQL
#     from test_workloads.TPCH.info.sqls import sql12
#
#     # 调整工作目录，确保src模块可导入
#     home_path = os.getcwd().rsplit('/', maxsplit=3)[0]
#     os.chdir(home_path)
#     print(f"Working Directory: {home_path}")
#
#     # 初始化查询上下文（新版本标准方式）
#     context = init_context_from_SQL(sql=sql12, db=tpch_config.database_name, device='cuda')
#
#     # 执行查询并打印结果
#     elapsed_time, result = query12(context)
#     print(f"\nQuery 12 Execution Time: {elapsed_time:.2f} seconds")
#     print("\nQuery Result (Aggregated by Shipping Mode):")
#     print(result.get_DataFrame())