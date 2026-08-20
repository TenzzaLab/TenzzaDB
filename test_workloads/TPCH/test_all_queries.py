import os
import sys
import pandas as pd

home_path = os.getcwd().rsplit('/', maxsplit=2)[0]
sys.path.append(home_path) # ADD PROJECT ROOT TO PYTHON PATH
print(home_path)
import config
from test_workloads.TPCH import tpch_config
from src.Query_Context import Table_Manager
from test_workloads.TPCH.info import sqls
# 硬编码导入query1到query22
from test_workloads.TPCH.queries import query_list

table_buffer = None

if __name__ == '__main__':

    db = tpch_config.database_name
    table_buffer = Table_Manager(db)
    min_time_list = []
    avg_time_list = []


    for i, (query, sql) in enumerate(zip(query_list, sqls)):
        print(f'====================Query-{i + 1}====================')
        if i !=11:
            continue
        context = table_buffer.create_new_context_from_sql(sql, device=config.master_device)
        time_list = []
        for j in range(10):
            test_context = context.clone()  # 克隆上下文用于每次查询
            time_elapsed, res = query(test_context)
            time_list.append(time_elapsed)
            # print(f'+ round-{j} execution time: {time_elapsed*1000:.3f}ms')
        pd.set_option('display.max_columns', None)
        print(res.get_Dataframe())  # 输出查询结果

        # 计算最小时间和最后3次的平均时间
        min_time = min(time_list)
        avg_last_three = sum(time_list[-3:]) / 3  # 取最后3次运行的平均值
        min_time_list.append(min_time)
        avg_time_list.append(avg_last_three)
        print(f'------------------------------------------------')
        print(f'Query-{i + 1}:\tmin_time = {min_time * 1000:.3f}ms, \tavg_last_three = {avg_last_three * 1000:.3f}ms')

    print(f'======================================================')
    print(f'====================Summary====================')
    for i, (min_time, avg_last_three) in enumerate(zip(min_time_list, avg_time_list)):
        print(f'Query-{i + 1}:\tmin_time = {min_time *1000:.3f}ms, \tavg_last_three = {avg_last_three*1000:.3f}ms')
