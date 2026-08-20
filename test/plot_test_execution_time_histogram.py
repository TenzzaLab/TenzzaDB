import torch
import time
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# plt.rcParams['figure.dpi'] = 300
# test1_times = [base_time1, column_time1, bulk_time1]
test1_times = [36.77581429481506,0.006659189860026042,0.0006306966145833334]
# test2_times = [base_time2, column_time2, bulk_time2]
test2_times = [15.7547607421875,0.0023217995961507163,0.0011893113454182942]
all_times = test1_times + test2_times

# 设置图形参数
bar_width = 0.6
index = np.arange(len(all_times))

# 绘制直方图
plt.figure(figsize=(24, 16))
test1_bars = plt.bar(index[:len(test1_times)], test1_times, bar_width, color='dodgerblue', label='Sum by Row')
test2_bars = plt.bar(index[len(test1_times):], test2_times, bar_width, color='indianred', label='Matrix add Array')

# 添加标题和标签
# plt.xlabel('Test Modes')
plt.ylabel('Average Execution Time (s)', fontsize=58)
# plt.title('(d) Execution Time Comparison of Two Tests')
plt.xticks(index, ('Row-based \nLoop', 'Column-based \nLoop', 'Batched', 'Row-based \nLoop', 'Materialized',
                   'Broadcast'), fontsize=48
           ,rotation=15
           )
plt.yscale('log')
plt.yticks(fontsize=50)

# 添加数据标签
def add_labels(bars):
    for bar in bars:
        height = bar.get_height()
        plt.annotate('{:.4f}'.format(height),
                     xy=(bar.get_x() + bar.get_width() / 2, height),
                     xytext=(0, 3),  # 3 points vertical offset
                     textcoords="offset points",
                     ha='center', va='bottom', fontsize=38)


add_labels(test1_bars)
add_labels(test2_bars)

# 显示图例
plt.legend(prop={'size': '42'})
plt.subplots_adjust(bottom=0.15, top=0.9)
# 保存图形
plt.tight_layout()
plt.savefig('test_execution_time_histogram.pdf')
plt.show()