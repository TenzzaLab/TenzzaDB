import torch
import time
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

lengths_percentage = pd.Series([0.03568811, 0.07146353, 0.10716780, 0.14245649, 0.17847802, 0.21440558, 0.25034047], index= [1,2,3,4,5,6,7])
# plt.rcParams['figure.dpi'] = 40

# 绘制直方图
plt.figure(figsize=(12, 9))
# 调整条形宽度，使条形之间距离更近
bar_width = 0.6
lengths_percentage.plot(kind='bar', width=bar_width, hatch='/')

plt.xticks(fontsize=30)
plt.yticks(fontsize=30)
plt.xlabel('Number of matched tuples', fontsize=30)
plt.ylabel('Percentage', fontsize=30)
# plt.title('(c) Distribution of the number of matched tuples($nmt$) for each tuple in Lineitem')
plt.xticks(rotation=0)
plt.tight_layout()
plt.subplots_adjust(bottom=0.15, top=0.9)
# 保存为 PDF
plt.savefig('./join_hist_0805.pdf')
plt.show()