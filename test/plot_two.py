import matplotlib.pyplot as plt
import numpy as np
import pandas as pd  # 统一放在顶部导入



# 绘图
fig, (ax1, ax2) = plt.subplots(
    1, 2,  # 1行2列
    figsize=(14, 6),  # 整个画布的宽和高（英寸）
    gridspec_kw={'width_ratios': [3, 2]}  # 关键：设置两个子图的宽度比例
)

# 数据处理部分
mode = 'all'
file1 = './plot_roofline/new-tqex-sf10.csv'
file2 = './plot_roofline/tqp-sf10.csv'
file3 = './plot_roofline/new_csvs.csv'
file4 = './plot_roofline/bsql.csv'
output = 'roofline_fig_select.pdf'

# 读取CSV数据
df1 = pd.read_csv(file1, header=0, index_col=None)
df2 = pd.read_csv(file2, header=0, index_col=None)
df3 = pd.read_csv(file3, header=0, index_col=None)
df4 = pd.read_csv(file4, header=0, index_col=None)

# 检查必要的列是否存在
required_columns = ['dram_bytes', 'total_time', 'AI_dram', 'total_int_op']
for col in required_columns:
    for df in [df1, df2, df3]:
        if col not in df.columns:
            raise ValueError(f"CSV文件中缺少必要的列: {col}")

# 数据筛选
if mode == 'select':
    df1 = df1.iloc[[0, 1, 5, 8, 13, 17]]
    df2 = df2.iloc[[0, 1, 5, 8, 13, 17]]

# 提取数据
df1_ai = df1['AI_dram']
df2_ai = df2['AI_dram']
df3_ai = df3['AI_dram']
df4_ai = df4['AI_dram']
df1_op_bandwidth = (df1['total_int_op'] / df1['total_time'] / 1e9)
df2_op_bandwidth = (df2['total_int_op'] / df2['total_time'] / 1e9)
df3_op_bandwidth = (df3['total_int_op'] / df3['total_time'] / 1e9)
df4_op_bandwidth = (df4['total_int_op'] / df4['total_time'] / 1e9)

# 绘制散点图
colors = ['#0077b6', 'orange', 'indianred', '#43aa8b']
s_size = 100
alpha = 0.7

ax1.scatter(df4_ai, df4_op_bandwidth,
           marker='X', s=s_size, color='#43aa8b', alpha=alpha, label='BlazingSQL', edgecolor='#43aa8b',
           linewidths=1)
ax1.scatter(df2_ai, df2_op_bandwidth,
           marker='*', s=s_size, color='orange', alpha=alpha, label='TQP', edgecolor='orange', linewidths=1)
ax1.scatter(df3_ai, df3_op_bandwidth,
           marker='v', s=s_size, color='indianred', alpha=alpha, label='HeavyDB', edgecolor='indianred',
           linewidths=1)
ax1.scatter(df1_ai, df1_op_bandwidth,
           marker='P', s=s_size, color='#0077b6', alpha=alpha, label='TQEx', edgecolor='#0077b6', linewidths=1)

# 离群点标注
if mode == 'select':
    special_queries = {0: 'q1'}
    for idx, label in special_queries.items():
        x = df2_ai.iloc[idx]
        y = df2_op_bandwidth.iloc[idx]
        ax1.annotate(label, (x, y),
                    textcoords="offset points", xytext=(-5, 10),
                    ha='left', fontsize=12, color='red')
    special_queries = {2: 'q6'}
    for idx, label in special_queries.items():
        x = df1_ai.iloc[idx]
        y = df1_op_bandwidth.iloc[idx]
        ax1.annotate(label, (x, y),
                    textcoords="offset points", xytext=(-5, 10),
                    ha='left', fontsize=12, color='red')
else:
    special_queries = {0: 'q1', 11: 'q12', 18: 'q19'}
    for idx, label in special_queries.items():
        x = df2['AI_dram'].iloc[idx]
        y = df2_op_bandwidth.iloc[idx]
        ax1.annotate(label, (x, y),
                    textcoords="offset points", xytext=(-5, 10),
                    ha='left', fontsize=14, color='red')

# 绘制红线和蓝线
x1 = [0, 14.62]
y1 = [0, 1.33e4]
ax1.plot(x1, y1, 'r-', linewidth=3)  # 红色实线

x_max = max(df1['AI_dram'].max(), df2['AI_dram'].max(), df3['AI_dram'].max()) * 1.1
if x_max < 10:
    x_max = 12
x2 = [14.62, x_max]
y2 = [1.33e4, 1.33e4]
ax1.plot(x2, y2, 'b-', linewidth=3)  # 蓝色实线

# 添加蓝色标签（水平居中于横线）
ax1.text(3.5, y2[0] * 0.9,
         'Peak Compute Bandwidth',
         color='blue',
         fontsize=12,
         fontweight='bold',
         ha='center')

# 添加红色标签
slope = 0.62
text_angle = np.rad2deg(np.arctan(slope))
ax1.text(2.6, 2000, 'peak Dram Bandwidth', color='red', fontweight='bold',
         rotation=text_angle, va='center', ha='right', fontsize=12)

# 设置左侧坐标轴和标签
ax1.set_xlabel('Arithmetic intensity (ops/byte)', fontsize=14)
ax1.set_ylabel('Attainable bandwidth\n(Gop/sec)', fontsize=14)
ax1.legend(fontsize=12)
ax1.set_xscale('log', base=2)
ax1.set_yscale('log', base=2)
ax1.grid(True, which='both', linestyle='--', alpha=0.5)
ax1.tick_params(axis='both', labelsize=12)  # 统一设置刻度字体大小


operators = ['Q1', 'Q2', 'Q6', 'Q9', 'Q18']
total_time = np.array([1, 1, 1, 1, 1])
memcpy_time = np.array([])

label = ['Mem Access', 'Mem Queue', 'Compute', 'Barrier', 'Scheduler', 'Others']
q1 = [66.86581538256287, 20.946176895466103, 4.89678861950803, 2.02280974025098, 4.6966680167078, 0.5717413455042077]
q2 = [68.32397198937878, 4.929795127273278, 7.732602043690397, 10.565665964975658, 6.9188209024358915, 1.529143972246004]
q6 = [83.15414767695816, 1.49592796738533, 4.402272838888765, 6.668098654774386, 3.681294902508108, 0.5982579594852524]
q9 = [59.041343999264676, 27.010336665305402, 5.174260464037336, 3.4672733353204888, 4.650055025379092, 0.6567305106930093]
q18 = [75.19168460037142, 4.777426073472599, 7.097990891358237, 5.0387329996171415, 6.836755215820806, 1.0574102193598094]

all_data = np.array([q1, q2, q6, q9, q18])/100

# print(all_data)
# print(all_data[i])

color = ['#f94144', '#f3722c', '#f8961e', '#f9c74f', '#f9844a', '#43aa8b', '#4d908e',
         '#577590', '#277da1', '#ffc2d1', '#fb6f92', '#4cc9f0']
hatch = ['**', 'oo', 'xx', '//', '..', '++', '**', 'oo', 'xx', '//', '..', '++']
# 绘图

bar_height = 0.3
index = np.arange(len(operators))
offset = np.zeros(5)
idx = [0,2,3,5,7,10]
color = [color[i] for i in idx]
hatch = [hatch[i] for i in idx]

for i in range(len(label)):

    ax2.barh(index, all_data[:,i], bar_height, label=label[i], left=offset, color=color[i], hatch=hatch[i])
    offset += all_data[:,i]

# 添加标题和标签
ax2.set_xlabel('Stall causes breakdown', fontsize=24)
ax2.set_ylabel('Query', fontsize=24)

# 设置横坐标刻度标签
ax2.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax2.set_xticklabels([0.0, 0.2, 0.4, 0.6, 0.8, 1.0], fontsize='24')
# 设置横坐标刻度标签

plt.xlim(0.0, 1.0)
ax2.set_yticks(index)
ax2.set_yticklabels(operators, fontsize='24')

# plt.xlim(0.2, 1.0)
ax2.legend(
    loc='upper center',  # 基准点：子图顶部中心
    bbox_to_anchor=(0.5, 1.2),  # 位置调整：x=0.5（子图水平中心），y=1.2（子图顶部外侧）
    fancybox=True,
    prop={'size': 14},  # 适当缩小字体避免换行
    ncol=6,  # 6个标签横向排成1排（与label数量一致）
    frameon=False,  # 无边框
    columnspacing=1.5,  # 列间距
    handletextpad=0.5  # 图例符号与文字间距
)
# plt.savefig('p1.png', dpi=400)
# 调整子图布局，防止图例被裁剪
fig.tight_layout()
plt.savefig('stall_reasons.pdf')
plt.show()
