import matplotlib.pyplot as plt
import numpy as np

# 数据整理
queries = ["Q1 (join)", "Q3 (join+groupby+aggregate)", "Q4 (Join + aggregate)"]
configs = ["4096", "8192", "16384", "32768"]
data_ours = [
    [0.39, 0.42, 0.43, 0.44],  # Q1
    [1.21, 1.25, 1.36, 1.44],  # Q2
    [0.57, 0.59, 0.60, 0.64]  # Q3
]
data_tcudb = [
    [13.43, 14.79, 17.18, 24.85],  # Q1
    [15.84, 20.48, 30.52, 49.99],  # Q2
    [13.96, 14.93, 17.98, 25.14]  # Q3
]

# 创建画布，3 个子图
fig, axes = plt.subplots(1, 3, figsize=(19, 6))

plt.subplots_adjust(wspace=0.5)
x = np.arange(len(configs))* 18/15
bar_width = 0.42  # 柱子宽度，方便计算文本位置

for i in range(len(queries)):
    ax = axes[i]
    # 绘制 OURS 和 TCUDB 的柱状图
    ours_bars = ax.bar(x - bar_width / 2, data_ours[i], width=bar_width, label='TQEx', color='#0077b6', hatch='//')
    tcudb_bars = ax.bar(x + bar_width / 2, data_tcudb[i], width=bar_width, label='TCUDB', color='orange', hatch=r'\\')

    ax.set_title(queries[i], fontsize='22', pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(configs, fontsize='22')

    ax.set_xlabel('Number of records', fontsize='25')
    ax.legend()
    ax.set_yscale('log')  # 对数刻度

    # 仅在第一个子图设置y轴标签
    if i == 0:
        ax.set_ylabel('Query time (ms)', fontsize='25', labelpad=-6)
        ax.set_yticks([0.1, 1, 10, 100])
        ax.set_yticklabels(['0.1', '1', '10', '100'], fontsize='24')
    else:
        # 隐藏第二、三个子图的y轴刻度标签
        ax.set_yticks([0.1, 1, 10, 100])
        ax.set_yticklabels([])

    # 在每个柱子下方标注分组名称（OURS 或 TCUDB）
    for bar, values in zip([ours_bars, tcudb_bars], [data_ours[i], data_tcudb[i]]):
        for b, val in zip(bar, values):
            height = b.get_height()
            ax.text(
                b.get_x() + b.get_width() / 2 - 0.03,  # x 坐标：柱子中心
                height * 1.43,
                f'{val:.2f}',  # 保留两位小数
                ha='center',
                va='top',
                fontsize=18,
                color='black'
            )

    ax.legend(loc='upper left', fancybox=True, prop={'size': '20'}, ncol=2, frameon=False, columnspacing=0.5,
              bbox_to_anchor=(-0.03, 1.02), handletextpad=0.5
              )
# 调整布局并显示
plt.tight_layout()
plt.savefig('tcudb.pdf', dpi=300, bbox_inches='tight')  # 保存放在show之前
plt.show()