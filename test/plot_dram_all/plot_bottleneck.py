import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
from pathlib import Path

# 设置中文字体支持
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
plt.rcParams['hatch.linewidth'] = 1.0  # 设置hatch线宽


def compare_dram_int_ops(file1_path, file2_path, file3_path, file4_path,
                         output_image="dram_int_comparison.png"):
    """
    比较四个CSV文件中数据，生成上下两个子图（纵向排列）并共用一个图例
    第四个文件的数据将放在q1/q6/q18的位置，其他位置留空
    """
    # 检查文件是否存在
    for file_path in [file1_path, file2_path, file3_path, file4_path]:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"文件不存在: {file_path}")

    # 读取CSV文件
    df1 = pd.read_csv(file1_path, header=0, index_col=None)
    df2 = pd.read_csv(file2_path, header=0, index_col=None)
    df3 = pd.read_csv(file3_path, header=0, index_col=None)  # HeavyDB数据
    df4 = pd.read_csv(file4_path, header=0, index_col=None)  # 第四个文件数据

    # 数据验证
    required_cols = ['dram_bytes', 'total_int_op']
    for col in required_cols:
        for df in [df1, df2, df3, df4]:
            if col not in df.columns:
                raise ValueError(f"CSV文件缺少必要列: {col}")

    # 选择需要展示的行索引
    selected_indices = [0, 1, 5, 8, 17]  # 对应q1, q2, q6, q9, q18
    selected_indices_heavyDB = [0, 1, 5, 8, 16]
    selected_indices_file4 = [0, 4, 12]  # 文件4要提取的索引

    # 提取并转换数据（转换为GB和Gop）
    df1_dram = df1['dram_bytes'].iloc[selected_indices] / 1e9
    df1_int = df1['total_int_op'].iloc[selected_indices] / 1e9
    df2_dram = df2['dram_bytes'].iloc[selected_indices] / 1e9
    df2_int = df2['total_int_op'].iloc[selected_indices] / 1e9
    df3_dram = df3['dram_bytes'].iloc[selected_indices_heavyDB] / 1e9
    df3_int = df3['total_int_op'].iloc[selected_indices_heavyDB] / 1e9

    # 处理第四个文件数据 - 只在q1/q6/q18位置有值，其他位置为空
    df4_dram = pd.Series([np.nan] * len(selected_indices))
    df4_int = pd.Series([np.nan] * len(selected_indices))

    # 将file4数据放入到对应的位置 (q1, q6, q18)
    # selected_indices中索引0对应q1，索引2对应q6，索引4对应q18
    df4_dram.iloc[0] = df4['dram_bytes'].iloc[selected_indices_file4[0]] / 1e9  # q1
    df4_dram.iloc[2] = df4['dram_bytes'].iloc[selected_indices_file4[1]] / 1e9  # q6
    df4_dram.iloc[4] = df4['dram_bytes'].iloc[selected_indices_file4[2]] / 1e9  # q18

    df4_int.iloc[0] = df4['total_int_op'].iloc[selected_indices_file4[0]] / 1e9  # q1
    df4_int.iloc[2] = df4['total_int_op'].iloc[selected_indices_file4[1]] / 1e9  # q6
    df4_int.iloc[4] = df4['total_int_op'].iloc[selected_indices_file4[2]] / 1e9  # q18

    # 创建标签和x轴位置
    labels = [f'q{i + 1}' for i in selected_indices]
    x = np.arange(len(labels))

    # 调整图表大小：纵向排列，高度增加
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)  # 2行1列，共享x轴

    # 调整子图间距和边距
    fig.subplots_adjust(hspace=0.2, top=0.92, bottom=0.1)  # 增加垂直间距，顶部留图例空间

    width = 0.18  # 柱子宽度
    colors = ['#0077b6', 'orange', 'indianred', '#43aa8b']
    # 为四个数据系列分配不同的hatch图案
    hatches = ['//', r'\\', 'xx', '++']

    color_tqex = colors[0]  # 深蓝色
    color_tqp = colors[1]  # 橙色
    color_heavydb = colors[2]  # 红色
    color_file4 = colors[3]  # 绿色 - 第四个文件数据

    # 上子图：Int OP数据
    ax1.bar(x - 1.5 * width, df1_int, width, label='TQEx', color=color_tqex,
             hatch=hatches[0])
    ax1.bar(x - 0.5 * width, df2_int, width, label='TQP', color=color_tqp,
             hatch=hatches[1])
    ax1.bar(x + 0.5 * width, df3_int, width, label='HeavyDB', color=color_heavydb,
             hatch=hatches[2])
    ax1.bar(x + 1.5 * width, df4_int, width, label='BlazingSQL', color=color_file4,
             hatch=hatches[3])

    ax1.set_ylabel('Total ops [Gop]', fontsize=18)
    ax1.set_yscale('log')
    ax1.tick_params(axis='y', labelsize=18)
    ax1.grid(axis='y', linestyle='--', alpha=0.7)
    # ax1.set_title('运算量对比', fontsize=18)

    # 下子图：Dram数据
    ax2.bar(x - 1.5 * width, df1_dram, width, label='TQEx', color=color_tqex,
             hatch=hatches[0])
    ax2.bar(x - 0.5 * width, df2_dram, width, label='TQP', color=color_tqp,
             hatch=hatches[1])
    ax2.bar(x + 0.5 * width, df3_dram, width, label='HeavyDB', color=color_heavydb,
             hatch=hatches[2])
    ax2.bar(x + 1.5 * width, df4_dram, width, label='File4', color=color_file4,
             hatch=hatches[3])

    ax2.set_ylabel('Total Bytes [GB]', fontsize=18)
    ax2.set_yscale('log')
    ax2.tick_params(axis='both', labelsize=18)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=0, ha='center', fontsize=18)
    ax2.grid(axis='y', linestyle='--', alpha=0.7)
    # ax2.set_title('内存访问对比', fontsize=18)

    # 获取图例句柄和标签
    handles, labels_legend = ax1.get_legend_handles_labels()

    # 顶部图例：4列横向排列
    fig.legend(
        handles,
        labels_legend,
        loc='upper center',
        ncol=4,
        fontsize=16,
        bbox_to_anchor=(0.5, 1.0),  # 靠近图表顶部
        bbox_transform=fig.transFigure,
        frameon=False,
        columnspacing=1.5  # 列间距
    )

    # 调整布局，为图例和标签留出空间
    plt.tight_layout(rect=[0, 0, 1, 0.95])  # 顶部留空给图例
    plt.savefig(output_image, dpi=300, bbox_inches='tight')
    print(f"对比图已保存至: {output_image}")
    plt.show()


if __name__ == "__main__":
    # 文件路径设置
    file1 = '/Users/zhanghaitao/new-tqex-sf10/new_querys.csv'
    file2 = '/Users/zhanghaitao/tqp-sf10/tqp-sf10.csv'
    file3 = 'new_csvs.csv'  # 替换为实际的HeavyDB数据文件路径
    file4 = '/Users/zhanghaitao/PycharmProjects/TQEx/test/profile_blazingsql/bsql.csv'  # 第四个文件的路径
    output = 'dram_int_all_new.pdf'

    # 调用函数生成对比图
    compare_dram_int_ops(file1, file2, file3, file4, output)
