import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# 设置中文字体支持
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题


def compare_dram_int_ops(file1_path, file2_path, output_image="dram_int_comparison.png"):
    """
    比较两个CSV文件中数据，生成上下子图并在图形框外部共用一个图例
    """
    # 读取CSV文件
    df1 = pd.read_csv(file1_path, header=0, index_col=None)
    df2 = pd.read_csv(file2_path, header=0, index_col=None)

    # 数据验证
    if len(df1) != 22 or len(df2) != 22:
        raise ValueError("CSV文件行数不符合预期（应为22行）")

    required_cols = ['dram_bytes', 'total_int_op']
    for col in required_cols:
        if col not in df1.columns or col not in df2.columns:
            raise ValueError(f"CSV文件缺少必要列: {col}")

    # 选择需要展示的行索引
    selected_indices = [0, 1, 5, 8, 17]

    # 提取并转换数据
    df1_dram = df1['dram_bytes'].iloc[selected_indices] / 1e9
    df1_int = df1['total_int_op'].iloc[selected_indices] / 1e9
    df2_dram = df2['dram_bytes'].iloc[selected_indices] / 1e9
    df2_int = df2['total_int_op'].iloc[selected_indices] / 1e9

    # 创建标签和x轴位置
    labels = [f'q{i + 1}' for i in selected_indices]
    x = np.arange(len(labels))

    # 创建上下两个子图，增加右侧边距以容纳图例
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
    fig.subplots_adjust(hspace=0.2, right=0.85)  # 调整右侧边距

    width = 0.3  # 柱子宽度
    color_tqex = '#1f77b4'  # 深蓝色
    color_tqp = '#ff7f0e'  # 橙色

    # 上子图：Int OP数据
    ax1.bar(x - width / 2, df1_int, width, label='TQEx', color=color_tqex)
    ax1.bar(x + width / 2, df2_int, width, label='TQP', color=color_tqp)
    # ax1.set_title('Int OP', fontsize=22, pad=20)
    ax1.set_ylabel('Total Ops [Gop]', fontsize=20)
    ax1.set_yscale('log')
    ax1.tick_params(axis='y', labelsize=18)

    # 下子图：Dram数据
    ax2.bar(x - width / 2, df1_dram, width, label='TQEx', color=color_tqex)
    ax2.bar(x + width / 2, df2_dram, width, label='TQP', color=color_tqp)
    # ax2.set_title('Dram', fontsize=22, pad=20)
    ax2.set_ylabel('Total Bytes [GB]', fontsize=20)
    ax2.set_yscale('log')
    ax2.tick_params(axis='y', labelsize=18)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=0, ha='center', fontsize=20)

    # 获取图例句柄和标签（从任一子图获取即可）
    handles, labels_legend = ax1.get_legend_handles_labels()

    # 将图例放置在两个子图的右侧外部，垂直居中
    fig.legend(
        handles,
        labels_legend,
        loc='upper center',  # 定位在顶部中央
        ncol=2,  # 两列并排
        fontsize=18,
        bbox_to_anchor=(0.5, 0.98),  # 精确位置：水平居中，贴近顶部边缘
        bbox_transform=fig.transFigure,  # 使用整个图表的坐标系统
        frameon=False,  # 无边框
        columnspacing=2.0  # 列间距
    )

    # 调整布局并保存
    plt.tight_layout()
    plt.savefig(output_image, dpi=300, bbox_inches='tight')
    print(f"对比图已保存至: {output_image}")
    plt.show()


if __name__ == "__main__":
    file1 = '/Users/zhanghaitao/new-tqex-sf10/new_querys.csv'
    file2 = '/Users/zhanghaitao/tqp-sf10/tqp-sf10.csv'
    output = 'dram_int_with_external_legend.pdf'
    compare_dram_int_ops(file1, file2, output)
