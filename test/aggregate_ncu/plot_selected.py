import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# 设置中文字体支持
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题


def compare_dram_bytes(file1_path, file2_path, output_image="dram_comparison.png"):
    """
    比较两个CSV文件中'dram_bytes'列的数据并生成柱状图

    参数:
        file1_path: 第一个CSV文件路径
        file2_path: 第二个CSV文件路径
        output_image: 输出图像文件名
    """
    # 读取CSV文件（无索引，22行代表q1-q22）
    df1 = pd.read_csv(file1_path, header=0, index_col=None)
    df2 = pd.read_csv(file2_path, header=0, index_col=None)

    # 检查行数是否符合预期
    if len(df1) != 22 or len(df2) != 22:
        raise ValueError("CSV文件行数不符合预期（应为22行）")

    # 提取'dram_bytes'列并转换为GB（除以2^30）
    df1_gb = df1['dram_bytes'] /1e9
    df2_gb = df2['dram_bytes'] /1e9


    # 创建标签q1-q22
    labels = [f'q{i + 1}' for i in range(22)]

    #####select
    df1_gb = df1_gb.iloc[[0, 1, 5, 8, 13, 17]]
    df2_gb = df2_gb.iloc[[0, 1, 5, 8, 13, 17]]
    labels = [labels[i] for i in [0,1,5,8,13,17]]

    # 设置图形
    x = np.arange(len(labels))  # x轴位置
    width = 0.35  # 柱状图宽度

    fig, ax = plt.subplots(figsize=(10, 7))
    rects1 = ax.bar(x - width / 2, df1_gb, width, label='TQEx', color='#1f77b4')
    rects2 = ax.bar(x + width / 2, df2_gb, width, label='TQP', color='#ff7f0e')

    # 添加标题和标签
    ax.set_ylabel('Total Bytes [GB]/ Ops [Gop]',fontsize=20)
    # ax.set_title('')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=0, ha='right', fontsize=20)
    ax.set_yscale('log')
    plt.yticks(fontsize=20)
    ax.legend(fontsize=25)

    # 在柱状图上方添加数值标签
    # def add_labels(rects):
    #     for rect in rects:
    #         height = rect.get_height()
    #         ax.annotate(f'{height:.2f}',
    #                     xy=(rect.get_x() + rect.get_width() / 2, height),
    #                     xytext=(0, 3),  # 3点垂直偏移
    #                     textcoords="offset points",
    #                     ha='center', va='bottom',
    #                     rotation=0)
    #
    # add_labels(rects1)
    # add_labels(rects2)

    # 调整布局并保存图像
    plt.tight_layout()
    plt.savefig(output_image, dpi=300, bbox_inches='tight')
    print(f"对比图已保存至: {output_image}")

    # 显示图形
    plt.show()


if __name__ == "__main__":
    # 使用示例
    file1 = '/Users/zhanghaitao/new-tqex-sf10/new_querys.csv'
    file2 = '/Users/zhanghaitao/tqp-sf10/tqp-sf10.csv'
    output = 'dram_and_op_fig_selected.pdf'
    compare_dram_bytes(file1, file2, output)