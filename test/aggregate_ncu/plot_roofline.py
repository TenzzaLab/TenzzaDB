import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# 设置中文字体支持
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

mode = 'all'
def plot_roofline_model(file1_path, file2_path, output_image="roofline_model.png"):
    """
    生成AI DRAM带宽性能分析的Roofline模型图

    参数:
        file1_path: 第一个CSV文件路径
        file2_path: 第二个CSV文件路径
        output_image: 输出图像文件名
    """
    # 读取CSV文件
    df1 = pd.read_csv(file1_path, header=0, index_col=None)
    df2 = pd.read_csv(file2_path, header=0, index_col=None)

    # 检查必要的列是否存在
    required_columns = ['dram_bytes', 'total_time', 'AI_dram']
    for col in required_columns:
        if col not in df1.columns or col not in df2.columns:
            raise ValueError(f"CSV文件中缺少必要的列: {col}")


    #################
    #select
    if mode == 'select':
        df1 = df1.iloc[[0,1,5,8,13,17]]
        df2 = df2.iloc[[0,1,5,8,13,17]]



    # 计算dram_achieved_bandwidth (GB/s)
    df1_dram_bandwidth = (df1['dram_bytes'] / df1['total_time'] / 1e9)
    df2_dram_bandwidth = (df2['dram_bytes'] / df2['total_time'] / 1e9)

    df1_ai = df1['AI_dram']
    df2_ai = df2['AI_dram']
    df1_op_bandwidth = (df1['total_int_op'] / df1['total_time'] / 1e9)
    df2_op_bandwidth = (df2['total_int_op'] / df2['total_time'] / 1e9)

    # 创建图形
    plt.figure(figsize=(6, 4))

    # 绘制两个文件的散点图
    plt.scatter(df1_ai, df1_op_bandwidth,
                marker='D', s=80, color='#1f77b4', alpha=0.7, label='TQEx')
    plt.scatter(df2_ai, df2_op_bandwidth,
                marker='X', s=80, color='#ff7f0e', alpha=0.7, label='TQP')

    ##########
    #离群点
    if mode == 'select':
        special_queries = {0: 'q1'}
        for idx, label in special_queries.items():
            x = df2_ai.iloc[idx]
            y = df2_op_bandwidth.iloc[idx]
            plt.annotate(label,  # 标签内容
                         (x, y),  # 坐标点
                         textcoords="offset points",  # 偏移量
                         xytext=(-5,10),  # X,Y方向的偏移
                         ha='left',  # 水平对齐方式
                         fontsize=12,  # 字体大小
                         color='red')  # 字体颜色
        special_queries = {2: 'q6'}
        for idx, label in special_queries.items():
            x = df1_ai.iloc[idx]
            y = df1_op_bandwidth.iloc[idx]
            plt.annotate(label,  # 标签内容
                         (x, y),  # 坐标点
                         textcoords="offset points",  # 偏移量
                         xytext=(-5, 10),  # X,Y方向的偏移
                         ha='left',  # 水平对齐方式
                         fontsize=12,  # 字体大小
                         color='red')  # 字体颜色
    else:
        special_queries = {0: 'q1', 11: 'q12', 18: 'q19'}
        for idx, label in special_queries.items():
            x = df2['AI_dram'].iloc[idx]
            y = df2_op_bandwidth.iloc[idx]
            plt.annotate(label,  # 标签内容
                         (x, y),  # 坐标点
                         textcoords="offset points",  # 偏移量
                         xytext=(-5,10),  # X,Y方向的偏移
                         ha='left',  # 水平对齐方式
                         fontsize=12,  # 字体大小
                         color='red')  # 字体颜色

    # 绘制Roofline模型
    # 斜线: 从(0,0)到(10, 1.33*10^13)
    x1 = [0, 14.62]
    y1 = [0, 1.33e4]

    # 水平线: 从(10, 1.33*10^13)到最右边
    x_max = max(df1['AI_dram'].max(), df2['AI_dram'].max()) * 1.1  # 扩展10%
    if x_max < 10: x_max = 12
    x2 = [14.62, x_max]
    y2 = [1.33e4, 1.33e4]



    plt.plot(x1, y1, 'k--', linewidth=2)
    plt.plot(x2, y2, 'k--', linewidth=2)

    # 添加标签和标题
    plt.xlabel('AI', fontsize=14)
    plt.ylabel('Attainable bandwidth\n(Gop/sec)', fontsize=14)
    # plt.title('AI DRAM 带宽性能分析 - Roofline模型', fontsize=16)
    plt.legend(fontsize=12)

    # 设置对数坐标轴以更好地显示数据分布
    plt.xscale('log',base=2)
    plt.yscale('log',base=2)

    # 添加网格线
    plt.grid(True, which='both', linestyle='--', alpha=0.5)

    # 保存图像
    plt.tight_layout()
    plt.savefig(output_image, dpi=300, bbox_inches='tight')
    print(f"Roofline模型图已保存至: {output_image}")

    # 显示图形
    plt.show()


if __name__ == "__main__":
    # 使用示例
    file1 = '/Users/zhanghaitao/new-tqex-sf10/new_querys.csv'
    file2 = '/Users/zhanghaitao/tqp-sf10/tqp-sf10.csv'
    output = 'roofline_fig_select.pdf'
    plot_roofline_model(file1, file2, output)