import matplotlib
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# 设置中文字体支持
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

mode = 'all'
def plot_roofline_model(file1_path, file2_path, file3_path,file4_path, output_image="roofline_model.png"):
    """
    生成AI DRAM带宽性能分析的Roofline模型图，确保文字旋转角度与红线视觉斜率一致
    """
    # 读取CSV文件
    df1 = pd.read_csv(file1_path, header=0, index_col=None)
    df2 = pd.read_csv(file2_path, header=0, index_col=None)
    df3 = pd.read_csv(file3_path, header=0, index_col=None)
    df4 = pd.read_csv(file4_path, header=0, index_col=None)


    # 检查必要的列是否存在
    required_columns = ['dram_bytes', 'total_time', 'AI_dram', 'total_int_op']
    for col in required_columns:
        for df in [df1, df2, df3]:
            if col not in df.columns:
                raise ValueError(f"CSV文件中缺少必要的列: {col}")

    #################
    # 数据筛选
    if mode == 'select':
        df1 = df1.iloc[[0,1,5,8,13,17]]
        df2 = df2.iloc[[0,1,5,8,13,17]]

    # 提取数据
    df1_ai = df1['AI_dram']
    df2_ai = df2['AI_dram']
    df3_ai = df3['AI_dram']
    df4_ai = df4['AI_dram']
    df1_op_bandwidth = (df1['total_int_op'] / df1['total_time'] / 1e9)
    df2_op_bandwidth = (df2['total_int_op'] / df2['total_time'] / 1e9)
    df3_op_bandwidth = (df3['total_int_op'] / df3['total_time'] / 1e9)
    df4_op_bandwidth = (df4['total_int_op'] / df4['total_time'] / 1e9)

    # matplotlib.use('TkAgg')
    # 创建图形并固定比例为6:4（宽:高）
    fig, ax = plt.subplots(figsize=(6, 5.5))  # 6:4比例

    colors = ['#0077b6', 'orange', 'indianred', '#43aa8b']
    s_size =180
    alpha = 0.6
    # 绘制散点图
    ax.scatter(df4_ai, df4_op_bandwidth,
               marker='X', s=s_size, color='#43aa8b', alpha=alpha, label='BlazingSQL', edgecolor='#43aa8b',
               linewidths=1)

    ax.scatter(df2_ai, df2_op_bandwidth,
               marker='*', s=s_size, color='orange', alpha=alpha, label='TQP', edgecolor='orange',linewidths=1)
    ax.scatter(df3_ai, df3_op_bandwidth,
               marker='v', s=s_size, color='indianred', alpha=alpha, label='HeavyDB', edgecolor='indianred',linewidths=1)
    ax.scatter(df1_ai, df1_op_bandwidth,
               marker='P', s=s_size, color='#0077b6', alpha=alpha, label='TQEx', edgecolor='#0077b6', linewidths=1)

    ##########
    # 离群点标注
    if mode == 'select':
        special_queries = {0: 'q1'}
        for idx, label in special_queries.items():
            x = df2_ai.iloc[idx]
            y = df2_op_bandwidth.iloc[idx]
            ax.annotate(label, (x, y),
                        textcoords="offset points", xytext=(-5,10),
                        ha='left', fontsize=16, color='red')
        special_queries = {2: 'q6'}
        for idx, label in special_queries.items():
            x = df1_ai.iloc[idx]
            y = df1_op_bandwidth.iloc[idx]
            ax.annotate(label, (x, y),
                        textcoords="offset points", xytext=(-5,10),
                        ha='left', fontsize=16, color='red')
    else:
        special_queries = {0: 'q1', 11: 'q12', 18: 'q19'}
        for idx, label in special_queries.items():
            x = df2['AI_dram'].iloc[idx]
            y = df2_op_bandwidth.iloc[idx]
            ax.annotate(label, (x, y),
                        textcoords="offset points", xytext=(-23,5),
                        ha='left', fontsize=17, color='red')
        special_queries = {0: 'q1', 11: 'q12', 18: 'q19'}

        # special_queries_heavy = {0: 'q1', 1: 'q2',5:'q6',8:'q9',16:'q18', 17: 'q19'}
        # for idx, label in special_queries_heavy.items():
        #     x = df3['AI_dram'].iloc[idx]
        #     y = df3_op_bandwidth.iloc[idx]
        #     ax.annotate(label, (x, y),
        #                 textcoords="offset points", xytext=(-5, 10),
        #                 ha='left', fontsize=14, color=colors[2])
        #
        # special_queries_TQEx= {0: 'q1', 1: 'q2', 5: 'q6', 8: 'q9', 17: 'q18'}
        # for idx, label in special_queries_TQEx.items():
        #     x = df1['AI_dram'].iloc[idx]
        #     y = df1_op_bandwidth.iloc[idx]
        #     ax.annotate(label, (x, y),
        #                 textcoords="offset points", xytext=(-5, 10),
        #                 ha='left', fontsize=14, color=colors[0])

    ##########
    # 绘制Roofline模型
    # 斜线参数
    x1 = [0, 14.62]
    y1 = [0, 1.33e4]
    ax.plot(x1, y1, 'r-', linewidth=3)  # 红色实线
    plt.yticks(fontsize=19)
    plt.xticks(fontsize=19)
    # 水平线参数
    x_max = max(df1['AI_dram'].max(), df2['AI_dram'].max(), df3['AI_dram'].max()) * 1.1
    x_min = min(df1['AI_dram'].min(), df2['AI_dram'].min(), df3['AI_dram'].min()) * 0.9
    if x_max < 10: x_max = 12
    x2 = [14.62, x_max]
    y2 = [1.33e4, 1.33e4]
    ax.plot(x2, y2, 'b-', linewidth=3)  # 蓝色实线
    plt.xlim(x_min,x_max)

    # 添加蓝色标签（水平居中于横线）
    ax.text(2.5, y2[0] *0.9,  # 横线中点上方10%
            'Peak Compute Bandwidth',
            color='blue',
            fontsize=18,
            fontweight='bold',
            ha='center')

    slope = 0.85
    text_angle = np.rad2deg(np.arctan(slope))
    # 在直线末端附近添加文字，xycoords='data' 表示基于数据坐标，va和ha调整垂直、水平对齐
    ax.text(2.4, 1000, 'peak Dram Bandwidth', color='red',fontweight='bold',
            rotation=text_angle, va='center', ha='right', fontsize=18)
    ##########
    # 设置坐标轴和标签
    ax.set_xlabel('Arithmetic intensity (ops/byte)', fontsize=19)
    ax.set_ylabel('Attainable bandwidth (Gop/sec)', fontsize=19)
    ax.legend(fontsize=18,  bbox_to_anchor=(0.45, 0.95), handletextpad=0.1 )

    # 设置对数坐标轴（关键：此处会导致数据坐标与视觉坐标非线性映射）
    ax.set_xscale('log', base=2)
    ax.set_yscale('log', base=2)

    # 添加网格线
    ax.grid(True, which='both', linestyle='--', alpha=0.5)

    # 保存和显示
    plt.tight_layout()
    plt.savefig(output_image, dpi=300, bbox_inches='tight')
    print(f"Roofline模型图已保存至: {output_image}")
    plt.show()


if __name__ == "__main__":
    file1 = './new-tqex-sf10.csv'
    file2 = './tqp-sf10.csv'
    file3 = './new_csvs.csv'
    file4 = 'bsql.csv'
    output = 'roofline_fig_small.pdf'
    plot_roofline_model(file1, file2, file3,file4, output)