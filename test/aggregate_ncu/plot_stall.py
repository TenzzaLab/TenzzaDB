import pandas as pd
import matplotlib.pyplot as plt
import re
import numpy as np
import os

# 设置图片分辨率和字体
plt.rcParams['figure.dpi'] = 300
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams["font.family"] = ["Arial", "Helvetica", "sans-serif"]


unit_dict = {
    'Mbyte': int(2 ** 20),
    'cycle/usecond': int(1e6),
    'Gbyte': int(2 ** 30),
    'cycle': 1,
    'cycle/nsecond': int(1e9),
    'inst/cycle': 1,
    'Kbyte/cycle': int(2 ** 10),
    'inst': 1,
    'byte/cycle': 1,
    'warp': 1
}


def collect_info(path):
    df = pd.read_csv(path)
    names = [col_name.strip().split(' ')[0] for col_name in df.columns]
    df.columns = names

    pattern = r'^smsp__warps_issue_stalled_.*\.sum$'
    stalled_columns = [col for col in df.columns if re.match(pattern, col)]
    stalled_columns = [col for col in stalled_columns
                       if 'mio_throttle_pipe_mio' not in col
                       and 'long_scoreboard_pipe_l1tex' not in col]

    stalled_sums = {}
    for col in stalled_columns:
        try:
            unit = unit_dict[df[col][0]]
            val = pd.to_numeric(df[col][1:], errors='coerce').sum() * unit
            stalled_sums[col] = val
        except:
            stalled_sums[col] = 0

    i = re.search(r'(\d+)\.csv$', path).group(1)
    label = f'q{i}'

    return label, stalled_sums, stalled_columns



def process_data(labels, all_stalled_sums, all_stalled_columns):
    combined_data = []

    all_reasons = set()
    for s_cols in all_stalled_columns:
        for col in s_cols:
            reason = col.replace('smsp__warps_issue_stalled_', '').replace('.sum', '')
            all_reasons.add(reason)

    for label, stalled_sums in zip(labels, all_stalled_sums):
        mapper = {}
        for col, val in stalled_sums.items():
            reason = col.replace('smsp__warps_issue_stalled_', '').replace('.sum', '')
            mapper[reason] = val

        for reason in all_reasons:
            if reason not in mapper:
                mapper[reason] = 0

        Mem = mapper.get('imc_miss', 0) + mapper.get('long_scoreboard', 0) + mapper.get('drain', 0) \
               + mapper.get('membar', 0) + mapper.get('short_scoreboard', 0)
        Compute = mapper.get('math_pipe_throttle', 0) + mapper.get('wait', 0)
        Mem_Queue_Full = mapper.get('lg_throttle', 0) + mapper.get('mio_throttle', 0) + mapper.get('tex_throttle', 0)
        Scheduler = (mapper.get('dispatch_stall', 0) +
                     mapper.get('no_instruction', 0) +
                     mapper.get('not_selected', 0) + mapper.get('selected', 0))
        Barrier = mapper.get('barrier', 0)
        Branch = mapper.get('branch_resolving', 0)

        total = sum(stalled_sums.values())
        total_selected = sum([Mem, Compute, Mem_Queue_Full, Scheduler, Barrier])
        others = total - total_selected + Branch

        categories = ['Mem', 'Mem_Queue_Full', 'Compute',  'Barrier', 'Scheduler','Others']
        values = [Mem, Mem_Queue_Full, Compute,Barrier, Scheduler, others]

        if total == 0:
            percentages = [0.0 for _ in values]
        else:
            percentages = [val / total * 100 for val in values]
            percentages[-1] = 100 - sum(percentages[:-1])

        total_percent = sum(percentages)
        if not (99.9 <= total_percent <= 100.1):
            raise Exception(f"Percentage sum error: {total_percent:.2f}% (should be 100%)")

        other_details = []
        other_percentage = percentages[-1]

        combined_data.append({
            'label': label,
            'categories': categories,
            'percentages': percentages,
            'other_details': other_details,
            'other_percentage': other_percentage
        })

    return combined_data

import pandas as pd
import matplotlib.pyplot as plt
import re
import numpy as np
import os

# 设置图片分辨率和字体
plt.rcParams['figure.dpi'] = 300
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams["font.family"] = ["Arial", "Helvetica", "sans-serif"]

# 颜色方案
color_scheme = {
    'Mem': '#E53935' ,
    'Compute': '#43A047',
    'Mem_Queue_Full': '#1E88E5',
    'Scheduler': '#8E24AA',
    'Barrier': '#FFB300',
    'Others': '#969696'
}

unit_dict = {
    'Mbyte': int(2 ** 20),
    'cycle/usecond': int(1e6),
    'Gbyte': int(2 ** 30),
    'cycle': 1,
    'cycle/nsecond': int(1e9),
    'inst/cycle': 1,
    'Kbyte/cycle': int(2 ** 10),
    'inst': 1,
    'byte/cycle': 1,
    'warp': 1
}

# 其他函数保持不变... (collect_info, analyze_other_reasons, process_data, print_other_details)

def plot_stacked_pairs(group1_data, group2_data, group1_name="TQP", group2_name="TQEx"):
    if len(group1_data) != len(group2_data):
        raise ValueError("两组数据数量必须相等")

    n_pairs = len(group1_data)
    categories = group1_data[0]['categories']

    # 调整图表尺寸（适当加宽以容纳折线）
    fig, ax = plt.subplots(figsize=(9, 5))

    # 柱状图参数
    bar_width = 0.28
    inter_bar_gap = 0.08
    pair_spacing = 0.55

    # 存储折线数据的列表
    line_x = []
    line_y = []

    # 绘制堆叠柱状图
    for pair_idx in range(n_pairs):
        x_base = pair_idx * (bar_width * 2 + inter_bar_gap + pair_spacing)

        # 第一组数据
        data1 = group1_data[pair_idx]
        bottom = 0
        mem_total = 0  # 用于累计Mem + Mem_Queue_Full的高度
        for i, cat in enumerate(categories):
            ax.bar(
                x_base,
                data1['percentages'][i],
                bar_width,
                bottom=bottom,
                color=color_scheme[cat],
                edgecolor='black',
                alpha=0.9,
            )
            # 累计Mem和Mem_Queue_Full的高度
            if cat in ['Mem', 'Mem_Queue_Full']:
                mem_total += data1['percentages'][i]
            bottom += data1['percentages'][i]
        # 记录折线点（第一组柱形右侧中点）
        line_x.append(x_base -  bar_width/2 )
        line_y.append(mem_total)

        # 第二组数据
        data2 = group2_data[pair_idx]
        bottom = 0
        mem_total = 0
        for i, cat in enumerate(categories):
            ax.bar(
                x_base + bar_width + inter_bar_gap,
                data2['percentages'][i],
                bar_width,
                bottom=bottom,
                color=color_scheme[cat],
                edgecolor='black',
                alpha=0.9,
            )
            if cat in ['Mem', 'Mem_Queue_Full']:
                mem_total += data2['percentages'][i]
            bottom += data2['percentages'][i]
        # 记录折线点（第二组柱形右侧中点）
        line_x.append(x_base + bar_width/2 + inter_bar_gap)
        line_y.append(mem_total)

        # 添加组内两个柱形之间的竖直线（连接同一对的两个点）
        if pair_idx < n_pairs:  # 最后一组不需要右侧连接线
            line_x.append(x_base + bar_width/2  + inter_bar_gap)
            line_y.append(mem_total)

    line_x.append(x_base + bar_width *3 / 2 + inter_bar_gap)
    line_y.append(mem_total)
    # 绘制阶梯状折线（只在水平和垂直方向转折）
    ax.step(
        line_x,
        line_y,
        color='#FF5722',  # 橙色折线（醒目且与现有颜色不冲突）
        linewidth=3,
        where='post',  # 确保折线水平段在数据点之后
        marker=None,  # 数据点标记
        markersize=6,  # 标记大小
        markerfacecolor='#FF5722',
        markeredgecolor='white',
        markeredgewidth=1,
        linestyle = '--'
    )

    # # 添加折线说明
    # ax.text(
    #     0.02, 0.98,
    #     'Mem + Mem_Queue_Full 总占比',
    #     color='#FF5722',
    #     fontsize=10,
    #     ha='left',
    #     va='top',
    #     transform=ax.transAxes,
    #     bbox=dict(facecolor='white', edgecolor='none', alpha=0.8)
    # )

    # 关键修改：显式创建图例项，确保所有类别都有显示
    legend_items = []
    for cat in categories:
        legend_items.append(plt.Rectangle((0, 0), 1, 1, fc=color_scheme[cat], ec='black'))

    # 调整图例位置到图表上方
    ax.legend(
        legend_items, categories,
        loc='upper center',
        bbox_to_anchor=(0.5, 1.05),
        ncol=len(categories),  # 一行排开所有类别
        fontsize=10,
        title_fontsize=12,
        frameon=False,  # 无边框
        handlelength=1.5,  # 缩短图例颜色块
        handletextpad=0.5,  # 减小颜色块和文字间距
    )

    # 设置坐标轴
    ax.set_ylabel('PCT (%)', fontsize=12)
    ax.set_xlabel('Query', fontsize=12)

    # 设置x轴刻度和标签
    ax.set_xticks([
        pair_idx * (bar_width * 2 + inter_bar_gap + pair_spacing) +
        bar_width/2 + inter_bar_gap/2
        for pair_idx in range(n_pairs)
    ])
    ax.set_xticklabels([f"{group1_data[i]['label']}" for i in range(n_pairs)], fontsize=12)
    plt.yticks(fontsize=12)

    # 设置y轴范围（确保折线不会超出）
    ax.set_ylim(0, 105)

    # 添加网格线
    ax.grid(axis='y', linestyle='--', alpha=0.7)

    # 美化图表
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # 调整布局
    plt.tight_layout(rect=[0, 0, 1, 0.9])  # 为上方图例留出空间
    plt.savefig('stacked_comparison_with_line.png', dpi=300, bbox_inches='tight')
    plt.show()

# 其他函数保持不变... (load_group, main)


def load_group(files):
    labels = []
    stalled_sums = []
    stalled_columns = []

    for path in files:
        if not os.path.exists(path):
            print(f"Warning: File not found - {path}")
            continue
        try:
            label, s_sums, s_cols = collect_info(path)
            labels.append(label)
            stalled_sums.append(s_sums)
            stalled_columns.append(s_cols)
        except Exception as e:
            print(f"Error processing file {path}: {e}")

    if not labels:
        raise ValueError("No valid data loaded")

    return process_data(labels, stalled_sums, stalled_columns)


if __name__ == "__main__":
    path1 = [
        '/Users/zhanghaitao/tqp-sf10/test-sf1-1.csv',
        '/Users/zhanghaitao/tqp-sf10/test-sf1-2.csv',
        '/Users/zhanghaitao/tqp-sf10/test-sf1-6.csv',
        '/Users/zhanghaitao/tqp-sf10/test-sf1-9.csv',
        '/Users/zhanghaitao/tqp-sf10/test-sf1-14.csv',
        '/Users/zhanghaitao/tqp-sf10/test-sf1-18.csv'
    ]

    path2 = [
        '/Users/zhanghaitao/new-tqex-sf10/test-sf1-1.csv',
        '/Users/zhanghaitao/new-tqex-sf10/test-sf1-2.csv',
        '/Users/zhanghaitao/new-tqex-sf10/test-sf1-6.csv',
        '/Users/zhanghaitao/new-tqex-sf10/test-sf1-9.csv',
        '/Users/zhanghaitao/new-tqex-sf10/test-sf1-14.csv',
        '/Users/zhanghaitao/new-tqex-sf10/test-sf1-18.csv'
    ]

    print("Loading data and analyzing Warp stall reasons...")
    group1 = load_group(path1)
    group2 = load_group(path2)

    print("\n==== Other category detailed analysis ====")

    print("\nGenerating comparison chart...")
    plot_stacked_pairs(group1, group2)