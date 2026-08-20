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
    'Mem': '#E53935',
    'Compute': '#43A047',
    'Mem_Queue_Full': '#1E88E5',
    'Scheduler': '#8E24AA',
    'Barrier': '#FFB300',
    'Others': '#969696'
}

unit_dict = {
    'Mbyte': int(2 **20),
    'cycle/usecond': int(1e6),
    'Gbyte': int(2** 30),
    'cycle': 1,
    'cycle/nsecond': int(1e9),
    'inst/cycle': 1,
    'Kbyte/cycle': int(2 **10),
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

        categories = ['Mem', 'Mem_Queue_Full', 'Compute', 'Barrier', 'Scheduler', 'Others']
        values = [Mem, Mem_Queue_Full, Compute, Barrier, Scheduler, others]

        if total == 0:
            percentages = [0.0 for _ in values]
        else:
            percentages = [val / total * 100 for val in values]
            percentages[-1] = 100 - sum(percentages[:-1])

        total_percent = sum(percentages)
        if not (99.9 <= total_percent <= 100.1):
            raise Exception(f"Percentage sum error: {total_percent:.2f}% (should be 100%)")
        print(f'{label} = {percentages}')
        print(f"categories = {categories}")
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


def plot_single_group(group_data, group_name="TQEx"):
    n_items = len(group_data)
    categories = group_data[0]['categories']

    # 调整图表尺寸（单组数据更紧凑）
    fig, ax = plt.subplots(figsize=(8, 5))

    # 柱状图参数
    bar_width = 0.4  # 单组柱形宽度加大
    item_spacing = 0.8  # 组内间距

    # 存储折线数据的列表
    line_x = []
    line_y = []

    # 绘制堆叠柱状图
    for idx in range(n_items):
        x_base = idx * (bar_width + item_spacing)+ bar_width/2  # 单组柱形X轴基准位置

        # 绘制当前组数据
        data = group_data[idx]
        bottom = 0
        mem_total = 0  # 累计Mem + Mem_Queue_Full的高度
        for i, cat in enumerate(categories):
            ax.bar(
                x_base,
                data['percentages'][i],
                bar_width,
                bottom=bottom,
                color=color_scheme[cat],
                edgecolor='black',
                alpha=0.9,
            )
            # 累计Mem和Mem_Queue_Full的占比
            if cat in ['Mem', 'Mem_Queue_Full']:
                mem_total += data['percentages'][i]

            bottom += data['percentages'][i]
        print(mem_total)
        # 记录折线点（柱形中点）
        line_x.append(x_base - bar_width / 2)
        line_y.append(mem_total)

    line_x.append(x_base + bar_width / 2)
    line_y.append(mem_total)
    # 绘制折线（Mem + Mem_Queue_Full总占比）
    ax.step(
        line_x,
        line_y,
        color='#FF5722',  # 橙色折线
        linewidth=3,
        where='mid',  # 折线中点对齐数据点
        marker=None,
        linestyle='--'
    )

    # 图例设置（保持一行排开）
    legend_items = [plt.Rectangle((0, 0), 1, 1, fc=color_scheme[cat], ec='black') for cat in categories]
    ax.legend(
        legend_items, categories,
        loc='upper center',
        bbox_to_anchor=(0.5, 1.05),
        ncol=len(categories),
        fontsize=10,
        frameon=False,
        handlelength=1.5,
        handletextpad=0.5,
    )

    # 设置坐标轴
    ax.set_ylabel('PCT (%)', fontsize=12)
    ax.set_xlabel('Query', fontsize=12)

    # X轴刻度和标签（对齐柱形中点）
    ax.set_xticks([idx * (bar_width + item_spacing) + bar_width / 2 for idx in range(n_items)])
    ax.set_xticklabels([data['label'] for data in group_data], fontsize=12)
    plt.yticks(fontsize=12)

    # Y轴范围
    ax.set_ylim(0, 105)

    # 网格和美化
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # 调整布局
    plt.tight_layout(rect=[0, 0, 1, 0.9])  # 为上方图例留空间
    plt.savefig('stall_analysis.pdf', dpi=300, bbox_inches='tight')
    plt.show()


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
    # 仅加载group2（TQEx）的数据
    group2_path = [
        '/Users/zhanghaitao/new-tqex-sf10/test-sf1-1.csv',
        '/Users/zhanghaitao/new-tqex-sf10/test-sf1-2.csv',
        '/Users/zhanghaitao/new-tqex-sf10/test-sf1-6.csv',
        '/Users/zhanghaitao/new-tqex-sf10/test-sf1-9.csv',
        '/Users/zhanghaitao/new-tqex-sf10/test-sf1-14.csv',
        '/Users/zhanghaitao/new-tqex-sf10/test-sf1-18.csv'
    ]

    print("Loading data and analyzing Warp stall reasons...")
    group2 = load_group(group2_path)

    print("\nGenerating single group chart...")
    plot_single_group(group2, group_name="TQEx")  # 仅展示group2