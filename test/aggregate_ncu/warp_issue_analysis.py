import pandas as pd
import matplotlib.pyplot as plt
import re
import numpy as np

# 设置图片分辨率

def collect_info(path = 'test.csv'):
    df = pd.read_csv(path)

    names = [col_name.strip().split(' ')[0] for col_name in df.columns]
    df.columns = names


    # 2. 计算第一个公式的值
    # 忽略第一个元素并转换为数值类型
    cycle_active_values = pd.to_numeric(df["smsp__cycles_active.avg"][1:], errors='coerce')
    issue_per_cycle_values = pd.to_numeric(df['smsp__issue_active.avg.per_cycle_active'][1:], errors='coerce')
    eligible_per_cycle_values = pd.to_numeric(df['smsp__warps_eligible.avg.per_cycle_active'][1:], errors='coerce')
    active_per_cycle_values = pd.to_numeric(df['smsp__warps_active.avg.per_cycle_active'][1:], errors='coerce')

    # 计算总周期数
    cycle_active = cycle_active_values.sum()

    # 加权平均计算
    issue_weight_avg = (issue_per_cycle_values * cycle_active_values).sum() / cycle_active
    eligible_weight_avg = (eligible_per_cycle_values * cycle_active_values).sum() / cycle_active
    active_weight_avg = (active_per_cycle_values * cycle_active_values).sum() / cycle_active
    headers = ['issue_weight_avg', 'eligible_weight_avg', 'active_weight_avg']
    data = [issue_weight_avg, eligible_weight_avg, active_weight_avg]
    print(f"issue: {issue_weight_avg}, eligible: {eligible_weight_avg}, active: {active_weight_avg}")

    # 3. 提取符合pattern的列并计算sum
    pattern = r'^smsp__warps_issue_stalled_.*\.sum$'
    stalled_columns = [col for col in df.columns if re.match(pattern, col)]
    stalled_columns = [col_name for col_name in stalled_columns if
                       'mio_throttle_pipe_mio' not in col_name and 'long_scoreboard_pipe_l1tex' not in col_name]
    headers.extend(stalled_columns)
    stalled_sums = {}
    for col in stalled_columns:
        val = pd.to_numeric(df[col][1:], errors='coerce').sum()
        stalled_sums[col] = val
        data.append(val)


    headers.append('smsp__warps_active.sum')
    # 4. 计算sum_active
    sum_active = pd.to_numeric(df['smsp__warps_active.sum'][1:], errors='coerce').sum()
    data.append(sum_active)
    return headers,data,stalled_sums,stalled_columns,sum_active




def plot(stalled_columns, stalled_sums, sum_active ):
    plt.rcParams['figure.dpi'] = 300
    # 5. 准备饼图数据并按占比降序排列
    reasons = [col.replace('smsp__warps_issue_stalled_', '').replace('.sum', '') for col in stalled_columns]
    values = [stalled_sums[col] for col in stalled_columns]

    # 创建数据列表并按占比降序排序
    data = list(zip(reasons, values))
    data.sort(key=lambda x: x[1], reverse=True)
    # reasons_sorted, values_sorted, percentages_sorted = zip(*data) if data else ([], [], [])
    mapper = {}
    for reason, value in data:
        mapper[reason] = value

    Mem_LD = mapper['imc_miss'] + mapper['long_scoreboard'] + mapper['drain'] + mapper['membar']
    Compute = mapper['math_pipe_throttle']
    Mem_Queue_Full = mapper['lg_throttle'] + mapper['mio_throttle']
    Branch = mapper['branch_resolving']
    Scheduler_Full = mapper['dispatch_stall'] + mapper['no_instruction'] + mapper['not_selected']
    selected_reasons = ['Mem_LD','Compute','Mem_Queue_Full','Branch','Scheduler_Full']
    val = [Mem_LD,Compute,Mem_Queue_Full,Branch,Scheduler_Full]
    # 6. 绘制饼图
    plt.figure(figsize=(14, 10))  # 增大画布尺寸

    # 左侧绘制饼图，右侧添加标签
    ax1 = plt.subplot(121)  # 1行2列，第1个位置

    # 生成不同颜色（使用hsv颜色空间均匀分布）
    if len(selected_reasons) > 0:
        colors = plt.cm.viridis(np.linspace(0, 1, len(selected_reasons)))
    else:
        colors = ['#1f77b4']  # 默认为蓝色

    # 绘制饼图（不显示内部百分比）
    # 修复：根据Matplotlib版本调整返回值
    if len(selected_reasons) > 0:
        wedges, texts = ax1.pie(
            val,
            startangle=90,
            pctdistance=0.85,
            colors=colors,
            wedgeprops={'edgecolor': 'white', 'linewidth': 1}  # 白色边框
        )

    # 美化饼图文本（仅保留标签，隐藏百分比）
    for text in texts:
        text.set_visible(False)  # 隐藏饼图上的原始标签

    # 添加标题
    ax1.set_title('Warp Issue Stalled Reasons', fontsize=16, pad=15)

    # 右侧添加详细标签（带百分比）
    ax2 = plt.subplot(122)
    ax2.axis('off')  # 隐藏坐标轴

    # 计算标签位置（垂直排列，按占比降序）
    label_y = 1.0
    label_spacing = 1.0 / (len(selected_reasons) + 1)

    # 绘制标签（原因、数值、百分比）
    for i, (reason, value) in enumerate(zip(selected_reasons, val)):
        percent = value / sum_active * 100
        color = colors[i] if i < len(colors) else '#1f77b4'

        # 绘制颜色方块
        ax2.add_patch(plt.Rectangle((0.1, label_y - label_spacing), 0.1, label_spacing, color=color))

        # 绘制原因名称（较大字体）
        ax2.text(0.25, label_y - label_spacing / 2,
                 f"{reason}",
                 verticalalignment='center',
                 fontsize=12,  # 增大字体
                 fontweight='bold')

        # 绘制数值和百分比（中等字体）
        ax2.text(0.7, label_y - label_spacing / 2,
                 f"num_stall: {value:,}\npct: {percent:.1f}%",
                 verticalalignment='center',
                 fontsize=10)  # 增大字体

        label_y -= label_spacing

    # 添加总活跃warp数到饼图中心
    centre_circle = plt.Circle((0, 0), 0.70, fc='white', edgecolor='gray', linewidth=0.5)
    ax1.add_artist(centre_circle)
    ax1.text(0, 0, f'total_active_warps:\n{sum_active:.2e}',
             ha='center', va='center', fontsize=14)  # 增大字体

    # 添加总标题
    plt.suptitle('Warp Issue Stalled Reasons Distribution', y=0.98, fontsize=18)

    plt.tight_layout()
    plt.show()

# headers,data,stalled_sums,stalled_columns,sum_active = collect_info()
# print(headers)
# print(data)
# print(pd.DataFrame([data], columns=headers))