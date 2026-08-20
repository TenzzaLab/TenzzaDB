import matplotlib.pyplot as plt
import numpy as np

# 新增统一的hatch线宽变量，后续调整只需修改这里
HATCH_LINEWIDTH = 1.2  # 可根据需要调整（原代码中为0.8，此处示例增大为1.2）

color = ['#f94144', '#f3722c', '#f8961e', '#f9c74f', '#f9844a', '#43aa8b', '#4d908e',
         '#577590', '#277da1', '#ffc2d1', '#fb6f92', '#4cc9f0']
hatch = ['**', 'oo', 'xx', '//', '..', '++', '**', 'oo', 'xx', '//', '..', '++']
hatch = ['*', 'o', 'x', '/', '.', '+'] * 2

# 定义颜色方案
phase_colors = {
    # 主流程颜色
    'First Match': color[8],
    'Prepare': color[2],
    'Second Match': color[0],

    # 处理阶段颜色
    'pre-filter': color[5],
    'compare': color[3],
    'filter FP': color[-2],

    # 候选跟踪颜色
    'initialize': color[8],
}

# 用字典维护hatch图案（键与颜色方案的键对应）
phase_hatches = {
    # 主流程图案
    'First Match': '//',
    'Prepare': 'xx',
    'Second Match': '++',

    # 处理阶段图案
    'pre-filter': r'\\',
    'compare': 'xx',
    'filter FP': '++',

    # 候选跟踪图案
    'initialize': r'//',
}

# 创建1行2列子图，比例4:6
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5), gridspec_kw={'width_ratios': [5, 6]})
plt.subplots_adjust(top=0.85, wspace=4)  # 调整顶部空间和子图间距

# ======================
# 第一个子图：合并后的total + Match1 + Match2
# ======================
width = 0.3  # 稍减柱宽，让hatch更清晰
offset = 0.3

# 使用统一变量设置全局hatch线宽（替代原plt.rcParams['hatch.linewidth']）
plt.rcParams['hatch.linewidth'] = HATCH_LINEWIDTH
ax1.set_xlim(0, 2)




minor = [2037, 242,112,848,107,27,31]
# 1. total柱子
total_data = [sum(minor[:3]), minor[3], sum(minor[4:])]
print(sum(total_data))
total_data = [i*100/sum(total_data) for i in total_data]
print(total_data)
x0 = 0.5
# 使用字典中的hatch图案，线宽由全局变量控制
ax1.bar(x0, total_data[0], width, color=phase_colors['First Match'],
        label='First Match (66.9%)', hatch=phase_hatches['First Match'], linewidth=0.8)
ax1.bar(x0, total_data[1], width, bottom=total_data[0], color=phase_colors['Prepare'],
          label='Prepare Next(25.1%)', hatch=phase_hatches['Prepare'], linewidth=0.8)
ax1.bar(x0, total_data[2], width, bottom=sum(total_data[:2]), color=phase_colors['Second Match'],
          label='Second Match (8.0%)', hatch=phase_hatches['Second Match'], linewidth=0.8)

# 2. Match1柱子
fm_breakdown = minor[:3]
sum_fm = sum(fm_breakdown)
x1 = 1.2
fm_data = [i * 100 / sum_fm for i in fm_breakdown]
print(fm_data)
ax1.bar(x1, fm_data[0], width, color=phase_colors['pre-filter'],
        label='pre-filter', hatch=phase_hatches['pre-filter'], linewidth=0.8)
ax1.bar(x1, fm_data[1], width, bottom=fm_data[0], color=phase_colors['compare'],
          label='compare', hatch=phase_hatches['compare'], linewidth=0.8)
ax1.bar(x1, fm_data[2], width, bottom=sum(fm_data[:2]), color=phase_colors['filter FP'],
          label='filter FP', hatch=phase_hatches['filter FP'], linewidth=0.8)

# 3. Match2柱子
sm_breakdown =  minor[4:]
sum_sm = sum(sm_breakdown)
sm_data = [i * 100 / sum_sm for i in sm_breakdown]
print(sm_data)
x2 = 1.7
ax1.bar(x2, sm_data[0], width, color=phase_colors['pre-filter'],
        hatch=phase_hatches['pre-filter'], linewidth=0.8)
ax1.bar(x2, sm_data[1], width, bottom=sm_data[0], color=phase_colors['compare'],
          hatch=phase_hatches['compare'], linewidth=0.8)
ax1.bar(x2, sm_data[2], width, bottom=sum(sm_data[:2]), color=phase_colors['filter FP'],
          hatch=phase_hatches['filter FP'], linewidth=0.8)

# 添加分隔线
ax1.axvline(x=0.9, color='black', linestyle='--', linewidth=1.2)

# 第一个子图的两个独立图例（带hatch）
total_handles = [
    plt.Rectangle((0, 0), 1, 1, fc=phase_colors['First Match'],
                 hatch=phase_hatches['First Match'], linewidth=HATCH_LINEWIDTH),  # 使用统一变量
    plt.Rectangle((0, 0), 1, 1, fc=phase_colors['Prepare'],
                 hatch=phase_hatches['Prepare'], linewidth=HATCH_LINEWIDTH),
    plt.Rectangle((0, 0), 1, 1, fc=phase_colors['Second Match'],
                 hatch=phase_hatches['Second Match'], linewidth=HATCH_LINEWIDTH),
]
total_labels = ['Match1', 'Prepare', 'Match2', 'Gen Res']

Match_handles = [
    plt.Rectangle((0, 0), 1, 1, fc=phase_colors['pre-filter'],
                 hatch=phase_hatches['pre-filter'], linewidth=HATCH_LINEWIDTH),
    plt.Rectangle((0, 0), 1, 1, fc=phase_colors['compare'],
                 hatch=phase_hatches['compare'], linewidth=HATCH_LINEWIDTH),
    plt.Rectangle((0, 0), 1, 1, fc=phase_colors['filter FP'],
                 hatch=phase_hatches['filter FP'], linewidth=HATCH_LINEWIDTH),
]
Match_labels = ['pre-filter', 'compare', 'filter FP']

# 放置total图例
ax1.legend(total_handles, total_labels,
           loc='upper left',
           ncol=1,
           frameon=False,
           fontsize=20,
           bbox_to_anchor=(-0.02, 1.02))

# 放置Match图例
legend2 = fig.legend(Match_handles, Match_labels,
                     loc='upper right',
                     ncol=1,
                     frameon=False,
                     fontsize=20,
                     bbox_to_anchor=(0.95, 1.02),
                     bbox_transform=ax1.transAxes)

# 设置第一个子图属性
ax1.set_xticks([x0, x1, x2])
ax1.set_xticklabels(['Total', 'Match1', 'Match2'], fontsize=22)
ax1.set_ylabel('Time percentage (%)', fontsize=22)
ax1.set_title('Time breakdown', fontsize=22, y=-0.17)
ax1.grid(axis='y', alpha=0.3)

from matplotlib.ticker import FixedLocator

ax1.yaxis.set_major_locator(FixedLocator([0, 20, 40, 60, 80, 100]))
ax1.set_yticklabels([0, 20, 40, 60, 80, 100], fontsize=20)
ax1.set_ylim(0, 145)  # 调整y轴空间


# before:727385517; after:6651751 ; cost:0.020376205444335938
# before:6651751; after:1437780 ; cost:0.002518892288208008
# FFP: before:1437780; after:1388892; cost:-2.6464462280273438e-05;
# prepare ; cost:0.008482933044433594
# before:34108555; after:214322 ; cost:0.0010721683502197266
# before:214322; after:166966 ; cost:0.0002739429473876953
# before:166966; after:161949 ; cost:0.000316619873046875
# ======================
# 第二个子图：候选跟踪
# ======================
candidates = [727385517, 6651751, 1437780, 1388892, 34108555, 214322, 166966, 161949]
short_labels = ["727M", "6.65M", "1.44M", "1.39M", "34.1M", "21.4K", "167K", "162K"]
# 按阶段顺序定义颜色和hatch（与字典对应）
bar_phases = [
    'initialize', 'pre-filter', 'compare', 'filter FP',
    'initialize', 'pre-filter', 'compare', 'filter FP',
]
bar_colors = [phase_colors[phase] for phase in bar_phases]
bar_hatches = [phase_hatches[phase] for phase in bar_phases]
# bar_hatches[1] = bar_hatches[5] = r'\\'

# 绘制带hatch的柱状图（线宽由全局变量控制）
group_width = 3.2  # 每组总宽度
bar_width = 0.8    # 单个柱子宽度
gap = 0.7          # 组之间的间隙

# 计算两组柱子的位置
x1 = np.arange(4) * bar_width  # 第一组位置
x2 = np.arange(4) * bar_width + group_width + gap  # 第二组位置，加上组间距

# 绘制两组柱子
ax2.bar(x1, candidates[:4], width=bar_width, color=bar_colors[:4],
          hatch=bar_hatches[:4], linewidth=0.8)
ax2.bar(x2, candidates[4:], width=bar_width, color=bar_colors[4:],
          hatch=bar_hatches[4:], linewidth=0.8)

ax2.set_yscale('log')
ax2.grid(axis='y', alpha=0.3)
# ax2.axvline(x=3.5, color='black', linestyle='--', linewidth=1.2)


all_x= x1.tolist()+x2.tolist()
for i, (val, label) in enumerate(zip(candidates, short_labels)):
    ax2.text(all_x[i], val * 1.1, label, ha='center', fontsize=15)

ax2.set_xticks([sum(x1)/4, sum(x2)/4])
ax2.set_xticklabels(['Match 1', 'Match 2'], fontsize=20)
ax2.set_ylabel('Active candidates', fontsize=22)
ax2.set_title('Number of candidates', fontsize=22, y=-0.17)
ax2.set_ylim(0, 1527385517)
plt.yticks(fontsize=20)

# 第二个子图的图例：使用统一变量控制hatch线宽
candidate_handles = [
    plt.Rectangle((0, 0), 1, 1, fc=phase_colors['initialize'],
                 hatch=phase_hatches['initialize'], linewidth=HATCH_LINEWIDTH),
    plt.Rectangle((0, 0), 1, 1, fc=phase_colors['pre-filter'],
                 hatch=r'\\', linewidth=HATCH_LINEWIDTH),
    plt.Rectangle((0, 0), 1, 1, fc=phase_colors['compare'],
                 hatch=phase_hatches['compare'], linewidth=HATCH_LINEWIDTH),
    plt.Rectangle((0, 0), 1, 1, fc=phase_colors['filter FP'],
                 hatch=phase_hatches['filter FP'], linewidth=HATCH_LINEWIDTH),
]
candidate_labels = ['initialize', 'pre-filter', 'compare', 'filter FP', 'Result']

ax2.legend(candidate_handles, candidate_labels,
           loc='upper right',
           ncol=1,
           frameon=False,
           fontsize=20,
           bbox_to_anchor=(1, 1.03))

fig.tight_layout()
# 保存并显示
plt.savefig('string_prof.pdf', bbox_inches='tight', dpi=300, bbox_extra_artists=[legend2])
plt.show()