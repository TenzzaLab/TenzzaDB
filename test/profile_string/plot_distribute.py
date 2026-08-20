import matplotlib.pyplot as plt
import numpy as np
import matplotlib

# matplotlib.use('TkAgg')

# 计算各部分的实际时间（总时间34ms）
total_time = 34
main_times = [
    total_time * 66.9 / 100,  # First Match
    total_time * 25.1 / 100,  # Preparation Steps
    total_time * 6.3 / 100,  # Second Match
    total_time * 1.7 / 100  # Result Generation
]
sub1_times = [
    main_times[0] * 85.3 / 100,  # First Match - Prefilter
    main_times[0] * 11.4 / 100,  # First Match - Check Middle
    main_times[0] * 3.3 / 100  # First Match - Filter FP
]
sub2_times = [
    main_times[2] * 57.7 / 100,  # Second Match - Prefilter
    main_times[2] * 25.0 / 100,  # Second Match - Check Middle
    main_times[2] * 17.3 / 100  # Second Match - Filter FP
]

# 创建8x8画布
fig = plt.figure(figsize=(8, 8))
ax_main = fig.add_subplot(111)

# 和谐的颜色方案
main_colors = [
    '#ffb3b3',  # 浅红色（主图）
    '#b3d1ff',  # 浅蓝色（主图）
    '#b3ffb3',  # 浅绿色（主图）
    '#d9d9f2'  # 浅紫色（主图）
]
sub_colors = [
    '#ff6666',  # 红色（子图，稍高饱和度）
    '#66a3ff',  # 蓝色（子图，稍高饱和度）
    '#66cc66'  # 绿色（子图，稍高饱和度）
]

# 主饼图
main_sizes = [66.9, 25.1, 6.3, 1.7]
main_explode = (0.05, 0.05, 0.05, 0.1)

wedges_main = ax_main.pie(
    main_sizes, explode=main_explode, labels=None,
    colors=main_colors, autopct=None, shadow=True,
    startangle=90
)[0]

# 手动绘制主饼图标签
ax_main.text(-0.1, -0.5,
             f'First Match\n{main_times[0]:.2f}ms\n(66.9%)',
             fontsize=10, ha='center', va='center',
             bbox=dict(facecolor='white', edgecolor='gray', alpha=0.7, boxstyle='round,pad=0.3'))

ax_main.text(0.55, 0.2,
             f'Prepare Next\n{main_times[1]:.2f}ms\n(25.1%)',
             fontsize=10, ha='center', va='center',
             bbox=dict(facecolor='white', edgecolor='gray', alpha=0.7, boxstyle='round,pad=0.3'))

ax_main.text(0.2, 0.6,
             f'Second Match\n{main_times[2]:.2f}ms\n(6.3%)',
             fontsize=10, ha='center', va='center',
             bbox=dict(facecolor='white', edgecolor='gray', alpha=0.7, boxstyle='round,pad=0.3'))

ax_main.text(0, 1.23,
             f'Gen Result\n{main_times[3]:.2f}ms\n(1.7%)',
             fontsize=10, ha='center', va='center',
             bbox=dict(facecolor='white', edgecolor='gray', alpha=0.7, boxstyle='round,pad=0.3'))

# 小饼图1（First Match详情）
ax_sub1 = fig.add_axes([0.05, 0.4, 0.4, 0.4])
sub1_sizes = [85.3, 11.4, 3.3]

# 绘制小饼图并获取楔形对象（用于计算角度）
wedges_sub1 = ax_sub1.pie(
    sub1_sizes, labels=None, colors=sub_colors,
    autopct=None, shadow=False, startangle=90
)[0]

# 为小饼图1添加标题
ax_sub1.set_title('first match breakdown', fontsize=13, y=0.9)

# 根据百分比计算小饼图1各部分中心位置并添加标签
current_angle = 90  # 起始角度（与pie的startangle一致）
for i, (size, wedge) in enumerate(zip(sub1_sizes, wedges_sub1)):
    # 计算当前扇形的中心角度
    angle = current_angle + size / 2 * 3.6  # 百分比转角度（360°=100%）
    current_angle += size * 3.6  # 更新下一个扇形的起始角度

    # 将角度转换为弧度
    rad = np.radians(angle)
    # 计算标签位置（距离中心0.7倍半径处）
    x = 0.7 * np.cos(rad)
    y = 0.7 * np.sin(rad)
    if i== 0:
        y +=0.2
        x+=0.2
    if i ==1:
        x += 0.1
        y-=0.05
    if i ==2:
        y +=0.1


    # 添加标签
    ax_sub1.text(x, y, f'{sub1_times[i]:.2f}ms\n({size}%)',
                 fontsize=10, ha='center', va='center')

# 小饼图2（Second Match详情）
ax_sub2 = fig.add_axes([0.65, 0.55, 0.25, 0.25])
sub2_sizes = [57.7, 25.0, 17.3]

wedges_sub2 = ax_sub2.pie(
    sub2_sizes, labels=None, colors=sub_colors,
    autopct=None, shadow=False, startangle=90
)[0]

# 为小饼图2添加标题
ax_sub2.set_title('second match breakdown', fontsize=13, y=0.9)

# 根据百分比计算小饼图2各部分中心位置并添加标签
current_angle = 90  # 起始角度（与pie的startangle一致）
for i, (size, wedge) in enumerate(zip(sub2_sizes, wedges_sub2)):
    # 计算当前扇形的中心角度
    angle = current_angle + size / 2 * 3.6
    current_angle += size * 3.6

    # 将角度转换为弧度
    rad = np.radians(angle)
    # 计算标签位置（距离中心0.7倍半径处）
    x = 0.7 * np.cos(rad)
    y = 0.7 * np.sin(rad)
    if i== 0:
        x +=0.2
    if i ==1:
        x-= 0.12

    # 添加标签
    ax_sub2.text(x, y, f'{sub2_times[i]:.2f}ms\n({size}%)',
                 fontsize=9, ha='center', va='center')

# 右下角图例
legend_elements = [
    plt.Rectangle((0, 0), 1, 1, facecolor=sub_colors[0], edgecolor='black', alpha=0.8),
    plt.Rectangle((0, 0), 1, 1, facecolor=sub_colors[1], edgecolor='black', alpha=0.8),
    plt.Rectangle((0, 0), 1, 1, facecolor=sub_colors[2], edgecolor='black', alpha=0.8)
]
fig.legend(legend_elements, ['Prefilter', 'Check Middle', 'Filter FP'],
           loc='lower right', bbox_to_anchor=(0.87, 0.15),
           fontsize=10, title='Components', title_fontsize=12)

# 设置坐标轴范围
ax_main.set_xlim(-1.4, 1.4)
ax_main.set_ylim(-1.4, 1.4)


plt.savefig('balanced_pie_layout.pdf', dpi=300, bbox_inches='tight')
plt.show()