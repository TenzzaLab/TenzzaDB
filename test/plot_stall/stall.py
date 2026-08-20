# 在下面的代码基础上，我希望追加——我希望对于每个row个标出前两个bar的总占比，使用一条蓝色的线表示：
import matplotlib.pyplot as plt
import numpy as np

# BFS + HITS
# 模拟数据

operators = ['Q1', 'Q2', 'Q6', 'Q9', 'Q18']
total_time = np.array([1, 1, 1, 1, 1])
memcpy_time = np.array([])

label = ['Mem Access', 'Mem Queue', 'Compute', 'Barrier', 'Scheduler', 'Others']
q1 = [66.86581538256287, 20.946176895466103, 4.89678861950803, 2.02280974025098, 4.6966680167078, 0.5717413455042077]
q2 = [68.32397198937878, 4.929795127273278, 7.732602043690397, 10.565665964975658, 6.9188209024358915, 1.529143972246004]
q6 = [83.15414767695816, 1.49592796738533, 4.402272838888765, 6.668098654774386, 3.681294902508108, 0.5982579594852524]
q9 = [59.041343999264676, 27.010336665305402, 5.174260464037336, 3.4672733353204888, 4.650055025379092, 0.6567305106930093]
q18 = [75.19168460037142, 4.777426073472599, 7.097990891358237, 5.0387329996171415, 6.836755215820806, 1.0574102193598094]

all_data = np.array([q1, q2, q6, q9, q18])/100

# print(all_data)
# print(all_data[i])

color = ['#f94144', '#f3722c', '#f8961e', '#f9c74f', '#f9844a', '#43aa8b', '#4d908e',
         '#577590', '#277da1', '#ffc2d1', '#fb6f92', '#4cc9f0']
hatch = ['**', 'oo', 'xx', '//', '..', '++', '**', 'oo', 'xx', '//', '..', '++']
# 绘图
fig, ax = plt.subplots(figsize=(9, 5.5))
bar_height = 0.3
index = np.arange(len(operators))
offset = np.zeros(5)
idx = [0,2,3,5,7,10]
color = [color[i] for i in idx]
hatch = [hatch[i] for i in idx]

for i in range(len(label)):

    ax.barh(index, all_data[:,i], bar_height, label=label[i], left=offset, color=color[i], hatch=hatch[i])
    offset += all_data[:,i]

# 添加标题和标签
ax.set_xlabel('Stall causes breakdown', fontsize=22)
ax.set_ylabel('Query', fontsize=22)

# 设置横坐标刻度标签
ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_xticklabels([0.0, 0.2, 0.4, 0.6, 0.8, 1.0], fontsize='22')
# 设置横坐标刻度标签

plt.xlim(0.0, 1.0)
ax.set_yticks(index)
ax.set_yticklabels(operators, fontsize='22')

# plt.xlim(0.2, 1.0)
ax.legend(
    loc='upper center',  # 基准位置：图表顶部中心
    bbox_to_anchor=(0.5, 1.21),  # 调整位置（x=0.5为水平中心，y=1.2为顶部外侧）
    ncol=3,  # 6个标签横向排成1排（与label数量一致）
    fancybox=True,
    prop={'size': 18},  # 适当缩小字体避免拥挤
    frameon=False,  # 无边框
    columnspacing=1.2,  # 列间距
    handletextpad=0.5  # 图例符号与文字的间距
)

# 调整布局，为顶部图例留出空间
plt.subplots_adjust(top=0.8)  # 减少顶部边距，为图例腾出位置
fig.tight_layout(rect=[0, 0, 1, 0.85])  # 限制图表区域，避免图例被裁剪
# plt.savefig('p1.png', dpi=400)
# 调整子图布局，防止图例被裁剪
fig.tight_layout()
plt.savefig('stall_reasons_small.pdf')
plt.show()

# label = ['Mem', 'Mem_Queue_Full', 'Compute', 'Barrier', 'Scheduler', 'Others']
# q1 = [66.86581538256287, 20.946176895466103, 4.89678861950803, 2.02280974025098, 4.6966680167078, 0.5717413455042077]
# q2 = [68.32397198937878, 4.929795127273278, 7.732602043690397, 10.565665964975658, 6.9188209024358915, 1.529143972246004]
# q6 = [83.15414767695816, 1.49592796738533, 4.402272838888765, 6.668098654774386, 3.681294902508108, 0.5982579594852524]
# q9 = [59.041343999264676, 27.010336665305402, 5.174260464037336, 3.4672733353204888, 4.650055025379092, 0.6567305106930093]
# q18 = [75.19168460037142, 4.777426073472599, 7.097990891358237, 5.0387329996171415, 6.836755215820806, 1.0574102193598094]