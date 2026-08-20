import matplotlib.pyplot as plt
# plt.rcParams['figure.dpi'] = 60
# 示例数据
categories = ['P100', 'V100', 'A100']
yticks = [2, 4, 8, 16, 32, 64, 128]
values = [[3.017619407, 4.507887188, 7.663356276],
          [6.283855127,	6.989945748, 10.92464998],
          [9.760303866,	15.1208576,	25.02901749],
          [3.934438525,	5.558145549, 8.768698902],
          # [35.28734006,	48.87704291, 68.91563585],
          [6.474897206,	9.927850278, 17.04918699]]
# 定义每个柱子的颜色
colors = ['#0077b6', 'orange', 'indianred']
# 创建垂直柱状图
fig, axs = plt.subplots(1, 5, figsize=(20, 6), sharey=True)

for i in range(5):
    axs[i].bar(categories, values[i], color=colors)
    # 添加固定值的水平线
    line = axs[i].axhline(y=1.347, color='black', linestyle='--', linewidth=1.5, label='P100')
    line.set_dashes([10, 6])
    if i == 0:
        axs[i].text(x='P100', y=1.417, s='P100', color='black', ha='center', fontsize=20)
    line = axs[i].axhline(y=1.992, color='black', linestyle='--', linewidth=1.5, label='V100')
    line.set_dashes([10, 6])
    if i == 0:
        axs[i].text(x='P100', y=1.942, s='V100', color='black', ha='center', fontsize=20)
    line = axs[i].axhline(y=2.391, color='black', linestyle='--', linewidth=1.5, label='A100')
    line.set_dashes([10, 6])
    if i == 0:
        axs[i].text(x='P100', y=2.441, s='A100', color='black', ha='center', fontsize=20)

    if i == 2:
        axs[i].set_title(f'Q6', fontsize=30)
    elif i == 3:
        axs[i].set_title(f'Q9', fontsize=30)
    # elif i == 4:
    #     axs[i].set_title(f'Q14', fontsize=24)
    elif i == 4:
        axs[i].set_title(f'Q18', fontsize=30)
    else:
        axs[i].set_title(f'Q{i+1}', fontsize=30)

    axs[i].set_xticklabels(categories, rotation=45, ha='center', fontsize = 30)

    axs[i].tick_params(axis='x', labelsize=30)
    axs[i].set_xlabel('Device', fontsize=32)
    axs[i].set_yscale('log', base=2)
    axs[i].set_yticks(yticks)
    axs[i].tick_params(axis='y', labelsize=30)
    axs[i].set_yticklabels(yticks)
# plt.title('')


# axs[0].text(-1.3, 0.7,  # 横线中点上方10%
#             'Device',
#             color='black',
#             fontsize=30,
#             ha='center')
axs[0].set_ylabel("TQEx's speedup \n over DuckDB", fontsize=30)
axs[0].set_yticklabels(yticks)
plt.ylim(0,32)

# 显示图形
# 自动调整布局，使得子图元素之间没有重叠
plt.tight_layout()
plt.savefig('Cost_Performance.pdf')
plt.show()