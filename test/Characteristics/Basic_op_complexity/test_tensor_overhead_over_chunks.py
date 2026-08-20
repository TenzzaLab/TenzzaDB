import torch
import matplotlib.pyplot as plt
import numpy as np


device = 'cuda'
scale = int(1e8)
import time
t = torch.randint(low = 0, high = 100, size = (scale,), device = device)
source = torch.zeros((int(scale/10),), device = device)
idx = torch.randint(low = 0, high = int(scale/10), size = (scale,), device = device)
chunk_size_list = [scale]
chunk_size = int(scale / 10)
while chunk_size >1:
    chunk_size_list.append(chunk_size)
    chunk_size = int(chunk_size / 10)



def test1(input):
    return input+1

def test2(input):
    return torch.sigmoid(input)

def test3(input):
    return torch.scatter(source, idx, input)

def test4(input):
    return source[input]

test_func_list = [test1, test2, test3, test4]
def test_all():
    all_res = []
    for test_func in test_func_list:
        final_time = []
        '''test whole'''
        time_list = []
        for chunk_size in chunk_size_list:
            for i in range(10):
                start = time.time()
                if chunk_size == scale:
                    res = test_func(t)
                else:
                    test_round = int(scale / chunk_size)
                    res_list = [t[int(i * chunk_size): int((i + 1) * chunk_size)] for i in range(test_round)]
                torch.cuda.synchronize()
                end = time.time()
                inner_time = end - start
                time_list.append(inner_time)
                print(inner_time)
            print(f'=========={chunk_size}===============', sum(time_list[-3:]) / 3)
            final_time.append(sum(time_list[-3:]) / 3)
        all_res.append(final_time)
    [print(func_res) for func_res in all_res]
    return all_res


def plot_results(results):
    """绘制测试结果图表"""
    # 创建一个2x2的子图
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('CUDA Operation Performance with Different Chunk Sizes', fontsize=16)

    # 展平轴数组以便迭代
    axes = axes.flatten()
    test_names = ["add", "sigmoid", "scatter_add", "index_select"]

    for i, (ax, func_name, result) in enumerate(zip(axes, test_names, results)):
        # 绘制数据
        ax.plot(chunk_size_list, result, 'o-', color=f'C{i}')

        # 设置轴标签和标题
        ax.set_title(func_name)
        ax.set_xlabel('Chunk Size')
        ax.set_ylabel('Time (seconds)')

        # 设置对数刻度
        ax.set_xscale('log')
        ax.set_yscale('log')

        # 添加网格
        ax.grid(True, which="both", linestyle='--', linewidth=0.5)

    # 调整布局
    plt.tight_layout(rect=[0, 0, 1, 0.96])  # 为suptitle留出空间
    plt.show()

if __name__ == '__main__':

    results = test_all()
    plot_results(results)



