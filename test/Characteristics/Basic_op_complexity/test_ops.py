import torch
import time




def test_zeros(scale):
    cost_list =[]
    for i in range(5):
        torch.cuda.synchronize()
        start = time.time()
        zeros = torch.zeros(scale,device='cuda')
        torch.cuda.synchronize()
        end = time.time()
        cost = end - start
        cost_list.append(cost)
    return sorted(cost_list)[2]

def test_ones(scale):
    cost_list = []
    for i in range(5):
        torch.cuda.synchronize()
        start = time.time()
        ones = torch.ones(scale, device='cuda')
        torch.cuda.synchronize()
        end = time.time()
        cost = end - start
        cost_list.append(cost)
    return sorted(cost_list)[2]
def test_scatter(index,data,zeros):
    cost_list = []
    for i in range(5):
        torch.cuda.synchronize()
        start = time.time()
        torch.scatter(zeros, dim=0, index=index, src=data)
        torch.cuda.synchronize()
        end = time.time()
        cost = end - start
        cost_list.append(cost)
    return sorted(cost_list)[2]

def test_scatter_reduce(index,data,zeros):
    cost_list = []
    for i in range(5):
        torch.cuda.synchronize()
        start = time.time()
        torch.scatter_add(zeros, dim=0, index=index, src=data)
        torch.cuda.synchronize()
        end = time.time()
        cost = end - start
        cost_list.append(cost)
    return sorted(cost_list)[2]

def test_unique_all(index):
    cost_list = []
    for i in range(5):
        torch.cuda.synchronize()
        start = time.time()

        torch.unique(index, return_inverse=True, return_counts=True)
        torch.cuda.synchronize()
        end = time.time()
        cost = end - start
        cost_list.append(cost)
    return sorted(cost_list)[2]

def test_unique_only(index):
    cost_list = []
    for i in range(5):
        torch.cuda.synchronize()
        start = time.time()

        torch.unique(index)
        torch.cuda.synchronize()
        end = time.time()
        cost = end - start
        cost_list.append(cost)
    return sorted(cost_list)[2]

def test_unique_inverse(index):
    cost_list = []
    for i in range(5):
        torch.cuda.synchronize()
        start = time.time()

        torch.unique(index, return_inverse=True)
        torch.cuda.synchronize()
        end = time.time()
        cost = end - start
        cost_list.append(cost)
    return sorted(cost_list)[2]
def test_unique_consecutive(data):
    sorted_data,_ = torch.sort(data)
    torch.cuda.synchronize()
    cost_list = []
    for i in range(5):
        torch.cuda.synchronize()
        start = time.time()

        torch.unique_consecutive(sorted_data, return_inverse=True,return_counts = True)
        torch.cuda.synchronize()
        end = time.time()
        cost = end - start
        cost_list.append(cost)
    return sorted(cost_list)[2]
def test_sort(index):
    cost_list = []
    for i in range(5):
        torch.cuda.synchronize()
        start = time.time()

        torch.sort(index)
        torch.cuda.synchronize()
        end = time.time()
        cost = end - start
        cost_list.append(cost)
    return sorted(cost_list)[2]

def test_mask_select(index,mask):
    cost_list = []
    for i in range(5):
        torch.cuda.synchronize()
        start = time.time()
        torch.masked_select(index, mask)
        torch.cuda.synchronize()
        end = time.time()
        cost = end - start
        cost_list.append(cost)
    return sorted(cost_list)[2]

def test_bucketize(index,data):
    cost_list = []
    for i in range(5):
        torch.cuda.synchronize()
        start = time.time()

        torch.bucketize(index, data)
        torch.cuda.synchronize()
        end = time.time()
        cost = end - start
        cost_list.append(cost)
    return sorted(cost_list)[2]

def analyse_scatter_collision(scale,collision_factor):
    rand_range = int(scale / collision_factor)
    data = torch.randint(low=0, high=1000, size=(scale,), device='cuda')
    zeros = torch.zeros(rand_range, device='cuda', dtype=data.dtype)
    index = torch.randint(low=0, high=rand_range, size=(scale,), device='cuda')
    return test_scatter(index, data, zeros),test_scatter_reduce(index, data, zeros)

def analyse_scatter(scale):
    collision_list = []
    time_list_base= []
    time_list_reduce = []
    collision_factor = 1
    for i in range(6):
        collision_list.append(collision_factor)
        time_base, time_reduce = analyse_scatter_collision(scale,collision_factor)
        collision_factor *= 10
        time_list_base.append(time_base)
        time_list_reduce.append(time_reduce)
        print('========finish collision = {}'.format(collision_factor))
    return collision_list,time_list_base,time_list_reduce


def analyse_ops():
    scale = int(1e4)
    scale_list = []
    scatter_list = []
    scatter_add_list =[]
    cost_ones_list =[]
    cost_zeros_list =[]
    cost_sort_list =[]
    cost_unique_all_list =[]
    cost_unique_only_list = []
    cost_unique_inverse_list = []
    cost_mask_list =[]
    cost_bucketize_list =[]
    consec_list = []
    for i in range(4):
        scale_list.append(scale)
        rand_range = int(scale / 100)
        data = torch.randint(low=0, high=1000, size=(scale,), device='cuda')
        zeros = torch.zeros(rand_range, device='cuda', dtype=data.dtype)
        index = torch.randint(low=0, high=rand_range, size=(scale,), device='cuda')
        mask = data>344
        #=================
        scatter = test_scatter(index, data, zeros)
        scatter_add = test_scatter_reduce(index, data, zeros)
        cost_ones = test_ones(scale)
        cost_zeros = test_zeros(scale)
        cost_sort = test_sort(index)
        consec = test_unique_consecutive(index)
        cost_unique_all = test_unique_all(index)
        cost_unique_only = test_unique_only(index)
        cost_unique_inverse = test_unique_inverse(index)
        cost_mask = test_mask_select(index,mask)
        cost_bucketize = test_bucketize(index,data)
        #==================
        scatter_list.append(scatter)
        scatter_add_list.append(scatter_add)
        cost_ones_list.append(cost_ones)
        cost_zeros_list.append(cost_zeros)
        cost_sort_list.append(cost_sort)
        cost_unique_all_list.append(cost_unique_all)
        cost_unique_only_list.append(cost_unique_only)
        cost_unique_inverse_list.append(cost_unique_inverse)
        cost_mask_list.append(cost_mask)
        cost_bucketize_list.append(cost_bucketize)
        consec_list.append(consec)
        #================
        print('=============finish scale = {}'.format(scale))
        scale*=10
    return scale_list,scatter_list,scatter_add_list,cost_ones_list,cost_zeros_list,cost_sort_list,cost_unique_all_list,cost_unique_only_list,cost_unique_inverse_list,cost_mask_list,cost_bucketize_list,consec_list
import matplotlib.pyplot as plt
# scale = int(1e6)
# collision_list,time_list_base,time_list_reduce = analyse_scatter(scale)
#
# plt.xlabel('sparse factor')
# plt.ylabel('time')
# plt.yscale('log')  # 设置纵坐标的缩放len(time_record1),
# plt.xscale('log')  # 设置纵坐标的缩放
# plt.plot( collision_list,time_list_base, 'r',label='base')
# plt.plot( collision_list,time_list_reduce,'g',label='reduce')
# # plt.plot(collision_list,new_time,'b',label = 'new version')
# # ax1.legend(loc=0)
# plt.legend()
#
# plt.savefig('scatter.jpg',bbox_inches='tight')
# plt.clf()
#######==================================

scale_list,scatter_list,scatter_add_list,cost_ones_list,cost_zeros_list,cost_sort_list,cost_unique_all_list,cost_unique_only_list,cost_unique_inverse_list,cost_mask_list,cost_bucketize_list,consec_list= analyse_ops()
plt.xlabel('scale')
plt.ylabel('time')
plt.yscale('log')  # 设置纵坐标的缩放len(time_record1),
plt.xscale('log')  # 设置纵坐标的缩放
plt.plot( scale_list,scatter_list, 'r',label='scatter-100')
plt.plot( scale_list,scatter_add_list,'g',label='scatter_reduce-100')
plt.plot( scale_list,cost_ones_list,'b',label='ones')
plt.plot( scale_list,cost_zeros_list,'c',label='zeros')
plt.plot( scale_list,cost_sort_list,'y',label='sort')
plt.plot( scale_list,cost_unique_all_list,'m',label='unique-all')
plt.plot( scale_list,cost_unique_only_list,'palegreen',label='unique-only')
plt.plot( scale_list,cost_unique_inverse_list,'skyblue',label='unique-inverse')
plt.plot( scale_list,cost_mask_list,'orange',label='mask')
plt.plot( scale_list,cost_bucketize_list,'brown',label='bucketize')
plt.plot( scale_list,consec_list,'pink',label='consecutive')

# plt.plot(collision_list,new_time,'b',label = 'new version')
# ax1.legend(loc=0)
plt.legend()

plt.savefig('ops.jpg',bbox_inches='tight')