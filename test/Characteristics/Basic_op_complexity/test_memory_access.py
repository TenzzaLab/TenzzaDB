import torch
device = 'cuda'
scale = int(1e7)
src_scale = int(2e8)
src =  torch.randint(low = 0, high = 100, size = (src_scale,),dtype = torch.int32, device = device)
import time
t = torch.arange(scale, device = device)

sparsity = []
final_time = []
sparse_factor = 1
while sparse_factor*scale<src_scale:
    sparsity.append(sparse_factor)
    time_list = []
    idx = t *sparse_factor
    for i in range(10):
        start = time.time()
        res = src[idx]
        torch.cuda.synchronize()
        end = time.time()
        inner_time = end - start
        time_list.append(inner_time)
        print(inner_time)
    print(f'=========={sparse_factor}===============',sum(time_list[-3:])/3)
    final_time.append(sum(time_list[-3:])/3)
    sparse_factor*=2
print(final_time)
print('**************************')
t = t[torch.randperm(t.size(0))]
sparsity = []
final_time = []
sparse_factor = 1
while sparse_factor*scale<src_scale:
    sparsity.append(sparse_factor)
    time_list = []
    idx = t *sparse_factor
    for i in range(10):
        start = time.time()
        res = src[idx]
        torch.cuda.synchronize()
        end = time.time()
        inner_time = end - start
        time_list.append(inner_time)
        print(inner_time)
    print(f'=========={sparse_factor}===============',sum(time_list[-3:])/3)
    final_time.append(sum(time_list[-3:])/3)
    sparse_factor*=2

print(final_time)