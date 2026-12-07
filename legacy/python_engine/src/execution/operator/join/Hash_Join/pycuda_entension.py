import pycuda.driver as cuda
import pycuda.autoinit
from pycuda.compiler import SourceModule
import torch
import pycuda
import numpy as np
import time


class Holder(pycuda.driver.PointerHolderBase):
    def __init__(self, t):
        super(Holder, self).__init__()
        self.t = t
        self.gpudata = t.data_ptr()

    def get_pointer(self):
        return self.t.data_ptr()

mod = SourceModule("""
__global__ void scatter_add_with_old(int* array, int* indices, int* updates, int* old_values, int num_elements) {
    auto tid =   blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < num_elements) {
        int index = indices[tid];
        int update = updates[tid];
        old_values[tid] = atomicAdd(&array[index], update);
    }
}
""")
scatter_add_kernel = mod.get_function("scatter_add_with_old")
def scatter_add_with_old(res,src,index):
    scale = src.numel()
    old_value = torch.zeros_like(index)
    block_size = 256
    grid_size = (scale + block_size - 1) // block_size
    scatter_add_kernel(Holder(res), Holder(index), Holder(src), Holder(old_value),
                       np.int32(scale), block=(block_size, 1, 1), grid=(grid_size, 1))
    return res,old_value


if __name__ == '__main__':
    scale = int(3e6)
    collision = 4
    group_num = int(scale / collision)
    index = torch.randint(low=0, high=group_num, size=(scale,), dtype=torch.int32, device='cuda')
    src = torch.ones(scale, dtype=torch.int32, device='cuda')
    for i in range(10):
        res = torch.zeros(group_num, dtype=torch.int32, device='cuda')
        start = time.time()
        res,old_value = scatter_add_with_old(res,src, index)
        torch.cuda.synchronize()
        end = time.time()
        print(end - start)
    print(res,old_value)
    print(torch.max(old_value))