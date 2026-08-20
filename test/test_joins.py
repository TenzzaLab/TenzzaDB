import time

import torch
device = 'cuda'

def optimize(ID_r, ID_s, start_r, len_r, l_max):
    increment = torch.arange(l_max, dtype =start_r.dtype, device = ID_r.device)
    idx_r = start_r.view(-1,1) + increment
    mask = len_r.view(-1,1) > increment
    idx_r = idx_r.view(-1)[mask.view(-1)]
    return torch.repeat_interleave(ID_r, len_r), ID_s[idx_r]

def sort_based_join(left_data, right_data):
    left_data, left_idx = torch.sort(left_data)
    right_data, right_idx = torch.sort(right_data)
    left_max = left_data[-1]
    right_max = right_data[-1]
    minlength = (left_max if left_max > right_max else right_max) + 1
    left_hist = torch.bincount(left_data, minlength=minlength)
    right_hist = torch.bincount(right_data, minlength=minlength)
    # 计算hist_mul (step 3)
    hist_mul = torch.mul(left_hist, right_hist)
    # 获得计算用left和right hist (step 4)
    cum_left_hist = torch.cumsum(left_hist, dim=0)
    cum_right_hist = torch.cumsum(right_hist, dim=0)
    # 计算cumHistMul (step 5)
    cum_hist_mul = torch.cumsum(hist_mul, dim=0)
    offset = torch.arange(cum_hist_mul[-1], device=device)

    out_bucket = torch.bucketize(offset, cum_hist_mul, right=True)

    # gen out_idx (setp 8)
    floor_offset = (cum_hist_mul - hist_mul)[out_bucket]
    offset.sub_(floor_offset)
    right_hist_bucket = right_hist[out_bucket]
    # eliminate 0 divide error
    torch.masked_fill(right_hist_bucket, right_hist_bucket == 0, 1)
    left_inner_idx = cum_left_hist[out_bucket] - left_hist[out_bucket] + torch.div(offset,
                                                                                   right_hist_bucket,
                                                                                   rounding_mode='floor')
    right_inner_idx = cum_right_hist[out_bucket] - right_hist[out_bucket] + torch.remainder(offset,
                                                                                            right_hist_bucket)

    return left_inner_idx, right_inner_idx

def index_join(left_data, right_data):
    left_data, left_idx = torch.sort(left_data)
    unique_left,counts = torch.unique_consecutive(left_data, return_counts=True)
    prefix = torch.cumsum(counts,dim=0)-counts
    # check match
    # start = time.time()
    candidates = torch.bucketize(right_data, unique_left, right=True) - 1
    # end = time.time()
    # torch.cuda.synchronize()
    # print(f'bucketize---{end - start}')
    mask = unique_left[candidates] == right_data
    idx_s = candidates[mask]
    id_r = torch.nonzero(mask)
    len_r = counts[idx_s]
    start_r = prefix[idx_s]
    l_max = torch.max(len_r)
    return optimize(id_r,left_idx,start_r,len_r,l_max)

def index_join_sorted(left_data, right_data):

    left_data, left_idx = torch.sort(left_data)
    unique_left,counts = torch.unique_consecutive(left_data, return_counts=True)
    prefix = torch.cumsum(counts, dim=0) - counts
    # start = time.time()
    right_data, right_idx = torch.sort(right_data)
    # torch.cuda.synchronize()
    # end = time.time()
    # print(f'sort right---{end - start}')
    # check match
    # start = time.time()
    candidates = torch.bucketize(right_data, unique_left, right = True)-1
    # end = time.time()
    # torch.cuda.synchronize()
    # print(f'bucketize---{end - start}')
    mask = unique_left[candidates] == right_data
    idx_s = candidates[mask]
    id_r = right_idx[mask]
    len_r = counts[idx_s]
    start_r = prefix[idx_s]
    l_max = torch.max(len_r)
    return optimize(id_r,left_idx,start_r,len_r,l_max)

if __name__ == '__main__':
    sort_base = []
    index_base = []
    index_base_plus_sort = []
    ratio_list = []
    num_r = int(1e7)
    ratio = 1
    selectivity = 0.7
    s_avg_collide = 2
    while num_s >100:
        print(f'===============ratio-{ratio}=======================')
        num_s = int(num_r / ratio)
        ratio_list.append(ratio)
        range_s = int(num_s/s_avg_collide)
        range_r = int(range_s/ selectivity)
        left_data = torch.randint(low = 0, high=range_s, size=(num_s,), device='cuda')
        right_data = torch.randint(low = 0, high=range_r, size=(num_r,), device='cuda')

        recorder = []
        # print('===============sort base=======================')
        for i in range(5):
                    start = time.time()
                    res1, res2 = sort_based_join(left_data, right_data)
                    torch.cuda.synchronize()
                    end = time.time()
                    # print(end-start)
                    recorder.append(end-start)
        print(res1.shape, res2.shape)
        mean_time_last3 = sum(recorder[-3:])/3
        print(f'sort-{mean_time_last3}')
        sort_base.append(mean_time_last3)
        # print('===============index join=======================')
        recorder = []
        for i in range(5):
            start = time.time()
            res1, res2 = index_join(left_data, right_data)
            torch.cuda.synchronize()
            end = time.time()
            # print(end-start)
            recorder.append(end - start)
        print(res1.shape, res2.shape)
        mean_time_last3 = sum(recorder[-3:]) / 3
        print(f'index-{mean_time_last3}')
        index_base.append(mean_time_last3)
        # print('===============index join+ sort=======================')
        recorder = []
        for i in range(5):
            start = time.time()
            res1, res2 = index_join_sorted(left_data, right_data)
            torch.cuda.synchronize()
            end = time.time()
            # print(end-start)
            recorder.append(end - start)
        print(res1.shape, res2.shape)
        mean_time_last3 = sum(recorder[-3:]) / 3
        index_base_plus_sort.append(mean_time_last3)
        print(f'index+sort-{mean_time_last3}')
        # update
        ratio*=10
    print(ratio_list)
    print(sort_base)
    print(index_base)
    print(index_base_plus_sort)
