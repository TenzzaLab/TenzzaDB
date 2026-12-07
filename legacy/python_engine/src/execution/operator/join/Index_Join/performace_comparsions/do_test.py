import torch
import time

import os
print(os.getcwd())

from src.execution.operator.join.Index_Join.Match_methods.match_unroll import match_unroll, extract_build_id_unroll
from src.execution.operator.join.Index_Join.Match_methods.match_unroll_nonzero import match_unroll_nonzero,extract_build_id_unroll_nonzero
from src.execution.operator.join.Index_Join.Match_methods.match_skew import match_skew, extract_build_id_skew

match_methods = {
    'skew': (match_skew,extract_build_id_skew),
    'unroll': (match_unroll,extract_build_id_unroll),
    'unroll_nonzero': (match_unroll_nonzero,extract_build_id_unroll_nonzero)
}

def generate_length(l_avg,l_max,row_num):
    generated_length = torch.full((row_num,), fill_value=l_avg, device='cuda')
    i = l_max-l_avg
    vary_length_flag = i > 0
    rand_num = int(row_num / 2)
    prefix = 0
    if vary_length_flag:
        while i > 0:
            if i < l_avg:
                present_high = i + 1
            else:
                present_high = l_avg
            while True:
                tmp = torch.randint(low=0, high=present_high, size=(rand_num,), device='cuda')
                gen_max = torch.max(tmp)
                if gen_max == (present_high - 1):
                    break
            generated_length[prefix:prefix + rand_num] -= tmp
            generated_length[prefix + rand_num:] += tmp
            # update
            prefix += rand_num
            if rand_num % 2 != 0:
                prefix += 1
                rand_num -= 1
            rand_num = int(rand_num / 2)
            i -= (present_high - 1)
    permute_idx = torch.randperm(row_num, device='cuda')
    generated_length = generated_length[permute_idx]
    return generated_length

def verify_res(res_list:[]):
    res1,res2 = res_list[0]
    for tmp1,tmp2 in res_list[1:]:
        assert torch.all(res1 == tmp1) and torch.all(res2 == tmp2)

def test(l_avg, l_max, row_num, selected_idx, match_recorder):
    counts = generate_length(l_avg, l_max, row_num)
    torch.cuda.synchronize()
    print(torch.max(selected_idx))
    a = torch.sum(counts[selected_idx])
    print("*****",a)
    print(counts[:100])
    prefix = torch.cumsum(counts, dim=0) - counts
    # generate source index
    print('prepare')
    res_list = []
    for MATCH_MODE in match_methods.keys():
        print(f'-----------{MATCH_MODE}-----------')
        match, extract = match_methods[MATCH_MODE]
        recorder = []
        for i in range(10):
            start = time.time()
            res = match((selected_idx, selected_idx), counts=counts, prefix=prefix)
            torch.cuda.synchronize()
            end = time.time()
            print(end - start)
            recorder.append(end - start)
            # print(res[0].numel())
        res_list.append(res)
        res_time = sum(recorder[-3:]) / 3
        print(f'-----------{res_time}----------')
        match_recorder[MATCH_MODE].append(res_time)
    # verify_res(res_list)
    return res_list

if __name__ == '__main__':
    match_recorders = {
        'skew': [],
        'unroll': [],
        'unroll_nonzero': []
    }
    num = int(2e7)
    l_avg = 10
    interval = 5
    row_num = int(num / interval)
    source = torch.randint(low = 1, high=10,size=(int(num* l_avg),), dtype= torch.int16, device='cuda')
    selected_idx = torch.arange(row_num, dtype=torch.int32, device='cuda') * interval

    print("finish generating source")
    for i in range(5):
        i*= 8
        print(f'$$$({i})$$$')
        l_max = l_avg +i
        res = test(l_avg, l_max, num, selected_idx, match_recorders)
    for i in match_recorders.keys():
        print(match_recorders[i])




