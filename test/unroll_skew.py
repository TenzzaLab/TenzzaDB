import torch
import torch.profiler
import time

device = 'cuda'
s_num = int(1e7)
l_avg = 15
interval = 4
buffer  =1000
ID_s = torch.randint(low = 1, high=10,size=(int(s_num* l_avg+buffer),), dtype= torch.int16, device='cuda')
print("finish generating source")
r_num = int(s_num / interval)
ID_r = torch.arange(r_num, device = device)
start_r = ID_r * interval

def generate_len_r(l_max,l_avg,r_num):
    generated_length = torch.full((r_num,), fill_value=l_avg,device='cuda')
    i = l_max-l_avg
    vary_length_flag = i>0
    rand_num = int(r_num / 2)
    prefix = 0
    if vary_length_flag:
        while i > 0:
            if i < l_avg:
                present_high = i+1
            else:
                present_high = l_avg
            while True:
                tmp = torch.randint(low=0, high= present_high, size=(rand_num,),device='cuda')
                gen_max = torch.max(tmp)
                if  gen_max == (present_high-1) :
                    break
            generated_length[prefix:prefix+rand_num]-=tmp
            generated_length[prefix+rand_num:]+=tmp
            # update
            prefix += rand_num
            if rand_num %2 !=0:
                prefix+=1
                rand_num -=1
            rand_num = int(rand_num/2)
            i -= (present_high-1)
            print('rand')

    permute_idx = torch.randperm(r_num, device='cuda')
    generated_length = generated_length[permute_idx]
    return generated_length

def test(l_max,l_avg,r_num, ID_r, ID_s, start_r, test_functions,global_recorder):
    print(f'=====================l_max-{l_max}================')
    len_r = generate_len_r(l_max,l_avg,r_num)
    torch.cuda.synchronize()
    for key, test_func in test_functions.items():
        recorder = []
        for i in range(10):
            start = time.time()
            res1, res2 = test_func(ID_r, ID_s, start_r, len_r, l_max)
            torch.cuda.synchronize()
            end = time.time()
            # print(end-start)
            recorder.append(end-start)
        print(res1.shape, res2.shape)
        mean_time_last3 = sum(recorder[-3:])/3
        print(f'{key}-{mean_time_last3}')
        global_recorder[key].append(mean_time_last3)
    return global_recorder


def naive(ID_r, ID_s, start_r, len_r, l_max):
    idx_r = start_r
    c_s, c_r = [],[]
    for i in range(l_max):
        c_s.append(ID_r)
        temp_s = ID_s[idx_r]
        c_r.append(temp_s)
        mask = len_r > (i+1)
        ID_r = ID_r[mask]
        len_r = len_r[mask]
        idx_r = idx_r[mask]
        idx_r+=1
    return torch.cat(c_r), torch.cat(c_s)


def optimize(ID_r, ID_s, start_r, len_r, l_max):
    increment = torch.arange(l_max, dtype =start_r.dtype, device = ID_r.device)
    idx_r = start_r.view(-1,1) + increment
    mask = len_r.view(-1,1) > increment
    idx_r = idx_r.view(-1)[mask.view(-1)]
    return torch.repeat_interleave(ID_r, len_r), ID_s[idx_r]

def skew_opt(ID_r, ID_s, start_r, len_r, l_max):
    prefix_i = torch.cumsum(len_r, dim=0)
    idx_r = torch.arange(prefix_i[-1] ,device='cuda')
    c_r = torch.repeat_interleave(ID_r, len_r)
    idx_r -= (prefix_i-len_r)[c_r]
    idx_r += start_r[c_r]
    return c_r, ID_s[idx_r]

test_functions = {
    'naive': naive,
    'optimize':optimize,
    'skew_opt': skew_opt,
}

if __name__ == '__main__':
    global_recorder = {
        'naive': [],
        'optimize': [],
        'skew_opt': [],
    }
    l_max_list = []
    for i in range(10):
        l_max = l_avg + i * 5
        l_max_list.append(l_max)
        test(l_max,l_avg,r_num,ID_r,ID_s,start_r,test_functions,global_recorder)
    print(("l_max_list",l_max_list))
    for i in global_recorder.items():
        print(i)