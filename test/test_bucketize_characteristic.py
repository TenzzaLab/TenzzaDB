import torch
import time
if __name__ == '__main__':
    ratio = 1
    num_s = int(1e7)
    num_r = int(num_s / ratio)
    basic_time = []
    sorted_time = []
    sort_plus_sorted_time = []
    ratio_list = []
    while num_r >100:
        ratio_list.append(ratio)
        print(f'===============ratio-{ratio}=======================')
        left_data = torch.randint(low = 0, high=num_s, size=(num_r,), device='cuda')
        right_data = torch.randint(low = 0, high=num_s, size=(int(num_s),), device='cuda')
        left_data,_ = torch.sort(left_data)
        torch.cuda.synchronize()
        recorder = []
        # basic
        for i in range(5):
            start = time.time()
            res = torch.bucketize(right_data,left_data)
            torch.cuda.synchronize()
            end = time.time()
            # print(end-start)
            recorder.append(end - start)
        mean_time_last3 = sum(recorder[-3:]) / 3
        print(f'normal-{mean_time_last3}')
        basic_time.append(mean_time_last3)
        # sort
        recorder = []
        right_data,_ = torch.sort(right_data)
        torch.cuda.synchronize()
        for i in range(5):
            start = time.time()
            res = torch.bucketize(right_data,left_data)
            torch.cuda.synchronize()
            end = time.time()
            # print(end-start)
            recorder.append(end - start)
        mean_time_last3 = sum(recorder[-3:]) / 3
        sorted_time.append(mean_time_last3)
        # sort+sorted
        recorder = []
        torch.cuda.synchronize()
        for i in range(5):
            start = time.time()
            right_data_temp, _ = torch.sort(right_data)
            res = torch.bucketize(right_data_temp, left_data)
            torch.cuda.synchronize()
            end = time.time()
            # print(end-start)
            recorder.append(end - start)
        mean_time_last3 = sum(recorder[-3:]) / 3
        sort_plus_sorted_time.append(mean_time_last3)
        #update
        ratio *=10
        num_r = int(num_s / ratio)
    print(ratio_list)
    print(basic_time)
    print(sorted_time)
    print(sort_plus_sorted_time)