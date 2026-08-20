import os
import sys

root_path = os.path.abspath(__file__)
root_path = '/'.join(root_path.split('/')[:-3])
sys.path.append(root_path)
import pandas as pd
import time
import config
import numpy as np
import torch
from src.storage.util import mask2index, index2mask
import config
from src.parser.table_parser import parse_column_data
from src.storage.metadata.tpch_metadata.table_info import table_info
from src.Reader.chunked_table_reader import chunk_read_table_from_disk
from src.storage.tensor_string import init_TCR_String

import pandas as pd

import pandas as pd
import re

# # 1. 读取文件为Series（每行作为一个字符串）
# with open('/data/coding/long-abstracts_lang=en.ttl', 'r') as f:
#     lines = f.readlines()
# series = pd.Series(lines)

# # 2. 提取引号内的文本
# pattern = r'"([^"]*)"'  # 匹配双引号内的任意字符（非贪婪模式）
# extracted_series = series.str.extract(pattern, expand=False)

# # 3. 保存为pickle文件
# extracted_series.to_pickle('long_abstracts.pkl')

# 验证保存结果（读取pickle文件）
series = pd.read_pickle('long_abstracts.pkl')

max_length = series.str.len().max()
dtype = None
if max_length < 2 ** 8:
    dtype = torch.uint8
elif max_length < 2 ** 15:
    dtype = torch.int16
else:
    dtype = torch.int32
length = torch.tensor(series.str.len(), dtype=dtype, device='cuda')
cum_length = torch.cumsum(length, dim=0)

min_length = length.min().item()
sum_length = length.sum().item()
pd.set_option("display.max_rows", None)
print('min_length :', max_length)
print('max_length :', min_length)
print('avg_length :', sum_length / series.shape[0])
print('num_row:', series.shape[0])
INT32_MAX = 2 ** 31
print(sum_length, INT32_MAX)
if sum_length >= INT32_MAX:
    bucket_num = (sum_length + INT32_MAX - 1) // INT32_MAX
    bucket_size = (sum_length + bucket_num - 1) / bucket_num
    bucket_bound = torch.tensor([int(bucket_size * i) for i in range(1, 1 + bucket_num)], dtype=torch.int64,
                                device='cuda')
    split_index = torch.bucketize(bucket_bound, cum_length, right=True).cpu().numpy()
    split_index[1:] -= split_index[:-1]
    series_list = [series[0:split_index[0]]]
    cum = split_index[0]
    for i in range(1, len(split_index)):
        series_list.append(series[cum:cum + split_index[i]])
        cum += split_index[i]
    tcr_string_list = [init_TCR_String(series, 'cuda') for series in series_list]
    print('storage occupation:', sum([tcr_string.memory_occupation() for tcr_string in tcr_string_list]))
    print('num:', series.shape[0])
    print(series.head())
    for i in range(10):
        start = time.time()
        res = [tcr_string.like(r'%database%') for tcr_string in tcr_string_list]
        res = torch.concat(res)
        end = time.time()
        print(f'------{end - start}--------')

    print(f'========={res.sum(), res.sum() / series.shape[0]}=======')
    for i in range(5):
        start = time.time()
        res = [tcr_string.like(r'%database%system%') for tcr_string in tcr_string_list]
        res = torch.concat(res)
        torch.cuda.synchronize()
        end = time.time()
        print(f'------{end - start}--------')

    print(f'========================={res.sum(), res.sum() / series.shape[0]}===============')



else:
    tcr_string = init_TCR_String(series, 'cuda')
    print('storage occupation:', tcr_string.memory_occupation())
    print('num:', series.shape[0])
    print(series.head())
    for i in range(10):
        print('-------------')
        start = time.time()
        res = tcr_string.like(r'%database%')
        torch.cuda.synchronize()
        end = time.time()
        print(end - start)

    print(f'========={res.sum(), res.sum() / series.shape[0]}=======')
    for i in range(5):
        start = time.time()
        res = tcr_string.like(r'%database%system%')
        torch.cuda.synchronize()
        end = time.time()
        print(end - start)
    print(f'========={res.sum(), res.sum() / series.shape[0]}=======')



# min_length : 1
# max_length : 255
# avg_length : 20.528602855600408
# storage occupation: 501591625
# str_num: 16904466
# pattern = 'American band'
# prefilter-0.008309125900268555, previous-349451431, after-72378,0.00020711891146898753
# check_middle-0.0002694129943847656, after-464,0.0064107878084500814
# filter_false_positive-0.0001728534698486328, after-201,0.4331896551724138
# 0.008912801742553711
# =========(tensor(201, device='cuda:0'), tensor(1.1890e-05, device='cuda:0'))=======

# pattern = 'album'
# prefilter-0.008315801620483398, previous-349451431, after-524798,0.001501776651760227
# check_middle-0.00027561187744140625, after-98457,0.18760932777945039
# filter_false_positive-0.0001804828643798828, after-78697,0.7993032491341397
# 0.008936405181884766
# =========(tensor(76035, device='cuda:0'), tensor(0.0045, device='cuda:0'))=======

#jiannan wang




# min_length : 255
# max_length : 1
# avg_length : 20.528602855600408
# num_row: 16904466
# storage occupation: 501591625

# prefilter-0.00849461555480957, previous-349451431, after-592962,0.0016968366628322665
# check_middle-0.0003905296325683594, after-854,0.001440227198370216
# filter_false_positive-0.0001678466796875, after-578,0.6768149882903981
# 0.009221076965332031
# =========(tensor(560, device='cuda:0'), tensor(3.3127e-05, device='cuda:0'))=======

# prefilter-0.008491277694702148, previous-349451431, after-592962,0.0016968366628322665
# check_middle-0.0003814697265625, after-854,0.001440227198370216
# filter_false_positive-0.0001647472381591797, after-578,0.6768149882903981
# next stage-0.0003266334533691406
# prefilter-0.00018286705017089844, previous-6453, after-24,0.003719200371920037
# check_middle-0.00023055076599121094, after-13,0.5416666666666666
# filter_false_positive-0.00015854835510253906, after-13,1.0
# 0.010159730911254883
# =========(tensor(11, device='cuda:0'), tensor(6.5072e-07, device='cuda:0'))=======



# min_length : 912
# max_length : 1
# avg_length : 311.8387331483224
# num_row: 6159995
# storage occupation: 1998664631
# num: 6159995


# prefilter-0.029098987579345703, previous-1937064681, after-5821993,0.003005574907800407
# check_middle-0.001463174819946289, after-7211,0.0012385792975017319
# filter_false_positive-0.0001823902130126953, after-7049,0.9775343225627513
# 0.030891895294189453
# =========(tensor(5702, device='cuda:0'), tensor(0.0009, device='cuda:0'))=======
# prefilter-0.0291440486907959, previous-1937064681, after-5821993,0.003005574907800407
# check_middle-0.0014688968658447266, after-7211,0.0012385792975017319
# filter_false_positive-0.0001838207244873047, after-7049,0.9775343225627513
# next stage-0.00036835670471191406
# prefilter-0.0001666545867919922, previous-1525962, after-2850,0.0018676742933310265
# check_middle-0.00023627281188964844, after-1196,0.41964912280701755
# filter_false_positive-0.0001697540283203125, after-1196,1.0
# 0.03196072578430176
# =========(tensor(746, device='cuda:0'), tensor(0.0001, device='cuda:0'))=======


# min_length : 87774
# max_length : 1
# avg_length : 413.7620895796182
# num_row: 6159995
# storage occupation: 2634298424


# database
# prefilter-0.020817041397094727, previous-1282583010, after-3987624,0.0031090572453474183
# check_middle-0.0011031627655029297, after-5324,0.0013351308949890962
# filter_false_positive-0.0002722740173339844, after-5234,0.9830954169797145
# prefilter-0.02084493637084961, previous-1283924674, after-3944693,0.003072371050951545
# check_middle-0.0010902881622314453, after-5379,0.0013636042145738591
# filter_false_positive-0.0002772808074951172, after-5288,0.9830823573154861
# ------0.044753074645996094--------
# =========(tensor(7923, device='cuda:0'), tensor(0.0013, device='cuda:0'))=======

# database research
# prefilter-0.020833253860473633, previous-1282583010, after-3987624,0.0031090572453474183
# check_middle-0.0010840892791748047, after-5324,0.0013351308949890962
# filter_false_positive-0.0002608299255371094, after-5234,0.9830954169797145
# next stage-0.0005660057067871094
# prefilter-0.00020885467529296875, previous-2329719, after-3980,0.001708360536184836
# check_middle-0.00030493736267089844, after-1453,0.3650753768844221
# filter_false_positive-0.00023889541625976562, after-1453,1.0
# prefilter-0.020830392837524414, previous-1283924674, after-3944693,0.003072371050951545
# check_middle-0.0010821819305419922, after-5379,0.0013636042145738591
# filter_false_positive-0.0002703666687011719, after-5288,0.9830823573154861
# next stage-0.0005638599395751953
# prefilter-0.00020313262939453125, previous-2405938, after-3635,0.0015108452503763605
# check_middle-0.00031948089599609375, after-1245,0.3425034387895461
# filter_false_positive-0.00022840499877929688, after-1245,1.0
# ------0.047602176666259766--------
# =========================(tensor(1278, device='cuda:0'), tensor(0.0002, device='cuda:0'))===============