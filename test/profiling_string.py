import time

import numpy as np
import torch

from src.storage.tensor_string import init_TCR_String
from src.storage.util import index2mask


def __step_like(self, patterns, str_start, char_arr, str_length, previous_idx=None, logger = None):
    pattern = patterns.pop(0)
    init_num_cand = char_arr.numel()
    res = [init_num_cand]
    start  = time.time()
    valid_start_idx = self.__prefilter_by_checking_head_and_tail(pattern, char_arr)
    torch.cuda.synchronize()
    end = time.time()
    step1_num_cand = valid_start_idx.numel()
    print(f'prefilter-{end - start}, previous-{init_num_cand}, after-{step1_num_cand},{step1_num_cand/init_num_cand}')
    res.append((end - start,step1_num_cand,step1_num_cand/init_num_cand))

    start  = time.time()
    valid_mid_candidates = self.__get_fixed_length_substring(valid_start_idx + 1, len(pattern) - 2, char_arr)
    mid_pattern = torch.tensor(pattern[1:-1], dtype=self.dtype, device=self.device)
    mask = valid_mid_candidates == mid_pattern
    mask = torch.all(mask, dim=1)
    valid_start_idx = valid_start_idx[mask]
    torch.cuda.synchronize()
    end = time.time()
    step2_num_cand = valid_start_idx.numel()
    print(f'check_middle-{end - start}, after-{step2_num_cand},{step2_num_cand/step1_num_cand}')
    res.append((end - start, step1_num_cand, step1_num_cand / init_num_cand))

    start  = time.time()
    index, host_idx, raw_string_ends = self.__filter_false_positive(valid_start_idx, str_start, str_length, pattern)
    torch.cuda.synchronize()
    end = time.time()
    step3_num_cand = index.numel()
    print(f'filter_false_positive-{end - start}, after-{step3_num_cand},{step3_num_cand/step2_num_cand}')

    if previous_idx is not None:
        host_idx = previous_idx[host_idx]
    if len(patterns) == 0:
        return index2mask(host_idx, mask_length=self.str_num)
    else:
        start  = time.time()
        next_start = valid_start_idx[index] + len(pattern)
        next_end = raw_string_ends[index]
        # get next_length
        next_length = next_end - next_start
        # get next char
        next_str_start, next_char_arr = self.__extract_substrings(next_start, next_length, char_arr)
        torch.cuda.synchronize()
        end = time.time()
        print(f'next stage-{end - start}')
        return self.__step_like(patterns, next_str_start, next_char_arr, next_length, host_idx)


def like(self, pattern) -> 'VarChar_String':
    total_length, str_tensors = self.__split_parse_pattern(pattern)
    res_mask = self.__step_like(str_tensors, self.str_start, self.char_arr, self.str_length)
    # res_mask = self.chunk_like(str_tensors, self.str_start, self.char_arr, self.str_length)
    return res_mask


from src.parser.table_parser import parse_column_data
from src.storage.metadata.tpch_metadata.table_info import table_info
from src.Reader.chunked_table_reader import chunk_read_table_from_disk

table_name, column_names, column_types, nullable = parse_column_data(table_info['orders'])
tensor_table = chunk_read_table_from_disk('/tpch-dbgen-master/sf1/', 'orders', 'tbl', column_names, column_types,
                                          device='cuda')
o_comment = tensor_table.get_column_by_id('O_COMMENT')
for i in range(1):
    start = time.time()
    # mask = str_col == 'LARGE BRUSHED BRASS'
    np_mask = o_comment.pd_series.str.contains('.*special.*deposit.*')
    end = time.time()
    print(end - start)
print(np.sum(np_mask))
tensor_str = o_comment.data
# %special%deposit%
for i in range(5):
    start = time.time()
    mask = tensor_str.like('%special%deposit%')
    torch.cuda.synchronize()
    end = time.time()
    print(end - start)
print(torch.sum(mask))
print('=================================')
# pd_string = pd.Series(['aspecial','adspecsacc'])
pd_series = o_comment.pd_series
TQP_str = init_TCR_String(pd_series, device='cuda', mode='TQP')
for i in range(5):
    start = time.time()
    mask = TQP_str.like('%special%deposit%')
    torch.cuda.synchronize()
    end = time.time()
    print(end - start)
print(torch.sum(mask))

# 0.00649571418762207
# prefilter-0.002266407012939453, previous-72770808, after-664673,0.009133786174258227
# check_middle-0.0006506443023681641, after-143820,0.21637707564471553
# filter_false_positive-0.00045108795166015625, after-143303,0.99640522875817
# next stage-0.0013494491577148438
# prefilter-0.0002732276916503906, previous-3469773, after-19575,0.005641579434735356
# check_middle-0.000698089599609375, after-17633,0.9007918263090677
# filter_false_positive-0.00041604042053222656, after-17633,1.0
#107.279ms, 4.675ms


# prefilter-0.0021157264709472656, previous-72770808, after-664673,0.009133786174258227
# check_middle-0.00045490264892578125, after-143820,0.21637707564471553
# filter_false_positive-0.00028395652770996094, after-143303,0.99640522875817
# 70.579ms, 2.845ms

# step-0.003902435302734375
# step-0.0009794235229492188

# 0.0265200138092041
# check_middle-0.02315998077392578, after-150286,1.0
# filter_false_positive-0.0003161430358886719, after-143303,0.9535352594386702
# next stage-0.0010669231414794922
# check_middle-0.001203298568725586, after-18261,1.0
# filter_false_positive-0.00032329559326171875, after-17633,0.9656097694540277

# check_middle-0.0293428897857666, after-143820,1.0
# filter_false_positive-0.00033283233642578125, after-143303,0.99640522875817
# 0.029911041259765625
# tensor(138881, device='cuda:0')


# total = 16904466

# -------------
# prefilter-0.034276723861694336, previous-2119694335, after-84821,4.0015675184601556e-05
# check_middle-0.00024437904357910156, after-464,0.005470343429103641
# filter_false_positive-0.0001850128173828125, after-421,0.9073275862068966
# 0.034853458404541016
# =========(tensor(421, device='cuda:0'), tensor(2.4905e-05, device='cuda:0'))=======
#
# prefilter-0.034284353256225586, previous-2119694335, after-839608,0.0003960986195681841
# check_middle-0.00030231475830078125, after-197176,0.23484292669912626
# filter_false_positive-0.00017523765563964844, after-190796,0.967643120866637
# 0.03490161895751953
# =========(tensor(141766, device='cuda:0'), tensor(0.0084, device='cuda:0'))=======