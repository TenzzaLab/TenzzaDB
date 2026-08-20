import os
import sys
import torch

root_path = os.path.abspath(__file__)
root_path = '/'.join(root_path.split('/')[:-2])
sys.path.append(root_path)


import time


import torch

from src.storage.tensor_string import init_TCR_String
import pandas as pd
import cudf


def compute_cudf(series, wordset, labels):
    gdf = cudf.from_pandas(series)
    print('cudf_occupation:', gdf.memory_usage(deep=True))
    final_res = []
    for words, length, label in zip(wordset, lenhgth_list, labels):
        print(f'======================{label}=================')
        # 执行字符串匹配
        length_res = []
        for pattern in words:
            print(pattern)
            time_list = []
            for i in range(5):
                start = time.time()
                matches = gdf.str.contains(pattern)
                end = time.time()
                time_list.append(end - start)
            avg_time = sum(time_list[-3:]) / 3
            print(f'matched-{matches.sum()}')
            print(f'final-{avg_time}')
            length_res.append(avg_time)
        print(sum(length_res) / 5)
        final_res.append(sum(length_res) / 5)
    return final_res


def profile_string(series, wordset, labels, mode='TQEx'):
    if mode == 'TQEx':
        tcr_string = init_TCR_String(series, 'cuda')
    elif mode == 'TQP':
        tcr_string = init_TCR_String(series, 'cuda', mode='TQP')
    if isinstance(tcr_string, list):
        print('storage occupation:', sum([tcr_string.memory_occupation() for tcr_string in tcr_string_list]))
    else:
        print('storage occupation:', tcr_string.memory_occupation())
    final_res = []
    for patterns, length, label in zip(wordset, lenhgth_list, labels):
        print(f'======================{label}=================')
        length_res = []
        for pattern in patterns:
            pattern = f'%{pattern}%'
            print(pattern)
            time_list = []
            for i in range(5):
                start = time.time()
                if isinstance(tcr_string, list):
                    res = [i.like(pattern) for i in tcr_string]
                    res = torch.concat(res)
                else:
                    res = tcr_string.like(pattern)
                torch.cuda.synchronize()
                end = time.time()
                time_list.append(end - start)
                avg_time = sum(time_list[-3:]) / 3
            print(f'matched-{res.sum()}')
            print(f'final-{avg_time}')
            length_res.append(avg_time)
        print(sum(length_res) / 5)
        final_res.append(sum(length_res) / 5)
    return final_res


# word2 = ['DC', 'CF', 'EL', '21', 'MW']
# word4 = ['data', 'find', '34th', 'Edge', 'tend']
# word8 = ['database','language', 'singular', 'probably', 'strength']
# word16 = ['unconstitutional', 'NovemberDecember', 'MalayoPolynesian', 'Chagodoshchensky', 'electromagnetics']
# wordset = [word2, word4, word8, word16]
# p1_list = [
#     r"%university%world%",
#     r"%family%love%",
#     r"%born%country%",
#     r"%play%team%",
#     r"%film%season%"
# ]
# p2_list = [
#     "university.*world",
#     "family.*love",
#     "born.*country",
#     "play.*team",
#     "film.*season"
# ]

# word4 = ['data', 'find', '34th', 'Edge', 'tend']
# word8 = ['database','language', 'singular', 'probably', 'strength']
# word16 = ['unconstitutional', 'NovemberDecember', 'MalayoPolynesian', 'Chagodoshchensky', 'electromagnetics']
# wordset = [word2, word4, word8, word16]

word4 = ['Town', '1959', 'road', 'Kong', 'last']
word6 = ['period', 'Julian', 'annual', 'titled', 'square']
word8 = ['parishes', 'Chairman', 'Austrian', 'Berkeley', 'Illinois']
word10 = ['Expedition', 'recordings', 'autonomous', 'frequently', 'goalkeeper']
wordset = [word4, word6, word8, word10]


print('start load data')
series = pd.read_pickle('labels.pkl')
lenhgth_list = [ 4,6, 8, 10]
print('data loaded')
print('================CUDF=============')
res1 = compute_cudf(series, wordset, lenhgth_list)
print(res1)
print('================TQEX=============')
res2 = profile_string(series, wordset, lenhgth_list,'TQEx')
print(res2)
print('================TQP=============')
res3 = profile_string(series,wordset,lenhgth_list, 'TQP')
print(res3)

print(res1, res2, res3)








