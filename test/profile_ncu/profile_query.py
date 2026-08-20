# test_argparse.py
import argparse
import time
import torch
import pickle
import os
import sys
root_path = os.path.abspath(__file__)
root_path = '/'.join(root_path.split('/')[:-3])
sys.path.append(root_path)
import config
from my_debug import check
import my_debug
from  config import mode
import pandas as pd
from Components.DB_context import DB_Context
from Components.Table import Table
from Components.Table_reader.parse_table import load_from_query,init_cache
import multiprocessing as mp

from parallel.Components.Morsel import Parallel_DB_Context
from multiprocessing.dummy import Pool

from sqls import sqls
from query1 import query1
from query2 import query2
from query3 import query3
from query4 import query4
from query5 import query5
from query6 import query6
from query7 import query7
from query8 import query8
from query9 import query9
from query10 import query10
from query11 import query11
from query12 import query12
from query13 import query13
from query14 import query14
from query15 import query15
from query16 import query16
from query17 import query17
from query18 import query18
from query19 import query19
from query20 import query20
from query21 import query21
from query22 import query22

queries = [
query1  ,
query2  ,
query3  ,
query4  ,
query5  ,
query6  ,
query7  ,
query8  ,
query9  ,
query10 ,
query11 ,
query12 ,
query13 ,
query14 ,
query15 ,
query16 ,
query17 ,
query18 ,
query19 ,
query20 ,
query21 ,
query22
]


    
def test_query(query_no, path,format,mode,device,test_round,n_part = 1,read_device = 'cpu'):
        print(f'%%%%%%%%%%%%%%%%%%%===sql{query_no}===%%%%%%%%%%%%%%%%%%%')
        tables, table_names = load_from_query(read_device, sqls[query_no-1], path,format)
        context = DB_Context(tables, table_names, device)
        res_times = []
        with torch.autograd.profiler.emit_nvtx():
            for i in range(test_round):
                tmp = context.clone()
                if i == 4:
                    with torch.cuda.nvtx.range("profile_single", color="purple"):
                        compute_cost,res = queries[query_no-1](tmp)
                else:
                    compute_cost,res = queries[query_no-1](tmp)
                res_times.append(compute_cost)
        print(f'&&&&&&&&&&&&&&&&&&&===result of sql{query_no}===&&&&&&&&&&&&&&&&&&&')
        res_string = "min:{}, max:{}, avg-last5:{},".format(min(res_times),max(res_times),sum(res_times[-5:])/5)
        print(res_string)
        print('----------------------------------------------')
        if isinstance(res,Table):
            print(res.get_DataFrame())
        else:
            print(res)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="profiler")
    parser.add_argument("--no", type=int, default=10, help="query no")

    args = parser.parse_args()
    query_no = args.no
    test_query(query_no, config.path, config.format, mode='single', test_round=config.test_round,
                                n_part=config.n_part, device=config.master_device,read_device=config.read_device)
    sys.stdout.flush()
#nsys profile --capture-range=cudaProfilerApi -o output_report --trace=cuda,nvtx,osrt,python  python profile_query.py
# nsys profile --trace=cuda,nvtx -o sf10-q2 python profile_query.py --no 2






