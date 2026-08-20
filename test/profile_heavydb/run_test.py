import argparse
import sys

from heavyai import connect
import time
from sqls import sqls
import pynvtx

con = connect(user="admin", password="HyperInteractive", host="localhost", dbname="heavyai")
#print(sqls)
print("Connected to HeavyDB")
c = con.cursor()

def run_query(no):
        print(f'====================q-{no}====================')
        query = sqls[no-1].split(';')[0] + ';'
        print(query)
        t_list = []
        for i in range(6):
            s = time.time()
            if i == 4:
                with pynvtx.annotate("profile_single", color="blue"):
                    c.execute(query)
            else:
                c.execute(query)
            e = time.time()
            t = e - s
            t_list.append(t)
        print(t)
        sub_time = t_list[3:]
        length = len(sub_time)
        t = sum(sub_time) / length


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="profiler")
    parser.add_argument("--no", type=int, default=10, help="query no")

    args = parser.parse_args()
    query_no = args.no
    run_query(no=query_no)
    sys.stdout.flush()
#nsys profile --capture-range=cudaProfilerApi -o output_report --trace=cuda,nvtx,osrt,python  python profile_query.py
# nsys profile --trace=cuda,nvtx -o sf10-q2 python profile_query.py --no 2

# bash your_script.sh --workload heavydb