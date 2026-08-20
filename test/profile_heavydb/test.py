import os
import time
import glob
import psutil
import signal
import argparse
import subprocess as subp

def wait_server():
    print("Wait for server to start ...")
    while True:
        client_p = subp.Popen(
            [
                "./heavydb/heavydb_src/build/bin/heavysql",
                "-p",
                "HyperInteractive",
            ],
            stdout=subp.PIPE,
            stdin=subp.PIPE,
            stderr=subp.STDOUT,
        )
        client_p.communicate()
        retcode = client_p.returncode
        client_p.kill()
        if retcode == 0:
            break

def execute_sql(sql):
    print(f"Execute {sql}")

    client_p = subp.Popen(
        [
            "./heavydb/heavydb_src/build/bin/heavysql",
            "-p",
            "HyperInteractive",
        ],
        stdout=subp.PIPE,
        stdin=subp.PIPE,
        stderr=subp.STDOUT,
    )

    sql = "\\timing\n" + sql
    out, _ = client_p.communicate(bytes(sql, encoding="utf-8"))

    print(out.decode("utf-8").split("\n")[-3])

    client_p.wait()

    # LOGGER.debug(out.decode("utf-8").split("\n")[-10])


def kill_heavydb_process():
    print("Kill heavydb server")
    for proc in psutil.process_iter(["pid", "name"]):
        if proc.info["name"] == "heavydb":
            pid = proc.info["pid"]
            os.kill(pid, signal.SIGTERM)
            break

def test(sql):
    server_p = subp.Popen(
        [
            "./utility/ncu_profiler.py",
            "--bin='./heavydb/heavydb_src/build/bin/heavydb --config ./heavydb/heavydb.conf'",
        ],
        stdout=subp.PIPE,
        stdin=subp.PIPE,
        stderr=subp.STDOUT,
        env=os.environ.copy(),
    )

    execute_sql(sql)
    # kill the heavydb process with grace period
    time.sleep(10)
    kill_heavydb_process()

    out, _ = server_p.communicate()
    print(out.decode("utf-8"))


test('''select
      l_returnflag,
      l_linestatus,
      sum(l_quantity) as sum_qty,
      sum(l_extendedprice) as sum_base_price, 
      sum(l_extendedprice*(1-l_discount)) as sum_base_price, 
      sum(l_extendedprice*(1-l_discount)*(1+l_tax)) as sum_charge, 
      avg(l_quantity) as avg_qty,
      avg(l_extendedprice) as avg_price,
      avg(l_discount) as avg_disc,
      count(*) as count_order
    from
    	lineitem
    where
    	L_SHIPDATE<='1998-09-21'
    group by 
    	l_returnflag, l_linestatus 
    order by
    	l_returnflag, l_linestatus;''')