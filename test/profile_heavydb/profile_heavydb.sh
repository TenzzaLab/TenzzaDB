#!/bin/bash

# 配置参数
HEAVYDB_PATH="./heavydb"
HEAVYSQL_PATH="./heavysql"
CONFIG_FILE="/var/lib/heavyai/heavy.conf"
PASSWORD="HyperInteractive"
MAX_WAIT=5  # 等待时间（秒）
BASE_RESULT_DIR="sql_results"  # 结果文件统一目录

# 创建结果目录（避免文件散落）
mkdir -p $BASE_RESULT_DIR

# 22条SQL语句列表（带显式ID，与数组索引对应）
# 格式：sqls[ID]=SQL语句（ID从1开始）
declare -A sqls=(
    [1]="select l_returnflag, l_linestatus, sum(l_quantity) as sum_qty, sum(l_extendedprice) as sum_base_price, sum(l_extendedprice*(1-l_discount)) as sum_base_price, sum(l_extendedprice*(1-l_discount)*(1+l_tax)) as sum_charge, avg(l_quantity) as avg_qty, avg(l_extendedprice) as avg_price, avg(l_discount) as avg_disc, count(*) as count_order from lineitem where L_SHIPDATE<='1998-09-21' group by l_returnflag, l_linestatus order by l_returnflag, l_linestatus;"
    [2]="select s_acctbal, s_name, n_name, p_partkey, p_mfgr, s_address, s_phone, s_comment from part, supplier, partsupp, nation, region where p_partkey = ps_partkey and s_suppkey = ps_suppkey and p_size = 15 and p_type like '%BRASS' and s_nationkey = n_nationkey and n_regionkey = r_regionkey and r_name = 'ASIA' and ps_supplycost > (select min(ps_supplycost) from partsupp, supplier, nation, region where p_partkey = ps_partkey and s_suppkey = ps_suppkey and s_nationkey = n_nationkey and n_regionkey = r_regionkey and r_name = 'ASIA') order by s_acctbal desc, n_name, s_name, p_partkey;"
    [3]="select l_orderkey, sum(l_extendedprice*(1-l_discount)) as revenue, o_orderdate, o_shippriority from customer, orders, lineitem where c_mktsegment = 'AUTOMOBILE' and c_custkey = o_custkey and l_orderkey = o_orderkey and o_orderdate < '1995-03-07' and l_shipdate > '1995-03-08' group by l_orderkey, o_orderdate, o_shippriority order by revenue desc, o_orderdate;"
    [4]="select o_orderpriority, count(*) as order_count from orders where o_orderdate >= '1993-10-01' and o_orderdate < '1994-02-01' and exists (select * from lineitem where l_orderkey = o_orderkey and l_commitdate < l_receiptdate) group by o_orderpriority order by o_orderpriority;"
    [5]="select n_name, sum(l_extendedprice * (1 - l_discount)) as revenue from customer,orders,lineitem,supplier,nation,region where c_custkey = o_custkey and l_orderkey = o_orderkey and l_suppkey = s_suppkey and c_nationkey = s_nationkey and s_nationkey = n_nationkey and n_regionkey = r_regionkey and r_name = 'ASIA' and o_orderdate >= '1994-01-01' and o_orderdate < '1995-01-01' group by n_name order by revenue desc;"
    [6]="select sum(l_extendedprice*l_discount) as revenue from lineitem where l_shipdate >= '1995-01-01' and l_shipdate <'1996-01-01' and l_discount between 0.05 and 0.07 and l_quantity < 24.67;"
    [7]="select supp_nation, cust_nation, l_year, sum(volume) as revenue from (select n1.n_name as supp_nation, n2.n_name as cust_nation, extract(year from l_shipdate) as l_year, l_extendedprice * (1 - l_discount) as volume from supplier,lineitem,orders,customer,nation n1,nation n2 where s_suppkey = l_suppkey and o_orderkey = l_orderkey and c_custkey = o_custkey and s_nationkey = n1.n_nationkey and c_nationkey = n2.n_nationkey and ((n1.n_name = 'FRANCE' and n2.n_name = 'UNITED STATES') or (n1.n_name = 'UNITED STATES' and n2.n_name = 'FRANCE')) and l_shipdate between date '1995-01-01' and date '1996-12-31') as shipping group by supp_nation, cust_nation, l_year order by supp_nation, cust_nation, l_year;"
    [8]="select o_year, sum(case when nation = 'CHINA' then volume else 0 end) / sum(volume) as mkt_share from (select extract(year from o_orderdate) as o_year, l_extendedprice * (1-l_discount) as volume, n2.n_name as nation from part,supplier,lineitem,orders,customer,nation n1,nation n2,region where p_partkey = l_partkey and s_suppkey = l_suppkey and l_orderkey = o_orderkey and o_custkey = c_custkey and c_nationkey = n1.n_nationkey and n1.n_regionkey = r_regionkey and r_name = 'EUROPE' and s_nationkey = n2.n_nationkey and o_orderdate between date '1995-01-01' and date '1996-12-31' and p_type = 'PROMO BURNISHED COPPER') as all_nations group by o_year order by o_year;"
    [9]="select nation, o_year, sum(amount) as sum_profit from (select n_name as nation, extract(year from o_orderdate) as o_year, l_extendedprice * (1 - l_discount) - ps_supplycost * l_quantity as amount from part,supplier,lineitem,partsupp,orders,nation where s_suppkey = l_suppkey and ps_suppkey = l_suppkey and ps_partkey = l_partkey and p_partkey = l_partkey and o_orderkey = l_orderkey and s_nationkey = n_nationkey and p_name like '%yellow%') as profit group by nation,o_year order by nation,o_year desc;"
    [10]="select c_custkey, c_name, sum(l_extendedprice * (1 - l_discount)) as revenue, c_acctbal, n_name, c_address, c_phone, c_comment from customer, orders, lineitem, nation where c_custkey = o_custkey and l_orderkey = o_orderkey and o_orderdate >= date '1993-4-1' and o_orderdate < date '1993-7-1' and l_returnflag = 'R' and c_nationkey = n_nationkey group by c_custkey, c_name, c_acctbal, c_phone, n_name, c_address, c_comment order by revenue desc;"
    [11]="select ps_partkey, sum(ps_supplycost * ps_availqty) as value from partsupp, supplier, nation where ps_suppkey = s_suppkey and s_nationkey = n_nationkey and n_name = 'UNITED KINGDOM' group by ps_partkey having sum(ps_supplycost * ps_availqty) > ( select sum(ps_supplycost * ps_availqty) * 0.0001 from partsupp, supplier, nation where ps_suppkey = s_suppkey and s_nationkey = n_nationkey and n_name = 'UNITED KINGDOM' ) order by value desc;"
    [12]="select l_shipmode, sum(case when o_orderpriority ='1-URGENT' or o_orderpriority ='2-HIGH' then 1 else 0 end) as high_line_count, sum(case when o_orderpriority <> '1-URGENT' and o_orderpriority <> '2-HIGH' then 1 else 0 end) as low_line_count from orders,lineitem where o_orderkey = l_orderkey and l_shipmode in ('MAIL', 'RAIL') and l_commitdate < l_receiptdate and l_shipdate < l_commitdate and l_receiptdate >= date '1995-01-01' and l_receiptdate < date '1996-01-01' group by l_shipmode order by l_shipmode;"
    [13]="select c_count, count(*) as custdist from (select c_custkey, count(o_orderkey) from customer,orders where c_custkey = o_custkey and o_comment not like '%special%deposits%' group by c_custkey)as c_orders (c_custkey, c_count) group by c_count order by custdist desc, c_count desc;"
    [14]="select 100.00 * sum(case when p_type like 'PROMO%' then l_extendedprice*(1-l_discount) else 0 end) / sum(l_extendedprice * (1 - l_discount)) as promo_revenue from lineitem, part where l_partkey = p_partkey and l_shipdate >= date '1995-01-01' and l_shipdate < date '1995-02-01';"
    [15]="WITH revenue (supplier_no, total_revenue) as ( SELECT l_suppkey, SUM(l_extendedprice * (1-l_discount)) FROM lineitem WHERE l_shipdate >= date '1993-04-01' and l_shipdate < date '1993-07-01' GROUP BY l_suppkey ) SELECT s_suppkey,s_name,s_address,s_phone,total_revenue FROM supplier,revenue WHERE s_suppkey = supplier_no AND total_revenue = ( SELECT MAX(total_revenue) FROM revenue ) ORDER BY s_suppkey;"
    [16]="select p_brand, p_type, p_size, count(distinct ps_suppkey) as supplier_cnt from partsupp,part where p_partkey = ps_partkey and p_brand <> 'Brand#32' and p_type not like 'LARGE BRUSHED BRASS%' and p_size in (1,4,8,13,37,45,35) and ps_suppkey not in ( select s_suppkey from supplier where s_comment like '%Customer%Complaints%' ) group by p_brand,p_type,p_size order by supplier_cnt desc,p_brand,p_type,p_size;"
    [17]="select sum(l_extendedprice) / 7.0 as avg_yearly from lineitem, part where p_partkey = l_partkey and p_brand = 'Brand#13' and p_container = 'LG CASE' and l_quantity < ( select 0.2 * avg(l_quantity) from lineitem where l_partkey = p_partkey );"
    [18]="select c_name, c_custkey, o_orderkey, o_orderdate, o_totalprice, sum(l_quantity) from customer, orders, lineitem where o_orderkey in ( select l_orderkey from lineitem group by l_orderkey having sum(l_quantity) > 313 ) and c_custkey = o_custkey and o_orderkey = l_orderkey group by c_name, c_custkey, o_orderkey, o_orderdate, o_totalprice order by o_totalprice desc, o_orderdate;"
    [19]="select sum(l_extendedprice * (1 - l_discount) ) as revenue from lineitem, part where ( p_partkey = l_partkey and p_brand = 'Brand#11' and p_container in ( 'SM CASE', 'SM BOX', 'SM PACK', 'SM PKG') and l_quantity >= 7 and l_quantity <= 7 + 10 and p_size between 1 and 5 and l_shipmode in ('AIR', 'AIR REG') and l_shipinstruct = 'DELIVER IN PERSON' ) or ( p_partkey = l_partkey and p_brand = 'Brand#22' and p_container in ('MED BAG', 'MED BOX', 'MED PKG', 'MED PACK') and l_quantity >= 11 and l_quantity <= 21 and p_size between 1 and 10 and l_shipmode in ('AIR', 'AIR REG') and l_shipinstruct = 'DELIVER IN PERSON' ) or ( p_partkey = l_partkey and p_brand = 'Brand#33' and p_container in ( 'LG CASE', 'LG BOX', 'LG PACK', 'LG PKG') and l_quantity >= 23 and l_quantity <= 23 + 10 and p_size between 1 and 15 and l_shipmode in ('AIR', 'AIR REG') and l_shipinstruct = 'DELIVER IN PERSON' );"
    [20]="select s_name, s_address from supplier, nation where s_suppkey in ( select ps_suppkey from partsupp where ps_partkey in ( select p_partkey from part where p_name like 'orange%' ) and ps_availqty > ( select 0.5 * sum(l_quantity) from lineitem where l_partkey = ps_partkey and l_suppkey = ps_suppkey and l_shipdate >= '1995-01-01' and l_shipdate < '1996-01-01' ) ) and s_nationkey = n_nationkey and n_name = 'FRANCE' order by s_name;"
    [21]="select s_name, count(*) as numwait from supplier, lineitem l1, orders, nation where s_suppkey = l1.l_suppkey and o_orderkey = l1.l_orderkey and o_orderstatus = 'F' and l1.l_receiptdate > l1.l_commitdate and exists ( select * from lineitem l2 where l2.l_orderkey = l1.l_orderkey and l2.l_suppkey <> l1.l_suppkey ) and not exists ( select * from lineitem l3 where l3.l_orderkey = l1.l_orderkey and l3.l_suppkey <> l1.l_suppkey and l3.l_receiptdate > l3.l_commitdate ) and s_nationkey = n_nationkey and n_name = 'FRANCE' group by s_name order by numwait desc,s_name;"
    [22]="select cntrycode, count(*) as numcust, sum(c_acctbal) as totacctbal from ( select substring(c_phone ,1, 2) as cntrycode, c_acctbal from customer where substring(c_phone ,1, 2) in ('11','12','13','14','15','16','17') and c_acctbal > ( select avg(c_acctbal) from customer where c_acctbal > 0.00 and substr(c_phone ,1, 2) in('11','12','13','14','15','16','17') ) and not exists ( select * from orders where o_custkey = c_custkey ) ) as custsale group by cntrycode order by cntrycode;"
)

# 验证SQL数量是否正确
TOTAL_SQLS=22
if [ ${#sqls[@]} -ne $TOTAL_SQLS ]; then
    echo "错误：SQL数量不匹配，预期 $TOTAL_SQLS 条，实际 ${#sqls[@]} 条"
    exit 1
fi

# 激进清理函数
force_cleanup() {
    local attempts=3
    local delay=2
    for ((i=1; i<=$attempts; i++)); do
        echo "第 $i 次清理进程..."
        pkill -9 -f "heavydb|heavysql|ncu" 2>/dev/null
        if pgrep -f "heavydb|heavysql|ncu" >/dev/null; then
            echo "残留进程存在，等待重试..."
            sleep $delay
        else
            echo "进程清理完成"
            return 0
        fi
    done
    echo "警告：可能存在未清理的进程"
    return 1
}

# 执行单个SQL查询（严格绑定ID）
execute_sql() {
    local sql_id=$1
    local sql="${sqls[$sql_id]}"  # 直接通过ID获取SQL，避免索引混乱
    
    # 验证SQL是否存在
    if [ -z "$sql" ]; then
        echo "错误：ID为 $sql_id 的SQL语句不存在"
        return 1
    fi
    
    echo "====================================="
    echo "开始执行 SQL ID: $sql_id"
    echo "SQL内容: $sql"
    
    # 结果文件路径（绑定ID，避免覆盖）
    local ncu_result="${BASE_RESULT_DIR}/result_${sql_id}"
    local csv_result="${BASE_RESULT_DIR}/test-sf1-${sql_id}.csv"
    
    # 启动heavydb（带ncu配置）
    ncu --set roofline \
        --section SchedulerStats \
        --section LaunchStats \
        --section Occupancy \
        --metrics "regex:sm__sass_thread_inst_executed_.*,regex:dram__bytes.*,regex:lts__t_bytes,regex:l1tex__t_bytes.*,regex:smsp__warps_issue_stalled_.*,smsp__warps_active" \
        -o "$ncu_result" \
        $HEAVYDB_PATH --config $CONFIG_FILE &
    HEAVYDB_PID=$!
    
    # 等待启动
    sleep $MAX_WAIT
    if ! ps -p $HEAVYDB_PID >/dev/null; then
        echo "SQL ID: $sql_id 执行失败：heavydb启动失败"
        force_cleanup
        return 1
    fi
    
    # 执行SQL
    local exit_code=0
    for ((query_run=1; query_run<=5; query_run++)); do
        echo "执行SQL查询（第 $query_run/5 次）..."
        echo "$sql" | $HEAVYSQL_PATH -p $PASSWORD
        exit_code=$?  # 记录最后一次执行结果
        if [ $exit_code -ne 0 ]; then
            echo "第 $query_run 次查询执行失败（返回码：$exit_code）"
        fi
        sleep 1  # 两次查询之间的间隔
    done
    
    # 强制清理
    force_cleanup
    
    # 导出ncu结果为CSV格式
    echo "导出结果为CSV格式..."
    if [ -f "${ncu_result}.ncu-rep" ]; then
        ncu -i "${ncu_result}.ncu-rep" --csv --page raw --log-file "$csv_result"
        echo "CSV结果已保存至 $csv_result"
    else
        echo "警告：未找到 ${ncu_result}.ncu-rep 文件，无法导出CSV"
    fi
    
    if [ $exit_code -eq 0 ]; then
        echo "SQL ID: $sql_id 执行成功"
    else
        echo "SQL ID: $sql_id 执行失败（返回码：$exit_code）"
    fi
    echo "====================================="
    echo
}

# 按顺序执行所有SQL（从1到22，强制顺序）
echo "开始执行所有 $TOTAL_SQLS 条SQL语句..."
for ((sql_id=1; sql_id<=$TOTAL_SQLS; sql_id++)); do
    execute_sql $sql_id
    # 每次执行间隔
    sleep 2
done

echo "所有SQL执行完毕，结果保存在 $BASE_RESULT_DIR 目录"
exit 0