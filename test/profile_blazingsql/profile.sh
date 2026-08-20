#!/bin/bash

# 定义要测试的参数范围
start=1
end=22

# 循环执行测试
for i in $(seq $start $end); do
    echo "开始测试 ${i}/${end}..."
    
    # Step 1: 使用Nsight Compute收集性能数据
    echo "执行性能数据收集..."
    ncu --nvtx --nvtx-include "profile_single/" \
        --set roofline \
        --section SchedulerStats \
        --section LaunchStats \
        --section Occupancy \
        --metrics "regex:sm__sass_thread_inst_executed_.*,regex:sm__sass_thread_inst_executed_.*,regex:dram__bytes.*,regex:lts__t_bytes,regex:l1tex__t_bytes.*, regex:smsp__warps_issue_stalled_.*,smsp__warps_active" \
        -o result_${i} \
        python3 profile_query.py --no ${i}
    
    # 检查第一步是否成功
    if [ $? -ne 0 ]; then
        echo "错误：第 ${i} 次测试的性能数据收集失败！"
        continue
    fi
    
    # Step 2: 导出结果为CSV格式
    echo "导出结果为CSV格式..."
    ncu -i result_${i}.ncu-rep --csv --page raw --log-file test-sf1-${i}.csv
    
    # 检查第二步是否成功
    if [ $? -ne 0 ]; then
        echo "错误：第 ${i} 次测试的结果导出失败！"
    else
        echo "第 ${i} 次测试完成并成功导出结果。"
    fi
    
    echo "------------------------"
done

echo "所有测试完成！"
