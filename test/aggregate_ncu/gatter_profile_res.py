import pandas as pd
import re
import sys
import os
import re
import pandas as pd
# 文件路径
import warnings

# 忽略DtypeWarning
warnings.simplefilter('ignore', category=pd.errors.DtypeWarning)

unit_dict = {'Mbyte': int(2**20), 'cycle/usecond': int(1e6), 'Gbyte': int(2**30), 'cycle': 1, 'cycle/nsecond': int(1e9),
             'inst/cycle': 1, 'Kbyte/cycle': int(2**10), 'inst': 1, 'byte/cycle': 1}

log_file = 'log-tqp.txt'
log_file = open(log_file, 'w')


def print_and_log(*args, **kwargs):
    # 先打印到控制台
    print(*args, **kwargs)
    # 再写入文件
    kwargs['file'] = log_file
    print(*args, **kwargs)


def get_memory_byte_count(df):
    # L2 cache
    unit = df['lts__t_bytes.sum'][0]
    # 先转换为数值类型再求和
    lts_series = pd.to_numeric(df['lts__t_bytes.sum'][1:], errors='coerce')
    lts_bytes = int(lts_series.sum() * unit_dict[unit])

    # L1 cache
    unit = df['l1tex__t_bytes.sum'][0]
    l1tex_series = pd.to_numeric(df['l1tex__t_bytes.sum'][1:], errors='coerce')
    l1tex_bytes = int(l1tex_series.sum() * unit_dict[unit])

    # Dram
    unit = df['dram__bytes.sum'][0]
    dram_series = pd.to_numeric(df['dram__bytes.sum'][1:], errors='coerce')
    dram_bytes = int(dram_series.sum() * unit_dict[unit])

    # Dram
    unit = df['dram__bytes_read.sum'][0]
    dram_series = pd.to_numeric(df['dram__bytes_read.sum'][1:], errors='coerce')
    dram_bytes_read = int(dram_series.sum() * unit_dict[unit])
    # Dram
    unit = df['dram__bytes_write.sum'][0]
    dram_series = pd.to_numeric(df['dram__bytes_write.sum'][1:], errors='coerce')
    dram_bytes_write = int(dram_series.sum() * unit_dict[unit])
    print(f'!!!dram_bytes_write_pct:{dram_bytes_write/dram_bytes * 100:2f}%')


    print_and_log(f"l1tex_bytes: {l1tex_bytes / 10 ** 9} [Gbytes]")
    print_and_log(f"dram_bytes: {dram_bytes_read / 10 ** 9} [Gbytes]")
    print_and_log(f"lts_bytes: {lts_bytes / 10 ** 9} [Gbytes]")
    print_and_log('=====================================')

    return lts_bytes, l1tex_bytes, dram_bytes_read


def get_cycle_elapsed(df):
    # SM cache
    unit = df['sm__cycles_elapsed.avg'][0]
    sm_series = pd.to_numeric(df['sm__cycles_elapsed.avg'][1:], errors='coerce')
    sm_cycles = sm_series.sum() * unit_dict[unit]

    # L2 cache
    unit = df['lts__cycles_elapsed.avg'][0]
    lts_series = pd.to_numeric(df['lts__cycles_elapsed.avg'][1:], errors='coerce')
    lts_cycles = lts_series.sum() * unit_dict[unit]

    # Dram
    unit = df['dram__cycles_elapsed.avg'][0]
    dram_series = pd.to_numeric(df['dram__cycles_elapsed.avg'][1:], errors='coerce')
    dram_cycles = dram_series.sum() * unit_dict[unit]

    return int(sm_cycles), int(lts_cycles), int(dram_cycles)


def get_device_peak_sustained(df):
    # 处理周期频率列
    unit = df['sm__cycles_elapsed.avg.per_second'][0]
    sm_series = pd.to_numeric(df['sm__cycles_elapsed.avg.per_second'][1:], errors='coerce')
    sm_cycle_per_sec = int(sm_series.max() * unit_dict[unit])

    unit = df['dram__cycles_elapsed.avg.per_second'][0]
    dram_series = pd.to_numeric(df['dram__cycles_elapsed.avg.per_second'][1:], errors='coerce')
    dram_cycle_per_sec = int(dram_series.max() * unit_dict[unit])

    unit = df['lts__cycles_elapsed.avg.per_second'][0]
    lts_series = pd.to_numeric(df['lts__cycles_elapsed.avg.per_second'][1:], errors='coerce')
    lts_cycle_per_sec = int(lts_series.max() * unit_dict[unit])

    # 处理整数操作带宽列
    integer_peak_col = 'sm__sass_thread_inst_executed_op_integer_pred_on.sum.peak_sustained'
    unit = df[integer_peak_col][0]
    int_series = pd.to_numeric(df[integer_peak_col][1:], errors='coerce')
    integer_op_bandwidth_per_cycle = int(int_series.max() * unit_dict[unit])

    # 处理存储带宽列
    l1tex_bandwidth_col = 'l1tex__t_bytes.sum.peak_sustained'
    lts_bandwidth_col = 'lts__t_bytes.sum.peak_sustained'
    dram_bandwidth_col = 'dram__bytes.sum.peak_sustained'

    unit = df[l1tex_bandwidth_col][0]
    l1tex_bandwidth_per_cycle = int(float(df[l1tex_bandwidth_col].iloc[1]) * unit_dict[unit])

    unit = df[lts_bandwidth_col][0]
    lts_bandwidth_per_cycle = int(float(df[lts_bandwidth_col].iloc[1]) * unit_dict[unit])

    unit = df[dram_bandwidth_col][0]
    dram_bandwidth_per_cycle = int(float(df[dram_bandwidth_col].iloc[1]) * unit_dict[unit])

    # print_and_log(f"integer computation bandwidth: {integer_op_bandwidth_per_cycle} inst/cycle; "
    #               f"{integer_op_bandwidth_per_cycle * sm_cycle_per_sec / 1e9} Ginst/s")
    # print_and_log(f"L1TEX带宽: {l1tex_bandwidth_per_cycle} byte/cycle; "
    #               f"{l1tex_bandwidth_per_cycle * sm_cycle_per_sec / 1e9} Gbytes/s")
    # print_and_log(f"dram带宽: {dram_bandwidth_per_cycle} byte/cycle, "
    #               f"{dram_cycle_per_sec * dram_bandwidth_per_cycle / 1e9} Gbytes/s")
    # print_and_log(f"LTS带宽: {lts_bandwidth_per_cycle} byte/cycle, "
    #               f"{lts_bandwidth_per_cycle * lts_cycle_per_sec / 1e9} Gbytes/s")
    # print_and_log('=====================================')

    return sm_cycle_per_sec, dram_cycle_per_sec, lts_cycle_per_sec, \
        integer_op_bandwidth_per_cycle, l1tex_bandwidth_per_cycle, \
        lts_bandwidth_per_cycle, dram_bandwidth_per_cycle


def get_total_time_elapsed(df):
    cycles_sum_col = 'sm__cycles_elapsed.avg'
    cycles_per_second_col = 'sm__cycles_elapsed.avg.per_second'

    # 转换两列数据为数值类型
    sum_series = pd.to_numeric(df[cycles_sum_col], errors='coerce')
    per_second_series = pd.to_numeric(df[cycles_per_second_col], errors='coerce')

    total_time = (sum_series / per_second_series / 1e9).sum()
    print_and_log(f"总体时间 : {total_time} [s]")
    print_and_log('=====================================')
    return total_time


def get_total_op(df):
    # 整数操作列
    unit = df['sm__sass_thread_inst_executed_op_hadd_pred_on.sum'][0]
    int_op_col = 'sm__sass_thread_inst_executed_op_integer_pred_on.sum'
    int_series = pd.to_numeric(df[int_op_col], errors='coerce')
    total_int_op = int_series.sum() * unit_dict[unit]

    # DP操作列
    dadd_col = 'sm__sass_thread_inst_executed_op_dadd_pred_on.sum'
    dfma_col = 'sm__sass_thread_inst_executed_op_dfma_pred_on.sum'
    dmul_col = 'sm__sass_thread_inst_executed_op_dmul_pred_on.sum'

    dadd_series = pd.to_numeric(df[dadd_col], errors='coerce')
    dfma_series = pd.to_numeric(df[dfma_col], errors='coerce')
    dmul_series = pd.to_numeric(df[dmul_col], errors='coerce')

    total_dp_op = (dadd_series + 2 * dfma_series + dmul_series).sum() * unit_dict[unit]

    # SP操作列
    fadd_col = 'sm__sass_thread_inst_executed_op_fadd_pred_on.sum'
    ffma_col = 'sm__sass_thread_inst_executed_op_ffma_pred_on.sum'
    fmul_col = 'sm__sass_thread_inst_executed_op_fmul_pred_on.sum'

    fadd_series = pd.to_numeric(df[fadd_col], errors='coerce')
    ffma_series = pd.to_numeric(df[ffma_col], errors='coerce')
    fmul_series = pd.to_numeric(df[fmul_col], errors='coerce')

    total_sp_op = (fadd_series + 2 * ffma_series + fmul_series).sum() * unit_dict[unit]

    # HP操作列
    hadd_col = 'sm__sass_thread_inst_executed_op_hadd_pred_on.sum'
    hfma_col = 'sm__sass_thread_inst_executed_op_hfma_pred_on.sum'
    hmul_col = 'sm__sass_thread_inst_executed_op_hmul_pred_on.sum'

    hadd_series = pd.to_numeric(df[hadd_col], errors='coerce')
    hfma_series = pd.to_numeric(df[hfma_col], errors='coerce')
    hmul_series = pd.to_numeric(df[hmul_col], errors='coerce')

    total_hp_op = (hadd_series + 2 * hfma_series + hmul_series).sum() * unit_dict[unit]

    print_and_log(f"总整数操作数: {total_int_op / 10 ** 9} [Gops]")
    print_and_log(f"总DP操作数: {total_dp_op / 10 ** 9} [Gops]")
    print_and_log(f"总SP操作数: {total_sp_op / 10 ** 9} [Gops]")
    print_and_log(f"总HP操作数: {total_hp_op / 10 ** 9} [Gops]")
    print_and_log('=====================================')

    return total_int_op, total_dp_op, total_sp_op, total_hp_op


def collect_info(path='test.csv'):
    df = pd.read_csv(path)

    names = [col_name.strip().split(' ')[0] for col_name in df.columns]
    df.columns = names

    # 2. 计算第一个公式的值
    # 忽略第一个元素并转换为数值类型
    cycle_active_values = pd.to_numeric(df["smsp__cycles_active.avg"][1:], errors='coerce')
    issue_per_cycle_values = pd.to_numeric(df['smsp__issue_active.avg.per_cycle_active'][1:], errors='coerce')
    eligible_per_cycle_values = pd.to_numeric(df['smsp__warps_eligible.avg.per_cycle_active'][1:], errors='coerce')
    active_per_cycle_values = pd.to_numeric(df['smsp__warps_active.avg.per_cycle_active'][1:], errors='coerce')

    # 计算总周期数
    cycle_active = cycle_active_values.sum()

    # 加权平均计算
    issue_weight_avg = (issue_per_cycle_values * cycle_active_values).sum() / cycle_active
    eligible_weight_avg = (eligible_per_cycle_values * cycle_active_values).sum() / cycle_active
    active_weight_avg = (active_per_cycle_values * cycle_active_values).sum() / cycle_active
    headers = ['issue_weight_avg', 'eligible_weight_avg', 'active_weight_avg']
    data = [issue_weight_avg, eligible_weight_avg, active_weight_avg]
    print_and_log(f"issue: {issue_weight_avg}, eligible: {eligible_weight_avg}, active: {active_weight_avg}")

    # 3. 提取符合pattern的列并计算sum
    pattern = r'^smsp__warps_issue_stalled_.*\.sum$'
    stalled_columns = [col for col in df.columns if re.match(pattern, col)]
    stalled_columns = [col_name for col_name in stalled_columns if
                       'mio_throttle_pipe_mio' not in col_name and 'long_scoreboard_pipe_l1tex' not in col_name]
    headers.extend(stalled_columns)
    stalled_sums = {}
    for col in stalled_columns:
        val = pd.to_numeric(df[col][1:], errors='coerce').sum()
        stalled_sums[col] = val
        data.append(val)

    headers.append('smsp__warps_active.sum')
    # 4. 计算sum_active
    sum_active = pd.to_numeric(df['smsp__warps_active.sum'][1:], errors='coerce').sum()
    data.append(sum_active)

    return headers, data, stalled_sums, stalled_columns, sum_active


def calculate_and_print_metrics(path='test.csv', res_df=None):
    df = pd.read_csv(path)
    # 调用函数获取数据
    lts_bytes, l1tex_bytes, dram_bytes = get_memory_byte_count(df)
    sm_cycles, lts_cycles, dram_cycles = get_cycle_elapsed(df)
    sm_cycle_per_sec, dram_cycle_per_sec, lts_cycle_per_sec, \
        integer_op_bandwidth, l1tex_bandwidth, lts_bandwidth, dram_bandwidth = get_device_peak_sustained(df)
    total_time = get_total_time_elapsed(df)
    total_int_op, total_dp_op, total_sp_op, total_hp_op = get_total_op(df)

    # 计算频率
    sm_frequency = sm_cycle_per_sec
    lts_frequency = lts_cycle_per_sec
    dram_frequency = dram_cycle_per_sec

    # 打印带宽和利用率（保留两位小数）
    print_and_log(f"l1tex achieved bandwidth: {l1tex_bytes / total_time / 1e9:.2f} [Gbytes/s], "
                  f"achieved pct: {l1tex_bytes / (l1tex_bandwidth * sm_cycles):.2%}")
    print_and_log(f"lts achieved bandwidth: {lts_bytes / total_time / 1e9:.2f} [Gbytes/s], "
                  f"achieved pct: {lts_bytes / (lts_bandwidth * lts_cycles):.2%}")
    print_and_log(f"dram achieved bandwidth: {dram_bytes / total_time / 1e9:.2f} [Gbytes/s], "
                  f"achieved pct: {(dram_bytes / total_time / 1e9 / 897):.2%}")
    print_and_log(f"integer op achieved bandwidth: {total_int_op / total_time / 1e9:.2f} [Ginst/s], "
                  f"achieved pct: {total_int_op / (integer_op_bandwidth * sm_cycles):.2%}")
    print_and_log('=====================================')

    # 打印算术强度（保留四位小数）
    print_and_log(f"AI_dram: {total_int_op / dram_bytes:.4f}")
    print_and_log(f"AI_lts: {total_int_op / lts_bytes:.4f}")
    print_and_log(f"AI_l1tex: {total_int_op / l1tex_bytes:.4f}")

    res = {
        'lts_bytes': lts_bytes,
        'l1tex_bytes': l1tex_bytes,
        'dram_bytes': dram_bytes,
        'sm_cycles': sm_cycles,
        'lts_cycles': lts_cycles,
        'dram_cycles': dram_cycles,
        'sm_cycle_per_sec': sm_cycle_per_sec,
        'dram_cycle_per_sec': dram_cycle_per_sec,
        'lts_cycle_per_sec': lts_cycle_per_sec,
        'integer_op_bandwidth': integer_op_bandwidth,
        'l1tex_bandwidth': l1tex_bandwidth,
        'lts_bandwidth': lts_bandwidth,
        'dram_bandwidth': dram_bandwidth,
        'total_time': total_time,
        'total_int_op': total_int_op,
        'total_dp_op': total_dp_op,
        'total_sp_op': total_sp_op,
        'total_hp_op': total_hp_op,
        "AI_dram": total_int_op / dram_bytes,
        "AI_lts": total_int_op / lts_bytes,
        "AI_l1tex": total_int_op / l1tex_bytes,
    }
    headers, data, stalled_sums, stalled_columns, sum_active = collect_info(path)
    for col_name, val in zip(headers, data):
        res[col_name] = val

    if res_df is None:
        s = pd.Series(res)  # 创建Series
        res_df = pd.DataFrame(s).T  # 转置成单行DataFrame
        # res_df = pd.DataFrame(res)
    else:
        res_df.loc[len(res_df)] = res
    return res_df


def main():
    path = '/Users/zhanghaitao/new-tqex-sf10'
    current_dir = os.path.basename(path)
    output_file = f"{current_dir}.csv"
    # 查找所有匹配的CSV文件
    csv_files = []
    pattern = r'test-sf1-(\d+)\.csv'

    for file in os.listdir(path):
        match = re.search(pattern, file)
        if match:
            i = int(match.group(1))
            csv_files.append((i, file))

    # 按i升序排序
    csv_files.sort(key=lambda x: x[0])

    # 合并所有CSV文件
    res_df = None
    for i, file in csv_files:
        print_and_log('-----------------------------------------------------------------------------')
        print_and_log(f'++++++++++++++++++++++++++++++++query-{i}++++++++++++++++++++++++++++++++++++')
        print_and_log('-----------------------------------------------------------------------------')
        # 读取CSV文件
        res_df = calculate_and_print_metrics(os.path.join(path, file), res_df)

    # 合并所有数据并写入新CSV
    res_df.to_csv(output_file, index=False)

    print_and_log(f"\n✅ 所有文件已合并并保存至: {output_file}")


if __name__ == "__main__":
    main()
# 执行计算和打印
# mapper = calculate_and_print_metrics()
# roofline_headers = list(mapper.keys())
# roofline_data = [mapper[name] for name in roofline_headers]
# print_and_log(roofline_headers)
# print_and_log(roofline_data)
