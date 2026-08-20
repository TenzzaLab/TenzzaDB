import pandas as pd
import re
import sys

# 文件路径

unit_dict = {'Gbyte': int(1e9), 'cycle': 1, 'cycle/nsecond': int(1e9),
                 'inst/cycle': 1, 'Kbyte/cycle': int(1e3), 'inst': 1, 'byte/cycle': 1}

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

    print(f"l1tex_bytes: {l1tex_bytes / 10 ** 9} [Gbytes]")
    print(f"dram_bytes: {dram_bytes / 10 ** 9} [Gbytes]")
    print(f"lts_bytes: {lts_bytes / 10 ** 9} [Gbytes]")
    print('=====================================')

    return lts_bytes, l1tex_bytes, dram_bytes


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

    print(f"integer computation bandwidth: {integer_op_bandwidth_per_cycle} inst/cycle; "
          f"{integer_op_bandwidth_per_cycle * sm_cycle_per_sec / 1e9} Ginst/s")
    print(f"L1TEX带宽: {l1tex_bandwidth_per_cycle} byte/cycle; "
          f"{l1tex_bandwidth_per_cycle * sm_cycle_per_sec / 1e9} Gbytes/s")
    print(f"dram带宽: {dram_bandwidth_per_cycle} byte/cycle, "
          f"{dram_cycle_per_sec * dram_bandwidth_per_cycle / 1e9} Gbytes/s")
    print(f"LTS带宽: {lts_bandwidth_per_cycle} byte/cycle, "
          f"{lts_bandwidth_per_cycle * lts_cycle_per_sec / 1e9} Gbytes/s")
    print('=====================================')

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
    print(f"总体时间 : {total_time} [s]")
    print('=====================================')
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

    print(f"总整数操作数: {total_int_op / 10 ** 9} [Gops]")
    print(f"总DP操作数: {total_dp_op / 10 ** 9} [Gops]")
    print(f"总SP操作数: {total_sp_op / 10 ** 9} [Gops]")
    print(f"总HP操作数: {total_hp_op / 10 ** 9} [Gops]")
    print('=====================================')

    return total_int_op, total_dp_op, total_sp_op, total_hp_op


def calculate_and_print_metrics(path = 'test.csv'):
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
    print(f"l1tex achieved bandwidth: {l1tex_bytes / sm_cycles * sm_frequency / 1e9:.2f} [Gbytes/s], "
          f"achieved pct: {l1tex_bytes / (l1tex_bandwidth * sm_cycles):.2%}")
    print(f"lts achieved bandwidth: {lts_bytes / lts_cycles * lts_frequency / 1e9:.2f} [Gbytes/s], "
          f"achieved pct: {lts_bytes / (lts_bandwidth * lts_cycles):.2%}")
    print(f"dram achieved bandwidth: {dram_bytes / dram_cycles * dram_frequency / 1e9:.2f} [Gbytes/s], "
          f"achieved pct: {dram_bytes / (dram_bandwidth * dram_cycles):.2%}")
    print(f"integer op achieved bandwidth: {total_int_op / sm_cycles * sm_frequency / 1e9:.2f} [Ginst/s], "
          f"achieved pct: {total_int_op / (integer_op_bandwidth * sm_cycles):.2%}")
    print('=====================================')

    # 打印算术强度（保留四位小数）
    print(f"AI_dram: {total_int_op / dram_bytes:.4f}")
    print(f"AI_lts: {total_int_op / lts_bytes:.4f}")
    print(f"AI_l1tex: {total_int_op / l1tex_bytes:.4f}")

    return {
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


# 执行计算和打印
mapper = calculate_and_print_metrics()
roofline_headers = list(mapper.keys())
roofline_data = [mapper[name] for name in roofline_headers]
print(roofline_headers)
print(roofline_data)