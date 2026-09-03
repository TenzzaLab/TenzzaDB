"""JSONBENCH full suite runner with focused E2E hotspot view (Q1~Q5)."""

import os
import sys
import time
from typing import Dict, List, Optional
import json

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import config
from test_workloads.JSON import json_config as jb_config
from test_workloads.JSON import test_jsonbench_q1, test_jsonbench_q2, test_jsonbench_q3, test_jsonbench_q4, test_jsonbench_q5
from test_workloads.JSON import test_jsonbench_plus
from test_workloads.JSON import test_cuda_runtime_warmup
from test_workloads.JSON import test_jsontable_operator_warmup

# CLICKHOUSE_BASELINE: Dict[str, Dict[str, float]] = {
#     'Q1': {'cold': 0.014, 'hot': 0.010},
#     'Q2': {'cold': 0.052, 'hot': 0.045},
#     'Q3': {'cold': 0.034, 'hot': 0.036},
#     'Q4': {'cold': 0.044, 'hot': 0.044},
#     'Q5': {'cold': 0.036, 'hot': 0.038},
# }
# ClickHouse基准数据_10m
CLICKHOUSE_BASELINE: Dict[str, Dict[str, float]] = {
    'Q1': {'cold': 0.030, 'hot': 0.016},
    'Q2': {'cold': 0.177, 'hot': 0.129},
    'Q3': {'cold': 0.080, 'hot': 0.070},
    'Q4': {'cold': 0.093, 'hot': 0.094},
    'Q5': {'cold': 0.100, 'hot': 0.097},
    'Q6': {'cold': None, 'hot': None},
    'Q7': {'cold': None, 'hot': None},
    'Q8': {'cold': None, 'hot': None},
}

def print_separator(char='=', length=100):
    print(char * length)


def print_centered(text, length=100):
    padding = (length - len(text)) // 2
    print(' ' * max(0, padding) + text)


def format_time(seconds: Optional[float], width=12) -> str:
    if seconds is None:
        return '-'.center(width)
    return f"{seconds:.4f}s".center(width)


def format_ms(value: Optional[float], width=12) -> str:
    if value is None:
        return '-'.center(width)
    return f"{value:.2f}ms".center(width)


def format_int(value: Optional[int], width=10) -> str:
    if value is None:
        return '-'.center(width)
    return f"{int(value):,}".center(width)


def _to_float(x) -> Optional[float]:
    try:
        if x is None:
            return None
        return float(x)
    except Exception:
        return None


def print_summary_table(results: Dict[str, Dict]):
    print_separator('=', 200)
    print_centered('JSONBENCH 性能测试报告 - TQEx vs ClickHouse', 200)
    print_separator('=', 200)

    header = (
        f"{'查询':<6} | "
        f"{'TQEx Warm':<12} | {'Pin(ref)':<10} | {'vs CH Hot':<10} | "
        f"{'TQEx Hot':<12} | {'vs CH Hot':<10} | "
        f"{'TQEx Cold':<12} | {'加载时间':<12} | {'查询时间':<12} | {'展示/其他':<12} | {'CH Cold':<12} | {'vs CH Cold':<10}"
    )
    print("\n" + header)
    print_separator('-', 200)

    for query_name in sorted(results.keys()):
        result = results[query_name]
        tqex_warm = _to_float(result.get('warm_time'))
        tqex_pin = _to_float(result.get('pin_time_ref'))
        tqex_hot = _to_float(result.get('min_hot'))
        tqex_load = _to_float(result.get('cold_load_time'))
        tqex_exec = _to_float(result.get('cold_exec_time'))
        tqex_cold = _to_float(result.get('cold_total_time'))
        tqex_other = _to_float(result.get('cold_other_time'))
        if tqex_other is None and tqex_cold is not None and tqex_load is not None and tqex_exec is not None:
            tqex_other = max(0.0, tqex_cold - tqex_load - tqex_exec)

        ch_hot = CLICKHOUSE_BASELINE.get(query_name, {}).get('hot')
        ch_cold = CLICKHOUSE_BASELINE.get(query_name, {}).get('cold')

        def _speedup_vs_ch(ref: Optional[float], val: Optional[float]) -> str:
            if ref is None or val is None or val <= 0:
                return '-'.ljust(10)
            s = ref / val
            return (f"{s:.2f}x" if s >= 1 else f"{1/s:.2f}x 慢").ljust(10)

        warm_speedup = _speedup_vs_ch(ch_hot, tqex_warm)
        hot_speedup = _speedup_vs_ch(ch_hot, tqex_hot)
        cold_speedup = _speedup_vs_ch(ch_cold, tqex_cold)

        print(
            f"{query_name:<6} | "
            f"{format_time(tqex_warm, 12)} | {format_time(tqex_pin, 10)} | {warm_speedup} | "
            f"{format_time(tqex_hot, 12)} | {hot_speedup} | "
            f"{format_time(tqex_cold, 12)} | {format_time(tqex_load, 12)} | {format_time(tqex_exec, 12)} | {format_time(tqex_other, 12)} | {format_time(ch_cold, 12)} | {cold_speedup}"
        )

    print_separator('=', 200)
    print('\n说明：Cold=端到端(含加载、查询、结果展示/其他尾部开销)；查询时间=算子阶段求和，不含展示。')
    print('      因此应满足：TQEx Cold ≈ 加载时间 + 查询时间 + 展示/其他。Warm=内存→GPU(H2D)+查询；Hot=显存内纯算子。')
    print_separator('=', 200)



def run_all_benchmarks(queries: Optional[List[str]] = None) -> Dict[str, Dict]:
    available_queries = {
        'Q1': ('简单GROUP BY聚合', test_jsonbench_q1.benchmark_bluesky),
        'Q2': ('WHERE + COUNT DISTINCT', test_jsonbench_q2.benchmark_jsonbench_q2),
        'Q3': ('时间函数 + 多维分组', test_jsonbench_q3.benchmark_jsonbench_q3),
        'Q4': ('MIN聚合 + Top-K', test_jsonbench_q4.benchmark_jsonbench_q4),
        'Q5': ('MIN/MAX双聚合 + 列运算', test_jsonbench_q5.benchmark_jsonbench_q5),
        'Q6': ('JSONBench Plus: ARRAY_CONTAINS(record.langs)', test_jsonbench_plus.benchmark_jsonbench_q6),
        'Q7': ('JSONBench Plus: ARRAY_LENGTH(record.embed.images)', test_jsonbench_plus.benchmark_jsonbench_q7),
        'Q8': ('JSONBench Plus: JSON_TYPE(record.subject)', test_jsonbench_plus.benchmark_jsonbench_q8),
        'Q9': ('JSONBench Plus: non-empty record.facets by record type', test_jsonbench_plus.benchmark_jsonbench_q9),
        'Q10': ('JSONBench Plus: optional tags/facets distribution', test_jsonbench_plus.benchmark_jsonbench_q10),
        'Q11': ('JSONBench Plus: image count and aspect-ratio availability', test_jsonbench_plus.benchmark_jsonbench_q11),
        'Q12': ('JSONBench Plus: subject variant type by collection', test_jsonbench_plus.benchmark_jsonbench_q12),
    }

    if queries is None:
        queries = ['Q1', 'Q2', 'Q3', 'Q4', 'Q5']

    results: Dict[str, Dict] = {}
    total_start = time.time()

    print_separator('=', 100)
    print_centered('JSONBENCH 完整测试套件', 100)
    print_separator('=', 100)
    print(f"\n将运行以下查询: {', '.join(queries)}")
    print(f"设备: {config.master_device}")
    print(f"列加载线程: {config.columnar_num_workers}")
    print(f"结果打印: {'开启' if getattr(jb_config, 'jsonbench_print_results', True) else '关闭'}")
    print(f"SQL 间 OS 缓存清理: {'开启' if getattr(jb_config, 'jsonbench_clear_os_cache_between_sql', False) else '关闭'}")
    print(f"查询间隔等待: {float(getattr(jb_config, 'jsonbench_sleep_between_queries_sec', 0.0) or 0.0):.2f}s\n")

    if getattr(jb_config, 'jsonbench_enable_cuda_runtime_warmup', False):
        try:
            rounds = int(getattr(jb_config, 'jsonbench_cuda_runtime_warmup_rounds', 1) or 1)
            print(f"[WARMUP] CUDA runtime warmup rounds={rounds} on {config.master_device}")
            test_cuda_runtime_warmup.warmup(device=config.master_device, rounds=rounds)
        except Exception as e:
            print(f"⚠️  CUDA runtime warmup failed: {e}")

    if getattr(jb_config, 'jsonbench_enable_jsontable_operator_warmup', False):
        try:
            rounds = int(getattr(jb_config, 'jsonbench_jsontable_operator_warmup_rounds', 1) or 1)
            print(f"[WARMUP] JSONTABLE operator warmup rounds={rounds}")
            test_jsontable_operator_warmup.warmup(rounds=rounds)
        except Exception as e:
            print(f"⚠️  JSONTABLE operator warmup failed: {e}")

    for i, query_name in enumerate(queries, 1):
        if query_name not in available_queries:
            print(f"\n⚠️  查询 {query_name} 未实现，跳过")
            continue

        description, benchmark_func = available_queries[query_name]
        print_separator('=', 100)
        print(f"[{i}/{len(queries)}] 运行 {query_name}: {description}")
        print_separator('=', 100)

        try:
            result = benchmark_func()
            results[query_name] = result
            print(f"\n✅ {query_name} 完成")
        except Exception as e:
            print(f"\n❌ {query_name} 失败: {e}")
            import traceback
            traceback.print_exc()
            results[query_name] = {
                'error': str(e),
                'cold_total_time': None,
                'cold_load_time': None,
                'cold_exec_time': None,
                'cold_other_time': None,
                'avg_hot': None,
                'hot_times': [],
            }

        sleep_sec = float(getattr(jb_config, 'jsonbench_sleep_between_queries_sec', 0.0) or 0.0)
        is_last_query = (i == len(queries))
        if sleep_sec > 0 and not is_last_query:
            print(f"[SLEEP] wait {sleep_sec:.2f}s before next query ...")
            time.sleep(sleep_sec)

        print('\n')

    total_time = time.time() - total_start
    print('\n\n')
    print_summary_table(results)

    print(f"\n\n{'='*100}")
    print_centered('测试完成', 100)
    print_separator('=', 100)
    print(f"\n总耗时: {total_time:.2f} 秒")
    print(f"成功: {sum(1 for r in results.values() if 'error' not in r)}/{len(queries)}")
    print(f"失败: {sum(1 for r in results.values() if 'error' in r)}/{len(queries)}")
    print_separator('=', 100)

    return results


if __name__ == '__main__':
    run_all_benchmarks()
