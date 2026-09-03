"""
JSONBench 公共工具模块

提供统一的基准测试框架和辅助函数，用于所有JSONBench查询测试
"""

import os
import sys
import gc
import hashlib
import json
from pathlib import Path
import torch
from typing import Callable, Dict, Any, Optional, List
import time

# 确保项目根目录在路径中
home_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..'))
if home_path not in sys.path:
    sys.path.append(home_path)

import config


def _cleanup_cuda(device: str = 'cuda:0'):
    if str(device).startswith('cuda') and torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        gc.collect()
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass

# ============================================================================
# 基准测试配置
# ============================================================================

# 测试轮数配置 (遵循ClickBench规范)
NUM_COLD_RUNS = 1   # Cold run次数：1次
NUM_WARM_RUNS = 1   # Warm run次数：1次（数据已加载，但重新建context，计入 warm_exec_time）
NUM_HOT_RUNS = 2    # Hot run次数：2次 (取最小值作为热运行时间)
TOTAL_RUNS = NUM_COLD_RUNS + NUM_WARM_RUNS + NUM_HOT_RUNS  # 总共4次

# Warm/hot run 轮数可通过环境变量覆盖。
try:
    NUM_WARM_RUNS = int(os.getenv('TCR_JSONBENCH_NUM_WARM_RUNS', str(NUM_WARM_RUNS)))
except Exception:
    NUM_WARM_RUNS = 1
try:
    NUM_HOT_RUNS = int(os.getenv('TCR_JSONBENCH_NUM_HOT_RUNS', str(NUM_HOT_RUNS)))
except Exception:
    NUM_HOT_RUNS = 2
TOTAL_RUNS = NUM_COLD_RUNS + NUM_WARM_RUNS + NUM_HOT_RUNS

# ============================================================================
# 打印工具函数
# ============================================================================

def print_separator(char='=', length=80):
    try:
        print(char * length)
    except BrokenPipeError:
        return

def print_header(title: str, sql: str = None):
    try:
        print_separator('=')
        print(title)
        print_separator('=')
        if sql:
            for line in sql.strip().split('\n'):
                print(f"     {line.strip()}")
        print_separator('=')
    except BrokenPipeError:
        return

def print_run_header(run_idx: int, is_cold: bool, is_warm: bool = False):
    try:
        print(f"\n{'='*80}")
        if is_cold:
            print(f"🔵 Cold Run (磁盘→内存/显存 + 查询)")
        elif is_warm:
            print(f"🟠 Warm Run (数据已在内存, 可能发生 H2D, 查询时间)")
        else:
            hot_idx = run_idx - NUM_COLD_RUNS - NUM_WARM_RUNS + 1
            print(f"🔥 Hot Run {hot_idx}/{NUM_HOT_RUNS} (数据已在显存, 纯算子时间)")
        print(f"{'='*80}")
    except BrokenPipeError:
        return

def print_stage_time(stage_name: str, elapsed: float, total: float = None, indent=3):
    try:
        prefix = ' ' * indent
        if total and total > 0:
            pct = elapsed / total * 100
            print(f"{prefix}⏱️  {stage_name:<20} {elapsed:.4f} 秒 ({pct:.1f}%)")
        else:
            print(f"{prefix}⏱️  {stage_name:<20} {elapsed:.4f} 秒")
    except BrokenPipeError:
        return

def print_metric(metric_name: str, value: Any, indent=3):
    try:
        prefix = ' ' * indent
        if isinstance(value, int):
            print(f"{prefix}📊 {metric_name:<20} {value:,}")
        elif isinstance(value, float):
            print(f"{prefix}📊 {metric_name:<20} {value:.4f}")
        else:
            print(f"{prefix}📊 {metric_name:<20} {value}")
    except BrokenPipeError:
        return

def print_summary(cold_times: Dict[str, float], hot_times: List[float], ch_baseline: Optional[float] = None, warm_times: Optional[List[float]] = None):
    try:
        warm_times = warm_times or []
        print(f"\n{'='*80}")
        print(f"📊 性能统计摘要")
        print(f"{'='*80}")

        # Cold Run统计
        cold_total = cold_times.get('total')
        cold_load = cold_times.get('load')
        cold_query = cold_times.get('query')
        cold_other = None
        if cold_total is not None and cold_load is not None and cold_query is not None:
            cold_other = max(0.0, float(cold_total) - float(cold_load) - float(cold_query))

        if cold_total:
            print(f"\n🔵 Cold Run (端到端性能):")
            if cold_load:
                print(f"   表加载时间:   {cold_load:.4f} 秒")
            if cold_query is not None:
                print(f"   查询执行时间: {cold_query:.4f} 秒")
            if cold_other is not None and cold_other > 1e-4:
                print(f"   展示/其他:    {cold_other:.4f} 秒")
            print(f"   总时间:       {cold_total:.4f} 秒")
            if cold_load and cold_total > 0:
                print(f"   加载占比:     {cold_load/cold_total*100:.1f}%")

        # Warm Run统计
        if warm_times:
            min_warm = min(warm_times)
            max_warm = max(warm_times)
            print(f"\n🟠 Warm Run (数据已在内存/显存, {len(warm_times)}次运行):")
            print(f"   Run 1:    {warm_times[0]:.4f} 秒")
            if len(warm_times) > 1:
                print(f"   Run 2:    {warm_times[1]:.4f} 秒")
            print(f"   最佳时间: {min_warm:.4f} 秒 ⭐")

            # ClickHouse对比（warm 对比 hot 基线更合理）
            if ch_baseline:
                speedup = ch_baseline / min_warm
                if speedup >= 1:
                    print(f"\n📈 vs ClickHouse:")
                    print(f"   ClickHouse: {ch_baseline:.4f} 秒")
                    print(f"   TQEx:       {min_warm:.4f} 秒")
                    print(f"   加速比:     {speedup:.2f}x 🚀")
                else:
                    print(f"\n📈 vs ClickHouse:")
                    print(f"   ClickHouse: {ch_baseline:.4f} 秒")
                    print(f"   TQEx:       {min_warm:.4f} 秒")
                    print(f"   比值:       {1/speedup:.2f}x (慢)")

            if len(warm_times) > 1:
                stability_ratio = max_warm / min_warm
                stability = '✅ 稳定' if stability_ratio < 1.1 else '⚠️  有波动'
                print(f"\n💡 稳定性: {stability} (最大/最小={stability_ratio:.2f})")

        # Hot Run统计
        if hot_times:
            min_hot = min(hot_times)
            max_hot = max(hot_times)
            print(f"\n🔥 Hot Run (纯查询性能, {len(hot_times)}次运行):")
            print(f"   Run 1:    {hot_times[0]:.4f} 秒")
            if len(hot_times) > 1:
                print(f"   Run 2:    {hot_times[1]:.4f} 秒")
            print(f"   最佳时间: {min_hot:.4f} 秒 ⭐")

            # ClickHouse对比
            if ch_baseline:
                speedup = ch_baseline / min_hot
                if speedup >= 1:
                    print(f"\n📈 vs ClickHouse:")
                    print(f"   ClickHouse: {ch_baseline:.4f} 秒")
                    print(f"   TQEx:       {min_hot:.4f} 秒")
                    print(f"   加速比:     {speedup:.2f}x 🚀")
                else:
                    print(f"\n📈 vs ClickHouse:")
                    print(f"   ClickHouse: {ch_baseline:.4f} 秒")
                    print(f"   TQEx:       {min_hot:.4f} 秒")
                    print(f"   比值:       {1/speedup:.2f}x (慢)")

            # 稳定性判断
            if len(hot_times) > 1:
                stability_ratio = max_hot / min_hot
                stability = '✅ 稳定' if stability_ratio < 1.1 else '⚠️  有波动'
                print(f"\n💡 稳定性: {stability} (最大/最小={stability_ratio:.2f})")
    except BrokenPipeError:
        return

# ============================================================================
# GPU同步工具
# ============================================================================

def gpu_sync(device: str):
    """GPU同步，确保操作完成"""
    if device.startswith('cuda'):
        torch.cuda.synchronize()


def _write_correctness_result(query_name: str, table) -> None:
    """Materialize one untimed result for the external 1M correctness gate."""
    output_dir = os.getenv("TCR_CORRECTNESS_OUTPUT_DIR")
    if not output_dir or table is None:
        return
    path = Path(output_dir) / f"{query_name}.json"
    if path.exists():
        return
    from src.storage.decoder import TableDecoder

    if query_name in {"Q4", "Q5"} and getattr(table, "length", 0) > 3:
        indices = torch.arange(3, device=table.device)
        table = table.apply_index(indices)
    rows = TableDecoder(table).to_dict_list()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps(rows, indent=2, default=lambda value: value.item() if hasattr(value, "item") else str(value))
        + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, path)


def _materialize_result_delivery(table) -> Dict[str, Any]:
    """Materialize and serialize the result under an explicit policy."""
    mode = os.getenv("TCR_JSONBENCH_RESULT_DELIVERY", "none").strip().lower()
    if mode == "none" or table is None:
        return {}
    if mode != "full-json":
        raise ValueError(
            "TCR_JSONBENCH_RESULT_DELIVERY must be none or full-json"
        )

    from src.storage.decoder import TableDecoder

    gpu_sync(str(getattr(table, "device", "cpu")))
    materialization_started = time.perf_counter()
    rows = TableDecoder(table).to_dict_list()
    gpu_sync(str(getattr(table, "device", "cpu")))
    materialization_seconds = time.perf_counter() - materialization_started

    serialization_started = time.perf_counter()
    payload = json.dumps(
        rows,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        default=lambda value: (
            value.item() if hasattr(value, "item") else str(value)
        ),
    ).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    serialization_seconds = time.perf_counter() - serialization_started
    return {
        "mode": mode,
        "seconds": materialization_seconds + serialization_seconds,
        "materialization_seconds": materialization_seconds,
        "serialization_seconds": serialization_seconds,
        "rows": len(rows),
        "bytes": len(payload),
        "sha256": digest,
    }


def _delivery_required() -> bool:
    return os.getenv("TCR_JSONBENCH_RESULT_DELIVERY", "none").strip().lower() == "full-json"

# ============================================================================
# 统计分析工具
# ============================================================================

def compute_statistics(times: List[float]) -> Dict[str, float]:
    """计算性能统计指标"""
    if not times:
        return {}

    avg = sum(times) / len(times)
    min_t = min(times)
    max_t = max(times)

    # 计算标准差
    variance = sum((t - avg) ** 2 for t in times) / len(times)
    std = variance ** 0.5

    # 变异系数
    cv = (std / avg * 100) if avg > 0 else 0

    return {
        'avg': avg,
        'min': min_t,
        'max': max_t,
        'std': std,
        'cv': cv,
        'count': len(times)
    }

# ============================================================================
# 基准测试框架
# ============================================================================

class BenchmarkRunner:
    """
    统一的基准测试运行器

    使用方法：
        runner = BenchmarkRunner(
            query_name="Q1",
            sql="SELECT ...",
            cold_run_func=lambda: run_cold(),
            hot_run_func=lambda table: run_hot(table)
        )
        results = runner.run()
    """

    def __init__(
        self,
        query_name: str,
        sql: str,
        cold_run_func: Callable[[], Dict[str, Any]],
        hot_run_func: Callable[[Any], float],
        device: str = 'cuda:0',
        ch_baseline: Optional[float] = None,
        warm_run_func: Optional[Callable[[Any], float]] = None,
        profile_cold_only: bool = True,
    ):
        """
        初始化基准测试运行器

        Args:
            query_name: 查询名称（如"Q1"）
            sql: SQL查询语句
            cold_run_func: Cold Run函数，返回 {
                'load_time': float,
                'query_time': float,
                'total_time': float,
                'table': Table对象,
                'result': 结果表,
                'stages': {...}  # 可选的阶段时间
            }
            hot_run_func: Hot Run函数，接受table参数，返回执行时间
            device: 设备名称
            ch_baseline: ClickHouse基线时间（Hot Run的最小值）
        """
        self.query_name = query_name
        self.sql = sql
        self.cold_run_func = cold_run_func
        self.hot_run_func = hot_run_func
        self.device = device
        self.ch_baseline = ch_baseline
        self.warm_run_func = warm_run_func
        self.profile_cold_only = bool(profile_cold_only)

    def run(self) -> Dict[str, Any]:
        """运行基准测试"""
        print_header(f"JSONBENCH {self.query_name} Performance Benchmark", self.sql)

        hot_times = []
        warm_times = []
        hot_deliveries = []
        warm_deliveries = []
        cold_result = None
        correctness_result = None
        loaded_table = None

        # warm_source_table: CPU 内存镜像（用于 warm：H2D + query），构建过程不计入 warm_time
        warm_source_table = None
        warm_source_build_seconds = None

        for i in range(TOTAL_RUNS):
            is_cold = (i < NUM_COLD_RUNS)
            is_warm = (NUM_COLD_RUNS <= i < (NUM_COLD_RUNS + NUM_WARM_RUNS))
            print_run_header(i, is_cold, is_warm=is_warm)

            try:
                if is_cold:
                    # Cold = 磁盘→内存→显存 + 查询
                    cold_result = self.cold_run_func()
                    loaded_table = cold_result.get('table')
                    correctness_result = cold_result.get('result')
                    delivery = _materialize_result_delivery(
                        correctness_result
                    )
                    if delivery:
                        cold_result['result_delivery'] = delivery
                        cold_result['total_time'] = (
                            float(cold_result.get('total_time') or 0.0)
                            + float(delivery['seconds'])
                        )
                        stages = dict(cold_result.get('stages', {}))
                        stages['result_delivery'] = delivery['seconds']
                        cold_result['stages'] = stages

                    # 预先准备 warm 的 CPU 镜像（不计入 warm_time）
                    if loaded_table is not None:
                        try:
                            is_cuda = str(self.device).startswith('cuda')
                            if is_cuda:
                                stream = torch.cuda.current_stream()
                                t0 = torch.cuda.Event(enable_timing=True)
                                t1 = torch.cuda.Event(enable_timing=True)
                                t0.record(stream)
                                # 加载到 CPU 并且 Pin 住内存，以加速后续的 Warm Run H2D
                                cpu_table = loaded_table.to_device('cpu')
                                t_pin_start = time.time()
                                warm_source_table = cpu_table.pin_memory()
                                t_pin_end = time.time()
                                self.pin_time_ref = t_pin_end - t_pin_start
                                t1.record(stream)
                                torch.cuda.synchronize()
                                warm_source_build_seconds = float(t0.elapsed_time(t1)) / 1000.0
                            else:
                                t_pin_start = time.time()
                                warm_source_table = loaded_table.to_device('cpu').pin_memory()
                                t_pin_end = time.time()
                                self.pin_time_ref = t_pin_end - t_pin_start
                                warm_source_build_seconds = None
                        except Exception:
                            warm_source_table = None
                            warm_source_build_seconds = None

                elif is_warm:
                    # Warm = 内存→显存 + 查询（不含任何磁盘 IO，也不含 warm_source_table 的构建）
                    if loaded_table is None:
                        print("   ⚠️  警告: 无法运行Warm Run，表未加载")
                        continue

                    warm_input = warm_source_table
                    if warm_input is None:
                        print("   ⚠️  Warm 输入未能构造 CPU 镜像，将退回使用 GPU 表；这将导致 warm≈hot")
                        warm_input = loaded_table
                    elif str(self.device).startswith('cuda') and warm_input is not loaded_table:
                        # The cold table is already GPU-resident. Keeping it while
                        # measuring warm H2D can require two copies of the selected
                        # paths on the GPU, which is not viable for large JSON
                        # scales. Release the cold GPU table; the warm GPU table
                        # produced below becomes the input for subsequent hot runs.
                        if cold_result is not None:
                            cold_result['table'] = None
                            cold_result['result'] = None
                        loaded_table = None
                        _cleanup_cuda(self.device)

                    if self.warm_run_func is None:
                        warm_h2d_time = 0.0
                        warm_query_time = 0.0
                        warm_total = 0.0

                        if str(self.device).startswith('cuda') and warm_input is not loaded_table:
                            t0 = time.time()
                            table_gpu = warm_input.to_device(self.device, non_blocking=True)
                            gpu_sync(self.device)
                            warm_h2d_time = time.time() - t0
                        else:
                            table_gpu = warm_input

                        t1 = time.time()
                        warm_response = self.hot_run_func(table_gpu)
                        if isinstance(warm_response, dict):
                            warm_query_time = float(warm_response.get('time', 0.0))
                            warm_result_table = warm_response.get('result')
                        else:
                            warm_query_time = float(warm_response)
                            warm_result_table = None
                        warm_delivery = _materialize_result_delivery(warm_result_table)
                        if _delivery_required() and not warm_delivery:
                            raise RuntimeError("Warm execution did not expose its result for full delivery")
                        if warm_delivery:
                            warm_deliveries.append(warm_delivery)
                            warm_query_time += float(warm_delivery['seconds'])
                        warm_total = warm_h2d_time + warm_query_time

                        warm_time = warm_total
                        warm_times.append(warm_time)
                        loaded_table = table_gpu
                        print(f"   ⏱️  执行时间: {warm_time:.4f} 秒")
                    else:
                        warm_result = self.warm_run_func(warm_input)
                        if isinstance(warm_result, dict):
                            warm_time = float(warm_result.get('time', 0.0))
                            if warm_result.get('table') is not None:
                                loaded_table = warm_result.get('table')
                            warm_delivery = _materialize_result_delivery(
                                warm_result.get('result')
                            )
                        else:
                            warm_time = float(warm_result)
                            warm_delivery = {}
                        if _delivery_required() and not warm_delivery:
                            raise RuntimeError("Warm execution did not expose its result for full delivery")
                        if warm_delivery:
                            warm_deliveries.append(warm_delivery)
                            warm_time += float(warm_delivery['seconds'])
                        warm_times.append(warm_time)
                        print(f"   ⏱️  执行时间: {warm_time:.4f} 秒")

                    if warm_source_build_seconds is not None:
                        print(f"   📝 warm_source_table(CPU镜像) build time excluded: {warm_source_build_seconds:.4f} 秒")
                    if hasattr(self, 'pin_time_ref'):
                        print(f"   📌 pin_memory overhead (ref): {self.pin_time_ref:.4f} 秒")

                else:
                    # Hot = 纯查询（数据已在显存）
                    if loaded_table is None:
                        print("   ⚠️  警告: 无法运行Hot Run，表未加载")
                        continue

                    hot_response = self.hot_run_func(loaded_table)
                    if isinstance(hot_response, dict):
                        hot_time = float(hot_response.get('time', 0.0))
                        hot_result_table = hot_response.get('result')
                    else:
                        hot_time = float(hot_response)
                        hot_result_table = None
                    hot_delivery = _materialize_result_delivery(hot_result_table)
                    if _delivery_required() and not hot_delivery:
                        raise RuntimeError("Hot execution did not expose its result for full delivery")
                    if hot_delivery:
                        hot_deliveries.append(hot_delivery)
                        hot_time += float(hot_delivery['seconds'])
                    hot_times.append(hot_time)
                    print(f"   ⏱️  执行时间: {hot_time:.4f} 秒")

            except Exception as e:
                print(f"   ❌ 失败: {e}")
                import traceback
                traceback.print_exc()
                _cleanup_cuda(self.device)
                # Cold run failure must not be swallowed, otherwise summary shows '-' silently.
                if is_cold:
                    raise
                continue
            finally:
                pass

        _write_correctness_result(self.query_name, correctness_result)

        deliveries = []
        if cold_result and cold_result.get('result_delivery'):
            deliveries.append(cold_result['result_delivery'])
        deliveries.extend(warm_deliveries)
        deliveries.extend(hot_deliveries)
        if _delivery_required():
            expected_deliveries = NUM_COLD_RUNS + NUM_WARM_RUNS + NUM_HOT_RUNS
            if len(deliveries) != expected_deliveries:
                raise RuntimeError(
                    f"Expected {expected_deliveries} complete result deliveries, "
                    f"observed {len(deliveries)}"
                )
            delivery_shas = {item.get('sha256') for item in deliveries}
            if len(delivery_shas) != 1:
                raise RuntimeError(
                    f"Cold/Warm/Hot result delivery SHA mismatch: {sorted(delivery_shas)}"
                )

        # 打印统计摘要
        if cold_result:
            cold_times = {
                'load': float(cold_result.get('load_time') or 0.0),
                'query': float(cold_result.get('query_time') or 0.0),
                'total': float(cold_result.get('total_time') or 0.0)
            }
            print_summary(cold_times, hot_times, self.ch_baseline, warm_times=warm_times)

        cold_other_time = None
        if cold_result:
            try:
                cold_other_time = max(
                    0.0,
                    float(cold_result.get('total_time') or 0.0)
                    - float(cold_result.get('load_time') or 0.0)
                    - float(cold_result.get('query_time') or 0.0)
                )
            except Exception:
                cold_other_time = None

        if cold_result is not None:
            cold_result['table'] = None
            cold_result['result'] = None
        loaded_table = None
        correctness_result = None
        warm_source_table = None
        _cleanup_cuda(self.device)

        # 返回结果
        return {
            'cold_load_time': cold_result.get('load_time') if cold_result else None,
            'cold_exec_time': cold_result.get('query_time') if cold_result else None,
            'cold_total_time': cold_result.get('total_time') if cold_result else None,
            'cold_other_time': cold_other_time,
            'cold_stages': cold_result.get('stages', {}) if cold_result else {},
            'cold_result_delivery': (
                cold_result.get('result_delivery', {}) if cold_result else {}
            ),
            'warm_times': warm_times,
            'warm_time': warm_times[0] if warm_times else None,
            'warm_result_deliveries': warm_deliveries,
            'hot_times': hot_times,
            'min_hot': min(hot_times) if hot_times else None,
            'avg_hot': sum(hot_times) / len(hot_times) if hot_times else None,
            'hot_result_deliveries': hot_deliveries,
            'warm_source_build_time_excluded': warm_source_build_seconds,
            'pin_time_ref': getattr(self, 'pin_time_ref', 0.0),
        }
