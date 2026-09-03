"""JSONBench 任务级配置

说明：
1. 本文件只放 JSON workload / benchmark 相关参数。
2. 系统级参数（I/O、设备、加载策略等）请在 `config.py` 配置。
"""

import os


# =========================
# 数据集与库名
# =========================
original_path = os.getenv('TCR_JSONBENCH_DATA_DIR', '/TCR/test_workloads/JSON/data/test')
database_name = 'JSON_TEST'


# =========================
# 环境变量读取工具
# =========================
def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return str(raw).strip().lower() not in ('0', '', 'false', 'no', 'off')


def _env_int(name: str, default: int, min_value: int | None = None) -> int:
    try:
        value = int(os.getenv(name, str(default)) or default)
    except Exception:
        value = default
    if min_value is not None and value < min_value:
        value = min_value
    return value


def _env_float(name: str, default: float, min_value: float | None = None) -> float:
    try:
        value = float(os.getenv(name, str(default)) or default)
    except Exception:
        value = default
    if min_value is not None and value < min_value:
        value = min_value
    return value


# =========================
# Benchmark 运行控制
# =========================
jsonbench_print_results = _env_bool('TCR_JSONBENCH_PRINT_RESULTS', True)
jsonbench_clear_os_cache_between_sql = _env_bool('TCR_JSONBENCH_CLEAR_OS_CACHE_BETWEEN_SQL', False)
jsonbench_sleep_between_queries_sec = _env_float('TCR_JSONBENCH_SLEEP_BETWEEN_QUERIES_SEC', 0.0, min_value=0.0)


# =========================
# Warmup 控制（不计入正式耗时）
# =========================
jsonbench_enable_cuda_runtime_warmup = _env_bool('TCR_JSONBENCH_ENABLE_CUDA_RUNTIME_WARMUP', True)
jsonbench_cuda_runtime_warmup_rounds = _env_int('TCR_JSONBENCH_CUDA_RUNTIME_WARMUP_ROUNDS', 2, min_value=1)

jsonbench_enable_jsontable_operator_warmup = _env_bool('TCR_JSONBENCH_ENABLE_JSONTABLE_OPERATOR_WARMUP', True)
jsonbench_jsontable_operator_warmup_rounds = _env_int('TCR_JSONBENCH_JSONTABLE_OPERATOR_WARMUP_ROUNDS', 5, min_value=1)


# =========================
# JSON 数据布局/落盘实验开关
# =========================
jsonbench_lazy_string_payload = _env_bool('TCR_JSONBENCH_LAZY_STRING_PAYLOAD', True)


# Profiling removed.
