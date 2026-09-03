"""Physical operator warmup for the declarative plan executor.

目的：触发 groupby/sort/encode/packed-domain 等算子路径的首次初始化开销，
但不加载 BLUESKY（避免影响 JSONBench Q1 cold 的公平性）。

注意：
- 不计入 benchmark 结果
- 默认不打印结果（避免把展示开销计入算子 warmup）

启用方式（在 jsonbench_all 中）：
  TCR_JSONBENCH_ENABLE_JSONTABLE_OPERATOR_WARMUP=1
  TCR_JSONBENCH_WARMUP_JSONTABLE_OP_ROUNDS=1
"""

from __future__ import annotations

import os
import sys
import time

home_path = os.getcwd().rsplit('/', maxsplit=2)[0] if '/' in os.getcwd() else os.getcwd()
if home_path not in sys.path:
    sys.path.append(home_path)

import config
from src.runtime.physical_warmup import warmup_packed_domain_operators
from test_workloads.JSON.benchmark_utils import gpu_sync


def warmup(rounds: int = 5):
    device = config.master_device

    for r in range(rounds):
        t0 = time.time()
        warmup_packed_domain_operators(device)
        gpu_sync(device)
        dt = time.time() - t0
        print(f"[WARMUP] Physical operator warmup round {r+1}/{rounds} done in {dt:.4f}s")


if __name__ == '__main__':
    warmup(rounds=1)
