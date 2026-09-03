"""Lightweight CUDA runtime warmup for JSONBench.

目的：
- 触发 CUDA 上下文创建
- 触发 caching allocator 初始化
- 触发常见基础 kernel 的首次启动开销

约束：
- 不加载 BLUESKY / JSONTABLE 数据
- 不计入 benchmark 结果
- 只做轻量张量操作，尽量不污染 cold load 口径
"""

from __future__ import annotations

import time

import torch


def _warmup_storage_codecs(device: str):
    """Compile generic packed-storage decoders without touching benchmark data."""
    from src.storage.encoding.block_delta import decode_block_delta_cuda
    from src.storage.encoding.unsigned_bitpack import (
        pack_unsigned_words,
        unpack_unsigned_cuda,
    )
    import numpy as np

    values = np.asarray([0, 1, 2, 3, 7, 15, 31], dtype=np.int32)
    words = torch.from_numpy(
        pack_unsigned_words(values, bit_width=5).view(np.int32)
    ).to(device)
    for dtype in (torch.uint8, torch.int32, torch.int64):
        _ = unpack_unsigned_cuda(
            words, values.size, bit_width=5, dtype=dtype
        )

    encoded = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=device)
    bases = torch.tensor([100], dtype=torch.int64, device=device)
    _ = decode_block_delta_cuda(encoded, bases, block_elements=4)


def warmup(device: str = 'cuda:0', rounds: int = 2):
    if not isinstance(device, str) or not device.startswith('cuda'):
        print(f"[WARMUP] Skip CUDA runtime warmup on device={device}")
        return
    if not torch.cuda.is_available():
        print("[WARMUP] Skip CUDA runtime warmup because CUDA is unavailable")
        return

    torch.cuda.init()
    torch.cuda.set_device(device)
    _warmup_storage_codecs(device)
    torch.cuda.synchronize(device)

    base_n = 1 << 20
    sort_n = 1 << 16

    for r in range(rounds):
        t0 = time.time()

        a = torch.arange(base_n, device=device, dtype=torch.int64)
        b = torch.arange(base_n, device=device, dtype=torch.int64)
        c = a + b
        d = c % 1024
        mask = (d % 3) == 0
        e = torch.where(mask, c, a)

        sample = e[:sort_n]
        _ = torch.argsort(sample)
        _ = torch.unique(sample)
        _ = torch.bucketize(sample[:4096], torch.arange(0, 1024, device=device, dtype=sample.dtype), right=True)
        _ = torch.sum(sample)

        torch.cuda.synchronize(device)
        dt = time.time() - t0
        print(f"[WARMUP] CUDA runtime warmup round {r+1}/{rounds} done in {dt:.4f}s on {device}")
