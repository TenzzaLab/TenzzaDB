# AMD ROCm ClickBench 首次执行交接（2026-11-20）

引擎版本 `332a0c8`。全量 99,997,497 行，AMD gfx1100、ROCm 7.2.1、DuckDB 1.3.0；两侧使用同一只读库、8 线程、DuckDB 6 GB。每条原 SQL 单独启动新进程，零预热，从执行到返回 Python 元组计时。正确性对照可能预热文件页，不是冷盘测试。严格模式禁止构建或复用可驻留字典、列缓存和图回放；分组比较完整键，不按题号选择路径。

## 全量结果（毫秒，中位数）

[最初的 11 月 15 日报告](2026-11-15-clickbench-batched-parallel-scan.md)预热两次，不能与严格首跑直接计算提速。下列“前”取各改动的严格对照，“后”是对应阶段的已验证结果，不是最终提交重跑全部 43 题。胜数指快于同机 DuckDB，不是达到原报告的 2 倍门槛。

| SQL | TQEX 前 → 后 | DuckDB | 胜数 | 改动及证据 |
|---|---:|---:|---:|---|
| Q16 | 1,036.63 → 86.10 | 322.57 | 6/6 | [完整 BIGINT 键流式计数，以计数直方图缩小精确排名范围](2026-11-20-clickbench-rocm-numeric-count.md) |
| Q28 | 4,011.54 → 607.14 | 674.25 | 6/6 | [融合非空过滤、UTF-8 字符计数和分组累加，再对通过 HAVING 的组排名](2026-11-20-clickbench-rocm-fused-length-avg.md) |
| Q34 | 8,640.30 → 1,331.18 | 2,059.55 | 3/3 | [按查询显存预算扩大精确字符串计数表，避免中途耗尽后重扫](2026-11-20-clickbench-rocm-full-scale-count.md) |
| Q35 | 8,634.27 → 1,294.10 | 2,308.76 | 3/3 | [同一计数路径，保留 OFFSET 的精确窗口](2026-11-20-clickbench-rocm-full-scale-count.md) |
| Q29 | 缺同口径起点 → 3,879.31 | 9,318.33 | 3/3 | [批内选代表、跨批精确合并、字符串 MIN 和短窗口导出](2026-11-19-clickbench-rocm-string-min-window.md)；[全量复测](2026-11-20-clickbench-rocm-full-scale-count.md)，不是扩容带来的收益 |
| Q20 | 250.88 → 54.03 → 27.40 → 11.44 | 3.75 | 0/6 | [有序导出命中行号](2026-11-20-clickbench-rocm-small-selection-export.md)、[小批直接传输](2026-11-20-clickbench-rocm-small-batch-upload.md)、[保序并行扫描](2026-11-20-clickbench-rocm-sparse-parallel-scan.md) |
| Q8 | 393.97 → 46.96 → 33.65 | 7.80 | 0/3 | [SMALLINT 直接计数](2026-11-20-clickbench-rocm-smallint-count.md)，[稀疏尾批在一个线程提交](2026-11-20-clickbench-rocm-sparse-count-submit.md) |
| Q2 | 41.98 → 20.87 | 5.84 | 0/3 | [直接归约布尔掩码，省去逐行转为 64 位整数](2026-11-20-clickbench-rocm-mask-count.md) |
| Q40 | 74.17 → 73.78 | 40.12 | 0/3 | [全量最后一组对照基本持平](2026-11-20-clickbench-rocm-full-scale-count.md)，不报收益 |

## 仅在 1,000 万行有前后对照的阶段结果（毫秒）

- [Q17、Q18、Q19](2026-11-19-clickbench-rocm-compact-pairs.md)：1,777.96 → 91.03、1,781.61 → 96.82、2,022.52 → 101.31。整数和字符串直接组成完整键计数；Q19 另在 GPU 精确提取时间戳分钟。旧值为单样本，新值为三次中位数。仅 Q19 三次都胜过 DuckDB。
- [Q25、Q26、Q27](2026-11-19-clickbench-rocm-row-window.md)：910.74 → 26.53、1,109.56 → 36.56、1,018.38 → 34.77。用实际 Top-N 候选边界剪枝，减少流创建与首次设备检查开销；三条仍落后。
- Q29、Q34、Q35：[严格早期基线](2026-11-19-clickbench-rocm-strict-first-execution.md) 1,780、1,784、1,785 → [阶段复测](2026-11-20-clickbench-rocm-priority-recheck.md) 1,146.55、127.53、125.96。三条分别 3/3 胜。
- Q40：[组合键切片阶段](2026-11-19-clickbench-rocm-composite-slices.md)的起点 1,508.82 → [条件分组和窗口回读等改动后](2026-11-20-clickbench-rocm-conditional-count.md) 73.22。仍落后，不能将此提速外推到全量。

## 收尾未采用的 Q26 实验

全量、无插桩、严格首跑。A 为 `332a0c8`，B 将首批 GPU Top-N 与其余扫描线程的启动重叠。A/B/B/A/A/B 中位数 138.42 → 136.05 ms；反向 B/A/A/B/B/A 为 135.88 → 138.18 ms。合并每侧六次为 **136.67 → 136.70 ms**；B 配对 DuckDB 为 112.49 ms，0/6 胜。12 次均通过精确结果检查，无 CPU 回退或已报告的缓存复用。差值反向，未合入代码。
