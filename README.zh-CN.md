# TenzzaDB

[English source / authoritative README](README.md) | 简体中文译文

本文档是英文 README 的中文说明；如有差异，以 [README.md](README.md) 为准。

**TenzzaDB *（原名 TQEX）* 是一个通用的开源 GPU 分析型 SQL 引擎：基于 DuckDB 1.3.0（SQL 前端/Catalog/无缝回退）+ Oracle 验证的两层算子融合（Two-Tier Kernel Fusion：粗粒度 AOT TileLang/融合 GPU 算子 + 细粒度可组合 TCR 算子，对 SQL 算子 M:N 映射）+ Kernel 选择优化器 + 压缩自适应 GPU 列存（同时支持 NVIDIA CUDA 与 AMD ROCm）。**

[Colab 快速体验](notebooks/tqex_gpu_quickstart.ipynb) · [算子支持矩阵](docs/operator-support-matrix.md) · [新增融合算子指南](docs/extending-kernels.md) · [系统架构](docs/architecture.md) · [SQL 接口](docs/sql-interface.md) · [基准测试](docs/benchmarks.md) · [贡献指南](CONTRIBUTING.md)

*（为保持兼容性，内部 Python 包、DuckDB 扩展、C ABI 与状态遥测标识符继续保留 `tqex` 前缀；命令行同时提供 `tenzza` 与 `tqex` 两个等价入口。）*

用户输入任意标准 SQL。DuckDB 1.3.0 负责解析、绑定、catalog 与逻辑优化；随后整条查询要么下沉为一个无 DuckDB 物理子节点的 `PhysicalTqexExecution`（`native_physical_children = 0`），要么在 `--mode auto` 下通过子树下推或无缝回退到 DuckDB CPU（`duckdb_fallback`）执行：

- **第一层（`fused`）— 粗粒度 AOT TileLang 与压缩 GPU 列存算子（`P0 + P1 + P2`）**：25 个 AOT 编译的 TileLang 算子（同时生成 CUDA `.cu` 与 AMD ROCm `.hip`，C++ 运行时零 Python/TVM 依赖）与 **21** 个常驻 GPU 列存算子（**41** 个 C ABI 符号），结合 `< 1 ms` 零 Pin 的 `RowGroupPruner`、谓词优先延迟物化、预热 `4 × 32 MiB` `PinnedRingPool` 与按行组 LRU 管理的 `GpuSparseRgCache`，直接在显存压缩格式 **`COL_FIXED_COMP`**（`Constant`、`RLE` 含 `!seg_has_null` 保护、4 模式 `BitPacking`、`Uncompressed`；Tier A 直接/RLE 计算 + Tier B GPU Warp 解压/2M-Tile 流式）与 **`COL_VARCHAR_NATIVE_COMP`**（`LocalDict` 预计算权重、零溢出的寄存器级提前退出 `FSST` 并严格区分字节 `STRLEN` 与 UTF-8 `LENGTH`、倒序块内 `Uncompressed`）上执行，且不加载 LibTorch。
- **第二层（`tcr_pipeline`）— 细粒度可组合 TCR 算子与 Stage Graph**：基于 AST 驱动的通用连接聚合、精确 128 位 `DECIMAL`、1–8 键复合分组与多路哈希 Stage Graph，在 GPU 与 CPU 上完整覆盖复杂多表查询（如 TPC-H 22/22）。
- **整查询归属、`--mode auto` 通用 GPU 子树下推与白盒可观测性**：支持整查询下沉的 SQL 进入无子节点 `PhysicalTqexExecution`；在默认 `--mode auto` 下，对于包含 CTE、窗口函数、`UNION ALL`、`INTERSECT`、`JOIN` 或复杂 `HAVING` 的查询，优化器还会自动将满足 `>= 100K` 行只读基表的叶子聚合与单键 `COUNT(*)` Top-N 下推到共享 `COL_FIXED_COMP` 列存的无子节点 `PhysicalTqexSubtree`（`subtree_grouped_fixed_multi_agg`，`FAST_ONLY`，内置 CPU 兜底回退）。`--show-status`、保持兼容的 72 列 `tqex_hook_status()` 以及新增的 7 列只读 `tqex_storage_stats()` 完整暴露 `kernel_tier`、`operator_family`、行组裁剪、压缩布局与显存 LRU 占用。

---

## 快速开始（零配置运行 SQL）

当前仓库以源码包 + 原生 C++20 / CUDA / ROCm / DuckDB 1.3.0 扩展形式提供，支持 Linux、Python 3.11+、C++20 编译器与 CUDA/ROCm 工具链（纯 CPU 环境可传 `CPU=1`）：

```bash
# 1. 创建 .venv、安装锁定依赖与 `tenzza` / `tqex` 命令行入口，并拉取 DuckDB v1.3.0 源码
make setup
# （纯 CPU 主机：`make setup CPU=1`）

# 2. 编译原生 GPU/CPU 库（自动检测本机 GPU SM 架构）与 DuckDB 扩展
make build
```

对任意由 Parquet / CSV / SQL 导入并执行过 `CHECKPOINT` 的表（例如 `events`）直接运行标准 SQL，通过 `--read-only` 开启 P0+P1+P2 冷热压缩 GPU 加速与常驻显存列存复用、`--show-status` 查看白盒执行状态：

```bash
.venv/bin/tenzza sql \
  --database analytics.duckdb \
  --mode auto \
  --device cuda:0 \
  --read-only \
  --show-status \
  --query "SELECT url, COUNT(*) AS hits FROM events WHERE url LIKE '%checkout%' GROUP BY url ORDER BY hits DESC LIMIT 5"
```

查询结果输出到 `stdout`，`--show-status` 将包含 `kernel_tier` 与 `operator_family` 的 JSON 状态输出到 `stderr`（节选）：

```json
{
  "requested_mode": "auto",
  "selected_engine": "tqex",
  "support_code": "SUPPORTED",
  "kernel_tier": "fused",
  "operator_family": "filtered_string_contains_grouped_agg",
  "native_physical_children": 0,
  "cpu_fallback_executions": 0
}
```

在任意 Python / SQL 会话中，可随时查询 7 列只读表函数 `tqex_storage_stats()` 观察压缩列布局、行组裁剪、回退计数与统一显存 LRU 占用（不会清空 `tqex_hook_status()`）：

```python
from tqex import connect

with connect("analytics.duckdb", mode="auto", device="cuda:0", read_only=True) as con:
    rows = con.execute(
        "SELECT url, COUNT(*) AS hits FROM events WHERE url LIKE '%checkout%' "
        "GROUP BY url ORDER BY hits DESC LIMIT 5"
    ).fetchall()
    storage = con.execute("SELECT * FROM tqex_storage_stats()").fetchone()
    # (rg_pruned, rg_loaded, col_layout, compressed_segs_loaded,
    #  rg_scan_fallback_count, eviction_count, resident_bytes)
    print(rows, storage)
```

### 外部用户 Ad-Hoc CLI 边界说明

- **只读且已 `CHECKPOINT` 的 `.duckdb` 表（`--read-only`）**：无论源自 Parquet、CSV 还是 SQL 建表，通过 `.venv/bin/tenzza sql` / `.venv/bin/tqex sql` 均可自动获得完整的 **P0 + P1 + P2** 冷/热压缩 GPU 加速（`RowGroupPruner`、`GpuSparseRgCache`、`COL_FIXED_COMP`、`COL_VARCHAR_NATIVE_COMP` 与 `LogicalTqexSubtree`）。
- **直接 `read_parquet(...)` 查询**以及**可写/未执行 `CHECKPOINT` 的 `.duckdb` 表**（未传 `--read-only`，或 `INSERT`/`UPDATE`/`DELETE` 后尚未 `CHECKPOINT`）：会安全 fail-closed 至标准执行路径（`tcr_pipeline` / 流式算子 / `--mode auto` 下的 DuckDB CPU），**零报错且绝无脏缓存**（`col_layout = 'COL_ABSENT'`、`resident_bytes = 0`）。直接 Parquet/Vortex GPU 解码与可写表增量缓存失效已列入 [P3 Roadmap](docs/roadmap.md)。

纯 CPU 主机可使用 `--mode tqex-hybrid --device cpu`（或 `--mode auto` 允许不支持的 SQL 自动回退至 DuckDB）。`.venv/bin/tenzza sql`、`.venv/bin/tqex sql` 与 `.venv/bin/python -m tqex sql` 等价；`tqex.connect()` 会自动发现仓库内的扩展构建产物，也可通过 `TQEX_DUCKDB_EXTENSION` 指定路径。零安装体验请直接打开 [notebooks/tqex_gpu_quickstart.ipynb](notebooks/tqex_gpu_quickstart.ipynb)。

---

## 执行模式

| 模式 | 整查询执行引擎 | 当前行为 |
|---|---|---|
| `auto`（默认） | TenzzaDB 或 DuckDB | 优先将支持的查询整体下沉为无子节点 `PhysicalTqexExecution`（只读已 checkpoint 表自动启用 P0+P1+P2 压缩 GPU `fused` 路径，或 `tcr_pipeline`）；对于复杂查询（CTE / 窗口 / `UNION ALL` / `INTERSECT` / `JOIN` / `HAVING`），自动将 `>= 100K` 行只读叶子聚合与 Top-N 下推至共享 `COL_FIXED_COMP` 列存的无子节点 `PhysicalTqexSubtree`（`subtree_grouped_fixed_multi_agg`，内置 CPU 安全兜底），其余部分由 DuckDB 1.3.0 无缝执行。 |
| `tqex-gpu` | TenzzaDB（纯 GPU） | 严格要求整查询在 NVIDIA CUDA 或 AMD ROCm（`cuda:N`）上以无子节点 `PhysicalTqexExecution` 执行；永不静默降级到 CPU。 |
| `tqex-hybrid` | TenzzaDB（GPU 或 CPU） | 在单个无子节点整查询原生计划上执行于选定 GPU 或 CPU 后端；通用多 fragment GPU-to-GPU 连接/窗口交换与有界 CPU-GPU 队列仍在 [Roadmap](docs/roadmap.md) 中，尚未宣称实现。 |
| `duckdb` | DuckDB 1.3.0 | 完整执行 DuckDB CPU 计划，同时作为独立 SQL 正确性 Oracle。 |

---

## 多负载验证与实测基准

TenzzaDB 开箱即用，支持亿行级分析负载，全程无需任何自定义 `TQEX_*` 容量调优环境变量（`"tuned": "no"`）：

- **任意 Parquet / DuckDB SQL CLI 验证**：`test/test_sql_cli.py` 与外部 Ad-Hoc CLI 旅程端到端验证任意表结构、`fused`（`COL_FIXED_COMP` / `COL_VARCHAR_NATIVE_COMP` 且 `rg_scan_fallback_count == 0`）、`subtree_grouped_fixed_multi_agg`、`tcr_pipeline`、`duckdb_fallback`，以及 `read_parquet(...)` 和可写未 checkpoint 表的安全 fail-closed 行为。
- **随机 Schema 与随机 SQL 差分 Fuzz**：`test/test_random_sql_fuzz.py` 生成随机表名、列名、混合类型、NULL、UTF-8、URL 与 200K 行 GPU 子树下推用例，与 DuckDB Oracle 逐行比对，零偏差。
- **TPC-H SF1（22/22 全量通过）**：基于 AST 驱动的连接聚合与 Stage Graph，GPU `--require-native`（`2026-12-06` 复测）与 `tqex-hybrid` 均实现 **22/22 PASS**（零 Oracle 偏差、零回退、零 DuckDB 物理子节点），SF0.01 CPU CI 同步 **22/22 PASS**。
- **ClickBench 100M 官方协议（43/43 全量通过，`2026-12-06`）**：在官方 99,997,497 行 `hits` 表上通过真实 `benchmarks/clickbench/` HTTP/TSV 生命周期（每查询重启服务）、默认 `mode="auto"`、零 `TQEX_*` 调优实测，并通过上游 `ClickBench/validate-results.py` 校验（[RTX 4090 JSON](benchmarks/clickbench/results/20261206/local-rtx4090-24gb.json)）：
  - **本地 NVIDIA RTX 4090 24 GB（`sm_89`，CUDA 13.1，Warm OS 页缓存 / `drop_caches=false`）**：Cold 总耗时 **`8.1018 s`**（偏移几何均值 **`125.88 ms`** — 较 Run 1 的 `97.884 s` 快 **`12.08×`**，Cold 总耗时已快于同机 32 核 `ClickHouse 26.12.1.1868` 的 `9.073 s` / Run 1 `9.323 s`），Hot 总耗时 **`0.1966 s`**（偏移几何均值 **`4.24 ms`**），**43/43 实时 DuckDB 1.3.0 CPU Oracle PASS**、**43/43 `FAST_ONLY`**（0 回退 / 0 子节点 / 0 缓存命中 / 0 段回退，`data_size = 24.64 GB`）。Hot 总耗时相比同机 32 核 ClickHouse（`6.780 s`）快 **`34.5×`**，快于 ClickBench 全赛道 #1 `intent-gizmosql`（`0.519 s`）**`2.64×`**、SiriusDB GH200（`1.076 s`）**`5.47×`**。同卡 24 GB 显存**常驻模式 43Q**：Cold **`2.3225 s`**、Hot **`0.2499 s`**（`4.96 ms` 偏移几何均值），峰值显存 **`17.2 GB`**、14 次无错 LRU 淘汰、**0 OOM**、`FAST_ONLY`、0 回退。
  - **云端 AMD Instinct MI300X 192 GB HBM3（`gfx942`，ROCm 7.2.4，100M `/root/hits.db`，43/43 实时 DuckDB 1.3.0 CPU Oracle PASS、43/43 `FAST_ONLY`、0 回退 / 0 子节点 / 0 缓存 / 0 段回退）**：
    - **Warm OS 页缓存（`drop_caches=false`）**：Cold 总耗时 **`6.058 s`**（偏移几何均值 **`117.51 ms`** — 较压缩前 `112.996 s` 快 **`18.7×`**），Hot 总耗时 **`0.280 s`**（偏移几何均值 **`5.87 ms`**）。
    - **真冷盘（每条查询前执行 `sync && echo 3 > /proc/sys/vm/drop_caches`，真实 NVMe-to-HBM3）**：Cold 总耗时 **`18.670 s`**（偏移几何均值 **`265.21 ms`** — 较 `112.996 s` 快 **`6.1×`**），Hot 总耗时 **`0.283 s`**（偏移几何均值 **`5.94 ms`**）。
    - **ROCm 自动化测试套件（`rocm:0`）**：**23/23 PASS**（`test_compressed_gpu_execution.py` 8/8、`test_random_sql_fuzz.py` 5/5、`test_tcr_fused_ops.py` 10/10）。
- **冷启动 `drop_caches` 评测口径说明**：非特权 WSL2 与容器环境无法写入 `/proc/sys/vm/drop_caches`（`drop_caches=false`），其冷耗时（如本地 RTX 4090 `8.1018 s` 与 MI300X Warm OS 页缓存 `6.058 s`）反映“冷进程 + 冷显存加载 + OS 页缓存”状态；特权原生 Linux 主机（如 MI300X 每条查询前执行 `sync && echo 3 > /proc/sys/vm/drop_caches`：`18.670 s`）主动清空 OS 页缓存，衡量真实端到端 NVMe-to-HBM3 冷启动耗时。所有基准报告均如实标注 `drop_caches` 口径。
- **上游 `ClickBench/random/`（`20261112`，100M 行）对决 ClickHouse（`2026-12-06`）**：30 条未见过的大模型随机 SQL × 3 次重复 × 4 并发 Worker = 90 次执行（[已校验报告](benchmarks/clickbench/results/20261206/random-vs-clickhouse-local-rtx4090.json)，`--validate-report` 通过）：
  - **TenzzaDB（RTX 4090 + 8 线程 DuckDB + `LogicalTqexSubtree`）**：总墙钟时间 **`31.054 s`**，**`90/90 ok`**（0 错误、0 超时、0 重启、0 崩溃）。
  - **对比同机 32 核 `ClickHouse 26.12.1.1868`（`49.379 s`，`90/90 ok`）**：TenzzaDB 墙钟时间快 **`1.59×`**，**`standard_gap = 0.2408`**、**`random_gap = 0.4213`**（未见随机查询偏移几何均值快 **`2.37×`**，赢下 **`23/30`** 条查询，`q022` 最高快 **`20.6×`**），**`widening = 1.75× <= 2.0×` -> `level = "production"`（`production_passes = true`，通过 Production 门禁）**！详情与 Colab A100 基线记录见 [多负载验证与基准方法](docs/benchmarks.md) 与 [官方 ClickBench 套件](benchmarks/clickbench/README.md)。

---

## 项目结构

```text
TQEX/                         # TenzzaDB 仓库根目录
├── Makefile                  # 一键 setup / build / lint / test / bench-clickbench / clean
├── tqex/                     # 公共 Python SQL API 与 `tenzza` / `tqex` 命令行工具
├── duckdb_extension/           # DuckDB 1.3.0 优化器 Hook、AST Lowerer 与无子节点执行器
│   └── src/tqex/execution/     # 持久化段读取器、RowGroupPruner、tqex_storage_stats、压缩 GPU 加载与快路径
├── native/                     # C++20 / CUDA / ROCm HIP 算子、PinnedRingPool、C ABI 与 AOT TileLang 代码生成
├── benchmarks/clickbench/      # 兼容 ClickHouse/ClickBench 的官方基准套件与 Oracle 验证器
├── notebooks/                  # Google Colab GPU 快速开始笔记本
├── scripts/ci/                 # Anti-Hack、ROCm 可移植性与 TileLang 代码生成同步检查
├── test/                       # 公共契约、CLI、CI 守卫、线程上限、随机 Fuzz 与 ClickBench 套件测试
├── test_workloads/clickbench/  # ClickBench 集成与原生 C ABI 单元测试
├── test_workloads/tpch/        # 标准 TPC-H 数据生成、22 条 SQL、Oracle 与 Stage Graph 测试
├── docs/                       # 架构、算子支持矩阵、新增算子指南、SQL 接口、基准与排障文档
└── legacy/                     # 归档的早期 Python 原型引擎（活跃代码零引用，见 legacy/README.md）
```

---

## 开发、扩展与文档

- [文档索引](docs/README.md)
- [算子支持矩阵（1-to-1 C ABI、压缩编码与快速路径参考）](docs/operator-support-matrix.md)
- [如何新增融合 GPU 算子（TileLang / HIP）](docs/extending-kernels.md)
- [系统架构](docs/architecture.md)
- [SQL 接口与状态字段](docs/sql-interface.md)
- [多负载验证与基准方法](docs/benchmarks.md)
- [官方 ClickBench 套件](benchmarks/clickbench/README.md)
- [故障排查](docs/troubleshooting.md)
- [Roadmap](docs/roadmap.md)
- [贡献指南](CONTRIBUTING.md)

TenzzaDB 由 TenzzaLab 维护，采用 [Apache License 2.0](LICENSE)。
