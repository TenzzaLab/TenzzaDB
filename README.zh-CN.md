<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/tenzzadb-hero-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/tenzzadb-hero-light.svg">
  <img alt="TenzzaDB" src="docs/assets/tenzzadb-hero-light.svg" width="560">
</picture>

**面向 DuckDB 的单卡 GPU 分析型 SQL 引擎。**<br/>
以原生扩展接入 DuckDB，在 NVIDIA CUDA 与 AMD ROCm 上直接运行标准 SQL，暂不支持的查询自动回退至 CPU。

[![License](https://img.shields.io/badge/license-Apache--2.0-0ea5e9.svg)](LICENSE)
[![CI](https://github.com/TenzzaLab/TenzzaDB/actions/workflows/ci.yml/badge.svg)](https://github.com/TenzzaLab/TenzzaDB/actions/workflows/ci.yml)
[![DuckDB](https://img.shields.io/badge/DuckDB-1.3.0-facc15.svg)](requirements.txt)
[![GPU](https://img.shields.io/badge/GPU-CUDA%20%7C%20ROCm-10b981.svg)](docs/architecture.md)
[![Python](https://img.shields.io/badge/python-3.11%2B-3b82f6.svg)](pyproject.toml)

[快速开始](#快速开始) · [基准测试](#基准测试) · [SQL 支持](#sql-与算子支持) · [系统架构](#系统架构) · [自进化](#自进化算子优化) · [路线图](#适用范围与路线图) · [English](README.md)

<sub>本文档为英文版 [README.md](README.md) 的简体中文译文。</sub>

</div>

---

```python
import duckdb
import tenzza

tenzza.enable()

con = duckdb.connect("analytics.duckdb", read_only=True)
con.execute("SELECT region_id, SUM(amount), COUNT(*) FROM events GROUP BY region_id").fetchall()
```

TenzzaDB 通过扩展钩子接入 DuckDB 优化器。支持的查询在零 LibTorch 生产运行时（`libtqex_rocm_fast.so`）中直接于 NVIDIA 或 AMD GPU 上执行，暂不支持的查询自动回退至 DuckDB CPU，SQL 语义保持一致。

- **沿用 `import duckdb`**：`tenzza.enable()` 会自动为标准 `duckdb.connect()` 挂载扩展，直接返回原生的 `duckdb.DuckDBPyConnection`。
- **NVIDIA 与 AMD 双平台**：同一套可移植引擎同时支持 CUDA（`sm_75`–`sm_90`：RTX 4090、H20、H100、A100）与 ROCm（`gfx90a`/`gfx942`/`gfx1100`：Instinct MI300X、MI325X）。
- **整句执行与子树卸载**：支持的查询整句在 GPU 执行；复杂查询可将重算叶子聚合与 Top-N 子树卸载到 GPU，外层计划仍由 DuckDB 完成。
- **生产级扩展稳定性**：基于 DuckDB 原生 MVCC 的可写表增量缓存失效（`INSERT`/`UPDATE`/`DELETE` 仅失效被修改表）、协作式查询中断（`con.interrupt()`）、`mode="auto"` 下显存 OOM 自动优雅回退 CPU，以及原生 `EXPLAIN` / `EXPLAIN ANALYZE` GPU 画像输出。
- **自进化 Agent Skill（`tenzza-evolve`）**：仓库内置 `.agents/skills/tenzza-evolve/SKILL.md`，让编程 Agent 针对你的业务 SQL 与本地 GPU 自动剖析热点、合成 CUDA/ROCm 算子变体，并在 DuckDB Oracle 校验通过且实测加速后交给你评审合入。
- **执行路径可观测**：通过 `tenzza.status(con)`、`tenzza.storage_stats(con)`、`EXPLAIN ANALYZE` 或 CLI `--show-status` 查看实际命中的引擎、执行层、物理算子变体与 CPU 回退计数。

## 基准测试

### ClickBench 1 亿行（43 条查询）

在官方 99,997,497 行 ClickBench 数据集上，TenzzaDB 使用默认配置（`mode="auto"`，未做专项调优）完成全部 43 条热查询，单卡 AMD MI300X 总耗时 **0.158 s**，单卡 NVIDIA RTX 4090 总耗时 **0.197 s**，单卡 NVIDIA H20 总耗时 **0.219 s**，单卡 NVIDIA H100 SXM5 总耗时 **0.223 s**，单卡 AMD MI325X 总耗时 **0.262 s**，全部 43 条结果均与 DuckDB 逐条比对一致。对比 ClickBench 官方榜成绩，单卡热查询比 192 核 ClickHouse（**1.545 s**）**快 9.8×**，比 192 核 DuckDB（**3.011 s**）**快 19×**，比 16 核云主机 DuckDB（**25.354 s**）**快 160×**。

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/clickbench-hot-comparison-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/clickbench-hot-comparison-light.svg">
  <img alt="ClickBench 1 亿行热查询总耗时对比" src="docs/assets/clickbench-hot-comparison-light.svg" width="900">
</picture>
</div>

| 系统 | 硬件配置 | 热查询 (43 条) | 平移几何均值 | 冷查询 (43 条) | 导入耗时 |
|---|---|---:|---:|---:|---:|
| **TenzzaDB** | 1× AMD Instinct MI300X 192 GB (ROCm 7.2) | **0.158 s** | **3.39 ms** | 18.67 s* | 83.88 s |
| **TenzzaDB** | 1× NVIDIA RTX 4090 24 GB (CUDA 13.1) | **0.197 s** | **4.24 ms** | **8.10 s** | |
| **TenzzaDB** | 1× NVIDIA H20 96 GB (CUDA 12.8) | **0.219 s** | **4.29 ms** | 101.76 s* | 154.89 s |
| **TenzzaDB** | 1× NVIDIA H100 SXM5 80 GB (CUDA 13.0) | **0.223 s** | **4.76 ms** | **25.76 s** | **76.40 s** |
| **TenzzaDB** | 1× AMD Instinct MI325X 256 GB (ROCm 10.0) | **0.262 s** | **5.41 ms** | **19.59 s** | **46.11 s** |
| intent-gizmosql（ClickBench #1，已调优） | AWS c8g.metal-48xl，192 vCPU | 0.519 s | 8.55 ms | 26.40 s | |
| elosdb（ClickBench #1，默认配置） | AWS c8g.metal-48xl，192 vCPU | 0.584 s | 9.73 ms | 25.75 s | 28 s |
| Sirius（ClickBench GPU #1） | Lambda GH200 96 GB | 1.075 s | 14.21 ms | 216.62 s | 22 s |
| ClickHouse | AWS c8g.metal-48xl，192 vCPU | 1.545 s | 24.21 ms | 77.26 s | 109 s |
| DuckDB | AWS c8g.metal-48xl，192 vCPU | 3.011 s | 35.05 ms | 195.45 s | 95 s |
| StarRocks | AWS c8g.metal-48xl，192 vCPU | 5.309 s | 75.95 ms | 78.80 s | 297 s |
| Apache Doris | AWS c7a.metal-48xl，192 vCPU | 5.650 s | 73.35 ms | 35.61 s | 152 s |
| Polars（Parquet） | AWS c8g.metal-48xl，192 vCPU | 5.910 s | 84.48 ms | 177.52 s | 6 s |
| Apache DataFusion（Parquet） | AWS c8g.metal-48xl，192 vCPU | 8.497 s | 129.70 ms | 173.66 s | 4 s |
| DuckDB（常规云主机） | AWS c6a.4xlarge，16 vCPU | 25.354 s | 219.11 ms | 115.08 s | 111 s |

*参考与冷查询说明*：其余参考行均取自 ClickBench 官方榜单（各引擎未调优最快成绩，仅 `intent-gizmosql` 为已调优）。`2026-12-13` 我们在两台云端旗舰 GPU 上完成了未调优零 LibTorch 的 `BENCH_DURABLE=yes` 单次全量实测（启用压缩域 GPU 执行 `COL_FIXED_COMP` / `COL_VARCHAR_NATIVE_COMP`，每条查询前执行真实冷盘 `drop_caches=3`，43/43 实时 DuckDB 1.3.0 Oracle 0 差异、0 回退）：**DigitalOcean AMD Instinct MI325X 256 GB**（ROCm 10.0，20 vCPU EPYC 9575F，[JSON](benchmarks/clickbench/results/20261213/digitalocean-mi325x-256gb.json)）取得 **`19.59 s`** 冷查询、**`0.262 s`** 热查询（平移几何均值 `5.41 ms`）与 **`46.11 s`** 冷盘导入（`23.59 GB`），**同一次运行同时超越表中所有系统的冷查询与热查询成绩**；**DigitalOcean NVIDIA H100 SXM5 80 GB**（CUDA 13.0，20 vCPU Xeon 8468，[JSON](benchmarks/clickbench/results/20261213/digitalocean-h100-80gb.json)）取得 **`0.223 s`** 热查询（平移几何均值 `4.76 ms`，比 `intent-gizmosql` 快 **2.33×**、比 `Sirius` GH200 快 **4.83×**、比 `Sirius` H100 快 **6.73×**）、**`25.76 s`** 冷查询与 **`76.40 s`** 冷盘导入（`23.77 GB`）。在 MI300X 上，启用压缩域 GPU 冷启动执行后真实冷盘 `drop_caches=3` 总耗时由压缩前基线 `113.00 s`（[JSON](benchmarks/clickbench/results/20261206/digitalocean-mi300x-192gb.json)）降至 **`18.67 s`**（热 OS 页缓存 `6.06 s`，热查询 `0.283 s`）；本地 RTX 4090（WSL2 热 OS 页缓存）冷查询降至 **`8.10 s`**、热查询 **`0.197 s`**（[JSON](benchmarks/clickbench/results/20261206/local-rtx4090-24gb.json)），冷查询快于同机 32 核 ClickHouse、热查询快 34.5×。H20 行为压缩前基线实测（[JSON](benchmarks/clickbench/results/20261206/autodl-h20-96gb.json)）。

### 泛化验证（随机未见查询、TPC-H、模糊测试）

为验证性能不局限于 ClickBench 固定 43 条查询，我们在同一台 RTX 4090 工作站上运行了上游 `ClickBench/random/`（30 条未见过的 LLM 生成查询 × 3 轮，4 并发，1 亿行），并与同机 32 核 ClickHouse 直接对比：

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/random-speedup-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/random-speedup-light.svg">
  <img alt="30 条 ClickBench/random 未见查询单条加速比分布" src="docs/assets/random-speedup-light.svg" width="900">
</picture>
</div>

| 测试集 | 实测结果 |
|---|---|
| `ClickBench/random/`（30 条未见查询，1 亿行，RTX 4090） | 总耗时 **31.05 s** vs 32 核 ClickHouse **49.38 s**（总耗时快 **1.59×**，平移几何均值快 **2.37×**，**23/30** 条查询更快，单条中位加速最高 **24.7×**，widening **1.75× ≤ 2.0×** 达成 Production PASS，0 崩溃 0 超时）· [JSON 报告](benchmarks/clickbench/results/20261206/random-vs-clickhouse-local-rtx4090.json) |
| TPC-H SF1 与 SF10 | **22 / 22** 条查询全量原生 GPU 通过（零 LibTorch 生产运行时，与 DuckDB 结果一致） |
| 随机 Schema、SQL Fuzzer 与可写表 MVCC 套件 | 任意表/列名、NULL、UTF-8、URL、并发 DML/预处理语句、查询中断与 OOM 回退场景下与 DuckDB 0 差异 |

CI 启用了静态防作弊检查、ROCm 可移植性检查与 TileLang 代码生成一致性校验，禁止引擎代码中出现任何基准测试名称、查询编号或数据集常量。本地复现：

```bash
make bench-clickbench                       # 轻量 ClickBench 冒烟基准
make bench-clickbench DB=/path/to/hits.db   # 完整 1 亿行 ClickBench 实测
```

详细测试方法与报告见 [docs/benchmarks.md](docs/benchmarks.md) 与 [benchmarks/clickbench/README.md](benchmarks/clickbench/README.md)。

## 环境与硬件要求

| 组件 | 支持范围 |
|---|---|
| 操作系统 | Linux (x86_64) |
| Python 与 DuckDB | Python 3.11+、DuckDB 1.3.0 |
| NVIDIA GPU | CUDA（`sm_75` 至 `sm_90`：Turing、Ampere、Ada Lovelace、Hopper；已在 RTX 4090、H20、H100、A100 验证） |
| AMD GPU | ROCm（`gfx90a`、`gfx942`、`gfx1100`；已在 Instinct MI300X + ROCm 7.2 与 MI325X + ROCm 10.0 验证） |
| 纯 CPU 环境 | 支持通过 `make setup CPU=1` 构建，用于开发、CI 与 CPU 回退测试 |

## 快速开始

> 本地没有 GPU 时，可以直接在 Google Colab 中打开 [`notebooks/tqex_gpu_quickstart.ipynb`](notebooks/tqex_gpu_quickstart.ipynb)。

### 1. 从源码构建

```bash
git clone https://github.com/TenzzaLab/TenzzaDB.git
cd TenzzaDB
make setup        # 纯 CPU 主机：make setup CPU=1
make build        # 自动检测本机 CUDA 或 ROCm GPU 架构（多架构打包：make build-release-fatbin）
```

### 2. 在 Python 中使用 DuckDB

先生成一个已 checkpoint 的示例数据库（或直接使用你现有的 `.duckdb` 文件）：

```python
import duckdb

con = duckdb.connect("analytics.duckdb")
con.execute("""
CREATE OR REPLACE TABLE events AS
SELECT
    CAST(i AS BIGINT)                 AS event_id,
    CAST(i % 16 AS INTEGER)           AS region_id,
    CAST((i * 37) % 10000 AS BIGINT)  AS amount,
    CASE WHEN i % 4 = 0 THEN 'https://shop.example.com/checkout/cart'
         WHEN i % 4 = 1 THEN 'https://shop.example.com/checkout/pay'
         ELSE 'https://docs.example.com/guide' END AS url
FROM range(200000) t(i);
CHECKPOINT;
""")
con.close()
```

启用 TenzzaDB 后照常调用 `duckdb.connect()` 即可：

```python
import duckdb
import tenzza

tenzza.enable()   # 可选参数 mode="auto", device="cuda:0"；调用 tenzza.disable() 可恢复原生 duckdb

con = duckdb.connect("analytics.duckdb", read_only=True)
rows = con.execute("""
    SELECT url, COUNT(*) AS hits, SUM(amount) AS revenue
    FROM events
    WHERE url LIKE '%checkout%'
    GROUP BY url
    ORDER BY hits DESC
    LIMIT 5
""").fetchall()

print(rows)
print(tenzza.status(con))   # 查看执行引擎、kernel 层级、物理变体与回退计数
```

如果不想全局 hook `duckdb.connect`，也可按单连接显式挂载或直接连接：

```python
# 显式挂载到单个 DuckDB 连接
con = duckdb.connect("analytics.duckdb", read_only=True, config={"allow_unsigned_extensions": "true"})
tenzza.load(con, mode="auto", device="cuda:0")

# 或直接打开连接（返回原生 duckdb.DuckDBPyConnection）
con = tenzza.connect("analytics.duckdb", mode="auto", device="cuda:0", read_only=True)
```

### 3. 查询 Parquet / Vortex 与显存管理（自动 LRU + 手动 Pin）

可以直接查询 Parquet、Vortex（`read_vortex(...)`）或 DuckDB 表，无需手动预热或转存。TenzzaDB 内置**统一显存 LRU 缓存**：访问过的列与行组会自动常驻显存，当显存接近预算上限时按最近最少使用策略自动淘汰；已 `CHECKPOINT` 的可写表同样可走 GPU 并在 `INSERT`/`UPDATE`/`DELETE` 时自动精确失效。

```python
import duckdb
import tenzza

tenzza.enable()

con = duckdb.connect()
print(con.execute("SELECT status, COUNT(*) FROM read_parquet('logs/*.parquet') GROUP BY status").fetchall())
```

如果某些核心热表或热列对延迟敏感、不希望被偶发大查询挤出显存，可以直接显式 Pin 到 GPU（受 `<= 80%` 显存预算保护，随时可 Unpin 交回自动 LRU 管理）：

```python
con = duckdb.connect("analytics.duckdb", read_only=True)

tenzza.pin(con, "events")                            # 将整张表常驻锁定在显存中
tenzza.pin(con, "events", columns=["url", "amount"]) # 或仅锁定指定热点列
tenzza.unpin(con, "events")                          # 解除锁定，恢复自动 LRU 淘汰
```

在纯 SQL 环境中同样支持 `CALL tenzza_pin('events')`、`CALL tenzza_pin('events', ['url', 'amount'])` 与 `CALL tenzza_unpin('events')`。

### 4. CLI 用法

```bash
.venv/bin/tenzza sql \
  --database analytics.duckdb \
  --mode auto \
  --device cuda:0 \
  --read-only \
  --format table \
  --show-status \
  --query "SELECT url, COUNT(*) AS hits FROM events WHERE url LIKE '%checkout%' GROUP BY url ORDER BY hits DESC LIMIT 5"
```

- 可用 `--file query.sql`（或 `--file -` 从标准输入读取）替代 `--query`。
- `--format` 支持 `table`、`csv`、`json`，输出至 `stdout`。
- `--show-status` 将执行摘要以 JSON 输出至 `stderr`：

```json
{
  "selected_engine": "tenzza",
  "kernel_tier": "fused",
  "cpu_fallback_executions": 0
}
```

## 执行模式与常用选项

| 模式 | 行为 | 典型场景 |
|---|---|---|
| `auto` *（默认）* | 支持的整句或重算子树走 GPU，不支持的形态或显存 OOM 时自动优雅回退至 DuckDB CPU。 | 生产与日常即席分析 |
| `gpu` | 要求整句在 GPU 执行；不支持时直接报错，绝不静默降级 CPU。 | 基准测试与严格 GPU 验证 |
| `hybrid` | 在指定 GPU 或 CPU 后端上执行整句原生计划（支持 `device="cpu"`）。 | 纯 CPU 机器与后端调试 |
| `duckdb` | 运行未改动的 DuckDB CPU 引擎。 | 性能基线与结果正确性对照 |

*（同时保留旧别名 `tqex-gpu` → `gpu`、`tqex-hybrid` → `hybrid` 以及 `import tqex` 兼容层。）*

常用配置项（Python 关键字参数 / CLI 选项）：
- `device` / `--device`：`auto`（默认，有卡优先走 GPU）、`cuda:0`（NVIDIA CUDA 与 AMD ROCm 均以 `cuda:N` 指定卡号）或 `cpu`。
- `tenzza.pin()` / `tenzza.unpin()`：在统一显存 LRU 缓存中显式锁定或释放指定热表与热点列（上限 `<= 80%` 显存预算）。
- `EXPLAIN` / `EXPLAIN ANALYZE`：在 DuckDB 原生文本或 JSON 计划中直接展示 `TenzzaDB GPU` 引擎、`operator_family`、`variant`、`gpu_kernels`、`gpu_time_ms` 与行组裁剪计数。
- `memory_limit` / `--memory-limit`：宿主机 DuckDB 内存上限（默认 `6GB`）。

## SQL 与算子支持

| 类别 | 当前 GPU 支持能力 |
|---|---|
| 扫描与过滤 | 整数/浮点/日期/时间戳/布尔列扫描、`=`、`!=`、`<`、`<=`、`>`、`>=`、`BETWEEN`、`IN`、`IS [NOT] NULL`、ZoneMap 行组裁剪、直读本地 `read_parquet`（GPU SNAPPY/LZ4 解压）与 `read_vortex` |
| 字符串 | 精确匹配、`LIKE` / `NOT LIKE` 子串与多 `%` 模式匹配、`LENGTH`、`OCTET_LENGTH`、`SUBSTRING`、字典编码、FSST 压缩与 Base-257 基数排序字符串 |
| 聚合 | `COUNT(*)`、`COUNT(col)`、`COUNT(DISTINCT col)`、`SUM`、`AVG`、`MIN`、`MAX`、`STDDEV`/`VAR`、单键与多键 `GROUP BY`（最高 16 键）、低显存基数分区 GroupBy |
| 排序与 Top-N | 通用多键混合类型 GPU `ORDER BY`、`ORDER BY ... LIMIT [OFFSET]`、分组 Top-N、无序 `LIMIT` 提前终止 |
| 连接、窗口与集合 | `INNER`、`LEFT`、`RIGHT`、`FULL`、`SEMI`、`ANTI`、`MARK`、`SINGLE`、`EXISTS` 连接（最高 8 表链式探测）、`CASE` 与字节码 VM 表达式、精确 128-bit `DECIMAL`（通过全部 22 条 TPC-H 查询）、`ROW_NUMBER`/`RANK`/`DENSE_RANK`/`LAG`/`LEAD` 与分区累计窗口聚合、`UNION`/`INTERSECT`/`EXCEPT`（`ALL`） |
| 复杂查询（`mode="auto"`） | 统一自底向上 `FragmentPushdown` 将叶子源与流式重算片段卸载至 GPU，外层计划由 DuckDB CPU 完成 |
| 生产稳定性 | 可写表 MVCC 增量缓存失效、协作式 `con.interrupt()` / HTTP 超时中断、`mode="auto"` 显存 OOM 回退 CPU、原生 `EXPLAIN ANALYZE` GPU 画像 |
| 暂不支持的形态 | 自动回退至 DuckDB 1.3.0 CPU 执行，结果与原生 DuckDB 一致 |

完整逐算子与 C ABI 清单见 [docs/operator-support-matrix.md](docs/operator-support-matrix.md)。

## 系统架构

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/architecture-light.svg">
  <img alt="TenzzaDB 在 DuckDB 内的执行管线" src="docs/assets/architecture-light.svg" width="900">
</picture>
</div>

1. **DuckDB 优化器扩展钩子与 `FragmentPushdown`**：SQL 解析、绑定、元数据查询与逻辑优化仍由 DuckDB 完成；TenzzaDB 通过 `KernelRegistry` 在逻辑计划之后介入，决定走整句 GPU 执行、部分片段 GPU 卸载还是交回 DuckDB CPU。
2. **零 LibTorch AOT 编译的跨厂商 GPU 算子**：三层执行架构（压缩域原生快核、28 个 AOT TileLang `.cu`/`.hip` 模板与表达式字节码 VM、CUB/rocPRIM 可组合关系原语）提前编译为单一可移植 `libtqex_rocm_fast.so`，原生支持 CUDA 与 ROCm（无单次查询 JIT 或 Python 调度开销）。
3. **统一显存列存缓存（LRU + Pin + MVCC 一致性）**：访问过的列与行组以紧凑压缩定长列（`COL_FIXED_COMP`，含 min/max ZoneMap）及字典/FSST 压缩字符串（`COL_VARCHAR_NATIVE_COMP`）形式常驻显存；显存不足时按 LRU 自动淘汰，显式 Pin 的热表/热列免疫常规淘汰，DML 写入仅精确失效受影响表。

更多内部设计见 [docs/architecture.md](docs/architecture.md)。

## 自进化算子优化

TenzzaDB 内置了一个开箱即用的 Agent Skill（`.agents/skills/tenzza-evolve/SKILL.md`），可直接交给 Claude Code、Codex、Antigravity 等编程 Agent，针对你自己的 SQL 负载与本机 GPU 自动进化出更快的算子实现。

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/self-evo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/self-evo-light.svg">
  <img alt="TenzzaDB 自进化 GPU 算子优化闭环" src="docs/assets/self-evo-light.svg" width="900">
</picture>
</div>

### 上手示例：以 TPC-H 为例

**1. 准备测试库并跑一遍基线**（以 TPC-H SF10 为例，实际使用时替换为你的 `.duckdb` 数据库即可）：

```bash
.venv/bin/python -m test_workloads.tpch.prepare_tpch \
  --database tpch-sf10.duckdb \
  --scale-factor 10

.venv/bin/python -m test_workloads.tpch.verify_tpch \
  --database tpch-sf10.duckdb \
  --mode gpu \
  --device cuda:0
```

**2. 在编程 Agent 中调用 `tenzza-evolve` Skill：**

```text
使用 tenzza-evolve skill（.agents/skills/tenzza-evolve/SKILL.md），剖析
tpch-sf10.duckdb 并在我的本地 GPU 上针对头号瓶颈进化出更快的 GPU 算子。
```

**3. Skill 会在交付分支前自动完成以下闭环：**

- 通过 `scripts/evolve/profile_workload.py` 定位耗时算子热点，在隔离 Git worktree 中合成可移植的 CUDA/ROCm 算子候选并注册进 `KernelRegistry`。
- 用数据倾斜、NULL、NaN/Inf、超长字符串等边界条件做红队攻击，将发现的缺陷最小化后永久写入回归测试集。
- 严格从未经修改的可信主仓执行 `scripts/evolve/verify_candidate.py`，依次过 4 道门禁：CUDA/ROCm 构建与静态检查、DuckDB Oracle 差分校验、未见重命名 SQL 泛化命中校验（禁止硬编码或强制开关），以及真实 GPU 加速且既有套件零回退。
- 禁止候选补丁修改 CI 守卫、校验脚本、DuckDB 源码或既有测试；淘汰分支自动清理，最终只把验通并实测加速的单个分支交给你做 `git diff` 审核合入。

## 适用范围与路线图

**当前边界**
- 专注单机单卡加速（不含多卡并行或分布式集群）。
- 显式 Pin 占用的显存上限为显存缓存预算的 `80%`；超出显存容量的数据集通过 LRU 缓存自动流式换入换出。

**开发路线图**
- **行组级细粒度增量失效**：将表级 DML 缓存失效进一步细化到仅失效变更行组。
- **更广的原生 GPU 覆盖**：支持更多窗口帧模式（`GROUPS` / 有界滑动窗口）、不依赖 `libnvcomp` 的内置 GPU ZSTD 解压，以及更广泛的跨片段混合 CPU-GPU 流水线。
- **`aarch64` 硬件验证**：在 ARM64 Linux / Grace Hopper GH200 服务器上完成端到端实测验证。
- **打包与生态分发**：提供预编译 Python wheel（`pip install tenzza`），并接入 DuckDB Community Extensions（`INSTALL tenzza FROM community; LOAD tenzza;`）。

完整进展跟踪见 [docs/roadmap.md](docs/roadmap.md)。

## 开发与参与贡献

```bash
make lint               # 防作弊静态检查、ROCm 可移植性检查与 TileLang 代码生成一致性校验
make test               # 原生 C ABI 测试与 Python 核心测试套件
make verify-packaging   # 可移植 $ORIGIN RPATH、零 LibTorch 隔离与导出 C ABI 校验
```

- 贡献指南：[CONTRIBUTING.md](CONTRIBUTING.md)
- 编写同时支持 CUDA 与 ROCm 的算子：[docs/extending-kernels.md](docs/extending-kernels.md)
- 更多文档：[SQL 接口说明](docs/sql-interface.md) · [故障排查](docs/troubleshooting.md) · [文档总目录](docs/README.md)
- 项目规范：[SUPPORT.md](SUPPORT.md) · [SECURITY.md](SECURITY.md) · [CHANGELOG.md](CHANGELOG.md) · [CITATION.cff](CITATION.cff)

<details>
<summary>引用（BibTeX）</summary>

```bibtex
@software{tenzzadb2026,
  title   = {TenzzaDB: A Portable Single-GPU Analytical SQL Engine for DuckDB},
  author  = {{TenzzaLab}},
  year    = {2026},
  url     = {https://github.com/TenzzaLab/TenzzaDB},
  license = {Apache-2.0}
}
```

</details>

## 许可证

采用 [Apache License 2.0](LICENSE) 开源许可。Copyright TenzzaLab.
