<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/tenzzadb-hero-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/tenzzadb-hero-light.svg">
  <img alt="TenzzaDB" src="docs/assets/tenzzadb-hero-light.svg" width="520">
</picture>

## 一行 Python，DuckDB 提速 10 倍。

**Mac、NVIDIA、AMD 通吃的 DuckDB GPU 加速。**

比 DuckDB 快 15 倍 · 比 ClickHouse 快 24 倍 · 结果分毫不差 <sup>[性能数据](#性能)</sup>

[![CI](https://github.com/TenzzaLab/TenzzaDB/actions/workflows/ci.yml/badge.svg)](https://github.com/TenzzaLab/TenzzaDB/actions/workflows/ci.yml)
[![DuckDB](https://img.shields.io/badge/DuckDB-1.3.0-facc15.svg)](pyproject.toml)
[![Python](https://img.shields.io/badge/python-3.11%2B-3b82f6.svg)](pyproject.toml)
[![GPUs](https://img.shields.io/badge/GPU-Apple%20Silicon%20%7C%20NVIDIA%20%7C%20AMD-10b981.svg)](#支持平台)
[![License](https://img.shields.io/badge/license-MITNAR--1.0-0ea5e9.svg)](LICENSE)

[官网](https://tenzzalab.github.io/tenzzadb-website/) · [文档](docs/README.md) · [性能测试](docs/benchmarks.md) · [常见问题](#常见问题) · [English](README.md)

<sub>本文是英文版 [README.md](README.md) 的中文翻译，内容以英文版为准。</sub>

</div>

TenzzaDB 用你手头现成的 GPU 跑 DuckDB SQL：Mac 里的 **Apple Silicon** GPU，或者 **NVIDIA**、**AMD** 显卡都行。它就运行在你正在用的 DuckDB 进程里。不换数据库、不改 SQL、不搬数据，调用 `tenzza.enable()` 就行。GPU 跑不了的部分自动交回原版 DuckDB，答案永远不会变。

```python
import duckdb
import tenzza

tenzza.enable()  # 此后所有 duckdb.connect() 都在 GPU 上运行

con = duckdb.connect("analytics.duckdb", read_only=True)
con.sql("SELECT region_id, SUM(amount), COUNT(*) FROM events GROUP BY region_id").show()
```

在 1 亿行的 ClickBench 上，**单张 GPU 只需 0.196 秒就能跑完全部 43 条查询：比 192 vCPU 服务器上的 DuckDB 快 15 倍、比 ClickHouse 快 7.9 倍，也比公开榜单上最快的成绩快 2.6 倍。**

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/clickbench-hot-comparison-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/clickbench-hot-comparison-light.svg">
  <img alt="ClickBench 1 亿行热跑：单卡 TenzzaDB 与公开榜单上最快的系统对比" src="docs/assets/clickbench-hot-comparison-light.svg" width="860">
</picture>
<br><sub>ClickBench，1 亿行，43 条查询，未调优。TenzzaDB 的成绩来自单张 GPU；其他系统为 ClickBench 公开榜单上各自最快的成绩，硬件见图中标注。方法与原始结果见 <a href="docs/benchmarks.md">docs/benchmarks.md</a>。</sub>
</div>

## 亮点

- **DuckDB 快 10 倍，还是那个 DuckDB。** `tenzza.enable()` 挂接 `duckdb.connect()`，返回的就是普通的 `duckdb.DuckDBPyConnection`。SQL、Arrow、Polars、pandas、ADBC 代码一行不用改。
- **你的 Mac 现在就是 GPU 数据库。** Apple Silicon 的 CPU 和 GPU 共享内存，TenzzaDB 直接用 Mac 的 GPU 跑查询，零拷贝。同一份代码在 NVIDIA、AMD 服务器上照样跑。
- **结果分毫不差，有测试兜底。** 每个 GPU 算子都与 DuckDB 1.3.0 逐行比对，NULL、NaN、并列排序和溢出也不例外。不支持的部分自动回到 DuckDB。
- **陌生查询一样快。** 在 30 条大模型生成的陌生查询上，TenzzaDB 在同一台机器上有 28 条快于 ClickHouse，几何平均快 3.0 倍。
- **直接在压缩数据上计算。** 位压缩、RLE、字典、FSST 编码的列原样传到 GPU，不解压就过滤、连接和聚合，同样的显存装下更多数据。
- **一个小小的原生库。** `libtenzza_engine.so`（macOS 上是 `.dylib`）由同一份代码构建 Metal、CUDA、ROCm 三个后端，不依赖 PyTorch、RAPIDS 或 JVM。
- **为 AI Agent 打造。** 编码和数据分析 Agent 整天在写 DuckDB SQL。加一行就让每一轮探索都更快；有自动回退兜底，奇怪的查询也不会让循环中断。

## 安装

| 平台 | 环境要求 |
| --- | --- |
| **macOS** | Apple Silicon Mac（M1 及以上）、Xcode 命令行工具、Python 3.11+ |
| **Linux + NVIDIA** | `x86_64`、CUDA 工具链、GPU `sm_75`–`sm_90`（T4、A100、RTX 4090、H20、H100 等）、Python 3.11+ |
| **Linux + AMD** | `x86_64`、ROCm、GPU `gfx90a` / `gfx942` / `gfx1100`（MI210、MI300X、MI325X、RX 7900 等）、Python 3.11+ |

```bash
git clone https://github.com/TenzzaLab/TenzzaDB.git
cd TenzzaDB
make setup   # 创建 .venv，安装 DuckDB 1.3.0 和 tenzza 包
make build   # macOS 上自动使用 Metal，Linux 上自动识别 CUDA 或 ROCm
```

没有受支持的 GPU？用 `make setup CPU=1` 构建纯 CPU 版本，所有查询都交给 DuckDB。

## 使用

### Python

```python
import duckdb
import tenzza

tenzza.enable()  # 可选参数：mode="auto" | "gpu" | "duckdb"，device="cuda:0"

con = duckdb.connect("analytics.duckdb", read_only=True)
tenzza.pin(con, "events", columns=["url", "amount"])  # 可选：把热点列常驻显存

con.sql("""
    SELECT url, COUNT(*) AS hits, SUM(amount) AS revenue
    FROM events WHERE url LIKE '%checkout%'
    GROUP BY url ORDER BY hits DESC LIMIT 5
""").show()

print(tenzza.status(con))  # 哪些算子跑在 GPU 上，哪些回退了、原因是什么

# Parquet 和 Vortex 文件可以直接查询，无需导入
duckdb.sql("SELECT status, COUNT(*) FROM read_parquet('logs/*.parquet') GROUP BY status").show()
```

### 命令行

```bash
.venv/bin/tenzza sql --database analytics.duckdb --read-only --show-status \
  --query "SELECT url, COUNT(*) AS hits FROM events GROUP BY url ORDER BY hits DESC LIMIT 5"
```

### 执行模式

| 模式 | 行为 |
| --- | --- |
| `auto`（默认） | 能在 GPU 上跑的全部交给 GPU，其余交给 DuckDB 的 CPU 引擎。 |
| `gpu` | 要求整条查询都在 GPU 上执行，否则直接报错而不回退。适合跑分和测试。 |
| `duckdb` | 原版 DuckDB，用作基线和 A/B 对照。 |

完整参数见 [SQL 接口文档](docs/sql-interface.md)。

## 性能

### 单张 GPU 跑 ClickBench

以下数字全部来自 [`benchmarks/clickbench/results/`](benchmarks/clickbench/results/) 中的结果文件，使用默认设置（`"tuned": "no"`），43 条查询的结果都与 DuckDB 一致。

| GPU（ClickBench，1 亿行，43 条查询） | 热跑 | 冷跑 | 导入 | 结果文件 |
| --- | ---: | ---: | ---: | --- |
| AMD Instinct MI325X 256 GB | **0.196 s** | 10.47 s | 14.0 s | [JSON](benchmarks/clickbench/results/20261214/digitalocean-mi325x-256gb.json) |
| NVIDIA GeForce RTX 4090 24 GB | **0.197 s** | 8.10 s ¹ | — | [JSON](benchmarks/clickbench/results/20261206/local-rtx4090-24gb.json) |
| NVIDIA H100 SXM5 80 GB | **0.291 s** | 20.39 s | 19.3 s | [JSON](benchmarks/clickbench/results/20261215/digitalocean-h100-80gb.json) |

<sub>¹ 本地工作站运行在 WSL2 上，无法清空系统页缓存，所以冷跑是在缓存已预热的情况下测的。云端的冷跑在每条查询前都清空了缓存（`drop_caches=3`）。</sub>

### 同机正面对比 ClickHouse

ClickBench 的题目早已公开，所以我们还跑 [`ClickBench/random/`](https://github.com/ClickHouse/ClickBench)：30 条引擎从未针对优化过的大模型生成查询。同一台 RTX 4090 工作站、同一份数据、当前 `main` 分支，对比 32 线程的 ClickHouse 26.12：

| 测试项 | TenzzaDB（1× RTX 4090） | ClickHouse 26.12（32 线程） | TenzzaDB |
| --- | ---: | ---: | ---: |
| ClickBench，43 条查询，热跑 | **0.307 s** | 7.321 s | **快 23.8 倍** |
| `ClickBench/random/`，30 条陌生查询 × 3，总墙钟时间 | **21.7 s** | 51.5 s | **快 2.4 倍** |
| `ClickBench/random/`，几何平均 | | | **快 3.0 倍** |
| `ClickBench/random/`，更快的查询数 | **28 / 30** | 2 / 30 | |

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/random-speedup-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/random-speedup-light.svg">
  <img alt="30 条陌生 ClickBench/random 查询上，TenzzaDB 相对 ClickHouse 的逐条加速比" src="docs/assets/random-speedup-light.svg" width="860">
</picture>
</div>

两个系统各 90 次执行全部成功，并通过了 ClickBench/random 的 production 级检查（[结果文件](benchmarks/clickbench/results/20261228/random-vs-clickhouse-local-rtx4090.json)）。TPC-H SF1 的 22 条查询全部在 GPU 上原生执行，结果与 DuckDB 一致。每个数字的复现步骤见 [docs/benchmarks.md](docs/benchmarks.md)。

## 正确性

只有答案对，快才有意义，所以我们把大部分工程精力花在证明结果正确上：

- **以 DuckDB 为准。** 每个 GPU 结果都与原版 DuckDB 1.3.0 逐行比对，包括 NULL、空字符串、NaN/Inf、重复值并列和溢出边界。
- **差分与计划模糊测试。** 自动生成的表结构和 SQL 在六种数据分布上运行：均匀、倾斜、高 NULL、空表、宽表、非有限值。
- **快路径藏不住 bug。** 设置 `TENZZA_DISABLE_SPECIALIZATIONS=1` 后，每条查询走通用算子也必须返回相同结果。
- **盲测红队。** 独立的 Agent 在看不到我们修复内容的情况下，自己造数据、出新题。每个确认的用例都永久加入 [`verification/workloads/general_bank/`](verification/workloads/general_bank/) 回归题库。
- **禁止针对跑分优化。** CI 会拒绝在生产代码中写入跑分查询、表名、列名或字面量。
- **GPU 安全。** 用 `compute-sanitizer` 做 memcheck、racecheck 和 synccheck（`make verify-gpu-safety`），另有取消查询和显存压力的混沌测试。

## 支持平台

| 平台 | 后端 | 实测硬件 |
| --- | --- | --- |
| macOS arm64，Apple Silicon | Metal（`libtenzza_engine.dylib`） | Apple M5（MacBook Air） |
| Linux x86_64 + NVIDIA（`sm_75`–`sm_90`） | CUDA（`libtenzza_engine.so`） | RTX 4090、A100、H20、H100 |
| Linux x86_64 + AMD（`gfx90a`、`gfx942`、`gfx1100`） | ROCm / HIP（`libtenzza_engine.so`） | MI300X、MI325X |
| 没有受支持 GPU 的机器 | DuckDB CPU | — |

SQL 覆盖扫描与过滤、`LIKE` 与正则、最多 16 列的 `GROUP BY`、`COUNT(DISTINCT)`、分位数、所有标准连接类型、`ORDER BY ... LIMIT`、窗口函数、集合运算、精确的 128 位 `DECIMAL`，以及直接扫描 `read_parquet` / `read_vortex`。完整清单见[算子支持矩阵](docs/operator-support-matrix.md)。

## 工作原理

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/architecture-light.svg">
  <img alt="TenzzaDB 在 DuckDB 内部的执行流程" src="docs/assets/architecture-light.svg" width="860">
</picture>
</div>

1. **由 DuckDB 规划查询。** DuckDB 照常完成解析、绑定和优化。TenzzaDB 再把整个计划或其中最重的子树交给 GPU，其余部分留在 DuckDB 的 CPU 引擎上。
2. **先定计划，再执行。** 物理计划在执行开始前就已确定。运行时只根据实测数据调整，比如剩余显存、实际行数和数据倾斜，不会边跑边试路线。
3. **通用算子优先。** 快速的通用 GPU 算子为任意查询提供性能底线。融合算子和针对编码的算子加速常见模式，但它们的结果都必须与通用算子完全相同。
4. **常驻显存的列缓存。** 压缩后的列留在显存里，配合 Zone Map、LRU 淘汰和可选的常驻固定，重复查询完全跳过数据传输。

深入了解：[架构文档](docs/architecture.md) · [如何编写新算子](docs/extending-kernels.md)。

<details>
<summary>借助编码 Agent 自进化算子</summary>
<br>

仓库内置 Agent 技能 [`.agents/skills/tenzza-evolve`](.agents/skills/tenzza-evolve/SKILL.md)。编码 Agent 可以用它分析你的负载，在隔离的工作树里编写可移植的 GPU 算子；只有通过代码检查、与 DuckDB 结果一致、在改名后的陌生 SQL 上验证通过，并且实测确实更快的算子才会被采纳。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/self-evo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/self-evo-light.svg">
  <img alt="TenzzaDB 自进化 GPU 算子优化流程" src="docs/assets/self-evo-light.svg" width="860">
</picture>

</details>

## 常见问题

**TenzzaDB 会不会给出和 DuckDB 不一样的答案？**
不会。每个 GPU 算子都以 DuckDB 1.3.0 为准，GPU 不支持的部分直接由 DuckDB 执行。详见[正确性](#正确性)。

**需要改 SQL 或者转换数据吗？**
不需要。原有 DuckDB 文件照样用同样的 SQL 查询，Parquet 和 Vortex 文件也可以直接查。

**数据比显存还大怎么办？**
列在 GPU 上保持压缩，能装下的数据远超原始大小。再大的数据会流式经过 GPU 缓存并自动淘汰，你也可以把最热的列固定在显存里。

**怎么知道哪些部分跑在了 GPU 上？**
`tenzza.status(con)` 和 `EXPLAIN ANALYZE` 会显示每个算子、耗时以及回退原因。用 `mode="gpu"` 可以让任何回退直接报错。

**支持哪个版本的 DuckDB？**
DuckDB 1.3.0，`make setup` 会自动装好。

**不用 Python 能用吗？**
可以用上面的 `tenzza sql` 命令行；或者通过 Python 连接，再把结果以 Arrow 格式交给任何工具。

## 路线图

预编译 wheel（`pip install tenzza`）与 DuckDB 社区扩展 · Apache Iceberg 与 GPUDirect Storage · GPU JSON 与向量检索 · 异步整段 JIT。详见 [docs/roadmap.md](docs/roadmap.md)。

## 参与贡献

欢迎提交 bug、性能测试报告和 PR。提交 PR 前请先运行：

```bash
make lint           # 防跑分作弊、可移植性、代码规范、代码生成同步检查
make verify-quick   # 单元、C ABI、差分和计划模糊测试（约 2 分钟）
```

设计规则见 [CONTRIBUTING.md](CONTRIBUTING.md)，提问渠道见 [SUPPORT.md](SUPPORT.md)。安全问题请按 [SECURITY.md](SECURITY.md) 私下报告。更新记录见 [CHANGELOG.md](CHANGELOG.md)。

## 许可证

原创内容采用 [MITNAR-1.0](LICENSE) 许可。允许借助 AI 进行开发；用本项目训练模型或通过 AI 复刻本项目需要另行获得许可。早期授权和例外情况见 [NOTICE](NOTICE)。版权归 TenzzaLab 所有。
