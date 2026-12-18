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

[官网](https://tenzzalab.github.io/tenzzadb-website/) · [快速开始](#快速开始) · [SQL 支持](#sql-与算子支持) · [系统架构](#系统架构) · [自进化](#自进化算子优化) · [路线图](#适用范围与路线图) · [English](README.md)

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

TenzzaDB 通过扩展钩子接入 DuckDB 优化器，在零 LibTorch 生产运行时（`libtqex_rocm_fast.so`）中直接于 NVIDIA 或 AMD GPU 执行分析型 SQL；暂不支持的查询透明回退至 DuckDB CPU，语义完全一致。

- **沿用 `import duckdb`**：`tenzza.enable()` 无感挂载至标准 `duckdb.connect()`，直接返回原生的 `duckdb.DuckDBPyConnection`。
- **NVIDIA 与 AMD 双平台**：同一套可移植引擎覆盖 CUDA（`sm_75`–`sm_90`）与 ROCm（`gfx90a`/`gfx942`/`gfx1100`），在 `mode="auto"` 下显存 OOM 自动优雅回退 CPU。
- **整句执行与子树卸载**：支持整句 GPU 执行与复杂查询的重算叶子聚合/Top-N 子树卸载，支持可写表增量 MVCC 缓存失效与协作式 `con.interrupt()` 中断。
- **自进化 Agent Skill（`tenzza-evolve`）**：内置 [`.agents/skills/tenzza-evolve/SKILL.md`](.agents/skills/tenzza-evolve/SKILL.md)，让编程 Agent 针对你的业务 SQL 自动剖析热点、合成更快算子并通过 DuckDB 正确性校验。

## 快速开始

**环境要求：** Linux `x86_64` · Python `3.11+` · DuckDB `1.3.0` · NVIDIA CUDA（`sm_75`–`sm_90`：RTX 4090、H20、H100、A100）或 AMD ROCm（`gfx90a`/`gfx942`/`gfx1100`：MI300X、MI325X）· 纯 CPU 主机可通过 `make setup CPU=1` 开发测试。

> 本地没有 GPU？可直接在 Google Colab 打开 [`notebooks/tqex_gpu_quickstart.ipynb`](notebooks/tqex_gpu_quickstart.ipynb)。

### 1. 从源码构建

```bash
git clone https://github.com/TenzzaLab/TenzzaDB.git
cd TenzzaDB
make setup        # 纯 CPU 主机请使用：make setup CPU=1
make build        # 自动检测本机 CUDA / ROCm 架构（多架构发布包：make build-release-fatbin）
```

### 2. 在 Python 中查询 DuckDB、Parquet 或 Vortex

TenzzaDB 通过**统一显存 LRU 缓存**自动管理访问过的列（支持直查 `read_parquet` / `read_vortex` 及可写 DuckDB 表的按表增量 MVCC 失效）；对延迟敏感的热表或热列可显式固定（安全上限 `<= 80%` 显存预算）：

```python
import duckdb
import tenzza

tenzza.enable()   # 可选参数：mode="auto", device="cuda:0"；调用 tenzza.disable() 可恢复原生 duckdb

# 查询 DuckDB 数据库（并查看执行遥测）
con = duckdb.connect("analytics.duckdb", read_only=True)
tenzza.pin(con, "events", columns=["url", "amount"])  # 可选：显式固定热列（tenzza.unpin 释放）
rows = con.execute("""
    SELECT url, COUNT(*) AS hits, SUM(amount) AS revenue
    FROM events WHERE url LIKE '%checkout%'
    GROUP BY url ORDER BY hits DESC LIMIT 5
""").fetchall()
print(rows, tenzza.status(con))

# 或零预载直接查询 Parquet / Vortex 文件
con_mem = duckdb.connect()
print(con_mem.execute("SELECT status, COUNT(*) FROM read_parquet('logs/*.parquet') GROUP BY status").fetchall())
```

<details>
<summary>示例数据库生成脚本、单连接挂载与 SQL 固定语法</summary>

```python
# 生成示例 checkpointed 数据库
import duckdb

con = duckdb.connect("analytics.duckdb")
con.execute("""
CREATE OR REPLACE TABLE events AS
SELECT
    CAST(i AS BIGINT) AS event_id,
    CAST(i % 16 AS INTEGER) AS region_id,
    CAST((i * 37) % 10000 AS BIGINT) AS amount,
    CASE WHEN i % 4 = 0 THEN 'https://shop.example.com/checkout/cart'
         WHEN i % 4 = 1 THEN 'https://shop.example.com/checkout/pay'
         ELSE 'https://docs.example.com/guide' END AS url
FROM range(200000) t(i);
CHECKPOINT;
""")
con.close()
```

```python
# 仅在单个连接上加载（不全局 Hook duckdb.connect）
con = duckdb.connect("analytics.duckdb", read_only=True, config={"allow_unsigned_extensions": "true"})
tenzza.load(con, mode="auto", device="cuda:0")

# 或单行辅助函数，同样返回原生 duckdb.DuckDBPyConnection
con = tenzza.connect("analytics.duckdb", mode="auto", device="cuda:0", read_only=True)
```

在 SQL 中同样支持 `CALL tenzza_pin('events')`、`CALL tenzza_pin('events', ['url', 'amount'])` 与 `CALL tenzza_unpin('events')`。

</details>

### 3. 命令行（CLI）

```bash
.venv/bin/tenzza sql --database analytics.duckdb --read-only --format table --show-status \
  --query "SELECT url, COUNT(*) AS hits FROM events WHERE url LIKE '%checkout%' GROUP BY url ORDER BY hits DESC LIMIT 5"
```

支持 `--file query.sql`（`-` 从标准输入读取）、`--format table|csv|json` 以及 `--show-status`（向 `stderr` 输出执行遥测 JSON）。

### 执行模式

| 模式 | 行为 | 适用场景 |
|---|---|---|
| `auto` *（默认）* | 支持的查询或重算子树自动走 GPU；不支持的形态或显存 OOM 时平滑回退 DuckDB CPU。 | 生产环境与即席 SQL |
| `gpu` | 强制整句在 GPU 执行；遇到不支持的形态直接报错而不回退 CPU。 | 基准测试与严格 GPU 验证 |
| `hybrid` | 在指定 GPU 或 CPU 后端运行整句原生计划（支持 `device="cpu"`）。 | 纯 CPU 主机与后端调试 |
| `duckdb` | 运行未修改的 DuckDB CPU 引擎。 | 基线对比与正确性校验 |

常用选项：`device`（`auto`、NVIDIA/AMD 通用 `cuda:0` 或 `cpu`）、`memory_limit`（默认 `6GB`）、`EXPLAIN` / `EXPLAIN ANALYZE`（直接输出 GPU 算子与耗时画像），并保留 `import tqex`、`tqex-gpu`、`tqex-hybrid` 等旧别名。完整接口见 [docs/sql-interface.md](docs/sql-interface.md)。

## SQL 与算子支持

| 类别 | 当前已支持的 GPU 加速能力 |
|---|---|
| 扫描与过滤 | 数值/日期/时间戳/布尔扫描、比较运算、`BETWEEN`、`IN`、`IS [NOT] NULL`、ZoneMap 行组剪枝、本地直查 `read_parquet`（SNAPPY/LZ4 GPU 解压）与 `read_vortex` |
| 字符串 | 等值比较、`LIKE` / `NOT LIKE`（子串与多 `%`）、`LENGTH`、`OCTET_LENGTH`、`SUBSTRING`、字典 / FSST / DICT_FSST 与 Base-257 基数字符串 |
| 聚合 | `COUNT(*)`、`COUNT(col)`、`COUNT(DISTINCT col)`、`SUM`、`AVG`、`MIN`、`MAX`、`STDDEV`/`VAR`、最多 16 键 `GROUP BY`、紧显存基数分区 GroupBy |
| 排序与 Limit | 无界多键混合类型 `ORDER BY`、`ORDER BY ... LIMIT [OFFSET]`、分组 Top-N、无序 `LIMIT` 提前终止 |
| 连接、窗口与集合运算 | `INNER`/`LEFT`/`RIGHT`/`FULL`/`SEMI`/`ANTI`/`MARK`/`SINGLE`/`EXISTS` 连接（最高 8 路链式）、`CASE` 与字节码 VM 表达式、128 位精确 `DECIMAL`、`ROW_NUMBER`/`RANK`/`DENSE_RANK`/`LAG`/`LEAD`/累计窗口、`UNION`/`INTERSECT`/`EXCEPT`（含 `ALL`） |
| 复杂查询（`mode="auto"`） | 自底向上 `FragmentPushdown` 将可卸载的叶子扫描与流式片段交给 GPU，外层计划由 DuckDB 完成 |

详尽算子与 C ABI 参考见 [docs/operator-support-matrix.md](docs/operator-support-matrix.md)。

## 系统架构

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/architecture-light.svg">
  <img alt="TenzzaDB 在 DuckDB 内的执行流水线" src="docs/assets/architecture-light.svg" width="900">
</picture>
</div>

1. **DuckDB 优化器钩子与 `FragmentPushdown`**：由 DuckDB 完成解析、绑定与逻辑优化，TenzzaDB 经 `KernelRegistry` 路由至整句 GPU、子树片段 GPU 卸载或原版 DuckDB CPU。
2. **零 LibTorch AOT 可移植 GPU 算子**：压缩域极速算子、28 个 AOT TileLang `.cu`/`.hip` 模板 + 表达式字节码 VM、CUB/rocPRIM 可组合关系原语三层架构，预编译为单一 `libtqex_rocm_fast.so` 同时覆盖 CUDA 与 ROCm。
3. **统一显存列缓存**：以压缩定长（`COL_FIXED_COMP` + ZoneMap）与压缩字符串（`COL_VARCHAR_NATIVE_COMP`）格式缓存列数据，自动 LRU 淘汰、支持显式固定，并在 DML 时按表增量失效。

深入阅读：[docs/architecture.md](docs/architecture.md)。

## 自进化算子优化

TenzzaDB 内置 [`.agents/skills/tenzza-evolve/SKILL.md`](.agents/skills/tenzza-evolve/SKILL.md)，让编程 Agent（Claude Code、Codex、Antigravity 等）针对你的业务负载与本机 GPU 自动优化算子。

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/self-evo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/self-evo-light.svg">
  <img alt="TenzzaDB 自进化 GPU 算子优化闭环" src="docs/assets/self-evo-light.svg" width="900">
</picture>
</div>

**TPC-H SF10 示例**（可替换为任意业务 `.duckdb` 文件）：

```bash
.venv/bin/python -m test_workloads.tpch.prepare_tpch --database tpch-sf10.duckdb --scale-factor 10
.venv/bin/python -m test_workloads.tpch.verify_tpch  --database tpch-sf10.duckdb --mode gpu --device cuda:0
```

随后向你的编程 Agent 下达指令：

```text
使用 tenzza-evolve skill（.agents/skills/tenzza-evolve/SKILL.md）剖析
tpch-sf10.duckdb，并针对我本机 GPU 上的首要瓶颈进化出更快的 GPU 算子。
```

- 自动剖析热点（`scripts/evolve/profile_workload.py`）并在隔离的 Git worktree 中编写 CUDA/ROCm 可移植候选算子。
- 主动红队构造边界用例（数据倾斜、NULL、NaN/Inf、超长字符串）并将最小复现永久固化进回归测试。
- 由只读信任基验证器（`scripts/evolve/verify_candidate.py`）把关 4 道门禁：构建与防作弊 Lint、DuckDB 一致性、未见改名 SQL 泛化以及真实 GPU 加速，通过后保留单个分支供你审阅。

## 适用范围与路线图

- **当前边界**：单机单卡执行；超出显存的数据集通过 LRU 缓存自动流式换入换出（显式固定上限 `<= 80%`）。
- **路线图**：按 RowGroup 粒度的增量 DML 失效 · 更广泛的滑动窗口（`GROUPS` / `n PRECEDING`）与内置 GPU ZSTD 解压 · `aarch64` / Grace Hopper GH200 实机验证 · 预编译 Python Wheel（`pip install tenzza`）与签名 DuckDB 社区扩展（`INSTALL tenzza FROM community`）。

完整追踪列表见 [docs/roadmap.md](docs/roadmap.md)。

## 开发与贡献

```bash
make lint               # 静态防作弊、ROCm 可移植性与 TileLang 代码生成一致性检查
make test               # 原生 C ABI 测试与 Python 测试套件
make verify-packaging   # 可移植 $ORIGIN RPATH、零 LibTorch 隔离与 ABI 符号检查
```

- 贡献与算子开发指南：[CONTRIBUTING.md](CONTRIBUTING.md) · [docs/extending-kernels.md](docs/extending-kernels.md)
- 更多文档：[SQL 接口](docs/sql-interface.md) · [故障排查](docs/troubleshooting.md) · [文档总览](docs/README.md)
- 项目政策：[SUPPORT.md](SUPPORT.md) · [SECURITY.md](SECURITY.md) · [CHANGELOG.md](CHANGELOG.md) · [CITATION.cff](CITATION.cff)

<details>
<summary>引用格式（BibTeX）</summary>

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
