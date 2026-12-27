<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/tenzzadb-hero-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/tenzzadb-hero-light.svg">
  <img alt="TenzzaDB" src="docs/assets/tenzzadb-hero-light.svg" width="560">
</picture>

**一行 Python 让 DuckDB SQL 提速 10x+ ——零改写、零迁移。**<br/>
顺手用起你闲置的 **NVIDIA**、**AMD** 或*（即将支持的）***Apple** GPU，为分析师与本地 AI Agent 提供毫秒级 Parquet 与本地数据分析——纯原生 C++、与 DuckDB 结果完全一致。

[![License](https://img.shields.io/badge/license-MITNAR--1.0-0ea5e9.svg)](LICENSE)
[![CI](https://github.com/TenzzaLab/TenzzaDB/actions/workflows/ci.yml/badge.svg)](https://github.com/TenzzaLab/TenzzaDB/actions/workflows/ci.yml)
[![DuckDB](https://img.shields.io/badge/DuckDB-1.3.0-facc15.svg)](pyproject.toml)
[![GPUs](https://img.shields.io/badge/GPUs-NVIDIA%20%7C%20AMD%20%7C%20Apple%20Silicon-10b981.svg)](docs/architecture.md)
[![Runtime](https://img.shields.io/badge/Runtime-Pure%20Native%20C%2B%2B%20%7C%20Zero%20Heavy%20Deps-6366f1.svg)](docs/architecture.md)
[![Python](https://img.shields.io/badge/python-3.11%2B-3b82f6.svg)](pyproject.toml)

[官网](https://tenzzalab.github.io/tenzzadb-website/) · [快速开始](#快速开始) · [为什么选择 TenzzaDB](#为什么选择-tenzzadb) · [SQL 支持](#sql-与算子支持) · [系统架构](#系统架构) · [自进化](#自进化算子优化) · [路线图](#适用范围与路线图) · [English](README.md)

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

- **沿用 `import duckdb`**：`tenzza.enable()` 直接挂载原生 `duckdb.connect()` 并返回标准 `duckdb.DuckDBPyConnection`，现有 SQL、Parquet、Arrow、Polars 与 ADBC 流程无需改动。
- **利用已有闲置显卡**：现已原生支持 NVIDIA（`sm_75`–`sm_90`）与 AMD（`gfx90a`/`gfx942`/`gfx1100`）GPU，Apple Silicon Mac（Metal）位于 v2 活跃路线图。
- **自动回退 CPU，结果完全一致**：默认 `mode="auto"` 下，暂不支持的查询形态或显存压力会自动平滑回退原版 DuckDB CPU，语义严格一致。
- **顺手加速本地 AI Agent**：Claude Code、Codex、Antigravity、Cursor 等本地 Agent 排查日志、分析评测集与 Parquet 数据时本来就在写 DuckDB SQL；加一行 `tenzza.enable()` 或调用 `tenzza sql --show-status` 即可显著压缩多轮探索耗时，且不怕 Agent 生成的复杂 SQL 报错。

<details>
<summary>可选：给本地 Agent 用的 3 行 <code>AGENTS.md</code> / <code>CLAUDE.md</code> 配置片段</summary>

```markdown
分析本地大型 DuckDB / Parquet / Vortex 数据时，在 `duckdb.connect()` 前加一行 `import tenzza; tenzza.enable()`
（或运行 `tenzza sql --show-status`），即可将扫描、正则过滤、Join 与聚合自动卸载到本机 GPU，
遇到暂不支持的 SQL 自动无损回退 DuckDB CPU。
```

</details>

---

## 快速开始

**环境要求：** Linux `x86_64` · Python `3.11+` · DuckDB `1.3.0` · NVIDIA（`sm_75`–`sm_90`：RTX 4090、A100、H20、H100）或 AMD（`gfx90a`/`gfx942`/`gfx1100`：MI300X、MI325X）GPU · 纯 CPU 主机可通过 `make setup CPU=1` 开发测试 · *（macOS `arm64` / Apple Silicon Metal 后端开发中）*。

### 1. 从源码构建

```bash
git clone https://github.com/TenzzaLab/TenzzaDB.git
cd TenzzaDB
make setup        # 纯 CPU 主机请使用：make setup CPU=1
make build        # 自动检测本机 CUDA / ROCm 架构（多架构发布包：make build-release-fatbin）
```

### 2. 在 Python 中查询 DuckDB、Parquet 或 Vortex

访问过的列由**统一显存 LRU 缓存**自动管理（支持直查 `read_parquet` / `read_vortex` 及可写 DuckDB 表的增量 MVCC 失效）；热表或热列可显式固定（安全上限 `<= 80%` 显存预算）：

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
| --- | --- | --- |
| `auto` *（默认）* | 支持的查询或重算子树自动走 GPU；不支持的形态或显存紧张时平滑回退 DuckDB CPU。 | 生产环境与即席 SQL |
| `gpu` | 强制整句在 GPU 执行；遇到不支持的形态直接报错而不回退 CPU。 | 基准测试与严格 GPU 验证 |
| `duckdb` | 运行未修改的 DuckDB CPU 引擎。 | 基线对比与正确性校验 |

常用选项：`device`（`auto`、`cuda:0`、`gpu:0` 或 `cpu`）、`EXPLAIN` / `EXPLAIN ANALYZE`（输出 GPU 算子与耗时画像）。完整接口见 [docs/sql-interface.md](docs/sql-interface.md)。

---

## 为什么选择 TenzzaDB

多数 GPU 分析引擎要求迁移至独立服务端、把 SQL 改写为 DataFrame API，或绑定单一显卡厂商。TenzzaDB 选择了更务实的工程取舍：

1. **进程内 DuckDB 扩展**：直接运行在 DuckDB 连接内部，无独立数据库常驻服务，原样兼容 `.arrow()`、Polars、ADBC、Parquet 与 Vortex。
2. **压缩列不解压直算**：紧凑编码列（`Bitpack` / `RLE` / `FSST` / `LocalDict` / `TransientDict`）直接过 PCIe，并在 GPU 上面向压缩/字典数据直接完成过滤、变换与聚合，全链路留在卡内执行，避免 CPU↔GPU 来回拷贝。
3. **跨硬件纯原生 C++ 运行时**：单一自包含动态库（`libtenzza_engine.so`）覆盖 NVIDIA CUDA 与 AMD ROCm，零重型运行时依赖；12 头文件纯 C ABI 与统一内存友好边界同样面向即将到来的 Apple Silicon Metal（`libtenzza_engine.dylib`）。
4. **高性能通用下限与严格正确性验证**：结合高性能通用 GPU 算子（无循环 CUB/rocPRIM 原语 + 微瓦片字节码 VM）、编码感知算子融合（`TinyAlu`、`ZeroMat`、`L2Radix`、SWAR 字符串核）、离线 TileLang 与规划中的纯 C++ 异步 JIT；CI 内置防作弊静态检查与数万条差分、计划模糊及混沌回归测试。
5. **开放湖仓与自进化内核**：直查 DuckDB、Parquet 与 Vortex（路线图含 Apache Iceberg、GPUDirect Storage 与 GPU 向量检索），并内置 `tenzza-evolve` Skill 支持按业务负载自动优化通用算子。

### 横向对比

| 能力维度 | **TenzzaDB** | 原版 DuckDB | RAPIDS / cuDF | 独立 GPU 数据库 |
| --- | --- | --- | --- | --- |
| **接入方式** | 1 行 DuckDB 扩展（`tenzza.enable()`） | 进程内嵌入式 | 独立 DataFrame / Polars API | 独立服务端集群 |
| **GPU 硬件** | **NVIDIA + AMD** *（规划 Apple Silicon）* | 仅 CPU | 仅 NVIDIA | 以 NVIDIA 为主 |
| **运行时体积** | **纯原生 C++ 动态库（零重型依赖）** | 单一二进制 | 较重 CUDA / Python 栈 | 重型 JVM / C++ 服务 |
| **压缩列不解压直算** | **支持**（Bitpack / RLE / FSST / 字典） | CPU 压缩执行 | 以平铺/先解压为主 | 部分支持 |
| **超显存 / 未覆盖 SQL** | **流式 / LRU 淘汰 + DuckDB 回退** | 落盘 Spill | 易 OOM / 部分回退 | 较严格 SQL 子集 |
| **开放格式与零拷贝** | **DuckDB / Parquet / Vortex** *（规划 Iceberg）* + `.arrow()` | 支持 | Parquet / Arrow | 以自有存储为主 |

### 适用场景

为低并发报表专门常驻昂贵显卡通常不划算，TenzzaDB 最适合 GPU 本已存在或负载持续充足的场景：

- **本地已有闲置 GPU**：开发工作站、AI 研发机以及*（支持 Metal 后的）* Apple Silicon Mac，在本地分析 Parquet / DuckDB 或运行本地 Agent 时零额外硬件成本顺手加速。
- **弹性 GPU 池与 AI 数据预处理**：无状态直查 Parquet / Vortex / Iceberg + 快速冷启动，借用 Kubernetes 推理集群的潮汐空闲卡跑 SQL 清洗、去重、正则过滤、Join 与向量过滤。
- **持续高吞吐分析**：广告归因、量化回测、可观测性与多用户看板等高负载场景，单卡替代多台分布式 CPU 节点并省去跨节点 Shuffle 开销。

可复现、零调优（`"tuned": "no"`）的 ClickBench 100M 与随机 SQL 基准见 [docs/benchmarks.md](docs/benchmarks.md) · [benchmarks/clickbench/README.md](benchmarks/clickbench/README.md)。

---

## SQL 与算子支持

| 类别 | GPU 加速能力 |
| --- | --- |
| **扫描与过滤** | 数值/日期/时间戳/布尔扫描、比较运算、`BETWEEN`、`IN`、`IS [NOT] NULL`、ZoneMap 行组剪枝、直查 `read_parquet`（SNAPPY/LZ4 GPU 解压）与 `read_vortex` |
| **字符串与正则** | 等值比较、`LIKE` / `NOT LIKE`（子串与多 `%`）、正则预过滤与 NFA 匹配、`LENGTH`、`OCTET_LENGTH`、`SUBSTRING`、`LOWER`/`UPPER`、字典 / FSST / DICT_FSST 与 Base-257 基数字符串 |
| **聚合** | `COUNT(*)`、`COUNT(col)`、`COUNT(DISTINCT col)`、`SUM`、`AVG`、`MIN`、`MAX`、`STDDEV`/`VAR`/`CORR`、`QUANTILE`、最多 16 键 `GROUP BY`、`L2Radix` 高基数分组与位图去重 |
| **排序与 Limit** | 无界多键混合类型 `ORDER BY`、`ORDER BY ... LIMIT [OFFSET]`、分组 Top-N、延迟物化 `TOP_N` over `JOIN`、无序 `LIMIT` 提前终止 |
| **连接、窗口与集合运算** | `INNER`/`LEFT`/`RIGHT`/`FULL`/`SEMI`/`ANTI`/`MARK`/`SINGLE`/`EXISTS` 连接（最高 8 路链式）、`TinyAlu` + 字节码 VM 表达式、128 位精确 `DECIMAL`、`ROW_NUMBER`/`RANK`/`DENSE_RANK`/`LAG`/`LEAD`/累计窗口、`UNION`/`INTERSECT`/`EXCEPT`（含 `ALL`） |
| **复杂计划（`mode="auto"`）** | 自底向上 `FragmentPushdown` 将可卸载的叶子扫描与流式片段交给 GPU，外层计划由 DuckDB 完成 |

完整算子与 C ABI 参考见 [docs/operator-support-matrix.md](docs/operator-support-matrix.md)。

---

## 系统架构

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/architecture-light.svg">
  <img alt="TenzzaDB 在 DuckDB 内的执行流水线" src="docs/assets/architecture-light.svg" width="900">
</picture>
</div>

1. **DuckDB 优化器钩子与 GPU 感知规划**：由 DuckDB 完成解析、绑定与逻辑优化，TenzzaDB 经 12 头文件纯 C ABI 路由至整句 GPU、子树片段卸载或原版 DuckDB CPU。
2. **四重可移植计算引擎（纯原生 C++、零重型依赖）**：
   - *第一重 — 通用算子*：无循环 CUB/rocPRIM 张量原语 + 微瓦片字节码 VM，保障稳健的通用性能下限；
   - *第二重 — 压缩列直算与正交融合*：`TinyAlu`、`FixedCompCursor`、`TransientDict`、`L2Radix`、`ZeroMat` 星型连接与 SWAR 字符串核；
   - *第三重 — 构建期离线 AOT（TileLang）*：密集块/向量核离线生成纯 `.cu`/`.hip`，CI 字节级校验；
   - *第四重 — 运行期纯 C++ 异步 JIT（`NVRTC`/`hipRTC`，v2 路线图）*：不阻塞冷跑，后台异步编译深嵌套长尾表达式。
3. **统一显存管理与压缩列存底座**：紧凑定长与字符串编码配合 ZoneMap、LRU 显存仲裁、显式固定以及协作式 `con.interrupt()` 中断。

深入阅读：[docs/architecture.md](docs/architecture.md)。

---

## 自进化算子优化

TenzzaDB 内置 [`.agents/skills/tenzza-evolve/SKILL.md`](.agents/skills/tenzza-evolve/SKILL.md)，支持编程 Agent（Claude Code、Codex、Antigravity 等）按业务负载自动剖析热点并演进可移植 GPU 算子。

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/self-evo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/self-evo-light.svg">
  <img alt="TenzzaDB 自进化 GPU 算子优化闭环" src="docs/assets/self-evo-light.svg" width="900">
</picture>
</div>

- 自动剖析热点（`scripts/evolve/profile_workload.py`）并在隔离的 Git worktree 中编写 CUDA/ROCm 可移植候选算子。
- 主动红队构造边界用例（数据倾斜、NULL、NaN/Inf、超长字符串）并将最小复现固化进回归测试。
- 由信任基验证器（`scripts/evolve/verify_candidate.py`）把关构建与防作弊 Lint、DuckDB 一致性、未见改名 SQL 泛化与实测 GPU 加速。

---

## 适用范围与路线图

- **当前边界**：Linux `x86_64` 单机单卡 DuckDB 扩展（NVIDIA & AMD GPU）；超出显存的数据集通过统一缓存自动流式换入换出与优雅回退。
- **v2 活跃路线图**：
  - **核心底座**：统一 `MemoryArbitrator` + Host Spill、`VARCHAR_DICT_TRANSIENT` 与原生嵌套列（`LIST`/`STRUCT`/`MAP`）、Morsel 流式流水线、`GpuPostOptimizer` + `DagCteCache`、`GpuAdmissionGate` + `< 2 ms` 设备页中断、内置 GPU `EXPLAIN ANALYZE`。
  - **SQL 与湖仓**：完整标准窗口（`RANGE`/`GROUPS`/`EXCLUDE`）、`STRING_AGG`/`LIST_AGG`、Range & ASOF Join、可写 `.tzdb` Delta/Delete-Vector/Compaction、**Apache Iceberg** + **GPUDirect Storage（GDS）**、GPU `JSON`、IANA TZDB `TIMESTAMPTZ`、GPU 向量检索（`FLOAT[D]` + 过滤 Top-K / IVF-PQ ANN）及纯 C++ `libnvrtc`/`libhiprtc` 异步整段融合 JIT。
  - **Apple Silicon Mac（`macOS arm64` / Metal）**：基于 `metal-cpp` 构建原生 Metal 后端（`libtenzza_engine.dylib`），利用 Apple Silicon 统一内存实现零拷贝（`H2D/D2H = 0 ms`、Metal 4 / MSL 运行期编译）。
  - **分发体验**：预编译 Python Wheel（`pip install tenzza`）与签名 DuckDB 社区扩展（`INSTALL tenzza FROM community`）。

完整追踪列表见 [docs/roadmap.md](docs/roadmap.md)。

---

## 开发与贡献

```bash
make lint               # 静态防作弊、ROCm 可移植性、代码卫生与 TileLang 代码生成一致性检查
make verify-quick       # 快速单测、C ABI、差分、计划模糊与回归门禁
make verify-packaging   # 可移植 $ORIGIN RPATH、零重型依赖隔离与 C ABI 符号检查
```

- 贡献与算子开发指南：[CONTRIBUTING.md](CONTRIBUTING.md) · [docs/extending-kernels.md](docs/extending-kernels.md)
- 更多文档：[SQL 接口](docs/sql-interface.md) · [基准评测](docs/benchmarks.md) · [故障排查](docs/troubleshooting.md) · [文档总览](docs/README.md)
- 项目政策：[SUPPORT.md](SUPPORT.md) · [SECURITY.md](SECURITY.md) · [CHANGELOG.md](CHANGELOG.md) · [CITATION.cff](CITATION.cff)

<details>
<summary>引用格式（BibTeX）</summary>

```bibtex
@software{tenzzadb2026,
  title   = {TenzzaDB: A Portable Single-GPU Analytical SQL Engine for DuckDB},
  author  = {{TenzzaLab}},
  year    = {2026},
  url     = {https://github.com/TenzzaLab/TenzzaDB},
  license = {MITNAR-1.0}
}
```

</details>

## 许可证

原创部分采用 [MITNAR-1.0](LICENSE) 源码可用许可。允许 AI 辅助开发，未经授权禁止用本项目训练模型或借助 AI 复刻项目。已有授权及例外见 [NOTICE](NOTICE)。Copyright TenzzaLab.
