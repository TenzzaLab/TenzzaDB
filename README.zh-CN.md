<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/tenzzadb-hero-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/tenzzadb-hero-light.svg">
  <img alt="TenzzaDB" src="docs/assets/tenzzadb-hero-light.svg" width="560">
</picture>

**PyTorch 有 CUDA，现在 DuckDB 有了 Tenzza。**<br/>
专为 DuckDB 打造的轻量、显存友好型跨平台 GPU 运行时扩展（**Apple Silicon Metal 4 · NVIDIA CUDA · AMD ROCm**）。<br/>
一句 `INSTALL`/`LOAD` 或 `tenzza.enable()` 唤醒你桌上 Mac 或模型集群里正在吃灰的 GPU——零改写 SQL、零数据迁移、与 DuckDB 结果严格一致，专为 AI Agent 的 29× 高频模糊试错与湖仓冷热查询而生。

[![License](https://img.shields.io/badge/license-Apache--2.0-0ea5e9.svg)](LICENSE)
[![CI](https://github.com/TenzzaLab/TenzzaDB/actions/workflows/ci.yml/badge.svg)](https://github.com/TenzzaLab/TenzzaDB/actions/workflows/ci.yml)
[![DuckDB](https://img.shields.io/badge/DuckDB-Extension-facc15.svg)](pyproject.toml)
[![GPUs](https://img.shields.io/badge/GPUs-Apple%20Silicon%20Metal%204%20%7C%20CUDA%20%7C%20ROCm-10b981.svg)](docs/architecture.md)
[![Runtime](https://img.shields.io/badge/Runtime-Pure%20Native%20C%2B%2B%20%7C%20Good%20GPU%20Citizen-6366f1.svg)](docs/architecture.md)
[![Python](https://img.shields.io/badge/python-3.11%2B-3b82f6.svg)](pyproject.toml)

[官网](https://tenzzalab.github.io/tenzzadb-website/) · [30 秒开箱](#30-秒开箱即用) · [为什么选择 TenzzaDB](#为什么选择-tenzzadb) · [实测成绩单](#实测成绩单) · [SQL 支持](#执行模式与-sql-支持) · [系统架构](#系统架构) · [路线图](#演进路线图与边界) · [English](README.md)

<sub>本文档为英文版 [README.md](README.md) 的简体中文译文。</sub>

</div>

---

<a id="快速开始"></a>
## 30 秒开箱即用

### 1. 当前立即可用 —— 源码构建 + 原生 DuckDB Python / CLI

在 **Apple Silicon macOS（Metal 4）** 或 **Linux x86-64（NVIDIA CUDA / AMD ROCm）** 上两行命令本地编译（纯 CPU 主机用 `make setup CPU=1`），之后继续使用原版 `import duckdb` 或内置 CLI：

```bash
git clone https://github.com/TenzzaLab/TenzzaDB.git && cd TenzzaDB
make setup        # 纯 CPU 主机：make setup CPU=1
make build        # 自动检测 Apple Metal 4、NVIDIA CUDA 或 AMD ROCm
```

```python
import duckdb
import tenzza

tenzza.enable()  # 可选参数：mode="auto", device="auto"；调用 tenzza.disable() 恢复原版 duckdb

# 零改写直查本地 Parquet、Vortex 或 DuckDB 表（支持 Polars / Arrow / Python）
con = duckdb.connect("analytics.duckdb", read_only=True)
tenzza.pin(con, "events", columns=["url", "amount"])  # 可选：显式固定热列（<= 80% 显存上限）
df = con.execute("""
    SELECT url, COUNT(*) AS hits, SUM(amount) AS revenue
    FROM events WHERE url LIKE '%checkout%'
    GROUP BY url ORDER BY hits DESC LIMIT 5
""").pl()
print(df, tenzza.status(con))
```

```bash
# 内置 CLI（当前即可直查 DuckDB 表、Parquet 与 Vortex）
.venv/bin/tenzza sql --read-only --format table --show-status --query \
  "SELECT event_type, COUNT(*) AS hits FROM read_parquet('events.parquet') GROUP BY ALL ORDER BY hits DESC LIMIT 20"
```

### 2. 即将上线的一行分发（`Wave A — 开发中`）

> **真实性说明**：预编译 DuckDB 社区扩展（`INSTALL tenzza FROM community`）、官方扩展仓库（`https://ext.tenzzadb.io`）与 PyPI Wheel（`pip install tenzza`）属于 **Wave A** 正在推进的分发交付项，需通过干净环境 HTTP 200 验证门禁后正式上线（见 [发布与官网筹备清单](docs/github-about-and-website-staging.md)）。上线前请直接使用上方源码构建命令。

```sql
-- [Wave A 目标] macOS Apple Silicon（全内置 Metal 4）与 Linux 薄加载桥：
INSTALL tenzza FROM community;
LOAD tenzza;

-- [Wave A 目标] Linux 完整 NVIDIA CUDA / AMD ROCm 引擎包：
-- INSTALL tenzza FROM 'https://ext.tenzzadb.io'; LOAD tenzza;

-- [Wave A 目标] 零改写直查 Parquet、DuckLake、Iceberg、S3 或 HuggingFace：
SELECT event_type, COUNT(*) AS hits
FROM 'events.parquet'
GROUP BY ALL
ORDER BY hits DESC
LIMIT 20;
```

```python
# [Wave A 目标] pip install tenzza（轻量 CUDA/Metal Wheel，并同步加速模块级 duckdb.sql）
import duckdb, tenzza
tenzza.enable()
df = duckdb.sql("SELECT status, COUNT(*) AS cnt FROM read_parquet('logs/*.parquet') GROUP BY 1 ORDER BY 2 DESC").pl()
```

### 3. 给本地 AI Agent（`AGENTS.md` / `CLAUDE.md` / DuckDB MCP）

<details>
<summary>复制配置片段，让 Claude Code、Codex、Cursor、Antigravity 或 DuckDB MCP 自动唤醒本机 GPU</summary>

```markdown
分析本地大型 Parquet / Vortex / DuckDB 数据集时，当前通过 `import tenzza; tenzza.enable()`（Python）
或 `.venv/bin/tenzza sql --read-only --format json --show-status`（CLI）即可在本地 GPU 上加速扫描、
过滤、Join 与聚合（Wave A 社区扩展上线后在 SQL / MCP 中直接 `LOAD tenzza;`），遇到暂不支持的形态
在默认 `auto` 模式下静默无损回退原版 DuckDB CPU。
```

</details>

---

## 为什么选择 TenzzaDB

传统 GPU 数据库之所以难以普及，是因为它们强迫用户专门采购 GPU 服务器、把 SQL 改写成专有 DataFrame API，或把数据迁入专有格式。TenzzaDB 从相反的前提切入：

1. **零采购成本——唤醒手头正在吃灰的 GPU**
   每台 **Apple Silicon** Mac 都自带统一内存 Metal GPU，而大模型与数据团队的开发机、评测节点、推理潮汐节点里也随时有大量空转的 **NVIDIA CUDA**（RTX 4090 / A100 / H100）与 **AMD ROCm**（MI300X / MI325X）显卡。一句 `LOAD tenzza;` 在进程内直接加速原生 DuckDB SQL，零新语法、零迁移、零专有格式绑定。
2. **轻量与“显存好邻居”（与 PyTorch / vLLM 和平共处）**
   - **压缩态直算**：紧凑列编码（`BitPacking`、`RLE`、`FSST`、`LocalDict`、`TransientDict`）直接过 PCIe 并在卡内压缩态计算，显存占用相比扁平解压列压缩 **3×–6×**，杜绝 CPU↔GPU 来回拷贝。
   - **礼貌显存治理（Wave A）**：将全部 7 个临时/编解码/slab/列存池统一纳管在实时空闲显存水位之下（`tenzza_vram_headroom_ratio = 0.85`），取消启动期盲目预占，查询空闲后自动归还显存（`tenzza_idle_trim_ms = 5000`）或按需执行 `SELECT * FROM tenzza_reclaim()`，同机 PyTorch/vLLM 显存吃紧时主动退让 LRU 缓存，绝不抢爆邻居进程。
   - **极速懒启动与瘦身包体（Wave A 目标）**：`LOAD tenzza;` 目标 `< 10 ms` 严格懒加载，`DESCRIBE`/`SHOW`/元数据与小表（`< tenzza_min_gpu_rows`）零 `dlopen`、零 GPU 上下文唤醒；配合 fatbin 压缩与符号剥离，零重型依赖（不引入 LibTorch、cuDF、Arrow 运行时或 LLVM）。
3. **打穿开放湖仓 Cold Run 与 Hot Run**
   在高速 NVMe 或高带宽对象存储上，冷跑 Parquet 的主要瓶颈往往是 CPU 解压与字符串解码。TenzzaDB 将压缩块直接 DMA 过 PCIe（Apple Silicon UMA 直接零拷贝 `mmap`）交给 GPU 批量并行解码与压缩态直算：当前原生支持 DuckDB、`.tzdb`、本地 Parquet 与 Vortex，Wave A 复用 DuckDB `FileSystem` 与 `SecretManager`（`httpfs`）无缝打通 `s3://`、`gs://`、`https://`、`hf://`、**DuckLake**、**Apache Iceberg**、多进程安全 NVMe/VRAM 热缓存及 GPU `COPY ... TO '*.parquet'`。
4. **专为 AI Agent 的 29× 模糊试错循环打造**
   AI Agent 在探索数据时会连续发起高频画像、猜错拼写返回 0 行、模糊探值、微调阈值和链式 `TEMP TABLE` 下钻。TenzzaDB 在严格 DuckDB 语义保真与 `auto` 模式静默回退的基础上，将在 Wave B 交付单趟 GPU `SUMMARIZE`、唯一字典域模糊探值（`ILIKE`/`REGEX`/`jaro_winkler_similarity`/`damerau_levenshtein`）、`< 1 ms` 严谨 Bloom/Trigram 0 行短路以及三级跨查询复用（参数化 JIT、过滤位图缓存与 `TEMP TABLE` 显存接力）。

### 横向对比

| 能力维度 | **TenzzaDB** | 原版 DuckDB | RAPIDS / cuDF | Sirius / 独立 GPU 数据库 |
| --- | --- | --- | --- | --- |
| **接入方式** | 一句话 DuckDB 扩展（`LOAD tenzza;` / `tenzza.enable()`） | 进程内嵌入式 | 独立 DataFrame / Polars API | 仅 Linux CUDA 扩展或独立服务端 |
| **GPU 硬件** | **Apple Silicon Metal 4 + NVIDIA CUDA + AMD ROCm** | 仅 CPU | 仅 Linux NVIDIA | 以 Linux NVIDIA 为主 |
| **显存友好 / 好邻居** | **统一实时水位、空闲自动归还与 `tenzza_reclaim()`（Wave A）** | CPU 内存 | 偏重 RMM 池，显存占用高 | 扁平解压或独占显存 |
| **压缩态直算** | **支持**（`BitPacking` / `RLE` / `FSST` / `LocalDict` / `TransientDict`） | CPU 压缩执行 | 以扁平先解压为主 | 扁平/部分支持 |
| **超显存 / 未覆盖 SQL** | **流式 / LRU 退让 + `auto` 静默回退 DuckDB CPU** | 落盘 Spill | 易 OOM / 部分回退 | 易频繁往返或受限子集 |
| **开放湖仓生态** | **DuckDB / Parquet / Vortex**（+ Wave A `s3://`/`hf://`/DuckLake/Iceberg）+ `.arrow()`/Polars | 支持 | Parquet / Arrow | 部分支持 / 专有存储优先 |

---

## 实测成绩单

以下所有数据均来自仓库内已提交、可复现的实测产物（默认 `"tuned": "no"` 零调优，全量通过独立 DuckDB 1.3.0 Oracle 校验）；Wave A–B 规划目标与已测基线在 [docs/benchmarks.md](docs/benchmarks.md) 中严格区分标注。

### ClickBench 100M 官方协议（43 / 43 查询，99,997,497 行）

| 系统 / 硬件与页缓存模式 | Cold 总耗时 | Hot 总耗时 | Hot Shifted GM | 验证与产物 |
| --- | ---: | ---: | ---: | --- |
| **TenzzaDB `auto` — AMD Instinct MI325X 256 GB** *（ROCm 10.0，真实冷盘 `43/43 drop_caches=3`）* | **10.47 s** *（含启动 11.94 s）* | **0.196 s** | **4.36 ms** | 磁盘占用 `7.84 GB`，`452.76 QPS`（10 并发 × 600 s，`0.000` 错误），43/43 双遍 Oracle PASS（[JSON](benchmarks/clickbench/results/20261214/digitalocean-mi325x-256gb.json)） |
| **TenzzaDB `auto` — NVIDIA H100 SXM5 80 GB** *（CUDA 13.0，真实冷盘 `43/43 drop_caches=3`）* | **20.39 s** *（含启动 24.86 s）* | **0.291 s** | **6.38 ms** | 磁盘占用 `7.84 GB`，`323.28 QPS`（10 并发 × 600 s，`0.000` 错误），43/43 双遍 Oracle PASS（[JSON](benchmarks/clickbench/results/20261215/digitalocean-h100-80gb.json)） |
| **TenzzaDB `auto` — 本机 NVIDIA RTX 4090 24 GB** *（CUDA 13.1，WSL2 热 OS 页缓存）* | **8.10 s** *（常驻：2.32 s）* | **0.197 s** *（常驻：0.250 s）* | **4.24 ms** | 常驻 43Q 峰值显存 `17.2 GB`（`0` OOM）；热跑总耗时比同机 32 核 ClickHouse 快 **34.5×**（[JSON](benchmarks/clickbench/results/20261206/local-rtx4090-24gb.json)） |
| **TenzzaDB `auto` — AMD Instinct MI300X 192 GB** *（ROCm 7.2.4，热缓存 / 真实冷盘）* | **6.06 s** / **18.67 s** | **0.280 s** / **0.283 s** | **5.87 / 5.94 ms** | 热缓存与 `drop_caches=3` 冷盘均 43/43 Oracle PASS（[ClickBench README](benchmarks/clickbench/README.md)） |
| **ClickHouse `26.12.1.1868`** *（RTX 4090 同机，32 逻辑核，热 OS 页缓存）* | 9.07 s | 6.780 s | 49.14 ms | 同机参考基线（[JSON](benchmarks/clickbench/results/20261206/random-vs-clickhouse-local-rtx4090.json)） |

### 泛化、v2 推式流水线与 Apple Silicon M5 Metal 4 实机验证

- **上游 `ClickBench/random/`（`20261112`，30 条未见 LLM SQL × 3 轮 × 4 并发 = 90 次执行，RTX 4090）**：TenzzaDB（`mode="auto"`）墙钟耗时 **`31.054 s`**（`90/90 ok`，0 错误），对比同机 32 核 ClickHouse **`49.379 s`**——墙钟快 **`1.59×`**，几何均值快 **`2.37×`**（`random_gap = 0.4213`），展宽 **`1.75× <= 2.0×`**（**Production PASS**，30 题赢下 23 题；[JSON](benchmarks/clickbench/results/20261206/random-vs-clickhouse-local-rtx4090.json)）。
- **v2 推式流水线 RTX 4090 100M 实测**：ClickBench 43Q **`250.39 ms`**（`tenzza_server` TSV 5×-min）/ **`256.54 ms`**（Python `tenzza.connect()` 5×-min，commit `aa38b26`；commit `f88fb7d` 实测 `257.33 ms` best-sum / `263.05 ms` med-sum，`0` 回退、`0` 驱逐、`0` host scalar 行），CUDA 毒语料差分模糊测试 **`54/54` PASS**（`DS=0` 与 `DS=1`，commit `eb4e125`），**`11/11` `ctest` PASS**，并开启 `TENZZA_DISABLE_SPECIALIZATIONS=1` 验证通用执行。
- **Apple Silicon M5 Metal 4 实机验证（`engine/metal/` -> `libtenzza_engine.dylib`，`macOS arm64` 统一内存，commit `2d686d6`）**：
  - **构建、ABI 与安全校验**：`-Werror` 零警告，精确 **`184` 个纯 C ABI 导出**，**`11/11` `ctest` PASS**，开启 `MTL_SHADER_VALIDATION=1` 通过 **`3/3` 新 M5 回归测试**（`0` 着色器校验故障）。
  - **性能实测（对比 10 核 DuckDB CPU）**：**ClickBench 43Q @ 10M** `43/43` PASS，总耗时快 **`4.74×`**（`2.05×` Pure GM，`CB_Q14` `13.56 ms`）；**TPC-H SF10** `22/22` PASS，总耗时快 **`2.06×`** / **`2.42×` Pure GM**（**`Q21` `85.5–101.6 ms`**，较此前 `2,488 ms` 大幅下降）；**Random 30Q @ 10M** **`30/30` PASS**（`1.44×` Total / `2.06×` Pure GM，`R02` `DS=0` 与 `DS=1` 双验）。

完整评测口径、显存/二进制体积透明度及 Wave A/B 工程目标见 [docs/benchmarks.md](docs/benchmarks.md) · [benchmarks/clickbench/README.md](benchmarks/clickbench/README.md)。

---

## 执行模式与 SQL 支持

| 模式 | 行为 | 适用场景 |
| --- | --- | --- |
| `auto` *（默认）* | 支持的查询或重算子树自动走 GPU；不支持的形态、极小表（`< tenzza_min_gpu_rows`，Wave A）、无 GPU 或显存紧张时静默回退 DuckDB CPU。 | 生产环境、交互探索与 AI Agent |
| `gpu` | 强制整句在 GPU 执行；遇到不支持的形态或无 GPU 时给出明确报错与修复提示。 | 基准测试与严格 GPU 验证 |
| `duckdb` | 运行未修改的 DuckDB CPU 引擎。 | 基线对比与正确性校验 |

| 类别 | GPU 加速能力 |
| --- | --- |
| **扫描与过滤** | 数值/日期/时间戳/布尔扫描、比较运算、`BETWEEN`、`IN`、`IS [NOT] NULL`、ZoneMap 行组剪枝、直查本地 `read_parquet` 与 `read_vortex`（+ Wave A 远程 `s3://`/`gs://`/`https://`/`hf://`/`DuckLake`/Iceberg 与 GPU `COPY ... TO '*.parquet'`） |
| **字符串与正则** | 等值比较、`LIKE` / `NOT LIKE`（子串与多 `%`）、统一 Thompson NFA 正则、两趟 Unicode 大小写、`LENGTH`、`OCTET_LENGTH`、`SUBSTRING`、`LOWER`/`UPPER`、字典 / FSST / `DICT_FSST` 与 Base-257 基数字符串（+ Wave B 字典域模糊探值） |
| **聚合** | `COUNT(*)`、`COUNT(col)`、`COUNT(DISTINCT col)`、`SUM`、`AVG`、`MIN`、`MAX`、`STDDEV`/`VAR`/`CORR`、`QUANTILE`/`MODE`、`STRING_AGG`/`LIST_AGG`、最多 16 键 `GROUP BY`、`L2Radix` 高基数分组与位图去重（+ Wave B 单趟 GPU `SUMMARIZE`） |
| **排序与 Limit** | 无界多键混合类型 `ORDER BY`、`ORDER BY ... LIMIT [OFFSET]`、分组 Top-N、延迟物化 `TOP_N` over `JOIN`、无序 `LIMIT` 提前终止 |
| **连接、窗口与集合运算** | `INNER`/`LEFT`/`RIGHT`/`FULL`/`SEMI`/`ANTI`/`MARK`/`SINGLE`/`EXISTS` 连接、Range 与 `ASOF` 连接、`TinyAlu` + 87 操作码字节码 VM + 异步 JIT 表达式、128 位精确 `DECIMAL`、完整 SQL 窗口（`RANGE`/`GROUPS`/`EXCLUDE`/`IGNORE NULLS`/`FILTER`）、`UNION`/`INTERSECT`/`EXCEPT`（含 `ALL`） |
| **复杂计划（`mode="auto"`）** | 自底向上 `FragmentPushdown` 将可卸载的叶子扫描与流式片段交给 GPU，外层计划由 DuckDB 完成 |

完整 SQL 选项（含 Wave A `tenzza_reclaim()`、`tenzza_idle_trim_ms`、`tenzza_vram_headroom_ratio`、`tenzza_min_gpu_rows` 与远程缓存参数）见 [docs/sql-interface.md](docs/sql-interface.md) · [docs/operator-support-matrix.md](docs/operator-support-matrix.md)。

---

## 系统架构

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/architecture-light.svg">
  <img alt="TenzzaDB 在 DuckDB 内的执行流水线" src="docs/assets/architecture-light.svg" width="900">
</picture>
</div>

1. **DuckDB 优化器钩子与 GPU 感知规划**：DuckDB 负责解析、绑定、鉴权/文件系统（`FileSystem`、`SecretManager`）与逻辑优化；TenzzaDB 在严格无环的 7 目录扩展架构内经 12 头文件纯 C11 ABI（`184` 个导出符号）路由至整句 GPU、子树卸载或原版 DuckDB CPU。
2. **四重可移植计算引擎（纯原生 C++、零重型依赖）**：
   - *第一重 — 通用算子*：无循环 CUB/rocPRIM/MSL 张量原语 + 87 操作码微瓦片字节码 VM，保障无断崖的通用性能下限；
   - *第二重 — 压缩列直算与正交融合*：`TinyAlu`、`FixedComp` 游标、`LocalDict`/`TransientDict`、`L2Radix`、`ZeroMat` 星型连接与 SWAR 字符串核；
   - *第三重 — 构建期离线 AOT（TileLang）*：密集块/向量核离线生成纯 `.cu`/`.hip`，CI 字节级校验；
   - *第四重 — 运行期纯 C++ 异步 JIT（`NVRTC`/`hipRTC`/MSL）*：不阻塞冷跑，深嵌套表达式以 0 ms 回退第一/二重并后台编译。
3. **显存友好底座与压缩列存**：单一原生库（Linux CUDA/ROCm `libtenzza_engine.so`；macOS Apple Silicon Metal 4 `libtenzza_engine.dylib`）集成 ZoneMap、LRU 显存仲裁、显式固定、协作中断与 Wave A 统一空闲自动回收。

深入阅读：[docs/architecture.md](docs/architecture.md)。

---

## 自进化算子优化

TenzzaDB 内置 [`.agents/skills/tenzza-evolve/SKILL.md`](.agents/skills/tenzza-evolve/SKILL.md)，支持编程 Agent 按业务负载自动剖析热点并演进可移植 GPU 算子。

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/self-evo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/self-evo-light.svg">
  <img alt="TenzzaDB 自进化 GPU 算子优化闭环" src="docs/assets/self-evo-light.svg" width="900">
</picture>
</div>

- 自动剖析热点（`scripts/evolve/profile_workload.py`）并在隔离 Git worktree 中编写 CUDA/ROCm/Metal 可移植候选核。
- 主动红队构造边界用例（倾斜、NULL、NaN/Inf、超长 UTF-8 字符串）并将最小复现固化进回归测试。
- 由信任基验证器（`scripts/evolve/verify_candidate.py`）把关构建与防作弊 Lint、DuckDB 一致性、未见改名 SQL 泛化与实测 GPU 加速。

---

## 演进路线图与边界

TenzzaDB 在 v2 推式流水线与 Apple Silicon Metal 4 底座之上按四个 Wave 渐进演进（**明确不做 GPU 向量索引与大规模点查向量检索**，将 100% 显存留给高压缩比结构化/字符串列存与批量试错分析）：

- **Wave A（显存好邻居底座、分发与开放湖仓 Cold Run）**：统一 7 池 `PoolReclaimRegistry` + 实时空闲显存水位 + `tenzza_idle_trim_ms` 自动归还 + `tenzza_reclaim()`；fatbin 压缩与链接期扩展剥离；`< 10 ms` 懒加载 `LOAD tenzza;` 与观察者安全 26 列 `tenzza_status()`；复用 DuckDB `FileSystem`/`SecretManager` 打通 `s3://`/`gs://`/`https://`/`hf://`/`DuckLake` 远程冷跑与多进程安全 NVMe/VRAM 缓存；白名单 GPU `COPY ... TO '*.parquet'`；升级对齐最新稳定版 DuckDB ABI 并推进 Community Extension / `ext.tenzzadb.io` / PyPI 双轨分发。
- **Wave B（29× AI Agent 模糊试错引擎）**：单趟 GPU 融合 `SUMMARIZE`；唯一字典域模糊探值（`ILIKE`/`LIKE`/`REGEX`/`jaro*`/`damerau_levenshtein`）与 `DISTINCT ... LIMIT K` 早停；`< 1 ms` 严谨 Bloom/Trigram 0 行短路与无序流式 `LIMIT K`；三级跨查询复用（L1 参数化 JIT、L2 异步安全 `FilterBitmapCache`、L3 `TEMP TABLE` 显存接力）；补齐 `UNNEST`、`RECURSIVE_CTE`、`SAMPLE`、平铺 `LIST` Lambda 与原生 DuckDB `json` 扩展路径提取。
- **Wave C（宽回测、外层 LLM UDF 协同与 AI 零拷贝管道）**：多窗口共享排序、外层未知/LLM UDF（`flock`/`ai`）内层子树 100% 下推保障、`DLPack` / `Arrow C Device Interface` 零拷贝导出以及 Apple Silicon UMA `newBufferWithBytesNoCopy` 扩面。
- **Wave D（多 Agent 并发、What-If 与单机多卡）**：毫秒级 `client.interrupted` 抢占取消、单查询 VRAM 配额隔离与真多 Stream 并发、事务内轻量 Delta What-If 推演、单机多卡（2×–8× NVLink/xGMI）以及 Windows 原生 CUDA 扩展构建。

完整路线图与永久非目标边界见 [docs/roadmap.md](docs/roadmap.md)。

---

## 开发者与源码构建

<details open>
<summary>从源码构建（Linux CUDA / AMD ROCm / macOS Apple Silicon / 纯 CPU）与 CLI 用法</summary>

**环境要求**：Python `3.11+` · DuckDB `1.3.0`（v2 基线，Wave A 升级至最新稳定版）· NVIDIA CUDA（`sm_75`–`sm_90`）、AMD ROCm（`gfx90a`/`gfx942`/`gfx1100`）或 Apple Silicon Metal 4（`macOS arm64`）· 纯 CPU 主机可通过 `make setup CPU=1` 开发测试。

```bash
git clone https://github.com/TenzzaLab/TenzzaDB.git
cd TenzzaDB
make setup        # 纯 CPU 主机：make setup CPU=1
make build        # 自动检测本机 CUDA / ROCm / Apple Metal（多架构发布包：make build-release-fatbin）
```

构建产物位于 `engine/build/libtenzza_engine.so`（macOS 为 `libtenzza_engine.dylib`）与 `extension/build/release/extension/tenzza/tenzza.duckdb_extension`。

```bash
# 通过内置 CLI 执行 SQL
.venv/bin/tenzza sql --database analytics.duckdb --read-only --format table --show-status \
  --query "SELECT url, COUNT(*) AS hits FROM events WHERE url LIKE '%checkout%' GROUP BY url ORDER BY hits DESC LIMIT 5"
```

```python
# 仅在单个连接上挂载（不全局 Hook duckdb.connect）
con = duckdb.connect("analytics.duckdb", read_only=True, config={"allow_unsigned_extensions": "true"})
tenzza.load(con, mode="auto", device="auto")

# 或单行辅助函数，返回标准 duckdb.DuckDBPyConnection
con = tenzza.connect("analytics.duckdb", mode="auto", device="auto", read_only=True)
```

在 SQL 中同样支持 `CALL tenzza_pin('events')`、`CALL tenzza_pin('events', ['url', 'amount'])` 与 `CALL tenzza_unpin('events')`。

</details>

```bash
make lint               # 静态防作弊、ROCm 可移植性、代码卫生与 TileLang 代码生成一致性检查
make verify-quick       # 快速单测、C ABI、差分、计划模糊与回归门禁
make verify-packaging   # 可移植 $ORIGIN RPATH、零重型依赖隔离与 C ABI 符号检查
```

- 贡献与算子开发指南：[CONTRIBUTING.md](CONTRIBUTING.md) · [docs/extending-kernels.md](docs/extending-kernels.md)
- 参考文档：[SQL 接口](docs/sql-interface.md) · [基准评测](docs/benchmarks.md) · [故障排查](docs/troubleshooting.md) · [文档总览](docs/README.md) · [发布与官网筹备清单](docs/github-about-and-website-staging.md)
- 项目政策：[SUPPORT.md](SUPPORT.md) · [SECURITY.md](SECURITY.md) · [CHANGELOG.md](CHANGELOG.md) · [CITATION.cff](CITATION.cff)

<details>
<summary>引用格式（BibTeX）</summary>

```bibtex
@software{tenzzadb2026,
  title   = {TenzzaDB: A Portable GPU Runtime Extension for DuckDB},
  author  = {{TenzzaLab}},
  year    = {2026},
  url     = {https://github.com/TenzzaLab/TenzzaDB},
  license = {Apache-2.0}
}
```

</details>

## 许可证

采用 [Apache License 2.0](LICENSE) 开源许可。Copyright TenzzaLab.
