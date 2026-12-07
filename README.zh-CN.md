# TenzzaDB

[English source / authoritative README](README.md) | 简体中文译文

本文档是英文 README 的中文说明；如有差异，以 [README.md](README.md) 为准。

**TenzzaDB *（原名 TQEX）* 是一个通用的开源 GPU 分析型 SQL 引擎：基于 DuckDB 1.3.0（SQL 前端/Catalog/无缝回退）+ Oracle 验证的三层执行架构（Three-Tier Execution Architecture）+ 可插拔压缩存储（`DuckDB`、`Parquet`、`Vortex`）+ 声明式 `KernelRegistry`（1:M）+ 多流 `ScratchArenaPool` + 压缩自适应 GPU 列存（同时支持 NVIDIA CUDA 与 AMD ROCm）。**

[Colab 快速体验](notebooks/tqex_gpu_quickstart.ipynb) · [算子支持矩阵](docs/operator-support-matrix.md) · [新增融合算子指南](docs/extending-kernels.md) · [系统架构](docs/architecture.md) · [SQL 接口](docs/sql-interface.md) · [基准测试](docs/benchmarks.md) · [贡献指南](CONTRIBUTING.md)

*（为保持兼容性，内部 Python 包、DuckDB 扩展、C ABI 与状态遥测标识符继续保留 `tqex` 前缀；命令行同时提供 `tenzza` 与 `tqex` 两个等价入口。）*

用户输入任意标准 SQL，可查询 DuckDB 表、本地 Parquet 文件或通过 `read_vortex(...)` 查询 Linux Foundation Vortex（`VTXF`）文件。DuckDB 1.3.0 负责解析、绑定、catalog 与逻辑优化；随后统一的 `Fragment IR` 与自底向上 `FragmentPushdown` 结合声明式 `KernelRegistry`，将算子映射至零 LibTorch 的**三层执行架构（Three-Tier Execution Architecture）**：

- **第一层（`fused`）— 压缩域原生快路径算子**：直接在显存压缩布局 **`COL_FIXED_COMP`**（`Constant`、`RLE` 含 `!seg_has_null` 保护、4 模式 `BitPacking`、`Uncompressed`；Tier A 直接/RLE 计算 + Tier B GPU Warp 解压/2M-Tile 流式）、**`COL_VARCHAR_NATIVE_COMP`**（`LocalDict` 预计算权重、寄存器级提前退出 `FSST` 严格区分字节 `STRLEN` 与 UTF-8 `LENGTH`、倒序块内 `Uncompressed`）以及按行组 LRU 管理的 **`GpuSparseRgCache`** 上执行 — 底层由可插拔存储（`DuckDBSegmentAdapter`、`ParquetDirectAdapter`、`VortexDirectAdapter`）、`AsyncIoTransport`（`gds`/`io_uring`/`pread`）、两层 GPU 块解压（`gpu_codec.hip`：`SNAPPY`/`LZ4_RAW`/可选 `libnvcomp.so`）、`< 1 ms` 零 Pin `RowGroupPruner`、`4 × 32 MiB` `PinnedRingPool` 与多流 `ScratchArenaPool`（`K = 4..8` Fast/Heavy 槽位 + Single-Flight 上传合并）驱动，零 LibTorch 依赖。
- **第二层（`fused`）— 声明式 TileLang AOT 融合模板与 Bytecode/Micro-Tile 表达式引擎**：**28** 个 AOT 编译的 TileLang 算子（同时生成 CUDA `.cu` 与 AMD ROCm `.hip`，C++ 运行时零 Python/TVM 依赖）、4 变体 GPU 表达式引擎（`E1` 代数/RLE/字典提升、`E2` AOT 条件仿射/时间/Decimal、`E3` `< 2 KB` 64 位寄存器字节码 VM、`E4` 64K 行 `< 4 MiB` L2 Micro-Tile 支持 `INT128`/`DECIMAL(38,s)`）与 5 层 GPU 字符串引擎（`S1..S5`，含 TCR 连续字节流 Head+Tail/`bucketize`/多 `%` `Step-Like` 与 Base-257 7 字节精确基数）。
- **第三层（`tcr_pipeline`）— 基于 CUB/rocPRIM 的零 LibTorch 原生 TCR 原语与可组合关系代数**：10 个零拷贝 GPU 原语（`native/tcr/tcr_primitives_{core,adv}.hip`）、9 变体 `GroupBy`（`A0..A8`，含紧显存流式分区 `A5`）、6 变体复杂连接（`J1..J6`，全部 8 种 SQL 连接类型、1..16 混合键跨异构字符串编码、零物化 `Probe -> Expr -> Agg`）、无界多键混合类型 GPU `Sort`、原生 `TcrWindow`（显式区分 3 种窗口帧模式并对不支持子句 fail-closed）以及精确集合/多重集 `TcrSetOps` — 全部编入零 LibTorch 的 `libtqex_rocm_fast.so`（旧 ATen/LibTorch 仅冻结保留给纯 CPU CI 与参考 Oracle）。
- **白盒可观测性、零 GIL 并发服务与 SkySynth 自主算子演化**：73 列 `tqex_hook_status()`（新增第 73 列 **`physical_variant`**）、线程安全的连接级 9 列 **`tqex_storage_stats()`**（`storage_backend`、`io_transport`、`rg_pruned`、`rg_loaded` 自动合并到 `tenzza sql --show-status`）、零 GIL C++ 多线程 HTTP/TSV 服务（`native/server/tenzza_http_server.cpp`，`make build-server`）、3 级 SQL 生成器 + Zeller `ddmin` 最小化器（`verification/`）以及 **SkySynth 5 角色 `tenzza-evolve`** Skill（`.agents/skills/tenzza-evolve/SKILL.md` 与可信基线验证器 `scripts/evolve/verify_candidate.py`）。

---

## 快速开始（零配置运行 SQL）

当前仓库以源码包 + 原生 C++20 / CUDA / ROCm / DuckDB 1.3.0 扩展 + C++ HTTP 服务形式提供，支持 Linux、Python 3.11+、C++20 编译器与 CUDA/ROCm 工具链（纯 CPU 环境可传 `CPU=1`）：

```bash
# 1. 创建 .venv、安装锁定依赖与 `tenzza` / `tqex` 命令行入口，并拉取 DuckDB v1.3.0 源码
make setup
# （纯 CPU 主机：`make setup CPU=1`）

# 2. 编译原生 GPU/CPU 库（自动检测本机 GPU SM 架构）、DuckDB 扩展与 C++ HTTP 服务
make build
```

对任意已执行 `CHECKPOINT` 的 `.duckdb` 表（或直接对 `.parquet` / `.vortex` 文件）运行标准 SQL，通过 `--read-only` 开启压缩 GPU 常驻列存复用、`--show-status` 查看 73 列状态与合并后的存储遥测：

```bash
.venv/bin/tenzza sql \
  --database analytics.duckdb \
  --mode auto \
  --device cuda:0 \
  --read-only \
  --show-status \
  --query "SELECT url, COUNT(*) AS hits FROM events WHERE url LIKE '%checkout%' GROUP BY url ORDER BY hits DESC LIMIT 5"
```

查询结果输出到 `stdout`，`--show-status` 将包含 `kernel_tier`、`operator_family`、`physical_variant` 以及 `storage_backend` / `io_transport` / `rg_pruned` / `rg_loaded` 的 JSON 状态输出到 `stderr`（节选）：

```json
{
  "requested_mode": "auto",
  "selected_engine": "tqex",
  "support_code": "SUPPORTED",
  "kernel_tier": "fused",
  "operator_family": "filtered_string_contains_grouped_agg",
  "physical_variant": "str.s3_contains_grouped",
  "native_physical_children": 0,
  "cpu_fallback_executions": 0,
  "storage_backend": "duckdb",
  "io_transport": "pread",
  "rg_pruned": 0,
  "rg_loaded": 2
}
```

在任意 Python / SQL 会话中，可随时通过 `con.storage_stats()` 或 `SELECT * FROM tqex_storage_stats()` 观察 9 列存储与显存 LRU 占用（不会清空 `tqex_hook_status()`）：

```python
from tqex import connect

with connect("analytics.duckdb", mode="auto", device="cuda:0", read_only=True) as con:
    rows = con.execute(
        "SELECT url, COUNT(*) AS hits FROM events WHERE url LIKE '%checkout%' "
        "GROUP BY url ORDER BY hits DESC LIMIT 5"
    ).fetchall()
    status = con.status()
    storage = con.storage_stats()
    print(rows, status["physical_variant"], storage)
```

### 外部用户 Ad-Hoc CLI 与可插拔存储边界说明

- **只读且已 `CHECKPOINT` 的 `.duckdb` 表（`--read-only`）**：自动获得完整压缩 GPU 加速（`RowGroupPruner`、`GpuSparseRgCache`、`COL_FIXED_COMP`、`COL_VARCHAR_NATIVE_COMP` 与统一 `FragmentPushdown`）。
- **直接本地 `.parquet`（`read_parquet(...)`）与 `.vortex`（`read_vortex(...)`）查询**：通过 `ParquetDirectAdapter`（配合 GPU `SNAPPY`/`LZ4_RAW`/`libnvcomp` 块解压与 `< 1 ms` Footer/ColumnIndex 裁剪）和 `VortexDirectAdapter`（原生解析 `VTXF` FastLanes + FSST）加速，对远程文件系统、加密或嵌套复杂类型安全 fail-closed。
- **可写/未执行 `CHECKPOINT` 的 `.duckdb` 表**：安全 fail-closed 至标准执行路径，零报错且绝无脏缓存（`col_layout = 'COL_ABSENT'`、`resident_bytes = 0`）。

纯 CPU 主机可使用 `--mode tqex-hybrid --device cpu`（或 `--mode auto` 允许不支持的 SQL 自动回退至 DuckDB）。`.venv/bin/tenzza sql`、`.venv/bin/tqex sql` 与 `.venv/bin/python -m tqex sql` 等价；`tqex.connect()` 会自动发现仓库内的扩展构建产物，也可通过 `TQEX_DUCKDB_EXTENSION` 指定路径。零安装体验请直接打开 [notebooks/tqex_gpu_quickstart.ipynb](notebooks/tqex_gpu_quickstart.ipynb)。

---

## 执行模式

| 模式 | 整查询执行引擎 | 当前行为 |
|---|---|---|
| `auto`（默认） | TenzzaDB 或 DuckDB | 优先将支持的查询整体下沉为无子节点整查询根节点（三层执行架构）；对整查询暂未覆盖的复杂查询，统一的 `FragmentPushdown` 自动将符合条件的叶子与流式 GPU 算子下推至 `PhysicalGpuFragmentSource` / `PhysicalGpuFragmentOperator`，其余部分由 DuckDB 1.3.0 无缝执行。 |
| `tqex-gpu` | TenzzaDB（纯 GPU） | 严格要求整查询在 NVIDIA CUDA 或 AMD ROCm（`cuda:N`）的零 LibTorch `libtqex_rocm_fast.so` 上以无子节点根节点执行；永不静默降级到 CPU。 |
| `tqex-hybrid` | TenzzaDB（GPU 或 CPU） | 在单个无子节点整查询原生计划上执行于选定 GPU 或 CPU 后端。 |
| `duckdb` | DuckDB 1.3.0 | 完整执行 DuckDB CPU 计划，同时作为独立 SQL 正确性 Oracle。 |

---

## 多负载验证与实测基准

TenzzaDB 开箱即用，支持亿行级分析负载，全程无需任何自定义 `TQEX_*` 容量调优环境变量（`"tuned": "no"`）：

- **任意 DuckDB / Parquet / Vortex SQL CLI 验证**：`test/test_sql_cli.py`、`test/test_parquet_direct_storage.py` 与 `test/test_vortex_direct_storage.py` 端到端验证任意表结构、`physical_variant`、`storage_backend` / `io_transport` 与安全 fail-closed 行为。
- **3 级随机 SQL 生成器与 `ddmin` 最小化器**：`test/test_sql_generator_smoke.py` 与 `test/test_random_sql_fuzz.py` 覆盖全部 7 种 DuckDB 编码 + Parquet + 真实 `VTXF` Vortex + 边界值、子计划边界等价性、SQLancer TLP、状态并发不变性（`Cold == Hot == 256MB-Evicted == parallel=4`）与自动最小化复现。
- **TPC-H SF1（22/22 全量通过）**：GPU `--require-native` 与 `tqex-hybrid` 均实现 **22/22 PASS**（零 Oracle 偏差、零回退、零 DuckDB 物理子节点），SF0.01 CPU CI 同步 **22/22 PASS**。
- **ClickBench 100M 官方协议（43/43 全量通过，`2026-12-06`）**：在官方 99,997,497 行 `hits` 表上通过真实 `benchmarks/clickbench/` HTTP/TSV 生命周期（每查询重启服务）、默认 `mode="auto"`、零 `TQEX_*` 调优实测，并通过上游 `ClickBench/validate-results.py` 校验（[RTX 4090 JSON](benchmarks/clickbench/results/20261206/local-rtx4090-24gb.json)）：
  - **本地 NVIDIA RTX 4090 24 GB（`sm_89`，CUDA 13.1，Warm OS 页缓存 / `drop_caches=false`）**：Cold 总耗时 **`8.1018 s`**（偏移几何均值 **`125.88 ms`** — 较 Run 1 的 `97.884 s` 快 **`12.08×`**，Cold 总耗时快于同机 32 核 `ClickHouse 26.12.1.1868` 的 `9.073 s`），Hot 总耗时 **`0.1966 s`**（偏移几何均值 **`4.24 ms`**，较同机 32 核 ClickHouse 快 **`34.5×`**，快于 ClickBench 全赛道 #1 `intent-gizmosql` `2.64×`、SiriusDB GH200 `5.47×`），**43/43 实时 DuckDB 1.3.0 Oracle PASS**、**43/43 `FAST_ONLY`**。常驻模式 43Q：Cold **`2.3225 s`**、Hot **`0.2499 s`**，峰值显存 `17.2 GB`、14 次无错 LRU 淘汰、**0 OOM**。
  - **云端 AMD Instinct MI300X 192 GB HBM3（`gfx942`，ROCm 7.2.4，43/43 实时 Oracle PASS、43/43 `FAST_ONLY`）**：Warm OS 页缓存（`drop_caches=false`）Cold **`6.058 s`** / Hot **`0.280 s`**；真冷盘（每条查询前执行 `sync && echo 3 > /proc/sys/vm/drop_caches`）Cold **`18.670 s`** / Hot **`0.283 s`**。
- **上游 `ClickBench/random/`（`20261112`，100M 行）对决 ClickHouse（`2026-12-06`）**：TenzzaDB 总墙钟 **`31.054 s`**（`90/90 ok`）快于同机 32 核 ClickHouse（`49.379 s`）**`1.59×`**，偏移几何均值快 **`2.37×`**（赢下 `23/30` 查询，`widening = 1.75× <= 2.0× -> production`）。详情见 [多负载验证与基准方法](docs/benchmarks.md) 与 [官方 ClickBench 套件](benchmarks/clickbench/README.md)。

---

## 项目结构

```text
TQEX/                         # TenzzaDB 仓库根目录
├── Makefile                  # 一键 setup / build / build-server / lint / test / bench-clickbench / clean
├── tqex/                     # 公共 Python SQL API（含 storage_stats）与 `tenzza` / `tqex` 命令行工具
├── duckdb_extension/         # DuckDB 1.3.0 优化器 Hook 与 73 列状态表函数（tqex_hook_status.cpp）
│   └── src/
│       ├── planner/          # 统一 Fragment IR、FragmentPushdown、ExprProgramLowerer 与模块化 native_plan_*.cpp
│       ├── runtime/          # KernelRegistry、PhysicalGpuFragment、c_abi_bridge 与模块化 exec_*.cpp（0 个 .inc）
│       └── storage/          # CompressedStorageSource、AsyncIoTransport 与 DuckDB / Parquet / Vortex 适配器
├── native/                   # C++20 / CUDA / ROCm HIP 算子、C ABI、AOT TileLang 与零 GIL C++ 服务
│   ├── include/              # 9 个纯 C ABI 头文件（零 LibTorch/DuckDB 暴露）
│   ├── runtime/              # gpu_codec.hip、ScratchArenaPool、duckdb_semantics.hpp、tcr_prim_compat.hpp
│   ├── tcr/                  # 10 个零 LibTorch CUB/rocPRIM 原语 + TcrWindow / TcrSetOps
│   ├── string_engine/        # 5 层 GPU 字符串引擎（S1..S5）
│   ├── expr_engine/          # 4 变体 GPU 表达式引擎（E1..E4）
│   ├── kernels/              # 多变体 GroupBy（A0..A8）、Complex Join（J1..J6）、多键 GPU Sort
│   ├── server/               # 零 GIL 多线程 C++ HTTP/TSV 服务（tenzza_http_server.cpp）
│   ├── src/                  # PinnedRingPool、压缩 GPU 列存、AOT TileLang 生成产物与冻结 CPU ATen 算子
│   └── tilelang/             # 28 个 TileLang PrimFunc、双后端代码生成器与单元测试
├── verification/             # 3 级 SQL 生成器、Zeller ddmin 最小化器、Level-1 Oracle 矩阵与 regressions/
├── scripts/
│   ├── ci/                   # 递归 Anti-Hack、ROCm 可移植性与 TileLang 代码生成同步守卫
│   └── evolve/               # 可信基线热点分析器与 4-Gate 验证器（profile_workload.py、verify_candidate.py）
├── .agents/skills/           # SkySynth 5 角色自主算子演化 Skill（tenzza-evolve/SKILL.md）
├── benchmarks/clickbench/    # 兼容 ClickHouse/ClickBench 的官方基准套件与 Oracle 验证器
├── notebooks/                # Google Colab GPU 快速开始笔记本
├── test/                     # 契约、CLI、CI 守卫、线程上限、存储、并发、演化守卫与 Fuzz 测试
├── test_workloads/clickbench/# ClickBench 集成与原生 C ABI 单元测试
├── test_workloads/tpch/      # 标准 TPC-H 数据生成、22 条 SQL、Oracle 与零 LibTorch GPU 测试
├── docs/                     # 架构、算子支持矩阵、新增算子指南、SQL 接口、基准与排障文档
└── legacy/                   # 归档的早期 Python 原型引擎（活跃代码零引用，见 legacy/README.md）
```

---

## 开发、扩展与文档

- [文档索引](docs/README.md)
- [算子支持矩阵（9 个公共 C ABI 头文件、压缩编码与变体参考）](docs/operator-support-matrix.md)
- [如何新增 GPU 算子与 SkySynth `tenzza-evolve` 指南](docs/extending-kernels.md)
- [系统架构（三层执行架构与多流并发设计）](docs/architecture.md)
- [SQL 接口、73 列状态字段与 9 列存储遥测](docs/sql-interface.md)
- [多负载验证与基准方法](docs/benchmarks.md)
- [官方 ClickBench 套件](benchmarks/clickbench/README.md)
- [故障排查](docs/troubleshooting.md)
- [Roadmap](docs/roadmap.md)
- [贡献指南](CONTRIBUTING.md)

TenzzaDB 由 TenzzaLab 维护，采用 [Apache License 2.0](LICENSE)。
