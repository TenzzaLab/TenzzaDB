# TQEX

[English source / authoritative README](README.md) | 简体中文译文

本文档是英文 README 的中文说明；如有差异，以 [README.md](README.md) 为准。

**TQEX 是一个通用的开源 GPU 分析型 SQL 引擎：基于 DuckDB 1.3.0（SQL 前端/Catalog/无缝回退）+ Oracle 验证的两层算子融合（Two-Tier Kernel Fusion：粗粒度 AOT TileLang/融合 GPU 算子 + 细粒度可组合 TCR 算子，对 SQL 算子 M:N 映射）+ Kernel 选择优化器 + 自适应 GPU 列存（同时支持 NVIDIA CUDA 与 AMD ROCm）。**

[Colab 快速体验](notebooks/tqex_gpu_quickstart.ipynb) · [算子支持矩阵](docs/operator-support-matrix.md) · [新增融合算子指南](docs/extending-kernels.md) · [系统架构](docs/architecture.md) · [SQL 接口](docs/sql-interface.md) · [基准测试](docs/benchmarks.md) · [贡献指南](CONTRIBUTING.md)

用户输入任意标准 SQL。DuckDB 1.3.0 负责解析、绑定、catalog 与逻辑优化；随后整条查询要么下沉为一个无 DuckDB 物理子节点的 `PhysicalTqexExecution`（`native_physical_children = 0`），要么在 `--mode auto` 下无缝回退到 DuckDB CPU（`duckdb_fallback`）：

- **第一层（`fused`）— 粗粒度 AOT TileLang 与常驻 GPU 列存算子**：25 个 AOT 编译的 TileLang 算子（同时生成 CUDA `.cu` 与 AMD ROCm `.hip`，C++ 运行时零 Python/TVM 依赖）与 16 个常驻 GPU 列存算子，直接在显存常驻的 `COL_FIXED`（含 64K 行 ZoneMap）、自动流式全局字典 `COL_VARCHAR_DICT` 以及 GPU 原生解码 FSST（`COL_VARCHAR_COMP`）上执行，且不加载 LibTorch。
- **第二层（`tcr_pipeline`）— 细粒度可组合 TCR 算子与 Stage Graph**：基于 AST 驱动的通用连接聚合、精确 128 位 `DECIMAL`、1–8 键复合分组与多路哈希 Stage Graph，在 GPU 与 CPU 上完整覆盖复杂多表查询（如 TPC-H 22/22）。

---

## 快速开始（零配置运行 SQL）

当前仓库以源码包 + 原生 C++20 / CUDA / ROCm / DuckDB 1.3.0 扩展形式提供，支持 Linux、Python 3.11+、C++20 编译器与 CUDA/ROCm 工具链（纯 CPU 环境可传 `CPU=1`）：

```bash
# 1. 创建 .venv、安装锁定依赖与 `tqex` 命令行入口，并拉取 DuckDB v1.3.0 源码
make setup
# （纯 CPU 主机：`make setup CPU=1`）

# 2. 编译原生 GPU/CPU 库（自动检测本机 GPU SM 架构）与 DuckDB 扩展
make build
```

对任意非基准测试表（例如 `events`）直接执行标准 SQL，并通过 `--read-only` 开启跨查询常驻 GPU 列存复用、`--show-status` 查看白盒执行状态：

```bash
.venv/bin/tqex sql \
  --database analytics.duckdb \
  --mode tqex-gpu \
  --device cuda:0 \
  --read-only \
  --require-native \
  --show-status \
  --query "SELECT url, COUNT(*) AS hits FROM events WHERE url LIKE '%checkout%' GROUP BY url ORDER BY hits DESC LIMIT 5"
```

查询结果输出到 `stdout`，`--show-status` 将包含 `kernel_tier` 与 `operator_family` 的 JSON 状态输出到 `stderr`（节选）：

```json
{
  "requested_mode": "tqex-gpu",
  "selected_engine": "tqex",
  "support_code": "SUPPORTED",
  "kernel_tier": "fused",
  "operator_family": "filtered_string_contains_grouped_agg",
  "native_physical_children": 0,
  "cpu_fallback_executions": 0
}
```

纯 CPU 主机可使用 `--mode tqex-hybrid --device cpu`（或 `--mode auto` 允许不支持的 SQL 自动回退至 DuckDB）。`.venv/bin/tqex sql` 与 `.venv/bin/python -m tqex sql` 等价；`tqex.connect()` 会自动发现仓库内的扩展构建产物，也可通过 `TQEX_DUCKDB_EXTENSION` 指定路径。零安装体验请直接打开 [notebooks/tqex_gpu_quickstart.ipynb](notebooks/tqex_gpu_quickstart.ipynb)。

---

## 执行模式

| 模式 | 整查询执行引擎 | 当前行为 |
|---|---|---|
| `auto`（默认） | TQEX 或 DuckDB | 支持的查询进入无子节点 `PhysicalTqexExecution`（`fused` / `tcr_pipeline`）；不支持的查询透明回退至 DuckDB 1.3.0（`duckdb_fallback`）。 |
| `tqex-gpu` | TQEX（纯 GPU） | 全部关系计算在 NVIDIA CUDA 或 AMD ROCm（`cuda:N`）上执行；永不静默降级到 CPU。 |
| `tqex-hybrid` | TQEX（GPU 或 CPU） | 在单个无子节点原生计划上执行于选定 GPU 或 CPU 后端；多 fragment 的 CPU-GPU 混合调度与有界交换仍在 [Roadmap](docs/roadmap.md) 中，尚未宣称实现。 |
| `duckdb` | DuckDB 1.3.0 | 完整执行 DuckDB CPU 计划，同时作为独立 SQL 正确性 Oracle。 |

---

## 多负载验证与基准表现

TQEX 开箱即用，支持亿行级分析负载，无需任何自定义 `TQEX_*` 容量调优环境变量（`"tuned": "no"`）：

- **任意 Parquet / DuckDB SQL CLI 验证**：`test/test_sql_cli.py` 端到端验证任意表结构、`fused` / `tcr_pipeline` / `duckdb_fallback` 状态与 4 种 CLI 错误恢复路径。
- **随机 Schema 与随机 SQL 差分 Fuzz**：`test/test_random_sql_fuzz.py` 生成随机表名、列名、混合类型、NULL、UTF-8 与 URL，在 `require_native=True` 下与 DuckDB Oracle 逐行比对，零偏差。
- **TPC-H SF1（22/22 全量通过）**：基于 AST 驱动的连接聚合与 Stage Graph，`tqex-gpu` 与 `tqex-hybrid` 均实现 **22/22 PASS**，零 Oracle 偏差、零回退、零 DuckDB 物理子节点。
- **ClickBench 100M（43/43 全量通过）**：官方 99,997,497 行 `hits` 表、逐查询重启 Hot Run 与三阶段平局感知 Oracle 已验证基线成绩为 **RTX 4090 24 GB：`0.225 s` 总耗时 / `4.27 ms` 几何均值**，**Colab A100-80GB：`0.308 s` / `5.56 ms`**（43/43 PASS，43/43 `FAST_ONLY`，详见 [SOTA 基线报告](docs/benchmarks/2026-12-06-clickbench-100m-gpu-sota-hot-run.md) 与 [官方 ClickBench 套件](benchmarks/clickbench/README.md)）。重构后的官方协议复测与 `ClickBench/random/` 对比 ClickHouse 结果将在 `benchmarks/clickbench/results/` 同步更新。

---

## 项目结构

```text
TQEX/
├── Makefile                    # 一键 setup / build / lint / test / bench-clickbench / clean
├── tqex/                       # 公共 Python SQL API 与 `tqex` 命令行工具
├── duckdb_extension/           # DuckDB 1.3.0 优化器 Hook、AST Lowerer 与无子节点执行器
├── native/                     # C++20 / CUDA / ROCm HIP 算子、C ABI 与 AOT TileLang 代码生成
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
- [算子支持矩阵（1-to-1 C ABI 与快速路径参考）](docs/operator-support-matrix.md)
- [如何新增融合 GPU 算子（TileLang / HIP）](docs/extending-kernels.md)
- [系统架构](docs/architecture.md)
- [SQL 接口与状态字段](docs/sql-interface.md)
- [多负载验证与基准方法](docs/benchmarks.md)
- [官方 ClickBench 套件](benchmarks/clickbench/README.md)
- [故障排查](docs/troubleshooting.md)
- [Roadmap](docs/roadmap.md)
- [贡献指南](CONTRIBUTING.md)

TQEX 由 TenzzaLab 维护，采用 [Apache License 2.0](LICENSE)。
