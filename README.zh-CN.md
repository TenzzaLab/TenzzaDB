# TQEX

[English source / authoritative README](README.md) | 简体中文译文

本文档是英文 README 的稳定中文摘要；如有冲突，以 [README.md](README.md) 为准。动态的逐查询性能数据只维护在 [benchmark 文档](docs/benchmarks.md) 中。

**TQEX 是一个 SQL-first 查询引擎：DuckDB 负责 SQL 前端，C++20 LibTorch/ATen 负责 CPU/GPU 后端执行。**

用户输入标准 SQL。DuckDB 负责解析、绑定、catalog 和逻辑优化；随后整条查询只属于 DuckDB 或 TQEX 中的一个引擎。原生查询使用一个无 DuckDB 物理子节点的 `PhysicalTqexExecution`，不会把 DuckDB 与 TQEX 算子拼接成一棵执行树。

## 快速开始

当前仓库发布源码包，需要 Linux、Python 3.11+、CMake、Ninja、C++20 编译器；`tqex-gpu` 还需要与 PyTorch 匹配的 CUDA 或 ROCm 工具链：

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install cmake ninja pytest
git clone --depth 1 --branch v1.3.0 https://github.com/duckdb/duckdb.git third_party/duckdb
git clone --depth 1 --branch v1.3.0 https://github.com/duckdb/extension-ci-tools.git third_party/extension-ci-tools
make -C native
env PATH="$PWD/.venv/bin:$PATH" make -C duckdb_extension
```

Linux 上使用 ROCm 版 LibTorch、HIP 工具链和 CMake 3.21+ 时，`make -C native` 默认构建完整库和轻量库，旧目录缓存的 OFF 也会自动升级。两者保留在 `native/build` 即可，不用指定 `.so` 路径。需要关闭时，在 make 命令行或环境中显式设置 `TQEX_ROCM_STRING_KERNELS=OFF`；取消设置后再次普通构建即恢复默认。

Linux 默认扩展使用宿主 DuckDB wheel 的符号；静态嵌入另一份 DuckDB 会让内置函数身份不同，即使结果正确也可能无法进入原生扫描优化。

执行一条 DuckDB CPU SQL：

```bash
.venv/bin/python -m tqex sql \
  --mode duckdb \
  --cpu-threads 8 \
  --query "SELECT 42 AS answer"
```

要求整条查询通过 TQEX CUDA 后端，并显示 native 状态：

```bash
.venv/bin/python -m tqex sql \
  --mode tqex-gpu \
  --device cuda:0 \
  --read-only \
  --require-native \
  --show-status \
  --query "SELECT 42 AS answer"
```

wheel 不打包 DuckDB 扩展和 LibTorch 原生库。`tqex.connect()` 会发现仓库中的构建产物，也可以通过 `TQEX_DUCKDB_EXTENSION` 指定 `tqex_planner.duckdb_extension`。更多参数见 [SQL interface](docs/sql-interface.md)。

## 执行模式

| 模式 | 整查询所有者 | 当前行为 |
|---|---|---|
| `duckdb` | DuckDB | 完整 DuckDB CPU 计划，也是独立性能基线。 |
| `tqex-gpu` | TQEX | 支持的关系计算全部通过 LibTorch CUDA；不会自动降级到 CPU。 |
| `tqex-hybrid` | TQEX | TQEX 持有一个 childless 计划，当前整计划放到 LibTorch CPU 或 CUDA backend；基于 fragment 的 CPU-GPU placement/exchange 尚未宣称完成。 |
| `auto` | DuckDB 或 TQEX | prepare 阶段选择一个完整引擎，不做跨引擎算子拼接。 |

## 当前验证状态

- ClickBench 1M：43/43 SQL 在 required-native pure GPU 和 hybrid 两种模式中匹配 DuckDB oracle，零 fallback。
- TPC-H SF1：22/22 SQL 在两种 required-native 模式中匹配 DuckDB oracle，零 fallback。
- 完整性能门禁仍未完成：每条查询都要相对旧 master/Python TQEX 和独立 DuckDB CPU 基线达到至少 2 倍。
- 最多使用 8 个 CPU cores，每个 DuckDB 连接限制为 6 GB；pure-GPU 性能口径假定计时前数据已经驻留在所选 GPU。

[benchmark 文档](docs/benchmarks.md) 区分当前 43/22 条全量验收与 Q6/Q10/Q14 等 dated development slice，也保留旧的 Python 迁移路径证据。ClickBench 10M 和 TPC-H SF10 是后续规模实验；不要直接运行已知不安全的 ClickBench 100M 全查询 verifier。

## 项目结构

```text
TQEX/
├── tqex/                    # 对外 Python SQL API 和 CLI
├── duckdb_extension/        # DuckDB hook、native lowering、childless root
├── native/                  # C++20 LibTorch/ATen tensor 算子和 C ABI
├── src/                     # 迁移期保留的旧 Python 引擎/基线
├── test_workloads/TPCH/     # 历史路径：ClickBench 工具与 native tests
├── test_workloads/tpch/     # canonical TPC-H 数据、SQL、oracle 与测试
├── test/                    # 公共契约测试与历史 profiling experiments
└── docs/                    # 架构、SQL、benchmark、roadmap、排障
```

关键入口：

- `tqex/connection.py`、`tqex/cli.py`：SQL API/CLI；
- `duckdb_extension/src/tqex_optimizer_hook.cpp`：整查询选择；
- `duckdb_extension/src/tqex/native_plan.cpp`：DuckDB 计划 lowering；
- `duckdb_extension/src/tqex/native_stage_graph.cpp`：typed stage graph；
- `duckdb_extension/src/tqex/physical_tqex_execution.cpp`：childless 执行根；
- `native/include/`、`native/src/`：C ABI 与 LibTorch/ATen 算子。

## 文档

- [文档索引](docs/README.md)
- [架构](docs/architecture.md)
- [SQL interface](docs/sql-interface.md)
- [Benchmark 方法与结果](docs/benchmarks.md)
- [贡献指南](CONTRIBUTING.md)
- [故障排查](docs/troubleshooting.md)
- [Roadmap](docs/roadmap.md)

TQEX 由 TenzzaLab 维护，采用 [Apache License 2.0](LICENSE)。
