# TQEX

[English source / authoritative README](README.md) | 简体中文译文

本文档是英文 README 的中文译文；如有冲突，以 [README.md](README.md) 为准。

这个仓库发布的是源码包。wheel 不打包 DuckDB 扩展或 LibTorch 原生库，需要本地构建后再通过 `TQEX_DUCKDB_EXTENSION` 指向已生成的 `tqex_planner.duckdb_extension` 文件。

TQEX 是一个 SQL-first 的 CPU/GPU 张量查询执行引擎。用户输入标准 SQL；DuckDB 负责解析、绑定和逻辑优化；整条查询随后选择 DuckDB CPU、TQEX 纯 GPU 或 TQEX-owned hybrid 模式。当前 hybrid 会把整条 childless 计划放到一个 LibTorch CPU 或 CUDA backend；真正的 CPU-GPU 分片与显式 exchange 仍是下一阶段目标。

当前已验证：

- ClickBench 1M 的 43 条 SQL 全部通过 DuckDB oracle（旧的 Python 迁移路径证据）；
- SQL CLI/API、whole-query 执行模式与 required-native 错误契约；
- 无 DuckDB 子节点的 `PhysicalTqexExecution`，已覆盖常量、空结果与 hybrid LibTorch 非分组聚合；
- canonical TPC-H dbgen 和 22 SQL 的 DuckDB 基线；
- RTX 4090 上的 LibTorch/CUDA 原生测试。
- canonical TPC-H Q6 的 exact DECIMAL 路径已在 SF10 的 pure GPU/hybrid 两种模式下通过。
- canonical TPC-H Q1–Q22 已在 RTX 4090 上通过完整 single-connection SF1 childless required-native pure-GPU 和 hybrid CUDA 两种运行，匹配 DuckDB oracle 且零 fallback；当前双模式正确性覆盖为 22/22，没有剩余查询。
- Q6 的安全 resident 大 morsel 配置为 2.377 ms，对比 DuckDB CPU 4.496 ms，即 1.891 倍，未通过 2 倍门禁。filter CUDA Graph 因 Q5→Q6 状态污染已经禁用，不能作为性能证据；回归的 DECIMAL Graph 实验也已经撤销。
- Q14 已迁移到 persistent ATen hash join，并在只读连接 warm-up 后复用 resident joined result。SF1 pure-GPU 五次样本中位数为 4.970 ms，独立 DuckDB CPU 为 10.592 ms，即 2.131 倍；kernel launch 从旧路径约 214 万降到 cold persistent 的 744，再降到 cache-hit 的 269。旧 Python Q14 不支持 `prefix`，因此这只是 DuckDB 门禁通过，不是双基线或 22 查询验收通过。
- 历史的 TPC-H SF10 Q6 报告曾记录 `tqex-gpu` 为旧 Python 的 12.99 倍、`tqex-hybrid` 为 15.09 倍；它没有独立的计时 DuckDB 基线，只是历史 Q6 切片，不能满足当前验收。

当前验收数据集是 ClickBench 1M 与 TPC-H SF1。两种 TQEX 模式要分别运行完整的 43/22 条 SQL；每一条查询都必须零 fallback、匹配独立 DuckDB oracle，并且相对 master-era Python TQEX adapter 和独立计时的 DuckDB CPU 都至少快 2 倍。所有运行最多使用 8 个 CPU cores，每个 DuckDB 连接限制为 6 GB。当前 ClickBench 1M required-native 正确性为 pure GPU 43/43、hybrid 43/43，TPC-H SF1 双模式正确性为 22/22；两者都还没有发布完整的双基线性能报告，因此最终性能门禁仍未完成。

10M/SF10 仅作为后续可选的规模实验，不是当前发布要求，也不禁止未来在资源护栏下分批运行。不要再次直接启动已知不安全的 ClickBench 100M 全查询 verifier。进度和当前支持范围以英文 [README](README.md)、[architecture](docs/architecture.md)、[benchmarks](docs/benchmarks.md) 和 [roadmap](docs/roadmap.md) 为准。

## 快速执行 SQL

```bash
.venv/bin/python -m tqex sql \
  --mode duckdb \
  --query "SELECT 42 AS answer"
```

执行模式：

- `duckdb`：整条查询由 DuckDB CPU 执行；
- `tqex-gpu`：整条查询由 TQEX LibTorch CUDA 执行；
- `tqex-hybrid`：整条查询由 TQEX 完整持有，当前放到一个 LibTorch CPU 或 CUDA backend；CPU-GPU fragment/exchange 尚未宣称完成；
- `auto`：prepare 阶段整查询二选一，不做跨引擎拼接。

项目使用 [Apache License 2.0](LICENSE)。
