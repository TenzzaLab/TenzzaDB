# TQEX

[English source / authoritative README](README.md) | 简体中文译文

本文档是英文 README 的中文译文；如有冲突，以 [README.md](README.md) 为准。

这个仓库发布的是源码包。wheel 不打包 DuckDB 扩展或 LibTorch 原生库，需要本地构建后再通过 `TQEX_DUCKDB_EXTENSION` 指向已生成的 `tqex_planner.duckdb_extension` 文件。

TQEX 是一个 SQL-first 的 CPU/GPU 张量查询执行引擎。用户输入标准 SQL；DuckDB 负责解析、绑定和逻辑优化；整条查询随后选择 DuckDB CPU、TQEX 纯 GPU 或 TQEX 内部 CPU-GPU 混合执行。

当前已验证：

- ClickBench 1M 的 43 条 SQL 全部通过 DuckDB oracle（旧的 Python 迁移路径证据）；
- SQL CLI/API、whole-query 执行模式与 required-native 错误契约；
- 无 DuckDB 子节点的 `PhysicalTqexExecution`，已覆盖常量、空结果与 hybrid LibTorch 非分组聚合；
- canonical TPC-H dbgen 和 22 SQL 的 DuckDB 基线；
- RTX 4090 上的 LibTorch/CUDA 原生测试。
- canonical TPC-H Q6 的 exact DECIMAL 路径已在 SF10 的 pure GPU/hybrid 两种模式下通过。
- canonical TPC-H Q14 的 join、PROMO string predicate、双 affine DECIMAL SUM 和最终 ratio 已在 SF1 的 pure GPU/hybrid 两种模式下精确通过；当前 SF1 required-native 覆盖为 2/22。
- TPC-H SF10 Q6 已在相同热驻留、8 核、RTX 4090 口径下验证：`tqex-gpu` 为旧 Python 的 12.99 倍，`tqex-hybrid` 为 15.09 倍；这只是 Q6 切片，不代表完整 22 条已经完成。

完整 TPC-H 22、TPC-H SF10、ClickBench 10M，以及纯 GPU/内部混合 native operator 覆盖仍在迁移中。最终 2 倍性能门禁只在 TPC-H SF10 与 ClickBench 10M 上、用相同 SQL/数据/设备/冷热/物化口径对比旧 Python TQEX；所有运行最多使用 8 个 CPU cores。1M 或小 SF 结果仅用于开发回归。当前 ClickBench 1M SQL required-native 支持为 pure GPU 37/43、hybrid 37/43，零 mismatch、零 DuckDB fallback；Q1-Q8、Q20、Q21、Q30 已在官方 10M 通过，其余当前通过查询仍处于 1M 验证阶段。进度和当前支持范围以英文 [README](README.md)、[architecture](docs/architecture.md) 和 [roadmap](docs/roadmap.md) 为准。

执行顺序固定为先完成 ClickBench 1M 与 TPC-H SF1 的全查询正确性，再分批升级到 10M/SF10。每个 DuckDB target/oracle 连接限制为 6 GB、最多 8 个 CPU 线程，并使用 `.duckdb-tmp/` spill 目录；不再运行 ClickBench 100M 或高于 SF10 的 TPC-H。

## 快速执行 SQL

```bash
.venv/bin/python -m tqex sql \
  --mode duckdb \
  --query "SELECT 42 AS answer"
```

执行模式：

- `duckdb`：整条查询由 DuckDB CPU 执行；
- `tqex-gpu`：整条查询由 TQEX LibTorch CUDA 执行；
- `tqex-hybrid`：整条查询由 TQEX 自己的 CPU/GPU fragment runtime 执行；
- `auto`：prepare 阶段整查询二选一，不做跨引擎拼接。

项目使用 [Apache License 2.0](LICENSE)。
