# TQEx_automated

基于 [TQEx](https://github.com/htZhang1011/TQEx) 张量查询引擎的自动化实验版本：接入 **DuckDB 作为 SQL 前端（parser + optimizer）**，把优化后的逻辑计划导出为 JSON，再由 **TQEx 通用计划执行器**翻译成张量算子执行；当前工作负载为 **ClickBench**（43 条单表查询）。

---

## 1. 项目结构

```text
TQEx_automated/
├── config.py                      # 全局配置（路径、设备、并行、消融开关）
├── requirements.txt
├── src/
│   ├── storage/                   # Table / Column / CharColumn / TensorString 存储层
│   ├── execution/operator/        # filter / projection / aggregate / join 算子
│   ├── Query_Context/             # DB_Context（算子调度）、Table_Manager（表缓存）
│   ├── Metadata_Controller/       # 数据库/表元数据与持久化
│   ├── Reader/                    # CSV/.tbl 分块导入 → .tt
│   ├── parser/                    # 旧 Python 解析器（DDL、聚合片段、表达式 AST）
│   └── planner/                   # 【新增】DuckDB 桥 + 计划执行器
├── duckdb_extension/              # 【新增】DuckDB C++ 扩展，导出 TQEx 计划 JSON
├── third_party/                   # 扩展构建依赖（duckdb 源码、extension-ci-tools）
├── test_workloads/TPCH/           # ClickBench 数据 / SQL / runner
│   ├── generate_data/             # hits.csv（原始数据）
│   ├── info/                      # ddl.py（HITS DDL）、sqls.py（43 条 SQL）
│   ├── init_db.py                 # 建库 + 导入 hits.csv
│   ├── main.py                    # ClickBench runner（提交格式 / debug 两种输出）
│   ├── queries/                   # 遗留 TPC-H 手写查询（新流程不再使用）
│   └── test_all_queries.py        # 遗留 TPC-H runner（新流程不再使用）
└── test/                          # 性能分析 / 画图脚本（继承自原项目）
```

## 2. 执行流程

```text
SQL
 └→ DuckDB Parser / Binder / Optimizer        （duckdb_extension 内完成）
     └→ 逻辑计划序列化为 JSON                   （tqex_plan_generator.cpp）
         └→ TqexPlannerSession                 （Python 桥：建连接、注册 TQEx schema）
             └→ TqexPlanExecutor.execute()     （按 op 分发）
                 ├─ TABLE_SCAN   → table.projection()
                 ├─ FILTER       → Filter_Condition + apply_filter
                 ├─ PROJECTION   → Projection_Condition + apply_projection
                 ├─ HASH_GROUP_BY→ Aggregate_Condition + aggregate
                 ├─ JOIN         → Join_Condition + Join
                 └─ ORDER_BY/TOP_N/LIMIT → order_by / apply_index
                     └→ 结果 Table → DataFrame
```

关键文件：

- `src/planner/duckdb_tqex_bridge.py`：DuckDB 会话、schema 注册、计划获取与分阶段计时；
- `src/planner/tqex_node_factory.py`：计划 JSON → TQEx 算子调用、表达式求值、fast path；
- `duckdb_extension/src/tqex_extension.cpp` / `tqex_plan_generator.cpp`：计划生成与 JSON 导出；
- `test_workloads/TPCH/main.py`：基准测试入口。

为兼容 TQEx 执行器，`main.py` 显式禁用了三个 DuckDB 优化器：

```python
DISABLED_OPTIMIZERS = "statistics_propagation,filter_pushdown,late_materialization"
```

（扩展内部还会禁用 `IN_CLAUSE`、`COMPRESSED_MATERIALIZATION`，原因见 `main.py` 注释。）

## 3. 快速开始

### 3.1 环境

推荐 conda 环境（本机为 `myenv`）：Python 3.11 + PyTorch(CUDA) + duckdb 1.3.0。

```bash
conda activate myenv
pip install torch duckdb pandas numpy
```

> `requirements.txt` 仍是原项目的依赖清单（torch / numpy / pandas / cudf），**未包含 duckdb**；Python 侧 duckdb 版本必须与 `duckdb_extension` 的构建版本 ABI 匹配。

### 3.2 编译 DuckDB 扩展（如无已编译产物）

```bash
cd duckdb_extension
make            # 产物: build/release/extension/tqex_planner/tqex_planner.duckdb_extension
```

依赖本地检出的 `third_party/duckdb` 与 `third_party/extension-ci-tools`（未纳入版本控制，需先自行准备），以及 cmake、gcc 等工具链。

### 3.3 初始化数据库

```bash
cd /home/xmw/TQEx_automated
conda run -n myenv python test_workloads/TPCH/init_db.py
```

将 `test_workloads/TPCH/generate_data/hits.csv`（约 5M 行 / 4.2GB）导入为列式 `storage/TPCH/HITS.tt`（约 5.1GB）。

### 3.4 运行 ClickBench

```bash
# 提交格式：43 条查询 × 3 runs，输出 Load time / Data size / 每查询 3 个时间
conda run -n myenv python test_workloads/TPCH/main.py \
    --format clickbench \
    --device cuda:0 \
    --runs 3 \
    --rebuild

# 调试模式：查看单条查询的计划、结果与 plan/execution/materialize 分段耗时
conda run -n myenv python test_workloads/TPCH/main.py \
    --format debug --queries 29 --device cuda:0

# GPU 显存不足时，可按查询隔离子进程运行
conda run -n myenv python test_workloads/TPCH/main.py \
    --format clickbench --isolate-runs --device cuda:0
```

常用参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--queries` | `all` | 逗号分隔的查询 id 或 `all` |
| `--format` | `clickbench` | `clickbench`（提交格式）/ `debug`（详细输出） |
| `--device` | `config.master_device` | 如 `cuda:0`、`cpu` |
| `--runs` | `3` | 每条查询运行次数 |
| `--rebuild` | off | 先删库重建（用于测量 Load time） |
| `--isolate-runs` | off | 每个查询在独立子进程中运行 |
| `--hits-csv` | `generate_data/hits.csv` | 解压后的 hits.csv 路径 |
| `--verbose` | off | clickbench 格式下打印执行日志 |
| `--stop-on-error` | off | 首个查询失败即中止 |

## 4. 配置说明（config.py）

```python
mode = 'New'                        # 'New' / 'TQP' 执行模式
parallel = False                    # 是否启用并行查询上下文
metadata_root / storage_root        # 已锚定到 test_workloads/TPCH/{metadata,storage}
master_device / device_list         # 设备设置
disable_agg_opt / disable_join_opt  # 消融实验开关
```
