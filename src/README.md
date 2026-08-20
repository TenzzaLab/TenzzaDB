# TQEx 源代码结构

TQEx (Tensor Query Execution) 是一个基于PyTorch张量的高性能SQL查询执行引擎，专为GPU/CPU混合计算环境设计。本文档介绍了src/目录下的代码结构和各个模块的功能。

## 目录结构

```
src/
├── storage/                    # 数据存储层
├── execution/                  # 查询执行层
├── Query_Context/             # 查询上下文管理
├── Metadata_Controller/        # 元数据控制器
├── Reader/                    # 数据读取器
├── parser/                    # SQL解析器（旧实现）
└── planner/                   # DuckDB 计划桥接（新 SQL 前端）
```

## 核心模块介绍

### 1. Storage 模块 (`storage/`)

数据存储层，提供高效的数据结构和存储管理功能。

**主要组件：**
- **Table**: 主要的数据表结构，由多个列组成
- **Column**: 数值类型列的基础类（INT、DECIMAL、转换后的DATE、CHAR(1)等）
- **CharColumn**: 字符串数据的专用列实现
- **DataType**: 支持的数据类型枚举
- **TensorString**: 张量字符串操作的抽象基类
- **TQP_String**: TQP系统的基础字符串实现（未充分测试）
- **VarChar_String**: TQEx的主要张量字符串类，支持GPU加速

**核心功能：**
- 列式数据存储和操作
- 内存优化和GPU/CPU混合计算
- 字符串操作和模式匹配
- 数据类型转换和验证
- 空值处理和掩码操作

### 2. Execution 模块 (`execution/`)

查询执行层，实现各种SQL操作符的执行逻辑。

**主要子模块：**
- **operator/**: 操作符实现
  - **join/**: 连接操作
    - **Join_Templates/**: 连接模板和抽象基类
    - **Index_Join/**: 基于索引的连接算法
    - **Foreign_Key_Join/**: 外键连接优化
  - **aggregate/**: 聚合操作
  - **filter/**: 过滤操作
  - **projection/**: 投影操作

**核心功能：**
- SQL操作符的高效实现
- 多种连接算法（Inner、Semi、Anti、Outer）
- 并行执行和GPU加速
- 查询优化和性能调优

### 3. Query Context 模块 (`Query_Context/`)

查询上下文管理，提供单设备和并行查询执行环境。

**主要组件：**
- **Context_Template**: 查询上下文的抽象基类
- **DB_Context**: 单设备查询上下文，用于本地数据库操作
- **Parallel_Query_Context**: 多设备并行查询上下文，用于分布式操作
- **Table_Manager**: 表加载和管理工具，提供磁盘到CPU内存的缓存
- **Table_Meta_Info**: 并行执行模式下的表分区和分布元数据

**核心功能：**
- 查询执行环境管理
- 表分区和分布策略
- 并行查询协调
- 元数据管理和优化

### 4. Metadata Controller 模块 (`Metadata_Controller/`)

元数据控制器，管理数据库元数据和表结构信息。

**主要功能：**
- 数据库模式管理
- 表结构定义
- 索引和约束管理
- 统计信息维护

### 5. Reader 模块 (`Reader/`)

数据读取器，负责从存储系统加载数据。

**主要功能：**
- 分块数据读取
- 多种数据格式支持
- 内存优化加载
- 并行数据读取

### 6. Parser 模块 (`parser/`)

SQL解析器（旧实现，新流程中已由 `planner/` 的 DuckDB 前端取代）。

**主要组件：**
- **Expression_Parser/**: 表达式解析
- **table_parser.py**: 表结构解析
- **aggergate_parser.py**: 聚合操作解析
- **utils.py**: 解析工具函数

**核心功能：**
- SQL语法解析
- 查询计划生成
- 表达式求值
- 优化建议

### 7. Planner 模块 (`planner/`)

新的 SQL 前端：通过 DuckDB 扩展（`duckdb_extension/`）完成解析、绑定与优化，将逻辑计划导出为 JSON，再由执行器翻译为 TQEx 算子执行。

**主要组件：**
- **duckdb_tqex_bridge.py**: `TqexPlannerSession`，加载扩展、注册 TQEx schema、获取计划及分段计时
- **tqex_node_factory.py**: `execute_tqex_plan`，将计划 JSON 分发到 TABLE_SCAN / FILTER / PROJECTION / HASH_GROUP_BY / JOIN / ORDER_BY / TOP_N / LIMIT 等算子

## 技术特点

### 1. 高性能计算
- **GPU加速**: 利用CUDA进行大规模并行计算
- **内存优化**: 列式存储和内存池管理
- **向量化操作**: 基于PyTorch张量的高效操作

### 2. 可扩展架构
- **模块化设计**: 清晰的模块边界和接口
- **插件化操作符**: 易于扩展新的SQL操作符
- **多设备支持**: 支持CPU/GPU混合计算

### 3. 查询优化
- **智能分区**: 基于数据特征的自动分区策略
- **并行执行**: 多设备并行查询处理
- **缓存优化**: 智能数据缓存和预取

## 使用示例

### 基本表操作
```python
from src.storage import Table, Column, DataType

# 创建列
col1 = Column(torch.tensor([1, 2, 3]), DataType.int, 'cuda:0')
col2 = Column(torch.tensor([1.1, 2.2, 3.3]), DataType.float, 'cuda:0')

# 创建表
table = Table(['id', 'value'], [col1, col2])

# 获取DataFrame用于显示
df = table.get_DataFrame()
```

### 查询上下文使用
```python
from src.Query_Context import DB_Context, Table_Manager

# 创建表管理器
manager = Table_Manager()

# 从SQL创建查询上下文
context = manager.create_new_context_from_sql("SELECT * FROM orders")

# 执行查询
result = context.get_dataframe_by_name('result')
```

## 开发指南

### 1. 添加新的操作符
1. 在`execution/operator/`下创建新的操作符目录
2. 实现操作符的抽象接口
3. 添加相应的测试用例

### 2. 扩展数据类型支持
1. 在`storage/datatype.py`中添加新的数据类型
2. 在`storage/column.py`中实现对应的列类
3. 更新相关的工具函数

### 3. 优化查询性能
1. 分析查询执行计划
2. 优化数据分区策略
3. 调整GPU/CPU计算比例

## 性能特性

- **内存效率**: 列式存储减少内存占用
- **计算效率**: GPU并行计算加速查询执行
- **I/O优化**: 智能缓存和预取机制
- **扩展性**: 支持大规模数据集处理

## 依赖关系

- **PyTorch**: 核心张量计算框架
- **Pandas**: 数据分析和处理
- **NumPy**: 数值计算支持
- **DuckDB**: 新的 SQL 前端（parser/optimizer），经 `duckdb_extension` 导出计划 JSON
- **CUDA**: GPU加速计算（可选）

## 贡献指南

1. 遵循现有的代码风格和注释规范
2. 为新功能添加完整的文档和测试
3. 确保代码通过所有linter检查
4. 提交前进行充分的性能测试

---

*本文档持续更新中，如有问题或建议，请提交Issue或Pull Request。*
