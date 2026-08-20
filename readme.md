# 项目代码结构
```
src/ TQEx 核心代码实现
  ├── storage/                    # 数据存储层
  ├── execution/                  # 查询执行层
  ├── Query_Context/             # 查询上下文管理
  ├── Metadata_Controller/        # 元数据控制器
  ├── Reader/                    # 数据读取器
  └── parser/                    # SQL解析器
test/ 包含一些实验和测试以及画图的脚本
  └── ...
test_workloads/ 包含所有我们要结构化测试的workloads
  └── ...
cpnfig.py: 包含所有system configurations， 包括是否enable parallel；
```

---
### 数据管理与导入（配合 config.py 与 Metadata_Controller/）
- 配置文件：`config.py`
  - `metadata_root`：元数据根目录（默认 `metadata/`）
  - `storage_root`：数据库表存储目录（默认 `storage/`）
  - `master_device` / `device_list`：设备设置（单机/多设备）
  - `parallel`：是否启用并行查询上下文
  - `disable_agg_opt` / `disable_join_opt`：是否关闭相应的优化（消融实验）

- 元数据管理：`src/Metadata_Controller/MetadataManager.py`
  - 支持注册新数据库， 并注册数据库表，以及实现表的导入
  - 记录metadata，以及对导入的table进行持久化存储和管理

- 数据创建与导入（概念流程）
  1) 在 `Metadata_Controller` 中为数据库与表注册元数据（表名、列名、列类型、是否可空等）。
  2) 将原始数据（CSV/Parquet/二进制等）通过 `Reader/` 中的工具加载并进行预处理、保存为 `storage.Table`。
  3) 将转换后的 `Table` 以pickle形式持久化到 `storage_root/DATABASE_NAME` 目录下，DATABASE_NAME是数据库名称，文件名称为`{TABLE_NAME}.tt`,tt是tensor table的简称，后续可以直接读入预处理之后的.tt文件。
  4) 运行时，`Table_Manager` 会从磁盘快速加载对应表进入内存，然后在按照query context的需要进行clone以及partition并transfer到对应的XPU。

- 数据存放位置
  - 元数据：`metadata_root/`（数据库的基本信息以及数据库中table的metadata，包括DDL、column name以及对应的数据类型等）
  - 表数据：`storage_root/`（每个数据库中预处理过的 `Table` 对象，如 `.tt`/pickle 文件）

---

### 数据库/表注册与导入指南（以test_workloads/TPCH/init_db.py）

- 脚本位置：`test_workloads/TPCH/init_db.py`
- 关键依赖：
  - `src.Metadata_Controller.MetadataManager`
  - `test_workloads.TPCH.info.ddl`（提供`table_names`记录database中所有table名称；与`table_info`所有的table的DDL statement）
  - `test_workloads.TPCH.tpch_config`（提供`database_name`与`original_path`）

- 典型用法（摘自脚本要点）：
```python
import os, sys
home_path = os.getcwd().rsplit('/', maxsplit=2)[0]
sys.path.append(home_path)  # 修改system路径用于识别TQEx modules

from src.Metadata_Controller import MetadataManager
import test_workloads.TPCH.tpch_config as tpch_config
from test_workloads.TPCH.info.ddl import table_names, table_info

if __name__ == '__main__':
    #初始化 MetadataManager
    metadata_manager = MetadataManager()
    database_name = tpch_config.database_name

    # 1) 创建数据库（若不存在）
    assert not metadata_manager.exists_database(database_name)
    metadata_manager.create_database(database_name)

    # 2) 按 DDL 创建表，并从原始 .tbl 导入
    for table_name in table_names:
        # table_info[table_name] 获取对应table的ddl，然后根据DDL注册table信息
        metadata_manager.create_table_using_DDL(database_name, ddl=table_info[table_name])
        # 获得对应的原始table的路径
        input_file_path = os.path.join(tpch_config.original_path, f'{table_name}.tbl')
        # 使用metadata_manager 读入该文件并进行预处理，自动持久化存储于f'{table_name}.tt'
        metadata_manager.load_table(database_name, table_name, input_file_path)
```
---
### test_workloads/
- 包含所有我们要结构化测试的workloads， 每个workload为一个独立的文件夹，包含：
- 结构与内容（以 TPCH 为例）：
  - `tpch_config.py`：TPCH数据集的配置（SF、data generator，其他配置）。
  - `generate_data/`:  TCP-H 数据生成器以相关脚本
    - `tpch-dbgen-master.zip`: TPC-H 官方数据生成器
    - `generate_data.sh`: 一键数据生成脚本，自动解压、编译生成器（`tpch-dbgen-master.zip`），同时自动读取当前`tpch_config.py`中SF并根据该SF生成数据。
  - `init_db.py`：一键初始化脚本（创建数据库、按DDL注册表、从原始`.tbl`导入并持久化为`.tt`）。
  - `info/`：
    - `ddl.py`：包含`table_names`与`table_info`（每张表的DDL定义，字段名/类型/可空性等）。
    - `sql.py`: 包含TPC-H所有query
  - `queries/`: 包含TPC-H所有queries对应的实现。由于现在我们没有实现SQL parser以及optimizer， 因此我们需要基于我们的实现手动实现每一个query。
  - `test_all_queries.py`: 一键测试TPC-H所有query，并获得执行时间以及执行结果
### TPC-H workload 的执行
- How To Run：
  1) 安装对应python依赖：
    ```bash
    cd /TQEx #TQEx的root path
    pip install -i https://pypi.tuna.tsinghua.edu.cn/simple torch==2.2.1+cu121 cudf-cu12==25.8.0 numpy pandas 
    ```
  2) 原始数据（例如TPC-H的`.tbl`），由`generate_data/generate_data.sh`生成，并放在`tpch_config.py`指定的`original_path`目录下；
     ```bash
     wget https://datasets.clickhouse.com/hits_compatible/hits.csv.gz
     zcat hits.csv.gz | head -n 1250000 > hits.csv
     mkdir generate_data
     mv hits.csv TQEx_clickbench/test_workloads/TPCH/generate_data/
     
     ```
  2) 运行`init_db.py`，按DDL创建数据库与表，并将`.tbl`导入、转换为列式的`storage.Table`；转换后的`Table`以`.tt`（tensor table）pickle文件形式持久化到`storage_root/DATABASE_NAME/{TABLE_NAME}.tt`；
    ```bash
     python init_db.py
     ```
  3)  执行所有queries：
     ```bash
     python test_all_queries.py
     ```
- Note:
  - 每个SF对应一个独立的database：`TPCH{SF}`, 所以如果想要测试其他的SF，修改tpch_config.py中的SF并重新执行上述How To Run流程即可。

---

