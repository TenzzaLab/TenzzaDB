import os
import resource
import sys
import time

import torch

home_path = os.getcwd().rsplit('/', maxsplit=2)[0]
sys.path.append(home_path) # ADD PROJECT ROOT TO PYTHON PATH
print(home_path)
from src.catalog import MetadataManager
import test_workloads.JSON.json_config as json_config
from test_workloads.JSON.info.ddl import table_names,table_info


if __name__ == '__main__':
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    start = time.time()
    metadata_manager = MetadataManager()
    database_name = json_config.database_name
    if metadata_manager.exists_database(database_name):
        metadata_manager.drop_database(database_name,force=True)
    metadata_manager.create_database(database_name)
    for table_name in table_names:
        if table_name == "bluesky":
            metadata_manager.create_table_using_DDL(database_name, ddl= table_info[table_name])
            input_file_path = os.path.join( json_config.original_path, f'{table_name}.json')
            metadata_manager.load_table(database_name, table_name,input_file_path)
        else:
            metadata_manager.create_table_using_DDL(database_name, ddl= table_info[table_name])
            input_file_path = os.path.join( json_config.original_path, f'{table_name}.tbl')
            metadata_manager.load_table(database_name, table_name,input_file_path)
    end = time.time()
    print("====================================================================================================")
    print("数据加载完毕，用时")
    print(end - start)
    print("s")
    print(f"TCR_INIT_TOTAL_S={end - start:.9f}")
    print(f"TCR_INIT_PROCESS_HWM_BYTES={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}")
    if torch.cuda.is_available():
        print(f"TCR_INIT_GPU_PEAK_ALLOCATED_BYTES={torch.cuda.max_memory_allocated()}")
        print(f"TCR_INIT_GPU_PEAK_RESERVED_BYTES={torch.cuda.max_memory_reserved()}")
