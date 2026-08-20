import os
import sys
# Add repo root to Python path when executed directly.
repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from src.Metadata_Controller import MetadataManager
import test_workloads.TPCH.tpch_config as tpch_config
from test_workloads.TPCH.info.ddl import table_names,table_info


if __name__ == '__main__':

    metadata_manager = MetadataManager()
    database_name = tpch_config.database_name
    if metadata_manager.exists_database(database_name):
        metadata_manager.drop_database(database_name,force=True)
    metadata_manager.create_database(database_name)
    for table_name in table_names:
        metadata_manager.create_table_using_DDL(database_name, ddl= table_info[table_name])
        input_file_path = os.path.join( tpch_config.original_path, f'{table_name}.csv')
        metadata_manager.load_table(database_name, table_name,input_file_path)

