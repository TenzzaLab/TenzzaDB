"""
Table Manager for Database Operations

This module provides utilities for managing database tables, including loading
tables from storage(disk), caching loaded tables in CPU memory, and creating 
query contexts from SQL queries, and handling table metadata. It serves as a bridge between the storage layer and the
query execution layer.

The Table_Manager class handles table loading, caching, and context creation
with support for both single-device and parallel execution modes.
"""

import os
import pickle
from collections import Counter, defaultdict

from src.Metadata_Controller import MetadataManager
from src.Query_Context import DB_Context
from src.storage import Table
from src.planner.scan_requirements import collect_scan_requirements
from .Parallel_Query_Context import Parallel_Query_Context, to_parallel_context
import config

class Table_Manager:
    """
    Table manager for database operations.
    
    This class handles table loading, caching, and context creation from SQL queries.
    It provides intelligent table selection based on SQL content and supports
    both single-device and parallel execution modes.
    
    Attributes:
        db (str): Database name
        metadata_controller (MetadataManager): Controller for database metadata
        dict (dict): Cache for loaded tables
        device (str): Default device for table operations
    """

    def __init__(self, db: str):
        """
        Initialize the table manager.
        
        Args:
            db (str): Database name
        """
        self.db = db
        self.metadata_controller = MetadataManager()
        self.dict = {}
        self.device = 'cpu'

    def create_new_context_from_sql(self, sql:str, device):
        """
        Create a new query context from SQL query by intelligently selecting tables.
        
        This method analyzes the SQL query to determine which tables and columns
        are needed, then loads only the necessary data to create an optimized context.
        
        Args:
            sql (str): SQL query string
            device (str): Target device for the context
            
        Returns:
            DB_Context or Parallel_Query_Context: New query context instance
        """
        metadata_controller = self.metadata_controller
        table_list = metadata_controller.list_tables(self.db)
        sql = sql.upper()
        print('[LOG] Init context from SQL')
        selected_tables = []
        selected_table_names = []
        
        for table_name in table_list:
            if table_name in sql:
                table = self.get_table(table_name)
                selected_columns = []
                selected_col_names = []
                
                # Select only columns that appear in the SQL query
                for column_name,column in table.name_dict.items():
                    if column_name in sql:
                        selected_columns.append(column)
                        selected_col_names.append(column_name)
                        
                if len(selected_columns) > 0:
                    # Create table with only selected columns
                    # This handles cases of miss-recognition where a shorter table name
                    # might be matched when a longer one is intended (e.g., 'part' vs 'partsupp')
                    loaded_table = Table(column_names=selected_col_names, columns=selected_columns)
                    if loaded_table.device != device:
                        loaded_table = loaded_table.to_device(device)
                    selected_tables.append(loaded_table)
                    selected_table_names.append(table_name)
                    print(f'[LOG] loading table {table_name}({selected_col_names})')
                else:
                    # Fallback for queries that don't reference explicit columns
                    # (e.g. COUNT(*)): load the whole table.
                    loaded_table = table if table.device == device else table.to_device(device)
                    selected_tables.append(loaded_table)
                    selected_table_names.append(table_name)
                    print(f'[LOG] loading table {table_name}(all columns)')
                    
        print(f'[SUCCESS] Finish init context({selected_table_names})')
        new_context = DB_Context(device = device, table_list=selected_tables, table_names=selected_table_names)
        
        # Convert to parallel context if parallel mode is enabled
        if config.parallel:
            new_context = to_parallel_context(new_context, config.device_list, master_device=device)
        return new_context

    def create_new_context_from_plan(self, plan: dict, device):
        """
        Create a query context from an exported logical plan.

        The plan-aware path keeps only the source columns required by DuckDB's
        scan nodes and records the original source-column ids so later executor
        stages can map them back to the resident column order.
        """
        requirements = collect_scan_requirements(plan)
        selected_tables = []
        selected_table_names = []
        scan_column_ids = {}
        scan_table_bindings = defaultdict(list)
        scan_counts = Counter(requirement.table_name.upper() for requirement in requirements)
        scan_occurrences = defaultdict(int)

        for requirement in requirements:
            table_name = requirement.table_name.upper()
            occurrence = scan_occurrences[table_name]
            scan_occurrences[table_name] += 1
            resident_name = (
                table_name
                if scan_counts[table_name] == 1
                else f"{table_name}__TQEX_SCAN_{occurrence}"
            )
            table = self.get_table(table_name)
            source_column_ids = tuple(requirement.source_column_ids)
            selected_indices = self.__resolve_scan_indices(table_name, table, source_column_ids)
            selected_column_names = [table.column_names[idx] for idx in selected_indices]
            selected_columns = [table.columns[idx] for idx in selected_indices]
            loaded_table = Table(column_names=selected_column_names, columns=selected_columns, device=table.device)
            if loaded_table.device != device:
                loaded_table = loaded_table.to_device(device)
            selected_tables.append(loaded_table)
            selected_table_names.append(resident_name)
            scan_column_ids[resident_name] = source_column_ids
            scan_table_bindings[table_name].append(resident_name)

        new_context = DB_Context(
            device=device,
            table_list=selected_tables,
            table_names=selected_table_names,
            scan_column_ids=scan_column_ids,
            scan_table_bindings=scan_table_bindings,
        )
        if config.parallel:
            new_context = to_parallel_context(new_context, config.device_list, master_device=device)
            new_context.scan_column_ids = scan_column_ids
            new_context.scan_table_bindings = {
                name: tuple(resident_names)
                for name, resident_names in scan_table_bindings.items()
            }
        return new_context

    def __read_table(self, table_name: str):
        """
        Read a table from storage and cache it.
        
        This method loads a table from the database storage in disk using pickle
        and caches it in the manager's dictionary in CPU for future access.
        
        Args:
            table_name (str): Name of the table to read
            
        Returns:
            Table: Loaded table instance
        """
        file_path = os.path.join(self.metadata_controller.get_database_storage_path(self.db), f'{table_name}.tt')
        with open(file_path, 'rb') as f:
            table = pickle.load(f)
        self.dict[table_name] = table
        print(f'[LOG] Read table {table_name} into buffer')
        return table

    def get_table(self, table_name: str):
        """
        Get a table by name, loading it from storage if not cached.
        
        This method provides a caching mechanism to avoid reloading tables
        that have already been loaded into memory.
        
        Args:
            table_name (str): Name of the table to retrieve
            
        Returns:
            Table: The requested table instance
        """
        table_name = table_name.upper()
        if table_name in self.dict.keys():
            return self.dict[table_name]
        else:
            return self.__read_table(table_name)

    @staticmethod
    def __resolve_scan_indices(table_name: str, table: Table, source_column_ids: tuple[int, ...]) -> tuple[int, ...]:
        if not source_column_ids:
            if not table.columns:
                raise ValueError(f"table {table_name} has no columns to use as a scan sentinel")
            sentinel_index = min(
                range(len(table.columns)),
                key=lambda idx: table.columns[idx].get_memory_occupation(),
            )
            return (sentinel_index,)

        selected_indices = []
        max_index = len(table.columns) - 1
        for column_id in source_column_ids:
            if column_id < 0 or column_id > max_index:
                raise ValueError(
                    f"scan column id {column_id} is out of range for table {table_name} "
                    f"with {len(table.columns)} columns"
                )
            selected_indices.append(column_id)
        return tuple(selected_indices)
