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

from src.Metadata_Controller import MetadataManager
from src.Query_Context import DB_Context
from src.storage import Table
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
