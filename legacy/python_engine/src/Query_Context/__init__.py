"""
Query Context Package

This package provides comprehensive query context management for SQL operations.
It supports both single-device and parallel execution modes, offering flexible
table management and query processing capabilities.

Main Components:
- Context_Template: Abstract base class defining the query context interface
- DB_Context: derived from Context_Template, Single-device query context for local database operations
- Parallel_Query_Context: derived from Context_Template, it is a multi-device parallel query context for distributed operations
- Table_Manager: Offer table loading(from disk), buffering and management(in CPU memory) utilities,
         used to create a new context(either single-device or parallel) from a SQL query.
- Table_Meta_Info: Metadata information for table partitioning and distribution under parallel execution mode


Usage Example:
    from src.Query_Context import DB_Context, Parallel_Query_Context, Table_Manager
    
    # Create single-device context
    context = DB_Context(device='cuda:0', table_names=['table1'], table_list=[table1])
    
    # Create parallel context
    parallel_context = Parallel_Query_Context(
        context_metadata=meta_dict,
        context_list=[context1, context2],
        device_list=['cuda:0', 'cuda:1']
    )
    
    # Use table manager
    manager = Table_Manager('database_name')
    context = manager.create_new_context_from_sql(sql_query, device='cuda:0')
"""

from .Query_Context import DB_Context
from .Parallel_Query_Context import Parallel_Query_Context, Table_Meta_Info, to_parallel_context
from .Table_Manager import Table_Manager