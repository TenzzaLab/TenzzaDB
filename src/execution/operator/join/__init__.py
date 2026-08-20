"""
Join Operator Package

This package provides comprehensive join functionality for SQL-like operations.
It supports various join types (INNER, SEMI, ANTI, OUTER), multiple execution
strategies (single-device, parallel), and advanced optimizations.

Main Components:
- Join_Condition: Core configuration class for join operations
- Join_Post_Filter: Post-join filtering for operator fusion with WHERE clause
- join: Single-device join entry point
- parallel_join: Parallel join execution coordinator

Usage Example:
    from src.execution.operator.join import Join_Condition, join
    
    # Create join condition
    condition = Join_Condition(
        left_table_name='orders',
        right_table_name='customers', 
        left_col_names=['customer_id'],
        right_col_names=['id'],
        left_projection=['order_date', 'amount'],
        right_projection=['name', 'city']
    )
    
    # Execute join
    result = join(condition, orders_table, customers_table)
"""

from .Join_Condition import Join_Condition, Join_Post_Filter
from .apply_join import join
from .parallel_join import parallel_join

