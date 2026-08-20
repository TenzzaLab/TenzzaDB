"""
Filter Operator Package

This package provides filtering functionality for SQL-like WHERE clause operations.
It combines predicate-based row filtering with column projection capabilities,
enabling efficient data selection and transformation.

Main Components:
- Filter_Condition: Core configuration class for filtering operations

The package handles:
- Row filtering based on custom predicate functions
- Column projection and selection (SELECT clause functionality)
- Column aliasing for output customization
- Integration with table management and query execution pipelines

Usage Example:
    from src.execution.operator.filter import Filter_Condition
    
    # Create filter condition for price > 100
    condition = Filter_Condition(
        input_table_name='products',
        selected_columns=['name', 'price'],
        filter_func=lambda table, args: table.get_column_by_id('price') > 100
    )
    
    # Apply filtering
    filtered_table = condition.apply(original_table)
"""

from .Filter_Condition import Filter_Condition