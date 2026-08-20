"""
Join Application Module

This module provides the main entry point for applying join operations on tables.
It serves as a dispatcher that selects the appropriate join executor based on
the join type specified in the join condition.
"""

from .Join_Templates.Join_Executor_Template import (
    Semi_Join_Executor_Template, Outer_Join_Executor_Template, Inner_Join_Executor_Template
)
from src.storage import Table
from .Join_Condition import Join_Condition


def join(condition: Join_Condition, left_table: Table, right_table: Table, parallel_broadcast=False):
    """
    [Main Entry Point/ Dispatcher] Apply join operation on two tables.
    
    This function serves as the main dispatcher for join operations, automatically
    selecting the appropriate join executor based on the join type specified in
    the condition. It supports inner, semi, and outer join types.
    
    Args:
        condition (Join_Condition): Join configuration specifying join type and parameters
        left_table (Table): Left (build) table for the join operation
        right_table (Table): Right (probe) table for the join operation
        parallel_broadcast (bool, optional): Whether this is part of parallel broadcast join.
                                           Default: False
                                           
    Returns:
        Table or Tuple: Join result. Format depends on join type and parallel_broadcast flag:
                       - Inner join: Result table
                       - Semi join: Result table or matched indices (if parallel_broadcast)
                       - Outer join: Result table or (matched_build, matched_probe, unmatched) tuple
    """
    # Select appropriate executor based on join type
    if condition.semi_flag:
        # Semi-join: return rows from left table that have matches in right table
        executor = Semi_Join_Executor_Template(condition)
    elif condition.outer_flag:
        # Outer join: include unmatched rows with null values
        executor = Outer_Join_Executor_Template(condition)
    else:
        # Inner join: return only matching rows from both tables
        executor = Inner_Join_Executor_Template(condition)
    
    # Execute the join operation
    res = executor.execute(left_table, right_table, parallel_broadcast)
    return res