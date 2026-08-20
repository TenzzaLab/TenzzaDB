"""
Query Context Template

This module defines the abstract base class for query context implementations.
It provides a common interface to support all SQL operators for both single-device
and parallel query contexts, ensuring consistent behavior across different execution modes.

The template pattern allows for flexible implementation of various query processing
strategies while maintaining a unified interface for database operations.
"""

import os
import pickle
from abc import abstractmethod

from src.execution.operator.SQL_Projection.Projection_Condition import Projection_Condition
from src.execution.operator.aggregate import Aggregate_Condition, apply_aggregate_single
from src.execution.operator.filter import Filter_Condition
from src.execution.operator.join import Join_Condition, join

class Context_Template:
    """
    Abstract base class for query context implementations.
    
    This class defines the common interface for all supported SQL operators that 
    all query context implementations must provide.It ensures consistent behavior across
    different execution modes(single-device vs parallel).
    
    Subclasses must implement all abstract methods to provide specific functionality
    for their execution environment(single-device vs parallel).
    """

    @abstractmethod
    def get_table_by_name(self, name):
        """
        Retrieve a table by its name.
        
        Args:
            name (str): Name of the table to retrieve
            
        Returns:
            Table: The requested table object
        """
        pass

    @abstractmethod
    def get_dataframe_by_name(self, name):
        """
        Retrieve a table and convert it to pandas DataFrame format.
        
        This method is typically used for displaying query results to user.
        
        Args:
            name (str): Name of the table to retrieve
            
        Returns:
            pandas.DataFrame: The table data in DataFrame format
        """
        pass

    @abstractmethod
    def apply_filter(self, filter_condition:Filter_Condition):
        """
        Apply a filter operation to a table.
        
        Args:
            filter_condition (Filter_Condition): Filter condition to apply
            
        Returns:
            Context_Template: The context instance for method chaining
        """
        pass

    @abstractmethod
    def apply_projection(self, condition:Projection_Condition):
        """
        Apply a projection operation to select specific columns.
        
        Args:
            condition (Projection_Condition): Projection condition to apply
            
        Returns:
            Context_Template: The context instance for method chaining
        """
        pass

    @abstractmethod
    def clone(self):
        """
        Create a deep copy of the current context.
        
        This method creates a new context instance with identical data,
        allowing for safe parallel operations.
        
        Returns:
            Context_Template: A new context instance with cloned data
        """
        pass

    @abstractmethod
    def Join(self, join_condition: Join_Condition):
        """
        Perform a join operation between two tables.
        
        Args:
            join_condition (Join_Condition): Join condition specifying the operation
            
        Returns:
            Context_Template: The context instance for method chaining
        """
        pass

    @abstractmethod
    def aggregate(self, condition: Aggregate_Condition):
        """
        Perform an aggregation operation on a table.
        
        Args:
            condition (Aggregate_Condition): Aggregation condition to apply
            
        Returns:
            Context_Template: The context instance for method chaining
        """
        pass

    @abstractmethod
    def order_by(self, table_name, order_by):
        """
        Sort a table by specified columns.
        
        Args:
            table_name (str): Name of the table to sort
            order_by: Column(s) to sort by and sort direction
            
        Returns:
            Table: The sorted table
        """
        pass






