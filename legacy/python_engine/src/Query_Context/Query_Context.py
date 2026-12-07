"""
Single-Device Database Query Context

This module implements the single-device query context for SQL queries.
It provides a comprehensive interface for managing tables and executing various
SQL operations including filtering, projection, joining, aggregation, and sorting.

The DB_Context class serves as an agent that call the computational procedures of the corresponding
SQL operations encapsulted in other classes or functions(in join/ , aggregate/ , filter/ , projection/ ).
"""

import os
import pickle

from src.execution.operator.SQL_Projection.Projection_Condition import Projection_Condition
from src.execution.operator.aggregate import Aggregate_Condition, apply_aggregate_single
from src.execution.operator.filter import Filter_Condition
from src.execution.operator.join import Join_Condition, join
from src.storage import  Table
from src.Metadata_Controller import MetadataManager
from .Context_Template import Context_Template


class DB_Context(Context_Template):

    """
    Single-device database query context implementation.
    
    This class manages the context of database tables, supporting operations such as
    storage, querying, filtering, projection, joining, aggregation, and sorting.
    The DB_Context class serves as an agent that call the computational procedures of 
    the corresponding SQL operations encapsulted in other classes or functions
    (in join/ , aggregate/ , filter/ , projection/ ).

    
    Attributes:
        dict (dict): Dictionary holding all tables managed by the context
        device (str): Device where the context operates (e.g., 'cuda:0', 'cpu')
        parallel (bool): Whether the context is used in parallel mode
    """

    def __init__(self, device, table_names, table_list, parallel=False, scan_column_ids=None,
                 scan_table_bindings=None):
        """
        Initialize the database context.
        
        Args:
            device (str): Device where the context operates
            table_names (list): List of table names
            table_list (list): List of Table objects corresponding to the names
            parallel (bool): Whether the context is used in parallel mode
            scan_column_ids (dict): Optional mapping from table name to original
                DuckDB source-column ids for plan-aware resident tables.
            scan_table_bindings (dict): Optional mapping from a base table name
                to resident table names in scan occurrence order.
        """
        self.dict = {}
        for table_name, table in zip(table_names, table_list):
            self.dict[table_name] = table
        self.device = device
        self.parallel = parallel
        self.scan_column_ids = {
            name.upper(): tuple(column_ids)
            for name, column_ids in (scan_column_ids or {}).items()
        }
        self.scan_table_bindings = {
            name.upper(): tuple(resident_names)
            for name, resident_names in (scan_table_bindings or {}).items()
        }

    def get_table_by_name(self, name):
        """
        Retrieve table data by table name.

        Args:
            name (str): Name of the table (case-insensitive)

        Returns:
            Table: Corresponding table data
        """
        name = name.upper()
        return self.dict[name]

    def get_dataframe_by_name(self, name):
        """
        Retrieve table data and return its pandas DataFrame format.
        
        This function is typically used when printing formatted query results to user.

        Args:
            name (str): Name of the table

        Returns:
            pandas.DataFrame: Corresponding DataFrame
        """
        table = self.dict[name.upper()]
        df = table.get_DataFrame()
        return df

    def drop_table_by_name(self, name):
        """
        Delete table data by table name.

        Args:
            name (str): Name of the table
        """
        del self.dict[name]

    def update_table(self, name, new_table):
        """
        Update table data for a specified table name.

        Args:
            name (str): Name of the table
            new_table (Table): New table data
        """
        self.dict[name] = new_table

    def apply_filter(self, filter_condition: Filter_Condition):
        """
        Apply a filter operation to a specified table.
        
        The specific filter procedure is encapsulated in the filter condition
        and will be called directly in this function.

        Args:
            filter_condition (Filter_Condition): Filter condition containing:
                - input_table_name: Name of the table to be filtered
                - output_table_name: Name of the result table
                - save_old: Whether to keep a copy of the original table

        Returns:
            DB_Context: Current DB_Context instance for method chaining
        """
        input_table_name = filter_condition.input_table_name
        output_table_name = filter_condition.output_table_name

        res_table = filter_condition.apply(self.get_table_by_name(input_table_name))
        if not filter_condition.save_old:
            del self.dict[input_table_name]
        self.dict[output_table_name] = res_table
        return self

    def apply_projection(self, condition: Projection_Condition):
        """
        Apply a projection operation to select specific columns from a table.
        
        The specific projection procedure is encapsulated in the projection condition
        and will be called directly in this function.

        Args:
            condition (Projection_Condition): Projection condition containing:
                - input_table_name: Name of the table to be projected
                - output_table_name: Name of the result table
                - save_old: Whether to keep the original table

        Returns:
            DB_Context: Current DB_Context instance for method chaining
        """
        input_name, res_name = condition.input_table_name, condition.output_table_name
        res_table = condition.apply(self.get_table_by_name(input_name))
        if not condition.save_old:
            del self.dict[input_name]
        self.dict[res_name] = res_table
        return self

    def clone(self):
        """
        Clone the current DB_Context instance to generate a new context with identical data.
        
        Since tensor operations are out-of-place and generate results without changing
        the original data, during the clone procedure we reuse the identical tensor
        references and encapsulate them in new containers (Column then Table).
        This clone process is cheap both in memory and time.
        
        Given that queries may alter the structure of the context, with some tables
        being created and some being deleted, please ensure that all operations are
        performed on the cloned context if you intend to reuse the same context
        in subsequent work.

        Returns:
            DB_Context: New DB_Context instance with cloned data
        """
        new_table_list = [table.clone() for table in list(self.dict.values())]

        new_context = DB_Context(
            self.device,
            self.dict.keys(),
            new_table_list,
            self.parallel,
            scan_column_ids=self.scan_column_ids,
            scan_table_bindings=self.scan_table_bindings,
        )
        return new_context

    def Join(self, join_condition: Join_Condition):
        """
        Perform a join operation on two tables.

        Args:
            join_condition (Join_Condition): Join condition object containing:
                - left_table_name: Name of the left table
                - right_table_name: Name of the right table
                - res_table_name: Name of the result table
                - save_left: Whether to keep the original left table
                - save_right: Whether to keep the original right table

        Returns:
            DB_Context: Current DB_Context instance for method chaining
        """
        left_table_name = join_condition.left_table_name
        right_table_name = join_condition.right_table_name
        left_table = self.get_table_by_name(left_table_name)
        right_table = self.get_table_by_name(right_table_name)

        res_table = join(join_condition, left_table, right_table)

        if not join_condition.save_left:
            del self.dict[left_table_name]
        if not join_condition.save_right:
            del self.dict[right_table_name]
        self.dict[join_condition.res_table_name] = res_table
        return self

    def aggregate(self, condition: Aggregate_Condition):
        """
        Perform an aggregation operation on a specified table.

        Args:
            condition (Aggregate_Condition): Aggregation condition object containing:
                - input_table_name: Name of the table to aggregate
                - res_table_name: Name of the result table
                - save_old: Whether to keep the original table

        Returns:
            DB_Context: Current DB_Context instance for method chaining
        """
        input_table_name = condition.input_table_name
        input_table = self.get_table_by_name(input_table_name)
        result_table = apply_aggregate_single(condition, input_table)
        if not condition.save_old:
            del self.dict[input_table_name]
        self.dict[condition.res_table_name] = result_table
        return self

    def order_by(self, table_name, order_by):
        """
        Sort a specified table by given columns and corresponding ASC/DESC tags.

        Args:
            table_name (str): Name of the table to sort
            order_by: Column(s) to sort by and sort direction

        Returns:
            Table: Sorted table data
        """
        table_name = table_name.upper()
        table = self.dict[table_name]
        result = table.order_by(order_by=order_by)
        self.dict[table_name] = result
        return self


