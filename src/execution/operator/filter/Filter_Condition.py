"""
Filter Condition Module

This module defines the Filter_Condition class, which encapsulates all parameters
and configurations needed for SQL filtering operations (WHERE clause functionality).
It provides a unified interface for applying predicates and column projections.
"""

from src.storage import Table


class Filter_Condition:
    """
    [Core Configuration Class] Filter condition encapsulates all parameters for filtering operations.
    
    This class defines the conditions and parameters for performing SQL WHERE clause operations
    on tables. It combines predicate evaluation (filtering) with column projection (selection)
    in a single unified operation.
    
    The class handles:
    - Predicate-based row filtering using custom filter functions
    - Column projection and selection (SELECT clause functionality)
    - Column aliasing for output customization
    - Table naming and management for query execution pipelines
    """
    
    def __init__(self, input_table_name, output_table_name=None, selected_columns: [str] = None, 
                 alias: [str] = None, save_old=False, filter_func=None, args=None):
        """
        Initialize a Filter_Condition instance.
        
        This constructor encapsulates all information required for filtering operations,
        combining WHERE clause predicate evaluation with SELECT clause column projection.
        
        Args:
            input_table_name (str): Name of the input table to be filtered
            
            output_table_name (str, optional): Name of the output filtered table.
                If None, defaults to 'FILTER_{input_table_name}'
                
            selected_columns (List[str], optional): Column names to include in output (projection).
                Corresponds to SELECT clause column list. If None, includes all columns
                
            alias (List[str], optional): Output column names for selected columns.
                Must have same length as selected_columns if provided.
                If None, uses original column names
                
            save_old (bool, optional): Whether to preserve the original table after filtering.
                Default: False (original table can be garbage collected)
                
            filter_func (callable, optional): Predicate function for row filtering.
                Must return a boolean mask (torch.Tensor) indicating which rows to keep.
                Function signature: filter_func(table, args=None) -> torch.Tensor
                
            args (Any, optional): Additional arguments to pass to the filter function.
                Allows parameterized predicates for flexible filtering logic
        """
        # Normalize column names and table names to uppercase for consistency
        selected_columns = [name.upper() for name in selected_columns] if selected_columns else None
        input_table_name = input_table_name.upper()
        
        # Store basic configuration
        self.input_table_name = input_table_name  # Source table identifier
        self.output_table_name = (output_table_name.upper() if output_table_name is not None 
                                 else f'FILTER_{input_table_name}')  # Result table identifier
        
        # Configure column projection and aliasing
        self.selected_columns = selected_columns  # Columns to include in output
        self.alias = ([name.upper() for name in alias] if alias is not None 
                     else selected_columns)  # Output column names
        
        # Configure execution parameters
        self.save_old = save_old  # Whether to preserve original table
        self.filter_func = filter_func  # Predicate function for row filtering
        self.args = args  # Additional arguments for filter function

    def apply(self, table: Table) -> Table:
        """
        [Main Entry Point] Apply filtering and projection operations to a table.
        
        This method executes the complete filtering pipeline:
        1. Evaluate the predicate function to generate a boolean mask
        2. Apply the mask to filter rows that satisfy the condition for selected columns
        
        Args:
            table (Table): Input table to be filtered and projected
            
        Returns:
            Table: Filtered and projected result table containing only:
                  - Rows that satisfy the predicate condition
                  - Columns specified in selected_columns (or all if None)
                  - Column names as specified in alias (or original if None)
                  
        Example:
            # Filter rows where price > 100 and select only name and price columns
            condition = Filter_Condition(
                input_table_name='products',
                selected_columns=['name', 'price'],
                filter_func=lambda t, args: t.get_column_by_id('price') > 100
            )
            filtered_table = condition.apply(original_table)
        """
        # Step 1: Evaluate predicate to generate boolean mask
        mask = self.filter_func(table, args=self.args)
        
        # Step 2: Apply mask for row filtering and column projection
        return table.apply_mask(mask, proj=self.selected_columns, alias=self.alias)
