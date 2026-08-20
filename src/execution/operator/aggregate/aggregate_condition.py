"""
Aggregate Condition Module

This module defines the Aggregate_Condition class, which encapsulates all parameters
and configurations needed for SQL aggregation operations. 
"""

import config
from src.parser.aggergate_parser import SQLAggregateParser
from src.parser.utils import compute_ast
from src.storage import Table


class Aggregate_Condition:
    """
    [Core Configuration Class] Aggregate condition encapsulates all parameters for aggregation operations.
    
    This class defines the conditions and parameters for performing aggregation operations on a table.
    It supports both group-by aggregation (with GROUP BY clause) and global aggregation 
    (aggregate functions without GROUP BY clause), along with optional projection and sorting.
    
    The class handles:
    - Single-device and parallel (multi-device) aggregation modes
    - Various aggregate functions (SUM, AVG, COUNT, MIN, MAX, COUNT_DISTINCT)
    - Pre-aggregation projection (e.g., SUM(price * (1 - discount)))
    """

    class parallel_agg_modes:
        """
        Enumeration of parallel (multi-device) aggregation execution modes.
        
        These modes determine the strategy for parallel aggregation execution:
        - local: Only local aggregation (e.g. when data is already properly partitioned)
        - repartition_and_local: Repartition data first, then local aggregation
        - local_repartition_final: Local aggregation, then repartition and final aggregation
        """
        local = 1
        repartition_and_local = 2
        local_repartition_final = 3
    def __init__(self, input_table_name, aggregate_funcs,
                 group_by=None, prepare_func=None, alias=None,
                 select_cols=None, master_device='cuda:0',
                 res_table_name='AGG', save_old=True,
                 descend_flag=None, enable_encode=True, 
                 agg_fragment: str = None, parallel=None):
        """
        Initialize an Aggregate_Condition instance.
        
        This constructor encapsulates all information required for (general) aggregation operations.
        It supports two initialization modes:
        1. Direct parameter specification (traditional mode)
        2. SQL fragment parsing (automatic extraction from SQL SELECT clause)
        
        Args:
            input_table_name (str): Name of the input table to be aggregated
            aggregate_funcs (List[str]): List of aggregation functions to apply.
                Supported functions:
                - 'SUM': Sum of values in each group
                - 'AVG': Average of values in each group  
                - 'MIN': Minimum value in each group
                - 'MAX': Maximum value in each group
                - 'COUNT_STAR': Count all rows in each group
                - 'COUNT_COL': Count non-null values in each group
                - 'COUNT_DISTINCT': Count distinct values in each group
                
            group_by (List[str], optional): Column names for GROUP BY clause.
                If None, performs global aggregation (no grouping)
                
            prepare_func (callable, optional): Function to prepare/transform columns before aggregation.
                Used for pre-aggregare projection like SUM(price * (1 - discount))
                [Note] Can be either a callable function or list of AST nodes. (but uncomplete)
                
            alias (List[str], optional): Output column names for aggregation results.
                len(alias) equals to len(aggregate_funcs),
                the selected group key columns will use their original column names
                [Note] self.alias = self.group_by + self.select_cols
            
            select_cols (List[str], optional): Additional columns (GROUP BY keys) to include in output
                
            master_device (str, optional): Target device for parallel aggregation.
                Default: 'cuda:0'
                
            res_table_name (str, optional): Name identifier for the result table.
                Default: 'AGG'
                
            save_old (bool, optional): Whether to preserve the original table after aggregation.
                Default: True
                
            descend_flag (List[bool], optional): Sort order for GROUP BY columns.
                True for descending, False for ascending. Enables sort-aggregation fusion.
                If None, defaults to ascending for all GROUP BY columns
                
            enable_encode (bool, optional): Whether to enable multi-column encoding optimization
                for GROUP BY operations. Default: True
                
            agg_fragment (str, optional): SQL SELECT clause fragment for automatic parsing.
                When provided, aggregate_funcs, alias, and prepare_func are extracted automatically
                
            parallel (bool, optional): Execution mode indicating whether to use parallel aggregation. 
                If None, uses the global config.parallel setting.
        """
        # Store basic configuration
        self.input_table_name = input_table_name.upper()  # Name of the input table to be aggregated
        self.group_by = ([col.upper() for col in group_by] 
                        if group_by is not None else None)  # GROUP BY column names
        
        # Initialize aggregation parameters based on input mode
        if agg_fragment is not None:
            # Mode 1: Parse SQL fragment to extract aggregation information
            parser = SQLAggregateParser()
            res = parser.parse(agg_fragment)
            self.select_cols = res['select_columns']
            self.aggregate_funcs = res['aggregate_functions']
            self.alias = res['alias']
            self.prepare_func = res['asts']  # AST nodes for complex expressions
        else:
            # Mode 2: Direct parameter specification
            self.aggregate_funcs = [func.upper() for func in aggregate_funcs]
            self.alias = ([col.upper() for col in alias] 
                         if alias is not None else None)
            self.select_cols = ([col.upper() for col in select_cols] 
                               if select_cols is not None else None)
            
        # Add select columns to output alias if specified
        if select_cols is not None:
            self.alias += self.select_cols
            
        # Set preparation function for pre-aggregate projection
        if prepare_func is not None:
            self.prepare_func = prepare_func

        # Configure execution parameters
        self.master_device = master_device  # Target device for parallel aggregation
        self.res_table_name = res_table_name.upper()  # Result table name
        self.save_old = save_old  # Whether to preserve original table
        
        # Configure fuse ORDER BY with GROUP BY if applicable
        self.descend_flag = None
        if group_by:
            self.descend_flag = (descend_flag if descend_flag is not None 
                               else [False] * len(group_by))
        
        # if enabling multi-column encoding optimization instead of basic radix sort during group-by
        self.enable_encode = enable_encode  # Enable multi-column encoding optimization
        
        # Configure parallel execution
        self.parallel = parallel if parallel is not None else config.parallel
        if self.parallel:
            self.__init_parallel()



    def __init_parallel(self):
        """
        Initialize parallel aggregation configuration.

        The parallel aggregation uses a two-phase approach:
        - Local phase: Each device performs partial aggregation
        - Final phase: Combines partial results to produce final output
        
        This method prepares the aggregation condition for parallel execution by:
        1. Transforming aggregate functions for two-phase(local and final) execution
        2. Handling special cases like AVG (requires COUNT_STAR for final aggregation)
        3. Setting up column aliases for intermediate (local aggregation) results

        """
        # Initialize COUNT_STAR tracking for AVG function support
        count_star_idx = None
        
        # Create copies of function lists to avoid modifying originals
        local_aggregate_functions = self.aggregate_funcs.copy()
        
        #TODO: COUNT DISTINCT can not by properlly processed under such two-step approach !

        # Transform functions for final aggregation phase
        # COUNT functions become SUM in final phase (sum of local counts)
        final_aggregate_functions = [
            ('SUM' if agg_func in ['COUNT_STAR', 'COUNT_COL'] else agg_func)
            for agg_func in self.aggregate_funcs
        ]
        
        # Generate temporary aliases for local phase results
        alias = [f'#{i}' for i in range(len(local_aggregate_functions))]
        
        # Special handling for AVG function in parallel mode
        if 'AVG' in local_aggregate_functions:
            # Transform AVG to SUM for local phase (division happens in final phase)
            local_aggregate_functions = ['SUM' if func == 'AVG' else func 
                                       for func in local_aggregate_functions]
            final_aggregate_functions = ['SUM' if func == 'AVG' else func 
                                       for func in final_aggregate_functions]
            
            # Ensure COUNT_STAR is available for AVG calculation
            if 'COUNT_STAR' not in local_aggregate_functions:
                # Add auxiliary COUNT_STAR for AVG computation
                count_star_idx = 'NEW'
                final_aggregate_functions.append('SUM')
                local_aggregate_functions.append('COUNT_STAR')
                alias.append('ADDED_COUNT_STAR')
            else:
                # Use existing COUNT_STAR
                count_star_idx = local_aggregate_functions.index('COUNT_STAR')
        
        # Store parallel-specific configuration
        self.count_star_idx = count_star_idx
        self.local_aggregate_functions = local_aggregate_functions
        self.final_aggregate_functions = final_aggregate_functions
        
        # Add ENCODE column that store the encode of group by keys 
            #to facilitate exchange and final aggregation
        alias.append('ENCODE')
        self.local_alias = alias
        
        # Include select columns in local alias
        if self.select_cols is not None:
            self.local_alias += self.select_cols



    def apply_prepare(self, table: Table, mode):
        """
        [Dispatcher] Apply column preparation based on execution mode.
        
        This method dispatches to the appropriate preparation function based on
        the execution mode. 
        
        Args:
            table (Table): Input table containing source data
            mode (str): Execution mode ('single', 'parallel-local', 'parallel-final')
            
        Returns:
            List[Column]: Prepared columns ready for aggregation
            
        Raises:
            ValueError: If mode is not recognized
        """
        if mode == 'single':
            return self.apply_prepare_single(table)
        elif mode == 'parallel-local':
            return self.apply_prepare_parallel_local(table)
        elif mode == 'parallel-final':
            return self.apply_prepare_parallel_final(table)
        else:
            raise ValueError('aggregate mode must be single, parallel-local, or parallel-final')

    def apply_prepare_single(self, table: Table):
        """
        Prepare columns for single-device aggregation.
        It supports both AST-based expressions (from SQL parsing) or custom preparation functions.
        
        Args:
            table (Table): Input table containing source data
            
        Returns:
            List[Column]: Prepared columns for aggregation
        """
        if isinstance(self.prepare_func, list):
            # AST-based preparation: evaluate parsed SQL expressions
            res = [compute_ast(table, ast) for ast in self.prepare_func]
        else:
            # user-defined hard-coded prepare function
            res = self.prepare_func(table)
        return res

    def apply_prepare_parallel_local(self, table: Table):
        """
        Prepare columns for local phase of parallel aggregation.
        It extends single-device preparation by adding auxiliary columns needed
        for parallel processing (e.g., COUNT_STAR for AVG calculations).
        
        Args:
            table (Table): Input table containing source data
            
        Returns:
            List[Column]: Prepared columns for local aggregation phase
        """
        # Start with standard single-device preparation
        cols = self.apply_prepare_single(table)
        
        # Add auxiliary COUNT_STAR column if needed for AVG calculation
        if self.count_star_idx == 'NEW':
            cols.append(None)  # None indicates COUNT_STAR (count all rows)
            
        return cols

    def apply_prepare_parallel_final(self, table: Table):
        """
        Prepare columns for final phase of parallel aggregation.
        It extracts the intermediate aggregation results (execpt for ENCODE
        and selected GROUP BY columns) from the local phase for final aggergation.
        
        Args:
            table (Table): Table containing local aggregation results
            
        Returns:
            List[Column]: Columns containing intermediate results for final aggregation
        """
        # Extract columns corresponding to final aggregate functions
        cols = table.columns[:len(self.final_aggregate_functions)]
        return cols

    def get_parallel_aggregate_plan(self, source_meta_info):
        """
        [Strategy Selector] Determine the optimal parallel aggregation execution plan.
        
        This method analyzes the current data partitioning and aggregation requirements
        to select the most efficient parallel execution strategy. The choice affects
        performance significantly by minimizing data movement and maximizing parallelism.
        
        Args:
            source_meta_info: Metadata about source table partitioning and distribution
            
        Returns:
            parallel_agg_modes: Selected execution mode for parallel aggregation
            
        Strategy Selection Logic:
        1. COUNT_DISTINCT with partitioned data -> repartition_and_local
            [since the local_repatition_final mode is unimplemented for COUNT_DISTINCT]
        2. GROUP BY with compatible partitioning or broadcast -> local
        3. GROUP BY with incompatible partitioning -> local_repartition_final  
        4. Global aggregation -> local_repartition_final
        """
        # Special case: COUNT_DISTINCT requires distinct processing due to different
            # intermediate result(local agg) structure and is unimpelmented yet
        if source_meta_info.split and 'COUNT_DISTINCT' in self.aggregate_funcs:
            return Aggregate_Condition.parallel_agg_modes.repartition_and_local
            
        if self.group_by is not None:
            # Group aggregation: check if current partitioning is compatible
            if not source_meta_info.split:
                # Data not partitioned: can do local aggregation directly
                return Aggregate_Condition.parallel_agg_modes.local
            else:
                # Data is partitioned: check if partition keys match GROUP BY keys
                current_partition = source_meta_info.partition_on
                if (len(current_partition) == len(self.group_by) and
                    all(col in current_partition for col in self.group_by)):
                    # Perfect match: can do local aggregation without repartitioning
                    return Aggregate_Condition.parallel_agg_modes.local
                else:
                    # Mismatch: need 3-step aggregation for correct grouping
                    return Aggregate_Condition.parallel_agg_modes.local_repartition_final
        else:
            # Global aggregation: always needs final combination step
            return Aggregate_Condition.parallel_agg_modes.local_repartition_final


    def get_aggregate_information(self, mode):
        """
        [Information Provider] Get aggregation parameters for specific execution mode.
        
        This method returns the appropriate column names, GROUP BY columns, and
        aggregate functions based on the execution phase. Different phases require
        different configurations.
        
        Args:
            mode (str): Execution phase ('single', 'parallel-local', 'parallel-final')
            
        Returns:
            Tuple[List[str], List[str], List[str]]: 
                (group_by_columns, column_names, aggregate_funcs)
                
        Raises:
            ValueError: If mode is not recognized
            
        Mode-specific behavior:
        - single: Uses original configuration directly
        - parallel-local: Uses transformed aggregate function and alias for local phase
        - parallel-final: Uses ENCODE for grouping and transformed final aggregate functions
        """
        if mode == 'single':
            # Single-device mode: use original configuration
            column_names = self.alias
            group_by_columns = self.group_by
            aggregate_funcs = self.aggregate_funcs
            
        elif mode == 'parallel-local':
            # Local phase of parallel aggregation
            column_names = self.local_alias
            group_by_columns = self.group_by
            aggregate_funcs = self.local_aggregate_functions
            
        elif mode == 'parallel-final':
            # Final phase of parallel aggregation: group by encoded keys
            group_by_columns = ['ENCODE']
            column_names = self.alias
            aggregate_funcs = self.final_aggregate_functions
            
        else:
            raise ValueError('aggregate mode must be single, parallel-local, or parallel-final')
            
        return group_by_columns, column_names, aggregate_funcs









