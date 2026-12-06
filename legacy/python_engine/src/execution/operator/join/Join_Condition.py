"""
Join Condition Module

This module defines the Join_Condition class and related components for SQL join operations.
It provides comprehensive support for various join types, parallel execution strategies,
and optimization techniques including foreign key optimization and post-join filtering.
"""

import config
from src.Query_Context import Table_Meta_Info

from .Index_Join.Index import Index
from .Foreign_Key_Join.ForeignKey_Map import ForeignKey_Map


class parallel_join_modes:
    """
    Enumeration of parallel join execution modes.
    
    These modes determine the strategy for parallel join execution:
    - local_join: Perform join locally on each device (when data is properly partitioned)
    - broadcast_semi: Broadcast-based semi-join with global reduction
    - broadcast_outer: Broadcast-based outer join with global coordination
    """
    local_join = 1
    broadcast_semi = 2
    broadcast_outer = 3
    

class Join_Post_Filter:
    """
    [Post-Join Filter] FUSE JOIN with WHERE clause.
        It applies custom filter functions (corresponding to a subset of the 'WHERE' clause), 
        to the intermediate join results, i.e., the joined row pairs after equi-join, thus
        enabling a FUSE JOIN with a WHERE clause.

    Requirements:
    - The comparison operations are limited to (> , < , >= , <= , !=), where 
        the two operands of each expression are from different joined tables.
        ('=' is not included here as it is handled by the equi-join itself)
    - Complex conditions connected by logical operators (AND, OR), where each 
        condition is an expression involving columns from different joined tables.
    
    """

    def __init__(self, filter_function):
        """
        Initialize a Join_Post_Filter instance.
        
        Args:
            filter_function (callable): Custom filter function to apply to join results.
                Function signature: filter_function(left_table, right_table, left_idx, right_idx) -> torch.Tensor
                Must return a boolean mask indicating which joined rows to keep
        """
        self.filter_function = filter_function


    def apply_filter(self, left_table, left_idx, right_table, right_idx, rank_id=None):
        """
        [Filter Application] Apply the filter function to join results.
        
        This method evaluates the custom filter function on the joined row pairs
        and returns only the indices that satisfy the additional filter condition.
        
        Args:
            left_table (Table): Left table data
            left_idx (torch.Tensor): Indices of matched rows from the left table
            right_table (Table): Right table data  
            right_idx (torch.Tensor): Indices of matched rows from the right table
            rank_id (optional): Rank ID for parallel processing (unused)
            
        Returns:
            Tuple[torch.Tensor, torch.Tensor]: Filtered (left_idx, right_idx) containing
                                              only rows that satisfy the filter condition
        """
        # Apply custom filter function to generate boolean mask
        mask = self.filter_function(left_table, right_table, left_idx, right_idx)
        
        # Return filtered indices
        return left_idx[mask], right_idx[mask]


class Join_Condition:
    """
    [Core Configuration Class] Join condition encapsulates all parameters for join operations.
    
    This class defines the conditions and parameters for performing SQL join operations
    between two tables. It supports various join types, optimization strategies, and
    parallel execution modes.
    
    The class handles:
    - Multiple join types (INNER, LEFT/RIGHT, SEMI, ANTI, OUTER)
    - Join algorithm selection (Index-based, Foreign Key optimization)
    - Column projection and aliasing for output
    - Parallel execution planning and optimization
    - Post-join filtering, an optimization that fuse equi-join with WHERE clause
    - Table partitioning and data distribution strategies
    """
    
    class join_modes:
        """
        Enumeration of join algorithm implementations.
        
        - index: Index-based join using sorted lookup structures
        - foreign_key: Foreign key optimized join for unique key relationships
        """
        index = Index
        foreign_key = ForeignKey_Map

    def __init__(self,
                 left_table_name, right_table_name,
                 left_col_names, right_col_names,
                 left_projection=None, right_projection=None,
                 save_left: bool = False, save_right: bool = False,
                 semi_flag=None, outer_flag=None,
                 anti_flag=None, left_flag=None,
                 filter_func: Join_Post_Filter = None,
                 merge=True, res_table_name='TEMP',
                 left_sorted=False, left_unique=False,
                 right_sorted=False, right_unique=False,
                 descend_flags=None, alias=None, mode=None
                 ):
        """
        Initialize a Join_Condition instance.
        
        This constructor encapsulates all information required for join operations,
        supporting various join types, optimization hints, and execution strategies.
        
        Args:
            # Basic table and column information
            left_table_name (str): Name of the left (build) table
            right_table_name (str): Name of the right (probe) table
            left_col_names (List[str]): Join key column names from the left table
            right_col_names (List[str]): Join key column names from the right table
            
            # Output column projection
            left_projection (List[str], optional): Columns to include from left table in output.
                If None, no columns from left table are included
            right_projection (List[str], optional): Columns to include from right table in output.
                If None, no columns from right table are included
                
            # Table lifecycle management
            save_left (bool, optional): Whether to preserve left table after join.
                Default: False (table can be garbage collected)
            save_right (bool, optional): Whether to preserve right table after join.
                Default: False (table can be garbage collected)
                
            # Join type specification
            semi_flag (bool, optional): Enable semi-join (return rows that have matches).
                Default: None (disabled)
            outer_flag (bool, optional): Enable outer join (include unmatched rows).
                Default: None (disabled)
            anti_flag (bool, optional): Enable anti-join (return rows without matches).
                Default: None (disabled)
            left_flag (bool, optional): Specify target table for semi/outer joins.
                True: left table is target, False: right table is target
                
            # Join execution mode
            mode (join_modes, optional): Join algorithm selection.
                If None, automatically selected based on data characteristics
                
            # Post-join processing (operation fusion with WHERE clause)
            filter_func (Join_Post_Filter, optional): Additional filter after join.
                Default: None (no post-filtering)
                
            # Result table configuration
            alias (List[str], optional): Output column names for result table.
                Must match total number of projected columns
            res_table_name (str, optional): Name identifier for result table.
                Default: 'TEMP'
            merge (bool, optional): Whether to merge results in parallel execution.
                Default: True
                
            # Optimization hints for join algorithm selection
            left_sorted (bool, optional): Left table join keys are pre-sorted.
                Default: False
            left_unique (bool, optional): Left table join keys are unique.
                Default: False
            right_sorted (bool, optional): Right table join keys are pre-sorted.
                Default: False
            right_unique (bool, optional): Right table join keys are unique.
                Default: False
                
            # Advanced configuration (operator fuse with ORDER BY)
            descend_flags (List[bool], optional): Sort order for multi-column join keys.
                True for descending, False for ascending
        """
        # Configure parallel execution settings
        self.merge = merge
        
        # Determine join algorithm based on data characteristics and configuration
        self.mode = mode
        if mode is None:
            if config.mode == 'TQP' or config.disable_join_opt:
                self.mode = 'TQP'
                raise Exception('TQP based Join not implemented yet')
            elif left_sorted and left_unique:
                # Use foreign key optimization for unique, sorted left table
                self.mode = Join_Condition.join_modes.foreign_key
            else:
                # Default to index-based join
                self.mode = Join_Condition.join_modes.index

        # Store table identifiers (normalized to uppercase)
        self.left_table_name = left_table_name.upper()
        self.right_table_name = right_table_name.upper()
        
        # Configure output column projection (normalized to uppercase)
        self.left_projection = ([col_name.upper() for col_name in left_projection] 
                               if left_projection is not None else [])
        self.right_projection = ([col_name.upper() for col_name in right_projection] 
                                if right_projection is not None else [])
        
        # Store join key columns (normalized to uppercase)
        self.left_col_names = [col_name.upper() for col_name in left_col_names]
        self.right_col_names = [col_name.upper() for col_name in right_col_names]
        
        # Store optimization hints for join algorithm selection
        self.left_sorted = left_sorted
        self.left_unique = left_unique
        self.right_sorted = right_sorted
        self.right_unique = right_unique
        
        # Store sort order configuration for multi-column joins
        self.descend_flags = descend_flags
        
        # Configure post-join filtering
        self.filter = filter_func
        
        # Configure join type flags
        self.outer_flag = outer_flag      # Enable outer join behavior
        self.anti_flag = anti_flag        # Enable anti-join behavior
        self.semi_flag = semi_flag        # Enable semi-join behavior
        self.left_flag = left_flag        # Specify target table for semi/outer joins
        
        # Configure result table settings
        self.res_table_name = res_table_name.upper()
        self.alias = ([col_name.upper() for col_name in alias] 
                     if alias is not None else None)

        # whether to save the input tables after join
        self.save_left = save_left
        self.save_right = save_right
        
        # Validate join type configuration
        if (semi_flag or outer_flag) and left_flag is None:
            raise Exception('Please specify target table (left_flag) for semi/outer join operations')

    def __get_result_partition(self):
        """
        [Partition Analysis for Output Table] Determine result table partitioning when both input tables are partitioned.
        
        This method analyzes whether the join result can maintain meaningful partitioning
        based on the join keys and columns included in the join output. 
        The result is partitioned meaningfully only if all join key columns are preserved in the output.
        Otherwise, the result is just partitioned, but can not fully satsfy any requirement
            of the following Joins/Aggregates, the `partition_by` is set as `[]`.
        
        Returns:
            List[str]: Partition key column names for the result table.
                      Empty list if partitioning cannot be maintained.
        """
        res = []
        partition_on = self.left_col_names + self.right_col_names
        
        # Check if all join keys are preserved in output projections
        if (all(col in self.left_projection for col in self.left_col_names) and
            all(col in self.right_projection for col in self.right_col_names)):
            
            # Map original column names to output names (considering aliases)
            if self.alias is not None:
                for col_name, alias_name in zip(self.left_projection + self.right_projection, self.alias):
                    if col_name in partition_on:
                        res.append(alias_name)
            else:
                for col_name in self.left_projection + self.right_projection:
                    if col_name in partition_on:
                        res.append(col_name)
        else:
            # Broken partition: join keys not fully preserved in output
            # Cannot maintain meaningful partitioning for future operations
            return []
        
        return res

    def __get_result_partition_from_one_side(self, partition_on, left_flag):
        """
        [Single-Side Partition Analysis] Determine result table partitioning when one table is partitioned and the other is broadcast.
        
        This method analyzes the partition keys for the result table when only one input table
        is partitioned (the other being broadcast). It maps the partition columns from the
        partitioned table to the corresponding output columns in the result table, considering
        column projections and aliases.
        
        Args:
            partition_on (List[str]): Partition key column names from the partitioned table
            left_flag (bool): True if left table is the partitioned one, False if right table is partitioned
            
        Returns:
            List[str]: Partition key column names for the result table, mapped through projections and aliases.
                      Only includes columns that are both in partition_on and projected to the output.
        """
        res = []
        if left_flag:
            if self.alias is not None:
                for col_name, alias_name in zip(self.left_projection, self.alias):
                    if col_name in partition_on:
                        res.append(alias_name)
            else:
                for col_name in self.left_projection:
                    if col_name in partition_on:
                        res.append(col_name)
        else:
            if self.alias is not None:
                for col_name, alias_name in zip(self.right_projection, self.alias[len(self.left_projection):]):
                    if col_name in partition_on:
                        res.append(alias_name)
            else:
                for col_name in self.right_projection:
                    if col_name in partition_on:
                        res.append(col_name)
        return res



    def __is_satisfying_partition(self, meta_info, target_partition: [str]):
        """
        [Partition Compatibility Check] Determine if a table's current partitioning satisfies the required partition condition.
        
        This method checks whether a table's existing partition scheme is compatible with
        the target partition requirements for join operations. 
        Args:
            meta_info (Table_Meta_Info): Metadata information of the table including partition details
            target_partition (List[str]): target partition, i.e., join key columns
            
        Returns:
            bool: True if the table's current partitioning satisfies the target partition requirement,
                  False if repartitioning is needed
        """
        if not meta_info.split:
            # Broadcast table: no partitioning
            return False
        
        current_partition = meta_info.partition_on
        # Check if current partition contains and contains only all required target partition columns
        if (len(current_partition) == len(target_partition)
                and all([(col in current_partition) for col in target_partition])):
            return True
        else:
            return False


    def get_parallel_join_plan(self, left_meta_info, right_meta_info):
        """
        [Parallel Join Strategy Planning] Generate optimal parallel execution plan for join operations.
        
        This method analyzes the partition characteristics of both input tables and determines
        the most efficient parallel join execution strategy. It considers data distribution,
        join types, and optimization opportunities to minimize data movement and maximize
        parallel efficiency.
        
        The method implements a comprehensive decision tree covering all possible combinations
        of table partitioning states and join types, selecting appropriate execution strategies
        such as local joins, broadcast operations, or repartitioning.
        
        Args:
            left_meta_info (Table_Meta_Info): Metadata of the left (build) table including
                                            partition information, split status, and column details
            right_meta_info (Table_Meta_Info): Metadata of the right (probe) table including
                                             partition information, split status, and column details
                                             
        Returns:
            Tuple[str, str, int, List[str]]: A 4-tuple containing:
                - partition_left (str or None): Left table repartition strategy 
                  ('repartition', 'split_and_save', or None)
                - partition_right (str or None): Right table repartition strategy
                  ('repartition' or None)  
                - join_plan (int): Parallel join execution mode from parallel_join_modes
                  (local_join, broadcast_semi, broadcast_outer)
                - res_partition_on (List[str] or None): Result table partition key columns
                  (None for broadcast, [] for partitioned but no meaningful partition, 
                   List[str] for meaningful partition keys)
        
        Execution Strategy Cases:
            case 1:
                partition condition: left_table and right_table are both broadcast
                join mode: all (inner, left/right semi, left/right outer)
                execution: local join
                [result table is broadcast]
            case 2:
                partition condition: both left_table and right_table are partitioned according to the join condition
                join mode: all (inner, left/right semi, left/right outer)
                execution: local join
                [result table partitioned according to the join condition]
            case 3:
                partition condition: one table is partitioned on join condition, but the other is NOT
                join mode: all (inner, left/right semi, left/right outer)
                execution (Idea: switch to case 2):
                    1. repartition and exchange the table that do not satisfying the join condition
                    2. local join
                    [result table partition to the join condition]
            case 4:
                partition condition: join targeted table (A in A outer join B) is broadcast and the other one is partitioned
                case 4-Inner:
                    partition condition: the other one is partitioned either on join condition or NOT
                    execution: local join
                    [result table partition according to the other table]
                case 4-SEMI:
                    case 4-SEMI-1:
                        partition condition: the other one is partitioned on join condition
                        execution: local join
                        [the result table partition according to join condition]
                    case 4-SEMI-2:
                        case 4-SEMI-2-True:
                            partition condition: the other one is partitioned based on join condition
                            execution 1:
                                1. partition the join targeted table on each device, respectively
                                2. each device keep only the corresponding partition and drop others
                                3. do local join on each device
                                [the result table is partitioned according to join condition]
                            execution 2: identical to [case 4-SEMI-2-False]
                        case 4-SEMI-2-False:
                            partition condition: the other one is NOT partitioned based on join condition
                            execution:
                                1. local join, obtain a bitmap(mask) recording the match condition on each device
                                2. gather the bitmaps to the host reduce by LOGICAL_OR, to produce the final bitmap
                                3. broadcast the final bitmap to all devices, and apply masked select based on the bitmap
                                [the result table is broadcast]
                case 4-OUTER:
                    case 4-OUTER-True:
                        partition condition: the other one is partitioned either on join condition or NOT
                        execution 1: identical to [4-SEMI-2-True execution1]
                        execution 2: identical to [case 4-OUTER-2-False]
                    case 4-OUTER-False: (Similar to case 4-OUTER-2-False):
                        partition condition: the other one is partitioned either on join condition or NOT
                        execution (Similar to case 4-SEMI-2-False):
                            1. local join, obtain a bitmap(mask) recording the UN-match condition on each device
                            2. gather the bitmaps to the host reduce by LOGICAL_AND, to produce the final bitmap
                            3. broadcast the final bitmap to all devices to include un-matched rows and append null
                            [the result table is partitioned but not according any condition.]
            case 5: [the inverse condition of case 4]
                partition condition: join targeted table (A in A outer join B) is partitioned (either according
                    to join condition or NOT) and the other one is broadcast.
                execution: local join,
                [result table partition according to the other table] """

        # Initialize return values for join execution plan
        partition_left, partition_right = None, None  # Repartition strategies for input tables
        res_partition_on = None  # Result table partition keys
        
        # Determine broadcast status for both tables
        left_broadcast = not left_meta_info.split   
        right_broadcast = not right_meta_info.split 
        
        # Check if current table partitions satisfy join key requirements
        left_partition_ok = self.__is_satisfying_partition(left_meta_info, self.left_col_names)
        right_partition_ok = self.__is_satisfying_partition(right_meta_info, self.right_col_names)
        if left_broadcast and right_broadcast:
            # Case 1: Both tables are broadcast - optimal for small tables
            # All devices have complete data, can perform local join without communication
            join_plan = parallel_join_modes.local_join
            res_partition_on = None  # Result is also broadcast
        elif not left_broadcast and not right_broadcast:
            # Case 2/3: Both tables are partitioned - need to ensure compatible partitioning
            if not left_partition_ok:
                # Left table needs repartitioning to match join keys
                partition_left = 'repartition'
            if not right_partition_ok:
                # Right table needs repartitioning to match join keys
                partition_right = 'repartition'
            # After repartitioning (if needed), perform local join on each device
            join_plan = parallel_join_modes.local_join
            res_partition_on = self.__get_result_partition()  # Result partitioned on join key columns
        else:
            # Case 4/5: One table broadcast, one partitioned - mixed distribution scenario
            if not self.outer_flag and not self.semi_flag:
                # Case 4-Inner: Inner join with mixed distribution
                # Join targeted table is broadcast table, thus provides all needed data locally. 
                    #Partitioned table determines result partition
                join_plan = parallel_join_modes.local_join
                if left_broadcast:
                    # Left broadcast(join targeted table), right partitioned: result follows right table's partition
                    res_partition_on = right_meta_info.partition_on
                    # res_partition_on = self.__get_result_partition_from_one_side(right_meta_info.partition_on, left_flag=False)
                else:  # right broadcast
                    # Right broadcast(join targeted table), left partitioned: result follows left table's partition
                    res_partition_on = left_meta_info.partition_on
                    # res_partition_on = self.__get_result_partition_from_one_side(left_meta_info.partition_on, left_flag=True)
            elif (self.left_flag and left_broadcast) or (not self.left_flag and right_broadcast):
                # Case 4-semi/outer (True/False)
                if right_partition_ok or left_partition_ok:
                    # Case 4-Semi/Outer-True:  join targeted table broadcast, the other table properly partitioned on join keys
                    # Split join targeted table and save corresponding partition to match join partition for local processing
                    if self.left_flag:  
                        partition_left = 'split_and_save'
                    else:
                        partition_right = 'split_and_save'
                    join_plan = parallel_join_modes.local_join
                    res_partition_on = self.__get_result_partition()  # Result partitioned on join key columns
                else:
                    # Case 4-Semi/Outer-False: join targeted table broadcast, the other table not properly partitioned
                    if self.semi_flag:
                        # Semi-join: Use broadcast strategy with global reduction
                        # Each device computes local matches, then globally reduce with OR operation
                        join_plan = parallel_join_modes.broadcast_semi
                        res_partition_on = None  # Result is broadcast after global reduction
                    else:  # self.outer_flag
                        # Outer join: Use broadcast strategy with global coordination
                        # Gather unmatched rows globally and append on master device
                        join_plan = parallel_join_modes.broadcast_outer
                        # NOTE: Gathering unmatched rows to master destroys original partition
                        # Result is partitioned but without meaningful partition keys
                        res_partition_on = []
            else:
                # Case 5: Inverse of Case 4 - target table is partitioned, other table is broadcast
                # This is the optimal scenario: target table determines result partition, broadcast provides all data
                join_plan = parallel_join_modes.local_join
                # Result partition follows the target table's partition 
                res_partition_on = left_meta_info.partition_on if self.left_flag else right_meta_info.partition_on

        return partition_left, partition_right, join_plan, res_partition_on
