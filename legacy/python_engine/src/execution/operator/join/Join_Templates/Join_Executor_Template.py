"""
Join Executor Template for Different Join Types

This module provides template classes for executing different types of joins:
- Inner Join: Returns only matching rows from both tables
- Semi Join: Returns rows from one table that have matches in the other
- Anti Join: Returns rows from one table that don't have matches in the other  
- Outer Join: Returns all rows from one table, with NULLs for non-matching rows

The template pattern allows for consistent execution flow while supporting
different join semantics and different physical join implementations.
"""

# from src.execution.operator.join.Join_Condition import Join_Condition
from src.execution.operator.join.Join_Templates.Build_Structure_Template import Build_Structure_Template
from src.storage import Column, Table

import torch






class Join_Executor_Template():
    """
    Base template class for join execution.
    
    This class provides the common structure and preprocessing logic
    for all join types. Subclasses implement specific join semantics
    in their execute() methods.
    
    Attributes:
        build_table (Table): The table used to build the join structure
        probe_table (Table): The table used to probe the join structure
        join_condition: Configuration object containing join parameters
        build_structure (Build_Structure_Template): The data structure of the chosen join algorithm
        Join_columns (List[Column]): Columns of build table used for joining
        build_data (torch.Tensor): Join key data from build table
        probe_data (torch.Tensor): Join key data from probe table
        build_structure_cls: Class type for the build structure of the chosen join algorithm
    """
    
    def __init__(self,  join_condition):
        """
        Initialize the join executor template.
        
        Args:
            join_condition: Configuration object containing join parameters
        """
        self.build_table = None
        self.probe_table = None
        self.join_condition = join_condition
        self.build_structure: Build_Structure_Template = None
        self.Join_columns: [Column] = None
        self.build_data: torch.Tensor = None
        self.probe_data: torch.Tensor = None
        self.build_structure_cls = join_condition.mode


    def preprocess(self, build_table: Table, probe_table: Table):
        """
        Preprocess tables and prepare join data structures.
        
        This method computes join key data (build_data and probe_data) based on join columns for both tables
        and initializes the build structure of the chosen join algorithm based on the build_data.
        
        Args:
            build_table (Table): The table to build the join structure from
            probe_table (Table): The table to probe against the join structure
        """
        self.build_table = build_table
        self.probe_table = probe_table
        join_condition = self.join_condition
        
        # Extract join key data `build_data` from build table
        if len(join_condition.left_col_names) > 1:
            self.build_data, build_upper_bound = build_table.multi_column_encoding(
                join_condition.left_col_names, join_condition.descend_flags)
        else:
            column = build_table.get_column_by_id(join_condition.left_col_names[0])
            self.build_data = column.get_data()
            build_upper_bound = column.raw_min_max[1]
            
        # Extract join key data `probe_data` from probe table
        if len(join_condition.right_col_names) > 1:
            self.probe_data, probe_upper_bound = probe_table.multi_column_encoding(
                self.join_condition.right_col_names, join_condition.descend_flags)
        else:
            column = probe_table.get_column_by_id(join_condition.right_col_names[0])
            self.probe_data = column.get_data()
            probe_upper_bound = column.raw_min_max[1]
            
        # Initialize build structure
        args = max(build_upper_bound,probe_upper_bound) +1
        self.build_structure = self.build_structure_cls(build_data=self.build_data, join_condition = join_condition, args = args)


    def execute(self, build_table: Table, probe_table: Table,):
        """
        Execute the join operation.
        
        This method should be implemented by subclasses to define
        specific join semantics.
        
        Args:
            build_table (Table): The build table
            probe_table (Table): The probe table
        """
        pass


class Inner_Join_Executor_Template(Join_Executor_Template):
    """
    Executor for inner join operations.
    
    Inner join returns only rows that have matching values in both tables.
    This is the most common type of join operation.
    """

    def execute(self, build_table: Table, probe_table: Table, parallel_broadcast = False):
        """
        Execute inner join operation.
        
        Args:
            build_table (Table): The build table
            probe_table (Table): The probe table
            parallel_broadcast (bool): Whether under parallel-broadcast execution mode. 
                i.e. `Join_Condition.parallel_join_modes.[broadcast_outer/broadcast_semi]`
            
        Returns:
            Table: Result table containing matched rows from both tables
        """
        self.preprocess(build_table, probe_table)

        # Perform lookup and matching
        lookup_res = self.build_structure.lookup(self.probe_data)
        matched_build, matched_probe = self.build_structure.match(lookup_res)
        
        # Apply post-join filtering if specified
        filter = self.join_condition.filter
        if filter is not None:
            matched_build, matched_probe = filter.apply_filter(self.build_table, matched_build, self.probe_table,
                                                               matched_probe)

        return self.materialize_inner(matched_build, matched_probe)

    def materialize_inner(self, matched_build: torch.Tensor, matched_probe: torch.Tensor) -> Table:
        """
        Materialize the inner join result by combining matched rows.
        
        Args:
            matched_build (torch.Tensor): Indices of matched rows in build table
            matched_probe (torch.Tensor): Indices of matched rows in probe table
            
        Returns:
            Table: Result table with projected columns from both tables
        """
        left_projection = self.join_condition.left_projection
        right_projection = self.join_condition.right_projection
        res_cols = []
        
        # Add columns from build table
        for col_name in left_projection:
            col = self.build_table.get_column_by_id(col_name).apply_index(matched_build)
            res_cols.append(col)

        # Add columns from probe table
        for col_name in right_projection:
            col = self.probe_table.get_column_by_id(col_name).apply_index(matched_probe)
            res_cols.append(col)
            
        # Set column aliases
        alias = self.join_condition.alias
        if alias is None:
            alias = left_projection + right_projection
        return Table(column_names=alias, columns=res_cols, device=self.build_table.device)


class Semi_Join_Executor_Template(Join_Executor_Template):
    """
    Executor for semi-join and anti-join operations.
    
    Semi-join returns rows from one table that have matches in the other table.
    Anti-join returns rows from one table that don't have matches in the other table.
    """

    def execute(self, build_table: Table, probe_table: Table, parallel_broadcast = False):
        """
        Execute semi-join or anti-join operation.
        
        Args:
            build_table (Table): The build table
            probe_table (Table): The probe table
            parallel_broadcast (bool): Whether under parallel-broadcast execution mode. 
                i.e. `Join_Condition.parallel_join_modes.[broadcast_outer/broadcast_semi]`
        Returns:
            Table or torch.Tensor: Result table or indices depending on parallel_broadcast flag
        """
        self.preprocess(build_table, probe_table)
        
        build_flag = self.join_condition.left_flag

        lookup_res = self.build_structure.lookup(self.probe_data)
        filter = self.join_condition.filter
        
        if filter is not None:
            # If filtering is required, perform match() to extract full join pairs first
            matched_build, matched_probe = self.build_structure.match(lookup_res)
            matched_build, matched_probe = filter.apply_filter(self.build_table, matched_build, self.probe_table,
                                                               matched_probe)
            match_idx = matched_build if build_flag else matched_probe
            if self.join_condition.anti_flag:
                matched_idx = self.build_structure.find_unmatch_last(match_idx, build_flag=build_flag)
            else:
                matched_idx = self.build_structure.find_match_last(match_idx, build_flag=build_flag)
        else:
            # If no filtering, find matches directly from lookup results to reduce computation
            if self.join_condition.anti_flag:
                matched_idx = self.build_structure.find_unmatch_after_lookup(lookup_res, build_flag=build_flag)
            else:
                matched_idx = self.build_structure.find_match_after_lookup(lookup_res, build_flag=build_flag)

        # If under parallel-broadcast execution mode, return matched indices directly
        if parallel_broadcast:
            return matched_idx
        else: 
            # If under local execution mode, materialize the semi-join result
            return self.materialize_semi(matched_idx)

    def materialize_semi(self, matched_idx: torch.Tensor) -> Table:
        """
        Materialize the semi-join result.
        
        Args:
            matched_idx (torch.Tensor): Indices of matched rows
            
        Returns:
            Table: Result table with projected columns
        """
        # left-semi join
        if self.join_condition.left_flag:
            return self.build_table.apply_index(matched_idx, proj=self.join_condition.left_projection)
        else:
            # right-semi join
            return self.probe_table.apply_index(matched_idx, proj=self.join_condition.right_projection)


class Outer_Join_Executor_Template(Join_Executor_Template):
    """
    Executor for outer join operations.
    
    Outer join returns all rows from one table, with NULL values
    for non-matching rows from the other table.
    """

    def execute(self, build_table: Table, probe_table: Table, parallel_broadcast = False):
        """
        Execute outer join operation.
        
        Args:
            build_table (Table): The build table
            probe_table (Table): The probe table
            parallel_broadcast (bool): Whether under parallel-broadcast execution mode. 
                i.e. `Join_Condition.parallel_join_modes.[broadcast_outer/broadcast_semi]`
            
        Returns:
            Table or tuple: Result table or tuple of indices depending on parallel_broadcast flag
        """
        self.preprocess(build_table, probe_table)
        build_flag = self.join_condition.left_flag

        lookup_res = self.build_structure.lookup(self.probe_data)
        matched_build, matched_probe = self.build_structure.match(lookup_res)
        filter = self.join_condition.filter
        
        if filter is not None:
            # If filtering is required, perform match() to extract full join pairs first
            matched_build, matched_probe = filter.apply_filter(self.build_table, matched_build, self.probe_table,
                                                               matched_probe)
            if build_flag:
                unmatched_idx = self.build_structure.find_unmatch_last(matched_build, build_flag=build_flag)
            else:
                unmatched_idx = self.build_structure.find_unmatch_last(matched_probe,  build_flag=build_flag)
        else:
            # If no filtering, find unmatched indices directly from lookup results to reduce computation
            if build_flag:
                unmatched_idx = self.build_structure.find_unmatch_after_lookup(lookup_res,
                                                                               build_flag=build_flag)
            else:
                unmatched_idx = self.build_structure.find_unmatch_after_lookup(lookup_res,
                                                                               build_flag=build_flag)
        # If under parallel-broadcast execution mode, return matched indices and unmatched indices directly
        if parallel_broadcast:
            return matched_build, matched_probe, unmatched_idx
        # If under local execution mode, materialize the outer join result
        return self.materialize_outer(matched_build, matched_probe, unmatched_idx)

    def materialize_outer(self, matched_build: torch.Tensor, matched_probe: torch.Tensor,
                          unmatched_idx: torch.Tensor) -> Table:
        """
        Materialize the outer join result by combining matched and unmatched rows.
        
        Args:
            matched_build (torch.Tensor): Indices of matched rows in build table
            matched_probe (torch.Tensor): Indices of matched rows in probe table
            unmatched_idx (torch.Tensor): Indices of unmatched rows
            
        Returns:
            Table: Result table with projected columns and NULL values for unmatched rows
        """
        left_projection = self.join_condition.left_projection
        right_projection = self.join_condition.right_projection
        res_cols = []
        
        if unmatched_idx is not None:
            null_num = unmatched_idx.numel()
            left_flag = self.join_condition.left_flag
            
            # Combine matched and unmatched indices
            if left_flag:
                matched_build = torch.cat((matched_build, unmatched_idx))
                matched_probe = torch.cat((matched_probe,
                                           torch.zeros((null_num,), dtype=torch.bool, device=matched_build.device)))
            else:
                matched_build = torch.cat((matched_probe,
                                           torch.zeros((null_num,), dtype=torch.bool, device=matched_build.device)))
                matched_probe = torch.cat((matched_probe, unmatched_idx))
                
            # Add columns from build table
            for col_name in left_projection:
                if left_flag:
                    col =  self.build_table.get_column_by_id(col_name).apply_index(matched_build)
                else:
                    col = self.build_table.get_column_by_id(col_name).apply_index_with_null(
                        matched_build, null_num=null_num)
                res_cols.append(col)

            # Add columns from probe table
            for col_name in right_projection:
                if left_flag:
                    col = self.probe_table.get_column_by_id(col_name).apply_index_with_null(
                        matched_probe, null_num=null_num)
                else:
                    col = self.probe_table.get_column_by_id(col_name).apply_index(matched_probe)
                res_cols.append(col)
        else:
            # No unmatched rows, treat as inner join
            for col_name in left_projection:
                col = self.build_table.get_column_by_id(col_name).apply_index(matched_build)
                res_cols.append(col)
            for col_name in right_projection:
                col = self.probe_table.get_column_by_id(col_name).apply_index(matched_probe)
                res_cols.append(col)
                
        # Set column aliases
        alias = self.join_condition.alias
        if alias is None:
            alias = left_projection + right_projection
        return Table(column_names=alias, columns=res_cols, device=self.build_table.device)
