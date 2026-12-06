"""
Foreign Key Join Implementation

This module implements a foreign key join algorithm that uses direct array
indexing for O(1) lookup performance. It's optimized for cases where the
join keys form a foreign key relationship with a dense key space.

The implementation creates a mapping array where each possible key value
maps directly to its corresponding row index in the build table, enabling
very fast lookup operations.
"""

import torch

# from src.execution.operator.join.Join_Condition import Join_Condition
from src.execution.operator.join.Join_Templates.Build_Structure_Template import Build_Structure_Template

# Maximum value for int32 to determine appropriate data type
INT32_MAX = 2 ** 32 - 1

class ForeignKey_Map(Build_Structure_Template):
    """
    Foreign key join implementation using direct array indexing.
    
    This class implements an extremely efficient join algorithm for foreign key
    relationships where the join keys form a dense mapping. It uses direct array
    indexing for O(1) lookup performance.
    
    The implementation creates a mapping array where each possible key value
    maps directly to its corresponding row index in the build table. This is
    most efficient when the key space is relatively dense and small.
    
    Attributes:
        fk_map (torch.Tensor): Direct mapping from key values to row indices
        dtype: Data type used for the mapping (int32 or int64)
        probe_match_mask (torch.Tensor): Mask indicating which probe entries matched
    """
    
    def __init__(self, build_data: torch.Tensor, join_condition, args):
        """
        Initialize the foreign key mapping structure.
        
        Args:
            build_data (torch.Tensor): Join key data from build table
            join_condition: Join condition configuration
            args: Upper bound of the key space
        """
        super().__init__(build_data, join_condition,args)
        upper_bound = args
        
        # Choose appropriate data type based on key space size
        self.dtype = torch.int64 if upper_bound > INT32_MAX else torch.int32
        
        # Create direct mapping array initialized with -1 (no match)
        fk_map = torch.full((upper_bound,),fill_value=-1, dtype=self.dtype ,
                          device=build_data.device)
        
        # Map each key value to its corresponding row index
        fk_map[build_data] = torch.arange(build_data.numel(), dtype=self.dtype, device=build_data.device)
        self.fk_map = fk_map

    def lookup(self, probe_data:torch.Tensor):
        """
        Perform O(1) lookup using direct array indexing.
        
        Args:
            probe_data (torch.Tensor): Join key data from probe table
            
        Returns:
            Tuple of (matched_bucket_id, matched_probe_id): result matching pairs, i.e., Indices of matching entries
        """
        self.probe_table_row_num = probe_data.shape[0]
        matches = self.fk_map[probe_data]
        mask = matches >= 0
        self.probe_match_mask = mask
        matched_bucket_id, matched_probe_id = matches[mask], mask.nonzero().view(-1)
        return  matched_bucket_id, matched_probe_id

    def match(self, lookup_res):
        """
        Direct return lookup_res since the result of the result lookup phase already provides
         the exact matched pairs.
        
        Args:
            lookup_res: Result from lookup() method
            
        Returns:
            Tuple of (matched_build_id, matched_probe_id): Same as lookup result
        """
        return lookup_res

    def find_match_after_lookup(self, lookup_res, build_flag:bool = None) -> torch.Tensor:
        """
        Find matched indices directly from lookup results.
        
        Args:
            lookup_res: Result from lookup() method
            build_flag (bool): If True, return build table indices; if False, return probe table indices
            
        Returns:
            torch.Tensor: Indices of matched rows
        """
        if build_flag:
            return Build_Structure_Template.find_match_last(self, lookup_res[0], build_flag)
        else:
            return self.probe_match_mask.nonzero().view(-1)
            
    def find_unmatch_after_lookup(self, lookup_res, build_flag:bool = None) -> torch.Tensor:
        """
        Find unmatched indices directly from lookup results.
        
        Args:
            lookup_res: Result from lookup() method
            build_flag (bool): If True, return build table indices; if False, return probe table indices
            
        Returns:
            torch.Tensor: Indices of unmatched rows
        """
        if build_flag:
            return Build_Structure_Template.find_unmatch_last(self, lookup_res[0], build_flag)
        else:
            return torch.logical_not(self.probe_match_mask).nonzero().view(-1)
