"""
Build Structure Template for Join Operations

This module defines the abstract base class for building join data structures.
It provides the interface for different join algorithms (hash join, index join, etc.)
to implement their specific lookup and matching strategies.

The template pattern allows for flexible implementation of various join algorithms
while maintaining a consistent interface for the join executor.
"""

from abc import abstractmethod

import torch

# from src.execution.operator.join.Join_Condition import Join_Condition


class Build_Structure_Template:
    """
    Abstract base class for join data structure implementations.
    
    This class defines the interface that all join algorithms must implement.
    It provides both abstract methods that must be implemented by subclasses
    and concrete utility methods for common operations.
    
    Attributes:
        build_table_row_num (int): Number of rows in the build table
        probe_table_row_num (int): Number of rows in the probe table (set during lookup)
    """
    
    def __init__(self, build_data:torch.Tensor, join_condition,args):
        """
        Initialize the build structure template.
        
        Args:
            build_data (torch.Tensor): Data from the build table used for join keys
            join_condition: Join condition configuration object
            args: Additional arguments specific to the implementation
        """
        self.build_table_row_num = build_data.shape[0]
        self.probe_table_row_num = None
        pass

    @abstractmethod
    def lookup(self, probe_data:torch.Tensor) :
        """
        Perform lookup operation on probe data.
        
        This the method should find all matching entries in the build structure
        for each row in the given probe data. The structure of the lookup result
        differs among various join algorithms.
        
        Args:
            probe_data (torch.Tensor): Join key data from the probe table
            
        Returns:
            Lookup result that can be used by the match() method
        """
        pass

    @abstractmethod
    def match(self, lookup_res):
        """
        Extract matched join pairs(two tensor recording the indices of the matched rows for
        build data and probe data respectively.) from lookup results.
        
        Args:
            lookup_res: Result from the lookup() method
            
        Returns:
            Tuple of (matched_build_indices, matched_probe_indices)
        """
        pass

    @abstractmethod
    def find_match_after_lookup(self, lookup_res, build_flag:bool ) -> torch.Tensor:
        """
        Find matched indices directly from lookup results without full matching (extraction).
        
        This is an optimization for semi-join and anti-join operations where
        we only need to know which rows match, not the complete match result.
        
        Args:
            lookup_res: Result from the lookup() method
            build_flag (bool): If True, return the matched indices of build table; if False, return probe table matched indices
            
        Returns:
            torch.Tensor: Indices of matched rows
        """
        pass

    @abstractmethod
    def find_unmatch_after_lookup(self, lookup_res, build_flag:bool) -> torch.Tensor:
        """
        Find unmatched indices directly from lookup results without full matching (extraction).
        
        This is used for anti-join operations to find rows that don't match.
        
        Args:
            lookup_res: Result from the lookup() method
            build_flag (bool): If True, return the unmatched indices of build table; if False, return probe table unmatched indices
            
        Returns:
            torch.Tensor: Indices of unmatched rows
        """
        pass

    def find_match_last(self, matched_idx:torch.Tensor, build_flag:bool ) -> torch.Tensor:
        """
        Find matched indices from the result of match().
        Find all matched indices by creating a bitmap from matched indices.
        
        Args:
            matched_idx (torch.Tensor): Indices of matched rows
            build_flag (bool): If True, return the unmatched indices of build table; if False, return probe table unmatched indices
            
            
        Returns:
            torch.Tensor: All matched indices (same as input, but validates completeness)
        """
        num_rows = self.build_table_row_num if build_flag else self.probe_table_row_num
        matched_bitmap = torch.zeros(num_rows, dtype=torch.bool, device=matched_idx.device)
        matched_bitmap[matched_idx] = True
        return matched_bitmap.nonzero().view(-1)

    def find_unmatch_last(self, matched_idx:torch.Tensor, build_flag:bool ) -> torch.Tensor:
        """
        Find unmatched indices from the result of match().
        Find all unmatched indices by creating a bitmap from unmatched indices.
        
        Args:
            matched_idx (torch.Tensor): Indices of matched rows
            build_flag (bool): If True, return the unmatched indices of build table; if False, return probe table unmatched indices
            
        Returns:
            torch.Tensor: Indices of unmatched rows
        """
        num_rows = self.build_table_row_num if build_flag else self.probe_table_row_num
        matched_bitmap = torch.ones(num_rows, dtype=torch.bool, device= matched_idx.device)
        matched_bitmap[matched_idx] = False
        return matched_bitmap.nonzero().view(-1)
