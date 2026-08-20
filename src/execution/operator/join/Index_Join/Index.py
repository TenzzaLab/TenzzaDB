"""
Index-based Join Implementation

This module implements an index-based join algorithm that uses sorted arrays
and binary search for efficient lookup during join operations. It can automatically
check the data property of input build_data to avoid unnecessary sort and compress
to improve efficiency.

The implementation uses torch.bucketize for O(log n) lookup performance and
provides multiple matching algorithms optimized for different data distributions.
"""

import torch
from src.execution.operator.join.Join_Templates.Build_Structure_Template import Build_Structure_Template

from .Match_methods.match_unroll import match_unroll, extract_build_id_unroll
from .Match_methods.match_unroll_nonzero import match_unroll_nonzero, \
    extract_build_id_unroll_nonzero
from .Match_methods.match_skew import match_skew, extract_build_id_skew

# Dictionary mapping match method names to their implementations
match_methods = {
    'skew': (match_skew, extract_build_id_skew),
    'unroll': (match_unroll, extract_build_id_unroll),
    'unroll_nonzero': (match_unroll_nonzero, extract_build_id_unroll_nonzero)
}

# Default matching method
MATCH_MODE = 'unroll'
match, extract = match_methods[MATCH_MODE]


class Index(Build_Structure_Template):
    """
    Index-based join implementation using sorted arrays and binary search.
    
    This class implements an efficient join algorithm that:
    1. Sorts the build table data if not already sorted
    2. Creates a unique index for efficient lookup
    3. Uses torch.bucketize for O(log n) probe operations
    4. Supports multiple matching strategies for different data distributions
    
    Attributes:
        sorted_val (torch.Tensor): Sorted values of build_data
        sorted_idx (torch.Tensor): Indices mapping sorted values back to original positions
        unique_index (torch.Tensor): Unique index for efficient lookup
        counts (torch.Tensor): Count of occurrences for each unique value 
        prefix (torch.Tensor): elements sharing the same value are stored adjacently in 
            sorted_idx/sorted_val, forming join buckets. The prefix recording the start offset
            of each bucket in sorted_idx/sorted_val to facilitate match(), i.e., the join pair
            extraction phase.
    """
    
    def __init__(self, build_data: torch.Tensor, join_condition, args=None):
        """
        Initialize the index-based join structure.
        
        Args:
            build_data (torch.Tensor): Join key data from build table
            join_condition: Join condition configuration
            args: Additional arguments (not used in this implementation)
        """
        self.build_table_row_num = build_data.shape[0]
        super().__init__(build_data, join_condition, args)
        
        # Sort build data if not already sorted
        if join_condition.left_sorted:
            self.sorted_idx = None
            self.sorted_val = build_data
        else:
            self.sorted_val, self.sorted_idx = torch.sort(build_data)

        # Create unique index for efficient lookup
        if join_condition.left_unique:
            # if build table is already unique, no need to create unique index, directly use the sorted values as index 
            self.prefix = None
            self.unique_index = self.sorted_val
            self.counts = None
        else:
            # if build table is not unique, create unique index
            self.unique_index, self.counts = torch.unique_consecutive(self.sorted_val, return_counts=True)
            self.prefix = torch.cumsum(self.counts, dim=0) - self.counts

    def lookup(self, probe_data: torch.Tensor):
        """
        Perform lookup operation using binary search.
        
        Args:
            probe_data (torch.Tensor): Join key data from probe table
            
        Returns:
            Tuple of (matched_bucket_id, matched_probe_id): Indices of matching join buckets in 
                build table and correponding probe data indices
        """
        self.probe_table_row_num = probe_data.numel()
        bucket_id = torch.bucketize(probe_data, self.unique_index, right=True) - 1
        mask = self.unique_index[bucket_id] == probe_data
        matched_bucket_id, matched_probe_id = bucket_id[mask], mask.nonzero().view(-1)
        return matched_bucket_id, matched_probe_id

    def match(self, lookup_res):
        """
        Extract matched indices using the selected matching algorithm.
        
        Args:
            lookup_res: Result from lookup() method
            
        Returns:
            Tuple of (res_build_id, res_probe_id): Matched join pairs, i.e. matched indices from both tables
        """
        if self.prefix is not None:
            res_build_id, res_probe_id = match(lookup_res, counts=self.counts, prefix=self.prefix)
        else:
            res_build_id, res_probe_id = lookup_res
        if self.sorted_idx is not None:
            res_build_id = self.sorted_idx[res_build_id]
        return res_build_id, res_probe_id

    def find_match_after_lookup(self, lookup_res, build_flag: bool ) -> torch.Tensor:
        """
        Find matched indices directly from lookup results for semi-join operations.
        
        Args:
            lookup_res: Result from lookup() method
            build_flag (bool): If True, return build table indices; if False, return probe table indices
            
        Returns:
            torch.Tensor: Indices of matched rows
        """
        matched_bucket_id, matched_probe_id = lookup_res
        if build_flag:
            res = matched_bucket_id
            if self.prefix is not None:
                res = extract(matched_bucket_id, counts=self.counts, prefix=self.prefix)
            if self.sorted_idx is not None:
                res = self.sorted_idx[res]
            return res
        else:
            return torch.unique_consecutive(matched_probe_id)

    def find_unmatch_after_lookup(self, lookup_res, build_flag: bool ) -> torch.Tensor:
        """
        Find unmatched indices directly from lookup results for anti-join operations.
        
        Args:
            lookup_res: Result from lookup() method
            build_flag (bool): If True, return build table indices; if False, return probe table indices
            
        Returns:
            torch.Tensor: Indices of unmatched rows
        """

        matched_bucket_id, matched_probe_id = lookup_res
        if build_flag:
            if self.prefix is None:
                return self.find_unmatch_last(lookup_res, build_flag)
            else:
                matched_idx = extract(matched_bucket_id, counts=self.counts, prefix=self.prefix)
                unmatched_idx = Build_Structure_Template.find_unmatch_last(self, matched_idx, build_flag)
                if self.sorted_idx is not None:
                    unmatched_idx = self.sorted_idx[unmatched_idx]
                return unmatched_idx
        else:
            return self.find_unmatch_last(matched_probe_id, build_flag=False)

    def find_unmatch_last(self, matched_idx: torch.Tensor, build_flag: bool ) -> torch.Tensor:
        """
        Find unmatched indices with proper index mapping for sorted data.
        
        Args:
            matched_idx (torch.Tensor): Indices of matched rows
            build_flag (bool): If True, return build table indices; if False, return probe table indices
            
        Returns:
            torch.Tensor: Indices of unmatched rows
        """
        res = Build_Structure_Template.find_unmatch_last(self, matched_idx, build_flag)
        if build_flag and self.sorted_idx is not None:
            res = self.sorted_idx[res]
        return res

    def find_match_last(self, matched_idx: torch.Tensor, build_flag: bool ) -> torch.Tensor:
        """
        Find matched indices with proper index mapping for sorted data.
        
        Args:
            matched_idx (torch.Tensor): Indices of matched rows
            build_flag (bool): If True, return build table indices; if False, return probe table indices
            
        Returns:
            torch.Tensor: Indices of matched rows
        """
        res = matched_idx
        if build_flag and self.sorted_idx is not None:
            res = self.sorted_idx[res]
        return res
