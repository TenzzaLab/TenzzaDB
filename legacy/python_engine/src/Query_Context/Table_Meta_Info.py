"""
Table Metadata Information

This module defines the Table_Meta_Info class for storing metadata about
table partitioning and distribution in parallel query contexts.

The metadata information is crucial for determining optimal execution
strategies for parallel operations such as joins and aggregations.
"""

class Table_Meta_Info:
    """
    Metadata information for table partitioning and distribution.
    
    This class stores information about how a table is distributed across
    devices in a parallel query context, including whether it is split (partitioned)
    and which columns it is partitioned on.
    
    Attributes:
        split (bool): Whether the table is split across multiple devices
        partition_on (list): List of columns the table is partitioned on
    """
    
    def __init__(self, split, partition_on):
        """
        Initialize table metadata information.
        
        Args:
            split (bool): Whether the table is split across multiple devices
            partition_on (list): List of columns the table is partitioned on
        """
        self.split = split
        self.partition_on = partition_on

    def clone(self):
        """
        Create a copy of the metadata information.
        
        Returns:
            Table_Meta_Info: New instance with identical metadata
        """
        return Table_Meta_Info(self.split, self.partition_on)