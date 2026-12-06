"""
Storage Package for Data Management

This package provides comprehensive data storage and management capabilities
for the TQEx system. It includes implementations for tables, columns, data types,
and string operations optimized for GPU/CPU execution.

Main Components:
- Column: Base class for column data storage and operations
- CharColumn: Specialized column for character/string data
- Table: Main data structure for storing and managing tabular data, consist of multiple columns
- DataType: Enumeration of supported data types
- TensorString: Abstract base class for string operations on tensors
- TQP_String: Optimized string implementation for TQEx
- VarChar_String: Variable-length string implementation
- Utility functions: Helper functions for data manipulation

Usage Example:
    from src.storage import Table, Column, DataType
    
    # Create columns
    col1 = Column(torch.tensor([1, 2, 3]), DataType.int, 'cuda:0')
    col2 = Column(torch.tensor([1.1, 2.2, 3.3]), DataType.float, 'cuda:0')
    
    # Create table
    table = Table(['id', 'value'], [col1, col2])
    
    # Get DataFrame for display
    df = table.get_DataFrame()
"""

from .Table import Table
from .column import Column,CharColumn, new_column_like, new_char_column_like
from .datatype import DataType
from .tensor_string import TensorString, TQP_String, VarChar_String, init_TCR_String, compute_str_encode
from .util import get_datatype_from_tensor



