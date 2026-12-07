"""
Data Type Definitions

This module defines the supported data types for the TQEx storage system.
It provides a simple enumeration of data types that can be used throughout
the system for type checking and data processing operations.
"""

class DataType:
    """
    Enumeration of supported data types in the TQEx system.
    
    This class defines the standard data types that can be stored and processed
    by the storage module. Each type corresponds to a specific data representation
    and processing method.
    
    Attributes:
        int (int): Integer data type (0)
        float (int): Floating-point data type (1)
        character (int): Character data type (2)
        string (int): String data type (3)
        date (int): Date data type (4)
        enum (int): Enumeration data type (5)
        timestamp (int): Timestamp/minute-bucket data type (6)
    """
    int = 0
    float = 1
    character = 2
    string = 3
    date = 4
    enum = 5
    timestamp = 6
