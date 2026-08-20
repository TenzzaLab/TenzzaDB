"""
Aggregate Operator Package

This package provides comprehensive aggregation functionality for SQL-like operations.
It supports both single-device and parallel aggregation with various optimization strategies.

Main Components:
- Aggregate_Condition: Defines aggregation parameters and conditions
- apply_aggregate_single: Single-device aggregation entry point
- apply_aggregate_parallel: Parallel aggregation entry point

The package handles both global aggregation (without GROUP BY) and group aggregation
(with GROUP BY), with automatic optimization selection based on data characteristics.
"""

from .aggregate_condition import Aggregate_Condition
from .apply_aggregate import apply_aggregate_parallel, apply_aggregate_single