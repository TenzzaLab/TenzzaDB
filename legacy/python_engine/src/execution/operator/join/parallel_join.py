"""
Parallel Join Execution Module

This module implements parallel join execution strategies for distributed table processing.
It coordinates join operations across multiple devices using different execution modes
based on data partitioning and join type requirements.
"""

from src.storage import Table
from .Join_Condition import Join_Condition
from multiprocessing.dummy import Pool
from .apply_join import join
import torch
from .Join_Templates.Join_Executor_Template import Semi_Join_Executor_Template, Outer_Join_Executor_Template
from .Join_Condition import parallel_join_modes


def parallel_join(join_plan, left_table_list: [Table], right_table_list: [Table],
                  master_device, device_list, condition: Join_Condition, pool: Pool):
    """
    [Main Entry Point] Execute parallel join operation based on selected execution plan.
    
    This function dispatches to the appropriate parallel join strategy based on
    the execution plan determined by the join condition's parallel planning logic.
    
    Args:
        join_plan: Selected parallel execution mode from parallel_join_modes
        left_table_list (List[Table]): List of left table partitions across devices
        right_table_list (List[Table]): List of right table partitions across devices
        master_device: Master device for coordination and result aggregation
        device_list: List of target devices for parallel processing
        condition (Join_Condition): Join configuration and parameters
        pool (Pool): Thread pool for parallel execution
        
    Returns:
        List[Table]: List of join result tables, one per device
        
    Raises:
        ValueError: If join_plan is not recognized
    """
    if join_plan == parallel_join_modes.local_join:
        # Local join: each device joins its local table partitions
        res = __do_local_join(left_table_list, right_table_list, condition, pool)
    elif join_plan == parallel_join_modes.broadcast_semi:
        # Broadcast semi-join: coordinate semi-join across devices with global reduction
        res = __do_broadcast_semi(left_table_list, right_table_list,
                                  master_device, device_list, condition, pool)
    elif join_plan == parallel_join_modes.broadcast_outer:
        # Broadcast outer join: coordinate outer-join with global unmatched row reduction
        res = __do_broadcast_outer(left_table_list, right_table_list,
                                   master_device, device_list, condition, pool)
    else:
        raise ValueError(f'Invalid join plan: {join_plan}')
    return res


def __do_local_join(left_table_list: [Table], right_table_list: [Table], condition: Join_Condition, pool: Pool):
    """
    [Local Join Strategy] Perform join locally on each device.
    
    This strategy is used when data is properly partitioned (or broadcast) such that each device
    can perform the complete join operation on its local data without requiring
    coordination with other devices.
    
    Args:
        left_table_list (List[Table]): Left table partitions
        right_table_list (List[Table]): Right table partitions  
        condition (Join_Condition): Join configuration
        pool (Pool): Thread pool for parallel execution
        
    Returns:
        List[Table]: Local join results for each device
    """
    local_join_res = pool.starmap(join, [(condition, left_table, right_table) for
                                         left_table, right_table in zip(left_table_list, right_table_list)])
    return local_join_res


def __do_broadcast_semi(left_table_list: [Table], right_table_list: [Table],
                        master_device, device_list, condition: Join_Condition, pool: Pool):
    """
    [Broadcast Semi-Join Strategy] Coordinate semi-join across devices with global reduction.
    
    This strategy is used for semi-joins when the target table is broadcast and
    requires global coordination to determine which rows have matches across all devices.
    
    Process:
    1. Perform local semi-join on each device to find local matches
    2. Reduce match information globally (union for semi, intersection for anti)
    3. Broadcast final match indices to all devices
    4. Materialize final results on each device
    
    Args:
        left_table_list (List[Table]): Left table partitions
        right_table_list (List[Table]): Right table partitions
        master_device: Device for global coordination
        device_list: List of target devices
        condition (Join_Condition): Join configuration
        pool (Pool): Thread pool for parallel execution
        
    Returns:
        List[Table]: Semi-join results on each device
    """
    # Create executor for each device
    executor_list = [Semi_Join_Executor_Template(condition) for _ in left_table_list]
    
    # Phase 1: Perform local semi-join on each device
    matched_idx_list = pool.starmap(Semi_Join_Executor_Template.execute,
                                    [(executor, left_table, right_table, True) for
                                        executor, left_table, right_table in
                                        zip(executor_list, left_table_list, right_table_list)])

    # Phase 2: Global reduction of match indices
    if condition.anti_flag:
        # Anti-join: find rows that have NO matches across all devices
        idx = __reduce_unmatched_idx_list_v1(matched_idx_list, master_device)
    else:
        # Semi-join: find rows that have matches on any device
        idx = __reduce_matched_idx_list_v1(matched_idx_list, master_device)
    
    # Phase 3: Broadcast final indices to all devices
    broadcast_idx_list = __broadcast_idx(idx, device_list)
    
    # Phase 4: Materialize final results on each device
    final_join_res = pool.starmap(Semi_Join_Executor_Template.materialize_semi,
                                  [(semi_executor, idx) for
                                   semi_executor, idx in zip(executor_list, broadcast_idx_list)])

    return final_join_res


def __do_broadcast_outer(left_table_list: [Table], right_table_list: [Table],
                         master_device, device_list, condition: Join_Condition, pool: Pool):
    """
    [Broadcast Outer Join Strategy] Coordinate outer join with global unmatched row handling.
    
    This strategy is used for outer joins when global coordination is needed to
    properly handle unmatched rows that should be included in the final result.
    
    Process:
    1. Perform local outer join on each device
    2. Collect unmatched row indices from all devices
    3. Globally reduce unmatched indices (intersection for true unmatched)
    4. Materialize final results, and only the master device append unmatched rows with nulls
    
    Args:
        left_table_list (List[Table]): Left table partitions
        right_table_list (List[Table]): Right table partitions
        master_device: Device for global coordination
        device_list: List of target devices
        condition (Join_Condition): Join configuration
        pool (Pool): Thread pool for parallel execution
        
    Returns:
        List[Table]: Outer join results on each device
    """
    # Create executor for each device
    executor_list = [Outer_Join_Executor_Template(condition) for _ in left_table_list]
    
    # Phase 1: Perform local outer join on each device
    local_join_res = pool.starmap(Outer_Join_Executor_Template.execute,
                                  [(executor, left_table, right_table, True) for
                                   executor, left_table, right_table in
                                   zip(executor_list, left_table_list, right_table_list)])
    
    # Phase 2: Extract unmatched indices from local results
    unmatched_idx_list = []
    for matched_build, matched_probe, unmatched_idx in local_join_res:
        unmatched_idx_list.append(unmatched_idx)

    # Phase 3: Global reduction of unmatched indices
    reduced_unmatched_idx = __reduce_unmatched_idx_list_v1(unmatched_idx_list, master_device)

    
    # Phase 4: Materialize final results, where only the master device append unmatched rows with nulls
    final_join_res = pool.starmap(Outer_Join_Executor_Template.materialize_outer,
                                  [(executor, matched_build, matched_probe,
                                    (reduced_unmatched_idx if i==0 else None)) for
                                   i, (executor, (matched_build, matched_probe, _))
                                   in enumerate(zip(executor_list, local_join_res))])
    return final_join_res


def __reduce_matched_idx_list_v1(matched_idx_list, master_device):
    """
    [Global Reduction] Concatenate matched indices from all devices and find unique indices (union operation).
        - Used for semi-join operations.
    
    Args:
        matched_idx_list (List[torch.Tensor]): Matched indices from each device
        master_device: Target device for result computation
        
    Returns:
        torch.Tensor: Unique indices of rows that have matches across all devices
    """
    # Move all indices to master device
    matched_idx_list = [matched_idx.to(master_device) for matched_idx in matched_idx_list]
    
    # Concatenate and find unique indices (union operation)
    cat_matched_idx = torch.cat(matched_idx_list)
    idx = torch.unique(cat_matched_idx)
    return idx


def __reduce_unmatched_idx_list_v1(unmatched_idx_list, master_device):
    """
    [Global Reduction] Concatenate and find truly unmatched indices across all devices through unique and comparison(intersection operation).
    
    Args:
        unmatched_idx_list (List[torch.Tensor]): Unmatched indices from each device
        master_device: Target device for result computation
        
    Returns:
        torch.Tensor: Indices of rows that are unmatched on all devices
    """
    # Move all indices to master device
    unmatched_idx_list = [unmatched_idx.to(master_device) for unmatched_idx in unmatched_idx_list]
    
    # Concatenate all unmatched indices
    cat_matched_idx = torch.cat(unmatched_idx_list)
    
    # Find indices that appear in all device lists (intersection operation)
    idx, counts = torch.unique(cat_matched_idx, return_counts=True)
    mask = counts == len(unmatched_idx_list)  # Must appear in all devices
    return idx[mask]


def __broadcast_idx(idx, device_list):
    """
    [Index Broadcasting] Broadcast index tensor to all target devices.
    
    This function copies the globally reduced indices to all devices
    for final result materialization.
    
    Args:
        idx (torch.Tensor): Index tensor on master device
        device_list: List of target devices
        
    Returns:
        List[torch.Tensor]: Index tensor copied to each device
    """
    return [idx.to(device) for device in device_list]
