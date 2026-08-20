"""
Aggregate Application Module

This module provides the main entry points for applying aggregation operations on tables.
It supports both single-device and parallel aggregation with various optimization strategies.
The module handles both global aggregation (without GROUP BY) and group aggregation (with GROUP BY).
"""

from .aggregate_condition import Aggregate_Condition
from src.storage import Table
from .global_aggregate import global_aggregate, final_global_aggregate
from .group_aggregate import group_aggregate
from multiprocessing.dummy import Pool
from src.Query_Context import Table_Meta_Info

# Threshold for determining whether to gather results to master node or use exchange-based aggregation
GATHER_TO_MASTER_THRESHOLD = 1000


def apply_aggregate_single(condition: Aggregate_Condition, table: Table):
    """
    [Main entry point of single aggregation] 
    Apply aggregation operation on a single device/table.
    
    This function serves as the main entry point for single-device aggregation.
    It automatically determines whether to perform global or group aggregation
    based on the presence of GROUP BY clause in the condition.
    
    Args:
        condition (Aggregate_Condition): The aggregation condition containing all necessary parameters
        table (Table): The input table to be aggregated
        
    Returns:
        Table: The aggregated result table
    """
    if condition.group_by is None:
        # Global aggregation: aggregate functions without GROUP BY clause
        res = global_aggregate(condition, table)
    else:
        # Group aggregation: aggregate functions with GROUP BY clause
        res = group_aggregate(condition, table)
    return res

def apply_aggregate_parallel(mode: Aggregate_Condition.parallel_agg_modes, condition: Aggregate_Condition, 
                           meta_info, table_list: [Table], device_list, pool: Pool):
    """
    [Parallel aggregate entry points] for applying multi-device (parallel) aggregation
    
    This function coordinates parallel aggregation based on the specified mode.
    It handles different parallel aggregation strategies(defined in Aggregate_Condition.parallel_agg_modes) including local-only,
    repartition-and-local, and local-repartition-final modes.
    
    Args:
        mode (Aggregate_Condition.parallel_agg_modes): The parallel aggregation mode
        condition (Aggregate_Condition): The aggregation condition
        meta_info: Metadata information about table partitioning
        table_list (List[Table]): List of input tables to be aggregated
        device_list: List of target devices for parallel processing
        pool (Pool): Thread pool for parallel execution
        
    Returns:
        Tuple: (result_tables, partition_flag) where result_tables contains the aggregated results
               and partition_flag indicates whether the result is partitioned
    """
    if mode in [Aggregate_Condition.parallel_agg_modes.local, 
                Aggregate_Condition.parallel_agg_modes.repartition_and_local]:
        # Local aggregation mode: all local aggregates are applied when input table 
        # is already partitioned according to the aggregation keys
        return __do_local_aggregate(condition, table_list, pool), meta_info.split
    else:
        if condition.group_by is None:
            # Global aggregation 
            res = parallel_global_aggregate(condition, table_list, pool)
            partition_flag = False
        else:
            # Group aggregation 
            res, partition_flag = parallel_group_aggregate(condition, table_list, device_list, pool)
        return res, partition_flag


def parallel_group_aggregate(condition: Aggregate_Condition, table_list: [Table], device_list, pool: Pool):
    """
    [Parallel group-aggregate entry points]
    
    This function implements a two-phase parallel group aggregation:
    1. Local phase: Each table performs group aggregation locally
    2. Exchange phase: Results are either gathered to master or exchanged based on result size
    3. Final phase: aggregate the exchanged local(partial) join results
    Args:
        condition (Aggregate_Condition): The aggregation condition
        table_list (List[Table]): List of input tables
        device_list: List of target devices
        pool (Pool): Thread pool for parallel execution
        
    Returns:
        Tuple: (result_tables, partition_flag) where partition_flag indicates 
               whether the result is partitioned across devices
    """
    # Phase 1: Local aggregation on each table
    local_aggregate_res = pool.starmap(group_aggregate,
                                       [(condition, table, 'parallel-local') for
                                        table in table_list])
    
    # Determine final aggregation strategy based on result size
    sample_table_size = local_aggregate_res[0].length
    if sample_table_size < GATHER_TO_MASTER_THRESHOLD:
        # Small result: gather to master and process the final aggregation, then clone the final result
        # to all devices
        return master_final_aggregate_and_clone(condition, local_aggregate_res, device_list, pool), False
    else:
        # Large result: use exchange then perform final aggregation on each devices, respectively.
        return exchange_final_aggregate(condition, local_aggregate_res, device_list, pool), True


def parallel_global_aggregate(condition: Aggregate_Condition, table_list: [Table], pool: Pool):
    """
    [Parallel global-aggregate entry points] 
    
    This function implements parallel global aggregation by:
    1. Performing local aggregation on each table
    2. Reorganizing results from all devices
    3. Applying final global aggregation to combine local results
    
    Args:
        condition (Aggregate_Condition): The aggregation condition
        table_list (List[Table]): List of input tables
        pool (Pool): Thread pool for parallel execution
        
    Returns:
        List[Table]: List of final aggregated result tables
    """
    # Phase 1: Local aggregation on each table
    local_aggregate_res = pool.starmap(global_aggregate,
                                       [(condition, table, 'parallel-local') for
                                        table in table_list])
    
    # Phase 2: Reorganize results from all devices
    agg_col_num = len(condition.final_aggregate_functions)
    reorganized_list = [[] for _ in range(agg_col_num)]
    for local_agg_list in local_aggregate_res:
        for i, data in enumerate(local_agg_list):
            reorganized_list[i].append(data)
    
    # Phase 3: Final global aggregation
    return final_global_aggregate(reorganized_list, condition)

def __do_local_aggregate(condition: Aggregate_Condition, input_table_list: [Table], pool):
    """
    [Parallel execution mode entry point] Perform local aggregation on multiple tables in parallel.
    
    This is a helper function that applies single-device(local) aggregation to each table (each for a different device)
    in the input list using a thread pool for parallel execution.
    
    Args:
        condition (Aggregate_Condition): The aggregation condition
        input_table_list (List[Table]): List of input tables
        pool (Pool): Thread pool for parallel execution
        
    Returns:
        List[Table]: List of locally aggregated result tables
    """
    local_aggregate_res = pool.starmap(apply_aggregate_single,
                                      [(condition, table) for
                                       table in input_table_list])
    return local_aggregate_res



def gather_and_merge_partitions(device_list, device_partitions):
    """
    Gather and merge table partitions(after repartition and exchange) in each destination devices.
    
    This function reorganizes partitioned tables by device and merges
    partitions belonging to the same device.
    
    Args:
        device_list: List of target devices
        device_partitions: List of partition lists, where each partition list
                          contains partitions for all devices
                          
    Returns:
        List[Table]: List of merged tables, one per device
    """
    # Reorganize partitions by device
    organized_device_partitions = [[] for _ in range(len(device_list))]
    for partitions in device_partitions:
        for i, p in enumerate(partitions):
            organized_device_partitions[i].append(p)

    # Merge partitions for each device
    res_list = [Table.merge_tables(partitions) for partitions in organized_device_partitions]
    return res_list


def exchange_local(table: Table, device_list, drop_buffer_and_tcr_string=True):
    """
    Repartition and exchange local-aggregate result.
    
    This function prepares a table for exchange-based aggregation by
    partitioning it based on the encoded group keys.
    
    Args:
        table (Table): The input table to be partitioned
        device_list: List of target devices
        drop_buffer_and_tcr_string (bool): Whether to drop TCR string data
                                          to save memory
                                          
    Returns:
        List[Table]: List of table partitions, one per device
    """
    if drop_buffer_and_tcr_string:
        '''Note! do not drop the buffer or the result will be incorrect !!'''
        table.drop_tcr_string_()
    return table.partition_table(device_list=device_list, partition_by=["ENCODE"])


def gather_to_master_and_merge(table_list: [Table], drop_buffer_and_tcr_string=True):
    """
    Gather tables to master node and merge them into a single table.
    
    Args:
        table_list (List[Table]): List of tables to be merged
        drop_buffer_and_tcr_string (bool): Whether to drop TCR string data
                                          to save memory
                                          
    Returns:
        Table: The merged table containing all input data
    """
    if drop_buffer_and_tcr_string:
        [table.drop_tcr_string_() for table in table_list]
    return Table.merge_tables(table_list)


def master_final_aggregate_and_clone(condition: Aggregate_Condition, local_aggregate_res: [Table], device_list,
                                     pool: Pool):
    """
    Perform final aggregation on master node and clone results to all devices.
    
    This function implements the master-based final aggregation strategy:
    1. Gather all local results to master node
    2. Perform final aggregation on merged data
    3. Clone the result to all target devices
    
    Args:
        condition (Aggregate_Condition): The aggregation condition
        local_aggregate_res (List[Table]): List of local aggregation results
        device_list: List of target devices
        pool (Pool): Thread pool for parallel execution
        
    Returns:
        List[Table]: List of final result tables, one per device
    """
    # Step 1: Gather all local results to master and merge
    merged_table = gather_to_master_and_merge(local_aggregate_res, drop_buffer_and_tcr_string=True)
    
    # Step 2: Perform final aggregation on merged data
    res = group_aggregate(condition, merged_table, mode='parallel-final')
    
    # Step 3: Clone result to all target devices
    res_list = [res.clone().to_device(device, non_blocking=True) for device in device_list]
    return res_list


def exchange_final_aggregate(condition: Aggregate_Condition, local_aggregate_res: [Table], device_list, pool: Pool):
    """
    Perform final aggregation using exchange-based strategy.
    
    This function implements the exchange-based final aggregation strategy:
    1. Exchange/partition local results based on group keys
    2. Gather and merge partitions by device
    3. Perform final aggregation on each device
    
    This strategy is used when the intermediate result size is large,
    avoiding the bottleneck of gathering everything to a single master node.
    
    Args:
        condition (Aggregate_Condition): The aggregation condition
        local_aggregate_res (List[Table]): List of local aggregation results
        device_list: List of target devices
        pool (Pool): Thread pool for parallel execution
        
    Returns:
        List[Table]: List of final result tables, one per device
    """
    print(f'[EXEC] Exchange aggregate result based on {condition.group_by}')
    
    # Step 1: Exchange/partition local results based on encoded group keys
    exchanged_res = pool.starmap(exchange_local,
                                 [(table, device_list) for
                                  table in local_aggregate_res])
    
    # Step 2: Gather and merge partitions by device
    organized_device_table_list = gather_and_merge_partitions(device_list, exchanged_res)
    
    # Step 3: Perform final aggregation on each device in parallel
    res = pool.starmap(group_aggregate,
                       [(condition, table, 'parallel-final') for
                        table in organized_device_table_list])
    print(f'[EXEC] exchange aggregate result based on {condition.group_by}')
    return res



