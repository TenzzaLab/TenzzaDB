"""
Parallel Query Context for Multi-Device Database Operations

This module implements a parallel query context that executes SQL operators 
across multiple devices/processes. It provides efficient parallel execution of
queries while maintaining distributed tables as well as their partition metadata.

The implementation uses multiprocessing of python to schedule and launch parallel processes 
across multiple devices.
"""

from .Query_Context import DB_Context
from .Context_Template import Context_Template
import multiprocessing as mp
from multiprocessing.dummy import Pool

from src.execution.operator.aggregate import Aggregate_Condition, apply_aggregate_parallel, apply_aggregate_single
from src.execution.operator.filter import Filter_Condition
from src.storage import Table
from ..execution.operator.SQL_Projection import Projection_Condition
from ..execution.operator.join import Join_Condition, parallel_join
from .Table_Meta_Info import Table_Meta_Info

# Set multiprocessing start method to 'spawn' for better compatibility
mp.set_start_method('spawn')

class Parallel_Query_Context(Context_Template):
    """
    Parallel query context for multi-XPU query execution.
    
    This class manages multiple database contexts(DB_Context) each on a different devices,
    providing parallel execution of SQL operators while maintaining
    data consistency and proper partitioning metadata.
    
    Attributes:
        context_metadata (dict): Metadata information for each table
        device_list (list): List of available devices
        master_device (str): Master device for coordination
        context_list (list): List of DB_Context instances for each device
        device_num (int): Number of available devices
        pool: Multiprocessing pool for parallel execution
    """

    def __init__(self, context_metadata: {str: Table_Meta_Info} = None, context_list: [DB_Context] = None,
                 device_list=None, master_device='cuda:0', pool = None):
        """
        Initialize the parallel query context.
        
        Args:
            context_metadata (dict): Metadata information for each table
            context_list (list): List of DB_Context instances for each device
            device_list (list): List of devices associated to each DB_Context
            master_device (str): Master device for coordination
            pool: Multiprocessing pool for parallel execution
        """
        self.context_metadata = context_metadata
        self.device_list = device_list
        self.master_device = master_device
        self.context_list = context_list
        self.device_num = len(device_list)
        if pool is None:
            self.pool = self.create_pool()
        else:
            self.pool = pool

    def apply_projection(self, condition: Projection_Condition):
        """
        Apply projection operation across all devices in parallel.
        
        Args:
            condition (Projection_Condition): Projection condition to apply
            
        Returns:
            Parallel_Query_Context: Current context instance for method chaining
        """
        input_table_name = condition.input_table_name
        output_table_name = condition.output_table_name
        local_aggregate_res = self.pool.starmap(DB_Context.apply_projection,
                                                [(context, condition) for
                                                 context in self.context_list])
        original_meta_info = self.context_metadata[input_table_name]
        if not condition.save_old:
            del self.context_metadata[input_table_name]
        self.context_metadata[output_table_name] = original_meta_info.clone()
        return self

    def clone(self):
        """
        Clone the parallel query context with all data and metadata.
        
        Returns:
            Parallel_Query_Context: New parallel context instance with cloned data
        """
        return Parallel_Query_Context(self.context_metadata.copy(), [context.clone() for context in self.context_list],
                                      device_list=self.device_list, master_device=self.master_device, pool = self.pool)

    def __do_local_join(self, condition: Join_Condition):
        """
        Perform local join operations across all devices.
        
        Args:
            condition (Join_Condition): Join condition to apply
            
        Returns:
            bool: True if successful
        """
        local_aggregate_res = self.pool.starmap(DB_Context.Join,
                                                [(context, condition) for
                                                 context in self.context_list])
        return True

    def repartition_table(self, table_name, target_partition: [str]):
        """
        Repartition a table across devices based on target partition columns.
        
        This method redistributes table data across devices to satisfy the partition
        requirements of subsequent operations if necessary.
        
        Args:
            table_name (str): Name of the table to repartition
            target_partition (list): List of columns to partition by
            
        Returns:
            bool: True if successful
        """
        table_name = table_name.upper()
        original_partition = self.context_metadata[table_name]
        if self.__is_satisfying_partition(original_partition, target_partition):
            return True
        exchanged_res = self.pool.starmap(Table.partition_table,
                                          [(context.get_table_by_name(table_name), self.device_list, target_partition)
                                           for
                                           context in self.context_list])
        organized_device_table_list = self.__gather_and_merge_partitions(exchanged_res)
        [context.update_table(table_name, table) for context, table in zip(self.context_list, organized_device_table_list)]
        self.context_metadata[table_name] = Table_Meta_Info(split=True, partition_on=target_partition)
        return True

    def __gather_and_merge_partitions(self, device_partitions):
        """
        Gather and merge table partitions from different devices into a whole table instance.
        
        Args:
            device_partitions: List of partitions from each device
            
        Returns:
            list: List of merged tables for each device
        """
        organized_device_partitions = [[] for _ in device_partitions]
        for partitions in device_partitions:
            for i, p in enumerate(partitions):
                organized_device_partitions[i].append(p)

        res_list = [Table.merge_tables(partitions) for partitions in organized_device_partitions]
        return res_list

    def __partition_and_save_corresponding_partition(self, table_name, target_partition: [str]):
        """
        Partition table and save corresponding partitions to each device.
        
        This method partitions a table locallyand save only one corresponding
        partition and discard other partitions. 
        (used in parallel broadacast semi/outer join)
        
        Args:
            table_name (str): Name of the table to partition
            target_partition (list): List of columns to partition by
            
        Returns:
            bool: True if successful
        """
        table_name = table_name.upper()
        original_partition = self.context_metadata[table_name]
        if self.__is_satisfying_partition(original_partition, target_partition):
            return True
        partition_num = len(self.device_list)
        new_res = self.pool.starmap(Table.partition_and_save_corresponding_partition,
                                    [(context.get_table_by_name(table_name), partition_num, i, target_partition)
                                     for
                                     i, context in enumerate(self.context_list)])
        [context.update_table(table) for context, table in zip(self.context_list, new_res)]
        self.context_metadata[table_name] = Table_Meta_Info(split=True, partition_on=target_partition)
        return True

    def Join(self, join_condition: Join_Condition):
        """
        Perform parallel join operation between two tables.
        
        This method automatically determines the optimal join strategy based on
        table partitioning, do repartitioning if necessary and executes the join across multiple devices.
        
        Args:
            join_condition (Join_Condition): Join condition specifying the operation
            
        Returns:
            Parallel_Query_Context: Current context instance for method chaining
        """
        left_table_name = join_condition.left_table_name
        left_meta_info = self.context_metadata[left_table_name]
        right_table_name = join_condition.right_table_name
        right_meta_info = self.context_metadata[right_table_name]
        partition_left, partition_right, join_plan, res_partition_on = (
            join_condition.get_parallel_join_plan(left_meta_info, right_meta_info))
        res_meta_info = Table_Meta_Info(split=res_partition_on is not None, partition_on=res_partition_on)
        
        # Repartition left table if necessary
        if partition_left is not None:
            if partition_left == 'repartition':
                print(f'[EXEC] repartition table {left_table_name} on {join_condition.left_col_names}')
                self.repartition_table(left_table_name, join_condition.left_col_names)
            elif partition_left == 'split_and_save':
                print(f'[EXEC] split table {left_table_name} on '
                      f'{join_condition.left_col_names} and save corresponding partition')
                self.__partition_and_save_corresponding_partition(left_table_name, join_condition.left_col_names)
                
        # Repartition right table if necessary
        if partition_right is not None:
            if partition_right == 'repartition':
                print(f'[EXEC] repartition table {right_table_name} on {join_condition.right_col_names}')
                self.repartition_table(right_table_name, join_condition.right_col_names)
            elif partition_right == 'split_and_save':
                print(f'[EXEC] split table {right_table_name} on '
                      f'{join_condition.right_col_names} and save corresponding partition')
                self.__partition_and_save_corresponding_partition(right_table_name, join_condition.right_col_names)
                
        # Execute parallel join
        left_table_list = self.get_table_list_by_name(left_table_name)
        right_table_list = self.get_table_list_by_name(right_table_name)
        res_table_list = parallel_join(join_plan, left_table_list, right_table_list, self.master_device,
                                       self.device_list, join_condition, self.pool)
        
        # Clean up input tables if not saved
        if not join_condition.save_left:
            self.drop_table_from_contexts_by_name(join_condition.left_table_name)
            del self.context_metadata[left_table_name]
        if not join_condition.save_right:
            self.drop_table_from_contexts_by_name(join_condition.right_table_name)
            del self.context_metadata[right_table_name]
            
        # Update context with join results
        self.update_table_to_contexts(join_condition.res_table_name, res_table_list)
        self.context_metadata[join_condition.res_table_name] = res_meta_info
        return self

    def order_by(self, table_name, order_by):
        """
        Sort a table by specified columns across all devices.
        
        For split tables, this method merges partitions from all devices,
             sorts the result and outputs the result.
        For non-split tables, it sorts locally on the first device and outputs the result.
        
        Args:
            table_name (str): Name of the table to sort
            order_by: Column(s) to sort by and sort direction
            
        Returns:
            Table: Sorted table
        """
        table_name = table_name.upper()
        table_meta_info = self.context_metadata[table_name]
        if not table_meta_info.split:
            return self.context_list[0].get_table_by_name(table_name).order_by(order_by=order_by)
        else:
            table_list = self.get_table_list_by_name(table_name)
            table_list = [table.drop_tcr_string_().to_device(self.master_device) for table in table_list]
            merged_table = Table.merge_tables(table_list)
            return merged_table.order_by(order_by)

    def create_pool(self):
        """
        Create a multiprocessing pool for parallel execution.
        
        Returns:
            Pool: Multiprocessing pool instance
        """
        pool = Pool(self.device_num)
        print('[INFO] multiprocessing pool created')
        return pool

    def get_table_list_by_name(self, name):
        """
        Get table instances from all devices by name.
        
        Args:
            name (str): Name of the table
            
        Returns:
            list: List of table instances from all devices
        """
        return [context.get_table_by_name(name) for context in self.context_list]

    def apply_filter(self, filter_condition: Filter_Condition):
        """
        Apply filter operation across all devices in parallel.
        
        Args:
            filter_condition (Filter_Condition): Filter condition to apply
            
        Returns:
            Parallel_Query_Context: Current context instance for method chaining
        """
        input_table_name = filter_condition.input_table_name
        _ = self.pool.starmap(DB_Context.apply_filter,
                              [(device_context, filter_condition) for
                               device_context in self.context_list])
        table_meta_info = self.context_metadata[input_table_name]
        if not filter_condition.save_old:
            del self.context_metadata[input_table_name]
        self.context_metadata[filter_condition.output_table_name] = table_meta_info
        return self

    def drop_table_from_contexts_by_name(self, name):
        """
        Drop a table from all device contexts.
        
        Args:
            name (str): Name of the table to drop
        """
        [context.drop_table_by_name(name=name) for context in self.context_list]

    def update_table_to_contexts(self, name, table_list: [Table]):
        """
        Update table data across all device contexts.
        
        Args:
            name (str): Name of the table
            table_list (list): List of table instances for each device
        """
        [context.update_table(name, table) for context, table in zip(self.context_list, table_list)]



    def __is_satisfying_partition(self, meta_info: Table_Meta_Info, target_partition: [str]):
        """
        Check if current table partitioning satisfies the target partition requirements.
        
        Args:
            meta_info (Table_Meta_Info): Current table metadata
            target_partition (list): Target partition columns
            
        Returns:
            bool: True if current partitioning is sufficient
        """
        if not meta_info.split :
            # Do local aggregation for broadcast tables
            return True
        current_partition = meta_info.partition_on
        if (len(current_partition) == len(target_partition)
                and all([(col in current_partition) for col in target_partition])):
            return True
        else:
            return False

    def get_table_by_name(self, name: str):
        """
        Get a table by name.
        
        For split tables, this method merges all partitions from different devices.
        For non-split tables, it returns the table from the first device.
        
        Args:
            name (str): Name of the table
            
        Returns:
            Table: The requested table
        """
        name = name.upper()
        if not self.context_metadata[name].split:
            return self.context_list[0].get_table_by_name(name)
        else:
            table_list = [context.get_table_by_name(name).to_device(self.master_device) for context in self.context_list]
            return Table.merge_tables(table_list)

    def aggregate(self, condition: Aggregate_Condition):
        """
        Perform parallel aggregation operation on a specified table.
        
        This method automatically determines the optimal aggregation strategy
        and executes the aggregation across multiple devices.

        Args:
            condition (Aggregate_Condition): Aggregation condition object

        Returns:
            Parallel_Query_Context: Current context instance for method chaining
        """
        input_table_name = condition.input_table_name
        output_table_name = condition.res_table_name
        source_meta_info = self.context_metadata[input_table_name]
         # TODO avoid sort for aggregations where the original table is already sorted according to `condition.group_by
        
        # Determine parallel aggregation strategy
        mode = condition.get_parallel_aggregate_plan(source_meta_info)

        # repartition if necessary
        if mode == Aggregate_Condition.parallel_agg_modes.repartition_and_local:
            self.repartition_table(input_table_name, condition.group_by)
            
        # Execute parallel aggregation
        input_table_list = self.get_table_list_by_name(input_table_name)
        result_tables, partition_flag = apply_aggregate_parallel(mode,condition, source_meta_info, input_table_list,
                                                                 device_list=self.device_list, pool=self.pool)
        
        # Update metadata based on result partitioning
        if partition_flag:
            res_meta_info = Table_Meta_Info(split=True, partition_on=condition.group_by)
        else:
            res_meta_info = Table_Meta_Info(split=False, partition_on=None)
            
        # Clean up input table if not saved
        if not condition.save_old:
            self.drop_table_from_contexts_by_name(input_table_name)
            del self.context_metadata[input_table_name]
            
        # Update context with aggregation results
        self.context_metadata[output_table_name] = res_meta_info
        self.update_table_to_contexts(output_table_name, result_tables)
        return self


def to_parallel_context(context: DB_Context, device_list, master_device='cuda:0'):
    """
    Convert a single-device context to a parallel context.
    
    This function automatically partitions large tables across multiple devices
    and replicates smaller tables to all devices for optimal parallel execution.
    
    Args:
        context (DB_Context): Single-device context to convert
        device_list (list): List of available devices
        master_device (str): Master device for coordination
        
    Returns:
        Parallel_Query_Context: New parallel context instance
    """
    rank_num = len(device_list)
    from test_workloads.TPCH.tpch_config import partition_threshold, default_partition
    device_tables = [[] for _ in range(rank_num)]
    meta_info_dict = {}
    
    for table_name, table in context.dict.items():
        if table.length > partition_threshold:
            # Partition large tables across devices
            partition_on = [default_partition[table_name]]
            parallel_metadata = Table_Meta_Info(split=True, partition_on=partition_on)
            table.materialize_char_columns_()
            partition_res = table.partition_table(device_list=device_list, partition_by=partition_on,
                                                  non_blocking=False)
            
            # Add partitions to the tables of corresponding devices
            for rank_id, partition in enumerate(partition_res):
                device_tables[rank_id].append(partition)
        else:
            # Replicate small tables to all devices
            parallel_metadata = Table_Meta_Info(split=False, partition_on=None)
            for device_id, device in enumerate(device_list):
                if device == table.device:
                    new_table = table.clone()
                else:
                    new_table = table.to_device(device)
                device_tables[device_id].append(new_table)

        meta_info_dict[table_name] = parallel_metadata
        
    # Create device contexts
    device_context_list = []
    table_names = context.dict.keys()
    for i, device in enumerate(device_list):
        new_table_dict = {}
        for table_name, table in zip(context.dict.keys(), device_tables[i]):
            new_table_dict[table_name] = table
        device_context = DB_Context(device=device, parallel=True,
                                    table_list=device_tables[i], table_names=table_names)
        device_context_list.append(device_context)
        
    return Parallel_Query_Context(context_metadata=meta_info_dict,
                                  context_list=device_context_list, device_list=device_list,
                                  master_device=master_device)
