"""
Table Data Structure

This module implements the main Table class for storing and managing tabular data
in the TQEx system. It provides comprehensive functionality for table operations
including projection, filtering, joining, aggregation, and data manipulation.

The Table class serves as the primary data structure for representing database
tables with columnar storage optimized for both CPU and GPU execution.
"""

import time

import pandas.core.indexes.base

import config
# from viztracer import VizTracer

# import Components.Table
from src.storage.column import Column, DataType, CharColumn, new_column_like
from src.storage.tensor_string import TensorString
import numpy as np

import torch
import pandas as pd

# Overflow bound for integer operations
overflow_bound = 2 ** 63 - 1


class Table:
    """
    Main table data structure
    
    This class represents a database table with columnar storage, providing
    comprehensive functionality for data manipulation, querying, and analysis.
    It supports various operations including projection, filtering, joining,
    aggregation, and data transformation.
    
    Attributes:
        column_names (list): List of column names
        columns (list): List of Column objects
        device (str): Device where the table is stored
        name_dict (dict): Dictionary mapping column names to Column objects
        length (int): Number of rows in the table
    """

    def __init__(self, column_names, columns: [Column], length=None, device=None):
        """
        Initialize a table with columns.
        
        Args:
            column_names (list): List of column names
            columns (list): List of Column objects
            length (int): Number of rows (auto-detected if None)
            device (str): Device for storage (auto-detected if None)
        """
        if device is None:
            device = columns[0].device
        new_columns = {}
        for column_name, column in zip(column_names, columns):
            new_columns[column_name.upper()] = column
        self.column_names = column_names
        self.device = device
        self.columns = columns
        self.name_dict = new_columns
        self.length = columns[0].get_length() if length is None else length

    def memory_occupation(self):
        """
        Calculate total memory occupation of the table.
        
        Returns:
            int: Total memory occupation in bytes
        """
        return sum(column.get_memory_occupation() for column in self.columns)

    def get_Dataframe(self):
        """
        Convert table to pandas DataFrame for display.
        
        This method converts the table data to a pandas DataFrame format,
        which is useful for displaying results in a human-readable format.
        
        Returns:
            pd.DataFrame: Pandas DataFrame representation of the table
        """
        # pd.options.display.max_columns = None
        # pd.options.display.max_rows = None
        res_data_table = {}
        for column_name, column in self.name_dict.items():
            if isinstance(column, CharColumn):
                data = column.get_result_cpu_strings()
            else:
                data = column.data
                if column.device != 'cpu':
                    data = data.cpu()
                data = data.numpy()
                if self.length == 1:
                    data = [data.item()]
                if column.dtype == DataType.character:
                    # CHAR(1) columns are stored as ASCII codes; materialize them
                    # back to characters (e.g. HitColor '5' instead of 53).
                    data = [chr(int(v)) for v in data]
                elif column.dtype == DataType.date:
                    # DATE columns use a compact YYYYMMDD integer internally.
                    # Restore SQL date semantics at the materialization boundary.
                    data = pd.to_datetime(
                        pd.Series(data, dtype="string"),
                        format="%Y%m%d",
                    )
                elif column.dtype == DataType.timestamp:
                    # DATE_TRUNC('minute', ...) uses YYYYMMDDHHMM integer
                    # buckets internally and restores timestamp semantics here.
                    data = pd.to_datetime(
                        pd.Series(data, dtype="string"),
                        format="%Y%m%d%H%M",
                    )
                # print(data)
            res_data_table[column_name] = data

        return pd.DataFrame(res_data_table)

    def check_overflow(self, cols: list[Column]):
        """
        Check if the result of operations on columns would cause overflow.
        
        Args:
            cols (list): List of Column objects to check
            
        Returns:
            bool: True if overflow would occur
        """
        if not isinstance(cols[0], Column):
            cols = [self.name_dict[col_name] for col_name in cols]
        upper_bound = 1
        for col in cols:
            if col.raw_min_max is None:
                min_val, max_val = torch.aminmax(col.get_data())
                col.raw_min_max = (min_val.item(), max_val.item())
            min_val, max_val = col.raw_min_max
            current_upper_bound = max_val - min_val if min_val < 0 else max_val
            upper_bound = upper_bound * (current_upper_bound + 1)
        return upper_bound > overflow_bound

    @staticmethod
    def merge_tables(table_list):
        """
        Merge multiple tables into a single table.
        
        Args:
            table_list (list): List of Table objects to merge
            
        Returns:
            Table: Merged table containing all data
        """
        if len(table_list) == 1:
            return table_list[0]
        column_names = table_list[0].column_names
        device = table_list[0].device
        col_num = len(column_names)
        merge_col_list = [[] for i in range(col_num)]
        # Reorganize columns in each table
        for table in table_list:
            for col_id, col in enumerate(table.columns):
                merge_col_list[col_id].append(col)
        res_cols = []
        for col_list in merge_col_list:
            demo_col = col_list[0]
            if isinstance(demo_col, CharColumn):
                merged_col = CharColumn.merge(col_list)
            else:
                merged_col = Column.merge(col_list)
            res_cols.append(merged_col)
        return Table(column_names=column_names, columns=res_cols, device=device)

    def projection(self, projection):
        """
        Create a new table with only specified columns.
        
        Args:
            projection (list): List of column names to include
            
        Returns:
            Table: New table with projected columns
        """
        new_cols = []
        for col_name in projection:
            new_cols.append(self.get_column_by_id(col_name))
        return Table(column_names=projection, columns=new_cols, device=self.device)

    def split(self, split: list):
        """
        Split the table into multiple fragments based on split sizes.
        
        Args:
            split (list[int]): List of sizes for each fragment
            
        Returns:
            list[Table]: List of Table fragments
        """
        fragment_num = len(split)
        # Generate a receiver for each result table
        split_table_cols = [[] for i in range(fragment_num)]
        # Split each column and assign result tables each with one fragment
        for column in self.columns:
            split_cols = column.split(split)
            for child_table_id, split_col in enumerate(split_cols):
                split_table_cols[child_table_id].append(split_col)
        res = [Table(column_names=self.column_names, columns=columns, device=self.device) for columns in
               split_table_cols]
        return res


    def reorder(self, order):
        new_columns = []
        for column, name in zip(self.columns, self.column_names):
            new_columns.append(column.reorder(order))
        return Table(self.column_names, new_columns, self.length, self.device)


    #目前只在group by的时候使用

    # 正常情况下，输入应该全部为column类型，或者是column的name（字符串）
    # 而且数据类型应该都是统一的， 比如都为column类型或者都为string类型
    def multi_column_encoding(self, cols, descend_flags=None):

        # 如果发现第一个element是string，那就统一取出大家的column对象。
        if not isinstance(cols[0], Column):
            cols = [self.name_dict[col_name] for col_name in cols]
        #保证全员都是column类型，进行其他计算
        if descend_flags is None:
            descend_flags = [False] * len(cols)
        codes = None
        upper_bound = 0
        for col, descend_flag in zip(cols, descend_flags):
            min_max = col.raw_min_max
            tensor = col.get_data()
            if not tensor.is_floating_point() and tensor.dtype != torch.int64:
                # Offset and mixed-radix arithmetic must not wrap in the
                # source column's narrow integer dtype (notably signed int32).
                tensor = tensor.to(torch.int64)
            # start = time.time()
            if min_max is None:
                tensor_min, tensor_max = torch.aminmax(tensor)
                min_val, max_val = tensor_min.item(), tensor_max.item()
            else:
                min_val, max_val = min_max
                if isinstance(min_val, torch.Tensor):
                    min_val = min_val.item()
                if isinstance(max_val, torch.Tensor):
                    max_val = max_val.item()
            if min_val < 0:
                tensor = tensor - min_val
                current_lower_bound = 0
                current_upper_bound = max_val - min_val
            else:
                tensor = tensor
                current_lower_bound = min_val
                current_upper_bound = max_val
            if descend_flag:
                tensor = current_upper_bound - tensor
                current_upper_bound = current_upper_bound - current_lower_bound
            if codes is None:
                codes = tensor
                upper_bound = current_upper_bound
            else:
                upper_bound = upper_bound * (current_upper_bound + 1) + current_upper_bound
                if upper_bound > overflow_bound:
                    raise OverflowError('overflow in multicolumn encode')
                codes = codes * (current_upper_bound + 1) + tensor
        # end = time.time()
        # print("multi column encoding:", end - start)
        # # if counts is None and count:
        #     print('error')
        return codes, upper_bound

    def argsort(self, columns, descend_flags, mode = 'encode'):
        if mode == 'radix':
            sorted_idx = self.radix_sort(columns,descend_flags)
        else:
            try:
                codes, max_code = self.multi_column_encoding(columns, descend_flags=descend_flags)
                sorted_idx = torch.argsort(codes)
            except OverflowError:
                sorted_idx = self.radix_sort(columns, descend_flags)
        return sorted_idx

    def apply_index(self, index, proj:list = None):
        length = index.shape[0]
        columns = []
        if proj is None:
            column_names = self.column_names
            for column in self.columns:
                columns.append(column.apply_index(index))
        else:
            column_names = proj
            for col_name in proj:
                columns.append(self.get_column_by_id(col_name).apply_index(index))
        return Table(column_names, columns, length=length, device=self.device)

    def apply_mask(self, mask, proj:list = None, alias = None):
        columns = []
        if proj is None:
            column_names = self.column_names
            for column in self.columns:
                columns.append(column.apply_mask(mask))
        else:
            column_names = proj
            for col_name in proj:
                columns.append(self.get_column_by_id(col_name).apply_mask(mask))
        length = columns[0].get_length()
        res_column_names = alias if alias is not None else column_names

        return Table(res_column_names, columns, length=length, device=self.device)

    def append_null(self, mask):
        pass

    def order_by(self, order_by:list[(str,bool)]):
        columns = [expression[0].upper() for expression in order_by]
        descend_flags = [expression[1] for expression in order_by]
        sorted_idx = self.argsort(columns, descend_flags=descend_flags)
        res = self.reorder(sorted_idx)
        return res

    def get_column_by_id(self, column_id) -> Column:
        """
        Get a column by its name.
        
        Args:
            column_id (str): Column name
            
        Returns:
            Column: Column object
        """
        return self.name_dict[column_id.upper()]

    def append_columns_from_another_table(self, another: 'Table'):
        """
        Append each column from another table to the corresponding column in this table.
        
        Args:
            another (Table): Table to append columns from
            
        Raises:
            Exception: If table lengths do not match
        """
        if another.length != self.length:
            raise Exception('Table lengths do not match')
        self.column_names += another.column_names
        self.columns += another.columns
        for column_name, column in another.name_dict.items():
            self.name_dict[column_name] = column

    def top_n(self, top):
        top = max(0, min(int(top), self.length))
        index = torch.arange(top, dtype=torch.long, device=self.device)
        return self.apply_index(index)

    def clone(self):
        columns = [column.clone() for column in self.columns]
        return Table(self.column_names, columns, self.length, device=self.device)

    @staticmethod
    def calculate_case(then_res, else_res, mask):
        then_char_flag = isinstance(then_res, CharColumn)
        else_char_flag = isinstance(else_res, CharColumn)
        if then_char_flag or else_char_flag:
            if then_char_flag and isinstance(else_res, str):
                return then_res.case_when_string_constant(mask, else_res, use_column_when_mask=True)
            if else_char_flag and isinstance(then_res, str):
                return else_res.case_when_string_constant(mask, then_res, use_column_when_mask=False)
            raise NotImplementedError("String CASE supports one CharColumn branch and one constant string branch")

        if not else_char_flag and not then_char_flag:
            if isinstance(then_res, Column):
                then_res = then_res.data
            if isinstance(else_res, Column):
                else_res = else_res.data
            res = torch.where(mask, then_res, else_res)
            # print(res)
            # print(mask)
            return Column(res,
                          dtype=DataType.float if res.dtype == torch.float32 or res.dtype == torch.float64 else DataType.int,
                          device=mask.device)

    def drop_tcr_string_(self):
        for column in self.columns:
            if isinstance(column, CharColumn):
                column.tcr_string = None
        return self

    def to_device(self, device, non_blocking=False):
        # print(f'from {self.device} to {device} ')
        if self.device == device:
            return self
        else:
            new_cols = []
            for col in self.columns:
                new_cols.append(col.to_device(device, non_blocking=non_blocking))
            return Table(self.column_names, new_cols, length=self.length, device=device)


    def radix_sort(self, cols:list[Column], descend_flags:list[bool]):
        if isinstance(cols[0],str):
            cols = [self.get_column_by_id(name) for name in cols]
        if descend_flags is None:
            descend_flags = [False] * len(cols)
        if len(cols) == 1:
            return torch.argsort(cols[0].get_data(), descending=descend_flags[0])
        else:
            sorted_idx = None
            cols.reverse()
            descend_flags.reverse()
            for col,descend in zip(cols,descend_flags):
                if isinstance(col, CharColumn):
                    data = col.encode
                else: data = col.data
                if sorted_idx is not None:
                    data = data[sorted_idx]
                temp_sorted_idx = torch.argsort(data, stable=True, descending=descend)
                if sorted_idx is None:
                    sorted_idx = temp_sorted_idx
                else:
                    sorted_idx = sorted_idx[temp_sorted_idx]
            return sorted_idx

    def radix_sort_group_by_encode(self, cols:list[Column], descend_flags:list[bool]):
        print('[INFO] radix_sort_group_by_encode')
        if isinstance(cols[0],str):
            cols = [self.get_column_by_id(name) for name in cols]
        if descend_flags is None:
            descend_flags = [False] * len(cols)
        sorted_idx,group_id = None, None
        # start radix sort and unique
        cols.reverse()
        descend_flags.reverse()
        group_nums = None
        for col, descend in zip(cols, descend_flags):
            if isinstance(col, CharColumn):
                data = col.encode
            else:
                data = col.data
            if sorted_idx is not None:
                data = data[sorted_idx]
            sorted_data, temp_sorted_idx = torch.sort(data, stable=True, descending=descend)
            groups, new_group_id = torch.unique_consecutive(sorted_data, return_inverse=True)
            new_group_nums = groups.numel()
            if sorted_idx is None:
                sorted_idx = temp_sorted_idx
                group_id = new_group_id
                group_nums = new_group_nums
            else:
                group_id = group_id[temp_sorted_idx]
                if group_nums * new_group_nums > overflow_bound:
                    # raise Exception('Group numbers exceed overflow bound')
                    mask1 = torch.roll(group_id, 1) != group_id
                    mask2 = torch.roll(new_group_id, 1) != new_group_id
                    # print(mask1,mask2)
                    mask3 = torch.logical_or(mask1 , mask2)
                    group_nums = mask3.sum()
                    group_id = torch.cumsum(mask3, dim=0, dtype=torch.long)
                    # compact = True
                else:
                    group_id = new_group_id * group_nums + group_id
                    group_nums = group_nums * new_group_nums
                    # compact = False
                sorted_idx = sorted_idx[temp_sorted_idx]

        groups, group_id, counts = torch.unique_consecutive(group_id, return_inverse=True, return_counts = True)
        group_nums = groups.numel()
        return group_id, group_nums, sorted_idx, counts
    def partition_and_save_corresponding_partition(self,partition_num, device_id, partition_by:[str],  additional_hash_key = 3):
        repartition_on, _ = self.multi_column_encoding(partition_by)
        hash_key = partition_num * additional_hash_key
        '''ensure each bucket( rows sharing the same hash value) will not be seperated in multiple partitions'''
        hash_value = torch.remainder(repartition_on, hash_key)
        sorted_hash_key, sorted_idx = torch.sort(hash_value)
        count = torch.bucketize(torch.arange(start=additional_hash_key - 1, end=hash_key, step=additional_hash_key,
                                             device=repartition_on.device), boundaries=sorted_hash_key,
                                right=True)
        count[1:] -= count.clone()[:-1]
        '''reorder the table and split into multiple continuous partitions'''
        table = self.reorder(sorted_idx)
        table_list = table.split(count)
        '''transfer each partition to corresponding device(GPU)'''

        return table_list[device_id]

    def partition_table(self,device_list, partition_by:[str],  additional_hash_key = 3,
                          non_blocking=True):
        repartition_on, _ = self.multi_column_encoding(partition_by)
        partition_num = len(device_list)
        hash_key = partition_num * additional_hash_key
        '''ensure each bucket( rows sharing the same hash value) will not be seperated in multiple partitions'''
        hash_value = torch.remainder(repartition_on, hash_key)
        sorted_hash_key, sorted_idx = torch.sort(hash_value)
        count = torch.bucketize(torch.arange(start=additional_hash_key - 1, end=hash_key, step=additional_hash_key,
                                             device=repartition_on.device), boundaries=sorted_hash_key,
                                right=True)
        count[1:] -= count.clone()[:-1]
        '''reorder the table and split into multiple continuous partitions'''
        table = self.reorder(sorted_idx)
        table_list = table.split(count.tolist())
        '''transfer each partition to corresponding device(GPU)'''
        for dest_device, table in zip(device_list, table_list):
            table.to_device(dest_device, non_blocking=non_blocking)
        return table_list

    def materialize_char_columns_(self):
        for i,column_name in enumerate(self.column_names):
            column = self.columns[i]
            if isinstance(column, CharColumn):
                materialized_column = column.materialize()
                self.columns[i] = materialized_column
                self.name_dict[column_name] = materialized_column
        return self

    def drop_buffer_and_tcr_string_(self):
        for i,column_name in enumerate(self.column_names):
            column = self.columns[i]
            if isinstance(column, CharColumn):
                column.drop_buffer_and_tcr_string_()
        return self
    # def convert_to_TQP(self):
    #     for column, column_name in zip(self.columns, self.column_names):
    #         if column is not None and isinstance(column, CharColumn):
    #             print(f'converting to TQP:{column_name}')
    #             column.convert_to_TQP()
