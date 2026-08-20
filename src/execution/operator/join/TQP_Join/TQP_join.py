import torch


from src.execution.operator.join.TQP_Join.utils import build_result
from src.execution.operator.join.Join_Condition import Join_Condition


# from parallel.Components.Join.Parallel_Join_Specification import Parallel_Join_Specification

def both_side_unzip(left_hist,right_hist,device):
    # 计算hist_mul (step 3)
    hist_mul = torch.mul(left_hist, right_hist)
    # 获得计算用left和right hist (step 4)
    cum_left_hist = torch.cumsum(left_hist, dim=0)
    cum_right_hist = torch.cumsum(right_hist, dim=0)

    # 计算cumHistMul (step 5)
    cum_hist_mul = torch.cumsum(hist_mul, dim=0)
    offset = torch.arange(cum_hist_mul[-1], device=device)

    out_bucket = torch.bucketize(offset, cum_hist_mul, right=True)

    # gen out_idx (setp 8)
    floor_offset = (cum_hist_mul - hist_mul)[out_bucket]
    offset.sub_(floor_offset)
    right_hist_bucket = right_hist[out_bucket]
    # eliminate 0 divide error
    torch.masked_fill(right_hist_bucket, right_hist_bucket == 0, 1)
    left_inner_idx = cum_left_hist[out_bucket] - left_hist[out_bucket] + torch.div(offset,
                                                                                   right_hist_bucket,
                                                                                   rounding_mode='floor')
    right_inner_idx = cum_right_hist[out_bucket] - right_hist[out_bucket] + torch.remainder(offset,
                                                                                            right_hist_bucket)

    return left_inner_idx,right_inner_idx

def get_hist(left_data,right_data):
    left_max = left_data[-1]
    right_max = right_data[-1]
    minlength = (left_max if left_max > right_max else right_max) + 1
    left_hist = torch.bincount(left_data, minlength=minlength)
    right_hist = torch.bincount(right_data, minlength=minlength)

    return left_hist,right_hist
def post_filter(filter,left_table,right_table,left_filter_names,right_filter_names,left_idx,right_idx):
    mask = None
    for left_name, right_name in zip(left_filter_names,right_filter_names):
        left_data = left_table.get_column_by_id(left_name).data[left_idx]
        right_data = right_table.get_column_by_id(right_name).data[right_idx]
        temp_mask = left_data == right_data
        if mask is None:
            mask = temp_mask
        else:
            mask = torch.logical_and(mask,temp_mask)
    if mask is not None:
        left_idx,right_idx = left_idx[mask],right_idx[mask]
    if filter is not None:
        left_idx,right_idx = filter.apply_filter(left_table, left_idx,right_table, right_idx)
    return left_idx,right_idx

def get_unmatched_idx(idx, length):
    device = idx.device
    unique = torch.unique(idx)
    mask = torch.full(size=(length,), device=device, fill_value=True, dtype=torch.bool)
    mask[unique] = False
    unmatch_idx = torch.arange(length, device=device)[mask]
    return unmatch_idx

def Sort_base_Join(left_table,right_table,join_condition:Join_Condition):
    left_col_names = join_condition.left_col_names
    right_col_names = join_condition.right_col_names
    post_filter_flag = (len(left_col_names) != 1)
    left_filter_names = left_col_names[1:]
    right_filter_names = right_col_names[1:]
    left_data = left_table.get_column_by_id(left_col_names[0]).data
    right_data = right_table.get_column_by_id(right_col_names[0]).data
    left_data, left_idx = torch.sort(left_data)
    right_data, right_idx = torch.sort(right_data)
    left_hist, right_hist = get_hist(left_data, right_data)
    left_out_idx, right_out_idx = both_side_unzip(left_hist, right_hist, left_table.device)
    left_idx = left_idx[left_out_idx]
    right_idx = right_idx[right_out_idx]
    # left_idx,_ = torch.sort(left_idx)
    # right_idx,_ = torch.sort(right_idx)
    left_idx,right_idx = post_filter(join_condition.filter,left_table,right_table,left_filter_names,right_filter_names,left_idx,right_idx)
    if join_condition.left_flag:
        if join_condition.semi_flag:
            if join_condition.anti_flag:
                idx = get_unmatched_idx(left_idx,left_table.length)
            else:
                idx = torch.unique(left_idx)
            join_condition.right_projection = []
            return build_result(join_condition,left_table,idx,right_table,None)
        elif join_condition.outer_flag:
            unmatch_left = get_unmatched_idx(left_idx,left_table.length)
            # from my_debug import collect
            # collect((left_idx,right_idx,unmatch_left))
            res = build_result(join_condition, left_table, left_idx, right_table, right_idx,left_outer_flag=True,null_idx=unmatch_left)
        else:
            # inner join
            res = build_result(join_condition,left_table,left_idx,right_table,right_idx)

    else:
        if join_condition.semi_flag:
            if join_condition.anti_flag:
                idx = get_unmatched_idx(right_idx, right_table.length)
            else:
                idx = torch.unique(right_idx)
            join_condition.left_projection = []
            return build_result(join_condition, left_table, None, right_table, idx)
        elif join_condition.outer_flag:
            unmatch_right = get_unmatched_idx(right_idx,right_table.length)
            res = build_result(join_condition, left_table, left_idx, right_table, right_idx, right_outer_flag=True,
                               null_idx=unmatch_right)
        else:
            res = build_result(join_condition, left_table, left_idx, right_table, right_idx)
    return res

