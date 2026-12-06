import torch
def match_unroll(lookup_res, counts, prefix):
    matched_bucket_id, matched_probe_id = lookup_res
    counts = counts[matched_bucket_id]
    prefix = prefix[matched_bucket_id]
    l_max = torch.max(counts)
    increment = torch.arange(l_max, dtype=prefix.dtype, device=counts.device)
    index_matrix = prefix.view(-1, 1) + increment
    mask = increment.view(1, -1) < counts.view(-1, 1)
    res_build_id = torch.masked_select(index_matrix.view(-1), mask.view(-1))
    '''nonzero'''
    # bucket_id = torch.div(mask.view(-1).nonzero(), l_max, rounding_mode='trunc')
    # res_probe_id = matched_probe_id[bucket_id]
    '''basic approach'''
    res_probe_id = torch.repeat_interleave(matched_probe_id, counts, dim=0)
    return res_build_id, res_probe_id


def extract_build_id_unroll(matched_bucket_id, counts, prefix):
    counts = counts[matched_bucket_id]
    prefix = prefix[matched_bucket_id]
    l_max = torch.max(counts)
    increment = torch.arange(l_max, dtype=prefix.dtype, device=counts.device)
    index_matrix = prefix.view(-1, 1) + increment
    mask = counts.view(-1, 1) == increment.view(1, -1)
    res_build_id = torch.masked_select(index_matrix.view(-1), mask.view(-1))
    return res_build_id