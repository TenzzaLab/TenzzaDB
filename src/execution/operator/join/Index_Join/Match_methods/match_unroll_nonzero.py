import torch


@torch.compile()
def switch_prefix(valid_idx, probe_idx, l_max, prefix):
    bucket_id = torch.div(valid_idx, l_max, rounding_mode='trunc')
    match_build_id = valid_idx - bucket_id * l_max + prefix[bucket_id]
    match_probe_id = probe_idx[bucket_id]
    return match_build_id, match_probe_id


def match_unroll_nonzero(lookup_res, counts, prefix):
    matched_bucket_id, matched_probe_id = lookup_res
    counts = counts[matched_bucket_id]
    prefix = prefix[matched_bucket_id]
    l_max = torch.max(counts)
    increment = torch.arange(l_max, dtype=prefix.dtype, device=counts.device)
    mask =  increment.view(1, -1) < counts.view(-1, 1)
    valid_idx = mask.view(-1).nonzero()
    return switch_prefix(valid_idx, matched_probe_id, l_max, prefix)

@torch.compile()
def switch_prefix_for_extract(valid_idx, l_max, prefix):
    bucket_id = torch.div(valid_idx, l_max, rounding_mode='trunc')
    res1 = valid_idx - bucket_id * l_max + prefix[bucket_id]
    return res1

def extract_build_id_unroll_nonzero(lookup_res, counts, prefix):
    matched_bucket_id, matched_probe_id = lookup_res
    counts = counts[matched_bucket_id]
    prefix = prefix[matched_bucket_id]
    l_max = torch.max(counts)
    increment = torch.arange(l_max, dtype=prefix.dtype, device=counts.device)
    mask = counts.view(-1, 1) == increment.view(1, -1)
    valid_idx = mask.view(-1).nonzero().view(-1)
    return switch_prefix_for_extract(valid_idx, l_max, prefix)