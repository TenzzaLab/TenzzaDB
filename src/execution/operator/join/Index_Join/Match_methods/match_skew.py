import torch


def match_skew(lookup_res, counts, prefix):
    matched_bucket_id, matched_probe_id = lookup_res
    counts = counts[matched_bucket_id]
    prefix = prefix[matched_bucket_id]
    cum_count = torch.cumsum(counts, dim=0)
    offset = torch.arange(cum_count[-1], dtype=torch.int32, device=counts.device)
    cum_count -= counts
    bucket_id = torch.bucketize(offset, cum_count, right=True) - 1
    offset -= cum_count[bucket_id]
    offset += prefix[bucket_id]
    res_build_id = offset
    res_probe_id = torch.repeat_interleave(matched_probe_id, counts, dim=0)
    return res_build_id,res_probe_id


def extract_build_id_skew(lookup_res, counts, prefix):
    matched_bucket_id, matched_probe_id = lookup_res
    counts = counts[matched_bucket_id]
    prefix = prefix[matched_bucket_id]
    cum_count = torch.cumsum(counts, dim=0)
    offset = torch.arange(cum_count[-1], dtype=torch.int32, device=counts.device)
    cum_count -= counts
    bucket_id = torch.bucketize(offset, cum_count, right=True) - 1
    offset -= cum_count[bucket_id]
    offset += prefix[bucket_id]
    res_build_id = offset
    return res_build_id