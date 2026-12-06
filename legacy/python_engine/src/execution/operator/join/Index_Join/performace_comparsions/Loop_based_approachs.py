import torch


def naive_loop(result,source,index_tensor,length_tensor):
    res_start = 0
    for index,length in zip(index_tensor,length_tensor):
        result[res_start:res_start+length] = source[index, index+length]
        res_start += length
    return result

def tensor_based_loop(source, counts, prefix, l_max):
    n = torch.sum(counts)
    index = torch.arange(prefix.numel(), dtype=prefix.dtype, device=counts.device)
    res = torch.zeros(n, dtype=source.dtype, device=source.device)
    i = torch.zeros_like(counts)
    for _ in range(l_max):
        res[index] = source[prefix]
        index = index + 1
        prefix = prefix + 1
        i = i + 1
        # termination check
        valid_mask = i != counts
        idx = torch.arange(index.shape[0], device='cuda')[valid_mask]
        index = index[idx]
        counts = counts[idx]
        prefix = prefix[idx]
        i = i[idx]
    return res


