"""Native tensor small-group prototype; timings are not SQL acceptance samples."""
import argparse
import json
import statistics
import time

import torch


def small_grouped_window(keys, key_valid, values, value_valid, selection, kinds, limit):
    """Exact pairwise grouping over a bounded row tile; no data-dependent host work.

    kinds: 1=COUNT(*), 2=COUNT(DISTINCT), 3=MIN, 4=MAX.
    Orders by COUNT(*) descending, then key lexicographic order, NULLS LAST.
    The last output column identifies real groups versus padded window rows.
    """
    rows, key_count = keys.shape
    if (not 1 <= rows <= 512 or not 1 <= key_count <= 8 or not 1 <= len(kinds) <= 8
            or limit < 0 or limit > 512 or any(kind not in (1, 2, 3, 4) for kind in kinds)):
        raise ValueError('small grouped window is outside its bounded contract')
    if (keys.dtype != torch.int64 or values.dtype != torch.int64
            or key_valid.shape != keys.shape or values.shape != value_valid.shape
            or values.shape != (rows, len(kinds)) or selection.shape != (rows,)
            or any(mask.dtype != torch.bool for mask in (key_valid, value_valid, selection))):
        raise ValueError('small grouped window tensor layout is invalid')
    positions = torch.arange(rows, device=keys.device)
    prior = positions[None, :] < positions[:, None]
    same = torch.ones((rows, rows), dtype=torch.bool, device=keys.device)
    less = torch.zeros_like(same)
    for key in range(key_count):
        left, right = keys[:, key, None], keys[None, :, key]
        lv, rv = key_valid[:, key, None], key_valid[None, :, key]
        component_equal = (lv == rv) & (~lv | (left == right))
        component_less = (lv & ~rv) | (lv & rv & (left < right))
        less = less | (same & component_less)
        same = same & component_equal
    members = same & selection[None, :]
    representatives = selection & ~(members & prior).any(dim=1)
    lex_rank = (less & representatives[:, None]).sum(dim=0)
    counts = members.sum(dim=1)
    aggregate_values, aggregate_valid = [], []
    for index, kind in enumerate(kinds):
        value = values[:, index]
        valid = value_valid[:, index]
        present = members & valid[None, :]
        if kind == 1:
            result = counts
            result_valid = torch.ones_like(selection)
        elif kind == 2:
            equal_value = value[:, None] == value[None, :]
            first = selection & valid & ~(present & equal_value & prior).any(dim=1)
            result = (same & first[None, :]).sum(dim=1)
            result_valid = torch.ones_like(selection)
        else:
            minimum = kind == 3
            sentinel = torch.iinfo(torch.int64).max if minimum else torch.iinfo(torch.int64).min
            candidates = torch.where(present, value[None, :], sentinel)
            result = candidates.amin(dim=1) if minimum else candidates.amax(dim=1)
            result_valid = present.any(dim=1)
            result = torch.where(result_valid, result, 0)
        aggregate_values.append(result)
        aggregate_valid.append(result_valid)
    scores = counts * (rows + 1) + (rows - lex_rank)
    scores = torch.where(representatives, scores, torch.iinfo(torch.int64).min)
    chosen = torch.topk(scores, min(limit, rows), sorted=True).indices
    return torch.cat((keys[chosen], key_valid[chosen].to(torch.int64),
                      torch.stack(aggregate_values, 1)[chosen],
                      torch.stack(aggregate_valid, 1)[chosen].to(torch.int64),
                      representatives[chosen, None].to(torch.int64)), dim=1)


def reference(keys, key_valid, values, value_valid, selection, kinds, limit):
    groups = {}
    for key, kv, value, vv, selected in zip(keys.tolist(), key_valid.tolist(),
                                           values.tolist(), value_valid.tolist(), selection.tolist()):
        if selected:
            group = tuple(v if valid else None for v, valid in zip(key, kv))
            groups.setdefault(group, []).append((value, vv))
    output = []
    for key, members in groups.items():
        aggregates = []
        for index, kind in enumerate(kinds):
            valid_values = [v[index] for v, valid in members if valid[index]]
            if kind == 1:
                result = len(members)
            elif kind == 2:
                result = len(set(valid_values))
            else:
                result = (min(valid_values) if kind == 3 else max(valid_values)) if valid_values else None
            aggregates.append(result)
        output.append((key, tuple(aggregates), len(members)))
    output.sort(key=lambda row: (-row[2], tuple((v is None, v or 0) for v in row[0])))
    return [(row[0], row[1]) for row in output[:limit]]


def decode(output, key_count, aggregate_count):
    return [(tuple(row[k] if row[key_count + k] else None for k in range(key_count)),
             tuple(row[2 * key_count + a] if row[2 * key_count + aggregate_count + a] else None
                   for a in range(aggregate_count)))
            for row in output.cpu().tolist() if row[-1]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rows', type=int, default=256)
    parser.add_argument('--runs', type=int, default=21)
    args = parser.parse_args()
    if not 1 <= args.rows <= 512 or args.runs < 1:
        parser.error('prototype supports 1..512 rows and positive runs')
    torch.set_num_threads(8)
    torch.manual_seed(17)
    kinds, limit = (1, 2, 3, 4), 10
    cpu = (torch.randint(-3, 5, (args.rows, 2)), torch.rand(args.rows, 2) > .1,
           torch.randint(-100, 100, (args.rows, 4)), torch.rand(args.rows, 4) > .2,
           torch.rand(args.rows) > .1)
    inputs = tuple(value.cuda() for value in cpu)
    expected = reference(*cpu, kinds, limit)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            small_grouped_window(*inputs, kinds, limit)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = small_grouped_window(*inputs, kinds, limit)
    graph.replay()
    torch.cuda.synchronize()
    assert decode(captured, 2, 4) == expected
    samples = [[], []]
    for run in range(args.runs):
        for mode in ([0, 1] if run % 2 == 0 else [1, 0]):
            torch.cuda.synchronize()
            start = time.perf_counter()
            if mode == 0:
                eager = small_grouped_window(*inputs, kinds, limit)
            else:
                graph.replay()
            torch.cuda.synchronize()
            samples[mode].append((time.perf_counter() - start) * 1000)
    assert decode(eager, 2, 4) == expected
    # Replay must compute new data, including a collapsed group and empty input.
    inputs[0].zero_(); inputs[1].fill_(True); inputs[4].fill_(True)
    graph.replay(); torch.cuda.synchronize()
    assert decode(captured, 2, 4) == reference(*(v.cpu() for v in inputs), kinds, limit)
    inputs[4].zero_()
    graph.replay(); torch.cuda.synchronize()
    assert decode(captured, 2, 4) == []
    medians = [statistics.median(sample) for sample in samples]
    print(json.dumps({'scope': 'operator prototype, not SQL acceptance', 'rows': args.rows,
                      'runs': args.runs, 'eager_ms': medians[0], 'graph_ms': medians[1],
                      'speedup': medians[0] / medians[1], 'samples_ms': samples,
                      'correctness': 'PASS including input mutation and empty selection'}, indent=2))


if __name__ == '__main__':
    main()
