"""Alternate whole SQL executions in isolated, persistently warm native workers.

Each library/optional extension variant owns a process/connection so interleaving does not evict the
connection-owned native resident cache. IPC, validation and warmup are untimed.
This compares native variants, not the DuckDB/Python acceptance baselines.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def worker(args):
    os.environ['TQEX_LIBTORCH_LIBRARY'] = str(Path(args.worker).resolve())
    os.environ['TQEX_ROW_TOPN_PREFIX'] = args.worker_row_prefix
    import duckdb
    import torch
    import tqex
    from test_workloads.clickbench.info.sqls import sqls
    from test_workloads.clickbench.benchmark_native_vs_duckdb import _compare_with_oracle

    torch.set_num_threads(8)
    if torch.get_num_interop_threads() != 8:
        torch.set_num_interop_threads(8)
    target = tqex.connect(args.database, mode=args.mode, device=args.device,
                          read_only=True, require_native=True,
                          extension_path=args.worker_extension)
    target.execute(f"SET tqex_cuda_graph='{args.worker_graph}'")
    oracle = duckdb.connect(args.database, read_only=True,
                            config={'threads': '8', 'memory_limit': '6GB',
                                    'allow_unsigned_extensions': 'true'})
    oracle.execute("SET tqex_execution_mode='duckdb'")
    cached_oracles = {}
    try:
        print(json.dumps({'ready': True}), flush=True)
        for line in sys.stdin:
            request = json.loads(line)
            qid = request['qid']
            sql = sqls[qid - 1]
            for _ in range(request.get('warmups', 0)):
                target.execute(sql).fetchall()
            if args.device.startswith('cuda:'):
                torch.cuda.synchronize(args.device)
            start = time.perf_counter()
            result = target.execute(sql)
            rows = result.fetchall()
            if args.device.startswith('cuda:'):
                torch.cuda.synchronize(args.device)
            elapsed = time.perf_counter() - start
            names = [col[0] for col in result.description]
            status = target.status()
            if qid not in cached_oracles:
                cursor = oracle.execute(sql)
                cached_oracles[qid] = (cursor.description, cursor.fetchall())
            description, expected = cached_oracles[qid]
            correct, detail = _compare_with_oracle(
                'clickbench', qid, names, rows, description, expected,
                oracle_connection=oracle)
            correct = correct and status['selected_engine'] == 'tqex' and \
                status['native_physical_children'] == 0 and \
                status['cpu_fallback_executions'] == 0
            print(json.dumps({'seconds': elapsed, 'correct': correct,
                              'detail': detail,
                              'graph_hit': status['cuda_graph_hit'],
                              'resident_hit': status['aggregate_batch_cache_hit']}), flush=True)
    finally:
        target.close()
        oracle.close()


def exchange(process, request):
    process.stdin.write(json.dumps(request) + '\n')
    process.stdin.flush()
    line = process.stdout.readline()
    if not line:
        raise RuntimeError(f'native worker exited: {process.poll()}')
    response = json.loads(line)
    if not response['correct']:
        raise RuntimeError(f'native variant failed oracle: {response}')
    return response


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', required=True)
    parser.add_argument('--baseline-library')
    parser.add_argument('--candidate-library')
    parser.add_argument('--baseline-extension')
    parser.add_argument('--candidate-extension')
    parser.add_argument('--worker-extension', help=argparse.SUPPRESS)
    parser.add_argument('--baseline-graph', choices=['off', 'auto'], default='auto')
    parser.add_argument('--candidate-graph', choices=['off', 'auto'], default='auto')
    parser.add_argument('--worker-graph', choices=['off', 'auto'], default='auto', help=argparse.SUPPRESS)
    parser.add_argument('--baseline-row-prefix', choices=['0', '1'], default='0')
    parser.add_argument('--candidate-row-prefix', choices=['0', '1'], default='0')
    parser.add_argument('--worker-row-prefix', choices=['0', '1'], default='0', help=argparse.SUPPRESS)
    parser.add_argument('--queries', default='22,23')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--mode', choices=['tqex-gpu', 'tqex-hybrid'], default='tqex-gpu')
    parser.add_argument('--runs', type=int, default=21)
    parser.add_argument('--warmups', type=int, default=3)
    parser.add_argument('--worker', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args)
        return
    if bool(args.baseline_extension) != bool(args.candidate_extension):
        parser.error('supply both extension variants or neither')
    qids = [int(q) for q in args.queries.split(',')]
    if args.runs < 1 or args.warmups < 0 or any(q < 1 or q > 43 for q in qids):
        parser.error('runs must be positive, warmups non-negative, queries in 1..43')
    processes = []
    libraries = []
    extensions = []
    try:
        for library, graph, extension, row_prefix in zip(
                [args.baseline_library, args.candidate_library],
                [args.baseline_graph, args.candidate_graph],
                [args.baseline_extension, args.candidate_extension],
                [args.baseline_row_prefix, args.candidate_row_prefix]):
            if not library or not Path(library).is_file():
                parser.error('both native libraries must exist')
            with open(library, 'rb') as binary:
                libraries.append({'name': Path(library).name,
                                  'cuda_graph_policy': graph,
                                  'row_topn_prefix': row_prefix,
                                  'sha256': hashlib.file_digest(binary, 'sha256').hexdigest()})
            command = [sys.executable, __file__, '--worker', library,
                       '--database', args.database, '--mode', args.mode, '--device', args.device,
                       '--worker-graph', graph, '--worker-row-prefix', row_prefix]
            if extension:
                if not Path(extension).is_file():
                    parser.error('both extension files must exist')
                with open(extension, 'rb') as binary:
                    extensions.append({'name': Path(extension).name,
                                       'sha256': hashlib.file_digest(binary, 'sha256').hexdigest()})
                command.extend(['--worker-extension', str(Path(extension).resolve())])
            process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
            processes.append(process)
            if json.loads(process.stdout.readline()) != {'ready': True}:
                raise RuntimeError('native worker did not initialize')
        records = []
        for qid in qids:
            for process in processes:
                exchange(process, {'qid': qid, 'warmups': args.warmups})
            samples = [[], []]
            hits = [True, True]
            graph_hits = [True, True]
            for iteration in range(args.runs):
                for variant in ([0, 1] if iteration % 2 == 0 else [1, 0]):
                    result = exchange(processes[variant], {'qid': qid})
                    samples[variant].append(result['seconds'])
                    hits[variant] &= result['resident_hit']
                    graph_hits[variant] &= result['graph_hit']
            medians = [statistics.median(values) * 1000 for values in samples]
            records.append({'qid': qid, 'baseline_ms': medians[0],
                            'candidate_ms': medians[1], 'speedup': medians[0] / medians[1],
                            'samples_seconds': samples, 'resident_hits': hits,
                            'graph_hits': graph_hits,
                            'oracle': 'PASS', 'fallbacks': 0, 'children': 0})
        print(json.dumps({'scope': ('native library/extension A/B; whole SQL to Python tuples'
                                   if extensions else 'native library A/B; whole SQL to Python tuples'),
                          'mode': args.mode, 'device': args.device,
                          'libraries': libraries,
                          'extensions': extensions,
                          'runs': args.runs, 'warmups': args.warmups,
                          'schedule': 'alternating AB/BA isolated persistent workers',
                          'results': records}, indent=2))
    finally:
        for process in processes:
            process.stdin.close()
        for process in processes:
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.terminate()
                process.wait(timeout=10)


if __name__ == '__main__':
    main()
