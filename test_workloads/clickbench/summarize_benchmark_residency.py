"""Print the resident-batch and CUDA-graph state recorded by a benchmark JSON.

A query measured alone can be much faster than the same query measured inside
the 43-query acceptance run. This separates the two candidate causes: a warm
replay whose resident batch or graph was evicted shows cache_hit=false, while
plain machine drift leaves every flag set. Diagnostic only.
"""
import json
import statistics
import sys


def main():
    with open(sys.argv[1]) as handle:
        payload = json.load(handle)
    header = (f"{'q':>3} {'native_ms':>10} {'duckdb_ms':>10} {'sp_d':>6} "
              f"{'cache':>6} {'cache_MB':>9} {'graph':>6} {'status':>6} reason")
    print(header)
    misses = graphs = 0
    for result in payload["results"]:
        native = result["native"]
        duckdb = result["duckdb"]
        native_ms = statistics.median(native["samples"]) * 1000 if native["samples"] else float("nan")
        duckdb_ms = statistics.median(duckdb["samples"]) * 1000 if duckdb["samples"] else float("nan")
        cache_hit = bool(native.get("aggregate_batch_cache_hit"))
        graph_hit = bool(native.get("cuda_graph_hit"))
        misses += int(not cache_hit and native.get("aggregate_batch_cache_bytes", 0) > 0)
        graphs += int(not graph_hit)
        print(f"{result['qid']:>3} {native_ms:>10.3f} {duckdb_ms:>10.3f} "
              f"{duckdb_ms / native_ms:>6.2f} {int(cache_hit):>6} "
              f"{native.get('aggregate_batch_cache_bytes', 0) / 1e6:>9.1f} "
              f"{int(graph_hit):>6} {result['status']:>6} {native.get('cuda_graph_reason', '')}")
    print(f"native cache misses: {misses}/{len(payload['results'])}  "
          f"graph misses: {graphs}/{len(payload['results'])}")


if __name__ == "__main__":
    main()
