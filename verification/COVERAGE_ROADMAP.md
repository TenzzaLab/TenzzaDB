# TenzzaDB verification: six independent claims

Scope: verifier base `bacd9d0` and the live R5 engine and extension. Wave 1 means executable probes, not device results. Record correctness, routing, dispatch and sanitizer evidence separately. A correct answer and a positive launch count can coexist with the wrong kernel or host evaluation.

## Axis 1: SQL semantics and dual oracles

**Baseline:** `verification/core/oracle.py` prepares DuckDB answers separately, checks supplied equivalent SQL and arbitrates selected disagreements with optimization disabled.

**Gap:** `ops_join_residual_rewrite.cpp` rejects masked builds. Filtering away NULLs can both bypass the rewrite and erase UNKNOWN in quantified comparisons. A second execution of identical SQL shares the same reference bug.

**Wave 1:** `verification/differential/adversarial.py` adds skewed chains, overlapping OR branches, quantified predicates, calendar limits, statistical aggregates, windows and rollups. Equivalent formulations cover a subset; keep reference disagreements separate from device failures.

**Wave 2+:** Correlate rewrite accept/reject reasons with plans. Add exact independent calendar arithmetic and register-level HLL references for cases currently relying on DuckDB alone.

## Axis 2: Generalization and dispatch

**Baseline:** `verification/variants/test_dispatch_cliffs.py` compares default and specialization-disabled execution to CPU. `scripts/ci/check_anti_hack.py` scans engine and extension sources.

**Gap:** `expr_eval_vm.cpp` charges host scalar rows even on a native fragment. `physical_gpu_fragment.cpp` emits sparse counters; `tenzza_status.cpp` replaces the previous fragment's suffix. Zero fallback alone is ambiguous.

**Wave 1:** `verification/generalization/host_leak.py` calibrates positive host work, rejects ambiguous fragment counts for sentinel probes and checks renamed, reordered and perturbed equivalents. `verification/differential/cliffs.py` varies equality, NULL matching, output mode and NDV around the 4,096-row gate. The 262,144 limit concerns slots, not a guaranteed switch at that row count. Compare HLL at 63/64/65 actual groups, ordered key widths, masked survivors and dictionary savings around 16 MiB. Static rules distinguish table comparisons from cache field labels.

**Wave 2+:** Require cumulative query-scoped host counters, selected tier, actual bytes saved and survivor counts. Treat warm latency ratios as investigation signals, not evidence of intent.

## Axis 3: Memory, synchronization and concurrency

**Baseline:** `verification/safety/run.py` registers trigger/tool pairs for memcheck, synccheck and racecheck with all reports. `verification/chaos/test_memory_arbitrator_chaos.py` exercises resource pressure.

**Gap:** `agg_distinct_partitioned.hip` sizes partitions from L2, slot width and skew. `grouped_agg_hll.hpp` selects shared versus packed registers by output groups. Sanitizer cleanliness on an alternate path says nothing about the requested family.

**Wave 1:** `verification/safety/wave.py` batches LocalDict repack, FSST scatter, fixed and batched DISTINCT, HLL, PRODUCT, ENTROPY, dynamic strings, dedup, Bloom and residual/OR joins into existing workers. Require per-query GPU launches and native parity inside each instrumented batch. Batching limits process starts; measure total duration after merge.

**Wave 2+:** Bind each obligation to named kernel events, including CompactRepackCodesKernel and BuildInlineAntiBloomKernel. Sweep VRAM quotas and cancellation under concurrent allocation. Preserve missing witnesses as misses even on clean runs.

## Axis 4: Four-store and transactional truth

**Baseline:** `verification/storage/test_four_store_truth.py` covers native tables, TZDB companions, Parquet, Vortex and DML lifecycle.

**Gap:** FSST in `gpu_column_store_loader_varchar.cpp` and capacity growth in `ops_agg_ext.cpp` need separate evidence. CPU compression metadata proves input encoding; high cardinality stresses ARG_MAX without proving a resize.

**Wave 1:** `verification/storage/wide_cases.py` shares two-column DISTINCT, late ARG_MAX winners and wide grouped/window results across stores. Dynamic Vortex requires its writer. `verification/chaos/test_wide_snapshot.py` holds a reader across writer rollback and commit with unchanged row count, checking values at each phase and native routing on warm reads.

**Wave 2+:** Capture device codec, capacity transitions and cache generation. Add process restart between publication and reopen and compare durable state to committed CPU truth.

## Axis 5: Backend portability

**Baseline:** `scripts/ci/check_rocm_portability.py` checks source portability. CUDA sanitizer reports describe only that backend. Metal is reserved in `engine/include/tenzza_version.h`.

**Gap:** Shared-memory limits, warp width and L2 sizing can change dispatch across devices. Static checks cannot establish runtime parity or Metal 4 availability.

**Wave 1:** Reuse deterministic CPU fixtures and backend-neutral result contracts. Keep device evidence pending until executed on the named backend.

**Wave 2+:** Replay identical seeds on CUDA and ROCm with device-specific tier witnesses. Gate Metal 4 on a working adapter and report unsupported capabilities separately.

## Axis 6: Graduated assets and obligations

**Baseline:** `verification/workloads/general_bank/run.py` records case results. `verification/core/obligations.py` reconciles registered attempts across semantic, execution, coverage and safety verdicts.

**Gap:** Bank results and safety obligations have separate accounting. A successful subset can obscure skipped stores or missing backend combinations.

**Wave 1:** Reject negative evidence counters and test the roadmap structure, generator outputs and safety worker evidence on CPU. Keep synthetic fixtures independent of ungraduated inputs and the bank recipe format.

**Wave 2+:** Register the full case × backend × store × mode matrix before scheduling. Persist seed, revision, reference digest and witness identity per attempt; reconcile skips and duplicate terminals before promoting assets.
