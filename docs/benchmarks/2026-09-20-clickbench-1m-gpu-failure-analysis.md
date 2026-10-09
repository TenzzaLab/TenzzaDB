# ClickBench 1M (tqex-gpu) 20 条 FAIL 逐条归因与优化方案（待审核）

数据源：`clickbench-1m-gpu.json`（2026-09-20 10:54 生成，`schema_version=5`，43 条中 23 PASS / 20 FAIL，
device `cuda:0`，2 warmups / 3 runs，阈值 2.0x，双基线 = `origin-main-python-tqex@2fffdf55` + `duckdb-1.3.0-cpu`）。

对比源：`.duckdb-tmp/clickbench-1m-native-vs-python-gpu.json`（2026-09-15 20:12，同 schema、同口径、同数据库，
仪器字段完全一致），以及 `docs/benchmarks/2026-09-0*` 下的 focused 记录。
代码基线：工作区在 `2ff0a79 优化`（该提交晚于本次 JSON 生成时间，见 §6.1）。

## 0. 重要前提（请先确认）

1. **本机无 GPU**：`/dev/nvidia*` 与 `/dev/dxg` 均不存在，`torch.cuda.is_available()=False`，无法复跑 GPU 计时。
   本文的用时结论全部来自 JSON 记录本身；我另外做了**可在本机复现**的 CPU 侧测量（DuckDB 同库 bind/execute 拆分、
   过滤选择率、分组基数），以及代码路径与历史 focused 记录的交叉验证。所有推断都标注了证据来源。
2. **JSON 中的用时不可跨运行混用**：本次运行与 2026-09-15 运行、以及 2026-09-09 focused 记录，
   DuckDB CPU 基线本身相差 2–4x（例：Q38 duckdb 12.40 / 2.99 ms），说明机器或配置不同。
   本文只做**同一次运行内**的横向比较；focused 记录仅用于判断"某条 pipeline 是否能被准入"，不作为数值目标。
3. **20 条 FAIL 中有 5 条与性能无关**（Q6/Q17/Q18/Q19/Q24，见 §2.A）。把它们算进"效果差"会误导优化优先级。

## 1. 先说结论：按"距达标所需加速比"排序

每条 FAIL 要达到双 2x，需要 native 小于 `min(legacy/2, duckdb/2)`：

| QID | native ms | 达标上限 ms | 需要的加速比 | 卡住的基线 | 归类 |
| ---: | ---: | ---: | ---: | :--- | :--- |
| 26 | 1.156 | 1.148 | **1.01x** | duckdb | (§2.C 固定开销) |
| 38 | 3.906 | 2.836 | 1.38x | legacy | (§2.F 选择率未下推) |
| 41 | 3.594 | 2.051 | 1.75x | duckdb | (§2.F) |
| 30 | 8.477 | 4.471 | 1.90x | duckdb | (§2.B 规划期地板) |
| 7 | 0.928 | 0.468 | 1.99x | duckdb | (§2.C) |
| 42 | 4.986 | 2.197 | 2.27x | legacy | (§2.F) |
| 40 | 9.509 | 3.866 | 2.46x | legacy | (§2.F) |
| 8 | 1.833 | 0.688 | 2.67x | duckdb | (§2.C/§2.F) |
| 1 | 0.751 | 0.262 | 2.87x | duckdb | (§2.C) |
| 20 | 1.314 | 0.348 | 3.77x | duckdb | (§2.C) |
| 10 | 16.027 | 3.269 | 4.90x | legacy | (§2.E pipeline 未准入) |
| 3 | 4.143 | 0.727 | 5.70x | duckdb | (§2.D) |
| 2 | 4.099 | 0.488 | 8.39x | duckdb | (§2.D) |
| 4 | 6.431 | 0.667 | 9.65x | duckdb | (§2.D) |
| 5 | 20.627 | 1.198 | 17.22x | legacy | (§2.D) |
| 6 / 17 / 18 / 19 / 24 | — | — | — | — | (§2.A 验证口径，非性能) |

**一句话**：Q6/Q17/Q18/Q19/Q24 不该按性能优化（引擎是对的，是基线/校验口径坏了）；
Q26/Q7/Q38/Q41/Q30 是"差一点"，属于低风险快赢；Q2/Q3/Q4/Q5 是真正的大坑且**当前不可复现**；
Q10 存在一条已经被 focused 运行验证过、现在却完全没用上的 pipeline。

## 2. 分类归因

### A. 验证口径问题 —— Q6, Q17, Q18, Q19, Q24（5 条，不要改引擎）

这 5 条的 `oracle_status=FAIL`，且 `speedup_vs_legacy=None`。判定逻辑在
`test_workloads/TPCH/benchmark_native_vs_python.py:1645`：只有 `passes_legacy_gate and passes_duckdb_gate` 才是 PASS；
`legacy_ok=False` 会让 `speedup_vs_legacy` 保持 `None`，**无论 native 多快都必然 FAIL**。

| QID | native / duckdb / legacy ms | oracle_detail 中 legacy 的结论 | native 结论 |
| ---: | :--- | :--- | :--- |
| 6 | 0.742 / 9.825 / 2.118 | `rows differ: tqex=1 oracle=1`（行数相同、值不同） | exact schema and exact 1 rows |
| 17 | 1.646 / 13.936 / 7.882 | `tie window contains payload rows absent from the bounded oracle candidate set: indexes=[0..9]` | exact schema and exact 10 rows |
| 18 | 3.049 / 12.659 / 7.145 | `Q18 candidate 0 COUNT(*) differs from oracle` | valid bounded Q18 unordered groups |
| 19 | 2.132 / 25.887 / 12.176 | 同上 tie window 缺失 index 0..9 | valid bounded nondeterministic window |
| 24 | 11.548 / 33.049 / 1254.755 | 同上 tie window 缺失 index 0..9 | exact schema and exact 10 rows |

要点：

* **native 侧全部通过**（对 DuckDB oracle 直接精确比较或走有界 tie 校验）。这 5 条恰恰是 native 相对 DuckDB 收益最大的
  （Q6 13.3x、Q17 8.5x、Q18 4.2x、Q19 12.1x、Q24 2.9x），却全部计为 FAIL。这是当前矩阵最主要的"信用损失"。
* **Q6 是基线数值错误**：DuckDB 同库实测 `COUNT(DISTINCT SearchPhrase)=18315`（1M 行），native 与 oracle 一致，
  legacy 返回的值不同。`_compare_exact` 失败 → `rows differ: tqex=1 oracle=1`（`benchmark_native_vs_python.py:670`）。
* **Q17 不是 tie 问题**：同库实测 Top-5 的 count 为 1303/949/893/876/695，**互不相等**，排序是全序。
  所以"tie window"文案在这里是误导；真正发生的是 legacy 的 10 行 payload 与有界候选集不匹配。
* **Q19/Q24 也无法用"tie 太多"解释**：Q24 只有 95 行满足 `URL LIKE '%google%'`，而
  `MAX_TIE_CANDIDATE_ROWS=4096`（`verify_clickbench.py:46`），全部匹配行都会进候选集；
  候选集仍是"以上 95 行的有序前缀"，legacy 的 10 行竟然全不在其中。
* **两个候选根因必须由基线的实际返回来区分**（我无法在本机运行 legacy 引擎）：
  (a) 被 pin 的旧 Python 引擎在这几条上真的算错/取错行；
  (b) 校验器的成员判定 "把 native/legacy 行包成 `row(...)` 再 `IS NOT DISTINCT FROM`" 在宽行
      （Q24 是 105 列 `SELECT *`）或 DECIMAL/TIMESTAMP 载体类型推断不一致时误判。
      Q6 属于 (a)（数值不同）；Q17/Q19/Q24 需要一次实测来定 (a)/(b)。

**方案（P0，零引擎风险）**

1. 用 `test_workloads/TPCH/profile_native_sql_latency.py` 同款写法，单独跑 legacy 引擎的 Q17/Q19/Q24，
   把 10 行结果与"有界候选集 95/4096 行"一起 dump，直接判定 (a)/(b)。若为 (a)，按已支持的
   `BASELINE_UNSUPPORTED` 语义标注该基线不可用（`benchmark_native_vs_python.py` 已有分支），不要让它拖垮 gate。
2. 若为 (b)：把 `_validate_ordered_result_bounded` 的成员判定改为 Q18 式的**重算校验**
   （`verify_clickbench.py:_validate_q18_unordered_groups_bounded` 已经示范：把候选 key 作为 CTE 回表重算
   `COUNT(*)` 再比对），而不是依赖 Python 值 → SQL 参数的 `row()` 结构体比较。
   这样既避开类型推断问题，也不受 `MAX_TIE_CANDIDATE_ROWS` 限制。
3. 建议在报告里把"legacy 基线不可用"的 5 条与真正未达标的 15 条分开统计（当前矩阵把二者混在一个 FAIL 里）。

### B. 规划期地板 —— Q30

* 现状：native 8.477 / duckdb 8.941 / legacy 26.226 ms，`PREPARED_UNGROUPED_AGGREGATE_REPLAY`，graph 命中，
  `native_compute_time_ns=0.318ms`（即 replay 本身只占 4%），cache 21.1MB。
* **本机可复现的测量**：同库 `con.sql(sql)`（parse+bind+optimize）Q30 = **2.76 ms**；
  把 90 个 `SUM(x+k)` 换成 1 行数据源仍是 **2.41 ms**，而 5 个 SUM 只要 0.23 ms。
  → 这 ~2.4–2.8ms 是 DuckDB 绑定 90 个聚合表达式的固定成本，**与数据无关**，native 与 duckdb 基线都要付。
* 结论：Q30 的 8.477 ms 里约 1/3 是与基线共享、引擎无法消除的规划成本；`native_compute_time_ns` 只占 0.32ms，
  说明真正的执行部分已经不慢（duckdb 执行 8.06ms）。**“2x vs DuckDB”在当前计时口径下对 Q30 结构上不可达**。
* 方案：
  1. 短期（已经在做）：`2ff0a79 优化` 已加入 affine 输出改写（`NativeUngroupedAffineAggregateOutputSpec`，
     `SUM(x+k) = SUM(x) + k*COUNT(*)`），把 90 个聚合折叠成 1 SUM + 1 COUNT + 90 次主机侧加法。
     这削减的是**执行**成本，预期把 0.32ms 与 cache 预留进一步压缩，但**不会**降低 2.4ms 的绑定成本。
     建议复跑后单独核对 `native_compute_time_ns` 与 `aggregate_batch_cache_bytes`（当前 21.1MB）。
  2. 中期（需决策）：计时口径把"SQL 准备"包含在内（`benchmark_native_vs_python.py:822-827`，
     计时从 `connection.execute(sql)` 开始）。要么在计时路径上引入 statement/plan 复用，
     要么把"规划期主导"的 query 单列一个口径（例如额外记录 exec-only 中位数）。
     **这是口径决策，不是引擎优化，需要你拍板**（见 §6）。
  3. 不建议：为了这条去动 DuckDB binder（越界，且两边共享）。

### C. 固定开销主导 —— Q1, Q7, Q20, Q26, Q8

证据链：

* **Q6 是"零数据工作"的下界样本**：它靠已发布的字典基数直接出结果（`native_compute_time_ns=1.2µs`，
  `aggregate_batch_cache_bytes=0`，无 graph），总耗时仍 0.742ms；同库 DuckDB 对同一条 SQL 的
  parse/bind/plan 实测 0.29ms。→ 引擎侧固定开销约 **0.45ms/查询**（含 lowering、准入、chunk 物化）。
* 因此凡是 native 总时间 < ~1.2ms 的查询，结果几乎就是"固定开销 + 一点点"，而 gate 要求它比 DuckDB 快 2 倍。
* **Q26：1.156ms vs 上限 1.148ms，只差 8µs（1.01x）**。同时注意 `benchmark_native_vs_python.py:822-827`
  在 native 计时区间**内部**还包含一次 `torch.cuda.synchronize()`，而 DuckDB 基线没有（`fetchall` 天然同步）。
  这是口径不对称，量级正好与 8µs 同阶。**这是全矩阵最便宜的一条**，但请按"口径修正"而不是"卡门槛"来处理。
* **Q1（0.751 vs duckdb 0.524，需要 0.262）**：`cuda_graph_reason=DEVICE_NOT_CUDA`，
  即 `plan.aggregate_backend->DeviceIndex() < 0`（`physical_tqex_execution.cpp:1054`）——这条 COUNT(*) 根本没走设备。
  一个元数据计数比 DuckDB 整条查询还慢，是纯固定开销问题。
* **Q7（0.928 vs duckdb 0.935，需要 0.468）**：走的是存储级 MIN/MAX 快路径（`fast_min_max_from_storage`，
  且该分支 `RecordNativeProfile(0,0,0)`），已经是 O(1) 取数，剩下的 0.9ms 就是固定开销。
* **Q20（1.314 vs duckdb 0.697，需要 0.348）**：`UserID = 435090932899640449` **返回 0 行**（同库实测 0 行），
  却是 `NUMERIC_FILTER_GRAPH_REPLAY` + 33.1MB cache。DuckDB 用**分区/zone map 直接证明空集**（0.697ms），
  native 仍然对 1M 行跑了过滤图。
* **Q8（1.833 vs duckdb 1.375，需要 0.688）**：过滤后只剩 14,174 行、**总共 5 个分组**，
  用的却是 `PREPARED_COUNT_WINDOW_REPLAY`（67.1MB cache）——用通用窗口去算 5 个计数。

**方案（P1，低风险，全部复用现有 helper）**

1. **给现有单调 helper 加"空选择证明"短路**：`ExactIntegralColumnRange(context, plan, ...)`
   （`physical_tqex_execution.cpp:1073` 附近的 grouped Top-N 准入已在用）可以从存储统计拿到列的值域。
   对 Q20 这类等值谓词，若 `值域 ∌ 常量` 直接返回 0 行，**不建 batch、不跑 replay**。
   预期：Q20 从 1.314 → ~0.3ms（达标上限 0.348），同时是"正确性可证明"的优化。
2. **Q1/Q2/Q8 统一到"小域直方图"物化**：三条都是同一形状 —— 对 1M 行上某个低基数列的计数
   （Q1 全表计数、Q2 `AdvEngineID<>0`、Q8 按 `AdvEngineID` 分组）。
   在快照不可变的前提下，按列物化一次值直方图（ClickBench 的 `AdvEngineID` 值域很小），
   热 replay 变成 O(值域)（几十个元素），Q8 可从 1.833ms 降到 ~0.05ms 量级（上限 0.688）。
   注意：ClickBench 数据按 `CounterID/EventDate` 聚集，Q8 的 `AdvEngineID` 也需要按**真值直方图**而不是 zone map。
   这一条要遵守与现有准入相同的快照证明（`IsReadOnly()` + catalog version，见
   `QualifyGroupedTopNPipeline` 的 `SNAPSHOT_NOT_IMMUTABLE_ROOT` 检查），否则不能算"可证明正确"。
3. **压固定开销本身**：这是唯一能同时救 Q1/Q7/Q26 的办法。建议先加**主机侧分段计时**
   （DuckDB 规划 → native lowering/准入 → resident 查表 → 算子初始化 → 执行 → 物化），
   现有 `2ff0a79` 已经为 prepared 路径加了 `TQEX_PREPARED_UNGROUPED_TRACE` 同款 pattern，
   照抄到主路径即可。**没有这份分段数据之前，任何"降低固定开销"的改动都是盲改。**
4. Q26 的 8µs：先确认 native 计时区间内的 `torch.cuda.synchronize()` 是否应该移出/对称化（口径问题，见 §6）。

### D. ungrouped 聚合家族 —— Q2, Q3, Q4, Q5（最大的真实缺口，且当前不可复现）

现状与仪器（本次运行）：

| QID | SQL 形状 | native | duckdb | legacy | 需要的加速比 | reason | graph | cache MB | compute ms |
| ---: | :--- | ---: | ---: | ---: | ---: | :--- | :--- | ---: | ---: |
| 2 | `COUNT(*) WHERE AdvEngineID<>0`（14,174/1M） | 4.099 | 0.977 | 1.962 | 8.39x | `SHAPE_NOT_GROUPED_TOPN` | ✗ | 10.0 | 3.339 |
| 3 | `SUM,COUNT(*),AVG` 无分组 | 4.143 | 1.454 | 2.305 | 5.70x | `PREPARED_UNGROUPED_AGGREGATE_REPLAY` | ✓ | 39.1 | 3.194 |
| 4 | `AVG(UserID)` | 6.431 | 1.333 | 1.751 | 9.65x | 同上 | ✓ | 29.1 | 5.880 |
| 5 | `COUNT(DISTINCT UserID)`（79,842 个） | 20.627 | 8.471 | 2.396 | 17.22x | `SHAPE_NOT_GROUPED_TOPN` | ✗ | 10.0 | 19.820 |

**关键证据 1：这 4 条在两次运行之间摆动 2.3–8.7x，而基线在同一期间稳定在 ±15% 以内。**

| QID | 2026-09-15 native | 2026-09-20 native | 本次/上次 | 同期 legacy 变化 | 同期 duckdb 变化 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 1.308 | 4.099 | 3.13x | 1.10 | 0.96 |
| 3 | 1.826 | 4.143 | 2.27x | 0.92 | 0.95 |
| 4 | 1.330 | 6.431 | 4.84x | 0.95 | 1.01 |
| 5 | 2.376 | 20.627 | 8.68x | 0.89 | 0.93 |

两次运行的**仪器字段完全相同**（cache 字节数、graph captured/hit、replay_count=4、reason 一一对应），
说明程序与 resident 状态一致，差别只在用时本身。而且本次运行的其他 30+ 条大多**变快**（Q23 0.41x、Q25 0.43x、Q32 0.50x…），
legacy（同样跑在 GPU 上）全程稳定 —— 所以不能简单归因于"GPU 降频"。
**结论：Q2–Q5 的数字目前不可信，先定位可复现性再谈内核优化。**

**关键证据 2：replay 包内的时间才是大头，但现有指标无法拆分。**
`native_compute_time_ns` 对 Q3/Q4 分别是 3.19ms / 5.88ms，占各自总时间的 77% / 91%；
代码里对这一段的注释已经写明（`physical_tqex_execution.cpp:12622`）：
"captured replay bundles batch reset, native replay, export and admission re-checks,
so it cannot attribute a slow warm replay on its own"。
Q30 则是反例：compute 只 0.318ms 而总 8.477ms，说明同一个指标在不同查询上覆盖的区间完全不同。

**关键证据 3：Q2/Q5 根本没被 graph 捕获**（reason=`SHAPE_NOT_GROUPED_TOPN`，`cuda_graph_captured=false`），
它们走的是逐 op 的 eager 重放；Q5 是 `COUNT(DISTINCT)`，Q2 是带谓词的计数。
`ReplayBody`（`native/src/tqex_prepared_ungrouped_aggregate_c_api.cpp:204`）每次都对 1M 行做
`selection.copy_` / `logical_not()` 新建全量 bool / `masked_fill_` / `bitwise_right_shift`+`bitwise_and` 两条全量临时
/ 3–5 次全量 reduce，**每个 source 一遍**，eager 模式下这些都是独立的 kernel 与独立的临时张量。

**方案（P1，分三层，建议按顺序）**

1. **先补齐分段计时（0.5 天，必须最先做）**。`2ff0a79` 已经为这条路径加了
   `TQEX_PREPARED_UNGROUPED_TRACE=1`，能在 C API 侧输出
   `event_wait_us / selection_copy_us / replay_us / publish_us`，在算子侧输出
   `truncate_us / selection_reset_us / execute_us / metrics_us`，导出侧输出 `device_sync_us`。
   直接对 Q2/Q3/Q4/Q5/Q30 各跑一次（`profile_native_sql_latency.py --query N --prefix before`），
   两平台（两次运行）各跑一轮，先回答：
   (a) 慢在 graph replay，还是 event wait / selection copy / export sync？
   (b) 09-20 相对 09-15 的 8.7x 增量落在哪个 phase？
   **在这份数据出来之前，下面的 2/3 都只是候选，不要直接开改。**
2. **把 eager 程序换成"一个融合归约 kernel"**。目标是让 Q2/Q3/Q4/Q5 共用同一形状：
   输入 = resident 设备列 + resident selection；输出 = 每个 spec 一个标量。
   一次性消除：`selection.copy_`(D2D 全量)、`logical_not()` 全量分配、`masked_fill_`、
   高位/低位两次全量 and/shift、以及每 source 3–5 次全量 reduce 与多次 host 同步。
   顺带收益：**graph 捕获对 Q2 这种"带谓词计数"可以直接开放**（谓词在 kernel 内做，形状固定）。
   预期量级：Q3/Q4 从 4–6ms 降到 <1ms（上限 0.73/0.67ms 需要在 Q4 上再压一档，见第 3 点）。
3. **Q5 走"字典一次性构建 + 常驻 replay"**，不要指望通用 distinct 路径达标（需要 17.2x）。
   仓库里已经有同型实现：Q34/Q13 的 "Dictionary COUNT one-shot + resident ROWID replay"
   （`PREPARED_COUNT_WINDOW_REPLAY` + 常驻字典注册表 `resident_varchar_dictionary_cache.cpp`）。
   把 `COUNT(DISTINCT UserID)` 变成"字典基数（若字典已发布则为 O(1)）+ 常驻选择上的计数"，
   参照 Q6 已能做的 `handle.Cardinality()` 直取（`physical_tqex_execution.cpp:12646` 附近）。
   注意：Q5 的 79,842 个 distinct 值远大于 Q6 的字典直取场景，需要确认字典发布成本
   （一次性，不计入 warm 计时）与内存（当前 cache 只有 10.0MB，字典会显著增大，列入内存预算评估）。
4. **不要做**：为 Q2–Q5 增加"结果缓存"（同 SQL 同快照直接返回上次聚合值）。
   它在计时上一定有效，但会把 warm-replay 指标变成命中率指标，破坏与两个基线的可比性。
   如果确实想走这条路，必须先把口径定义清楚（见 §6），并同步修改 TPC-H 侧，否则结论不可用。

### E. 已有更优 pipeline 但未准入 —— Q10

* 本次：16.027 / duckdb 19.384 / legacy 6.538 ms，reason=`SHAPE_ARITY`，**graph 未捕获**，cache 37.0MB。
* `docs/benchmarks/2026-09-09-v2-mirror-focus.json`（同 SQL、同 mode）：
  native **0.879 ms**，reason=`GROUPED_DISTINCT_WINDOW_REPLAY`，**graph captured+hit**，cache **129.8MB**；
  该文件明确记录 "Every timed Q10 sample reports input-cache and Graph hits"。
* 即：**同一 SQL 曾经被 `GROUPED_DISTINCT_WINDOW_REPLAY` 准入并命中 graph，现在被形状检查拒到 `SHAPE_ARITY`**。
  由于两次运行的基线本身差 2–4x（见 §0.2），0.879ms 不能当作数值目标，但"**pipeline 被准入 / 未被准入**"
  是结构性差异，与机器无关。
* 同时注意 cache 从 129.8MB 变成 37.0MB —— **resident 内容不同**。Q10 的形状准入很可能依赖
  resident/dictionary 状态（`GroupedDistinctWindow` 需要 `COUNT(DISTINCT UserID)` 的字典），
  而 focused 运行的历史（prefix 序列 / warm 次数）与本次全量运行不同。
* 方案（P0/P1）：
  1. 先复现准入差异：用 `profile_native_sql_latency.py --query 10 --prefix before`（以及 `--prefix` 空）
     对比 `cuda_graph_reason` / cache 字节数，定位是哪一步（字典发布？列驻留？快照证明？）让它退回 `SHAPE_ARITY`。
  2. 在 `native_plan.cpp` 里把 `SHAPE_ARITY` 的拒绝原因细分（当前 Q10/Q18/Q29/Q36 都叫 `SHAPE_ARITY`，
     无法区分是"输出列数"还是"键/聚合形状"不满足）。这是**可观测性**改动，且能立刻指导准入修正。
  3. 若确认是"字典必须先发布"，则把字典发布做成查询内可触发的确定性步骤，而不是依赖历史顺序。
* **这不是孤例**：把本次 JSON 的 reason 与 `docs/benchmarks/2026-09-0*` 全部记录对齐后，
  同一 SQL 在不同运行里被准入到**不同 pipeline** 的情况至少还有 Q8、Q41、Q42、Q43：

  | QID | 本次 reason | focused 记录里出现过的 reason |
  | ---: | :--- | :--- |
  | 10 | `SHAPE_ARITY` | `GROUPED_DISTINCT_WINDOW_REPLAY` |
  | 8 | `PREPARED_COUNT_WINDOW_REPLAY` | `NUMERIC_FILTER_GRAPH_REPLAY`, `PREPARED_COUNT_WINDOW_REPLAY`, `SHAPE_NOT_GROUPED_TOPN` |
  | 41 | `PREPARED_MULTI_COUNT_WINDOW_REPLAY` | `NUMERIC_FILTER_GRAPH_REPLAY`, `PREPARED_MULTI_COUNT_WINDOW_REPLAY`, `SHAPE_ARITY` |
  | 42 | `PREPARED_MULTI_COUNT_WINDOW_REPLAY` | `NUMERIC_FILTER_GRAPH_REPLAY`, `PREPARED_MULTI_COUNT_WINDOW_REPLAY`, `SHAPE_ARITY` |
  | 43 | `PREPARED_TEMPORAL_COUNT_WINDOW_REPLAY` | `NUMERIC_FILTER_GRAPH_REPLAY`, `PREPARED_TEMPORAL_COUNT_WINDOW_REPLAY`, `SHAPE_ARITY` |

  也就是说"这一条 SQL 用哪条 pipeline"**本身就不确定**；在本次 20 条 FAIL 里，Q10 是唯一当前 reason
  从未在历史记录中出现过的一条（其余各条至少曾经被准入到与本次相同的 pipeline）。
  这与 §D 的用时摆动很可能是同一个根因：准入/常驻状态依赖运行历史。
  建议把它作为**独立议题（P0）**：先让 `cuda_graph_reason` 与准入决策在给定 SQL + 快照下可复现，
  再谈任何内核级优化。

### F. 选择率没有下推到常驻小集合 —— Q38, Q40, Q41, Q42（以及 Q8）

共同点：都是"高选择率过滤 + 小结果"，用的都是 `PREPARED_*_WINDOW_REPLAY`，
replay 目标仍是 **1M 行的 resident batch**，过滤在每次 replay 内重新求值。

| QID | 过滤后行数 / 1M | 分组数 | 结果行 | native | duckdb | legacy | 需要的加速比 | reason |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 8 | 14,174 | **5** | 5 | 1.833 | 1.375 | 3.304 | 2.67x | `PREPARED_COUNT_WINDOW_REPLAY` |
| 38 | 370,550 | 26,185 | 10 | 3.906 | 12.402 | 5.672 | **1.38x** | `PREPARED_COUNT_WINDOW_REPLAY` |
| 40 | 406,063 | **242,387** | 10 | 9.509 | 63.362 | 7.733 | 2.46x | `NUMERIC_FILTER_GRAPH_REPLAY` |
| 41 | **50,112** | 少量 | 10 | 3.594 | 4.102 | 7.545 | 1.75x | `PREPARED_MULTI_COUNT_WINDOW_REPLAY` |
| 42 | **56,737** | 7,006 | **0** | 4.986 | 8.088 | 4.393 | 2.27x | `PREPARED_MULTI_COUNT_WINDOW_REPLAY` |

反证选择率没有被利用：

* Q41/Q42 的输入只有 5.0万/5.7万行（全表的 5%），却比"无过滤、9.8万分组"的 Q17（1.646ms）**更慢**（3.59/4.99ms）。
  如果 replay 只在过滤后的集合上跑，这两条应该是亚毫秒级。
* Q42 的**结果为空**（`oracle_row_count=0`，同库实测 0 行），仍然花 4.99ms。
* Q40 的分组键基数 242,387，且含 `CASE WHEN ... THEN Referer ELSE '' END` 和 `URL` 两个字符串键，
  74.7MB cache —— 通用复合键路径在 5 键上偏重。

**方案（P1/P2）**

1. **把"过滤后的常驻选择"物化一次，replay 只作用于该选择**（这是 Q13/Q34 "resident ROWID replay" 的同一思路）：
   过滤条件都是常量字面量（`CounterID=62`、`EventDate` 区间、`IsRefresh=0`、`DontCountHits=0`），
   在快照不可变的前提下，选择向量在一次准备阶段算好并常驻；热 replay 的规模从 1M 降到 5–57 万，
   Q41/Q42 预计 3–5x（达标），Q38 预计 1.4x+（刚好够 1.38x 的缺口）。
   **前提**：需要确认当前 replay 确实每次重算过滤（我依据的是"选择性最强却最慢"这一反证 + cache 只按输入列计量），
   用 §D 第 1 条的分段计时一并确认。
2. **Q38 的低风险快赢**：它与 Q37/Q39 是同族同 reason（Q37 2.302、Q39 2.537 已 PASS），
   唯一区别是分组键为 `Title`（字符串、26,185 组）而 Q37/Q39 是 `URL`。
   建议对齐到已存在的字符串字典/选中解码路径（`resident_varchar_dictionary_cache.cpp`、
   `tqex_grouped_string_min_c_api`、`tqex_dense_dictionary_grouped_window_c_api`），
   并检查 `Title <> ''` 是否走了字符串变换的选中导出预算
   （`NativeSelectedVarcharByteBudget`，见 `prepared_multi_count_window_sql.cpp:372`）。
   需要 1.38x，属于"小改动 + 复测"级别。
3. **Q40 的键形**：4 个分组键里有 1 个 CASE 表达式产出的字符串。仓库已有
   `tqex_composite_group_key_c_api`、`tqex_string_case_c_api` 与
   `docs/benchmarks/2026-09-09-range-and-case-ab.json`、`2026-09-09-small-domain-range-case-sql.json`
   的 A/B 记录（focused 运行里 Q40 = 3.156ms / 4.418ms，reason 同为 `NUMERIC_FILTER_GRAPH_REPLAY`）。
   建议先按第 1 条把选择率下推到位，再决定是否需要单独的复合键内核 —— 现在 9.509ms 里
   有多少是 24 万个分组的哈希/排序成本，需要分段计时才能定。
4. **Q8 见 §2.C 第 2 条**（小域直方图），它需要的 2.67x 靠通用窗口路径很难拿到。

## 3. 逐条索引（20 条 FAIL）

| QID | 现象（native / duckdb / legacy ms） | 根因 | 建议动作 | 目标 |
| ---: | :--- | :--- | :--- | :--- |
| 1 | 0.751 / 0.524 / 1.918；无设备路径（`DEVICE_NOT_CUDA`） | §C 固定开销 + 元数据计数未走设备 | 先补固定开销分段；把 `COUNT(*)` 明确留在元数据路径并测量其真实成本 | ≤0.262ms（2.87x） |
| 2 | 4.099 / 0.977 / 1.962；14,174 行选择，eager 无 graph | §D 无 graph 的 eager 重放 + 固定开销 | P0 先测 phase；再合并为单 kernel 归约并开放 graph 捕获 | ≤0.488ms（8.39x） |
| 3 | 4.143 / 1.454 / 2.305；graph 命中仍 3.19ms compute | §D replay 包内含多次全量临时+多次读取 | 同上（融合 kernel 后 graph 才有意义） | ≤0.727ms（5.70x） |
| 4 | 6.431 / 1.333 / 1.751；单 AVG，graph 命中 5.88ms compute | §D 同上，且 cache 29.1MB（≈29B/行）说明有全量中间量 | 同上；顺带核对 cache 预留是否可缩小到 1 个标量累加器 | ≤0.667ms（9.65x） |
| 5 | 20.627 / 8.471 / 2.396；79,842 distinct | §D 无 graph + 通用 distinct | 走"字典发布 + 常驻 replay"（同 Q13/Q34 模式），并评估字典内存 | ≤1.198ms（17.22x） |
| 6 | 0.742 / 9.825 / 2.118；**native 13.3x 领先** | §A legacy 数值错误 | 判 (a) 后按 `BASELINE_UNSUPPORTED` 处理或修基线 | 无需优化引擎 |
| 7 | 0.928 / 0.935 / 1.995；已是存储级 MIN/MAX | §C 固定开销 | 同 Q1；先测固定开销构成 | ≤0.468ms（1.99x） |
| 8 | 1.833 / 1.375 / 3.304；过滤后仅 **5 组** | §C/§F 用通用窗口算 5 个计数 | 小域直方图物化（值域极小）或按值域直方图直出 | ≤0.688ms（2.67x） |
| 10 | 16.027 / 19.384 / 6.538；`SHAPE_ARITY`，无 graph | §E 快 pipeline（`GROUPED_DISTINCT_WINDOW_REPLAY`）未被准入 | P0 复现准入差异；细分 `SHAPE_ARITY` 拒绝原因 | ≤3.269ms（4.90x） |
| 17 | 1.646 / 13.936 / 7.882；**native 8.5x** | §A legacy payload 不匹配（Top-5 count 互不相等，非 tie 问题） | 判 (a)/(b)；建议改 Q18 式重算校验 | 无需优化引擎 |
| 18 | 3.049 / 12.659 / 7.145；**native 4.2x** | §A 同上（unordered LIMIT，本质不可比较） | 同上 | 无需优化引擎 |
| 19 | 2.132 / 25.887 / 12.176；**native 12.1x** | §A 同上 | 同上 | 无需优化引擎 |
| 20 | 1.314 / 0.697 / 3.141；**结果为 0 行** | §C 未用值域证明空集 | 值域/统计短路（复用 `ExactIntegralColumnRange`） | ≤0.348ms（3.77x） |
| 24 | 11.548 / 33.049 / 1254.755；**native 2.86x**，95 行匹配 | §A legacy payload 不在 95 行候选集内（非 tie 容量问题） | 判 (a)/(b)，优先修校验器 | 无需优化引擎 |
| 26 | 1.156 / 2.296 / 3.045；差 **8µs** | §C 固定开销 + 计时区间内含 cuda 同步 | 确认同步口径；再压固定开销 | ≤1.148ms（1.01x） |
| 30 | 8.477 / 8.941 / 26.226；90 个 SUM | §B 2.4–2.8ms 为 DuckDB 绑定固定成本 | 复测 `2ff0a79` affine 改写；口径决策 | ≤4.471ms（1.90x） |
| 38 | 3.906 / 12.402 / 5.672；26,185 组（`Title` 字符串键） | §F 过滤未下推；键形与 Q37/Q39 不同 | 对齐字符串字典/选中解码路径；选择常驻下推 | ≤2.836ms（1.38x） |
| 40 | 9.509 / 63.362 / 7.733；242,387 组，5 个键含 CASE | §F 通用复合键 + 过滤未下推 | 先下推选择；再评估复合键内核 | ≤3.866ms（2.46x） |
| 41 | 3.594 / 4.102 / 7.545；过滤后仅 50,112 行 | §F 5% 输入却慢于无过滤的 Q17 | 物化过滤后常驻选择，replay 只作用于该选择 | ≤2.051ms（1.75x） |
| 42 | 4.986 / 8.088 / 4.393；过滤后 56,737 行、**结果为空** | §F 同上 | 同上（空结果也可由值域提前判定） | ≤2.197ms（2.27x） |

## 4. 建议的实施顺序

**P0 —— 先让数据可信（不做这一步，后面全是盲改）**

1. **补齐分段计时**：把 `2ff0a79` 的 `TQEX_PREPARED_UNGROUPED_TRACE` 模式扩展到主路径的分段计时
   （DuckDB 规划 / lowering+准入 / resident 查表 / 算子初始化 / 执行 / 物化）。
   对 Q1、Q2、Q3、Q4、Q5、Q7、Q20、Q26、Q30 各跑一轮，拿到每段的 us 级数据。
2. **复现 Q2–Q5 的 2.3–8.7x 摆动**：同一仓库、同一数据库、同一次运行内重跑 3 轮，
   并在每轮记录 `reason / graph / cache` 与 GPU 时钟（`nvidia-smi --query-gpu=clocks.sm,temperature.gpu,power.draw`）。
   判据：若第 1 步显示增量落在 `event_wait` / `device_sync`，则更可能是等待而非内核；
   若落在 `replay_us`，则是内核/程序本身。
3. **准入可复现性**：复现 Q10 的 `GROUPED_DISTINCT_WINDOW_REPLAY` → `SHAPE_ARITY` 退化（§E），
   并在 `native_plan.cpp` 中细分 `SHAPE_ARITY` 的拒绝原因（可观测性）。
4. **验证口径**：完成 Q6/Q17/Q18/Q19/Q24 的 (a)/(b) 判定（§A），
   并在报告中把"基线不可用"与"未达标"分开统计。

**P1 —— 低风险快赢（预计能把 FAIL 从 20 降到 ~13）**

5. Q20 值域短路（3.77x 缺口，实现路径已存在）。
6. Q38 字符串键路径对齐（1.38x 缺口）。
7. Q41/Q42 过滤选择常驻下推（1.75x / 2.27x 缺口；同时是 Q40 的前置）。
8. Q26/Q7/Q1 的固定开销削减（先有第 1 步数据）。
9. Q30 复测 affine 改写效果，并提交口径决策。

**P2 —— 需要新内核或新物化**

10. Q2/Q3/Q4：单融合归约 kernel + 对带谓词形状开放 graph 捕获。
11. Q5：字典发布 + 常驻 replay（注意内存预算）。
12. Q40：复合键路径（先看第 7 条之后还剩多少）。
13. Q8：小域直方图物化。

**P3 —— 需要你先拍板**

14. Q2–Q5 的"结果缓存"（会改变 warm-replay 指标语义）。
15. 任何为单条 query 改 DuckDB 规划行为的做法（越界，且两边共享同一 binder）。

## 5. 每条改动请附带的验收证据

按本仓库既有要求（`AGENTS.md` + `Performance.md` 的 acceptance 定义），每条优化提交请给：

- native 中位数（2 warmup / 3 run 起，保留全部样本，不剔除离群点）＋ 该次运行的 `cuda_graph_reason`、
  `cuda_graph_captured/hit`、`aggregate_batch_cache_bytes`；
- 双基线比值（legacy Python + DuckDB CPU），并注明是否 **both-mode**（`tqex-gpu` 与 `tqex-hybrid`）；
- `cpu_fallback_executions=0`、`native_physical_children=0`、oracle 精确或落在已文档化的有界 tie 窗口内；
- device、query id、scale、oracle（`docs/benchmarks/` 里落一份 dated JSON，不要只留在 `.duckdb-tmp/`）；
- 回归范围：`make -C native test`；
  `pytest -q test/test_sql_cli.py test/test_duckdb_tqex_bridge.py`；
  `pytest -q test_workloads/TPCH/test_duckdb_execution_modes.py test_workloads/TPCH/test_duckdb_whole_query_execution.py`；
  改了 native C ABI 行为则补对应 `test_libtorch_*_c_api.py`；
- **新增**：针对本次问题的两条回归测试建议 —— (i) 准入稳定性测试（同一 SQL + 快照下
  `cuda_graph_reason` 必须一致）；(ii) Q20 式"值域证空"的正确性测试（含边界常量等于 min/max 的情形）。

## 6. 需要你决策的 5 个点

1. **本次 JSON 对应的构建是哪一个？** 文件时间 2026-09-20 10:54，而 `2ff0a79 优化` 的提交时间是 11:44、
   `physical_tqex_execution.cpp` mtime 是 11:23。如果这份数据是在**未提交的工作区**上跑的，
   那么它与 `2ff0a79` 的 affine 改写 / trace 的关系需要重新确认（否则 Q30 的复测结论会错位）。
2. **规划期是否计入 gate？** 计时从 `connection.execute(sql)` 开始（含 parse/bind/optimize），
   这对 Q1/Q7/Q30 这种"规划或固定开销主导"的查询是**结构性不利**（两边共享同一 binder）。
   是否接受"补充一个 exec-only 口径"？若不接受，请确认 Q1/Q30 属于"当前口径下不可能达标"并单独归档。
3. **是否允许"物化索引换时间"？** Q8/Q41/Q42/Q20 的方案都依赖把过滤结果（或值域直方图）常驻下来。
   这在只读不可变快照上是可证明正确的，但会显著增加 resident 内存（当前 Q41/Q42 已 120MB 量级）。
   请确认内存预算与该做法是否被接受。
4. **legacy 基线的 5 条如何处置？** 先做 (a)/(b) 判定；若确认基线错误，
   建议标 `BASELINE_UNSUPPORTED` 并把它们从"未达标"统计中分离，而不是为它们优化引擎。
5. **是否把"准入/计时可复现性"立为 P0 阻塞项？** 我的判断是必须 —— 当前 Q2–Q5 在两次运行间摆动
   2.3–8.7x、同一 SQL 的 pipeline 准入在多次记录间不一致，这两件事不解决，
   任何"优化前/优化后"的比较都不成立。

## 附录 A：本机可复现的测量（CPU 侧，无 GPU）

命令（在仓库根目录）：
```
.venv/bin/python - <<'PY'
import duckdb, time, statistics
con = duckdb.connect('test_workloads/TPCH/generate_data/clickbench-small-1000000.duckdb', read_only=True)
con.execute("set threads=8")
# 规划成本 vs 执行成本
rel = con.sql(sql); rel.fetchall()
PY
```

| 测量项 | 结果 |
| :--- | :--- |
| Q30 `con.sql()` 规划（1M 行，90 个 SUM） | **2.76 ms** |
| 同 90 个 SUM、数据源只有 1 行 | **2.41 ms** |
| 同 5 个 SUM、数据源只有 1 行 | 0.23 ms |
| Q1 / Q3 规划 | 0.11 / 0.15 ms |
| Q6 规划（供固定开销下界推算） | 0.29 ms |
| Q2 过滤后行数（`AdvEngineID<>0`） | 14,174 / 1,000,000 |
| Q5 `COUNT(DISTINCT UserID)` | 79,842 |
| Q6 `COUNT(DISTINCT SearchPhrase)` | **18,315**（legacy 与此不一致） |
| Q8 分组数 | 5 |
| Q10 分组数 | 1,242 |
| Q17 分组数 | 98,484（Top-5 count = 1303/949/893/876/695，**无并列**） |
| Q19 分组数 | 387,401 |
| Q20 命中行数 | **0** |
| Q24 命中行数（`URL LIKE '%google%'`） | 95 |
| Q38 过滤后行数 / 分组数 | 370,550 / 26,185 |
| Q40 过滤后行数 / 分组数 | 406,063 / **242,387** |
| Q41 过滤后行数 | 50,112 |
| Q42 过滤后行数 / 分组数 | 56,737 / 7,006（结果 0 行） |

## 附录 B：本次运行的完整逐条数据（20 条 FAIL）

| QID | native ms | duckdb ms | legacy ms | sp_legacy | sp_duckdb | status | reason | graph | cache MB | compute µs |
| ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- | :--- | ---: | ---: |
| 1 | 0.751 | 0.524 | 1.918 | 2.554 | 0.698 | FAIL | DEVICE_NOT_CUDA | ✗ | 0.0 | 0.0 |
| 2 | 4.099 | 0.977 | 1.962 | 0.479 | 0.238 | FAIL | SHAPE_NOT_GROUPED_TOPN | ✗ | 10.0 | 3339.4 |
| 3 | 4.143 | 1.454 | 2.305 | 0.556 | 0.351 | FAIL | PREPARED_UNGROUPED_AGGREGATE_REPLAY | ✓ | 39.1 | 3193.5 |
| 4 | 6.431 | 1.333 | 1.751 | 0.272 | 0.207 | FAIL | PREPARED_UNGROUPED_AGGREGATE_REPLAY | ✓ | 29.1 | 5880.1 |
| 5 | 20.627 | 8.471 | 2.396 | 0.116 | 0.411 | FAIL | SHAPE_NOT_GROUPED_TOPN | ✗ | 10.0 | 19819.8 |
| 6 | 0.742 | 9.825 | 2.118 | — | 13.250 | FAIL | SHAPE_NOT_GROUPED_TOPN | ✗ | 0.0 | 1.2 |
| 7 | 0.928 | 0.935 | 1.995 | 2.150 | 1.007 | FAIL | SHAPE_NOT_GROUPED_TOPN | ✗ | 0.0 | 0.0 |
| 8 | 1.833 | 1.375 | 3.304 | 1.803 | 0.750 | FAIL | PREPARED_COUNT_WINDOW_REPLAY | ✓ | 67.1 | 0.0 |
| 10 | 16.027 | 19.384 | 6.538 | 0.408 | 1.209 | FAIL | SHAPE_ARITY | ✗ | 37.0 | 0.0 |
| 17 | 1.646 | 13.936 | 7.882 | — | 8.469 | FAIL | PREPARED_MULTI_COUNT_WINDOW_REPLAY | ✓ | 80.1 | 0.0 |
| 18 | 3.049 | 12.659 | 7.145 | — | 4.152 | FAIL | SHAPE_ARITY | ✗ | 23.0 | 0.0 |
| 19 | 2.132 | 25.887 | 12.176 | — | 12.142 | FAIL | PREPARED_MULTI_COUNT_WINDOW_REPLAY | ✓ | 122.9 | 0.0 |
| 20 | 1.314 | 0.697 | 3.141 | 2.390 | 0.530 | FAIL | NUMERIC_FILTER_GRAPH_REPLAY | ✓ | 33.1 | 0.0 |
| 24 | 11.548 | 33.049 | 1254.755 | — | 2.862 | FAIL | SHAPE_NOT_GROUPED_TOPN | ✗ | 38.0 | 0.0 |
| 26 | 1.156 | 2.296 | 3.045 | 2.633 | 1.986 | FAIL | ROW_TOPN_WINDOW_REPLAY | ✓ | 36.3 | 0.0 |
| 30 | 8.477 | 8.941 | 26.226 | 3.094 | 1.055 | FAIL | PREPARED_UNGROUPED_AGGREGATE_REPLAY | ✓ | 21.1 | 317.6 |
| 38 | 3.906 | 12.402 | 5.672 | 1.452 | 3.175 | FAIL | PREPARED_COUNT_WINDOW_REPLAY | ✓ | 101.4 | 0.0 |
| 40 | 9.509 | 63.362 | 7.733 | 0.813 | 6.663 | FAIL | NUMERIC_FILTER_GRAPH_REPLAY | ✓ | 74.7 | 0.0 |
| 41 | 3.594 | 4.102 | 7.545 | 2.100 | 1.142 | FAIL | PREPARED_MULTI_COUNT_WINDOW_REPLAY | ✓ | 120.4 | 0.0 |
| 42 | 4.986 | 8.088 | 4.393 | 0.881 | 1.622 | FAIL | PREPARED_MULTI_COUNT_WINDOW_REPLAY | ✓ | 119.9 | 0.0 |

（43 条全量数据见 `clickbench-1m-gpu.json`；`native_scan_time_ns`、`native_append_time_ns`、
`stage_scan_cache_*`、`joined_result_cache_*` 在 native 与 legacy 两侧 **43/43 全为 0/false**，
即当前工作负载下这 6 个字段没有产生任何信息，属于观测盲区，建议在 P0 一并明确其语义或删除。）
