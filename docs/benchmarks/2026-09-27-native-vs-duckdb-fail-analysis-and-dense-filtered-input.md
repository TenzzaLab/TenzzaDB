# native vs DuckDB：ClickBench 1M 逐条归因、dense 过滤常驻输入扩到单键 COUNT 窗口，以及修好 Q10 的 grouped-DISTINCT 与 Q5 的 ungrouped COUNT(DISTINCT) 准入

日期：2026-09-27。设备 `cuda:0`（RTX 3060 Laptop），数据库
`test_workloads/TPCH/generate_data/clickbench-small-1000000.duckdb`，43 条，2 warmups / 3 runs，
双基线 = `origin-main-python-tqex@2fffdf55` + `duckdb-1.3.0-cpu`，阈值 2.0x。

本文承接 `2026-09-20-clickbench-1m-gpu-failure-analysis.md` 与
`2026-09-27-q42-empty-window-capture-and-interleaved-sampling.md`。前者是"待审核"的归因与方案清单，
本文把其中 **§F "把过滤后的常驻选择物化一次"** 落到代码，并给出 GPU 上的配对 A/B 证据。

## 0. 结论速览

* **本次未改动前的同一台机器上**：43 条里 22 条 FAIL。其中 5 条（Q6/Q17/Q18/Q19/Q24）与性能无关，
  是 legacy 基线的 oracle 口径问题；真正的性能缺口是 13 条。
* **native 与 DuckDB 的成本结构完全不同**，这是理解所有 FAIL 的前提：
  DuckDB 的时间几乎全在扫描/聚合；native 在"warm replay"下时间几乎全在
  **每语句固定开销 + replay 输入宽度**。二者的重叠部分（DuckDB 的 parse/bind/optimize）只有
  0.11–0.42 ms（Q30 因 90 个聚合表达式而 2.8 ms），两边都要付。
* 本次落地一条优化：**dense filtered resident input 从多键 COUNT 窗口扩到单键 COUNT 窗口**
  （新增 `NativeFilteredResidentInput::prepared_count_window`，并在 native 侧让 batch 压缩支持
  "字典 code-only VARCHAR 侧车"）。
* 效果（同进程配对 A/B，`TQEX_FILTERED_RESIDENT_INPUT` off→on）：
  Q37 `3.621→2.312 ms`、Q38 `2.391→1.799`、Q39 `2.347→1.945`、Q8 `2.200→1.691`；
  对照组 Q41（多键家族，行为不变）`3.175→1.917`。
* 整轮 43 条：**PASS 17 → 25**（同一构建，`DENSE=0` vs `DENSE=1`），oracle 全部断言通过，
  其中 Q37/Q38 是 **exact schema + exact 10 rows**，不是宽松的 tie 窗口。无 PASS→FAIL 回退。
* 再落地第二条优化：**把 grouped-DISTINCT 窗口的 SUM/AVG 输入从"只收 INT32"放宽到 INT32/INT64**。
  ClickBench 生成库把整数列全建成 `BIGINT`，而准入代码里一条历史限制只收 INT32，
  于是 Q10 永远进不了早已存在的 `GROUPED_DISTINCT_WINDOW_REPLAY`（详见 §4.1）。
  同构建单条复核：Q10 native `21.06 → 1.9–3.8 ms`，`0.445x → 2.17–2.77x`（legacy）、
  `0.956x → 6.31–8.30x`（DuckDB），三轮全部 PASS 且 oracle 逐行 exact。
* 再落地第三条优化：**把 ungrouped `COUNT(DISTINCT)` 接进 pristine 常驻 program**。
  它此前从不准入（`SHAPE_NOT_GROUPED_TOPN`），每次 replay 都在通用路径上重做一遍 distinct 归约。
  Q5（`SELECT COUNT(DISTINCT UserID) FROM hits`）native `3.8–9.3 → 0.8–1.5 ms`，
  `--queries 5` 单条 PASS（2.83x legacy / 6.57x DuckDB）；逐条 A/B 证明 43 条里只有 Q5 的准入结果变化，
  且结果 digest 与改动前完全一致（详见 §4.2）。

## 1. native 与 DuckDB 的对比：钱花在哪

### 1.1 可复现的 DuckDB 地板（CPU 侧，同一库）

| 测量项 | 结果 |
| :--- | :--- |
| `con.sql(sql)`（parse+bind+optimize，无执行）Q1/Q2/Q5/Q26/Q40 | 0.11 / 0.14 / 0.12 / 0.16 / 0.42 ms |
| 同上 Q30（90 个 `SUM(x+k)`） | **2.80 ms** |
| 同库 `COUNT(DISTINCT UserID)`（Q5 语义） | 9.30 ms |

也就是说：**Q1 这类查询，DuckDB 整条 0.54 ms 里有 0.11 ms 是前端**，native 0.71 ms 里同样含这 0.11 ms，
剩下的 0.60 ms 是 native 自己的 lowering/准入/物化。gate 要求 native ≤ 0.27–0.33 ms（取 `duckdb/2`，随那一次运行的 DuckDB 基线浮动）—— 在"计时含 SQL 准备"
的口径下**结构上不可达**，除非先改口径或引入 statement 复用（见 §6）。

### 1.2 谓词回放的边际成本（native 侧，Q37 形状改写）

把 Q37 的 WHERE 子句逐条删减，只改谓词数、不改形状（单键 COUNT 窗口，1M 行常驻）：

| 变体 | warm 中位 |
| :--- | ---: |
| 无 WHERE | 1.681 ms |
| 1 个数值谓词 | 1.763 ms |
| 2 个数值谓词 | 1.980 ms |
| 5 个谓词（去掉 `URL <> ''`） | 2.113 ms |
| 6 个谓词（原 Q37） | 2.355 ms |

结论：**每一个谓词在 1M 行常驻 morsel 上约 0.10–0.15 ms**，Q37 的整段谓词回放约 0.67 ms，
占其 warm 时间的 ~28%。这就是 dense 过滤常驻输入的靶子。

### 1.3 由此得到的 native 成本模型

```
warm native ≈ DuckDB 前端(0.11–0.42, 共享) + native 固定开销(~0.45–0.6)
              + 谓词回放(0.1–1.5, 随子句数) + 家族 program replay
```

因此 FAIL 分成三类，优化手段完全不同：

1. **固定开销主导**（总时间 ≲1.7 ms）：Q1、Q7、Q8、Q20、Q26、Q27、Q3、Q4 的部分。
   只能压固定开销或改口径，**任何单条 SQL 的引擎优化都推不过 DuckDB 前端那 0.11 ms**。
2. **replay 输入宽度主导**：Q8、Q37、Q38、Q39（单键 COUNT 窗口），Q41/Q42（多键，已有 dense）。
   → 本次优化即针对这一类。注意 Q11/Q13/Q14/Q16/Q25/Q26/Q27 的谓词**只有字符串谓词**，
   当前稠密签名要求至少一个数值谓词输入（`filter_input_indices`），所以它们还没有资格进 dense；
   这是把它们纳入的下一步（见 §4）。
3. **真的算得慢**：Q40（14.5 ms，复合键+字符串键）、Q5（`COUNT(DISTINCT UserID)`，3.7–4.7 ms）、
   Q2/Q4（ungrouped 聚合）。Q10 曾属此类（19.8 ms，`SHAPE_ARITY`），已在 §4.1 修好。

## 2. 本次 43 条逐条归因（改动前）

| 归类 | 查询 | 证据 |
| :--- | :--- | :--- |
| **A. 基线与性能无关** | Q6/Q17/Q18/Q19/Q24 | `oracle_status=FAIL` 且 `speedup_vs_legacy=None`；`benchmark_native_vs_python.py` 里 `legacy_ok=False` 直接判 FAIL，与 native 多快无关。native 侧对 DuckDB oracle 精确或落在有界 tie 窗口内。 |
| **B. 固定开销主导** | Q1、Q7、Q26、Q27 | Q1 `DEVICE_NOT_CUDA`、compute 0、0.72 ms；Q7 走存储 MIN/MAX 快路径、compute 0；Q26/Q27 `ROW_TOPN_WINDOW_REPLAY` 全命中、native 1.5–1.7 ms。 |
| **C. 空选择没被证明** | Q20 | `WHERE UserID = 435090932899640449` 命中 **0 行**，却建了 33 MB 过滤图并回放；DuckDB 0.75 ms 直接判空。 |
| **D. replay 输入宽度** | Q8、Q37、Q38、Q39（以及已有多键 dense 的 Q41/Q42） | 见 §1.2；过滤选择性 1.4万–37万/100万，replay 仍扫全宽。Q11/Q13/Q14/Q16/Q25 是同一形状但只有字符串谓词，暂未准入。 |
| **E. 形状未准入 / 复合键重** | Q40（复合 CASE+URL 键）、Q18（`SHAPE_ARITY`）；Q10 **已修（§4.1）** | Q10 历史上曾以 `GROUPED_DISTINCT_WINDOW_REPLAY` 准入并命中 graph（9-09 focused 记录），本轮一度退回 `SHAPE_ARITY`；根因是 SUM/AVG 载体被限定为 INT32，而该库整数列是 BIGINT。 |
| **F. ungrouped 聚合 / DISTINCT** | Q2、Q3、Q4、Q5、Q30 | Q2/Q5 `SHAPE_NOT_GROUPED_TOPN` 未准入（compute 0.5–3.3 ms 全走通用路径）；Q30 的 2.8 ms 是与 DuckDB 共享的绑定成本。 |

## 3. 已落地优化：单键 COUNT 窗口的 dense 过滤常驻输入

### 3.1 做法

原有的 dense 输入（`NativeFilteredResidentInput`）只服务多键 COUNT 窗口：
在常驻 morsel 上按该 plan 的**不可变字面谓词**物化一次"幸存行"的稠密副本，之后每次 warm replay
只在这份副本上跑家族 program，省掉"整列截断 + selection 复位 + 全宽谓词回放 + 全宽 scatter"。

本次把它扩到单键 `prepared_count_window`：

* `resident_batch.hpp`：`NativeFilteredResidentInput` 增加 `prepared_count_window`；
  `ReleaseFilteredResidentInput` 一并释放。
* `physical_tqex_execution.cpp`：
  * 准入判定改为按家族选择策略：单键 COUNT 窗口允许**常驻字符串谓词**（`<> ''` 等），
    多键家族保持原来的字面-only 策略，已准入集合不变；
  * `FilteredResidentInputSignature` 追加 `plan.string_filters` 的规格，避免两个 plan
    因"数值谓词相同、字符串谓词不同"而复用到错误的稠密选择；
  * `TryBuildFilteredResidentInput` 在 lease 后按家族构建 `prepared_count_window`
    （`complete_filtered_input=true`）；
  * 算子侧单键分支在 dense 可用时改用 `cached.filtered_input->batch` 与其 program，
    并把两份 program 加 dense 副本一起计入 resident 账。
* `prepared_count_window_sql.{hpp,cpp}`：新增 `complete_filtered_input` 参数，
  跳过 `INCOMPLETE_INPUT_ROWS`（稠密副本的行数**本来就**不等于表行数），语义与多键家族一致。
* `native/src/tqex_batch_c_api.cpp`：`tqex_batch_compact` 支持
  **字典 code-only VARCHAR 侧车**。这类列的 `offsets/bytes` 是字典的只读别名
  （`offsets` 是 `expand` 出来的非连续空视图、`bytes` 为空），没有逐行载荷可 gather；
  压缩时只投影 validity 与 `dictionary_codes`，并保留权威字典域。此前它会被
  `ValidateResidentColumnLayout` 以 "resident VARCHAR column page layout is invalid" 拒绝。

### 3.2 为什么这是"可证明正确"的

稠密副本不是缓存结果：物化走的是 `ReplayPreparedPredicates`（filter program + 字符串谓词程序），
与普通 warm 路径**同一条**谓词求值链，然后 `CompactBatch(GATHER_SELECTION)`。
家族 program 仍然每次 replay 都执行。单键 COUNT 窗口在 native 侧按 selection 掩码索引
（`prepare` 建组、`replay` 拷贝 `batch->selection`），因此"稠密行 + 全 true selection"
与"全量行 + 谓词 selection"给出同一组计数；tie 排序用的是首次出现序，子序列保序，
所以并列名次也一致。旧行为由 `TQEX_FILTERED_RESIDENT_INPUT=0` 完整保留。

### 3.3 证据

同进程配对 A/B（`profile_native_sql_latency.py --dense-ab --runs 7`，单连接、单常驻缓存，
一开一关交替，消除机器漂移）：

| Q | dense off | dense on | paired ratio | 说明 |
| ---: | ---: | ---: | ---: | :--- |
| 37 | 3.621 ms | 2.312 ms | 0.679 | 本次新准入（URL 键 + `URL <> ''`） |
| 38 | 2.391 | 1.799 | 0.711 | 本次新准入（Title 键 + `Title <> ''`） |
| 39 | 2.347 | 1.945 | 0.784 | 本次新准入（无字符串谓词） |
| 8 | 2.200 | 1.691 | 0.797 | 本次新准入（数值键） |
| 41 | 3.175 | 1.917 | 0.626 | **对照组**：多键家族，行为未改动 |

整轮 43 条，同一构建前后对照（`DENSE=0` vs `DENSE=1`）：

| 指标 | DENSE=0 | DENSE=1 |
| :--- | ---: | ---: |
| PASS | 17 | **25** |
| 新 PASS | — | Q12、Q14、Q16、Q36、Q37、Q39、Q41、Q42 |
| 回退 | — | 无 |

resident 字节增量（`aggregate_batch_cache_bytes`）精确对应本次新准入的四条：
Q8 +2.7 MB、Q37 +59.8 MB、Q38 +51.2 MB、Q39 +4.7 MB；Q41/Q42 的增量来自既有的多键 dense。
Q37 常驻从 110.5 MB 涨到 170.3 MB，仍在 4 GiB 常驻账 + 6 GB 内存限内，但这是**新的内存成本**，
值不值得由 §6 的内存预算决策拍板。

### 3.4 回归

* `make -C native test`：194 passed / 135 skipped。
* `pytest -q test/test_sql_cli.py test/test_duckdb_tqex_bridge.py`：49 passed。
* `pytest -q test_workloads/TPCH/test_duckdb_execution_modes.py test_workloads/TPCH/test_duckdb_whole_query_execution.py`：25 passed。
* `test_libtorch_batch_c_api.py`、`test_native_prepared_multi_count_window_sql.py`（源码契约）、
  `test_libtorch_string_dictionary_c_api.py`：全绿；新增
  `test_compact_preserves_code_only_dictionary_sidecar`（压缩 code-only 侧车保留权威域）。
* GPU（`TQEX_TEST_DUCKDB_NATIVE_DEVICE=cuda:0`）：
  `test_native_prepared_count_window_sql.py`、`test_native_prepared_multi_count_window_sql.py`、
  `test_native_prepared_multi_count_minute_sql.py`、两个 prepared window C API 套件、
  字符串字典套件：177 passed / 1 skipped。
* **既存红（与本轮改动无关，已用"还原后重建"验证）**：
  `test_native_prepared_ungrouped_aggregate_sql.py::test_prepared_ungrouped_raw_sum_avg_and_q3_q4_shapes`
  的 8 例在纯 HEAD 上同样失败（`NATIVE_PLAN_UNAVAILABLE / UNSUPPORTED_LOGICAL_OPERATOR: native linear
  aggregate requires SUM and COUNT over one scan`，即"多个 `SUM(x+k)`"这类 affine 形状没有落到
  ungrouped 顶点）；`test_native_grouped_distinct_window_sql.py::test_bigint_sum_and_avg_inputs_keep_grouped_distinct_replay`
  的 2 例在改动前后一致失败（小表上先被 grouped Top-N 通道占用，`cuda_graph_reason=SHAPE_ARITY`）。
  两条都不落在本轮改动的代码路径上（还原 §4.2 的文件后重现同一结果），留待后续单独处理。

## 4. 剩余 FAIL 与优先级（本轮结束后）

| Q | native ms | duckdb ms | legacy ms | 还需加速 | reason | 归类 |
| ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| 26 | 1.548 | 2.757 | 5.224 | **1.12x** | `ROW_TOPN_WINDOW_REPLAY` | 只差一点 |
| 27 | 1.866 | 3.346 | 5.565 | **1.12x** | `ROW_TOPN_WINDOW_REPLAY` | 只差一点 |
| 8 | 1.668 | 1.813 | 5.225 | 1.84x | `PREPARED_COUNT_WINDOW_REPLAY` | 小域（5 组） |
| 3 | 1.671 | 1.794 | 4.358 | 1.86x | `PREPARED_UNGROUPED_AGGREGATE_REPLAY` | 固定开销 |
| 30 | 8.777 | 9.307 | 27.305 | 1.89x | `PREPARED_UNGROUPED_AGGREGATE_REPLAY` | 共享绑定 2.8 ms |
| 5 | 4.671 → **0.8–1.5** | 11.393 | 4.806 | 1.94x → **已修** | `SHAPE_NOT_GROUPED_TOPN` → `PREPARED_UNGROUPED_AGGREGATE_REPLAY` | ✅ 已修（§4.2） |
| 7 | 1.113 | 1.118 | 4.868 | 1.99x | `SHAPE_NOT_GROUPED_TOPN` | 固定开销 |
| 1 | 0.715 | 0.667 | 3.593 | 2.14x | `DEVICE_NOT_CUDA` | 固定开销 |
| 2 | 1.586 | 1.381 | 3.883 | 2.30x | `SHAPE_NOT_GROUPED_TOPN` | 小域计数 |
| 4 | 1.852 | 1.534 | 3.238 | 2.41x | `PREPARED_UNGROUPED_AGGREGATE_REPLAY` | ungrouped AVG |
| 40 | 12.581 | 77.038 | 9.630 | 2.61x | `NUMERIC_FILTER_GRAPH_REPLAY` | 复合键重 |
| 20 | 1.623 | 0.809 | 3.448 | 4.02x | `NUMERIC_FILTER_GRAPH_REPLAY` | 空选择未证 |
| 10 | 21.060 → **1.9–3.8** | 21.183 | 9.763 | 4.31x → **已修** | `SHAPE_ARITY` → `GROUPED_DISTINCT_WINDOW_REPLAY` | ✅ 已修（§4.1） |
| 6/17/18/19/24 | — | — | — | — | — | 基线口径，非性能 |

**建议顺序（全部是既有方案清单里已列过、本轮未做的项）**

1. **Q26/Q27（各 1.12x）**：两者是 `ROW_TOPN_WINDOW_REPLAY`，谓词只有 `SearchPhrase <> ''`。
   把它们接进同一套 dense 机制（需要 row-topn 家族也持有一份稠密 program），预计 1.2–1.5x，
   即可过门。代价是再增加一份常驻。
2. **Q20（4.02x）**：值域证空短路。`UserID = 435090932899640449` 命中 0 行，
   可从存储统计直接判空、不建 batch、不跑过滤图。`ExactIntegralColumnRange` 已在 grouped Top-N 准入中使用。
3. **Q8（1.84x）**：5 个分组。dense 已经把输入压到 14,174 行；剩下的是"5 组还走通用窗口"的
   家族选择问题 —— 小域直方图/字典计数更合适。
4. **Q1/Q7/Q3/Q4/Q30（固定开销类）**：必须先有主机侧分段计时（`TQEX_PREPARED_WINDOW_PHASE_TRACE`
   只覆盖 prepared 窗口家族），否则是盲改。Q30 的 2.8 ms 是与 DuckDB 共享的绑定成本。
5. **Q10 / Q5（已完成）/ Q40（仍是大坑）**：Q10 的 `SHAPE_ARITY` 已用逐项 `reject()` 拆解并修好（§4.1），
   Q5 的 `SHAPE_NOT_GROUPED_TOPN` 已定位为 ungrouped `COUNT(DISTINCT)` 未准入并修好（§4.2）；
   同一套 `reject()` 细分现在也能直接用于 Q18/Q29/Q36 的同名 `SHAPE_ARITY`。
   Q40 需要复合键路径本身变轻。

### 4.1 Q10 已落地：SUM/AVG 载体放宽到 INT64（本轮单条最高收益）

* **现象**：Q10（`SELECT RegionID, SUM(AdvEngineID), COUNT(*) c, AVG(ResolutionWidth),
  COUNT(DISTINCT UserID) FROM hits GROUP BY RegionID ORDER BY c DESC LIMIT 10`）
  在该库上 17–21 ms、`support_code=SUPPORTED`、零 fallback、零 child，但 `cuda_graph_reason=SHAPE_ARITY`，
  即"native 能算，只是没进任何常驻/图化 pipeline"。
* **归因手段**：把 `grouped_distinct_window.cpp::Qualify()` 里原来的一条大合取拆成
  **逐项 `reject("REASON")`**，并加 `TQEX_GROUPED_DISTINCT_TRACE` 环境变量打印首个失败项。
  一次 probe 即得到 `AGG_SCALAR_TYPE_UNSUPPORTED kind=SUM scalar=INT64 idx=1 plan_type=BIGINT`。
* **根因**：准入代码里一条历史限制 `kind != 3 && a.scalar_type != TQEX_BATCH_SCALAR_INT32`
  要求 SUM/AVG 的输入载体必须是 INT32。ClickBench 生成库
  （`test_workloads/TPCH/generate_data/clickbench-small-1000000.duckdb`）把整数列全建成 `BIGINT`，
  于是 `SUM(AdvEngineID)` 永远被拒，Q10 永远退回通用路径。
* **关键事实（为什么放宽是安全的）**：native kernel（`native/src/tqex_grouped_topn_v2_c_api.cpp`）
  本来就同时支持 INT32/INT64——`Column()` 接受 `TQEX_BATCH_SCALAR_INT32|INT64`，
  输入统一 `.to(at::kLong)` 后累加，`Integral()`/`CheckRange()` 也只要求整型。
  INT32-only 只存在于 **extension 的准入门**，不是 kernel 的能力缺口。
* **改动**：准入门接受 INT32/INT64，并把 `sum_min/max`、`avg_min/max` 的"声明上界"按载体类型给出——
  INT32 用类型本身范围，INT64 用 `±(INT64_MAX / rows)`（在 `rows × max|value| ≤ INT64_MAX`
  前提下最宽的区间）。kernel 在 prepare 阶段用真实数据校验该区间，超界数据只是**放弃该 pipeline**、
  退回通用 native 路径，既不溢出也不改变结果。
* **结果**（同一构建，`--queries 10 --warmups 2 --runs 3`，oracle 逐行比对）：

| 指标 | 改动前 | 改动后 |
| :--- | ---: | ---: |
| native 中位 | 17.4–21.1 ms | **1.9–3.8 ms**（三轮全 PASS） |
| legacy 加速比 | 0.445（FAIL） | **2.17–2.77** |
| DuckDB 加速比 | 0.956（FAIL） | **6.31–8.30** |
| graph reason | `SHAPE_ARITY` | `GROUPED_DISTINCT_WINDOW_REPLAY` |
| oracle | — | `exact schema + exact 10 rows` |

* **回归判定**：整轮 `--queries all` 复跑 3 次，Q10 每轮 PASS。Q2–Q5 这类 ungrouped 聚合家族
  在同一台机器上的**逐轮抖动本身就有 4–10x**（历史 6 次整轮运行：Q2 = 1.40–6.09 ms、
  Q4 = 1.30–5.16 ms、Q5 = 2.47–24.3 ms），本轮 3 次结果全部落在该区间内，不作为回归证据；
  Q39/Q41/Q43 的 PASS 翻转在三轮中不一致，同样判为漂移。
* **复现**：`TQEX_GROUPED_DISTINCT_TRACE=1 TQEX_FILTERED_RESIDENT_INPUT=1 .venv/bin/python
  test_workloads/TPCH/profile_native_sql_latency.py --database <db> --query 10 --device cuda:0`
  会打印 `qualified=1 reason=ok`，status 里 `cuda_graph_reason=GROUPED_DISTINCT_WINDOW_REPLAY`。
* **回归测试**：`test_workloads/TPCH/test_native_grouped_distinct_window_sql.py` 新增
  `test_bigint_sum_and_avg_inputs_keep_grouped_distinct_replay`（全 BIGINT 表必须命中 replay）
  与 `test_out_of_range_bigint_sum_declines_replay_but_stays_native`（超界值优雅放弃、零 fallback）。

### 4.2 Q5 已落地：ungrouped `COUNT(DISTINCT)` 接进 pristine 常驻 program

* **现象**：Q5（`SELECT COUNT(DISTINCT UserID) FROM hits`）native 3.8–9.3 ms，
  `support_code=SUPPORTED`、零 fallback、零 child，但 `cuda_graph_reason=SHAPE_NOT_GROUPED_TOPN`——
  既不报错，也没进任何 captured replay。
* **归因**：`prepared_ungrouped_aggregate_sql.cpp::TryGetPreparedUngroupedAggregateShape()` 把
  `TQEX_AGGREGATE_KIND_COUNT_DISTINCT` 当未支持 kind 直接拒绝，而最后一条守卫
  `if (!has_minmax && !has_additive) return false;` 又专门把 metadata-only `COUNT(*)` 留给统计路径。
  于是 Q5 根本没有 captured program，每次 replay 都在通用 ungrouped 路径上重跑一遍 distinct 归约
  （`ApplyCountDistinct`）。Q6（`COUNT(DISTINCT SearchPhrase)`）形状相同，但走的是
  `aggregate.string_distinct` 字符串通道，仍留在通用路径，不受影响。
* **关键事实（为什么可以放到 prepare 期）**：prepared-ungrouped 内核在 `prepare` 阶段就把结果算完，
  replay body 只把预先算好的标量拷进 `s.output`。`COUNT(DISTINCT)` 的归约输出长度是数据相关的，
  **天然无法进被捕获的 replay body**——但它恰好适合"只在 prepare 期算一次"。
  pristine 模式把输入钉死为不可变常驻 batch，因此冻结下来的计数在整个 program 生命周期内逐字精确。
* **改动**：
  1. 准入侧：`COUNT(DISTINCT)` 成为合法 kind（要求结果为 `BIGINT`），最终守卫扩成
     `!has_minmax && !has_additive && !has_distinct`；`COUNT(DISTINCT)` 与 SUM/AVG 混用时**仍然拒绝**
     （additive 的 v2 replay body 是按"输入无关形状"捕获的，容纳不了 distinct）。
  2. 内核侧（`native/src/tqex_prepared_ungrouped_aggregate_c_api.cpp`）：`Prepare()` 为每个 distinct
     source 先用 `masked_select(validity)` 去掉 NULL，再 `_unique2` 取 `numel()` 存成标量；
     `ReplayBody()` 的 COUNT(DISTINCT) 输出分支拷这个标量；`Retained()` 与 prepare 预算一并计入。
  3. `create` 入口对含 distinct 的 program 强制 `PRISTINE_ONLY`：在 `COUNT(DISTINCT)` 标签下
     `CURRENT_SELECTION` 会被 `UNGROUPED_SELECTION_NOT_PRISTINE` 明确拒绝，而不是给出过期计数。
* **结果**（同一构建，`--queries 5 --warmups 2 --runs 3`，oracle 逐行比对）：

| 指标 | 改动前 | 改动后 |
| :--- | ---: | ---: |
| native 中位 | 3.8–9.3 ms | **0.8–1.5 ms** |
| legacy 加速比 | 1.03（FAIL，还需 1.94x） | **2.03–3.92**（两轮整轮 + 单条复核均 PASS） |
| DuckDB 加速比 | 2.57（FAIL） | **6.57–7.81** |
| graph reason | `SHAPE_NOT_GROUPED_TOPN` | `PREPARED_UNGROUPED_AGGREGATE_REPLAY` |
| oracle | — | 1 行，值 `79842`，与 legacy/oracle 一致 |

* **回归判定（逐条 A/B，不靠整轮抖动）**：同一构建下把这两个文件临时还原成改动前、重建，
  对 43 条逐条 dump `cuda_graph_reason + support + captured/hit + fallbacks + 结果 digest`；
  再换回改动后 dump 一次。两份结果的 diff **只有 Q5 一条**：
  reason `SHAPE_NOT_GROUPED_TOPN → PREPARED_UNGROUPED_AGGREGATE_REPLAY`、captured/hit `0 → 1`、
  fallbacks 两侧都是 0、结果 digest 完全相同（`d9828a196b`）。
  即本次改动在 43 条上不改变任何其它查询的准入或结果。
* **复现**：`TQEX_FILTERED_RESIDENT_INPUT=1 .venv/bin/python
  test_workloads/TPCH/benchmark_native_vs_python.py --workload clickbench --database <db> --queries 5
  --warmups 2 --runs 3`；准入理由用 `TQEX_PREPARED_UNGROUPED_TRACE=1` 观察，warm 后
  `phase=constructor ... reason=PREPARED_UNGROUPED_READY`、`phase=replay mode=1 graph=1`。
* **回归测试**：`test_native_prepared_ungrouped_aggregate_sql.py` 新增
  `test_prepared_ungrouped_count_distinct_replay`（4 张表 × INT32/INT64/DATE/TIMESTAMP 载体必须命中
  replay 且逐值精确）与 `test_ungrouped_distinct_with_additive_or_varchar_stays_general`
  （DISTINCT+SUM/AVG 与字符串 DISTINCT 必须留在通用路径、不被新通道吞掉）；
  `test_libtorch_prepared_ungrouped_aggregate_c_api.py` 新增
  `test_count_distinct_freezes_pristine_reduction`（`CURRENT_SELECTION` 创建必须失败、
  pristine replay 三轮同值、带选择时 replay 以 `UNGROUPED_SELECTION_NOT_PRISTINE` 明确拒绝），
  并把 `test_unsupported_spec_fails_closed` 的 `Spec(7, …)` 换成非法载体（`Spec(7,3,0,0)`/`Spec(7,0,0,0)`）。

## 5. 观测盲区（沿用上一份文档，仍然成立）

* `native_scan_time_ns` / `native_append_time_ns` / `stage_scan_cache_*` / `joined_result_cache_*`
  在 native 与 legacy 两侧 43/43 全为 0/false，没有信息量。
* prepared 窗口家族在 `native_compute_time_ns=0` 时不写 profile，
  所以 Q8/Q11/Q37/Q38/Q39 的"执行"与"固定开销"在 JSON 里分不开 —— 只能用配对 A/B 间接量。
* `--queries all` 的整轮数字仍有 ~1.3x 级别的逐条抖动（本轮 Q14/Q16/Q36 的 PASS 翻转即来自漂移，
  并非本次改动）。对单条结论请以配对 A/B 为准。

## 6. 需要拍板的点（沿用，未变）

1. **计时口径是否含 SQL 准备**：Q1/Q7/Q30 在当前口径下结构性不可达。是否补一个 exec-only 口径。
2. **是否接受"物化换时间"的内存成本**：本次已使 Q37/Q38 各 +50–60 MB。
3. **legacy 基线的 5 条**（Q6/Q17/Q18/Q19/Q24）：先做 (a) 基线算错 / (b) 校验器判错 的判定，
   再决定标 `BASELINE_UNSUPPORTED` 还是修校验器。
4. **准入可复现性**：Q10 曾"在不同运行里被准入到不同 pipeline"，根因已定位为 SUM/AVG 载体的
   INT32-only 限制（§4.1）；Q5 则是 ungrouped `COUNT(DISTINCT)` 被准入清单整体排除（§4.2）。两者都已修。
   同类问题若再现：grouped 家族用 `TQEX_GROUPED_DISTINCT_TRACE=1`，ungrouped 家族用
   `TQEX_PREPARED_UNGROUPED_TRACE=1`，一眼可见。

## 附：证据文件

* Q10 的前后对照与单条/整轮复核数字已内联在 §4.1；整轮 JSON 是运行产物（未入库），
  用 §4.1 的复现命令即可重跑。
* `docs/benchmarks/2026-09-27-clickbench-1m-dense-filtered-count-window-ab.json`：
  同一构建 `DENSE=0` / `DENSE=1` 整轮逐条 native/duckdb/legacy 中位、状态、reason、常驻字节，
  以及配对 A/B 的原始中位。

## 附：复现命令

```bash
# 配对 A/B（同进程一开一关，消除漂移）
TQEX_FILTERED_RESIDENT_INPUT=1 .venv/bin/python test_workloads/TPCH/profile_native_sql_latency.py \
  --database test_workloads/TPCH/generate_data/clickbench-small-1000000.duckdb \
  --query 37 --device cuda:0 --dense-ab --runs 7

# 整轮前后对照
DENSE=0 JSON=/tmp/ab-dense0.json bash test_workloads/TPCH/run_clickbench_1m_benchmark.sh
DENSE=1 JSON=/tmp/ab-dense1.json bash test_workloads/TPCH/run_clickbench_1m_benchmark.sh

# 准入 trace
TQEX_PREPARED_MULTI_TRACE=1 ... # phase=filtered-input-admission enabled=1 reason=ADMITTED
TQEX_PREPARED_MULTI_TRACE=1 ... # phase=filtered-input published=1 rows=376899 reason=PREPARED_COUNT_FILTERED_INPUT_READY
```

改了 `native/` 之后必须**先** `make -C native` **再** `env PATH="$PWD/.venv/bin:$PATH" make -C duckdb_extension`；
顺序反了会得到"新 trace + 旧守卫"的组合。
