# Q42 空窗口捕获修复 + 采样交错（方向 0/1 落地记录）

日期：2026-09-27。承接 `2026-09-20-clickbench-1m-gpu-failure-analysis.md` §F 与
"方向 0 · 先修测量 / 方向 1 · 放行 Q42 的 swap"。

## 结论速览

* **Q42 的 swap 之前被拒，根因不是 `FilteredResidentInputRejection`，而是窗口宽度为 0 时跳过了 CUDA graph 捕获。**
  已在 `native/src/tqex_prepared_multi_count_window_c_api.cpp` 修掉。GPU 侧实测 dense 生效：
  `published=1 rows=56737 reason=PREPARED_MULTI_COUNT_FILTERED_INPUT_READY`、`dense=1`、`predicates_us=0.0`。
* 配对 A/B（`REACHABLE=42 CONTROLS=41 PAIRS=5`）：Q42 `2.334ms → 1.695ms`，`paired_ratio=0.682`（约 **1.47x**）；
  对照组 Q41 `2.168ms → 1.469ms`，`paired_ratio=0.655`（约 1.53x）。两条同机制、幅度一致。
* **方向 0 判定已跑（2026-09-27 全量 RUNS=5）：部分成功。** 判据点名的 Q41 从 31% → **9.5%**、
  Q42 → **6.1%**，全量中位差降到 9.5%；但 43 条里仍有 22 条超预算，且它们**几乎全是 native 单侧**
  在动（DuckDB 稳定在 ±11% 内、native 最大差 4.9x），属于整轮级别的引擎状态翻转，采样修不了。
  详见下面的"方向 0 判定结果"。
* **方向 0（测量修复）已落地**：`benchmark_native_vs_python.py` 的 native/DuckDB 从"整块采样"改为逐样本交错，
  并新增 `compare_dense_ab.py --repeatability` / `repeat_ab_same_commit.sh` 把"同 commit 两次跑、sp_d 差 <10%"
  变成可机读判定。
* **Q42 已过门（GPU 实测，2026-09-27）**：`QUERIES=42 RUNS=5 DENSE=1` →
  `Q42 PASS speedup_vs_legacy=3.236 speedup_vs_duckdb=3.566`，
  native 中位数 `1.766ms`（样本 1.661/1.859/1.650/1.766/2.157），legacy 中位数 `5.715ms`，DuckDB `6.298ms`。
  需要的 2.27x 缺口已经翻倍有余。
* **swap 的因果已用配对对照钉死**：同一条命令换 `DENSE=0` →
  `Q42 FAIL speedup_vs_legacy=1.790 speedup_vs_duckdb=2.583`（native 中位数 `2.890ms`），
  `DENSE=1` → `3.236 / 3.566`（`1.766ms`）。同一查询、同一构建，只有开关不同，swap 净赚约 1.64x。
  这次 `DENSE=0` 的 legacy 中位数是 `5.172ms`（`DENSE=1` 那次是 `5.715ms`，两条本就互不影响），
  即使按低的 `5.172` 算，`DENSE=1` 也是 `5.172/1.766 = 2.93x`，仍稳过 2.0 —— 结论不吃 legacy 的噪声。
* **但交错只解决了"块间漂移"，没解决"逐样本抖动"**：Q42 自己这次运行的样本区间是
  native 1.650–2.157（1.31x）、DuckDB 5.713–7.508（1.31x），而且两者**不同相**
  （DuckDB 最高在第 1 个样本、native 最高在第 5 个），说明剩下的噪声是各引擎独立的逐样本抖动，
  不是机器状态。用这组样本自举（bootstrap）估计同 commit 两次跑的 `sp_d` 波动：
  RUNS=3 时 5–95% 区间宽 37%、RUNS=5 时 28%、RUNS=8 时 21%、RUNS=12 时 17%（换统计量也救不回来：
  中位数之比 37/28%、逐样本比值中位数 29/25%、均值之比 26/21%）。**宽度按 1/√n 收缩**，
  所以"sp_d 差异 <10%"这条判据在 Q42 上要靠很多样本才拿得到，不是 3 也不是 5。

  `summarize_run_noise.py` 用一次运行自己的样本就能把这件事算出来：

  ```
  $ .venv/bin/python test_workloads/TPCH/summarize_run_noise.py /tmp/clickbench-1m-dense1.json
    q  runs    sp_d  1-run band  2-run gap95  runs for budget
   42     5   3.566      28.3%       28.6%               42
  ```

  即 Q42 的 `sp_d` 单次估计本身就有 ±14% 的不确定度，两次跑之差要压进 10% 大约需要 40 个样本；
  这个 42 与上面按 1/√n 从 28%@RUNS=5 外推得到的 ~40 相互印证。
  `repeat_ab_same_commit.sh` 现在会先跑这一步再给判定，所以 `REPEATABLE=no` 能看出是
  "样本不够"还是"块间漂移回来了"。

## Q42 根因链（可复现）

`tqex_prepared_multi_count_window_prepare` 里窗口按分组数裁剪：

```
native/src/tqex_prepared_multi_count_window_c_api.cpp:327
    s.k = std::min(s.g, spec.limit + spec.offset);
    s.start = std::min(s.k, spec.offset);
    s.width = s.k - s.start;
```

Q42 = `... LIMIT 10 OFFSET 10000`。开启 swap 后算子准备在**过滤后的 7006 个分组**上，
于是 `k = min(7006, 10010) = 7006`、`start = min(7006, 10000) = 7006`、`width = 0`。
原捕获守卫是 `if (s->stream && s->width)`，宽度为 0 就跳过捕获 → `captured=0`，
而 dense 输入的准入把 `captured=0` 读成"捕获失败"并拒绝该输入（`PREPARED_MULTI_COUNT_CAPTURE_UNAVAILABLE`），
之后缓存为 `PREVIOUSLY_REJECTED`。

关键证据：Q41/Q42 在**所有** FRIR 准入维度上完全相同（`filter_program=1`、`filter_clauses=11`、
`signature_bytes=344`、`filter_slots=1:1,0:0,2:2,3:3,4:4`），Q42 从没走到 FRIR 判定；
差别只在 `width`。`TQEX_PREPARED_MULTI_TRACE=1` 下 Q41（`offset=100`，`g=23599`）`published=1`，
Q42（`offset=10000`，`g=7006`）`published=0`。

修法：守卫改为 `if (s->stream)`，空窗口也捕获一张空图；`catch` 兜底保留，
若 CUDA 拒绝空捕获则退回今天的 eager 路径，因此不会让准入比现状更不安全。

本地用 DuckDB 可直接复算分组数，无需 GPU：

```sql
-- Q42 dense 分组数 = 7006 (< OFFSET 10000 -> width 0)
SELECT COUNT(*) FROM (SELECT WindowClientWidth, WindowClientHeight FROM hits
  WHERE CounterID = 62 AND EventDate BETWEEN '2013-07-01' AND '2013-07-31'
    AND IsRefresh = 0 AND DontCountHits = 0 AND URLHash = 2868770270353813622
  GROUP BY 1, 2);
```

## 方向 0：交错采样

`benchmark_native_vs_python.py`：

* `_run_interleaved_samples()`：native 与 DuckDB 在同一循环里逐样本交替，leader 每轮翻转
  （`round_index % 2`），失败的引擎退出交替但另一个仍跑满自己的样本数。
  此前两块是各自 `2 warmup + N runs` 整块跑完再换边，两块之间的机器漂移全部计入比值。
* `_finalize_timed_status()` / `_TIMED_STATUS_FIELDS`：把原来内联的结果收敛逻辑抽出复用。
* 主循环对 `{"duckdb", "native"}` 走交错；`legacy`（origin/main 的跨进程 bulk worker）仍走 `_run_samples`，
  所以 `speedup_vs_legacy` 依然跨机器状态读——这是已知残余，见下。

判定（同 commit 连跑两次，逐查询 `sp_d` 差异必须 < 10%）：

```bash
# 一条命令：跑两次 + 机读判定；退出码 0 = repeatable、1 = 超预算
bash test_workloads/TPCH/repeat_ab_same_commit.sh
# 定向/换预算：
QUERIES=41,42 RUNS=5 bash test_workloads/TPCH/repeat_ab_same_commit.sh
BUDGET=0.05 DENSE=0 bash test_workloads/TPCH/repeat_ab_same_commit.sh
```

等价的手工三步是两次 `run_clickbench_1m_benchmark.sh`（同 `DENSE`、同名不同 JSON）加一次
`compare_dense_ab.py --repeatability --budget 0.10 a.json b.json`；`repeat_ab_same_commit.sh`
只是把这三步封起来，并把比较结果直接当退出码。日志留在 `/tmp/clickbench-1m-repeat-{a,b}.log`，
JSON 留在 `/tmp/clickbench-1m-repeat-{a,b}.json`（可用 `A=`/`B=` 覆盖）。

报告里同时打印 `native_ratio`：交错后机器整体漂移会让 native 与 DuckDB 同步移动而在 `sp_d`
里抵消，`native_ratio` 就是那个抵消量的旁证。某个引擎整条失败时该查询的 `sp_d` 是 `nan`，
会被标成 OVER（无法证明可复现），并单独提示——这种情况要去看运行日志，不是测量噪声。

## 方向 0 判定结果（2026-09-27，全量 43 条，RUNS=5）

```
$ bash test_workloads/TPCH/repeat_ab_same_commit.sh
run a: PASS 20/43    run b: PASS 19/43
same-commit sp_d delta: median=0.095  worst=3.552  budget=0.100
REPEATABLE=no over budget: 22/43（Q1,2,3,4,5,7,10,11,13,14,15,18,19,20,23,27,31,32,35,38,39）
```

**交错采样在它自己瞄准的目标上生效了**：判据里点名的 Q41 从 31% 降到 **9.5%**（1.749 vs 1.916），
Q42 是 **6.1%**（2.969 vs 2.788），两条都进预算。全量的**中位差**也从"和效应同量级"降到 **9.5%**。

**但整套判据没达标，而且没达标的原因不是采样。** 22 条超预算的查询里，绝大多数是**只有 native 动**：

| Q | native x | duckdb x | sp_d delta |
| ---: | ---: | ---: | ---: |
| 5 | **0.20** | 0.93 | 3.552 |
| 4 | **0.36** | 0.89 | 1.519 |
| 3 | 0.72 | 1.04 | 0.451 |
| 2 | 0.76 | 1.01 | 0.317 |
| 1 | 0.83 | 1.06 | 0.264 |

DuckDB 的批次间中位数稳稳在 ±11% 内，native 的同一条查询却能差 **4.9x**（Q5：18.162ms → 3.714ms）。
`compare_dense_ab.py --repeatability` 现在会直接把这一列打出来（`native-only movers`），
并在每条后面附上两轮之间**引擎状态标记**的差异（`cuda_graph_captured/hit`、`cuda_graph_reason`、
各级 cache hit/bytes）——如果 Q1–Q5 的翻动是图捕获成败或缓存冷热导致的，答案就在那里。

这不是新问题：`2026-09-20-clickbench-1m-gpu-failure-analysis.md` §D 已经记过
"Q2–Q5 在两次运行间摆动 2.3–8.7x，且当前不可复现"，§4 P0 第 2 条要的正是复现它。
方向 0 的结论因此是：

* 交错采样修好的是**测量口径**（块间漂移、配对采样），它确实把 Q41/Q42 这条线救回来了；
* 剩下的不可复现是**引擎状态**问题（native 单侧、整轮级别、Q1–Q5 家族最重），
  **任何采样方案都修不了它**——更多 RUNS 只会把同一个坏状态测得更准；
* 所以它从"方向 0 的判据不达标"升级成了"P0 阻塞项仍未解决"，顺序上要先于方向 2 里那些
  依赖"能证明 <1.5x"的改动。

一个诚实的校准说明：`summarize_run_noise.py` 在这轮里报了 42/43 超预算，实际是 22/43 ——
单次 5 样本的自举会把尾估计得过宽（也会漏掉整轮级别的 regime 翻转，比如 Q5 的样本在每轮内部
其实很稳）。**把它当排序工具和上界用，别当判据用**；权威判定始终是实跑两次的 `--repeatability`。

## 待 GPU 执行的清单

1. ~~**Q42 是否过门**~~ **已完成，PASS**（`speedup_vs_legacy=3.236`、`speedup_vs_duckdb=3.566`）。
   建议补一条 `DENSE=0` 对照（同命令加 `DENSE=0`）把"是 swap 带来的"钉死：
   `QUERIES=42 RUNS=5 DENSE=0 bash test_workloads/TPCH/run_clickbench_1m_benchmark.sh`。
   `QUERIES != all` 时脚本自动关掉 acceptance 模式，但逐条 `Q42 PASS/FAIL` 行仍按 `threshold=2.0` 打印。
2. ~~**方向 0 判定**~~ **已完成**：20/43 vs 19/43 PASS，中位差 0.095，22 条超预算，
   且全部集中在 native 单侧（见上）。**不需要再加 RUNS 复测** —— 那些查询的样本在每轮内部是稳的，
   坏的是整轮的引擎状态。
3. **Q41 全量上下文的 dense 效果**（顺带回答"Q41 到底变快了没有"）：全量 DENSE=1 的
   JSON 已经在 `/tmp/clickbench-1m-repeat-a.json`，只需再跑一次全量 DENSE=0 做同 harness 对照：
   `DENSE=0 JSON=/tmp/clickbench-1m-full-dense0.json bash test_workloads/TPCH/run_clickbench_1m_benchmark.sh`
   然后 `.venv/bin/python test_workloads/TPCH/compare_dense_ab.py /tmp/clickbench-1m-full-dense0.json /tmp/clickbench-1m-repeat-a.json`
   （注意别覆盖 `/tmp/clickbench-1m-dense0.json`，那是 `QUERIES=42` 的单条运行。）
4. **Q1–Q5 的 regime 翻转归因**（当前最高优先级）：用已经跑完的两轮 JSON 直接看状态标记，
   不用重跑：
   `.venv/bin/python test_workloads/TPCH/compare_dense_ab.py --repeatability /tmp/clickbench-1m-repeat-a.json /tmp/clickbench-1m-repeat-b.json`
   若 Q1–Q5 没有状态差异，就连续跑 3–4 轮全量（`for i in 1 2 3; do ... done`）判断是
   "第一轮冷、后面都热"（单调）还是"每轮掷硬币"（交替）——这决定是补一次 suite 级预热就能解决，
   还是 native 侧真有捕获/缓存的状态 bug。
5. **全量 A/B**（acceptance 模式要求 `--queries all`）：`bash test_workloads/TPCH/full_ab_dense.sh`。
6. 改了 `native/` 之后必须在 GPU 机器上重建：`make -C native` 然后
   `env PATH="$PWD/.venv/bin:$PATH" make -C duckdb_extension`。

   这两步**都要做**，顺序也要对：只重建 extension 会得到"新 trace + 旧守卫"的组合，
   表现为 `published=0 ... CAPTURE_UNAVAILABLE` 之后一路 `PREVIOUSLY_REJECTED`，
   看起来像修复没生效。判别方法就是看那条 `published=` 是否翻成 `1` 且 `dense=1`。

## 已知残余缺口

* **`speedup_vs_legacy` 仍是跨进程块采样。** 交错只覆盖同进程的 DuckDB/native 两条。
  legacy 基线走 `origin_main_baseline.py` 的 bulk IPC worker，仍是"整块跑完再换边"，
  而验收要求 legacy 与 DuckDB **两条**都 ≥2.0x。要彻底去掉这块漂移，需要把 worker 协议改成逐样本往返
  （或给 legacy 也在同一关键路径上做相位对齐）。这是方向 0 之后第一个该补的洞。
* **同一守卫的兄弟内核未改**：`tqex_prepared_count_window_c_api.cpp:310`、
  `tqex_prepared_avg_window_c_api.cpp:289`、`tqex_prepared_multi_distinct_window_c_api.cpp:346`
  仍是 `if (s->stream && s->width)`。**但需要 OFFSET 才会触发，而当前 ClickBench 1M 里只有
  Q39/Q40/Q41/Q42/Q43 带 OFFSET**，逐条核算后它们都不会撞上：
  Q39 分组 7385 > 1000、Q41 23599 > 100、Q42 7006 < 10000（本次已修）；
  Q40 属另一族，Q43（`tqex_prepared_temporal_count_window_c_api.cpp:306`）本来就只判 `s->stream`；
  `multi_distinct` 族在本 workload 里没有带 OFFSET 的查询。
  所以这三处属于"同一 bug 的潜在副本"，等真的把 swap 扩到那些族时一起修，现在不动。
* **Q41 在"全量 43 条"上下文里的绝对水平对不上它的隔离测量**：隔离的配对 A/B 是
  dense off `2.168ms` → on `1.469ms`（约 1.5x），但同一构建在全量 RUNS=5 里 Q41 的 native 中位数是
  `2.517/2.639ms`，是它 dense-on 值的 **1.75x**，反而更接近 dense-off 值。Q42 的同类差只有 1.13x
  （全量 `1.992/2.002` vs 隔离 `1.766`）。两种可能：全量上下文（43 条共享进程，常驻缓存互相挤占）
  给 Q41 加了约 1ms，或者 Q41 的 dense 准入在全量里根本没生效。**这条没查清之前不要引用
  `1.469ms` 当 Q41 的生产数字**；判定方法是拿全量的 DENSE=0 跑一次做同 harness 对照（见下）。
* Q42 修完的 `1.766ms` 里约 `0.31–0.36ms` 是算子（`TQEX_PREPARED_WINDOW_PHASE_TRACE` 的
  `host_total_us`），约 `1.4ms` 是每语句固定开销（hook + init + DuckDB 前端）——即方向 2 的靶子。
  这条和上一条是同一件事的两面：固定开销占了约 80%，而正是这部分（CPU 侧的规划/init/前端）
  贡献了那 1.31x 的逐样本抖动。**方向 2 不只是把速度提上去，它还是让方向 0 的判据变得可达的前提。**
* **空窗口捕获会打印一条 PyTorch 警告**：`[W] CUDAGraph.cpp:147 Warning: The CUDA Graph is empty.`
  这是空图捕获的预期产物（Q42 的 dense 窗口 `width=0`），不是失败——修复后 `captured=1`、
  `dense=1`、`last_replay_used_graph=1`，`catch` 兜底也没被触发。若想去掉这条噪声，
  更"干净"的做法是让消费端把 `width==0` 当成"没有工作要捕获"而不是"捕获失败"
  （改 extension 侧准入而不是 native 捕获），但那会作废这次已经 GPU 验证过的结论，暂不做。

## 工具与开关索引

| 用途 | 入口 |
| :--- | :--- |
| 配对 A/B（同进程换开关） | `test_workloads/TPCH/dense_ab_dense_family.sh`（`REACHABLE`/`CONTROLS`/`PAIRS` 可调） |
| 全量 A/B | `test_workloads/TPCH/full_ab_dense.sh` + `compare_dense_ab.py` |
| 同 commit 可复现性判定 | `repeat_ab_same_commit.sh`（封装两次跑 + `compare_dense_ab.py --repeatability`，退出码即判定） |
| 单次运行的噪声带 / 需要多少 RUNS | `summarize_run_noise.py <run.json> [--budget 0.10]`（自举 `sp_d`，退出码即判定） |
| 相位归因 | `floor_ab_q41_q42.sh` + `summarize_phase_trace.py` |
| 驻留/图状态 | `summarize_benchmark_residency.py` |
| 准入 trace | `TQEX_PREPARED_MULTI_TRACE=1`（`phase=filtered-input-admission` 打印 `reason/signature_bytes/filter_inputs/filter_slots`；`width` 不在这一行，要看 `phase=filtered-input published=...` 与算子行） |
| 相位 trace | `TQEX_PREPARED_WINDOW_PHASE_TRACE=1` |
| swap 开关 | `TQEX_FILTERED_RESIDENT_INPUT=0|1` |
