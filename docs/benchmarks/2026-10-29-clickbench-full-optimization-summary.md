# 2026-10-29 ClickBench 全量优化汇总

本文件整理本轮实际优化的 SQL、采用的优化手段，以及全量 100M 行上的耗时变化。

## 运行口径

- 数据库：`test_workloads/TPCH/generate_data/clickbench-full.duckdb`
- 行数：99,997,497
- 设备：`cuda:0`，`--native-mode tqex-gpu`
- 对比：DuckDB 1.3.0 CPU，8 线程；`2 warmups / 3 runs`，取中位数
- 原始数据：`2026-10-29-clickbench-full-native-vs-duckdb-gpu.json`（优化前）、`2026-10-29-clickbench-full-pushdown-parallel-scan-v3.json`（优化后）

## 优化手段

1. **过滤下推（≥10M 行）**：保留 DuckDB 的 `table_filters`，让 table scan 先裁 row group / 过滤，TQEX 只物化存活行。
2. **过滤专用字符串列省略**：只用于已被下推的字符串谓词、且没有其他消费者的 VARCHAR 列，不再拷贝到 host/GPU。
3. **并行 table scan**：可交换聚合最多使用 8 个 DuckDB local state；morsel 和 GPU 聚合仍在主线程。
4. **并行 ordered scan**：`ORDER BY ... LIMIT` 的 top-N 路径并行扫描，同时保留 top-N 合并语义。
5. **正确性保护**：浮点聚合、无过滤 VARCHAR group key 分组保持串行，避免累加顺序/字符串发现顺序导致结果漂移。
6. **小表保持原路径**：下推从 10M 行开始，1M ClickBench 和 TPC-H SF1 继续使用 resident replay。

## 总览

这 26 条 SQL 的 native 总耗时从 **244.5 s** 降到 **54.8 s**，合计约 **4.46x**，中位数提升 **7.29x**。

| Q | SQL（截断） | 优化前 native ms | 优化后 native ms | 提升 | DuckDB ms | 主要优化 |
|---:|---|---:|---:|---:|---:|---|
| 8 | `SELECT AdvEngineID, COUNT(*) FROM hits WHERE AdvEngineID <> 0 GROUP BY AdvEngineID ORDER …` | 220.9 | 200.5 | 1.1x | 6.5 | 过滤下推 + 并行 scan（数值 key） |
| 9 | `SELECT RegionID, COUNT(DISTINCT UserID) AS u FROM hits GROUP BY RegionID ORDER BY u DESC …` | 1358.0 | 1128.2 | 1.2x | 513.5 | 无过滤 grouped 并行 scan |
| 10 | `SELECT RegionID, SUM(AdvEngineID), COUNT(*) AS c, AVG(ResolutionWidth), COUNT(DISTINCT Us…` | 4710.2 | 4690.6 | 1.0x | 673.5 | 无过滤；浮点 AVG 串行保护 |
| 11 | `SELECT MobilePhoneModel, COUNT(DISTINCT UserID) AS u FROM hits WHERE MobilePhoneModel <> …` | 2457.1 | 1395.5 | 1.8x | 160.9 | 过滤下推 + 并行 scan（字符串 key selection 路径） |
| 12 | `SELECT MobilePhone, MobilePhoneModel, COUNT(DISTINCT UserID) AS u FROM hits WHERE MobileP…` | 2673.3 | 1336.8 | 2.0x | 185.3 | 过滤下推 + 并行 scan（字符串 key selection 路径） |
| 13 | `SELECT SearchPhrase, COUNT(*) AS c FROM hits WHERE SearchPhrase <> '' GROUP BY SearchPhra…` | 3448.5 | 1473.2 | 2.3x | 452.0 | 过滤下推 + 并行 scan（字符串 key selection 路径） |
| 14 | `SELECT SearchPhrase, COUNT(DISTINCT UserID) AS u FROM hits WHERE SearchPhrase <> '' GROUP…` | 3988.8 | 1536.6 | 2.6x | 809.3 | 过滤下推 + 并行 scan（字符串 key selection 路径） |
| 15 | `SELECT SearchEngineID, SearchPhrase, COUNT(*) AS c FROM hits WHERE SearchPhrase <> '' GRO…` | 8416.2 | 3951.6 | 2.1x | 472.7 | 过滤下推 + 并行 scan（字符串 key selection 路径） |
| 20 | `SELECT UserID FROM hits WHERE UserID = 435090932899640449;` | 344.1 | 24.1 | 14.3x | 3.6 | 过滤下推（点查） |
| 21 | `SELECT COUNT(*) FROM hits WHERE URL LIKE '%google%';` | 12170.0 | 908.7 | 13.4x | 875.9 | 过滤下推 + 并行 scan + 过滤专用字符串列省略 |
| 22 | `SELECT SearchPhrase, MIN(URL), COUNT(*) AS c FROM hits WHERE URL LIKE '%google%' AND Sear…` | 13253.7 | 796.3 | 16.6x | 762.0 | 过滤下推 + 并行 scan + 过滤专用字符串列省略 |
| 23 | `SELECT SearchPhrase, MIN(URL), MIN(Title), COUNT(*) AS c, COUNT(DISTINCT UserID) FROM hit…` | 28044.2 | 1556.1 | 18.0x | 1413.7 | 过滤下推 + 并行 scan + 过滤专用字符串列省略 |
| 24 | `SELECT * FROM hits WHERE URL LIKE '%google%' ORDER BY EventTime LIMIT 10;` | 9937.3 | 1007.5 | 9.9x | 157.8 | 过滤下推 + 并行 ordered scan |
| 25 | `SELECT SearchPhrase FROM hits WHERE SearchPhrase <> '' ORDER BY EventTime LIMIT 10;` | 2587.7 | 1013.2 | 2.6x | 32.3 | 过滤下推 + 并行 ordered scan |
| 26 | `SELECT SearchPhrase FROM hits WHERE SearchPhrase <> '' ORDER BY SearchPhrase LIMIT 10;` | 2744.1 | 761.5 | 3.6x | 17.5 | 过滤下推 + 并行 ordered scan |
| 27 | `SELECT SearchPhrase FROM hits WHERE SearchPhrase <> '' ORDER BY EventTime, SearchPhrase L…` | 6604.5 | 4342.4 | 1.5x | 31.7 | 过滤下推 + 并行 ordered scan（多 key 仍走 bounded sort fallback） |
| 28 | `SELECT CounterID, AVG(length(URL)) AS l, COUNT(*) AS c FROM hits WHERE URL <> '' GROUP BY…` | 17727.5 | 16238.4 | 1.1x | 984.8 | 过滤下推 + 过滤专用字符串列省略；浮点 AVG 串行保护 |
| 31 | `SELECT SearchEngineID, ClientIP, COUNT(*) AS c, SUM(IsRefresh), AVG(ResolutionWidth) FROM…` | 37560.5 | 5809.8 | 6.5x | 472.2 | 过滤下推 + SearchPhrase 过滤列省略；AVG 浮点保护串行 |
| 32 | `SELECT WatchID, ClientIP, COUNT(*) AS c, SUM(IsRefresh), AVG(ResolutionWidth) FROM hits W…` | 42012.9 | 5762.0 | 7.3x | 541.8 | 过滤下推 + SearchPhrase 过滤列省略；AVG 浮点保护串行 |
| 37 | `SELECT URL, COUNT(*) AS PageViews FROM hits WHERE CounterID = 62 AND EventDate >= '2013-0…` | 7322.2 | 249.8 | 29.3x | 29.0 | 过滤下推 + 并行 scan（filtered）+ 过滤专用字符串列省略 |
| 38 | `SELECT Title, COUNT(*) AS PageViews FROM hits WHERE CounterID = 62 AND EventDate >= '2013…` | 7333.9 | 110.5 | 66.3x | 12.7 | 过滤下推 + 并行 scan（filtered）+ 过滤专用字符串列省略 |
| 39 | `SELECT URL, COUNT(*) AS PageViews FROM hits WHERE CounterID = 62 AND EventDate >= '2013-0…` | 7818.6 | 82.0 | 95.3x | 8.7 | 过滤下推 + 并行 scan（filtered）+ 过滤专用字符串列省略 |
| 40 | `SELECT TraficSourceID, SearchEngineID, AdvEngineID, CASE WHEN (SearchEngineID = 0 AND Adv…` | 17778.9 | 336.9 | 52.8x | 54.9 | 过滤下推 + 并行 scan（filtered）+ 过滤专用字符串列省略 |
| 41 | `SELECT URLHash, EventDate, COUNT(*) AS PageViews FROM hits WHERE CounterID = 62 AND Event…` | 1313.8 | 10.7 | 123.1x | 2.9 | 过滤下推 + 并行 scan（filtered） |
| 42 | `SELECT WindowClientWidth, WindowClientHeight, COUNT(*) AS PageViews FROM hits WHERE Count…` | 1540.4 | 11.3 | 136.2x | 4.2 | 过滤下推 + 并行 scan（filtered） |
| 43 | `SELECT DATE_TRUNC('minute', EventTime) AS M, COUNT(*) AS PageViews FROM hits WHERE Counte…` | 1130.0 | 45.1 | 25.0x | 7.6 | 过滤下推 + 并行 scan（filtered） |

## 完整 SQL 与逐条变化

### Q8

```sql
SELECT AdvEngineID, COUNT(*) FROM hits WHERE AdvEngineID <> 0 GROUP BY AdvEngineID ORDER BY COUNT(*) DESC;
```

- 优化前 native：**220.9 ms**
- 优化后 native：**200.5 ms**（1.1x）
- 同轮 DuckDB：**6.5 ms**
- 采用优化：过滤下推 + 并行 scan（数值 key）

### Q9

```sql
SELECT RegionID, COUNT(DISTINCT UserID) AS u FROM hits GROUP BY RegionID ORDER BY u DESC LIMIT 10;
```

- 优化前 native：**1358.0 ms**
- 优化后 native：**1128.2 ms**（1.2x）
- 同轮 DuckDB：**513.5 ms**
- 采用优化：无过滤 grouped 并行 scan

### Q10

```sql
SELECT RegionID, SUM(AdvEngineID), COUNT(*) AS c, AVG(ResolutionWidth), COUNT(DISTINCT UserID) FROM hits GROUP BY RegionID ORDER BY c DESC LIMIT 10;
```

- 优化前 native：**4710.2 ms**
- 优化后 native：**4690.6 ms**（1.0x）
- 同轮 DuckDB：**673.5 ms**
- 采用优化：无过滤；浮点 AVG 串行保护

### Q11

```sql
SELECT MobilePhoneModel, COUNT(DISTINCT UserID) AS u FROM hits WHERE MobilePhoneModel <> '' GROUP BY MobilePhoneModel ORDER BY u DESC LIMIT 10;
```

- 优化前 native：**2457.1 ms**
- 优化后 native：**1395.5 ms**（1.8x）
- 同轮 DuckDB：**160.9 ms**
- 采用优化：过滤下推 + 并行 scan（字符串 key selection 路径）

### Q12

```sql
SELECT MobilePhone, MobilePhoneModel, COUNT(DISTINCT UserID) AS u FROM hits WHERE MobilePhoneModel <> '' GROUP BY MobilePhone, MobilePhoneModel ORDER BY u DESC LIMIT 10;
```

- 优化前 native：**2673.3 ms**
- 优化后 native：**1336.8 ms**（2.0x）
- 同轮 DuckDB：**185.3 ms**
- 采用优化：过滤下推 + 并行 scan（字符串 key selection 路径）

### Q13

```sql
SELECT SearchPhrase, COUNT(*) AS c FROM hits WHERE SearchPhrase <> '' GROUP BY SearchPhrase ORDER BY c DESC LIMIT 10;
```

- 优化前 native：**3448.5 ms**
- 优化后 native：**1473.2 ms**（2.3x）
- 同轮 DuckDB：**452.0 ms**
- 采用优化：过滤下推 + 并行 scan（字符串 key selection 路径）

### Q14

```sql
SELECT SearchPhrase, COUNT(DISTINCT UserID) AS u FROM hits WHERE SearchPhrase <> '' GROUP BY SearchPhrase ORDER BY u DESC LIMIT 10;
```

- 优化前 native：**3988.8 ms**
- 优化后 native：**1536.6 ms**（2.6x）
- 同轮 DuckDB：**809.3 ms**
- 采用优化：过滤下推 + 并行 scan（字符串 key selection 路径）

### Q15

```sql
SELECT SearchEngineID, SearchPhrase, COUNT(*) AS c FROM hits WHERE SearchPhrase <> '' GROUP BY SearchEngineID, SearchPhrase ORDER BY c DESC LIMIT 10;
```

- 优化前 native：**8416.2 ms**
- 优化后 native：**3951.6 ms**（2.1x）
- 同轮 DuckDB：**472.7 ms**
- 采用优化：过滤下推 + 并行 scan（字符串 key selection 路径）

### Q20

```sql
SELECT UserID FROM hits WHERE UserID = 435090932899640449;
```

- 优化前 native：**344.1 ms**
- 优化后 native：**24.1 ms**（14.3x）
- 同轮 DuckDB：**3.6 ms**
- 采用优化：过滤下推（点查）

### Q21

```sql
SELECT COUNT(*) FROM hits WHERE URL LIKE '%google%';
```

- 优化前 native：**12170.0 ms**
- 优化后 native：**908.7 ms**（13.4x）
- 同轮 DuckDB：**875.9 ms**
- 采用优化：过滤下推 + 并行 scan + 过滤专用字符串列省略

### Q22

```sql
SELECT SearchPhrase, MIN(URL), COUNT(*) AS c FROM hits WHERE URL LIKE '%google%' AND SearchPhrase <> '' GROUP BY SearchPhrase ORDER BY c DESC LIMIT 10;
```

- 优化前 native：**13253.7 ms**
- 优化后 native：**796.3 ms**（16.6x）
- 同轮 DuckDB：**762.0 ms**
- 采用优化：过滤下推 + 并行 scan + 过滤专用字符串列省略

### Q23

```sql
SELECT SearchPhrase, MIN(URL), MIN(Title), COUNT(*) AS c, COUNT(DISTINCT UserID) FROM hits WHERE Title LIKE '%Google%' AND URL NOT LIKE '%.google.%' AND SearchPhrase <> '' GROUP BY SearchPhrase ORDER BY c DESC LIMIT 10;
```

- 优化前 native：**28044.2 ms**
- 优化后 native：**1556.1 ms**（18.0x）
- 同轮 DuckDB：**1413.7 ms**
- 采用优化：过滤下推 + 并行 scan + 过滤专用字符串列省略

### Q24

```sql
SELECT * FROM hits WHERE URL LIKE '%google%' ORDER BY EventTime LIMIT 10;
```

- 优化前 native：**9937.3 ms**
- 优化后 native：**1007.5 ms**（9.9x）
- 同轮 DuckDB：**157.8 ms**
- 采用优化：过滤下推 + 并行 ordered scan

### Q25

```sql
SELECT SearchPhrase FROM hits WHERE SearchPhrase <> '' ORDER BY EventTime LIMIT 10;
```

- 优化前 native：**2587.7 ms**
- 优化后 native：**1013.2 ms**（2.6x）
- 同轮 DuckDB：**32.3 ms**
- 采用优化：过滤下推 + 并行 ordered scan

### Q26

```sql
SELECT SearchPhrase FROM hits WHERE SearchPhrase <> '' ORDER BY SearchPhrase LIMIT 10;
```

- 优化前 native：**2744.1 ms**
- 优化后 native：**761.5 ms**（3.6x）
- 同轮 DuckDB：**17.5 ms**
- 采用优化：过滤下推 + 并行 ordered scan

### Q27

```sql
SELECT SearchPhrase FROM hits WHERE SearchPhrase <> '' ORDER BY EventTime, SearchPhrase LIMIT 10;
```

- 优化前 native：**6604.5 ms**
- 优化后 native：**4342.4 ms**（1.5x）
- 同轮 DuckDB：**31.7 ms**
- 采用优化：过滤下推 + 并行 ordered scan（多 key 仍走 bounded sort fallback）

### Q28

```sql
SELECT CounterID, AVG(length(URL)) AS l, COUNT(*) AS c FROM hits WHERE URL <> '' GROUP BY CounterID HAVING COUNT(*) > 100000 ORDER BY l DESC LIMIT 25;
```

- 优化前 native：**17727.5 ms**
- 优化后 native：**16238.4 ms**（1.1x）
- 同轮 DuckDB：**984.8 ms**
- 采用优化：过滤下推 + 过滤专用字符串列省略；浮点 AVG 串行保护

### Q31

```sql
SELECT SearchEngineID, ClientIP, COUNT(*) AS c, SUM(IsRefresh), AVG(ResolutionWidth) FROM hits WHERE SearchPhrase <> '' GROUP BY SearchEngineID, ClientIP ORDER BY c DESC LIMIT 10;
```

- 优化前 native：**37560.5 ms**
- 优化后 native：**5809.8 ms**（6.5x）
- 同轮 DuckDB：**472.2 ms**
- 采用优化：过滤下推 + SearchPhrase 过滤列省略；AVG 浮点保护串行

### Q32

```sql
SELECT WatchID, ClientIP, COUNT(*) AS c, SUM(IsRefresh), AVG(ResolutionWidth) FROM hits WHERE SearchPhrase <> '' GROUP BY WatchID, ClientIP ORDER BY c DESC LIMIT 10;
```

- 优化前 native：**42012.9 ms**
- 优化后 native：**5762.0 ms**（7.3x）
- 同轮 DuckDB：**541.8 ms**
- 采用优化：过滤下推 + SearchPhrase 过滤列省略；AVG 浮点保护串行

### Q37

```sql
SELECT URL, COUNT(*) AS PageViews FROM hits WHERE CounterID = 62 AND EventDate >= '2013-07-01' AND EventDate <= '2013-07-31' AND DontCountHits = 0 AND IsRefresh = 0 AND URL <> '' GROUP BY URL ORDER BY PageViews DESC LIMIT 10;
```

- 优化前 native：**7322.2 ms**
- 优化后 native：**249.8 ms**（29.3x）
- 同轮 DuckDB：**29.0 ms**
- 采用优化：过滤下推 + 并行 scan（filtered）+ 过滤专用字符串列省略

### Q38

```sql
SELECT Title, COUNT(*) AS PageViews FROM hits WHERE CounterID = 62 AND EventDate >= '2013-07-01' AND EventDate <= '2013-07-31' AND DontCountHits = 0 AND IsRefresh = 0 AND Title <> '' GROUP BY Title ORDER BY PageViews DESC LIMIT 10;
```

- 优化前 native：**7333.9 ms**
- 优化后 native：**110.5 ms**（66.3x）
- 同轮 DuckDB：**12.7 ms**
- 采用优化：过滤下推 + 并行 scan（filtered）+ 过滤专用字符串列省略

### Q39

```sql
SELECT URL, COUNT(*) AS PageViews FROM hits WHERE CounterID = 62 AND EventDate >= '2013-07-01' AND EventDate <= '2013-07-31' AND IsRefresh = 0 AND IsLink <> 0 AND IsDownload = 0 GROUP BY URL ORDER BY PageViews DESC LIMIT 10 OFFSET 1000;
```

- 优化前 native：**7818.6 ms**
- 优化后 native：**82.0 ms**（95.3x）
- 同轮 DuckDB：**8.7 ms**
- 采用优化：过滤下推 + 并行 scan（filtered）+ 过滤专用字符串列省略

### Q40

```sql
SELECT TraficSourceID, SearchEngineID, AdvEngineID, CASE WHEN (SearchEngineID = 0 AND AdvEngineID = 0) THEN Referer ELSE '' END AS Src, URL AS Dst, COUNT(*) AS PageViews FROM hits WHERE CounterID = 62 AND EventDate >= '2013-07-01' AND EventDate <= '2013-07-31' AND IsRefresh = 0 GROUP BY TraficSourceID, SearchEngineID, AdvEngineID, Src, Dst ORDER BY PageViews DESC LIMIT 10 OFFSET 1000;
```

- 优化前 native：**17778.9 ms**
- 优化后 native：**336.9 ms**（52.8x）
- 同轮 DuckDB：**54.9 ms**
- 采用优化：过滤下推 + 并行 scan（filtered）+ 过滤专用字符串列省略

### Q41

```sql
SELECT URLHash, EventDate, COUNT(*) AS PageViews FROM hits WHERE CounterID = 62 AND EventDate >= '2013-07-01' AND EventDate <= '2013-07-31' AND IsRefresh = 0 AND TraficSourceID IN (-1, 6) AND RefererHash = 3594120000172545465 GROUP BY URLHash, EventDate ORDER BY PageViews DESC LIMIT 10 OFFSET 100;
```

- 优化前 native：**1313.8 ms**
- 优化后 native：**10.7 ms**（123.1x）
- 同轮 DuckDB：**2.9 ms**
- 采用优化：过滤下推 + 并行 scan（filtered）

### Q42

```sql
SELECT WindowClientWidth, WindowClientHeight, COUNT(*) AS PageViews FROM hits WHERE CounterID = 62 AND EventDate >= '2013-07-01' AND EventDate <= '2013-07-31' AND IsRefresh = 0 AND DontCountHits = 0 AND URLHash = 2868770270353813622 GROUP BY WindowClientWidth, WindowClientHeight ORDER BY PageViews DESC LIMIT 10 OFFSET 10000;
```

- 优化前 native：**1540.4 ms**
- 优化后 native：**11.3 ms**（136.2x）
- 同轮 DuckDB：**4.2 ms**
- 采用优化：过滤下推 + 并行 scan（filtered）

### Q43

```sql
SELECT DATE_TRUNC('minute', EventTime) AS M, COUNT(*) AS PageViews FROM hits WHERE CounterID = 62 AND EventDate >= '2013-07-14' AND EventDate <= '2013-07-15' AND IsRefresh = 0 AND DontCountHits = 0 GROUP BY DATE_TRUNC('minute', EventTime) ORDER BY DATE_TRUNC('minute', EventTime) LIMIT 10 OFFSET 1000;
```

- 优化前 native：**1130.0 ms**
- 优化后 native：**45.1 ms**（25.0x）
- 同轮 DuckDB：**7.6 ms**
- 采用优化：过滤下推 + 并行 scan（filtered）

## 仍未优化 / 剩余瓶颈

- **Q6**：`COUNT(DISTINCT SearchPhrase)` 约 12.6 s，compute-bound，仍走 aggregate-batch 路径。
- **Q17/Q18/Q19**：无过滤 VARCHAR 复合分组，约 9–12 s；受字符串发现顺序保护，保持串行。
- **Q34/Q35**：无过滤 URL 分组，约 33–37 s；并行会改变字符串分组计数，保持串行。
- **Q27**：多 key ordered top-N 仍走 bounded sort fallback，约 4.3 s。
- **Q28**：浮点 AVG 串行保护，约 16 s。

## 正确性

- 上述 26 条全量 SQL 全部 `oracle PASS`、`engine=tqex`、`children=0`、`fallbacks=0`。
- 1M 回归检查无 oracle mismatch。
- 边界测试：`75 passed, 19 subtests passed`。
