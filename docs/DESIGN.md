# 系统架构与工程设计 (`dune_camp_rank`)

## 1. 问题背景与业务边界

沙漠越野车队在连片沙丘带选择夜间宿营与中途集结营地时，仅依赖静态召回分数往往出现两类调度隐患：
1. 高分营地高度集中在单一陡峭滑沙坡或星形沙峰，导致领队备选单连续多席属于同一坡度等级，一旦车队胎压或成员驾驶熟练度受限便失去阶梯备选空间；
2. 沙漠局地扬沙与低能见度阵风存在明确起止时间窗，若未对车队预计驻营区间执行严格半开区间碰撞剔除，会把正在发生能见度骤降的营地排入前列。

本服务围绕车队上下文清洗、地形特征稳健标准化、数值稳定精排、坡度配额打散、扬沙窗重排、版本化策略治理、防篡改审计链与离线指标评测八个正交子系统展开，全部采用 Python 3.11 标准库实现。

## 2. 模块划分与有向无环依赖

```
convoy_ctx_prep ──▶ sandslope_welford_norm ──▶ crest_safety_ranker ──▶ dunegrade_div_mix ──▶ duststorm_age_rerank
       │                                             ▲                                              ▲
       │                                             │          (config_hash 缓存失效广播)           │
       │                                    desert_policy_vault ────────────────────────────────────┼──▶ bivouac_rank_log
       │                                                                                            │    dune_ndcg_eval
       └────────────────────────────────────────────────────────────────────────────────────▶ dispatch_manifest
```

顶层 `pipeline.py` 负责装配九个模块的服务实例并将 `crest_safety_ranker`、`duststorm_age_rerank` 与 `bivouac_rank_log` 注册为 `desert_policy_vault` 的失效订阅者；`dunegrade_div_mix` 与 `dispatch_manifest` 由编排器在策略发布/回滚时显式同步配置。各功能子包之间严禁反向依赖或跨私有文件穿透，仅通过公开 `contracts.py` 与 `service.py` 交互。

## 3. 核心算法与数值稳定性策略

- **单遍 Welford 方差标准化**：针对沙丘测量基线（如 `1e5` 高程或坐标基准偏移）叠加微小坡角波动的数据，采用增量均方和 `M2` 递推消除平方均值相消误差；当所有样本恒等（零方差）或有效样本不足 `2` 时直接回落 `z = 0.0` 并附带退化标记。
- **平移 LogSumExp 与批不变精排**：对加权 logit 序列提取最大值 `m` 后计算 `exp(z - m)` 与 `m + log(sum(exp))`，在 `±500` 量级输入下保持概率和恒为 `1.0`；同时通过按 `camp_id` 规范排序的规约求和与单条无关上下文打分公式，确保单条打分与批内打分一致且不受输入排列顺序扰动。
- **Hamilton 最大余额配额与滑动窗打散**：先按整数槽位分配 `floor(K * r_i)` 并依余数降序分配余票，若某坡度等级库存不足则按同规则二次守恒重分配；随后在滑动窗口内约束同坡度等级与同盆地地貌的连续出现次数。
- **扬沙半开区间与新鲜度重排**：统一以 `[start_utc, end_utc)` 判断扬沙阵风窗与车队驻营区间 `[c_start, c_end)` 是否相交（`max(w_s, c_s) < min(w_e, c_e)`），边界相接不误杀，内部重叠必剔除，并按半衰期计算观测新鲜度分。
- **发车单仿射不变判定**：发车单的名次与放行结论只依赖 z 分数及其组合（复合负荷、放行分），地形仪换单位（`x' = a*x`）或挪零点（`x' = x + b`）后 `z = (x - mean) / std` 保持不变；零方差退化判据采用相对量程 `std <= rel_var_eps * (max - min)` 而非绝对阈值，避免换单位后改判。出单时对当前全部读数按 `camp_id` 规范序单遍扫描求统计量，因此读数分批或整批送达的结论逐位一致。
- **校准撤回拦截与部分扣下**：读数按 `calibration_id` 归属校准周期，撤回登记在出单时逐营生效——受影响营地的旧结论转为 `HELD(CALIBRATION_REVOKED)` 不得发出，其余营地照常放行；缺测通道（`READING_MISSING`）与险坡（`HAZARDOUS_SLOPE_HOLD`）同样只扣单营。迟到补测覆盖旧读数后重新出单，`HELD → RELEASED` 迁移记入 `reinstated_camp_ids`。
- **增量引擎与性能预算**：`DispatchManifestService` 的 `ingest_readings` 仅做 O(批大小) 登记，出单一次 O(n log n)；参照基线 `NaiveDispatchProcessor` 每批到达即对全部累积读数重算并重建完整发车单（O(批次数 × 总量)）。两引擎共用同一判定与条目构建纯函数，十万条读数下结论逐位一致，耗时降两成以上、峰值内存不超基线 1.5 倍（`scripts/bench_dispatch_manifest.py` 可复现）。

## 4. 状态持久化、容错与并发控制

- **SQLite WAL 乐观锁**：`desert_sqlite.py` 开启 `journal_mode=WAL` 与 `synchronous=NORMAL`，策略发布/灰度/回滚均在 `BEGIN IMMEDIATE` 事务中执行 `WHERE policy_id = ? AND version = ?` 条件更新，并发版本陈旧请求会收到明确冲突异常而不会静默覆盖。
- **只读与路径阻塞降级**：当数据库父路径被常规文件占用、目录不可写或挂载只读时，策略库自动转入 `READ_ONLY_FALLBACK` 模式，以内存基线策略维持读查询和精排服务可用，写操作返回结构化降级错误。
- **审计哈希链与原子导出**：每条排单审计记录携带上一条 `entry_hash` 参与 SHA-256 摘要计算；导出 JSON 时先写入同目录临时文件并执行 `flush + os.fsync`，再通过 `os.replace` 原子切换目标文件。

## 5. 运维验证与部署形态

服务提供 `cli.py` 命令行工具（含 `demo`、`degraded`、`rank`、`policy`、`ndcg`）与基于 `ThreadingHTTPServer` 的 REST JSON 端点，配合 `Dockerfile` 与 `compose.yaml` 在零第三方依赖条件下即可完成容器化启动与健康探针检查。
