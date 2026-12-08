# 领域契约与数学规范 (`dune_camp_rank`)

## 1. 数据结构与物理量纲

| 字段 | 类型 | 单位 / 枚举域 | 约束说明 |
| --- | --- | --- | --- |
| `wheelbase_mm` | `float` | 毫米 (`mm`) | 有效范围 `[2100.0, 3800.0]`，越界夹紧并记录警告 |
| `tire_beadlock_psi` | `float` | 磅/平方英寸 (`PSI`) | 沙漠放气范围 `[8.0, 22.0]`，非有限数或负值触发退化标记 |
| `skill_grade` | `str` | `ROOKIE_FLAT`, `INTERMEDIATE_CREST`, `EXPERT_SLIPFACE` | 非法值回落至 `ROOKIE_FLAT` |
| `solar_elevation_deg` | `float` | 度 (`deg`) | `[-90.0, 90.0]`；`< 12.0` 或 `> 75.0` 触发低角度/顶光炫光警告 |
| `slip_face_angle_deg` | `float` | 度 (`deg`) | 滑沙坡休止角特征，支持高偏移测绘基准 |
| `sand_compaction_kpa` | `float` | 千帕 (`kPa`) | 沙层贯入紧实度，非有限值跳过方差统计并标记 |
| `surface_thermal_c` | `float` | 摄氏度 (`°C`) | 地表热负荷 |
| `dune_grade` | `str` | `beginner_pan`, `moderate_ridge`, `steep_slipface`, `star_crest` | 沙丘坡度分级标签 |
| `basin_morph` | `str` | `interdune_sabkha`, `barchan_hollow`, `transverse_saddle`, `star_lee` | 丘间盆地地貌标签 |
| `start_utc` / `end_utc` | `int` | UTC 秒级时间戳 (`s`) | 必须满足 `start_utc < end_utc`，区间按半开 `[start_utc, end_utc)` 解析 |
| `visibility_m` | `float` | 米 (`m`) | 低于策略 `min_visibility_m` 的重叠扬沙窗触发营地剔除 |

## 2. 核心数学公式与数值容差

1. **Welford 单遍均值与方差**：
   - 第 `k` 个有限样本 `x_k` 更新：`delta = x_k - mean_{k-1}`，`mean_k = mean_{k-1} + delta / k`，`M2_k = M2_{k-1} + delta * (x_k - mean_k)`。
   - 总体方差 `var = M2_n / n`；当 `n < 2` 或 `var <= 1e-12` 时置 `zero_variance_fallback = True` 且输出 `z = 0.0`。
2. **平移 LogSumExp 与批不变打分**：
   - 单营地确定性安全分 `safety_score` 仅由其归一化地形特征、车队胎压与炫光惩罚及策略 `config_hash` 决定，与同批其他营地数量或顺序无关（容差 `|s_single - s_batch| <= 1e-12`）。
   - 批校准概率对按 `camp_id` 升序排列的缩放后 logit 序列计算 `m = max(z)`、`exp_i = exp(z_i - m)`、`lse = m + log(sum(exp_i))` 与 `p_i = exp_i / sum(exp_i)`，保证 `sum(p_i) == 1.0 ± 1e-9`。
3. **Hamilton 最大余额配额守恒**：
   - 对目标槽位 `K` 与目标比例 `r_g`，令 `exact_g = K * r_g / sum(r)`，`base_g = floor(exact_g)`，余数 `rem_g = exact_g - base_g`，按 `(rem_g, grade)` 降序分配剩余 `K - sum(base_g)` 个名额，保证 `sum(allocated_g) == K`。
   - 若库存限制导致部分等级实际可用少于名额，剩余缺口按相同最大余额规则二次分配，最终满足 `sum(allocated_g) == min(K, total_available)`。
4. **半开区间扬沙冲突判定**：
   - 车队驻营区间 `[c_start, c_end)` 与扬沙窗 `[w_start, w_end)` 冲突当且仅当 `max(w_start, c_start) < min(w_end, c_end)` 且 `(visibility_m < min_visibility_m or severity in {"SEVERE", "EXTREME", "WARNING"})`。
   - 时效新鲜度衰减：`freshness = 0.5 ** (max(0.0, age_min) / half_life_minutes)`；`age_min < 0` 钳位为 `0.0` 并标记未来时间戳异常。
5. **NDCG@k / Recall@k / MRR**：
   - `DCG@k = sum_{i=1..min(k, |P|)} (2 ** rel_i - 1) / log2(i + 1)`，`NDCG@k = DCG@k / IDCG@k`。
   - 退化状态显式编码：`EMPTY_RELEVANT_SET`、`EMPTY_PREDICTIONS`、`ALL_NEGATIVE_BUCKET`、`K_NON_POSITIVE`，以上场景均返回 `0.0` 指标而非报错或虚高返回 `1.0`。

## 3. 持久化与哈希链契约

- SQLite WAL 表：`desert_policies`、`desert_policy_history`、`bivouac_audit_chain`。
- 策略 `config_hash`：`sha256` 作用于键序规范化的策略 `payload` JSON 字符串。
- 审计链：`prev_hash` 首条为 `"GENESIS"`，后续每条 `entry_hash = sha256(canonical_json(seq_no, timestamp_utc, convoy_id, policy_version, config_hash, ranked_camp_ids, excluded_camp_ids, prev_hash))`。
- 导出：必须经临时文件 `flush + os.fsync` 后通过 `os.replace` 原子落盘。

## 4. HTTP API 列表

- `GET /healthz` -> `200 OK`，返回运行状态、`storage_mode` 与激活策略版本。
- `GET /routes` -> `200 OK`，返回所有可用端点及方法说明。
- `GET /api/dune/policies` -> `200 OK`，返回激活策略与历史修订列表。
- `POST /api/dune/policies/publish` -> `200 OK` / `409 Conflict` / `503 Read-Only`。
- `POST /api/dune/policies/rollback` -> `200 OK` / `404 Not Found` / `409 Conflict` / `503 Read-Only`。
- `POST /api/dune/rank` -> `200 OK`，返回精排打散结果、剔除扬沙窗营地与审计回执。
- `GET /api/dune/logs` -> `200 OK`，返回审计日志列表及全链校验结果。
- `POST /api/dune/ndcg` -> `200 OK`，返回 `NDCG@k`、`Recall@k`、`MRR` 批量评估报告。
