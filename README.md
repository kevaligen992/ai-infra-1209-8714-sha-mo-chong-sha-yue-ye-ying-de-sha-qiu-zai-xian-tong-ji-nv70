> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# Dune Camp Rank (`dune_camp_rank`)

沙漠冲沙越野营地精排与沙丘坡度打散及扬沙窗重排服务（纯 Python 3.11 标准库实现）。

## 核心能力

- **领队车队上下文规整** (`convoy_ctx_prep`)：清洗多源营地文本（BOM、零宽字符、全角数字、Emoji 符号），校验 4WD 轴距、防脱圈胎压 PSI、太阳高度角炫光阈值及目标驻营 UTC 时间窗。
- **沙丘地形 Welford 稳健标准化** (`sandslope_welford_norm`)：对滑沙坡角、沙层紧实度贯入阻力与地表热负荷执行单遍 Welford 在线方差归一化，避免高基准偏移下的灾难性相消与零方差除零崩溃。
- **沙脊安全精排与批不变校准** (`crest_safety_ranker`)：基于最大值平移的 LogSumExp / Softmax 抑制极端 logit 溢出，采用排序规约保证单条与整批打分严格一致，并响应策略 `config_hash` 变更失效缓存。
- **沙丘坡度等级打散与配额守恒** (`dunegrade_div_mix`)：通过 Hamilton 最大余额配额守恒与滑动窗口连屏约束，在 `beginner_pan`、`moderate_ridge`、`steep_slipface`、`star_crest` 与盆地地貌间实现均衡打散。
- **扬沙能见度半开窗剔除与时效重排** (`duststorm_age_rerank`)：严格按 `[start_utc, end_utc)` 半开区间剔除沙尘扬沙低能见度冲突窗，结合观测新鲜度指数衰减重排并联动策略缓存失效。
- **可核查发车单与部分扣下** (`dispatch_manifest`)：签发带 SHA-256 条目摘要与链式单头哈希的发车单供领队独立核查；判定只依赖仿射不变量（z 分数与相对量程退化判据），地形仪换单位/挪零点不改判，读数分批或整批送达结论逐位一致；校准撤回后受影响旧结论不得出单，缺测/险坡营地单独扣下不拖整单，迟到补测证明安全后重新入单；十万条读数增量引擎较朴素全量重算基线耗时降两成以上、峰值内存不超 1.5 倍。
- **策略版本库与乐观锁降级** (`desert_policy_vault`)：基于 SQLite WAL `BEGIN IMMEDIATE` 实现版本乐观锁发布、灰度与回滚，支持只读文件系统/路径阻塞降级，并向精排、重排与审计模块广播失效通知。
- **宿营排单哈希链审计与原子导出** (`bivouac_rank_log`)：维护 SHA-256 防篡改审计链并支持 `NamedTemporaryFile + fsync + os.replace` 原子 JSON 导出。
- **离线排序指标评测** (`dune_ndcg_eval`)：计算 `NDCG@k`、`Recall@k` 与 `MRR`，显式区分空相关集、空预测集与全负样本桶。

## 快速运行

```bash
# 运行标准测试集
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 运行正常示例与退化场景演示
PYTHONPATH=src python3 -m dune_camp_rank.cli demo
PYTHONPATH=src python3 -m dune_camp_rank.cli degraded

# 启动 HTTP JSON 服务
PYTHONPATH=src python3 -m dune_camp_rank.server --host 127.0.0.1 --port 8000
```

## CLI 子命令

- `demo`：加载标准营地候选与车队上下文执行全链路排序并输出 JSON。
- `degraded`：加载脏数据、极端 logit、零方差地形及只读降级路径验证系统鲁棒性。
- `rank --input <json_path>`：对自定义车队和候选营地 JSON 执行精排与重排。
- `dispatch --input <json_path>`：签发可核查发车单（支持 `revoked_calibration_ids` 与 `late_readings` 演示撤回与补测重新入单），`--export` 原子导出全部已签单。
- `policy list|publish|rollback`：查看、发布（带 `--expected-version` 乐观锁）或回滚排序策略。
- `ndcg --input <json_path> --k 5`：对排序预测结果计算 `NDCG@k`、`Recall@k` 与 `MRR`。

终端压测：`PYTHONPATH=src python3 scripts/bench_dispatch_manifest.py`（十万条读数，校验耗时/峰值内存达标与两引擎结论逐位一致）。

## HTTP 接口

- `GET /healthz`：健康检查与数据库运行模式探针。
- `GET /routes`：列出服务公开路由清单。
- `GET /api/dune/policies`：查询策略版本与当前激活的 `config_hash`。
- `POST /api/dune/policies/publish`：乐观锁发布新策略并广播下游缓存失效。
- `POST /api/dune/policies/rollback`：回滚至指定历史版本策略并刷新下游缓存。
- `POST /api/dune/rank`：执行营地精排、坡度打散与扬沙半开窗重排。
- `POST /api/dune/dispatch`：签发可核查发车单，缺测/校准撤回/险坡营地单独扣下，迟到补测重新入单。
- `POST /api/dune/dispatch/revoke`：撤回一段地形仪校准周期，后续出单自动拦截受影响旧结论。
- `GET /api/dune/logs`：读取哈希链排单审计日志并附带链校验结果。
- `POST /api/dune/ndcg`：批量评测 `NDCG@k`、`Recall@k` 与 `MRR`。
