# Mapping seed 与搜索预算观测

2026-12-03 已在独立 worktree 构建 seeded Timeloop，基于 DOSA Timeloop revision `140e9987ca0d29acd7a524deb8741bcc63d7d799`。补丁在 `patches/timeloop-seeded.patch`，构建入口为 `scripts/build_seeded_timeloop.sh`。DOSA 原始源码及默认二进制未覆盖。

```bash
cd /data6/user21312216/rsi-demo
bash run.sh run --mode rsi-fixed --workload resnet50 --seed 0 --mapping-seed 7 --max-evals 4 --wall-seconds 180
```

`--seed` 控制外层架构提案；`--mapping-seed` 控制内层 mapper。显式指定后使用 `timeloop-seeded/bin/timeloop-mapper`；没有指定时沿用原始 Mapper。当前 CLI 显式 mapping seed 开放给有限动作 RSI 模式。原生只支持本工程验证过的单线程 random mapper。每层实际 seed 为 `(base_seed + 当前请求中层索引) mod 2^32`；若截取单层作为新请求，其索引为 0，因此实际 seed 就是 base_seed。原生三个随机维度使用固定偏移派生种子；不同 seed 不保证指标必定不同。

每次原生调用日志输出 `RSI_RANDOM_SEED` 作为接收确认，worker 拒绝未确认 seed 的成功结果。日志中的 `RSI_SEARCH_COUNTS` 保存尝试及有效计数，正常退出时可给出最终计数，进程被强制终止时只能给出最后一次已刷盘观测。有效映射包括搜索可能重复访问的映射，不代表不同 mapping 数。

`EvaluationRecord.mapping_search` 按层保存 `mapper_seed`、`requested_valid_mappings`、`actual_valid_mappings`、`attempted_mappings`、`search_stop_reason`、`count_is_final`、`seed_acknowledged` 和 `mapper_wall_seconds`。`cost.mapping_search` 汇总已知计数、时间和 seeds；`counts_complete=false` 时汇总计数是已知观测下界，不能当作最终总数。超时记录不包含部分网络分数。

协议哈希包含 seed 配置、worker、Mapper、动态模型库、用户目录下的 libconfig/yaml-cpp 依赖以及可用的构建元数据。旧记录仍可读，但新旧协议不应直接混作相同条件下的结果。

## 验收

64 项测试通过。真实验收产物：`runs/mapping-seed-acceptance-20261203`，m4、ResNet50 层 0/13/16、size 20、seed 0/1/2、每 seed 重复两次，18/18 完成；相同 seed 的指标与 mapping 文件 SHA-256 相同，不同 seed 的三个层均出现不同 EDP。跨 seed 样本 CV 分别为 0.501、0.324、1.123；仅三个 seed，作为工程验收，不能形成统计泛化结论。另有真实 1ms 超时验证，正确保存 timeout 和不完整计数。

完整 ResNet50 运行 `20261203-100315-6f8703a1`，外层 seed 0、mapping seed 7，三次搜索加一次 model replay，`completed_verified`，36.84 秒，事件回放与保存状态一致。构建信息和验收数据见 `docs/experiments/mapping-seed-20261203/`。

## 旧实验汇总修正

在完善协议时发现旧 probe 把层出现次数加权了两次。原始 Mapper 单层行保留，`scripts/correct_mapping_probe_weights.py` 从这些行重算，仅在跨层聚合时加权一次；修正产物以 `corrected-` 命名。旧目录 README 顶部已撤回旧加权表格和相关排名结论。新 probe 对单层请求固定 count=1，聚合时才使用原始出现次数。
