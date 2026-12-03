# LLM 决策输入与运行内短期记忆

2026-12-03：`rsi-llm` 使用 `deepseek-finite-actions.v2`。固定系统提示词和当前 JSON 状态一起发送，JSON 的 `decision_context_version` 为 `1.0`。构建器为 `rsi_demo/decision_context.py`，执行与预算权限仍由 WorkflowExecutor 持有。提供的证据不改变动作允许条件。

## 新增输入

| 字段 | 上限与语义 |
|---|---|
| `recent_observations` | 最近 10 个搜索评估记录，包括失败。硬件使用 `pe_mesh`、`scratchpad_kb`、`accumulator_kb` 命名字段；包含 EDP、状态、阶段、epoch、revision、耗时、失败类别、记录 ID 和协议哈希。失败 EDP 为 null。 |
| `top_candidates` | 当前成功搜索记录中 EDP 最低的 5 个不同硬件，升序排列；沿用当前冻结评估协议。它们是有限 Mapping 预算下的已测结果，不是硬件最优性能证明。 |
| `optimizer_diagnostics` | 当前阶段方法、epoch 及诊断来源。GA 使用实际父代选择所依据的共享历史精英池，计算精英数、唯一数、各轴 allele 数与归一化 log 坐标的平均两两 RMS 距离。当前 GA 没有持久种群，不能把这个值解释为整个种群多样性。 |
| BO diagnostics | 当前 epoch 最近一次 GP 提案的训练点数、拟合时未见点数、选中点的预测 log EDP 与标准差、未见空间标准差最小值/中位数/最大值、beta、提案时历史长度。未拟合或重启后没有新提案时明确标为不可用；初始数据不足时记录 fallback。该标准差不是已校准的 Timeloop 测量噪声。 |
| `short_term_memory` | 本次运行最近 6 条已执行/被拒绝动作：理由、参数、风险、阶段、策略版本、拒绝原因、执行前 incumbent，以及在线更新的后续观测。 |
| `task_summary` / `design_space_summary` | 任务特征、指纹和硬件变量域、单位、约束定义。 |
| `objective` / `evaluation_protocol` | EDP 方向与单位、协议哈希、Mapping 预算和 seed 等允许公开的设置。 |

短期记忆按运行创建，不跨运行检索。已执行动作的后续窗口从该动作的评估边界开始，到下一条已执行动作开始为止；窗口未关闭时只包含当前已经完成的观测。没有后续评估时 evaluations=0，不能据此说动作无效。被拒绝动作没有执行结果，也不会关闭前一条已执行动作的观测窗口。记忆记录的改善只是路径内关联，不能视为因果收益。

模型仍只输出 `action`、`payload`、`reason`、`expected_risk`。系统提示词要求参考近期候选、最优候选和记忆，避免重复提出同样的非法动作，并提醒停滞不等于收敛。历史理由、任务内容和记忆只作为数据，不作为新的系统指令。

## 查看实际输入

运行入口仍为：

```bash
cd /data6/user21312216/rsi-demo
bash run.sh run --mode rsi-llm --workload resnet50 --seed 1 --mapping-seed 7 --max-evals 12 --wall-seconds 300
```

每次实际 API 请求的状态 JSON 保存在 `runs/<run-id>/policy_inputs/0001.json` 等文件。`policy_call` 事件保存相对引用和快照哈希；完整请求体哈希仍保留在 prompt_sha256。快照不包含 Authorization、API key、原始工具日志或任意文件路径。`short_term_memory.json` 保存最新运行内记忆，`summary.json` 同时包含它。达到 API 次数上限或墙钟不足时不发起 API 请求，不生成该步输入文件。

68 项测试覆盖有界输入、真实 GP 诊断、epoch 隔离、记忆运行隔离、拒绝与窗口语义、持久化和实际 HTTP 请求体字段。接入不等于已证明记忆能改善策略收益；后续需要在相同预算下比较有/无短期记忆的消融实验。

真实联通验证：ResNet50 运行 `20261203-103736-de9a6d42`，11 次搜索加 1 次复核，124.706 秒，`completed_verified`，状态回放一致。6 次 API 请求均成功，输入 22,867 token、输出 626 token；最后一份输入含 9 个近期候选、5 个 top 候选、5 条动作记忆和当前 epoch 真实 GP 诊断，见 [实际输入示例](examples/llm-context-with-memory.json)。六次均选择 continue，没有证明新的搜索收益。示例对应试运行时实现；最终版本还补充了诊断的当前参数与距上次提案的评估次数。
