# Workflow v1：执行层与状态记录

实现日期：2026-12-02。对应 v2 设计的 Phase 1 和基础 Phase 2。入口仍为服务器 `/data6/user21312216/rsi-demo`，复用 `dosa` conda 环境与外部 DOSA。

## 当前能力

执行顺序为 `TaskSpec + DesignSpaceSpec + ExperimentSpec → WorkflowSpec → Validator → Executor → EvaluationRecord → WorkflowState`。

- `rsi_demo/workflow.py`：工作流构建、语义校验、受限 revision、预算账本、执行器、状态构建与事件回放。
- `rsi_demo/controller.py`：候选提案与决策入口，把原有优化器接到执行器；统一维护历史和 incumbent。
- `schemas/workflow-spec.v1.schema.json`、`schemas/workflow-state.v1.schema.json`：对外结构契约，版本为 `1.0`。运行时使用标准库语义校验，同时检查冻结引用、阶段顺序、总预算和参数适用性，不依赖 jsonschema。
- `configs/workflows/random-ga-bo.yaml`：可直接运行的固定多阶段示例。

旧的 `random/ga/bo/adaptive/llm` 入口保留，包括共同两次随机预热、原有候选 RNG 与 GA/BO 实现。其 search 阶段标为 `controller_selected`：固定方法对照也包含预热，不是从第一步始终使用 GA/BO。`--workflow` 模式严格执行 YAML 中的固定阶段，不插入额外预热。

Timeloop mapper、每层 mapping 搜索与网络目标聚合保持原协议。原生 mapper RNG 尚未受外层 seed 控制；相同外层候选序列不保证仿真结果逐值一致。

## 固定工作流运行

```bash
cd /data6/user21312216/rsi-demo
bash run.sh run --workload resnet50 \
  --workflow configs/workflows/random-ga-bo.yaml \
  --seed 22 --max-evals 8 --wall-seconds 180
```

YAML 仅声明搜索阶段。系统自动追加一次 incumbent 的固定 mapping 复核：

```yaml
schema_version: "1.0"
stages:
  - stage_id: warmup
    optimizer: random
    candidate_evaluations: 2
  - stage_id: genetic
    optimizer: ga
    parameters:
      mutation_rate: 0.4
    candidate_evaluations: 3
  - stage_id: bayesian
    optimizer: bo
    parameters:
      acquisition_beta: 1.5
    candidate_evaluations: 2
```

搜索阶段预算之和加一必须等于本次配置的 `max_architecture_evaluations`。阶段 ID 唯一，不能使用保留 ID `verify`。各阶段预算为正整数。GA 仅开放 `mutation_rate ∈ [0.1,0.8]`；BO 仅开放 `acquisition_beta ∈ [0.5,3.0]`；Random 无可调参数。未注册优化器、任意命令、表达式和额外字段会被拒绝。

`--workflow` 不能与 `--mode` 或 `--memory` 同用。所有搜索阶段共享一份历史、一个 proposer RNG 和一个全局 incumbent；阶段切换不会清空观测。BO 从之前阶段的真实记录训练；数据不足时仍按现有优化器逻辑回退提案。

## 冻结对象与 revision

ExperimentSpec 冻结目标、约束、任务/空间指纹、评估协议与总预算。WorkflowSpec 引用这些对象。运行时复查 evaluator 与返回记录的实验 ID、候选、空间、协议和 fidelity，禁止把其他实验结果混入本次搜索。

旧的规则控制器或 DeepSeek 改变方法/参数时，通过 `revise_workflow` 追加新 revision，保存旧值、新值、决策引用、原因、状态证据、控制器来源和策略版本。每个 revision 的哈希包括其版本和父版本。

- `workflow_revisions/0000.json` 起：每个版本独立保存，运行中不覆盖历史版本。
- `workflow_spec.json`：当前版本视图。
- `workflow_revision` 事件：完整新版本与 patch，可关联 decision event。

本阶段的 revision 只允许已有优化阶段的算法和两个受限参数变更。固定 YAML 阶段不允许在线修改。LLM 仍为已有的下一步方法选择器，尚未升级为完整 WorkflowPlanner，也没有增加真实 API 调用验证。

## 预算语义

预算单位为**一次完整候选网络评估**，包含最终复核与失败调用，不是一个层、一个 mapping 或一次原生工具调用。例：ResNet50 的七个候选，各有 24 个唯一层，产生 168 次 mapper 调用；复核产生 24 次 model 调用；候选预算合计为八。

账本流程：

1. `reserve` 原子占用一个阶段名额，尚未消耗，可在启动前释放。
2. `start` 将 reserved 转成 spent，并在调用 evaluator 前持久记录。运行中的调用已计入消耗。
3. `finish` 关闭 active call，累计返回记录的 mapper/model 成本。失败、超时不退款；重试如另行发起，必须再扣一次。

始终满足 `spent + reserved + available = total`，并受到各阶段上限约束。若 evaluator 抛出异常、未返回可验证记录，候选预算仍已消耗，`unknown_tool_cost_calls` 增加；原生调用数只报告已知值，不把未知成本当作已证明为零。

搜索调用传入的超时扣除预留复核时间。墙钟不足或空间耗尽时结束当前阶段、跳过后续搜索阶段，再尝试复核。无可行 incumbent 时跳过复核。阶段 `completed` 表示阶段已结束，不表示一定用满配额；实际用量以账本为准。启动、清理与写盘仍有小量时间误差。

锁保证候选预算预订不会并发超限；当前 executor 本身按阶段串行执行，不支持并行仿真调度。GA/BO 训练与 LLM 决策耗时包含在会话墙钟中；尚无 CPU/GPU 秒或费用细账。

## WorkflowState 与回放

状态只从搜索 EvaluationRecord、阶段状态和账本构建，包含成功/失败数量、best EDP、近期改善、近期失败率、预算与剩余墙钟。复核成本进入账本，但复核不作为新的搜索训练点。

`candidate_diversity` 当前明确指**已评估 candidate ID 的唯一比例**，不是空间覆盖或几何多样性；默认禁止重复，通常为 1，暂不适合单独作为切换触发信号。`recent_relative_improvement` 比较最近窗口与此前全部有效记录的 best；没有此前有效记录时为零。

每次阶段迁移、调用预订/开始/完成/错误、策略修改和决策均保存事件。状态快照保存剩余时间，避免回放时读取当前时钟：

```bash
bash run.sh replay runs/20261202-094406-1ac44d7f
```

回放从事件中的 workflow 定义/revision、评估结果与账本快照重建状态；输出 `matches_saved_state: true` 时退出码为 0。不会启动 Timeloop、调用 LLM 或继续搜索。历史 v0.2 的日志缺少这些事件，不能用此命令回放。

当前不支持作业暂停后恢复、进程崩溃后的自动续跑、跨进程账本事务或损坏日志修复。发生异常时保留已启动调用的扣账，标记 failed/cancelled，并跳过尚未启动阶段。

## 验收与下一步

服务器最终运行 `python -m unittest discover -s tests -v`：28 项测试全部通过。覆盖原入口候选序列兼容、多阶段共享历史/最优解、参数传递、并发预订、失败与异常扣账、协议漂移拒绝、非法模板拒绝、墙钟停止、revision 存档，以及每个状态快照的日志回放。

真实 smoke：`runs/20261202-094406-1ac44d7f`，ResNet50、seed 22、2 Random + 3 GA + 2 BO + 1 verify，`completed_verified`，71.811 秒，168 mapper / 24 model，最终状态回放一致。这是工程验证，不作为算法收益证据。

最终代码的旧入口 smoke：`runs/20261202-095013-093dc58d`，ResNet50、adaptive、seed 23、一搜索候选加一复核，`completed_verified`，17.089 秒，24 mapper / 24 model，最终状态回放一致。

下一步先定义有限动作的输入/输出和状态触发规则，实现可测试的 reinitialize / reallocate / stop，再让 LLM 提出受校验的 Workflow patch。之后用多个预算、三个及以上 seed、按模型家族留出的验证集比较固定工作流、规则和 LLM。代理筛选与自动 Policy 晋级仍为后续阶段。
