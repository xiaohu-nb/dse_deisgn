# RSI 搜索方法适配：两人任务单

v0.3 执行层更新（2026-12-02）：先阅读 [workflow-v1.zh.md](workflow-v1.zh.md)。优化器从共享历史提案，仿真和扣账统一由 WorkflowExecutor 管理；通过 `configs/workflows/random-ga-bo.yaml` 测试多阶段组合。不要在 GA/BO 内部直接启动 Timeloop 或维护第二份预算。下面的通用插件 API 仍需按工程设计接入。

v0.4 已加入 [有限动作 RSI Controller](rsi-controller-v1.zh.md)。方法适配时须明确 epoch reset 重置哪些私有状态，并测试它不会清空外部评估历史、最优解与预算；对照实验采用 `rsi-fixed` 和相同阶段 seed，避免把执行路径差异误判成策略收益。

目标：在相同 TaskSpec、DesignSpaceSpec、EvaluationRecord 和 Timeloop 协议下，分别实现 GA 与 BO 的适配版本；用固定预算比较它们是否比当前基线更有效。先验证工程与单任务效果，不以 3 个 seed 声称普遍优势。

## 开工前：项目负责人

当前 `rsi_demo/optimizers.py` 将随机、GA、BO 放在同一个 `Proposers.ask()` 中；数据契约已版本化，但优化器插件注册/调度还没实现。先建一个短 Issue/PR，把现有方法包进统一 `OptimizerPlugin` API，并加注册表和合约测试。接口沿用 [工程设计](engineering-design.zh.md) 的 `initialize / ask / tell / state_dict / load_state_dict`；`ask` 返回命名候选，外层预算与 evaluator 仍由 controller 管理。冻结后再让两位成员并行，避免改同一核心文件。

## 成员 A：GA 负载/搜索状态适配

**先读：**

- `rsi_demo/optimizers.py`：当前精英交叉变异基线。
- `rsi_demo/space.py`：DesignSpaceSpec、命名候选和可行性约束。
- `rsi_demo/specs.py`：EvaluationRecord 字段和验证规则。
- `tests/test_core.py`：现有约束、重复候选和预算测试。

**实现：**在 `plugins/optimizers/ga_adaptive.py` 新建插件，不直接改 `controller.py` 或 evaluator。建议聚焦两个可测机制：按种群多样性调变异率；对越界候选做确定性的 repair 或拒绝并记录原因。参数经 manifest 暴露，如 `population_size`、`mutation_rate_min/max`、`diversity_threshold`。

**提交：**插件代码、manifest、单元/合约测试、GA 原版与适配版的固定预算结果，以及一页说明“改了什么、为什么、失败时怎样退化”。

## 成员 B：BO 预算感知适配

**先读：**

- `rsi_demo/optimizers.py`：当前 GP + LCB 基线。
- `rsi_demo/task.py`：TaskSpec 特征及其来源。
- `rsi_demo/space.py`：变量归一化、可行候选枚举。
- `rsi_demo/specs.py`：每条评估的 EDP、耗时和失败状态。

**实现：**在 `plugins/optimizers/bo_cost_aware.py` 新建插件，不直接改 controller/evaluator。建议聚焦一个假设：当候选评估耗时差异明显时，用“预期改进 / 预计评估成本”选候选；数据不足、代理模型失败或剩余预算不足时，明确回退到可行的 BO/随机提案。参数经 manifest 暴露，如 `acquisition_beta`、`cost_exponent`、`min_training_points`。

**提交：**插件代码、manifest、单元/合约测试、标准 BO 与成本感知 BO 的固定预算结果，以及一页说明“成本估计怎么来、成本模型失准会怎样”。

## 共用验收

- 只使用冻结的插件 API；候选必须是 DesignSpaceSpec 中的命名值，执行器仍负责最终合法性校验。
- 不修改目标公式、Timeloop 设置、预算计费、负载切分和历史记录协议；需要改协议时先单独提案并重跑对照。
- 每个 PR 有 manifest、能力/限制声明、seed 可复现测试、失败和状态恢复测试；超时或失败不能产生部分 EDP。
- 第一轮统一跑 `resnet50`，固定 8 个架构调用（含 verification）、seed 0/1/2；比较原方法与适配方法的 best-so-far EDP、墙钟、失败率和验证结果。
- 通过代码验收后再扩到 `resnext50_32x4d` 和 `rnnt`，检查适配是否随任务变化及是否负迁移。不同 workload 的结果分开报告，不把 3-seed 小样本写成显著性结论。
- 每位成员独立分支和 PR：`feat/ga-adaptive`、`feat/bo-cost-aware`。不提交 `runs/`、`data/`、API key 或大体积仿真产物；报告通过 run ID、协议哈希和汇总 JSON 追溯。

## 交付顺序

1. 项目负责人冻结并测试插件 API。
2. 两位成员并行实现 GA 与 BO 插件，各自先交测试，再交 ResNet50 对照结果。
3. 项目负责人集成，通过合约测试后运行统一矩阵。
4. 根据多任务结果决定是否把方法参数交给 DeepSeek 选择；若某个方法在所有任务都稳定占优，应如实报告，不强行引入 selector。

代理筛选单独作为后续 Issue，不与两位成员第一轮 GA/BO 适配并行混做。负责人先用当前完整 Timeloop 结果测 245 点穷举成本并整理同协议训练快照；确认代理训练和校准成本可能被节省的仿真成本覆盖后，再启动 predictor + promotion policy 工作。该任务的设计接口见 `docs/engineering-design.zh.md` 第 4.6–4.7 节。
