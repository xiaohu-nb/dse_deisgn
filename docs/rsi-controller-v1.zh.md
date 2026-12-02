# 有限动作 RSI Controller v1

实现日期：2026-12-02，项目版本 v0.4。此阶段实现任务内工作流适配与候选策略经验归档，使用真实 Timeloop 评估；尚无自动发布全局 Policy 或跨任务泛化结论。

v0.4.1 更新：六动作由 `WorkflowExecutor.apply_action()` 统一校验和提交；`switch/stop` 在执行器中完成阶段迁移，预算与 workflow 在同一 idle-boundary commit 中变更。在线调用和验收方式见 [online-executor.zh.md](online-executor.zh.md)。

## 设计边界

```text
WorkflowState + 阶段观测 + 可用动作 + 成本
        → Policy.decide(context, number)
        → ActionRequest
        → FiniteActionController.apply 校验
        → Workflow revision / 阶段迁移 / 预算调整
        → 原有候选提案 + WorkflowExecutor.evaluate
        → 评估反馈 + action_followup + 候选经验
```

策略只能输出动作。执行器拥有任务、设计空间、历史、incumbent、预算和工具调用权限。决策只发生在串行评估结束后的边界；默认每阶段开始时和之后每两次评估决策一次。

`rsi-rule` 使用显式规则；`rsi-fixed` 通过同一执行链路始终输出 continue，用于匹配对照。旧的 `adaptive/llm/random/ga/bo` 入口保留。**旧 `--mode llm` 仍只选择下一步方法，没有自动接入这套六动作接口。**

## 六个动作的强制语义

| 动作 | 参数 | 行为与限制 |
|---|---|---|
| continue | 无 | 保持当前阶段，继续提案；不新增 workflow revision |
| modify | parameters | 只修改当前优化器适用的白名单参数；必须产生实际变化 |
| reinitialize | strategy、initial_candidates | 新建 optimizer epoch，派生新 seed，安排 1–3 次初始化提案；保留全部历史与 incumbent，不重置预算 |
| switch | target_stage | 只前进到已声明的下一搜索阶段；当前阶段标为 stopped，不允许回退/跳转到 verify |
| reallocate | source_stage、target_stage、amount | 在当前/未来未结束的搜索阶段之间转移未消耗额度；总量守恒，verify 额度不可动 |
| stop | 无 | 停止后续搜索，保留最优解与所有记录；时间允许时执行最终固定 mapping 复核 |

所有非 continue 动作追加 revision。每个请求引用 `based_on_revision` 和 `state_fingerprint`，拒绝过期状态和重复 action ID。已完成/停止/跳过的阶段不可改写。动作不改变 TaskSpec、DesignSpaceSpec、EDP、硬约束、总预算或 evaluator protocol。

switch 不会把剩余额度自动送到下一阶段。若需要转移，必须先显式 reallocate，再 switch；默认同一决策边界最多两个动作支持这个过程。未转移的额度留在已停止阶段，不会被隐式复用，所以有的 run 会在总预算尚未用满时结束。可用预算统计仍包含这些未消耗额度，具体是否能使用还受阶段状态限制。

reallocate 可以把未来阶段额度降为零；执行到该阶段时标记 skipped。当前阶段额度不得低于 spent，存在 active/reserved 调用时禁止调整。账本的转移操作与预算预订使用同一把锁；当前调用链仍为串行，尚无并行仿真调度和跨进程事务。

## reinitialize 的当前含义

当前 Proposers 中的 GA 从共享历史即时构建精英集合，BO 每次从历史重建 GP，没有持久种群或可清空的模型对象。此处不声称重置了这些不存在的内部状态。

本版本创建新 epoch，重置该 epoch 的提案 RNG，再执行有限批次的注册初始化方式：

- `global_random`：从全局未见可行候选随机选取。
- `incumbent_neighbors`：按归一化 log 坐标到当前 incumbent 的距离排序，从距离最近的 25% 未见可行点中采样。没有 incumbent 时拒绝。

初始化批次结束后，原算法继续使用**全部**当前任务观测。所有历史候选仍参与去重；重启不会重复评估旧点。每个新候选正常扣账。未来接入持久 GA/BO 插件时，可把 epoch 映射到插件 `initialize/reset`，仍须保留外部历史、最优解和已扣预算。

## 状态、触发规则与防抖

控制上下文保留 WorkflowState，另外提供阶段级成功/失败数、近期失败率、阶段改善、剩余配额、未见点数、近期耗时、当前 epoch、距上次调整的评估次数及 allowed_actions。

`stage_relative_improvement` 比较最近窗口之前的 stage best 与当前 stage best；没有足够此前有效记录时为 null，不把“未观察到改善”误判为停滞。坐标跨度 `recent_coordinate_spread` 已提供给策略，当前规则尚未使用；它与旧状态中的 candidate ID 唯一比例不同。

默认规则优先级：

1. 无未见点或估计搜索时间不足：stop，并保留复核时间。
2. 近期阶段失败率达到 50%：允许时进行一次 global_random 重启，否则尝试下一阶段。
3. 至少已有一个此前有效观测，且最近四次观测累计改善不足 1%：优先 switch；最后一个阶段可以尝试一次重启。
4. GA 阶段已有两个可行观测：将 mutation_rate 调为 0.25。
5. 当前阶段持续改善、未来阶段尚有超过一次配额：可以从下一阶段借用一次未消耗额度；保留下一阶段至少一次配额。
6. 其余 continue。

这些是版本化的人工基线规则，不是模型学到的经验。动作还受最少两次阶段观测、两次评估冷却期、每阶段最多一次重启等限制。stop 不受这些观察门槛限制；校验失败不启动额外仿真，记录 rejection 后回退 continue；累计三次拒绝后回退规则策略。策略调用异常同样回退继续原计划。

配置位于 `configs/demo.yaml` 的 `rsi_controller`；优化器参数范围仍为 GA mutation_rate `[0.1,0.8]`，BO acquisition_beta `[0.5,3.0]`。modify 不允许用 GA 修改 BO 参数或改动 mapper timeout。

墙钟同时覆盖控制、候选生成/BO 拟合、原生评估、写盘及复核。启动评估前重新计算剩余搜索时间，防止耗时提案拿着旧 timeout 启动调用。另记录 policy 调用时间、动作处理时间、提案时间、拒绝数与真实 mapper/model 调用数；这些分项不等于全部进程资源用量，也不代表 CPU/GPU 秒。

## 入口与匹配对照

```bash
cd /data6/user21312216/rsi-demo

# 小预算接口验证；自动分成 warmup 2 / GA 3 / BO 2 / verify 1
bash run.sh run --workload resnet50 --mode rsi-rule --seed 0 --max-evals 8 --wall-seconds 180

# 相同执行器、阶段 seed 派生方式、初始参数和预算；固定流程对照
bash run.sh run --workload resnet50 --mode rsi-fixed --seed 0 --max-evals 8 --wall-seconds 180

# 更长阶段，更有机会观察到停滞与预算调整；不保证每种动作都会触发
bash run.sh run --workload resnet50 --mode rsi-rule \
  --workflow configs/workflows/rsi-actions.yaml --seed 0 --max-evals 14 --wall-seconds 240

# 替换成实际运行路径；不启动工具、不恢复作业
bash run.sh replay runs/<run_id>
```

旧 `--workflow` 固定运行模式共用一个 proposer RNG；新的有限动作运行时按 stage seed + epoch seed 创建 proposer，因此不应直接把旧模式与新模式的差异全部归因于 RSI。正式对比优先采用 `rsi-fixed`，控制初始化、seed、协议和预算，并报告实际消耗。原生 Timeloop mapper RNG 仍未受外层 seed 控制。

小预算可能只触发 continue/modify。验证六动作语义依靠可控合约测试；不应为了展示动作数量而强制在真实实验中插入无依据切换。后续研究矩阵至少采用三个 seed、多个预算和按模型家族留出的任务；先验证动作集和规则，再测试 LLM 的额外收益。

## 文件与接口

- `rsi_demo/rsi_controller.py`：ActionRequest 格式校验、决策上下文和规则/固定策略；保留 apply/propose 兼容转发。
- `rsi_demo/executor_actions.py`：执行器内部动作校验、统一提交与 epoch 提案适配。
- `rsi_demo/rsi_runtime.py`：决策边界、执行循环、拒绝回退、动作后续观测与产物持久化。
- `rsi_demo/workflow.py`：执行器拥有 apply_action/propose/next_search_stage、真实记录和 incumbent；账本负责动作提交和关闭阶段后的预算阻断。
- `schemas/rsi-action.v1.schema.json`：对外动作契约。
- `schemas/workflow-spec.v1.1.schema.json`：固定阶段优化器 + epoch + 六动作；允许重分配后的零搜索配额。
- `schemas/workflow-state.v1.1.schema.json`：增加 stopped 终态；旧 v1.0 文件与回放仍受支持。

未来 LLM 适配器实现 `decide(context, number) -> ActionRequest`。当前 Python 入口允许注入实现该接口的 policy，测试通过这一接口覆盖全部动作；模型输出必须经过同一个 apply 校验。LLM 仅看到可序列化的上下文，不持有 evaluator 或 ledger。API 请求应采用剩余搜索墙钟内的 timeout，并记录 token/调用成本；本次没有新增真实 LLM 请求或使用聊天中的历史密钥。

ActionRequest 示例（引用必须取自当时上下文，不能照抄）：

```json
{
  "schema_version": "1.0",
  "action_id": "action-3",
  "based_on_revision": 0,
  "state_fingerprint": "<64位当前状态SHA256>",
  "action": "modify",
  "payload": {"parameters": {"mutation_rate": 0.25}},
  "reason": "当前 GA 阶段已有两个成功评估，尝试降低变异率",
  "expected_risk": "可能过早集中到局部区域"
}
```

## 经验库与验证边界

每个 run 的 summary 增加 `rsi_actions`、`rsi_cost`、`rsi_policy`。日志增加 proposed/rejected/applied/followup 事件，继续保存每个 workflow revision 和状态快照。HTML 报告显示动作轨迹和控制成本。

完成后 SQLite session 条目增加 `strategy_experience`：任务/空间/评估协议指纹、策略版本、工作流引用、动作序列、后续窗口、最优解变化与评估成本。状态为 `candidate_unvalidated`，仅为路径内描述性证据。相邻动作窗口可能重叠，**不能把所有改善归因于最后一个动作，也不能据此自动晋级策略**。当前仍只检索架构候选，没有根据这些条目自动归纳跨任务规则。

当前验收：49 项测试通过，覆盖旧入口回归与六动作组合、过期/重复动作、参数适用性、重启保留历史/最优解、预算守恒与预订竞争、零预算跳过、切换不隐式转移、stop 复核、异常回退、提案超时、每个状态快照的事件回放。

真实 ResNet50 工程 smoke（每次 7 个搜索候选 + 1 次复核，168 mapper / 24 model）：

| seed | run ID | 秒数 | 状态 |
|---|---|---|---|
| 0 | 20261202-104025-a2cde007 | 72.091 | completed_verified |
| 1 | 20261202-104447-4e77f2ca | 70.680 | completed_verified |
| 2 | 20261202-104559-77658a3a | 71.114 | completed_verified |

三次均记录 continue / modify，GA 阶段 mutation_rate 从 0.4 调为 0.25，形成一个新 revision，最终状态回放一致。其余四类动作由可控测试覆盖，不声称已经在真实任务中证明收益。这些运行发生于分步开发期间，各自保存 implementation_hashes；作为执行链路 smoke 留存，不组成冻结版本的正式比较数据集。

可再次核对现有运行，不启动仿真；加 `--refresh-report` 仅重写各运行的 HTML 报告：

```bash
source /data6/user21312216/miniconda3/etc/profile.d/conda.sh
conda activate dosa
python -m scripts.audit_rsi_runs runs/20261202-104025-a2cde007 \
  runs/20261202-104447-4e77f2ca runs/20261202-104559-77658a3a
```

下一步建议固定此动作契约，在 development 任务上调规则阈值；随后让 DeepSeek 只替换 Policy.decide，在同一 allowed_actions、校验器、执行器和基准下比较。reinitialize 与 reallocate 的作用应做独立消融，跨家族验证完成前不启用全局 Policy 自动更新。
