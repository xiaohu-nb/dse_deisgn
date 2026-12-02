# 六动作与执行器的在线集成

2026-12-02，v0.4.1。六动作已经统一接入现有 WorkflowExecutor 与 BudgetLedger。外层循环只负责提供策略和保存产物，不再自行改写 workflow、预算或执行动作后的阶段状态。

## 运行时职责

| 接口 | 作用 |
|---|---|
| `executor.configure_actions(settings)` | 冻结动作观察门槛、冷却期和重启上限 |
| `executor.apply_action(request, context, policy_version)` | 统一校验并执行六动作，发出 revision/applied 事件 |
| `executor.propose(stage_id)` | 使用当前 revision 参数与 epoch RNG，基于执行器持有的真实历史提案 |
| `executor.next_search_stage()` | 每次从实时预算和阶段状态解析下一搜索阶段，跳过零配额阶段 |
| `executor.incumbent` | 从已完成的真实搜索记录求全局最优，不受初始化/切换影响 |
| `ledger.commit_action(expected, limits, closed_stages, commit)` | 同锁检查预算快照、空闲边界、阶段配额与关闭状态，再提交内存变更 |

`FiniteActionController` 负责构建给策略的上下文；旧 `apply/propose` 方法仅作兼容转发。运行时直接调用 executor，使用相同执行链路支持规则策略、固定对照和未来 LLM 策略。

## 六动作如何实际生效

- **continue**：记录该决策，保持当前配置；后续 evaluator 调用仍必须正常预订并扣账。
- **modify**：更新当前阶段的白名单参数；下一次 `executor.propose` 立即读取新参数，不使用旧阶段配置副本。
- **reinitialize**：递增 epoch、派生新 seed；后续初始化提案批次由 executor 自己持有的 proposer 状态执行。历史和 incumbent 保留。
- **switch**：在同一次提交中把当前阶段标为 stopped，并激活已声明的下一阶段；下一阶段为零配额时，由 `next_search_stage` 跳过。无需外层再调用 stop/start。
- **reallocate**：同时更新 WorkflowSpec 阶段配额与 BudgetLedger 限额，总预算守恒；已经消费、预订或关闭阶段的额度不可回收，verify 预留不可动。运行循环每次读取实时限额。
- **stop**：关闭当前和后续搜索阶段，阻止新的提案和搜索评估；verify 仍待执行。复核只能使用执行器真实 incumbent 及其保存的 mapping。

动作不是任意图编辑：仍遵守声明的线性阶段、注册初始化与算法、原评估协议、硬约束及总预算。reinitialize 仍只重置提案 RNG 并开启初始化批次；当前 GA/BO 没有持久种群/GP 状态，不能声称已重置这些私有对象。

## 一致性与失败规则

执行器独占一个执行边界锁，调用 evaluator 期间拒绝新的 action/propose/stage 迁移。账本在与 reserve/start 相同的锁中复查 expected snapshot，防止校验后又有并发预订导致额度超发。

apply_action 依次检查：动作格式、重复 ID、revision、上下文 action_sequence、阶段/预算快照、当前阶段状态、从真实观测重新计算的 allowed_actions，以及参数/初始化/转移的语义。调用者不能通过伪造 allowed_actions 绕过冷却期。即使 continue 没有产生 revision，同一旧决策上下文也不能再次用于另一个动作。

校验全部通过后，WorkflowSpec、阶段状态、动作记录和账本限额在 idle boundary 一起提交。每个非 continue 动作写入新 revision，包含修改前后阶段配置与状态、原因和证据；事件附带提交后的预算和状态，可以回放。

完成/停止/跳过/失败的阶段在账本中关闭，直接调用 reserve 也无法再占用其额度。动作不会删除已发生的候选、失败、扣账或最优解。

动作提交后若 recorder 写盘失败，抛出 `ActionPersistenceError` 并终止本次运行，不把已生效动作当成“被拒绝”再执行 fallback。当前保证进程内串行/预算并发一致性；没有跨进程数据库事务、崩溃恢复或暂停续跑能力。

## 正常运行

```bash
cd /data6/user21312216/rsi-demo
bash run.sh run --workload resnet50 --mode rsi-rule \
  --workflow configs/workflows/rsi-actions.yaml \
  --seed 0 --max-evals 14 --wall-seconds 240
```

规则是否选择动作由观测决定；不保证每次运行出现全部六动作。固定对照仍为同一入口改成 `--mode rsi-fixed`。本次没有新增真实 DeepSeek 调用；旧 `--mode llm` 仍是原有算法选择器。

## 全六动作的真实工具集成验证

为区分工程验证和策略收益，新增独立入口：

```bash
source /data6/user21312216/miniconda3/etc/profile.d/conda.sh
conda activate dosa
cd /data6/user21312216/rsi-demo
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -m scripts.validate_online_actions --seeds 0 1 2
```

使用 ResNet50 和真实 Timeloop，按已完成观测数依次触发 continue、modify、reinitialize、reallocate、switch、stop。它是显式的测试策略，不是学习策略或算法优越性实验。

初始限额为 GA 10 / BO 3 / verify 1；GA 完成第六次评估后向 BO 转移两次未消耗配额，限额变成 GA 8 / BO 5 / verify 1，再切换。BO 完成两次后 stop，最后复核真实 incumbent。因此实际消耗为 GA 6 / BO 2 / verify 1，合计 9 次，另有 5 次未消耗；停止不会假装花完预算。

产物隔离在 `runs/online-action-validation/`，经验使用独立的 `validation.sqlite`，每次保存 `run_purpose=executor_contract_validation`，不混入正式策略比较。`latest_validation.json` 汇总运行状态、实际用量、动作和回放结果。每个 run 保存 implementation_hashes，支持追溯开发期间的执行代码。

验收同时检查：全部六动作生效、五个 revision、epoch 新候选实际被评估、阶段状态与预算一致、真实最佳结果复核、mapper/model 成本与记录汇总一致、最终日志回放一致。单元/合约测试额外覆盖每个状态快照的回放、执行器忙时拒绝、并发预订导致 commit 失败不产生部分修改，以及记录器失败后的终止路径。

2026-12-02 的真实验证结果如下。每组为 8 个搜索候选 + 1 次最优解复核，实际 192 mapper / 24 model 调用，全部六动作生效并产生五个 revision。

| seed | run ID | 秒数 | 状态 |
|---|---|---|---|
| 0 | 20261202-115738-d0e64d95 | 81.627 | completed_verified |
| 1 | 20261202-115900-220329ce | 77.518 | completed_verified |
| 2 | 20261202-120017-8a9d15a3 | 80.672 | completed_verified |

三组均通过预算/阶段/epoch 效果核对与各状态快照回放；这证明执行链路按动作调整，不证明该人工安排提升了搜索质量。开发期间代码指纹保存在各 run 中。

最终测试：`python -m unittest discover -s tests -v` 共 59 项通过。真实运行可用下述命令重新核对，不会启动仿真：

```bash
python -m scripts.audit_rsi_runs \
  runs/online-action-validation/20261202-115738-d0e64d95 \
  runs/online-action-validation/20261202-115900-220329ce \
  runs/online-action-validation/20261202-120017-8a9d15a3
```
