# RSI DNN 硬件搜索 Demo v0.4

这是建立在 DOSA 工具和负载资源之上的独立试验框架。目标是完成可解释、可回放、会积累经验的最小闭环。规则控制器为默认模式；可选 DeepSeek 控制器只从受限方法中选择，不生成评估器或执行代码，也不宣称已证明递归自我改进。

项目目录：`/data6/user21312216/rsi-demo`。依赖现有 `/data6/user21312216/dosa` 和服务器上的 `conda activate dosa`，不需要重新安装。

多人协作、GitHub 工作流、插件 API/manifest、LLM 参数边界和实验验收规范见 [`docs/engineering-design.zh.md`](docs/engineering-design.zh.md)。

两位成员如何拆分 GA/BO 适配工作见 [`docs/student-task-plan.zh.md`](docs/student-task-plan.zh.md)。

**v0.3 已实现 Workflow 执行层与基础状态记录**：固定 YAML 多阶段搜索、统一预算账本、受限版本变更和日志回放。使用、验收结果与边界见 [`docs/workflow-v1.zh.md`](docs/workflow-v1.zh.md)。

**v0.4 已加入有限动作 RSI Controller**：continue、modify、reinitialize、switch、reallocate、stop；新增规则策略 `rsi-rule` 与同执行器的匹配固定对照 `rsi-fixed`。动作契约、触发规则、经验归档和 LLM 接口边界见 [`docs/rsi-controller-v1.zh.md`](docs/rsi-controller-v1.zh.md)。

**v0.4.1 完成执行器在线集成**：六动作统一进入 `WorkflowExecutor.apply_action`，阶段迁移、真实历史和 proposer epoch 由 executor 持有；预算与 workflow 同边界提交。接口、失败语义及真实 Timeloop 六动作验证见 [`docs/online-executor.zh.md`](docs/online-executor.zh.md)。

## 已实现的闭环

```mermaid
flowchart LR
  T[负载描述与特征] --> C[规则控制器]
  M[(经验库)] -->|可行架构候选| C
  C --> S[随机 / GA / BO]
  S --> A[统一离散硬件设计空间]
  A --> E[Timeloop mapper + Accelergy]
  E --> H[观测 / 失败 / 预算 / 进展]
  H --> C
  C -.可选 DeepSeek JSON 决策.-> S
  H --> V[固定 mapping 的 Timeloop model 复核]
  V -->|候选经验，待跨任务验证| M
```

- **Task**：读取 DOSA `unique_layers.yaml`、层形状、层重复次数，记录文件哈希；自动提取 MAC 数、矩阵算子占比、通道规模等描述。RNNT 是降为算子形状后的仿真，不是端到端网络执行。
- **DesignSpace**：外层 Gemmini 架构 `[PE mesh维度, Scratchpad KB, Accumulator KB]`。默认 245 个组合、内存上限 4096 KB，为兼容历史 `[128,866,1569]` 先验。没有面积约束，不能将规模增大造成的收益解释为搜索智能。
- **Optimizers**：随机搜索；精英交叉与变异 GA；sklearn GP 的 LCB 贝叶斯优化。全部复用同一观测历史、统一可行性约束和评估协议，不重复评估相同架构。
- **Controller**：先两次随机预热；有少量可行解时 GA；四个有效观测后尝试 BO；后续按最近一批进展选择局部开发或不确定性探索；近期失败率高则回到随机。GA 变异强度随阶段调整。每一步保存状态、理由、候选和参数。这里的规则本身是人工设计的初始策略，尚不会自动重写规则。
- **预算适配**：根据最近真实耗时估计墙钟预算还能容纳多少次评估；预计不足两次时优先使用已知可行区域的低变异 GA 提案，并保留最终复核时间。该估计不保证下一次调用能完成，执行器仍强制超时。
- **Evaluator**：生成 DOSA Gemmini YAML，调用真实的 `timeloop-mapper` 进程。每个外层硬件候选在每个唯一层内部继续搜索 mapping（当前 `search-size=2`），并记录 cycles、Energy (uJ) 与 mapping 文件；网络分数按层重复次数聚合。最后用 `timeloop-model` 重放最优候选保存的 mapping。每层独立选择 mapping，不保证整个网络 EDP 的全局最优。
- **可选代理筛选（设计中，尚未实现）**：策略层未来可选 `timeloop_only` 或 `surrogate_screen_then_timeloop`。代理只预测和排序，保留不确定性探索及被暂缓点的 Timeloop 抽查；真实 incumbent 和经验标签仍只来自 Timeloop。没有同协议训练数据或预测失准时回退 Timeloop-only。
- **ExperienceStore**：SQLite 保存历史证据、每条路径、可复用架构与待验证经验。任务距离用于检索；历史分数不会作为新协议的训练数据。检索到的架构只占一次初始化，后续保留全局探索，相当于弱先验。当前不从单次路径的“方法贡献”推断哪种方法更优。
- **Reports**：离线 HTML 汇总目标曲线、策略切换理由、调用成本、复核状态与经验来源。
- **版本化契约**：`schemas/` 提供 TaskSpec、DesignSpaceSpec、ExperimentSpec、EvaluationRecord、WorkflowSpec 和 WorkflowState 的 JSON Schema v1；另有尚未进入运行时的 PredictionRecord schema。运行时在 `rsi_demo/specs.py` 与 `rsi_demo/workflow.py` 校验真实实验对象。旧的 tuple candidate 与字段别名暂时保留，供 v0.1 优化器和历史报告兼容。

## 使用

```bash
cd /data6/user21312216/rsi-demo
bash run.sh doctor
bash run.sh import-history
bash run.sh task --workload rnnt
source /data6/user21312216/miniconda3/etc/profile.d/conda.sh
conda activate dosa
python -m unittest discover -s tests -v

# 默认主负载 resnet50；7 个搜索架构 + 1 个固定 mapping 复核
bash run.sh run --mode adaptive --seed 0

# 有限动作规则策略 / 匹配固定工作流对照
bash run.sh run --mode rsi-rule --seed 0
bash run.sh run --mode rsi-fixed --seed 0

# 显式固定工作流：Random 2 → GA 3 → BO 2 → 自动复核 1
bash run.sh run --workload resnet50 --workflow configs/workflows/random-ga-bo.yaml --seed 22
# 用实际 run ID 替换下面的路径；回放不启动原生工具
bash run.sh replay runs/20261202-094406-1ac44d7f

# 单层 conv_test 仅作接口烟雾测试
bash run.sh run --workload conv_test --mode adaptive --seed 3

# 相同初始 seed 和调用预算的固定方法对照（原生 mapper RNG 不受此 seed 控制）
bash run.sh run --mode random --seed 0
bash run.sh run --mode ga --seed 0
bash run.sh run --mode bo --seed 0

# 显式打开经验检索，适配另一个负载；先做小预算试运行
bash run.sh run --workload rnnt --mode adaptive --memory --max-evals 4 --wall-seconds 180
bash run.sh report
bash run.sh memory

# 可选：先在服务器 shell 设置新密钥，再启用 DeepSeek 策略选择
export DEEPSEEK_API_KEY='从 DeepSeek 控制台获取的轮换后密钥'
bash run.sh run --mode llm --seed 0 --max-evals 4 --wall-seconds 180
```

配置参数在 `configs/demo.yaml`。自定义配置放在子命令前：`bash run.sh --config configs/demo.yaml run ...`。

初始负载目录在 `configs/workloads.yaml`，标准化任务描述在 `data/tasks/`；新增负载只要符合现有 DOSA 算子格式即可按名称加载，不要求写新的优化器。

本版搜索边界：外层只有硬件架构三元组；mapping 是每个候选内部由 Timeloop mapper 自动优化的内层搜索。尚未搜索算子融合、精度、batch/序列长度、KV cache、通信、队列调度、面积或功耗约束。

结果在 `runs/<run_id>/`：`summary.json`、`events.jsonl`、`config.json`、`report.html`；每个 `eval_*` 和 `verification` 保留硬件 YAML、请求、进程日志、每层原生 stats 与 mapping。总报告在 `reports/dashboard.html`。

每个 run 另保存 `task_spec.json`、`design_space_spec.json`、`experiment_spec.json`；每次评估的 `evaluation.json` 是带 schema 版本的 EvaluationRecord。Task fingerprint 只由 workload 相对 URI 和源文件 SHA-256 组成，不包含服务器绝对路径；`runtime_bindings` 仅用于当前主机调用 DOSA。

v0.3 另保存 `workflow_spec.json`、`workflow_revisions/*.json`、`workflow_state.json` 和执行生命周期事件。每次启动 evaluator 前即扣候选预算；mapper/model 调用量单独汇总。当前支持轨迹回放，不支持暂停后续跑。

v0.4 的 `rsi-rule/rsi-fixed` 使用 WorkflowSpec/State v1.1，额外记录动作提案、拒绝、执行与后续观测，以及 `rsi_cost` 控制/提案耗时。策略经验保存为待验证条目，尚不自动修改全局规则；旧 `llm` 模式仍是原有方法选择器。

代理筛选设计、PredictionRecord、晋级/审计规则和失效保护见 [`docs/engineering-design.zh.md`](docs/engineering-design.zh.md) 的 4.6–4.7 节。当前 245 点硬件空间尚不大；先测全 Timeloop sweep 成本。如果几十分钟可穷举，筛选模型的训练/校准开销可能不划算。代理策略更适合更大设计空间、昂贵 mapping、跨多个 workload 复用模型的场景。

## 预算和评估协议

`max_architecture_evaluations` **包含失败和最终复核**。默认最多 7 次搜索 + 1 次复核。墙钟预算覆盖决策、原生调用、失败和复核，预留 30% 或估计复核所需时间中的较小值。启动开销、进程清理和写盘存在小量超时误差。架构评估可以包含多个层的原生调用，所以同时记录 mapper/model 调用数。禁止用原生调用数假装内部 mapping 尝试数。

每层 mapper `search-size=2` 指有效映射搜索目标；`timeout=1000` 是原生无效搜索限制，不是秒。外层另设 12 秒/原生调用的超时和会话总超时。内部无效尝试次数不可观测。超时按失败处理，部分网络结果不生成分数。

统一目标为：

`EDP_uj_cycle = sum(count_i * cycles_i) * sum(count_i * energy_uj_i)`

原生统计文件能量为 **uJ**，不是 J。最终重放使用固定 mapping，允许统计文本舍入引起的 0.1% 相对误差。这是工具输出一致性复核，不是更高保真硬件验证。

这里的“仿真”是实际启动 DOSA 环境中的 Timeloop/Accelergy 可执行程序，对给定硬件 YAML、算子 YAML 和 mapping 进行 analytical cost estimation。它不是 RTL 仿真、真实芯片执行、端到端服务仿真，也没有建模请求队列和跨层重叠。

外层 seed 控制架构提案；当前原生 mapper 的随机种子控制未经确认，不承诺完全复现。多次比较应使用多个外层种子，报告墙钟成本、有效率和曲线，必要时加大 mapping 预算。保存了二进制与硬件生成器哈希和协议设置，但还没有封存整个 Accelergy 插件环境；跨机器复现还需要环境镜像。

## 旧实验如何复用

`import-history` 快照保存 T1 先验与分析、停止批次的 T2 进度和停止说明，不修改 DOSA 原始文件。导入幂等，不重启 T2/T3。历史表带源文件哈希、旧评估协议标签和试验限制。

T1 的跨任务收益只视作探索性证据；T2 是不完整研究，T3 未开始。旧分数、重试成本与新 Timeloop 协议不同，不能混排。可行的架构先验允许重新仿真；不满足当前空间或内存约束的条目直接排除。

每个新会话在开始时冻结检索快照，结束后写入 `candidate_unvalidated` 经验。当前所有运行属于 pilot，不存在独立测试集。正式研究需要先冻结训练经验，按模型家族划分 held-out 任务，再比较有无经验、固定方法与自适应方法。

## 后端接入边界与下一步

`optimizers.py` 的 `ask(method, history)` 是搜索方法接口，历史观测就是 tell；`evaluators.py` 的 `evaluate(task,candidate,dir,time,chosen_rows)` 是工具接口。新方法共享任务/空间/预算协议；新工具必须声明支持的表示、指标单位和验证方式，不应为凑接口而静默转换目标。

DOSA 梯度优化同时改变硬件与 mapping，不能直接伪装为这里的固定架构 fitness。它适合作为完整 pipeline 后端，返回候选架构和原生成本，再交由统一 Timeloop 协议重评。v0.1 复用 DOSA 的负载、硬件生成器、Timeloop 与历史，**尚未提供梯度 pipeline 插件**。

### LLM 控制器设计

- **职责**：当前实现只选择 `random` / `ga` / `bo`。设计上未来可读版本化 TaskSpec、DesignSpaceSpec、ExperimentSpec、预测校准状态和剩余预算，选择优化器及已注册的评估策略；当前尚未暴露 surrogate 选项。前置 DOE 和最终 verification 由执行器固定，控制器无权覆写。
- **安全边界**：结构化 JSON、严格字段白名单、搜索方法枚举、GA 变异率 `0.1..0.8`、BO beta `0.5..3.0`。候选架构仍由本地提案器在合法离散空间生成；自然语言理由不会被执行。LLM 超时、拒答或格式错误时回退规则控制器。
- **预算**：prompt/completion token、请求耗时、模型、请求 id、prompt 哈希和选择结果写入本次决策事件；密钥不记录。请求耗时计入总墙钟预算。Token 价格取决于模型定价且可能变化，按 token 记录，汇总金额由固定版本价格表另算，不写死在实验协议里。
- **对照**：相同工作负载、硬件空间、外层 seed、仿真预算和 evaluator hash 下比较规则控制器与 LLM 控制器；随机、GA、BO 作为固定方法基线。再做 LLM 有/无经验检索消融。跨任务按模型家族留出，避免经验泄漏。
- **迭代升级**：第一层只让 LLM 做在线方法选择。之后可提出策略规则修订，但必须保存版本、在固定回归任务和独立 held-out 任务上验证，通过阈值后才晋级；LLM 不能改指标、仿真器、约束或预算。

API key 仅从 `DEEPSEEK_API_KEY` 环境变量读取。不要把 key 放入 YAML、命令参数、日志或提交版本库。如果 key 曾出现在聊天/代码共享系统中，应在服务商控制台先轮换。请求会将负载特征与摘要观测发送至 DeepSeek 服务，正式使用前应确认数据共享符合你的要求。
