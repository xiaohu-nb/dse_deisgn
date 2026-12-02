# RSI-DSE 工程与协作设计

版本：0.1 草案
目标项目：`rsi-demo`
研究范围：跨负载、跨搜索方法与评估后端的硬件设计空间探索策略适配。

2026-12-02 实现更新：v0.3 已加入 WorkflowSpec、语义校验、线性阶段执行器、预算账本与 WorkflowState/事件回放。具体接口和可运行示例见 [workflow-v1.zh.md](workflow-v1.zh.md)。本文件其余章节仍包含规划接口；通用插件加载、任意工作流修改、代理筛选和自动策略晋级尚未据此全部实现。

同日 v0.4 更新：[有限动作 RSI Controller](rsi-controller-v1.zh.md) 已实现规则策略、六动作校验和执行、匹配固定对照、epoch 初始化及候选策略经验归档；完整 LLM 六动作适配器、持久优化器插件与跨任务策略归纳仍未实现。

## 1. 目标与原则

本项目研究的问题是：面对不同负载结构、设计空间和评估成本，系统能否根据任务描述、在线评估结果和历史经验，选择并组合合适的搜索方法、参数和预算；策略经验能否迁移到未见任务，并经验证后改进下一版控制策略。

RSI 项目分为两个决策层：

1. **方法内部适配**：一个优化器怎样表示候选、生成候选、处理约束、根据反馈改变搜索行为。
2. **RSI 策略适配**：选择优化器与评估后端，决定参数、预算分配、方法切换和停止条件；后续提出策略版本更新并通过回归验证。

项目遵守以下边界：

- 搜索方法只提案并消费标准评估记录，不直接启动仿真器、不修改目标定义、不读取其他插件的私有状态。
- 评估器由执行器调用，所有方法共享同一任务定义、预算计费、约束校验和实验记录格式。
- LLM 只返回注册方法的结构化建议。LLM 输出经过 schema 和运行时校验，不执行生成代码或 shell 命令。
- 一个“经验”是带来源、协议、任务指纹、置信状态和适用范围的证据记录，不是未验证的全局规则。
- 可复现和可审计优先于方法数量。支持一种方法不代表该方法适用于所有后端。

## 2. GitHub 维护建议

以 GitHub `xiaohu-nb/dse_deisgn` 作为源代码和协作流程的唯一来源，服务器 `/data6/user21312216/rsi-demo` 作为运行工作区。当前仓库是公开的；如代码或后续 workload 描述包含不宜公开的信息，应先调整仓库可见性或对外发布内容。DOSA 继续作为外部依赖，不复制、不改写其仓库内容。

代码仓库由 GitHub `xiaohu-nb/dse_deisgn` 的 `main` 分支维护；服务器 `/data6/user21312216/rsi-demo` 是实验运行副本。不要把服务器运行目录中的历史数据、仿真大文件、API key 或个人环境文件推入 Git。

### 2.1 仓库布局

```text
rsi-demo/
  rsi_demo/                 # 稳定的核心运行时与接口
  plugins/
    optimizers/             # GA、BO、局部搜索等方法插件
    evaluators/             # Timeloop、解析模型等评估器适配层
  schemas/                  # TaskSpec、manifest、decision、record 的版本化 schema
  configs/                  # 可审查的实验配置与任务声明
  tests/                    # 单元、合约、集成和基准测试
  docs/                     # 架构、接口、运行和研究协议
  scripts/                  # CI 与可复现的实验入口
  data/                     # 默认仅放小型、可公开的元数据或示例
  runs/                     # 本地/服务器运行目录，不纳入版本控制
```

初期不必急于拆成多个 pip 包。先在一个仓库中保持清晰的模块边界；当插件开始由多人独立发布或出现第三方依赖冲突时，再考虑把插件拆成独立包。

### 2.2 分支与审查

- `main` 保持可运行；通过 Pull Request 合并，不直接提交到 `main`。
- 一个 Issue 对应一个有验收条件的任务；一个 PR 尽量只实现一个插件或一项接口改动。
- PR 至少由项目负责人审查接口合规、测试、评估协议影响和文档。实验结论要链接运行 ID 与结果，不只贴截图。
- 接口变更必须更新 schema/API 版本、合约测试和迁移说明；不能静默改变已有配置含义。
- 建议使用 `CODEOWNERS` 指定核心接口、实验协议和安全文件的审批人。
- 提交信息可用 `feat:`, `fix:`, `test:`, `docs:`, `exp:` 前缀；实验结果和源代码变更分开提交。

### 2.3 Git 中纳入与排除

纳入：源代码、schema、配置模板、文档、轻量级测试夹具、可公开的实验汇总与生成脚本。

排除：`runs/` 原始仿真目录、SQLite 运行态数据库、超大 mapping/stats 文件、模型权重、机器本地路径、日志中的 token/API key、`.env`、conda 环境目录。对原始实验数据，优先存服务器或对象存储；GitHub 中提交数据清单、SHA-256、协议版本、运行 ID 和可访问位置。公开论文结果所需的数据应另建受控、不可变的归档。

API key 只从部署环境或 GitHub Actions Secrets 注入，不进 YAML、Issue、PR、命令行参数、测试快照或日志。服务商密钥一旦出现在共享聊天或提交中，应轮换。

### 2.4 CI 与发布

每个 PR 自动执行：格式/lint（后续加入）、静态类型检查（可选）、单元测试、manifest 校验、优化器与评估器合约测试、秘密扫描。CI 不自动运行完整 ResNet/Timeloop 矩阵；昂贵仿真由明确标注的手动 workflow 或服务器实验作业执行。

发布采用语义版本：

- `PATCH`：修复且不改变接口或实验协议。
- `MINOR`：新增向后兼容的插件能力或可选字段。
- `MAJOR`：变更核心 API、参数语义、记录格式或预算定义。

每次正式实验冻结 Git commit、配置、依赖环境、DOSA commit/文件哈希、Timeloop/Accelergy 二进制哈希和评估协议哈希。GitHub Release 仅发布源代码和轻量元数据；大结果归档另行保管。

## 3. 核心模块和数据流

```mermaid
flowchart LR
  T[TaskSpec / workload DAG] --> P[RSI Policy Controller]
  M[(Versioned Experience Store)] --> P
  P --> O[Optimizer Plugins]
  O -->|candidate + proposal metadata| X[Execution and Budget Manager]
  X --> D[DesignSpace validation]
  D --> Q{Evaluation policy}
  Q -->|timeloop_only| E[Timeloop evaluator]
  Q -->|surrogate_screen_then_timeloop| S[Surrogate predictor + promotion policy]
  S -->|promoted candidates| E
  S -->|PredictionRecord + screen event| X
  E -->|EvaluationRecord + artifacts| X
  X --> O
  X --> M
  X --> R[Reports / experiment archive]
```

### 核心模块责任

- `TaskLoader`：读负载源并生成不可变 `TaskSpec`，附源数据指纹和特征提取版本。
- `DesignSpace`：声明变量、编码、合法性、约束、资源估计和候选解码。变量可为整数、实数、枚举或条件变量。
- `OptimizerPlugin`：只在已声明的设计空间提案；消费有效/失败观测；持有可序列化私有状态。
- `EvaluatorPlugin`：声明后端能力、输入表示、输出指标、保真度、成本单位和验证方式；返回结构化记录及产物引用。
- `SurrogatePredictor`：用已完成的真实评估训练/加载近似模型，输出带不确定度和训练来源的预测；预测不是 EvaluationRecord，也不能直接更新真实 incumbent。
- `PromotionPolicy`：决定哪些候选晋级到 Timeloop、哪些暂缓，以及抽样审计多少暂缓点；RSI 策略层可以在注册的保真度流水线中选择并调节其受限参数。
- `PolicyController`：选择方法/评估后端、设置允许的插件参数、分配预算、切换或停止。LLM 是此层的可选策略实现。
- `ExecutionManager`：唯一能够启动工具并扣减预算的模块；强制超时、并发上限、约束和失败归因。
- `ExperienceStore`：存储经过来源标记的任务、策略、评估结果和候选经验，支持检索与冻结数据切分。
- `ExperimentRecorder`：逐事件写入决策、提案、评估、成本、切换和复核，供离线分析。

## 4. 版本化接口

将当前 `candidate=[PE, Scratchpad, Accumulator]` 泛化为设计空间定义与带类型赋值。插件不应自行假定所有任务都是 Gemmini 的三个整数参数。

### 4.1 `TaskSpec`

必需字段：

```json
{
  "schema_version": "1.0",
  "task_id": "resnet50",
  "fingerprint": "<64 hex chars>",
  "representation": "DOSA.unique_layer_multiset.v1",
  "source_refs": [{"uri": "dosa:dataset/workloads/resnet50/...yaml", "sha256": "<64 hex chars>"}],
  "graph": {"kind": "unique_operator_multiset", "edges_available": false, "nodes": []},
  "features": {"unique_layers": 24, "layer_instances": 54},
  "feature_extractor": "dosa_layer_features.v1",
  "runtime_bindings": {"layers": []}
}
```

优化目标、约束和预算不属于负载固有信息，保存在 ExperimentSpec。当前 DOSA 输入提供唯一层和重复次数，未提供可靠的层间边，因此 v1 不伪造完整算子图依赖。运行绑定可以含当前主机文件路径，但不能参与 Task fingerprint。任务内容和外部数据都视为不可信数据。TaskSpec 不得包含可被直接执行的 shell/python 内容。

### 4.2 `DesignSpaceSpec`

每个变量需声明 `id`、`type`、`domain`、`unit`、`default`、`condition`（如适用）、`encode/decode` 版本。整个设计空间需声明 `space_id/version`、硬约束、`validate(candidate)` 语义和表示哈希。扩展后可支持整数、实数、枚举或条件变量；当前 v1 实现只支持离散正整数，其他类型由插件明确拒绝。

### 4.3 搜索方法插件

Python 插件最小协议：

```python
class OptimizerPlugin:
    manifest: dict

    def initialize(self, task_spec, design_space, config, seed): ...
    def ask(self, context, n_candidates=1) -> list[dict]: ...
    def tell(self, candidate_id, evaluation_record) -> None: ...
    def state_dict(self) -> dict: ...
    def load_state_dict(self, state) -> None: ...
```

`ask` 返回候选值、候选 ID、生成算子和简短机器可读 metadata；不返回工具命令。`tell` 对成功、无效、超时、仿真失败都必须有明确处理。方法可以声明不支持某类 constraint/objective/fidelity，执行器不可静默降级。

### 4.4 评估后端插件

```python
class EvaluatorPlugin:
    manifest: dict

    def evaluate(self, task_spec, candidate, budget, artifact_dir) -> dict: ...
    def verify(self, task_spec, candidate, evaluation_record, budget, artifact_dir) -> dict: ...
```

后端声明支持的 TaskSpec/DesignSpace 表示、指标与单位、保真度、并行限制、超时范围和验证方法。不同后端的原始分数不得直接混排；只有经过明确校准的共同目标才能跨后端比较。

### 4.5 `EvaluationRecord`

必需字段：`candidate_id`、`status`、`metrics`（失败时为空）、`failure_category`、`fidelity`、`wall_seconds`、各工具调用数、估算成本、`evaluator_id/version`、`protocol_hash`、产物 URI/哈希、时间和运行 ID。部分网络结果不能伪装成完整候选得分；若支持部分结果，必须单独标记，不能混入 incumbent 排名。

### 4.6 代理预测与晋级记录

代理模型是**可选的低保真筛选组件**，不是 Timeloop 的替代物。当前增加独立的 `PredictionRecord`，不要把估算值写进 `EvaluationRecord.metrics`：

```json
{
  "schema_version": "1.0",
  "prediction_id": "pred-...",
  "run_id": "...",
  "candidate_id": "<64 hex chars>",
  "candidate_values": {"pe_mesh": 32, "scratchpad_kb": 256, "accumulator_kb": 512},
  "model": {"id": "layer_cost_ensemble", "version": "0.1", "artifact_sha256": "<64 hex chars>"},
  "training_snapshot_sha256": "<64 hex chars>",
  "evaluator_protocol_hash": "<64 hex chars>",
  "prediction": {"edp_uj_cycle": {"p10": 1.0, "p50": 1.4, "p90": 2.1, "unit": "uJ*cycle"}},
  "latency_seconds": 0.02
}
```

对应 `PredictionRecord` 只保存预测值、区间/不确定度、模型制品哈希、训练数据快照哈希、目标 evaluator protocol hash、设计空间 fingerprint 和推理成本。单独的 `ScreeningDecision` 事件记录候选是晋级、暂缓还是审计抽样，以及规则/阈值和原因。真实 EDP incumbent、方法 tell 和最终报告只使用 `EvaluationRecord.status=completed` 的 Timeloop 结果。

接口建议：

```python
class SurrogatePredictor:
    manifest: dict
    def predict(self, task_spec, candidate_values, context) -> dict: ...

class PromotionPolicy:
    manifest: dict
    def select(self, proposals, predictions, incumbent, budget) -> dict: ...
```

不要把筛选写进 optimizer 或 Timeloop evaluator：optimizer 提候选，predictor 估算，promotion policy 晋级，ExecutionManager 扣预算并调用 Timeloop。这样可比较同一候选集在 `timeloop_only` 和 `surrogate_screen_then_timeloop` 下的效果。

### 4.7 代理筛选的数据和晋级规则

- **训练来源**：只使用完整成功的 Timeloop EvaluationRecord；严格匹配 evaluator protocol hash、DesignSpace fingerprint、Task representation 和指标单位。历史 DOSA T1/T2 分数不能直接充当新协议标签。
- **训练划分**：跨任务模型按 workload family 分组留出，禁止把同一个 workload 的不同层或 seed 随机拆到训练集和测试集两边。单任务 warm-up 模型也要保留从未用于拟合的真实候选用于校准。
- **输入/输出**：v1 可先做每层 cost model，输入层形状/stride、硬件命名变量和 mapper 设置，预测 cycles 与 energy；按真实 count 聚合预测网络 EDP。不得声称覆盖层间依赖、融合或端到端延迟。候选空间很小时，也可做任务级模型，但要报告适用任务范围。
- **冷启动**：没有可用同协议数据时先走 Timeloop-only DOE warm-up，覆盖设计空间；禁止让模型对完全无标签任务直接大量硬筛。
- **晋级**：首版只做排序/降级，保留预测最优、预测不确定/分歧高、全局随机探索三类候选；暂缓候选按一定比例用 Timeloop 抽查。等 hold-out 校准通过后，才允许按保守置信界拒绝明显劣于 incumbent 的点。
- **失效保护**：持续监控晋级候选排序误差、筛掉集合的随机审计 false-negative、Timeloop 真值相对误差和候选分布漂移。超出阈值、模型缺失/不兼容或审计漏掉优秀候选时，自动降级到 Timeloop-only 并记录原因。
- **训练更新**：在线新真值可以进入下一版训练快照，但每次模型版本必须冻结数据 fingerprint、训练代码/参数和校准集；不要在同一个 held-out 测试集上反复调阈值。

这里应分开两个决策：LLM/RSI 选择是否启用注册的筛选流水线及其安全参数；确定性的 PromotionPolicy 对每批候选作实际晋级。LLM 不直接把预测值当真，也不能把 Timeloop 验证预算设为零。

## 5. Manifest 与 LLM 暴露参数

每个插件在 `plugins/<kind>/<plugin_id>/manifest.yaml` 注册：

```yaml
api_version: "1.0"
id: ga_mixed_space
version: "1.0.0"
entrypoint: package.module:Class
capabilities:
  variable_types: [integer, real, categorical, conditional]
  objectives: [single_objective]
  constraints: [discrete_feasibility]
  fidelities: [timeloop_mapper, surrogate_prediction]
parameters:
  mutation_rate:
    type: number
    default: 0.3
    minimum: 0.05
    maximum: 0.8
    description: Per-variable mutation probability.
    tradeoff: Higher values increase exploration and may reduce local refinement.
    tunable_by_policy: true
  population_size:
    type: integer
    default: 16
    minimum: 4
    maximum: 64
    description: Number of candidates in one generation.
    tradeoff: Larger populations consume more evaluation budget per generation.
    tunable_by_policy: true
```

参数字段至少包括：类型、单位（如有）、默认值、上下界或枚举、参数语义、主要代价/风险、依赖条件、是否允许策略层调整。跨字段约束写成可执行 validator，不能仅写在自然语言说明中。

提供给 LLM 的上下文应由系统按 schema 生成，包含任务摘要、空间摘要、最近成功率/改善/多样性、剩余墙钟与评估预算、可用插件及参数范围、兼容经验及其验证等级。避免塞入完整运行日志或整个数据库。

LLM 响应限定为：

```json
{
  "optimizer_id": "ga_mixed_space",
  "optimizer_version": "1.0.0",
  "parameters": {"mutation_rate": 0.45, "population_size": 8},
  "evaluation_strategy": "timeloop_only|surrogate_screen_then_timeloop",
  "promotion_parameters": {"exploration_fraction": 0.2, "audit_rate": 0.1},
  "budget_share": 0.25,
  "decision": "continue|switch|stop",
  "reason": "...",
  "evidence_refs": ["event_id_17", "feature:recent_improvement"]
}
```

严格拒绝未知方法、未注册版本、越界值、不兼容参数或剩余预算无法满足的批量请求。LLM 可在已注册的 `timeloop_only` 与 `surrogate_screen_then_timeloop` 流水线间选择，并设置有界的探索/审计比例；它不能生成模型、直接删除候选或覆写筛选器的安全底线。LLM 不得设置 objective、硬约束、仿真输入、最大总预算、文件路径或执行命令。每次决策记录模型标识、prompt 摘要哈希、token 数、延迟、schema 校验结果和 fallback 情况；不得记录 API key。策略执行失败时回退到可复现的规则策略。

## 6. 学生任务拆分建议

先由一名接口负责人完成 schema、执行器与合约测试；再并行实现算法适配，避免多人改动核心协议。

| 子任务 | 工作内容 | 交付物 | 验收标准 |
|---|---|---|---|
| A. 接口/执行器负责人 | 版本化 TaskSpec、DesignSpaceSpec、EvaluationRecord；预算和失败语义 | schema、核心接口、执行器、migration note | 合约测试通过；预算/单位/失败路径有测试 |
| B. GA 定制适配 | 混合变量交叉变异、可行性 repair、动态多样性/重启 | 独立 GA 插件、manifest、单元测试 | 固定 seed 可复现提案；无重复/越界；与原始 GA 做消融 |
| C. BO 或进化策略适配 | 代理/采集函数或连续/离散策略适配 | 独立插件、manifest、测试 | 仅使用统一历史记录；写明不支持的空间类型 |
| D. Timeloop evaluator 维护 | mapper/model 协议、成本和产物、超时隔离 | 后端 manifest、集成测试、协议记录 | 同候选可复核；单位和 evaluator hash 完整 |
| E. 实验与经验负责人 | workload split、矩阵设计、统计分析、经验晋级规则 | 预注册配置、汇总脚本、报告 | 训练/验证/测试分离；结果可从 run ID 重建 |

初期每个学生只负责一个插件或一项清晰接口；不要让算法实现同时修改目标函数、DOSA 源码和基准划分。

## 7. Pull Request 与插件验收清单

- 插件 manifest 可解析，API 与依赖版本已声明。
- 支持能力与不支持能力明确；运行时对不兼容场景明确报错。
- seed、状态序列化/恢复和候选合法性有测试。
- 失败、超时、部分结果、成本字段均符合 EvaluationRecord 合约。
- 不直接调用工具、不写预算、不修改指标、不访问其他方法私有文件。
- 对新增参数提供默认值、边界、语义、代价和 validator。
- 至少有固定 synthetic test；昂贵真实后端测试需 opt-in 并保留产物。
- PR 附固定配置的基准结果和对照方法，不只报告单个最优值。
- 文档列出已知限制、运行成本和协议变更。

## 8. 实验治理与研究有效性

建议分层评估：

1. **插件正确性**：合法性、约束、单位、异常和确定性测试。
2. **同任务优化能力**：多 seed 对比 random、原始算法、定制算法，使用相同评估预算和协议。
3. **策略选择能力**：比较固定方法、规则 selector、简单 bandit/元学习基线和 LLM selector；另对比 Timeloop-only 与代理筛选流水线。报告任意预算下的 best-so-far 曲线、regret、成功率、时间、训练/推理成本、Timeloop 调用数和筛选 false-negative rate。
4. **跨任务迁移**：按模型家族或 workload 家族留出测试任务。经验库在测试前冻结；测试结果不能回流后仍被用于声称首次迁移成功。
5. **递归更新**：候选 policy 保存为新版本，在固定 regression suite、验证任务和安全预算上评估；达标才晋级，不达标回滚。测试集保持封存。

策略是否有价值，取决于跨任务的最优方法/最佳配置是否变化，以及 selector 能否用可接受的额外成本缩小与 hindsight best fixed method 的差距。若一个方法在所有任务上稳定胜出，应报告这一结果并缩小 RSI 适用范围，而不是用 LLM 包装固定选择。

当前 demo 的 Timeloop 后端是 analytical cost estimation，不等于 RTL、芯片实测或端到端 serving；论文实验应明确结论只覆盖当前 fidelity。Evaluator 协议、目标函数或预算计费变更时，已有经验需要标记不兼容或重新评估。

## 9. 建议实施顺序

1. 配置 GitHub 成员权限、`main` 保护和 Secrets；服务器目录通过 clone/pull 同步代码。运行数据与凭据继续留在服务器，不进入版本控制。
2. 固化 API v1 与 manifest/schema 合约，迁移当前随机、GA、BO 和 Timeloop adapter；先确保行为不变、旧结果仍可读。
3. 为 GA/BO 定制化改造建立固定基线，分别验证方法内部适配。
4. 先测一次当前 245 点设计空间的全 Timeloop sweep 成本，建立更可靠的单任务最优参考。
5. 再建立同协议 DOE 数据集与保留校准集，离线训练/校准代理模型；先回放 screening，不让模型在线丢弃候选。
6. 离线 false-negative 和校准通过后，实现 `surrogate_screen_then_timeloop`，与 Timeloop-only 在相同总墙钟/调用成本下比较，并审计被暂缓候选。
7. 最后才让规则/DeepSeek RSI Controller 选择是否启用该流水线；先 shadow mode，再在线晋级。

## 10. 当前边界

本设计是工程与研究执行规范，不代表已经证明方法适配有效。当前 `rsi-demo` 仍是早期 pilot：单一 Gemmini 三参数空间、随机/简化 GA/BO、Timeloop mapper/model。数据契约 v1 已初步进入运行流程，扩展插件和多人并行实现仍应遵守下面列出的边界和合约测试。

### v1 原型实现状态

- `schemas/` 提供四份已进入运行时的 Draft 2020-12 数据契约，以及一份仅供设计的 PredictionRecord schema；`rsi_demo/specs.py` 暂未校验代理预测记录。
- TaskSpec 描述 DOSA 唯一算子层多重集，暂不声称拥有完整计算图依赖。绝对路径放在运行期 `runtime_bindings`；稳定 fingerprint 使用 workload 相对 URI 和源文件 SHA-256。
- DesignSpaceSpec 对外暴露命名候选；第一版 GA/BO 内部仍使用三元组，控制器和评估记录负责边界转换。这是兼容迁移层。
- ExperimentSpec 每次运行冻结目标、约束、预算、Task/DesignSpace 指纹、评估协议哈希、策略和 seed。
- EvaluationRecord 带状态、指标单位、工具成本、保真度和产物引用。失败记录不允许保留部分网络分数。
- `PredictionRecord` schema 已作为代理策略的设计接口发布；surrogate predictor、晋级筛选器和在线回退目前尚未实现。真实评估记录与模型预测保持分离。
- 运行时校验使用标准库实现核心约束；JSON Schema 文件供跨语言和插件作者使用。CI 后续应加入正式 JSON Schema validator 做全量校验。
