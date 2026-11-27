# RSI-DSE 工程与协作设计

版本：0.1 草案
目标项目：`rsi-demo`
研究范围：跨负载、跨搜索方法与评估后端的硬件设计空间探索策略适配。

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
  D --> E[Evaluator Plugins]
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
  fidelities: [timeloop_mapper]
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
  "budget_share": 0.25,
  "decision": "continue|switch|stop",
  "reason": "...",
  "evidence_refs": ["event_id_17", "feature:recent_improvement"]
}
```

严格拒绝未知方法、未注册版本、越界值、不兼容参数或剩余预算无法满足的批量请求。LLM 不得设置 objective、硬约束、仿真输入、最大总预算、文件路径或执行命令。每次决策记录模型标识、prompt 摘要哈希、token 数、延迟、schema 校验结果和 fallback 情况；不得记录 API key。策略执行失败时回退到可复现的规则策略。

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
3. **策略选择能力**：比较固定方法、规则 selector、简单 bandit/元学习基线和 LLM selector；报告任意预算下的 best-so-far 曲线、regret、成功率、时间及 token/工具成本。
4. **跨任务迁移**：按模型家族或 workload 家族留出测试任务。经验库在测试前冻结；测试结果不能回流后仍被用于声称首次迁移成功。
5. **递归更新**：候选 policy 保存为新版本，在固定 regression suite、验证任务和安全预算上评估；达标才晋级，不达标回滚。测试集保持封存。

策略是否有价值，取决于跨任务的最优方法/最佳配置是否变化，以及 selector 能否用可接受的额外成本缩小与 hindsight best fixed method 的差距。若一个方法在所有任务上稳定胜出，应报告这一结果并缩小 RSI 适用范围，而不是用 LLM 包装固定选择。

当前 demo 的 Timeloop 后端是 analytical cost estimation，不等于 RTL、芯片实测或端到端 serving；论文实验应明确结论只覆盖当前 fidelity。Evaluator 协议、目标函数或预算计费变更时，已有经验需要标记不兼容或重新评估。

## 9. 建议实施顺序

1. 配置 GitHub 成员权限、`main` 保护和 Secrets；服务器目录通过 clone/pull 同步代码。运行数据与凭据继续留在服务器，不进入版本控制。
2. 固化 API v1 与 manifest/schema 合约，迁移当前随机、GA、BO 和 Timeloop adapter；先确保行为不变、旧结果仍可读。
3. 为 GA 定制化改造建立独立分支和 baseline，确保每种改动可单独开关和消融。
4. 增加至少一种不同结构的负载任务，以及更丰富的设计变量；区分外层硬件搜索、内层 mapping 搜索和评估保真度。
5. 运行多 seed 固定方法与自适应方法对照，确定策略选择是否有可重复的收益区间。
6. 最后才把 DeepSeek 接入 RSI Policy Controller；先做离线 replay 和 shadow mode，再开放在线选择。需要轮换已在聊天中暴露的旧 API key，并用环境变量/Secrets 提供新 key。

## 10. 当前边界

本设计是工程与研究执行规范，不代表已经证明方法适配有效。当前 `rsi-demo` 仍是早期 pilot：单一 Gemmini 三参数空间、随机/简化 GA/BO、Timeloop mapper/model。数据契约 v1 已初步进入运行流程，扩展插件和多人并行实现仍应遵守下面列出的边界和合约测试。

### v1 原型实现状态

- `schemas/` 提供四份 Draft 2020-12 JSON Schema；`rsi_demo/specs.py` 对运行时对象执行核心字段、不变量、单位和完整结果校验。
- TaskSpec 描述 DOSA 唯一算子层多重集，暂不声称拥有完整计算图依赖。绝对路径放在运行期 `runtime_bindings`；稳定 fingerprint 使用 workload 相对 URI 和源文件 SHA-256。
- DesignSpaceSpec 对外暴露命名候选；第一版 GA/BO 内部仍使用三元组，控制器和评估记录负责边界转换。这是兼容迁移层。
- ExperimentSpec 每次运行冻结目标、约束、预算、Task/DesignSpace 指纹、评估协议哈希、策略和 seed。
- EvaluationRecord 带状态、指标单位、工具成本、保真度和产物引用。失败记录不允许保留部分网络分数。
- 运行时校验使用标准库实现核心约束；JSON Schema 文件供跨语言和插件作者使用。CI 后续应加入正式 JSON Schema validator 做全量校验。
