# 六组 RSI 策略比较预注册协议

日期：2026-12-03。研究目的：在相同任务、硬件空间、Mapping 评估协议和搜索尝试预算下，比较固定算法、固定混合、规则在线适配及 DeepSeek 在线适配。冻结目录为服务器 `runs/rsi-formal-50x100-20261203`，脚本为 `scripts/compare_rsi_strategies.py`。

| 组别 | 公共初始化之后的方法 | 初始搜索阶段配额 |
|---|---|---|
| A | Random | Random 42 |
| B | GA | GA 42 |
| C | BO | BO 42 |
| D | GA→BO 固定混合 | GA 21，BO 21 |
| E | Rule RSI | 初始 GA 21，BO 21，允许六动作 |
| F | DeepSeek RSI | 与 E 相同，决策含运行内记忆 |

每组每 seed 共同采用 8 个覆盖式初始化点，以归一化 log 空间 maximin 方法生成，在 245 个合法点内选取。每个 seed 的所有组共享相同初始化顺序；此初始化计入总预算。因此 A 表示共同初始化后的 Random，而非 50 点均为独立均匀随机样本。之后提案不得重复，历史观测由各试验自己产生并共享给自己的优化器。

每组搜索最多 50 次硬件评估尝试，另保留 1 次已保存最佳 mapping 的 `timeloop-model` 重放；内部 candidate ledger 因此为 51。失败也消耗搜索预算，不无限重试。E/F 的 stop 或提前 switch 可能使实际调用小于上限，必须报告实际用量；不能宣称所有方法都消耗了 50 次。固定组 D 与 E/F 使用相同初始阶段预算与优化器 seed。

任务为完整 DOSA ResNet50 唯一层多重集（24 个唯一层，按出现次数聚合），不使用此前三个代表层的子集。所有新搜索评估采用 seeded Timeloop random mapper、单线程、search-size=100、每层 30 秒超时。外层 seeds 为 0、1、2，对应 Mapping base seeds 1000、1001、1002，各方法在同一个 seed 块内匹配。三块之间两类 seed 同时变化；不能从块间差异分别归因于某一类随机性。

同一输入目标是寻找 100 个有效 mapping；若原生无效 mapping 限制等先触发，仍记录实际达到的数量与停止原因，并在结果报告 under-target 次数，不能假设所有调用都达到了 100。最终 model replay 是输出一致性复核，不是提高 mapping 搜索预算或证明映射最优。

E/F 决策仅在已完成尝试数为 13、18、23、28、33、38、43、48 的边界，首次 8 点初始化和之后 5 点均不调用策略。在转阶段时不会额外调用策略，每个边界最多一条动作；重分配后的下一次分析仍等下一个边界。F 至多 8 次 DeepSeek API 调用，单次超时最多 20 秒；动作仍过原有执行器校验。A–D 在相同边界通过固定 continue 策略，因此运行基础设施一致。

运行全部预算设为每试验 7200 秒，作为防失控上限，主要比较按硬件评估尝试数对齐；同时报告实际墙钟、API/token/控制开销、Mapper/model 调用数、有效 mapping 数、失败率和 best-so-far。18 个试验分配不同 CPU affinity 并行，原生与数值库均设为单线程；服务器仍为共享环境，墙钟结果可能受其他用户负载影响。时间不足、API失败、拒绝、回退均保留日志。

不检索跨任务经验，各试验经验数据库隔离。研究协议、初始化点、评估 hash、实现文件 hash、工作流和调度顺序均保存在 manifest/preregistered 文件中。已启动的失败试验不会自动以同一身份重跑。每个试验结束执行日志回放、预算、初始化、唯一性、seed 接收和决策边界审计。

主要输出：每 seed 的最终已测最佳完整网络 EDP、best-so-far 随搜索尝试数的曲线、初始最优到最终最优改善、各组 seed 中位数及离散程度、实际动作及成本；相对于本次六方法所有已测点的最佳值只能称“本批已测参考差距”，不能称全空间 regret。三个 seed 样本较少，不直接宣称统计显著。LLM 或规则没有优于固定方法时同样如实报告。

```bash
source /data6/user21312216/miniconda3/etc/profile.d/conda.sh
conda activate dosa
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
cd /data6/user21312216/rsi-demo
python -m scripts.compare_rsi_strategies --output runs/rsi-formal-50x100-20261203 --workers 18
```

结果目录提供每组独立 run.log、原始 runs/、输入快照、短期记忆、事件回放、result.json；主目录提供 manifest.json、status.json、results.json 和 report.md。索引报告会随各试验完成而更新，未完成试验不能当成最终结果。
