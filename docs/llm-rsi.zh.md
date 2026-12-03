# DeepSeek 六动作 RSI 试运行

2026-12-03 已接入最近 10 个观测、前 5 个成功硬件、GA/BO 诊断和最近 6 条动作短期记忆；实际输入格式和查看路径见 [LLM 输入与短期记忆](llm-context-memory.zh.md)。

`--mode rsi-llm` 使用与 `rsi-rule`、`rsi-fixed` 相同的阶段计划、Timeloop 评估器、`WorkflowExecutor.apply_action()` 校验器和 `BudgetLedger`。模型只返回 `continue / modify / reinitialize / switch / reallocate / stop` 的动作提议；引用当前 workflow revision 和 state fingerprint 的动作封装由本地代码生成。

## 凭据

优先通过环境变量 `DEEPSEEK_API_KEY` 提供。服务器的 `run.sh` 在变量缺失时会读取 `$HOME/.config/rsi-demo/deepseek.key`；该文件必须位于仓库外，权限为 `0600`。不得把密钥放进 YAML、命令行参数、Git 或运行记录。聊天中曾出现过的密钥在试用结束后应轮换。

## 运行

```bash
cd /data6/user21312216/rsi-demo
./run.sh run --workload resnet50 --mode rsi-llm --seed 0 --max-evals 8 --wall-seconds 240
./run.sh replay runs/<run-id>
```

默认每次运行至多发起 6 次 API 请求，单次 timeout 至多 12 秒，且受剩余搜索墙钟约束。配置项位于 `configs/demo.yaml` 的 `llm` 字段。API 失败、返回非法 JSON、动作不合法时，运行时采用受校验的 `continue` 回退；动作被执行器拒绝达到阈值后切换规则策略。`summary.json` 的 `rsi_cost` 和 `events.jsonl` 的 `policy_call` 记录调用次数、token 数和延迟，不记录密钥或完整请求体。API 美元费用尚未按动态价格换算，应以供应商账单为准。

正式比较应让 `rsi-fixed`、`rsi-rule` 和 `rsi-llm` 使用相同的 workload、seed、阶段计划、评估预算与墙钟预算，记录实际 Timeloop 次数及 API 成本。一次试运行只证明链路工作，不证明 LLM 策略收益。
