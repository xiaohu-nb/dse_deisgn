# 最佳硬件、Mapping 与 DOSA 历史 EDP 核对

2026-12-03，只读取已有实验产物，没有启动新的搜索。复查脚本：`scripts/audit_best_architectures.py`；[完整审计结果](best-architecture-audit.json)含每次试验的硬件路径、24 层 mapping 路径、原文件及语义 SHA-256。

## 图中平台的含义

18 次试验中，13 次在第 30 个评估以内首次达到自己的最终已测最佳值，15 次在 31 次以内。例外：GA-seed1 在第 42 次、BO-seed1 在第 40 次、GA-seed2 在第 39 次才达到最终值。因此多数曲线约 30 次进入平台，但不能把平台当作全空间收敛证明；本次只搜索 245 点中的最多 50 点，内层 mapping 也有有限预算。

## 是否得到同一硬件与 Mapping

硬件元组依次为 PE 边长、SP KiB、ACC KiB。下面相同分组不仅 EDP 相同，生成的硬件 YAML 语义与全部 24 个 mapping 原文件 SHA-256 也分别相同。

| seed | 方法组 | 最佳硬件 | EDP（uJ·cycle） |
|---:|---|---|---:|
| 0 | A | (128,128,256) | 1.6998294172417×10¹¹ |
| 0 | B=C=D=E=F | (128,256,1569) | 1.6529610291436×10¹¹ |
| 1 | A | (128,256,128) | 2.0315804242559×10¹¹ |
| 1 | B | (128,128,128) | 2.0662152160728×10¹¹ |
| 1 | C | (128,256,64) | 1.8375257363337×10¹¹ |
| 1 | D=E=F | (64,256,512) | 1.8705384036882×10¹¹ |
| 2 | A=B=C=D=E=F | (128,256,512) | 1.5388352256641×10¹¹ |

本批最低值来自 seed 2；总 cycles 为 9,795,677，总能量为 15,709.33 uJ。六组都访问该候选，且同一 seed、硬件、算子与预算下 deterministic mapper 给出同一 mapping，这解释了结果相同。这里的 mapping 是逐层 24 个文件组成的集合，不是一个完整网络调度文件。

代表性硬件文件：`/data6/user21312216/rsi-demo/runs/rsi-formal-50x100-20261203/F-seed2/runs/20261203-111621-0ed74642/eval_029/hardware/gemmini_128_256_512/arch.yaml`。对应 mapping 为同一 `eval_029` 下的 `layer_000` 到 `layer_023/timeloop-mapper.map.yaml`，各路径见 JSON。

## DOSA 的 10⁸ 量级是否得到确认

读取 DOSA 主输出目录的完整 ResNet50 历史 CSV，按当前 workload 的出现次数加权 cycles 和 energy，得到最低 `86,841,790,525.0337 uJ·cycle`，即 **8.684×10¹⁰**。对应 `gd_best_result_resnet50.txt` 和历史日志一致。源 CSV 是 `dosa/output_dir/gd_results_resnet50_6-2026-11-12--08-46-33-42LW110XGF92IGA7.csv`，覆盖 24 个唯一层。总 cycles=6,440,653、总 energy=13,483.3829 uJ。

同一历史日志报告搜索硬件为 `[128,877.0,785.0]`，其临近原始调用目录名为 `gemmini_128_877.0_784.0`。存在浮点参数取整/导出差异，因此不能不经重建就把日志元组当成精确的实际硬件。本轮没有重放这些历史 mapping，也不宣称它们已经符合当前评估协议。

另读取 `dosa/rsi/runs/*/output/gd_best_result_resnet50.txt` 的 29 个结果，最低是 `86,379,812,627.93611`（**8.638×10¹⁰**），来自 `4b243dafa4c92ab7`。这是保存的历史值，尚未按当前 seeded Mapper 和硬件约束复评。所检查的完整网络结果中没有确认 **10⁸ uJ·cycle** 的最优值。

单位必须分清：

| 字段 | 单位/含义 |
|---|---|
| 原生 stats 中 `Energy: ... uJ` | 微焦耳 |
| DOSA CSV 单层 `target.edp` | J·cycle，即该层 cycle×energy_uJ×10⁻⁶；已从 CSV 数值核验 |
| DOSA `aggregate_rows` 的网络输出 | sum(count×cycle) × sum(count×energy_uJ)，uJ·cycle |
| 当前 demo `edp_uj_cycle` | 同上，uJ·cycle |

历史主输出 8.684×10¹⁰ uJ·cycle 等于 8.684×10⁴ J·cycle；本批最佳 1.5388×10¹¹ uJ·cycle 等于 1.5388×10⁵ J·cycle。不能把单层 target.edp、归一化预测 loss 与完整网络目标直接对比。

本批最低 EDP 数值约为历史主输出的 1.772 倍。不过 DOSA 的 SP/ACC 取值不在 demo 的三参数离散域内，且 DOSA 联合优化 mapping 后评估自定义 mapping，本轮用固定预算 random mapper。这个差距目前无法归因为 GA、BO 或 RSI 外层策略；需要统一硬件、mapping 搜索预算、单位和评估器后再比较。
