"""Offline HTML report, with no CDN or external service dependencies."""
import html
import json
import math
import pathlib


def render_report(summaries, output, memory_entries=None):
    output = pathlib.Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    esc = lambda x: html.escape(str(x))
    blocks = []
    rows = []
    for s in summaries:
        best = s.get("best")
        score = best["metrics"]["edp_uj_cycle"] if best else None
        evaluations = s["evaluations"]
        native = evaluations + ([s["verification"]["evaluation"]] if s["verification"].get("evaluation") else [])
        mapper_calls = sum(r["mapper_invocations"] for r in native)
        model_calls = sum(r["model_invocations"] for r in native)
        ledger = s.get("budget_ledger", {})
        mapper_calls = ledger.get("mapper_invocations", mapper_calls)
        model_calls = ledger.get("model_invocations", model_calls)
        rows.append(f'<tr><td>{esc(s["task"]["id"])}</td><td>{esc(s["mode"])} / memory={s["memory_enabled"]}</td>'
                    f'<td>{esc(s["seed"])}</td><td>{esc(s["status"])}</td><td>{score:.5g}</td>'
                    f'<td>{s["architecture_calls"]}</td><td>{mapper_calls} / {model_calls}</td>'
                    f'<td>{s["wall_seconds"]:.2f}</td></tr>' if score is not None else
                    f'<tr><td>{esc(s["task"]["id"])}</td><td>{esc(s["mode"])}</td><td colspan="6">无完整有效结果</td></tr>')
        points = [(i + 1, r["incumbent_edp_uj_cycle"]) for i, r in enumerate(evaluations)
                  if r.get("incumbent_edp_uj_cycle")]
        svg = ""
        if points:
            ys = [math.log10(y) for _, y in points]
            lo, hi = min(ys), max(ys)
            coords = [(50 + (x-1) * 650 / max(len(evaluations)-1, 1),
                       160 - 120 * (y-lo) / max(hi-lo, 0.01)) for (x, _), y in zip(points, ys)]
            poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in coords)
            svg = ('<svg viewBox="0 0 760 205" role="img" aria-label="incumbent EDP curve">'
                   '<path d="M50 20V170H715" fill="none" stroke="#64748b"/>'
                   f'<polyline points="{poly}" fill="none" stroke="#38bdf8" stroke-width="3"/>'
                   f'<text x="55" y="20">log10 EDP: {lo:.3f}–{hi:.3f}</text>'
                   '<text x="250" y="198">搜索调用次数（包含失败）</text></svg>')
        timeline = []
        for d, r in zip(s["decisions"], evaluations):
            val = r["metrics"]["edp_uj_cycle"] if r.get("metrics") else r.get("error")
            timeline.append(f'<tr><td>{d["index"]+1}</td><td>{esc(d.get("stage_id", "search"))} / {esc(d["optimizer"])}</td>'
                            f'<td>{esc(d["candidate"])}</td><td>{esc(d["reason"])}</td>'
                            f'<td>{esc(r["status"])}</td><td>{esc(val)}</td></tr>')
        workflow_panel = ""
        if s.get("workflow_spec"):
            workflow_panel = ('<details><summary>Workflow 阶段、revision 与预算账本</summary>'
                              f'<pre>{esc(json.dumps({"stages": s["workflow_spec"]["stages"], "state": s["workflow_state"]}, ensure_ascii=False, indent=2))}</pre></details>')
        if "rsi_actions" in s:
            action_rows = []
            for action in s["rsi_actions"]:
                request = action["action"]
                action_rows.append(f'<tr><td>{esc(request["action_id"])}</td><td>{esc(action["stage_id"])}</td>'
                                   f'<td>{esc(request["action"])}</td><td>{esc(request["payload"])}</td>'
                                   f'<td>{esc(request["reason"])}</td><td>{action["workflow_revision"]}</td></tr>')
            workflow_panel += ('<h3>RSI 动作轨迹</h3><table><thead><tr><th>动作 ID</th><th>阶段</th><th>动作</th>'
                               '<th>参数</th><th>证据 / 理由</th><th>revision</th></tr></thead>'
                               f'<tbody>{"".join(action_rows)}</tbody></table>'
                               '<details><summary>控制成本与后续观测（路径内观察，不表示因果收益）</summary>'
                               f'<pre>{esc(json.dumps({"cost": s["rsi_cost"], "actions": s["rsi_actions"]}, ensure_ascii=False, indent=2))}</pre></details>')
        blocks.append(f'<section><h2>{esc(s["task"]["id"])} · {esc(s["mode"])} · {esc(s["run_id"])}</h2>'
                      f'<p>最佳架构 [PE mesh维度, Scratchpad KB, Accumulator KB]：{esc(best["candidate"] if best else None)}；'
                      f'固定 mapping 复核：{esc(s["verification"].get("matched", False))}</p>{svg}'
                      '<table><thead><tr><th>步</th><th>阶段 / 方法</th><th>架构</th><th>选择理由</th><th>状态</th><th>EDP / 错误</th></tr></thead>'
                      f'<tbody>{"".join(timeline)}</tbody></table>'
                      f'{workflow_panel}'
                      f'<details><summary>检索经验快照（{len(s["memory_snapshot"])} 条）</summary>'
                      f'<pre>{esc(json.dumps(s["memory_snapshot"], ensure_ascii=False, indent=2))}</pre></details>'
                      '<details><summary>本次形成的候选经验与方法成本</summary>'
                      f'<pre>{esc(json.dumps(s.get("lesson", {}), ensure_ascii=False, indent=2))}</pre></details>'
                      f'<p>服务器产物：<code>{esc(s["directory"])}</code>；详细决策和工具命令见 events.jsonl / eval_*/request.json / layer_*/tool.log。</p></section>')
    content = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>RSI DNN DSE · Demo v0.4</title><style>
body{font:15px/1.65 system-ui,sans-serif;background:#0b1220;color:#dce7f4;margin:0;padding:28px;max-width:1280px;margin:auto}
h1,h2{color:#f8fafc}h1{font-size:28px}h2{font-size:20px}section{background:#131f32;border:1px solid #26364e;border-radius:12px;padding:22px;margin:22px 0}
table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:9px;border-bottom:1px solid #334155;text-align:left;vertical-align:top;overflow-wrap:anywhere}
th{color:#7dd3fc}svg{width:100%;max-width:820px}svg text{fill:#cbd5e1;font-size:12px}pre{white-space:pre-wrap;max-height:340px;overflow:auto;font-size:12px}code{overflow-wrap:anywhere}.note{color:#fcd34d}
</style><h1>RSI：DNN 硬件设计空间探索 Demo v0.4</h1>
<p>负载分析 → 检索候选经验 → 按观测选择搜索方法 → Timeloop 评估 → 预算与进展反馈 → 固定 mapping 复核 → 保存候选经验。</p>
<p class="note">这些是工程闭环的试运行。单种子、小预算与不同的随机 mapping 不足以证明策略优越性或跨任务泛化。经验条目均为待验证候选。</p>
<p>统一目标：Σ(层重复次数 × cycles) × Σ(层重复次数 × energy_uJ)，越小越好。架构调用上限包含失败与最终复核；同时受墙钟预算限制。mapper 内部无效尝试总数不可观测。</p>
<table><thead><tr><th>负载</th><th>策略</th><th>seed</th><th>状态</th><th>最佳 EDP (uJ·cycle)</th><th>架构调用</th><th>mapper / model调用</th><th>总秒数</th></tr></thead><tbody>'''
    content += "".join(rows) + "</tbody></table>" + "".join(blocks)
    content += (f'<section><h2>经验库</h2><p>共 {len(memory_entries or [])} 条：历史证据与本次试运行分开标记；'
                '历史分数不参与新实验排名。可行的历史架构可以重新仿真；方法贡献仅作观察，不视为因果结论。</p></section></html>')
    output.write_text(content, encoding="utf-8")
    return output
