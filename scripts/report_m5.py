"""报告第 5 节：M5 受控优化实验。"""

from build_report import code, figure, fmt, read_json, table


def section(ctx):
    choice = read_json(ctx["report_dir"] / "data" / "m5_choice.json", {}) or {}
    trials = ctx.get("m5_trials") or {}
    base_s = ctx.get("m5_baseline_summary") or {}
    cand_s = ctx.get("m5_candidate_summary") or {}
    base_c = (ctx.get("m5_baseline_config") or {}).get("training", {})
    cand_c = (ctx.get("m5_candidate_config") or {}).get("training", {})
    base_p = (ctx.get("m5_baseline_prov") or {}).get("parameters")
    cand_p = (ctx.get("m5_candidate_prov") or {}).get("parameters")
    base_m = (ctx.get("m5_baseline_config") or {}).get("model", {})
    cand_m = (ctx.get("m5_candidate_config") or {}).get("model", {})
    base_sample = ctx.get("m5_baseline_sample") or {}
    cand_sample = ctx.get("m5_candidate_sample") or {}

    trial_rows = []
    for item in trials.get("runs", []):
        trial_rows.append([
            item.get("name", ""), item.get("change", ""), f"{item.get('tokens', 0):,}",
            fmt(item.get("val_loss"), 4), fmt(item.get("seconds"), 1), item.get("verdict", ""),
        ])

    compare_row = []
    for role, summary, params, cfg, model in (
        ("baseline", base_s, base_p, base_c, base_m),
        ("candidate", cand_s, cand_p, cand_c, cand_m),
    ):
        compare_row.append([
            role,
            choice.get("candidate_change", "—") if role == "candidate" else "无（默认 SwiGLU + RoPE + pre-norm，无权重共享）",
            f"{params:,}" if params else "—",
            f"{summary.get('tokens', 0):,}",
            fmt(summary.get("wall_seconds"), 1),
            f"<b>{fmt(summary.get('val_loss'), 4)}</b>",
            fmt(summary.get("tokens_per_second"), 0),
            "null（CPU）",
        ])

    delta = None
    if base_s.get("val_loss") is not None and cand_s.get("val_loss") is not None:
        delta = cand_s["val_loss"] - base_s["val_loss"]
    return f"""
<h2>5&nbsp;&nbsp;M5 优化研究：受控对照实验</h2>
<p>M5 的目标不是“刷低 loss”，而是提出一个可检验的优化假设，在<b>只改变一个变量</b>的前提下与可靠基线比较，
并如实解释结果（包括没有提升的情况）。</p>

<h3>5.1 假设与计划</h3>
<div class="box"><div class="box-title">研究问题与假设</div>
<p><b>{choice.get('question', '（待填）')}</b></p>
<p>{choice.get('hypothesis', '')}</p>
</div>
{table(["项目", "设定"], [
    ["唯一改变", choice.get("candidate_change", "—")],
    ["保持不变", "数据与 tokenizer（同一 manifest）、模型其余超参、随机种子 42、训练 token 数、"
                 "验证窗口（context=256、batch=8、32 个 batch）、优化器超参、学习率日程"],
    ["比较方式", "相同训练 token 数（tokens 对照），另外报告实际耗时"],
    ["主指标", "最终验证交叉熵（固定验证窗口）；辅指标为吞吐与生成文本"],
    ["预期", choice.get("expectation", "—")],
], widths=["22%", "78%"])}
<p>计划：先用 150 步的<b>前缀试跑</b>（沿用 500 步日程，因此学习率轨迹与正式运行的前 150 步一致）比较几类候选，
再选最有依据的一个跑完整 500 步。试跑只用于筛方向，最终结论只基于两次完整运行的对照。</p>

<h3>5.2 探索性试跑</h3>
<p>四组试跑都从相同初始化（seed 42）出发、每步 8192 token、150 步共 1,228,800 token，使用 8 个 CPU 线程并行运行，
因此试跑的墙钟时间受资源竞争影响，只用来比较 loss，不作为性能结论。</p>
{table(["试跑", "改动", "训练 tokens", "验证 loss", "耗时 s", "结论"], trial_rows,
       widths=["16%", "30%", "16%", "13%", "11%", "14%"]) if trial_rows else "<p>（试跑记录缺失）</p>"}
{figure("m5_trials.png", "图 5-1　探索性试跑的验证损失（150 步，500 步日程的前缀）。", "82%")}
<p><b>试跑解读：</b>(1) 关闭 RoPE 后验证 loss 比基线高约 0.30，说明在 256 上下文、1.2M token 时位置信息已经有用，
移除它会让模型退化为“词袋式”的下一词预测；(2) 共享输入/输出 embedding 的结果最差（高约 2.30），
这不是“权重共享没用”的证据，而是<b>初始化尺度不匹配</b>：框架把 embedding 初始化为 N(0,1)，
共享后 lm_head 的 logits 尺度被放大，训练早期 loss 长期停在 5–8 附近，150 步内没有恢复；
公平的 tying 实验需要同时缩小初始化（例如 1/√D）或单独初始化，本报告没有把它选为候选；
(3) 把峰值学习率从 1e-3 提高到 2e-3 在 150 步时把 loss 从 3.43 降到 3.20，是四组里唯一明显更好的方向，
因此选它作为完整对照的候选。</p>

<h3>5.3 基线与候选的结果</h3>
{table(["运行", "改动", "参数量", "训练 tokens", "耗时 s", "验证 loss", "tokens/s", "峰值显存"], compare_row,
       widths=["10%", "27%", "10%", "12%", "9%", "11%", "9%", "8%"])}
<p>两次运行使用同一份数据（data identity 相同）、相同验证窗口与相同种子；候选相对基线的验证 loss 变化为
<b>{'+' if (delta or 0) >= 0 else ''}{fmt(delta, 4) if delta is not None else '—'}</b>
（相对变化 {fmt(delta / base_s['val_loss'] * 100, 2) if delta is not None and base_s.get('val_loss') else '—'}%）。</p>
<table>
<tr><th style="width:24%">项目</th><th>baseline</th><th>candidate</th></tr>
<tr><td>模型</td><td>D={base_m.get('d_model')}, L={base_m.get('num_layers')}, H={base_m.get('num_heads')}, F={base_m.get('d_ff')},
    use_rope={base_m.get('use_rope')}, tie={base_m.get('tie_embeddings')}</td>
    <td>D={cand_m.get('d_model')}, L={cand_m.get('num_layers')}, H={cand_m.get('num_heads')}, F={cand_m.get('d_ff')},
    use_rope={cand_m.get('use_rope')}, tie={cand_m.get('tie_embeddings')}</td></tr>
<tr><td>batch × 累积 × context</td><td>{base_c.get('batch_size')} × {base_c.get('gradient_accumulation')} × 256</td>
    <td>{cand_c.get('batch_size')} × {cand_c.get('gradient_accumulation')} × 256</td></tr>
<tr><td>总步数 / 日程步数</td><td>{base_c.get('total_steps')} / {base_c.get('schedule_steps')}</td>
    <td>{cand_c.get('total_steps')} / {cand_c.get('schedule_steps')}</td></tr>
<tr><td>αmax / αmin / warmup</td><td>{base_c.get('max_lr')} / {base_c.get('min_lr')} / {base_c.get('warmup_steps')}</td>
    <td>{cand_c.get('max_lr')} / {cand_c.get('min_lr')} / {cand_c.get('warmup_steps')}</td></tr>
<tr><td>最终 perplexity</td><td>{fmt(base_s.get('perplexity'), 1)}</td><td>{fmt(cand_s.get('perplexity'), 1)}</td></tr>
<tr><td>status</td><td>{base_s.get('status', '—')}</td><td>{cand_s.get('status', '—')}</td></tr>
</table>

<h3>5.4 曲线与生成比较</h3>
{figure("m5_tokens.png", "图 5-2　验证 loss 随训练 token 数变化（相同 token 数对照）。", "82%")}
{figure("m5_time.png", "图 5-3　验证 loss 随墙钟时间变化（各自单进程运行，16 线程）。", "82%")}
<p>生成比较使用相同 prompt、相同 max_new_tokens / temperature / top_p / seed，原始文本如下（不做挑选）：</p>
{table(["运行", "生成文本"], [
    ["baseline", f"<code>{(base_sample.get('text') or '（缺失）').replace(chr(10), ' ')}</code>"],
    ["candidate", f"<code>{(cand_sample.get('text') or '（缺失）').replace(chr(10), ' ')}</code>"],
], widths=["14%", "86%"])}

<h3>5.5 解释与局限</h3>
<p>在相同数据、相同种子、相同 4.096M token 预算下，候选把最终验证 loss 从 <b>{fmt(base_s.get('val_loss'), 4)}</b>
降到 <b>{fmt(cand_s.get('val_loss'), 4)}</b>（相对变化 {fmt(delta / base_s['val_loss'] * 100, 2) if delta is not None and base_s.get('val_loss') else '—'}%，perplexity
{fmt(base_s.get('perplexity'), 1)} → {fmt(cand_s.get('perplexity'), 1)}）。两条验证曲线在整个训练过程中没有交叉：
候选在每个评估点（0.8M / 1.6M / 2.5M / 3.3M / 4.1M token）都更低，因此这不是终点附近的随机波动，
而是“更大步长在欠训练区间更快下降”的稳定效应。训练过程也没有发散迹象（最终 train loss 候选
{fmt(([r for r in (ctx.get('m5_candidate_metrics') or []) if 'train_loss' in r] or [{}])[-1].get('train_loss'), 3)}，
基线 {fmt(([r for r in (ctx.get('m5_baseline_metrics') or []) if 'train_loss' in r] or [{}])[-1].get('train_loss'), 3)}）。</p>
<ul>
<li><b>证据是否支持假设？</b>支持。在小模型 + 短预算的欠训练区间，1e-3 偏保守，2e-3 用同样多的 token 得到了更低的验证损失，
且没有触发发散；这与“最佳学习率位于稳定性边缘附近”的经验一致（M3 的 toy SGD 实验也给出了同样的趋势）。</li>
<li><b>混杂因素：</b>只跑了一个种子（42），验证 loss 的差异可能部分来自初始化与数据顺序的随机性；
训练只有 {fmt((base_s.get('tokens') or 0) / 1e6, 2)}M token，模型仍处于欠训练区，架构/优化差异在更长训练下可能改变方向；
两次运行是串行执行的，但同一台笔记本在长时间训练下有约 20% 的频率/热漂移（两次运行的 FLOPs 完全相同，
墙钟时间却不同），因此时间曲线只用于说明“候选没有额外计算成本”，不用于精确吞吐排名。</li>
<li><b>不能说明什么：</b>不能据此断言 2e-3 在更大模型、更长训练或正式课程数据上同样更优（更大的模型通常需要更小的学习率）；
也不能说明 2e-3 就是最优点——试跑只比较了 1e-3 与 2e-3 两档。per-token loss 只在同一 tokenizer 下可比，
本实验两次运行使用同一 tokenizer，满足该前提。</li>
<li><b>下一步：</b>补第二个种子确认方向；在 &#123;5e-4, 1e-3, 2e-3, 3e-3, 5e-3&#125; 上做更细的学习率扫描并找出首次发散的阈值；
把训练延长到 10–20M token 观察曲线是否交叉（若交叉，说明大学习率的优势只存在于早期）。</li>
</ul>
"""
