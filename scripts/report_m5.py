"""第 6 节：优化实验（学生报告口吻）。"""

from build_report import figure, fmt, read_json, table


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
    for role, summary, params in (
        ("baseline", base_s, base_p),
        ("candidate", cand_s, cand_p),
    ):
        compare_row.append([
            role,
            choice.get("candidate_change", "—") if role == "candidate" else "无改动",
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
<h2>6&nbsp;&nbsp;我做的优化实验</h2>
<p>M5 没有规定必须做哪个方向。我想先看最基础的一个问题：在这个小模型、短预算的情况下，学习率是不是还可以再大一点。
所以我比较了“只改 max_lr”的两次训练，其他都保持一样。</p>

<h3>6.1 想验证什么</h3>
<p><b>问题：</b>{choice.get('question', '（待填）')}</p>
<p>{choice.get('hypothesis', '')}</p>
{table(["项目", "设定"], [
    ["唯一改变", choice.get("candidate_change", "—")],
    ["保持不变", "数据与 tokenizer、模型结构和其余超参、种子 42、训练 token 数、验证窗口、优化器超参、学习率日程"],
    ["比较方式", "相同训练 token 数（另外记录耗时）"],
    ["主指标", "最终验证 loss"],
], widths=["20%", "80%"])}
<p>我先做了 150 步的试跑来筛方向（沿用 500 步的日程，所以学习率轨迹和正式运行的前 150 步一样），
选完之后再各跑完整的 500 步。试跑只用来选方向，最后的结论只看两次完整运行。</p>

<h3>6.2 先做试跑</h3>
<p>四组试跑都从相同初始化（seed 42）开始，每步 8192 token，150 步共 1,228,800 token；四个进程并行跑、每个 8 线程，
所以时间是受竞争影响的，只能用来比 loss 高低，不能比快慢。</p>
{table(["试跑", "改动", "训练 tokens", "验证 loss", "耗时 s", "对比"], trial_rows,
       widths=["16%", "30%", "16%", "13%", "11%", "14%"]) if trial_rows else "<p>（试跑记录缺失）</p>"}
{figure("m5_trials.png", "图 6-1　四组试跑的验证损失（对数纵轴）。", "80%")}
<p>我的理解是：(1) 关掉 RoPE 后 loss 反而高了约 0.30，说明 256 的上下文里位置信息已经有用；
(2) 共享输入和输出 embedding 的结果最差（高约 2.30），但我觉得这不是“共享没用”的结论，而是初始化尺度不匹配：
框架的 embedding 初始化是 N(0,1)，共享之后输出 logits 被放大，训练早期 loss 一直卡在 5–8，
150 步都没恢复。如果要做公平的 tying 实验，应该同时把初始化改小；(3) 把学习率从 1e-3 加到 2e-3 是四组里
唯一明显更好的方向，所以我就选了它。</p>

<h3>6.3 正式对比</h3>
{table(["运行", "改动", "参数量", "训练 tokens", "耗时 s", "验证 loss", "token/s", "峰值显存"], compare_row,
       widths=["10%", "24%", "10%", "12%", "9%", "11%", "9%", "9%"])}
<p>两次运行用的是同一份数据、同一个验证窗口和同一个种子；候选的验证 loss 变化是
<b>{'+' if (delta or 0) >= 0 else ''}{fmt(delta, 4) if delta is not None else '—'}</b>
（相对 {fmt(delta / base_s['val_loss'] * 100, 2) if delta is not None and base_s.get('val_loss') else '—'}%）。</p>
<table>
<tr><th style="width:22%">项目</th><th>baseline</th><th>candidate</th></tr>
<tr><td>模型</td><td>D={base_m.get('d_model')}, L={base_m.get('num_layers')}, H={base_m.get('num_heads')}, F={base_m.get('d_ff')},
    use_rope={base_m.get('use_rope')}</td>
    <td>D={cand_m.get('d_model')}, L={cand_m.get('num_layers')}, H={cand_m.get('num_heads')}, F={cand_m.get('d_ff')},
    use_rope={cand_m.get('use_rope')}</td></tr>
<tr><td>batch × 累积 × context</td><td>{base_c.get('batch_size')} × {base_c.get('gradient_accumulation')} × 256</td>
    <td>{cand_c.get('batch_size')} × {cand_c.get('gradient_accumulation')} × 256</td></tr>
<tr><td>步数 / 日程</td><td>{base_c.get('total_steps')} / {base_c.get('schedule_steps')}</td>
    <td>{cand_c.get('total_steps')} / {cand_c.get('schedule_steps')}</td></tr>
<tr><td>max_lr / min_lr / warmup</td><td>{base_c.get('max_lr')} / {base_c.get('min_lr')} / {base_c.get('warmup_steps')}</td>
    <td>{cand_c.get('max_lr')} / {cand_c.get('min_lr')} / {cand_c.get('warmup_steps')}</td></tr>
<tr><td>最终 perplexity</td><td>{fmt(base_s.get('perplexity'), 1)}</td><td>{fmt(cand_s.get('perplexity'), 1)}</td></tr>
</table>

<h3>6.4 曲线和生成</h3>
{figure("m5_tokens.png", "图 6-2　验证 loss 随训练 token 数（相同 token 对照）。", "80%")}
{figure("m5_time.png", "图 6-3　验证 loss 随墙钟时间（两次单独跑）。", "80%")}
<p>生成用的是同样的 prompt、max_new_tokens、temperature、top_p 和 seed，原文如下，没有挑：</p>
{table(["运行", "生成文本"], [
    ["baseline", f"<code>{(base_sample.get('text') or '（缺失）').replace(chr(10), ' ')}</code>"],
    ["candidate", f"<code>{(cand_sample.get('text') or '（缺失）').replace(chr(10), ' ')}</code>"],
], widths=["12%", "88%"])}

<h3>6.5 结论和不足</h3>
<p>在相同数据、种子和 4.096M token 的情况下，候选把最终验证 loss 从 <b>{fmt(base_s.get('val_loss'), 4)}</b> 降到
<b>{fmt(cand_s.get('val_loss'), 4)}</b>（<b>{fmt(delta / base_s['val_loss'] * 100, 2) if delta is not None and base_s.get('val_loss') else '—'}%</b>，
perplexity {fmt(base_s.get('perplexity'), 1)} → {fmt(cand_s.get('perplexity'), 1)}）。每个评估点候选都更低，曲线没有交叉，
训练也没有发散（最终 train loss 候选
{fmt(([r for r in (ctx.get('m5_candidate_metrics') or []) if 'train_loss' in r] or [{}])[-1].get('train_loss'), 3)}，
基线 {fmt(([r for r in (ctx.get('m5_baseline_metrics') or []) if 'train_loss' in r] or [{}])[-1].get('train_loss'), 3)}）。
所以在这个欠训练的区间里，2e-3 确实比 1e-3 走得更快。</p>
<ul>
<li>这个结果只说明“1e-3 偏保守”，不能说明 2e-3 就是最优点，我也没证明更大的学习率（比如 3e-3）不会发散。</li>
<li>只跑了一个种子（42），所以差异里也可能有一部分是初始化和数据顺序的随机性；短训练下架构或优化的差异
在更长的训练里可能会改变方向。</li>
<li>时间曲线只能说明候选没有多花计算，不能用来精确比吞吐：同一台笔记本两次运行的时间差了约 20%
（FLOPs 完全一样），我猜是频率或后台负载的影响。</li>
<li>如果接着做，我觉得最值得的是：补第二个种子、把学习率扫得更细并找到第一次发散的阈值、把训练延长到 10–20M token
看曲线会不会交叉。</li>
</ul>
"""
