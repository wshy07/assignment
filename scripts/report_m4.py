"""第 5 节：训练与生成（学生报告口吻）。"""

from build_report import code, figure, fmt, table


def section(ctx):
    s = ctx.get("m4_summary") or {}
    cfg = (ctx.get("m4_config") or {}).get("model", {})
    tcfg = (ctx.get("m4_config") or {}).get("training", {})
    prov = ctx.get("m4_prov") or {}
    ver = ctx.get("verification") or {}
    sample = ctx.get("m4_sample") or {}
    debug_sample = ctx.get("m4_debug_sample") or {}
    rows = ctx.get("m4_metrics") or []
    val0 = next((r["val_loss"] for r in rows if r["step"] == 0), None)
    val_end = s.get("val_loss")
    text = (sample.get("text") or "").replace("\n", " ")
    debug_text = (debug_sample.get("text") or "").replace("\n", " ")
    return f"""
<h2>5&nbsp;&nbsp;训练、恢复和生成</h2>
<p>这一阶段把前面几部分接成一个能跑的循环：从数据里采 next-token 窗口、梯度累积、验证、保存和恢复，以及
用最后位置的 logits 自回归生成。我补了 S1–S3 和 G1–G3 六个 TODO。</p>

<h3>5.1 代码位置</h3>
{table(["TODO", "文件 / 函数", "做法"], [
    ["S1", "<code>data.py:get_batch</code>",
     "对每个起点 s 取 <code>x=data[s:s+T]</code>、<code>y=data[s+1:s+T+1]</code>，堆起来转成 long 张量放设备。"],
    ["S2", "<code>student.py:train_step</code>",
     "先 zero_grad，再对每个 microbatch 求 loss、除以 microbatch 数后 backward，全部完事再裁剪和 step。"],
    ["S3", "<code>student.py:weighted_validation_loss</code>",
     "按 token 数加权：<code>Σ(loss·tokens)/Σtokens</code>。"],
    ["G1", "<code>sampling.py:last_logits</code>", "取 <code>logits[:, -1, :]</code>。"],
    ["G2", "<code>sampling.py:temperature_probabilities</code>", "先 <code>logits/τ</code> 再复用 softmax。"],
    ["G3", "<code>sampling.py:nucleus_keep</code>",
     "按概率从高到低累加，保留到累计概率第一次达到 top_p 的那个 token 为止。"],
], widths=["7%", "30%", "63%"])}

<h3>5.2 测试</h3>
{code('''$ python -m lab_tools.check m4
milestone_tests/test_m4.py .......   [prepare、shift、梯度累积、采样边界、EOS、端到端、恢复、过拟合]
tests/test_data.py .                 [get_batch]
tests/test_serialization.py .        [checkpoint]
============================= 86 passed in 4.52s ==============================''')}
<p>shift 的测试很直观：<code>data=arange(10)</code>、<code>B=2, T=3, starts=[0,6]</code> 时
<code>x=[[0,1,2],[6,7,8]]</code>、<code>y=[[1,2,3],[7,8,9]]</code>，y 正好是每个位置的下一个 token。</p>
<p>固定 batch 过拟合：<code>verify_training</code> 用 2×16 的同一批数据、lr=0.01 训练 100 步，
loss 从 <b>{fmt(ver.get('overfit_initial_loss'), 4)}</b> 降到 <b>{fmt(ver.get('overfit_final_loss'), 6)}</b>。
连续训练和“训 3 步→保存→恢复→再训 3 步”的参数最大差是 <b>{fmt(ver.get('recovery_max_abs_diff'), 9)}</b>，
恢复的东西包括模型权重、优化器状态（t/m/v）和 Python/NumPy/Torch 的随机数状态。</p>
<p>梯度累积我也和一次大 batch 对了：一次 <code>train_step([(x,y)])</code> 和拆成两个 microbatch 的结果在
<code>atol=2e-6</code> 内一致。</p>

<h3>5.3 短训练</h3>
<p>课程平台这次没有发放正式数据目录，所以数据是我用 M1 的 10K 词表在 TinyStories 前 100 MB 上自己准备的
（train 21,649,748 token / valid 3,820,891 token）。这点要说明：数据、词表都和课程统一数据不同，
loss 不能直接和排行榜比，但同一份数据内部的对比是有效的。</p>
{table(["项目", "值"], [
    ["数据身份", f"<code>{prov.get('data_identity', '—')[:32]}…</code>"],
    ["tokenizer SHA-256", f"<code>{prov.get('tokenizer_sha256', '—')[:32]}…</code>"],
    ["模型", f"V={cfg.get('vocab_size')}, T={cfg.get('context_length')}, D={cfg.get('d_model')}, L={cfg.get('num_layers')}, "
             f"H={cfg.get('num_heads')}, F={cfg.get('d_ff')}"],
    ["参数量", f"{prov.get('parameters', 0):,}"],
    ["训练", f"{s.get('step', 0)} 步 × {tcfg.get('batch_size', 0)*tcfg.get('gradient_accumulation', 0)*cfg.get('context_length', 0):,} token = {s.get('tokens', 0):,}"],
    ["学习率", f"max={tcfg.get('max_lr')}, min={tcfg.get('min_lr')}, warmup={tcfg.get('warmup_steps')}, schedule={tcfg.get('schedule_steps')} 步"],
    ["精度 / 设备", "fp32 / cpu（16 线程）"],
    ["总耗时", f"{fmt(s.get('wall_seconds'), 1)} s（约 {s.get('wall_seconds', 0)/60:.1f} min）"],
    ["吞吐", f"{fmt(s.get('tokens_per_second'), 0)} token/s"],
    ["验证 loss", f"{fmt(val0, 4)} → <b>{fmt(val_end, 4)}</b>（perplexity ≈ {fmt(s.get('perplexity'), 1)}）"],
    ["验证范围", f"context={tcfg.get('eval_context_length')}, batch={tcfg.get('eval_batch_size')}, "
               f"{tcfg.get('eval_batches')} 个 batch（{s.get('val_tokens', 0):,} token）"],
], widths=["26%", "74%"])}
{figure("m4_pilot_curve.png", "图 5-1　训练损失（灰）和验证损失（蓝）随 token 数的变化。", "80%")}
<p>验证 loss 从初始化的 <b>{fmt(val0, 3)}</b>（接近 ln(10000)=9.21）降到 <b>{fmt(val_end, 3)}</b>，曲线一直往下，
训练和验证也没有明显分叉，说明模型是在同分布上真的学到了东西。不过 4.1M token 对 8.33M 参数还是欠训练，
曲线末尾还没完全平。本机一步大约 {fmt((s.get('wall_seconds') or 0)/max(s.get('step') or 1, 1), 2)} s（8192 token/步），
这也是我没跑课程示例 40.96M token 规模的原因。</p>

<h3>5.4 生成</h3>
<p>用最后的 checkpoint 在固定 prompt、固定种子下生成：</p>
{code(f'''prompt = {sample.get("prompt")!r}   max_new_tokens = {sample.get("max_new_tokens")}
temperature = {sample.get("temperature")}   top_p = {sample.get("top_p")}   seed = {sample.get("seed")}
{text}''') if sample else "<p>（生成记录缺失）</p>"}
<p>作为对照，同样 prompt 在只训了 40 步的 debug 模型上输出是这样的（流程通了，但模型还没学会语言）：</p>
{code(f'''{debug_text!r}''') if debug_sample else ""}
<p>生成时每次只取最后一个位置的 logits；温度 τ 先除到 logits 上再 softmax，τ 越大分布越平；top-p 是按概率排序后
保留最短的前缀，保留下来再重新归一化采样。采到 <code>eos_id</code>（本数据是 256，也就是
<code>&lt;|endoftext|&gt;</code>）就停。上下文超过 256 时只留最近 256 个 token，位置重新从 0 编号，
没有用 KV cache。</p>

<h3>5.5 我踩过的坑</h3>
{code('''# 坑 1：A1 第一次跑就 NameError
$ python -m pytest tokenizer_lab_tests/test_naive.py -q
E   NameError: name 'adjacent_pairs' is not defined
# 只有 count_pairs 挂，A2-A4 和 C 部分都过，所以不是算法问题，是忘了 import
# 修：from .common import ..., adjacent_pairs
# 再跑：21 passed（M1 全量 49 passed）

# 坑 2：配置文件的 BOM
$ python -m lab_tools.train --config var/bench.json ...
json.decoder.JSONDecodeError: Unexpected UTF-8 BOM (line 1 column 1)
# 原因：Windows PowerShell 的 Set-Content -Encoding utf8 写了 BOM，配置读取用的是严格 utf-8
# 修：配置用 ASCII 写，之后同一命令能跑完''')}
<p>这两处我都只改了实现或者输入文件，没有动测试。</p>

<h3>5.6 一段训练代码</h3>
<p><code>train_step</code> 是我觉得最能反映训练流程的一段：</p>
{code('''def train_step(model, optimizer, batches, max_norm=1.0, precision="fp32"):
    optimizer.zero_grad(set_to_none=True)
    total = 0.0
    for x, y in batches:
        loss = forward_loss(model, x, y, precision)
        if not torch.isfinite(loss):
            raise FloatingPointError("训练损失非有限")
        (loss / len(batches)).backward()
        total += loss.detach().item()
    clip_gradients(model.parameters(), max_norm)
    optimizer.step()
    return total / len(batches)''')}
<p>我验证过的不变量是“累积 n 个 microbatch 和一次 n 倍大 batch 的更新等价”。这也解释了为什么第 4 步要除以
<code>len(batches)</code>：交叉熵已经是 batch 内平均了，不除的话梯度会放大 n 倍。</p>
"""
