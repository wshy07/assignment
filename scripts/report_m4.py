"""报告第 4 节：M4 训练、验证、恢复与生成。"""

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
<h2>4&nbsp;&nbsp;M4 训练并生成</h2>
<p>本阶段把前三个阶段接成完整训练循环：next-token 采样、梯度累积、全局裁剪、验证、断点恢复，以及从最后位置 logits 自回归采样。
新增 S1–S3（数据与训练/验证）和 G1–G3（采样）共 6 个 TODO。</p>

<h3>4.1 实现位置</h3>
{table(["TODO", "文件:函数", "实现要点"], [
    ["S1", "<code>training_lab_code/data.py:get_batch</code>",
     "对每个起点 s 取 <code>x=data[s:s+T]</code>、<code>y=data[s+1:s+T+1]</code>，堆叠后转 long 张量并搬设备。"],
    ["S2", "<code>training_lab_code/student.py:train_step</code>",
     "<code>zero_grad</code> → 每个 microbatch 前向并 <code>(loss/n).backward()</code> → 全局裁剪 → 一次 <code>optimizer.step()</code>；"
     "loss 非有限时抛 <code>FloatingPointError</code> 且不更新；返回未除累积数的 batch loss 均值。"],
    ["S3", "<code>student.py:weighted_validation_loss</code>",
     "<code>Σ(loss_b·tokens_b)/Σtokens_b</code>，避免最后一个小 batch 被等权平均抬高。"],
    ["G1", "<code>generation_lab_code/sampling.py:last_logits</code>", "取 <code>logits[:, -1, :]</code>。"],
    ["G2", "<code>sampling.py:temperature_probabilities</code>", "先 <code>logits/τ</code> 再复用 T6 softmax。"],
    ["G3", "<code>sampling.py:nucleus_keep</code>",
     "按降序概率的“不含自身前缀和 &lt; top_p”生成 mask，保证首次跨过阈值的 token 被保留。"],
], widths=["7%", "33%", "60%"])}

<h3>4.2 正确性验收</h3>
{code('''$ python -m lab_tools.check m4
milestone_tests/test_m4.py .......   [prepare 保持 ID、shift/加权验证、梯度累积、采样边界、EOS/上下文、端到端恢复、过拟合]
tests/test_data.py .                 [get_batch 与 PDF 适配器]
tests/test_serialization.py .        [checkpoint 保存/加载]
============================= 86 passed in 4.52s ==============================''')}
<p><b>输入/目标错一位的例子：</b><code>data = arange(10)</code>，<code>B=2, T=3, starts=[0,6]</code> 时
<code>x = [[0,1,2],[6,7,8]]</code>，<code>y = [[1,2,3],[7,8,9]]</code>；<code>y</code> 的每个位置都是 <code>x</code> 对应位置的下一 token，
最后一个目标 <code>data[s+T]</code> 仍然可索引，因为 <code>s ≤ len(data)−T−1</code>。</p>
<p><b>固定 batch 过拟合：</b><code>verify_training</code> 用 2×16 的固定 batch、lr=0.01 训练 100 步，
loss 从 <b>{fmt(ver.get('overfit_initial_loss'), 4)}</b> 降到 <b>{fmt(ver.get('overfit_final_loss'), 6)}</b>；
这证明 S1/S2 的前向、损失、反传、裁剪和 step 串起来确实在优化同一个目标。</p>
<p><b>连续训练 vs 保存-恢复：</b>先用相同种子训练 3 步并保存 checkpoint，再各自训练 3 步；
连续分支与“恢复分支”的参数最大绝对差为 <b>{fmt(ver.get('recovery_max_abs_diff'), 9)}</b>（要求 ≤1e−6），
3 步 loss 也逐位一致。恢复的内容包括模型权重、AdamW 的 <code>state_dict</code>（t/m/v）以及 Python/NumPy/Torch 随机数状态；
只加载权重而不恢复优化器状态，前后几步的更新幅度会不同，因此不被视为完整恢复。</p>
<p><b>梯度累积 vs 一次大 batch：</b>同一个模型和同一份 (x,y)，一次 <code>train_step([(x,y)])</code> 与拆成两个
microbatch 的 <code>train_step([(x[:2],y[:2]), (x[2:],y[2:])])</code> 反传后，loss 与参数在
<code>atol=2e−6</code> 内一致——因为两侧的梯度都是 <code>(loss₁+loss₂)/2</code> 的均值，且只在最后 step 一次。</p>

<h3>4.3 短训练实验</h3>
<p>课程平台未发放正式数据目录，因此我用自己 M1 的 10K tokenizer 在 TinyStories 前 100 MB 上按文档边界
准备了 <code>cs336-course-data-v1</code> 数据（train 21,649,748 tokens / valid 3,820,891 tokens）。这一点很重要：
<b>数据与 tokenizer 是自己生成的</b>，与平台正式数据的 loss 数值不可直接比较，但同一份数据内部的对照是有效的。</p>
{table(["项目", "值"], [
    ["数据身份（manifest SHA-256）", f"<code>{prov.get('data_identity', '—')[:32]}…</code>"],
    ["tokenizer SHA-256", f"<code>{prov.get('tokenizer_sha256', '—')[:32]}…</code>"],
    ["模型", f"V={cfg.get('vocab_size')}, T={cfg.get('context_length')}, D={cfg.get('d_model')}, L={cfg.get('num_layers')}, "
             f"H={cfg.get('num_heads')}, F={cfg.get('d_ff')}, SwiGLU, pre-norm, RoPE"],
    ["参数量", f"{prov.get('parameters', 0):,}"],
    ["训练步数 × 每步 token", f"{s.get('step', 0)} × {tcfg.get('batch_size', 0)*tcfg.get('gradient_accumulation', 0)*cfg.get('context_length', 0):,} = {s.get('tokens', 0):,} tokens"],
    ["学习率日程", f"αmax={tcfg.get('max_lr')}, αmin={tcfg.get('min_lr')}, warmup={tcfg.get('warmup_steps')}, schedule={tcfg.get('schedule_steps')} 步"],
    ["精度 / 设备 / 线程", "fp32（无 CUDA，BF16 分支未用）/ cpu / 16"],
    ["总耗时（含验证与保存）", f"{fmt(s.get('wall_seconds'), 1)} s（≈{s.get('wall_seconds', 0)/60:.1f} min）"],
    ["吞吐", f"{fmt(s.get('tokens_per_second'), 0)} tokens/s"],
    ["初始 / 最终验证 loss", f"{fmt(val0, 4)} → <b>{fmt(val_end, 4)}</b>（perplexity ≈ {fmt(s.get('perplexity'), 1)}）"],
    ["验证范围", f"验证集前部不重叠窗口，context={tcfg.get('eval_context_length')}, batch={tcfg.get('eval_batch_size')}, "
               f"{tcfg.get('eval_batches')} 个 batch（{s.get('val_tokens', 0):,} tokens）"],
], widths=["30%", "70%"])}
{figure("m4_pilot_curve.png", "图 4-1　M4 pilot：训练损失（灰）与固定验证窗口损失（蓝）随训练 token 数变化。", "82%")}
<p>验证 loss 从随机初始化的 <b>{fmt(val0, 3)}</b>（接近 ln(10000)=9.21）降到 <b>{fmt(val_end, 3)}</b>，
曲线单调下降且与训练 loss 没有明显分叉，说明模型在同分布验证集上确实学到了东西，而不是只记住了 batch。
4.1M tokens 对 8.33M 参数的模型来说仍是“欠训练”：曲线末端尚未完全持平，继续训练应还能下降。
本机单步约 {fmt((s.get('wall_seconds') or 0)/max(s.get('step') or 1, 1), 2)} s（8192 token/步），受 CPU 矩阵乘吞吐限制，这解释了为什么没有跑课程示例的 40.96M token 规模。</p>

<h3>4.4 生成实验</h3>
<p>用最终 checkpoint（step {sample.get('checkpoint_step', s.get('step', 0))}）在固定 prompt、固定种子下生成：</p>
{code(f'''prompt = {sample.get("prompt")!r}   max_new_tokens = {sample.get("max_new_tokens")}
temperature = {sample.get("temperature")}   top_p = {sample.get("top_p")}   seed = {sample.get("seed")}
generation = {text!r}''') if sample else "<p>（生成记录缺失）</p>"}
<p>同一 prompt 在 40 步 debug 模型上的输出作为对照（说明流程通了但模型还没学会语言）：</p>
{code(f'''{debug_text!r}''') if debug_sample else ""}
<p>生成循环的关键点：<code>generate</code> 每次把当前序列喂给模型，只取<b>最后一个位置</b>的 logits
<code>[B,V]</code>；温度 τ 缩放后再 softmax，得到 <code>p_i = exp(z_i/τ)/Σexp(z_j/τ)</code>，τ 越大分布越平；
之后按概率降序累计，保留达到 <code>top_p</code> 的最短前缀并重新归一化，再 <code>multinomial</code> 采样。
若采样到 <code>eos_id</code>（本数据为 256，即 <code>&lt;|endoftext|&gt;</code>）立即停止；生成的上下文超过
<code>context_length</code> 时，只保留最近 256 个 token，并把这些位置重新从 0 编号（简化的滑动窗口，不使用 KV cache）。</p>

<h3>4.5 排错记录</h3>
{code('''# 问题 1：A1 首次运行直接 NameError
$ python -m pytest tokenizer_lab_tests/test_naive.py -q
E   NameError: name 'adjacent_pairs' is not defined        # naive.py:count_pairs
# 证据：只有 count_pairs 失败，A2–A4 与 C 部分测试通过 → 排除算法错误，定位到导入缺失
# 修复：from .common import ..., adjacent_pairs
# 复跑：2 failed → 21 passed（M1 全量 49 passed）

# 问题 2：配置文件被 Windows 记事本式 UTF-8 BOM 污染
$ python -m lab_tools.train --config var/bench.json ...
json.decoder.JSONDecodeError: Unexpected UTF-8 BOM (line 1 column 1)
# 证据：lab_tools.configuration 用 utf-8 严格读取；PowerShell Set-Content -Encoding utf8 写入 BOM
# 修复：配置一律用 ASCII / utf-8-no-BOM 写入，之后同一命令正常跑完 10 步基准''')}
<p>两个问题都不是“把测试改掉”能解决的：第一个是真实的依赖导入错误，第二个是环境/编码问题。
修复都只改实现或输入文件，没有改动任何测试期望值。</p>

<h3>4.6 流程理解</h3>
<p>以 <code>train_step</code> 为例（S2 的核心），它做的是一次完整的参数更新：</p>
{code('''def train_step(model, optimizer, batches, max_norm=1.0, precision="fp32"):
    optimizer.zero_grad(set_to_none=True)          # 1) 清掉上一步残留
    total = 0.0
    for x, y in batches:                           # 2) 梯度累积
        loss = forward_loss(model, x, y, precision)
        if not torch.isfinite(loss):
            raise FloatingPointError(...)          # 3) 非有限立即停
        (loss / len(batches)).backward()           # 4) 每个 micro-batch 只贡献 1/n
        total += loss.detach().item()
    clip_gradients(model.parameters(), max_norm)   # 5) 全局裁剪
    optimizer.step()                               # 6) 只更新一次
    return total / len(batches)''')}
<p>验证时确认的不变量：<b>累积 n 个 microbatch 与一次 n 倍大 batch 的更新等价</b>。这既由单元测试保证
（loss 与参数在 2e−6 内一致），也能解释清楚为什么第 4 步要除以 <code>len(batches)</code>：
交叉熵本身已经是 batch 内平均，若不除就会把梯度放大 n 倍，与单次大 batch 不等价。</p>
"""
