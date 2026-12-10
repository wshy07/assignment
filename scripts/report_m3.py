"""报告第 3 节：M3 损失与优化器。"""

from build_report import code, figure, fmt, table


def section(ctx):
    toy = ctx.get("m3") or {}
    sgd = toy.get("sgd", {})
    adamw = toy.get("adamw", [])
    sgd_rows = []
    for lr, values in sgd.items():
        first = values[0] if values else None
        last = values[-1] if values else None
        if isinstance(last, str):
            verdict = "发散（非有限）"
            shown = "→ non-finite"
        elif last is not None and last > first:
            verdict = "发散（loss 增大）"
            shown = f"{last:.3e}"
        elif last is not None and last < 1e-6:
            verdict = "迅速收敛到 0"
            shown = f"{last:.3e}"
        else:
            verdict = "稳定下降"
            shown = f"{last:.3f}"
        sgd_rows.append([f"lr={lr}", f"{first:.3f}" if first is not None else "—", shown, verdict])
    return f"""
<h2>3&nbsp;&nbsp;M3 让参数学习：交叉熵、AdamW、调度与裁剪</h2>
<p>本阶段把 logits 变成标量损失，用 autograd 求梯度，再用自己实现的 AdamW、学习率日程和全局梯度裁剪更新参数。
学生负责 O1–O5 共 5 个数学计算，优化器的参数遍历、状态字典与原地复制由框架提供。</p>

<h3>3.1 实现位置</h3>
{table(["TODO", "文件:函数", "公式/实现"], [
    ["O1", "<code>training_lab_code/losses.py:cross_entropy</code>",
     "对扁平化后的 <code>[N,V]</code> 每行减最大值 <code>m</code>，<code>loss = mean(log Σ exp(z−m) − (z_y−m))</code>；"
     "用 <code>target_scores</code> 取出目标分数，不先 softmax 再 log。"],
    ["O2", "<code>training_lab_code/optimizer.py:AdamW.step</code>",
     "<code>m_t = β₁m + (1−β₁)g</code>，<code>v_t = β₂v + (1−β₂)g²</code>。"],
    ["O3", "同上",
     "<code>α_t = η√(1−β₂^t)/(1−β₁^t)</code>，<code>θ_t = (1−ηλ)θ − α_t m_t/(√v_t+ε)</code>；t 从 1 开始。"],
    ["O4", "<code>optimizer.py:cosine_schedule</code>",
     "<code>t&lt;Tw</code>: <code>η·t/Tw</code>；<code>Tw≤t≤Tc</code>: <code>αmin+(αmax−αmin)(1+cos(π(t−Tw)/(Tc−Tw)))/2</code>；<code>t&gt;Tc</code>: <code>αmin</code>。"],
    ["O5", "<code>optimizer.py:clip_gradients</code>",
     "所有梯度视为一个向量求 FP32 全局范数 <code>r</code>；<code>r≤M</code> 时 scale=1，否则 <code>M/(r+1e−6)</code>，原地缩放。"],
], widths=["7%", "33%", "60%"])}

<h3>3.2 正确性验收</h3>
{code('''$ python -m lab_tools.check m3
milestone_tests/test_m3.py .....                  [交叉熵梯度、AdamW 手算、无梯度不衰减、裁剪、日程边界]
tests/test_optimizer.py ..                        [AdamW 与 PyTorch 参照、余弦日程 25 个点]
tests/test_nn_utils.py::test_cross_entropy .      [含 1000 倍大 logits]
tests/test_nn_utils.py::test_gradient_clipping .  [与 clip_grad_norm_ 对照]
============================= 77 passed in 5.24s ==============================''')}
<p><b>大 logits 的交叉熵与梯度：</b>测试把输入放大 1000 倍（部分 logits 达到数百），直接 <code>exp</code> 会溢出。
实现先减去每行最大值，因此 <code>exp(z−m) ∈ (0,1]</code>，结果与 <code>F.cross_entropy</code> 的数值一致（<code>atol=1e-4</code>），
且 <code>torch.autograd.grad</code> 得到的梯度也与参考实现一致——说明稳定性处理没有改变数学定义。</p>
<p><b>AdamW 一步手算：</b>参数 1.0，梯度 2.0，<code>lr=0.1, β=(0.9,0.99), eps=0.01, wd=0.2</code>：</p>
{code('''m₁ = 0.9·0 + 0.1·2 = 0.2
v₁ = 0.99·0 + 0.01·4 = 0.04
α₁ = 0.1·√(1−0.99)/(1−0.9) = 0.1
θ₁ = (1 − 0.1·0.2)·1.0 − 0.1·0.2/(√0.04 + 0.01)
    = 0.98 − 0.02/0.21 = 0.8847619...
运行值：m=0.2, v=0.04, θ=0.8847619  （测试断言一致）''')}

<h3>3.3 toy 实验（CPU）</h3>
<p><code>python -m lab_tools.toy_optimization --out var/m3</code> 在 10×10 二次目标上做四次 SGD，
再用 AdamW 做 100 步一维回归，并记录 warmup+cosine 曲线。</p>
{table(["学习率", "初始 loss", "10 步后 loss", "现象"], sgd_rows, widths=["16%", "18%", "24%", "42%"])}
<p>二次目标的梯度随参数线性增长，所以学习率稍大就会“过冲”：lr=1 时 10 步只从 26.27 降到 21.74，收敛很慢；
lr=10 稳定且明显下降（→3.53）；lr=100 在几步内冲到 0；lr=1000 第一步就放大到 9.5×10³，随后指数发散到 10¹⁸。
这说明“稳定”与“最快”不是同一个点，最佳学习率通常位于稳定性边界附近，更大的学习率会先快后炸。</p>
{figure("m3_sgd.png", "图 3-1　不同学习率的 SGD 损失（对数纵轴）。lr=1000 呈指数发散。", "70%")}
<p>AdamW 的一维回归从 <b>{adamw[0]:.4f}</b> 降到 <b>{adamw[-1]:.5f}</b>（100 步，lr=0.05，100 次更新），
说明一阶/二阶矩、偏差修正和权重衰减的组合方向正确。</p>
{figure("m3_adamw.png", "图 3-2　AdamW 在 toy 回归上的损失曲线。", "62%")}
{figure("m3_schedule.png", "图 3-3　warmup+cosine 学习率曲线（Tw=10，Tc=100，αmax=1e−3，αmin=1e−4）。", "62%")}
<p>日程边界值（测试 <code>test_schedule_zero_warmup_and_boundaries</code>）：
<code>cosine_schedule(0, 1.0, 0.1, 0, 10) = 1.0</code>（无 warmup 时第 0 步直接是峰值）；
<code>(0, Tw=2) = 0</code>；<code>(2, Tw=2) = 1.0</code>；<code>(10) = 0.1</code>；<code>(11) = 0.1</code>（超过 Tc 保持 min_lr）。</p>

<h3>3.4 理解问答</h3>
<div class="box"><div class="box-title">(a) 为什么 backward 前要清零梯度？</div>
<p>PyTorch 的 <code>.grad</code> 默认是<b>累加</b>而不是覆盖：若不清零，第 t 步的梯度会混入前几步的梯度，
等价于“对历史梯度做无衰减求和”，更新方向和幅度都会错。训练框架因此每次更新前调用
<code>optimizer.zero_grad(set_to_none=True)</code>；梯度累积时则故意在多个 microbatch 之间<b>不清零</b>，
在最后一次反传后统一裁剪并 <code>step()</code> 一次。</p></div>

<div class="box"><div class="box-title">(b) 哪些变量是优化器状态？AdamW 为什么有额外内存？</div>
<p>每个参数的状态包括：步数 <code>t</code>、一阶矩 <code>m</code>、二阶矩 <code>v</code>（与参数同形状）；
超参数 <code>lr/betas/eps/weight_decay</code> 保存在 param group 中。SGD 只需参数和梯度，
AdamW 还要为每个参数额外保存 m 与 v 两份同形状张量，所以显存占用约为 SGD 的 2–3 倍
（FP32 下参数 4P、梯度 4P、m 4P、v 4P，合计约 16P 字节）。这就是本作业 8.33M 参数模型
仅优化器状态就要 ≈133 MB 的原因，而 AdamW 的更新本身几乎不增加 FLOPs（远小于矩阵乘）。</p></div>

<div class="box"><div class="box-title">(c) warmup 的作用</div>
<p>训练初期参数随机、AdamW 的二阶矩估计还很不准，若直接用最大学习率，更新幅度会被 <code>1/√v</code> 放大，
容易一步走坏甚至发散。warmup 让学习率从 0 线性升到 αmax，给 m/v 估计留出预热时间；
随后 cosine 衰减让后期步长变小，便于收敛到更平坦的区域。若 <code>Tw=0</code>，实现直接进入 cosine 分支，不会除以 0。</p></div>

<div class="box"><div class="box-title">(d) 梯度裁剪对方向和长度的影响</div>
<p>裁剪把<b>所有参数梯度拼成一个向量</b>求全局 L2 范数 r：若 r ≤ M 则完全不动；若 r &gt; M 则整体乘以
<code>M/(r+1e−6)</code>。乘正标量不改变方向，只把长度压到约 M，因此它保留了各参数之间的相对比例，
不会像“逐参数裁剪”那样扭曲方向。测试中 <code>p.grad=3, q.grad=4</code>，r=5，M=2.5 时缩放 0.5，
得到 1.5 和 2.0（比值仍为 3:4）；M=10 时梯度完全不变。</p></div>

<h3>3.5 显存估算</h3>
<p>若模型有 P 个 FP32 参数，参数、梯度、m、v 各约 4P 字节，合计 <b>≈16P 字节</b>。
本作业模型 P=8,333,568，则约 133 MB；再乘以 batch 的激活与临时结果（注意力 <code>[B,H,T,T]</code>、
SwiGLU 中间 <code>[B,T,F]</code> 等）才是峰值占用。16P 的估算<b>不含</b>激活、autograd 保存的中间张量、
cuDNN/分配器缓存、CUDA context 以及 RoPE 的固定缓存，因此不能当作峰值显存预测；
本机是 CPU，实际用 <code>peak_cuda_bytes = null</code> 记录“无 CUDA 统计”。</p>
"""
