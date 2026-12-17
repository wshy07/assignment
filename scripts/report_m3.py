"""第 4 节：损失与优化器（学生报告口吻）。"""

from build_report import code, figure, table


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
            shown = "non-finite"
        elif last is not None and last > first:
            verdict = "发散（loss 变大）"
            shown = f"{last:.3e}"
        elif last is not None and last < 1e-6:
            verdict = "很快到 0"
            shown = f"{last:.3e}"
        else:
            verdict = "稳定下降"
            shown = f"{last:.3f}"
        sgd_rows.append([f"lr={lr}", f"{first:.3f}" if first is not None else "—", shown, verdict])
    return f"""
<h2>4&nbsp;&nbsp;损失、优化器和日程</h2>
<p>这一阶段是把 logits 变成 loss，再用 autograd 求梯度、用自己写的 AdamW 更新参数。我写了 O1 交叉熵、
O2/O3 AdamW 的更新、O4 warmup+cosine 日程、O5 全局梯度裁剪，一共 5 个计算。</p>

<h3>4.1 代码位置</h3>
{table(["TODO", "文件 / 函数", "做法"], [
    ["O1", "<code>losses.py:cross_entropy</code>",
     "把 logits 和 targets 摊平成 [N,V] 和 [N]；每行减最大值 m，算 <code>log(Σexp(z−m)) − (z_y−m)</code>，最后对 N 个样本求平均。"],
    ["O2", "<code>optimizer.py:AdamW.step</code>",
     "<code>m = β₁m + (1−β₁)g</code>，<code>v = β₂v + (1−β₂)g²</code>。"],
    ["O3", "<code>optimizer.py:AdamW.step</code>",
     "<code>α = η√(1−β₂^t)/(1−β₁^t)</code>，<code>θ = (1−ηλ)θ − α m/(√v+ε)</code>。"],
    ["O4", "<code>optimizer.py:cosine_schedule</code>",
     "warmup 阶段线性；之后用余弦从 max_lr 降到 min_lr；超过 total_steps 就返回 min_lr。"],
    ["O5", "<code>optimizer.py:clip_gradients</code>",
     "把所有梯度看成一个向量，用 FP32 求 L2 范数；超过 max_norm 就整体缩放。"],
], widths=["7%", "30%", "63%"])}

<h3>4.2 测试</h3>
{code('''$ python -m lab_tools.check m3
milestone_tests/test_m3.py .....             [交叉熵梯度、AdamW 手算、裁剪、日程边界]
tests/test_optimizer.py ..                   [AdamW 与 PyTorch 对照、25 个日程点]
tests/test_nn_utils.py::test_cross_entropy .
============================= 77 passed in 5.24s ==============================''')}
<p>交叉熵测试里有把 logits 放大 1000 倍的情况，直接 exp 会溢出；减掉每行最大值之后就和
<code>F.cross_entropy</code> 对上了，梯度也一样。</p>

<h3>4.3 数值检查</h3>
<p>AdamW 我拿一个小例子手算了一遍：参数 1.0、梯度 2.0、<code>lr=0.1</code>、<code>β=(0.9,0.99)</code>、
<code>eps=0.01</code>、<code>wd=0.2</code>：</p>
{code('''m₁ = 0.9·0 + 0.1·2 = 0.2
v₁ = 0.99·0 + 0.01·4 = 0.04
α₁ = 0.1·√(1−0.99)/(1−0.9) = 0.1
θ₁ = (1 − 0.1·0.2)·1.0 − 0.1·0.2 / (√0.04 + 0.01)
    = 0.98 − 0.02/0.21 = 0.8847619...
运行值：m=0.2, v=0.04, θ=0.8847619''')}

<h3>4.4 toy 实验</h3>
<p>课程给了 <code>toy_optimization</code>，我在一个 10×10 的二次目标上跑了四个学习率的 SGD，又用 AdamW
做了 100 步一维回归：</p>
{table(["学习率", "初始 loss", "10 步后", "现象"], sgd_rows, widths=["14%", "18%", "26%", "42%"])}
<p>二次目标的梯度随参数线性增长，所以学习率一大就会冲过头。lr=1 十步只从 26.27 降到 21.74；lr=10 稳定下降；
lr=100 几步就到 0；lr=1000 第一步就变成 9.5×10³，之后一路发散到 10¹⁸。稳定和最快不是一个点，
最佳学习率通常就在稳定性的边缘。</p>
{figure("m3_sgd.png", "图 4-1　不同学习率的 SGD 损失（对数纵轴）。", "68%")}
<p>AdamW 的一维回归从 <b>{adamw[0]:.4f}</b> 降到 <b>{adamw[-1]:.5f}</b>（100 步，lr=0.05），说明更新方向和
偏差修正是对的。</p>
{figure("m3_adamw.png", "图 4-2　AdamW 的 toy 回归损失。", "60%")}
{figure("m3_schedule.png", "图 4-3　warmup+cosine 学习率（Tw=10, Tc=100）。", "60%")}
<p>日程的边界我也检查了：<code>cosine_schedule(0, 1.0, 0.1, 0, 10) = 1.0</code>（没有 warmup 时第 0 步就是峰值）；
<code>(0, Tw=2) = 0</code>；<code>(2, Tw=2) = 1.0</code>；<code>(10) = 0.1</code>；<code>(11) = 0.1</code>（超过 Tc 保持 min_lr）。</p>

<h3>4.5 问题回答</h3>
<h4>为什么 backward 之前要清零梯度？</h4>
<p>PyTorch 的 <code>.grad</code> 默认是累加的。不清零的话，第 t 步的梯度会混进前面几步的梯度，等于对历史梯度做无衰减求和。
所以每次更新前要 <code>optimizer.zero_grad()</code>；梯度累积的时候是故意不清零，等所有 microbatch 反传完再统一裁剪和 step。</p>

<h4>哪些是优化器状态？AdamW 为什么更占显存？</h4>
<p>每个参数的状态有步数 t、一阶矩 m、二阶矩 v（m、v 和参数同形状），超参数 lr/betas/eps/weight_decay 在 param group 里。
SGD 只要参数和梯度，AdamW 还要给每个参数存 m 和 v，所以 FP32 下参数 4P、梯度 4P、m 4P、v 4P，一共约 16P 字节。
我这个 8.33M 参数模型光这些就约 133 MB。</p>

<h4>warmup 有什么用？</h4>
<p>刚开始训练时参数是随机的，AdamW 的二阶矩估计还很不准，直接用最大学习率的话更新幅度会被 <code>1/√v</code> 放大，
容易一步走坏。warmup 让学习率从 0 慢慢升到 max_lr，给 m、v 一点预热时间。如果 warmup_steps=0，
我的实现会直接走 cosine 分支，不会除以 0。</p>

<h4>梯度裁剪对方向和长度的影响</h4>
<p>把所有参数的梯度拼成一个向量求范数 r：r 不超过 max_norm 就不动，超过了就整体乘 <code>max_norm/(r+1e-6)</code>。
乘正数不改变方向，只把长度压到 max_norm 附近。测试里 p.grad=3、q.grad=4，r=5、max_norm=2.5 时缩放 0.5，
得到 1.5 和 2.0，比值还是 3:4；max_norm=10 时梯度完全不变。</p>

<h3>4.6 显存估算</h3>
<p>P 个 FP32 参数，参数、梯度、m、v 各 4P 字节，合计约 <b>16P</b>，我这个模型约 133 MB。这个数不包括激活、
autograd 保存的中间张量、CUDA context 等，所以不能直接当峰值显存。本机没有 CUDA，
所以 <code>peak_cuda_bytes</code> 记的是 null。</p>
"""
