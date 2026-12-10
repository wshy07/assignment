"""报告第 2 节：M2 Transformer 模型。"""

from build_report import code, figure, table

D, L, F, V, T = 256, 4, 704, 10000, 256
PARAMS = 2 * V * D + L * (4 * D * D + 3 * D * F + 2 * D) + D
QKV = 6 * T * D * D
SCORES = 2 * T * T * D
WEIGHTED = 2 * T * T * D
OUT = 2 * T * D * D
FFN = 6 * T * D * F
HEAD = 2 * T * D * V
PER_LAYER = QKV + SCORES + WEIGHTED + OUT + FFN
TOTAL = L * PER_LAYER + HEAD


def section(ctx):
    return f"""
<h2>2&nbsp;&nbsp;M2 token 变成预测：Transformer 语言模型</h2>
<p>输入是 <code>[B, T]</code> 的整数 token ID，输出是 <code>[B, T, V]</code> 的下一 token logits。本阶段实现
T1–T11，并确保因果性、位置性质与梯度正确。</p>

<h3>2.1 实现位置</h3>
{table(["TODO", "文件:函数", "实现要点"], [
    ["T1", "<code>transformer_lab_code/layers.py:Linear</code>",
     "权重 <code>[Dout, Din]</code> 截断正态初始化（σ=√(2/(Din+Dout))，截断 ±3σ）；<code>forward: x @ W.T</code>，无 bias。"],
    ["T2", "<code>layers.py:Embedding</code>",
     "N(0,1) 截断到 [-3,3]；<code>forward</code> 用整数索引取行，<code>[...,] → [..., D]</code>。"],
    ["T3", "<code>layers.py:RMSNorm</code>",
     "fp32 计算 <code>γ·x / sqrt(mean(x²)+ε)</code>（最后一维求均值），最后恢复原 dtype；不减均值。"],
    ["T4/T5", "<code>layers.py:silu / SwiGLU</code>",
     "<code>silu(x)=x·sigmoid(x)</code>；<code>w2(silu(w1(x)) * w3(x))</code>，三个投影均无 bias。"],
    ["T6", "<code>layers.py:softmax</code>",
     "减去沿指定 dim 的最大值后取 exp 再归一化，允许 -inf 项，不调用 <code>torch.softmax</code>。"],
    ["T7", "<code>attention.py:scaled_dot_product_attention</code>",
     "<code>softmax(QKᵀ/√Dk + mask) V</code>；沿 key 维 softmax，True 表示允许关注。"],
    ["T8", "<code>attention.py:RotaryPositionalEmbedding.forward</code>",
     "对每对相邻坐标做旋转：<code>a'=a·cos−b·sin</code>，<code>b'=a·sin+b·cos</code>。"],
    ["T9", "<code>attention.py:causal_mask</code>", "<code>M[i,j] = j ≤ i</code> 的 bool 下三角矩阵。"],
    ["T10", "<code>model.py:TransformerBlock.forward</code>",
     "<code>y = x + Attn(RMSNorm(x))</code>；<code>z = y + FFN(RMSNorm(y))</code>。"],
    ["T11", "<code>model.py:TransformerLM.forward</code>",
     "embedding → L 个 block（传入位置）→ final norm → <code>lm_head</code>，返回未归一化 logits。"],
], widths=["7%", "38%", "55%"])}

<h3>2.2 正确性验收</h3>
{code('''$ python -m lab_tools.check m2
milestone_tests/test_m2.py ....                    [因果性/梯度、mask 方向、RoPE 不变量、softmax 轴]
milestone_tests/test_pdf_m2.py .                   [PDF 构造接口直接调用]
tests/test_model.py ..............                 [14 项参考数值快照]
tests/test_nn_utils.py::test_softmax_matches_pytorch .
============================= 68 passed in 8.77s ==============================''')}
<p>关键不变量：(1) 把位置 ≥5 的输入改成别的 token，前 5 个位置的输出不变，且 <code>model(ids[:, :5])</code> 与完整序列前 5 个位置一致；
(2) 所有参数都有有限梯度；(3) RoPE 在位置 0 是恒等变换且保持范数；(4) 注意力在 <code>q=k=0</code> 时退化为对可见 value 的均匀平均，
与手算 <code>[[1,2],[2,3],[4,6]]</code> 完全一致。</p>

<h3>2.3 张量形状</h3>
<p>记 B=batch，T=序列长度，D=d_model，H=头数，Dh=D/H，F=d_ff，V=词表大小。</p>
{table(["环节", "输入形状", "输出形状", "哪个维度的含义发生变化"], [
    ["Embedding", "<code>[B,T]</code> (int64)", "<code>[B,T,D]</code>", "新增最后一维：每个 ID 变成一个 D 维向量"],
    ["Q/K/V 投影与拆头", "<code>[B,T,D]</code>", "<code>[B,H,T,Dh]</code>", "把 D 拆成 H×Dh，并把 head 维提前；T 不变"],
    ["attention 分数与 softmax", "Q <code>[B,H,T,Dh]</code>，Kᵀ <code>[B,H,Dh,T]</code>", "<code>[B,H,T,T]</code>", "新增 query×key 的二维相关性"],
    ["对 V 加权", "<code>[B,H,T,T]</code> @ <code>[B,H,T,Dh]</code>", "<code>[B,H,T,Dh]</code>", "key 维被消去，回到每个 query 的 Dh 维向量"],
    ["合头与输出投影", "<code>[B,H,T,Dh]</code>", "<code>[B,T,D]</code>", "H×Dh 重新合并为 D"],
    ["FFN (SwiGLU)", "<code>[B,T,D]</code>", "<code>[B,T,D]</code>", "中间临时升到 F，出口回到 D"],
    ["LM head", "<code>[B,T,D]</code>", "<code>[B,T,V]</code>", "把隐状态投影成每个位置的词表分数"],
], widths=["20%", "26%", "22%", "32%"])}

<h3>2.4 理解问答</h3>
<div class="box"><div class="box-title">(a) <code>nn.Parameter</code>、buffer、<code>ModuleList</code> 各有什么作用？</div>
<p><b>Parameter</b> 是可学习张量：会出现在 <code>model.parameters()</code> 中，被优化器更新，也会写进 <code>state_dict</code>（权重、γ）。
<b>buffer</b> 是随模块移动但不训练的张量：本项目的 RoPE <code>cos/sin</code> 用 <code>register_buffer(..., persistent=False)</code> 注册，
<code>.to(device)</code> 会一起搬走，但它不是参数、不进优化器；<code>persistent=False</code> 让它不出现在权重快照中，因为它可以由 θ 与位置重建。
<b>ModuleList</b> 负责把 L 个 block 注册为子模块，使参数能被递归发现、<code>state_dict()</code> 有正确前缀、<code>.to()</code>/<code>.train()</code> 能递归作用。</p></div>

<div class="box"><div class="box-title">(b) 因果 mask 为什么包含对角线？softmax 为什么沿 key 维？</div>
<p>第 i 个位置的输入 <code>x_i</code> 预测的是第 i+1 个 token，因此第 i 行必须能看到位置 i 自身（否则连当前词都不完整）。mask 定义为
<code>j ≤ i</code>，含对角线；同时它不能看到 <code>j &gt; i</code>，所以不会泄漏目标 <code>x_{{i+1}}</code>。
softmax 沿 key 维（最后一维，长度 K）做，是为了让每个 query 对所有可见 key 的注意力权重归一化成一个概率分布，
再用它对 value 加权求和；如果沿 query 维归一化，每个 key 的权重和才是 1，含义就变成“每个 key 被多少 query 关注”，不再是注意力。</p></div>

<div class="box"><div class="box-title">(c) pre-norm 残差的两步数据流；模型为什么返回 logits？</div>
<p><code>y = x + Attention(RMSNorm₁(x))</code>：先归一化再进注意力，输出加回未归一化的残差流；
<code>z = y + FFN(RMSNorm₂(y))</code>：第二段用第一段的结果 y，同样先归一化再进 FFN。归一化只发生在子层输入上，
残差主干保持恒等通路，梯度可以直接回传，深层训练更稳定。
模型返回 logits（未归一化分数）而不是概率，是因为训练端的交叉熵需要做数值稳定的 log-sum-exp，
采样端还要先除以 temperature、再做 top-p，若模型内部先 softmax 会丢失数值精度并让 temperature 语义变复杂。</p></div>

<div class="box"><div class="box-title">(d) 因果性与梯度检查</div>
<p>测试 <code>test_causality_and_gradients</code> 复制输入并把位置 ≥5 的 token 全部替换，比较两次前向：前 5 个位置
<code>atol=1e-6</code> 内一致；同时验证截断输入 <code>model(ids[:, :5])</code> 与完整输入前 5 位一致。
随后对输出平方均值反传，逐参数检查 <code>grad is not None</code> 且 <code>isfinite</code>——这能发现“某个参数没参与计算”
（例如残差写错、位置没传进 block）或除零/溢出。</p></div>

<h3>2.5 参数量与 FLOPs</h3>
<p>参数公式（不共享输入/输出 embedding）：</p>
{code('''参数量 = 2VD + L(4D² + 3DF + 2D) + D
       = 2·10000·256 + 4·(4·256² + 3·256·704 + 2·256) + 256
       = 5,120,000 + 4·803,328 + 256 = ''' + f"{PARAMS:,}")}
{table(["分量", "每个 block", f"L={L} 合计", "说明"], [
    ["Q/K/V/O 四个投影", f"4D² = {4*D*D:,}", f"{L*4*D*D:,}", "每个 D×D 矩阵，无 bias"],
    ["SwiGLU 三个矩阵", f"3DF = {3*D*F:,}", f"{L*3*D*F:,}", "w1,w3: D→F；w2: F→D"],
    ["两个 RMSNorm", f"2D = {2*D:,}", f"{L*2*D:,}", "γ 初值全 1"],
    ["其余", f"—", f"{2*V*D + D:,}", "token embedding + lm_head + final norm"],
    ["<b>合计</b>", "", f"<b>{PARAMS:,}</b>", "约 8.33M"],
], widths=["22%", "20%", "22%", "36%"])}
<p>一次前向、单条长度 T=256 的序列，逐项矩阵乘 FLOPs（<code>2mnp</code> 规则）：</p>
{table(["计算（每 block 内）", "矩阵形状", "FLOPs", "占整模型前向"], [
    ["QKV 投影", "3 × [T,D]@[D,D]", f"{QKV:,}", f"{QKV/TOTAL*100:.1f}%"],
    ["注意力分数 QKᵀ", "[H,T,Dh]@[H,Dh,T]", f"{SCORES:,}", f"{SCORES/TOTAL*100:.1f}%"],
    ["对 V 加权", "[H,T,T]@[H,T,Dh]", f"{WEIGHTED:,}", f"{WEIGHTED/TOTAL*100:.1f}%"],
    ["输出投影 O", "[T,D]@[D,D]", f"{OUT:,}", f"{OUT/TOTAL*100:.1f}%"],
    ["FFN（3 个矩阵）", "3 × [T,D]@[D,F]", f"{FFN:,}", f"{FFN/TOTAL*100:.1f}%"],
    ["<b>每 block 小计</b>", "", f"<b>{PER_LAYER:,}</b>", f"{PER_LAYER/TOTAL*100:.1f}%"],
    ["LM head", "[T,D]@[D,V]", f"{HEAD:,}", f"{HEAD/TOTAL*100:.1f}%"],
    ["<b>整模型前向</b>", "", f"<b>{TOTAL:,}</b>", "≈3.22 GFLOP/序列"],
    ["训练一步（前向+反向）", "≈3× 前向", f"≈{3*TOTAL:,}", "≈9.67 GFLOP/序列"],
], widths=["26%", "24%", "24%", "14%"])}
<p><b>T 变长时变化最大的是注意力分数与对 V 加权</b>：这两项是 <code>4TD</code>（每个 block），随 T <b>二次</b>增长；
其余线性项（QKV、O、FFN、LM head）随 T 一次增长。T 从 256 增到 1024 时，二次项增长 16 倍（≈33.6M→537M），
而线性项只增长 4 倍。因此长上下文下注意力会逐渐成为主导；本作业 T=256 时 FFN 与 LM head 仍是最大头，
因为词表 V=10000 的 LM head 是 <code>2TDV</code>，且 SwiGLU 有 3 个矩阵。</p>
<p class="small">注：以上只统计矩阵乘主项，忽略 RMSNorm、softmax、逐元素乘加与 embedding 查表；
反向传播按约 2 倍前向计，实际还会受内存带宽与 kernel 效率影响。</p>
"""
