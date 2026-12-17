"""第 3 节：Transformer 模型（学生报告口吻）。"""

from build_report import code, table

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
<h2>3&nbsp;&nbsp;Transformer 模型</h2>
<p>这一阶段要把 token ID 变成每个位置的预测。我照 PDF 的接口实现了线性层、embedding、RMSNorm、SwiGLU、
softmax、注意力、RoPE、因果 mask，以及完整的 block 和语言模型。构造函数（参数注册、初始化、多头变形）
是课程框架里给好的，我只填了 forward 里的计算和几个初始化。</p>

<h3>3.1 代码位置</h3>
{table(["TODO", "文件 / 函数", "我写的部分"], [
    ["T1", "<code>layers.py:Linear</code>",
     "权重初始化：标准差 √(2/(Din+Dout)) 的截断正态，截断 ±3σ；forward 是 <code>x @ W.T</code>，没有 bias。"],
    ["T2", "<code>layers.py:Embedding</code>", "N(0,1) 截断到 [-3,3]；forward 用整数索引取行。"],
    ["T3", "<code>layers.py:RMSNorm</code>", "转 fp32 算 <code>γx/sqrt(mean(x²)+ε)</code>，最后转回原 dtype。"],
    ["T4/T5", "<code>layers.py:silu / SwiGLU</code>", "<code>x·sigmoid(x)</code>；<code>w2(silu(w1(x))*w3(x))</code>。"],
    ["T6", "<code>layers.py:softmax</code>", "先减每行最大值再 exp，最后归一化。"],
    ["T7", "<code>attention.py:scaled_dot_product_attention</code>", "<code>softmax(QKᵀ/√Dk) V</code>，softmax 沿 key 维。"],
    ["T8", "<code>attention.py:RotaryPositionalEmbedding</code>", "对相邻的 (a,b) 做旋转：<code>a'=a·cos−b·sin</code>，<code>b'=a·sin+b·cos</code>。"],
    ["T9", "<code>attention.py:causal_mask</code>", "<code>j ≤ i</code> 的下三角 bool 矩阵。"],
    ["T10", "<code>model.py:TransformerBlock</code>", "<code>y = x + Attn(RMSNorm(x))</code>；<code>z = y + FFN(RMSNorm(y))</code>。"],
    ["T11", "<code>model.py:TransformerLM</code>", "embedding → L 个 block → final norm → lm_head。"],
], widths=["7%", "36%", "57%"])}

<h3>3.2 测试</h3>
{code('''$ python -m lab_tools.check m2
milestone_tests/test_m2.py ....             [因果性、mask、RoPE、softmax]
tests/test_model.py ..............           [原作业的 14 个数值快照]
tests/test_nn_utils.py::test_softmax_matches_pytorch .
============================= 68 passed in 8.77s ==============================''')}
<p>我自己印象比较深的是因果性测试：把位置 5 之后的输入改掉，前 5 个位置的输出应该不变；
把输入截断到前 5 个位置，输出也应该一样。还有所有参数都要有有限的梯度，这个能检查出某个参数是不是没接进计算图。</p>

<h3>3.3 形状</h3>
<p>记 B=batch，T=序列长度，D=d_model，H=头数，Dh=D/H，F=d_ff，V=词表大小。</p>
{table(["环节", "输入", "输出", "哪个维度变了"], [
    ["Embedding", "<code>[B,T]</code>", "<code>[B,T,D]</code>", "多了一维：每个 ID 变成 D 维向量"],
    ["Q/K/V 投影 + 拆头", "<code>[B,T,D]</code>", "<code>[B,H,T,Dh]</code>", "D 拆成 H×Dh，head 提前"],
    ["注意力分数", "Q <code>[B,H,T,Dh]</code>，Kᵀ <code>[B,H,Dh,T]</code>", "<code>[B,H,T,T]</code>", "多了 query×key 这一维"],
    ["对 V 加权", "<code>[B,H,T,T]</code> @ <code>[B,H,T,Dh]</code>", "<code>[B,H,T,Dh]</code>", "key 维被消掉"],
    ["合头 + 输出投影", "<code>[B,H,T,Dh]</code>", "<code>[B,T,D]</code>", "H×Dh 合回 D"],
    ["FFN", "<code>[B,T,D]</code>", "<code>[B,T,D]</code>", "中间升到 F 再降回来"],
    ["LM head", "<code>[B,T,D]</code>", "<code>[B,T,V]</code>", "每个位置对词表打分"],
], widths=["18%", "28%", "20%", "34%"])}

<h3>3.4 几个理解问题</h3>
<h4>Parameter、buffer、ModuleList 是干什么的？</h4>
<p>Parameter 是要训练的张量，会出现在 <code>parameters()</code> 里，也会进 optimizer 和 <code>state_dict</code>。
buffer 不训练，但是跟着模块走：RoPE 的 <code>cos/sin</code> 就是用 <code>register_buffer(..., persistent=False)</code>
注册的，它会跟着 <code>.to(device)</code> 移动，但不会被优化器更新，也不存进权重快照。ModuleList 是把 L 个
block 注册成子模块，这样参数能递归找到，<code>state_dict</code> 的前缀也才对。</p>

<h4>因果 mask 为什么包含对角线？softmax 为什么沿 key 维？</h4>
<p>第 i 个位置的输入预测的是第 i+1 个 token，所以第 i 行必须能看到自己，mask 是 <code>j ≤ i</code>。
看不到 <code>j &gt; i</code> 的位置，所以不会泄漏目标。softmax 沿 key 维做，是为了让每个 query 对所有可见 key
的权重加起来是 1，然后用这些权重对 value 加权求和。</p>

<h4>pre-norm 的两步残差；为什么返回 logits？</h4>
<p>第一段 <code>y = x + Attn(RMSNorm₁(x))</code>，第二段 <code>z = y + FFN(RMSNorm₂(y))</code>，第二段用的是
第一段的结果。归一化只在子层输入上做，主干的恒等通路保留着，梯度可以直接回传。最后返回 logits 而不是概率，
因为交叉熵需要自己做数值稳定的 log-sum-exp，采样时还要先除以 temperature 再做 top-p，模型里先做 softmax 反而不方便。</p>

<h4>因果性检查结果</h4>
<p>修改未来输入后，前 5 个位置在 <code>atol=1e-6</code> 内不变；<code>model(ids[:, :5])</code> 也和完整输入的前 5 位一致。
反传后所有参数的梯度都不是 None，也没有 NaN/Inf。</p>

<h3>3.5 参数量和 FLOPs</h3>
<p>按不共享 embedding 的公式：</p>
{code('''参数量 = 2VD + L(4D² + 3DF + 2D) + D
       = 2·10000·256 + 4·(4·256² + 3·256·704 + 2·256) + 256
       = 5,120,000 + 4·803,328 + 256 = 8,333,568''')}
{table(["分量", "每个 block", f"L={L} 合计", "说明"], [
    ["Q/K/V/O 四个投影", f"4D² = {4*D*D:,}", f"{L*4*D*D:,}", "四个 D×D 矩阵"],
    ["SwiGLU 三个矩阵", f"3DF = {3*D*F:,}", f"{L*3*D*F:,}", "w1,w3 是 D→F，w2 是 F→D"],
    ["两个 RMSNorm", f"2D = {2*D:,}", f"{L*2*D:,}", "γ 初始为 1"],
    ["其余", "—", f"{2*V*D + D:,}", "token embedding + lm_head + final norm"],
    ["<b>合计</b>", "", f"<b>{PARAMS:,}</b>", "约 8.33M"],
], widths=["22%", "20%", "22%", "36%"])}
<p>用 <code>2mnp</code> 算矩阵乘 FLOPs，一条 T=256 的序列前向如下：</p>
{table(["计算（每 block 内）", "形状", "FLOPs", "占整模型前向"], [
    ["QKV 投影", "3 × [T,D]@[D,D]", f"{QKV:,}", f"{QKV/TOTAL*100:.1f}%"],
    ["QKᵀ", "[H,T,Dh]@[H,Dh,T]", f"{SCORES:,}", f"{SCORES/TOTAL*100:.1f}%"],
    ["对 V 加权", "[H,T,T]@[H,T,Dh]", f"{WEIGHTED:,}", f"{WEIGHTED/TOTAL*100:.1f}%"],
    ["输出投影", "[T,D]@[D,D]", f"{OUT:,}", f"{OUT/TOTAL*100:.1f}%"],
    ["FFN（3 个矩阵）", "3 × [T,D]@[D,F]", f"{FFN:,}", f"{FFN/TOTAL*100:.1f}%"],
    ["<b>每 block 小计</b>", "", f"<b>{PER_LAYER:,}</b>", f"{PER_LAYER/TOTAL*100:.1f}%"],
    ["LM head", "[T,D]@[D,V]", f"{HEAD:,}", f"{HEAD/TOTAL*100:.1f}%"],
    ["<b>整模型前向</b>", "", f"<b>{TOTAL:,}</b>", "≈3.22 GFLOP/序列"],
    ["训练一步（约 3 倍前向）", "", f"≈{3*TOTAL:,}", "≈9.67 GFLOP/序列"],
], widths=["26%", "24%", "24%", "16%"])}
<p>随 T 增长最快的是 QKᵀ 和对 V 加权这两项，它们每个 block 是 <code>4TD</code>，按 T 的平方涨；其余几项是线性的。
T 从 256 到 1024 时，这两项涨 16 倍（约 33.6M→537M），线性项只涨 4 倍。不过在 T=256、V=10000 这个配置里，
LM head 和 FFN 还是最大的两项。</p>
<p class="small">这里只算了矩阵乘，没算 RMSNorm、softmax、逐元素计算和 embedding 查表。</p>
"""
