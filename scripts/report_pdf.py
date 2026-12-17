"""第 7 节：原 PDF 书面题（学生报告口吻）。"""

from build_report import code, table

VXL, DXL, LXL, FXL, TXL = 50257, 1600, 48, 6400, 1024
PARAMS_XL = 2 * VXL * DXL + LXL * (4 * DXL * DXL + 3 * DXL * FXL + 2 * DXL) + DXL
MEM_XL_GB = 16 * PARAMS_XL / 1e9
TOKENS_PER_STEP = 1024 * TXL
FLOPS_PER_STEP = 6 * PARAMS_XL * TOKENS_PER_STEP
H100_PEAK = 989e12
MFU = 0.5
SECONDS_PER_STEP = FLOPS_PER_STEP / (H100_PEAK * MFU)
DAYS = SECONDS_PER_STEP * 400_000 / 86400
TOTAL_TOKENS = 400_000 * TOKENS_PER_STEP
THROUGHPUT = 89_129_048 / 240.0
PILE_SECONDS = 825e9 / THROUGHPUT


def section(ctx):
    m1 = ctx.get("m1", {}).get("corpus", {})
    return f"""
<h2>7&nbsp;&nbsp;原 PDF 的书面题</h2>
<p>这一节按 PDF 里的题号回答概念题和估算题。课程改编版把完整语料的大规模训练算作选做，我的机器又只有 CPU，
所以有些题我按公式算，有些用自己实测的数字做代理，算不出来的地方我会直接说。</p>

<h3>7.1 Unicode（unicode1、unicode2）</h3>
<p><b>unicode1 (a)</b> <code>chr(0)</code> 是码点 U+0000，也就是空字符 NUL，写成 <code>'\\x00'</code>。</p>
<p><b>(b)</b> <code>repr(chr(0))</code> 显示为 <code>'\\x00'</code>，而 <code>print(chr(0))</code> 在终端上什么都不显示。</p>
<p><b>(c)</b> 它可以放在 Python 字符串里，但很多 C 字符串/文件系统接口遇到 NUL 会截断或报错，
写进文件后普通编辑器也会显示奇怪或者截断。字节级分词器虽然能表示任意字节，但不代表下游系统能安全处理。</p>
<p><b>unicode2 (a)</b> UTF-8 是变长的（ASCII 1 字节、常用汉字 3 字节、emoji 4 字节），和 ASCII 兼容，
没有大小端问题；UTF-16 有代理对和字节序的问题，UTF-32 每个字符固定 4 字节，对英文很浪费。
BPE 的初始词表是 256 个字节，UTF-8 正好让“字节”和“文本”对应得最自然。</p>
<p><b>(b)</b> 反例是 <code>"你".encode("utf-8") = b'\\xe4\\xbd\\xa0'</code>，逐字节解码会变成 <code>'���'</code>，
因为一个中文字符占多个字节，必须把字节拼完整再解码；C2 就是先拼 bytes 再 decode。</p>
<p><b>(c)</b> 例如 <code>b'\\xff\\xff'</code>，<code>\\xff</code> 不是合法的 UTF-8 起始字节，解不出来；
<code>b'\\xc0\\x80'</code> 这种过长编码也是非法的。</p>

<h3>7.2 分词器实验（tokenizer_experiments）</h3>
<p><b>(a) 压缩率。</b>我训练的是 TinyStories 前 100 MB 上的 10K 词表：训练集 {m1.get('train_bytes', 0):,} 字节 /
{m1.get('train_tokens', 0):,} token = <b>{(m1.get('compression', {}) or {}).get('train bytes/token', 0):.3f}</b> 字节/token；
验证集 <b>{(m1.get('compression', {}) or {}).get('valid bytes/token', 0):.3f}</b> 字节/token。
原题还要求 OWT 的 32K 词表，这个我没有训练，所以不给数字。</p>
<p><b>(b) 换成别的语料会怎样。</b>我用同一个 10K 词表编码了两个不在训练集里的文本：</p>
{table(["文本", "字节数", "token 数", "字节/token", "相对 TinyStories"], [
    ["<code>tests/fixtures/corpus.en</code>（产品/工程说明）", "133,027", "45,555", "2.92", "低约 29%"],
    ["<code>tests/fixtures/german.txt</code>（德语）", "594", "280", "2.12", "低约 49%"],
], widths=["42%", "14%", "14%", "15%", "15%"])}
<p>压缩率掉得很明显。TinyStories 的词表里多是简单的英文词和儿童故事搭配，碰到专业词、少见词或者德语变音符号，
就只能退回字节或短子词，token 数就上去了。我想真正的 OWT 会更明显，因为网页里还有代码、URL、数字和多语言。</p>
<p><b>(c) 吞吐和 Pile 的估算。</b>我用 <code>lab_tools.prepare</code> 编码 89,129,048 字节花了约 240 s（单进程），
吞吐约 <b>{THROUGHPUT/1000:.0f} KB/s</b>。按这个速度，825 GB 的 Pile 要：</p>
{code(f'825e9 / {THROUGHPUT:,.0f} ≈ {PILE_SECONDS:,.0f} s ≈ {PILE_SECONDS/86400:.1f} 天（单进程）')}
<p>如果开 64 个进程，理论上大概 {PILE_SECONDS/86400/64:.1f} 天，实际还要受磁盘 IO 和进程开销限制。</p>
<p><b>(d) 为什么用 uint16。</b>10K 和 32K 的词表都远小于 65,536，token ID 用 16 位就够了，每个 token 只占 2 字节，
比 int32 省一半内存和带宽，memmap 读得也快。代价是词表不能超过 65,536（超过就得换 uint32）。</p>

<h3>7.3 示例里 D 和 A 的形状</h3>
<p>在 <code>Y = D @ A.T</code> 里，<code>D</code> 是 <code>(..., d_in)</code>（前面可以有任意批次维），
<code>A</code> 是 <code>(d_out, d_in)</code>，<code>A.T</code> 是 <code>(d_in, d_out)</code>，结果是 <code>(..., d_out)</code>。</p>
<p>我觉得比较“意外”的行为有：如果 <code>A</code> 前面还有维度，<code>A.T</code> 只交换最后两维，广播会让结果形状很难一眼看出来；
如果有人把 <code>A</code> 写成 <code>(d_in, d_out)</code> 还写 <code>@ A.T</code>，维度凑巧相等时不会报错，但算的是错的；
还有 <code>D</code> 是一维时输出也是一维，看不出批次的意思。einsum 会把形状写出来，错的时候更容易发现。</p>

<h3>7.4 资源估算</h3>
<p>按题目的 GPT-2 XL 规模（V=50,257，D=1,600，L=48，F=6,400，T=1,024，SwiGLU、不共享 embedding）：</p>
{code(f'''参数量 = 2VD + L(4D² + 3DF + 2D) + D
       = {2*VXL*DXL:,} + 48·({4*DXL*DXL:,} + {3*DXL*FXL:,} + {2*DXL:,}) + {DXL:,}
       ≈ {PARAMS_XL/1e9:.3f} B''')}
{table(["项目", "计算", "结果"], [
    ["参数/梯度/m/v（FP32）", "16P 字节", f"≈ {MEM_XL_GB:.1f} GB"],
    ["每步 token 数", "batch 1024 × context 1024", f"{TOKENS_PER_STEP:,}"],
    ["每步 FLOPs", "≈ 6·P·tokens", f"≈ {FLOPS_PER_STEP/1e15:.2f} PFLOPs"],
    ["H100 BF16 @50% MFU", "989 TFLOPS × 0.5", f"{H100_PEAK*MFU/1e12:.0f} TFLOPS"],
    ["每步时间", "FLOPs / 有效算力", f"≈ {SECONDS_PER_STEP:.1f} s"],
    ["400K 步", "× 400,000", f"≈ {DAYS:.0f} 天"],
    ["400K 步总 token", "400000 × 1024 × 1024", f"≈ {TOTAL_TOKENS/1e9:.0f} B"],
], widths=["28%", "36%", "36%"])}
<p>所以单张 H100 训 GPT-2 XL 400K 步完全不可行。FLOPs 占比的话，我这个 8.33M 参数、T=256 的模型里，
LM head 占前向的 {2*256*256*10000/3223322624*100:.1f}%，FFN 占 {4*6*256*256*704/3223322624*100:.1f}%，
注意力二次项（QKᵀ 和对 V 加权）只占 {4*4*256*256*256/3223322624*100:.1f}%。T 变大时只有二次项按平方涨，
线性项按 T 涨；T 到 1024 时二次项占比会明显上升。</p>

<h3>7.5 SGD 和 AdamW</h3>
<p><b>(a) SGD 学习率。</b>4.4 节的 toy 实验里，lr=1 收敛很慢（26.27→21.74），lr=10 稳定（→3.53），lr=100 很快到 0，
lr=1000 发散到 10¹⁸。太小是步长不够，太大是跨过极小值然后被放大，最优在稳定性边界附近。</p>
<p><b>AdamW 的内存。</b>参数、梯度、m、v 各 4P，共 16P 字节，对 2.13B 参数的 GPT-2 XL 约 {MEM_XL_GB:.1f} GB，
还不含激活和 CUDA context。如果只有 80 GB 显存，扣掉激活之后能放的 batch 会远小于 1024。</p>
<p><b>AdamW 一步的 FLOPs。</b>逐元素运算，每个参数大约 10–15 次浮点运算，一共约 10–15P FLOPs，
和矩阵乘的 <code>6PT</code> 比起来一般不显眼，但它的内存访问多，实际时间更多受带宽限制。</p>

<h3>7.6 其他小问题</h3>
<p><b>数据集太大、放不进内存怎么办？</b>用 <code>np.memmap</code> 或者 <code>np.load(..., mmap_mode='r')</code>
把文件映射到虚拟内存，用到哪一块再读。我的 <code>Dataset</code> 就是用 <code>mmap_mode='r'</code> 打开
<code>train.npy</code> 和 <code>valid.npy</code> 的。</p>
<p><b>温度/top-p 是不是越大越好？</b>不是。温度接近 0 会变成贪心，容易重复；温度太大分布接近均匀，
会冒出不相干的词。top-p 也一样，太小会截断太多，p 接近 1 又会把长尾噪声放进来。我两次生成都用
temperature=1.0、top_p=0.9、seed=42，方便逐字比较。</p>
<p><b>batch size 是不是越大越好？</b>不是。大 batch 让矩阵乘更满、梯度噪声更小，但在同样的 token 预算下更新次数更少，
通常还要调大学习率；太大也可能降低泛化。我这次 CPU 只固定了 8×4 的累积，没有做 batch sweep，所以不敢下结论。</p>
<p><b>为什么 OWT 在同样算力下输出更差？</b>OWT 的文本更杂：主题多、词表大、长程结构弱。同样的模型和 token 预算，
要覆盖的分布更宽，loss 更高，生成也更难像故事。TinyStories 词表小、句子简单、重复多，小模型也能写得很流畅。
两边的 loss 也不能直接比，因为词表不一样。</p>
"""
