"""报告第 6 节：原作业 PDF 书面题回答。"""

from build_report import code, table

# GPT-2 XL 规模（PDF 第 4 章资源题）
VXL, DXL, LXL, FXL, TXL = 50257, 1600, 48, 6400, 1024
PARAMS_XL = 2 * VXL * DXL + LXL * (4 * DXL * DXL + 3 * DXL * FXL + 2 * DXL) + DXL
MEM_XL_GB = 16 * PARAMS_XL / 1e9
TOKENS_PER_STEP = 1024 * TXL
FLOPS_PER_STEP = 6 * PARAMS_XL * TOKENS_PER_STEP
H100_PEAK = 989e12  # BF16 dense
MFU = 0.5
SECONDS_PER_STEP = FLOPS_PER_STEP / (H100_PEAK * MFU)
DAYS = SECONDS_PER_STEP * 400_000 / 86400
TOTAL_TOKENS = 400_000 * TOKENS_PER_STEP

THROUGHPUT = 89_129_048 / 240.0  # M1 prepare: 89.1 MB in 240 s
PILE_SECONDS = 825e9 / THROUGHPUT


def section(ctx):
    m1 = ctx.get("m1", {}).get("corpus", {})
    return f"""
<h2>6&nbsp;&nbsp;原作业 PDF 书面题回答</h2>
<p>本节回答 <code>cs336_assignment1_basics.pdf</code> 中的概念题与资源估算题。课程改编版把大规模实验（完整 TinyStories 10K /
OWT 32K 训练、H100 上的 GPT-2 XL）列为选做，本机为 CPU-only，因此这些题按<b>公式 + 实测代理</b>回答，并明确标注哪些是估算。</p>

<h3>6.1 Unicode（unicode1、unicode2）</h3>
<div class="box"><div class="box-title">unicode1</div>
<p><b>(a)</b> <code>chr(0)</code> 返回码点 U+0000 的字符，即空字符 NUL，写作 <code>'\\x00'</code>。</p>
<p><b>(b)</b> <code>repr(chr(0))</code> 是 <code>'\\x00'</code>（4 个可见字符的转义写法），而 <code>print(chr(0))</code> 直接输出一个不可见的 NUL 字节，
终端上什么都看不见。</p>
<p><b>(c)</b> 它可以出现在 Python 字符串中（<code>"this is a test" + chr(0) + "string"</code> 合法），
但很多下游系统用 C 字符串/文件系统 API 处理文本，遇到 NUL 会被截断或报错；写进文件后，普通文本编辑器也会显示异常或截断。
这提醒我们：字节级分词器可以无损表示任意字节，但“能编码”不等于“下游能安全处理”。</p></div>

<div class="box"><div class="box-title">unicode2</div>
<p><b>(a)</b> UTF-8 是变长编码（ASCII 1 字节、常用汉字 3 字节、emoji 4 字节），与 ASCII 兼容、无字节序问题、无 BOM 依赖，
且覆盖全部 Unicode 码点；UTF-16 需要用代理对表示 BMP 外字符、涉及大小端；UTF-32 每个字符固定 4 字节，
对英文文本浪费 4 倍空间。BPE 的初始词表是 256 个字节，UTF-8 恰好让“字节”与“文本”对应得最自然，所以选 UTF-8。</p>
<p><b>(b)</b> 反例：<code>"你".encode("utf-8") = b'\\xe4\\xbd\\xa0'</code>。逐字节解码时每个字节都不是合法的 UTF-8 起始/完整序列，
会得到 <code>'���'</code>（三个替换字符）而不是 <code>'你'</code>。错误原因是 UTF-8 字符可能跨多个字节，
必须把字节先拼接成完整序列再解码——这正是 C2 实现的做法。</p>
<p><b>(c)</b> 例如 <code>b'\\xff\\xff'</code>：<code>\\xff</code> 在 UTF-8 中不是合法起始字节，任何解码器都会失败/替换。
（<code>b'\\xc0\\x80'</code> 这类过长编码（overlong）同样非法。）</p></div>

<h3>6.2 分词器实验（tokenizer_experiments）</h3>
<div class="box"><div class="box-title">(a) 压缩率（字节/token）</div>
<p>本报告训练的是 TinyStories 前 100 MB 上的 <b>10K 词表</b>：训练集 {m1.get('train_bytes', 0):,} 字节 /
{m1.get('train_tokens', 0):,} token = <b>{(m1.get('compression', {}) or {}).get('train bytes/token', 0):.3f}</b> 字节/token；
验证集 <b>{(m1.get('compression', {}) or {}).get('valid bytes/token', 0):.3f}</b> 字节/token。
原题还要求 OWT 32K 词表，本机未训练 OWT（选做，且需要 32K 词表与更大语料），故不编造该数字。</p></div>
<div class="box"><div class="box-title">(b) 用 TinyStories 分词器处理别的语料</div>
<p>用同一个 10K 词表编码两个域外样本作为代理实验（不是正式的 OWT 子样本）：</p>
{table(["域外文本", "字节数", "token 数", "字节/token", "相对 TinyStories"], [
    ["<code>tests/fixtures/corpus.en</code>（产品/工程说明文本）", "133,027", "45,555", "2.92", "↓29%"],
    ["<code>tests/fixtures/german.txt</code>（德语）", "594", "280", "2.12", "↓49%"],
], widths=["44%", "14%", "14%", "14%", "14%"])}
<p>压缩率明显变差：TinyStories 词表里学到的多是简单英文词与儿童故事搭配，遇到专业名词、罕见词和德语变音时只能退回
字节/短子词，token 数上升。这正是“词表要匹配目标语料”的原因。真正的 OWT 会更明显：网页文本包含代码、URL、数字、
多语言与长词，TinyStories 10K 词表在 OWT 上的 bytes/token 通常会低于在 TinyStories 自身上的值。</p></div>
<div class="box"><div class="box-title">(c) 吞吐与 Pile 估算</div>
<p>实测 <code>lab_tools.prepare</code> 用 10K 词表编码 89,129,048 字节训练集耗时约 240 s（单进程 Python BPE），
吞吐约 <b>{THROUGHPUT/1000:.0f} KB/s</b>。按此速率编码 825 GB 的 Pile：</p>
{code(f'825e9 / {THROUGHPUT:,.0f} ≈ {PILE_SECONDS:,.0f} s ≈ {PILE_SECONDS/86400:.1f} 天（单进程）')}
<p>用 64 个并行进程理论上可降到约 <b>{PILE_SECONDS/86400/64:.1f} 天</b>（实际受磁盘 I/O 与进程开销限制）。
这说明大语料分词是工程瓶颈之一，需要 <code>encode_iterable</code> 这样的流式接口与多进程处理。</p></div>
<div class="box"><div class="box-title">(d) 为什么 uint16 合适</div>
<p>词表大小 10K / 32K 都远小于 65,536，token ID 可以用 16 位无符号整数无损表示，每个 token 只占 2 字节；
相比 int32/uint32 节省一半存储与内存带宽，直接加快 memmap 读取和 batch 组装。代价是词表不能超过 65,536，
超过时必须换 uint32；另外要保证 ID 从 0 连续编号（本框架的 prepare 已检查）。</p></div>

<h3>6.3 Einsum 示例中 D 与 A 的形状</h3>
<p>在 <code>Y = D @ A.T</code> 中，<code>D</code> 的形状是 <code>(..., d_in)</code>（可以有任意前导批次维，例如
<code>(batch, sequence, d_in)</code>），<code>A</code> 的形状是 <code>(d_out, d_in)</code>。<code>A.T</code> 是 <code>(d_in, d_out)</code>，
矩阵乘作用于 D 的最后一维，因此输出是 <code>(..., d_out)</code>。</p>
<p><b>意料之外的行为：</b>(1) 如果 <code>A</code> 不是严格的二维而是带前导维，<code>A.T</code> 只交换最后两维，广播规则会让结果形状
变得难以预料；(2) 若把 <code>A</code> 写成 <code>(d_in, d_out)</code> 而仍然 <code>@ A.T</code>，会在“碰巧相等”的维度上静默算错、
不报错；(3) 当 <code>D</code> 是一维时，结果是一维，看不出“批次”语义。einsum 写法把这些约束显式写出来，形状错误更容易暴露。</p>

<h3>6.4 资源估算</h3>
<p><b>GPT-2 XL 规模</b>（V=50,257，D=1,600，L=48，F=6,400，T=1,024，SwiGLU、不共享 embedding）：</p>
{code(f'''参数量 = 2VD + L(4D² + 3DF + 2D) + D
       = {2*VXL*DXL:,} + 48·({4*DXL*DXL:,} + {3*DXL*FXL:,} + {2*DXL:,}) + {DXL:,}
       ≈ {PARAMS_XL/1e9:.3f} B''')}
{table(["项目", "计算", "结果"], [
    ["参数 / 梯度 / m / v（FP32）", "4P + 4P + 4P + 4P = 16P 字节", f"≈ {MEM_XL_GB:.1f} GB"],
    ["每步 token 数", "batch 1024 × context 1024", f"{TOKENS_PER_STEP:,}"],
    ["每步训练 FLOPs", "≈ 6·P·tokens", f"≈ {FLOPS_PER_STEP/1e15:.2f} PFLOPs"],
    ["H100 BF16 @50% MFU", "989 TFLOPS × 0.5", f"{H100_PEAK*MFU/1e12:.0f} TFLOPS"],
    ["每步时间", "FLOPs / 有效算力", f"≈ {SECONDS_PER_STEP:.1f} s"],
    ["400K 步", "× 400,000", f"≈ {DAYS:.0f} 天（≈{DAYS/30:.1f} 个月）"],
    ["400K 步总 token 数", "400000 × 1024 × 1024", f"≈ {TOTAL_TOKENS/1e9:.0f} B tokens"],
], widths=["30%", "34%", "36%"])}
<p>所以“在单张 H100 上训练 GPT-2 XL 400K 步”在现实中完全不可行（需要数百张卡并行）。
<b>FLOPs 占比：</b>本报告 8.33M 参数、T=256 的模型中，LM head 占前向 FLOPs 的
{2*256*256*10000/3223322624*100:.1f}%，FFN 占 {4*6*256*256*704/3223322624*100:.1f}%，注意力二次项（QKᵀ + 加权 V）只占
{4*4*256*256*256/3223322624*100:.1f}%。当 T 增大时，只有注意力二次项按 T² 增长，其余按 T 线性增长；
T 到 1024 时二次项占比会上升约 4 倍，长上下文下注意力才成为主导。</p>

<h3>6.5 SGD 与 AdamW</h3>
<div class="box"><div class="box-title">不同学习率的 SGD</div>
<p>见 3.3 节的实测：lr=1 收敛很慢（26.27→21.74），lr=10 稳定下降（→3.53），lr=100 很快到 0，lr=1000 发散到 10¹⁸。
结论：学习率过小时更新方向对但步长不足；过大时单步跨过极小值并放大，导致 loss 爆炸；“最优”在稳定性边界附近。</p></div>
<div class="box"><div class="box-title">AdamW 的资源与 FLOPs</div>
<p><b>峰值内存：</b>参数 4P、梯度 4P、一阶矩 m 4P、二阶矩 v 4P，共 <b>16P 字节</b>；对 2.13B 参数的 GPT-2 XL 约
<b>{MEM_XL_GB:.1f} GB</b>，还不含激活、临时缓冲与 CUDA context。若只有 80 GB 显存，扣掉激活后能放下的 batch 远小于 1024。</p>
<p><b>一步更新的 FLOPs：</b>AdamW 是逐元素运算，每个参数约 10–15 次浮点运算（m/v 各 3 次、偏差修正与除法约 6 次），
即 <b>≈10–15P FLOPs</b>，与矩阵乘的 <code>6PT</code>（T 为 token 数）相比通常可忽略；
但它的内存访问量很大，实际耗时更多受带宽限制。</p></div>

<h3>6.6 其他问题</h3>
<div class="box"><div class="box-title">数据集太大、无法载入内存怎么办？</div>
<p>用 <code>np.memmap</code> 或 <code>np.load(..., mmap_mode='r')</code> 把文件映射进虚拟内存，按需分页读取；
采样时只访问窗口覆盖的页，因此不需要把整个语料放进 RAM。要保证 dtype 与保存时一致，并抽查 ID 是否越界。
本项目的 <code>Dataset</code> 正是用 <code>mmap_mode='r'</code> 打开 <code>train.npy</code>/<code>valid.npy</code>。</p></div>
<div class="box"><div class="box-title">采样温度 / top-p：是否越大越好？</div>
<p>不是。温度 τ→0 退化为贪心，输出确定但容易重复、缺乏多样性；τ 过大让分布接近均匀，出现不连贯的随机词。
top-p 也是同理：p 太小会过度截断、退化成贪心；p→1 保留全部候选，长尾噪声进入采样。
经验上 τ≈0.8–1.0、p≈0.9–0.95 是较稳的折中，需要按任务调整。本报告 M4/M5 的生成统一用
temperature=1.0、top_p=0.9、seed=42，便于两次运行逐字比较。</p></div>
<div class="box"><div class="box-title">批次大小是否总是越大越好？</div>
<p>不是。更大的 batch 让矩阵乘更满、吞吐更高、梯度噪声更小，但会减少单位 token 的更新次数，
在固定 token 预算下往往需要同步调大学习率；batch 过大还可能降低泛化、浪费显存。
在 CPU 上本报告固定 batch=8×4 累积，没有做 batch sweep（会把训练时间成倍放大），因此不对最优点下结论。</p></div>
<div class="box"><div class="box-title">为什么 OWT 在相同算力下输出质量更差？</div>
<p>OWT 是多样化的网页文本，词表更大、主题更杂、长程结构更弱；同样参数量与 token 预算下，
模型要覆盖的分布更宽，per-token loss 更高，生成也更难“像故事”。TinyStories 的词表小、语法简单、重复模式多，
所以小模型也能生成流畅故事。两者的 loss 不能直接比较（词表不同），应看 bits/byte 等与分词器无关的指标。</p></div>
"""
