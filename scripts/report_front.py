"""封面、摘要、目录与作业概览（学生报告口吻）。"""

from build_report import code, table


def cover(ctx):
    return f"""
<div class="cover">
  <div class="sub">CS336 作业 1（基础）：构建 Transformer 语言模型</div>
  <h1>从 BPE 分词器到 Transformer 语言模型<br>的实现与实验报告</h1>
  <table>
    <tr><td>姓名</td><td>________________</td></tr>
    <tr><td>学号</td><td>________________</td></tr>
    <tr><td>日期</td><td>2026-12-10</td></tr>
    <tr><td>代码仓库</td><td>https://github.com/wshy07/assignment</td></tr>
    <tr><td>最终代码 commit</td><td><code>{ctx['commit']}</code></td></tr>
    <tr><td>运行环境</td><td>Windows 11，Python 3.13.5，PyTorch 2.15.0+cpu（没有 GPU）</td></tr>
  </table>
</div>
<div style="page-break-after: always"></div>
"""


def abstract(ctx):
    return f"""
<h2 class="nobreak">摘要</h2>
<p>这份报告记录了我完成 CS336 作业 1 五个阶段的过程：先训练 byte-level BPE 分词器，再写 Transformer
的各层和完整模型，然后是交叉熵、AdamW、学习率日程和梯度裁剪，接着把训练循环、断点恢复和采样接起来，
最后做了一组学习率对照实验。我的电脑没有 CUDA，所有实验都在 CPU 上完成，因此训练规模比作业 PDF 里
建议的小：模型是 8.33M 参数、上下文长度 256，正式对照各训练了 4,096,000 个 token。</p>
<p>所有代码在 <code>https://github.com/wshy07/assignment</code>，最终代码 commit 是
<code>{ctx['commit']}</code>。M1–M5 的代码验收分别通过了 49 / 68 / 77 / 86 / 91 项测试，M4、M5 的实验清单也用课程
的 <code>--submission</code> 检查通过。报告里所有 loss、耗时和生成文本都来自本机的真实运行记录
（<code>var/</code> 下的 <code>metrics.jsonl</code>、<code>summary.json</code> 等），没有照抄课程示例的数值。</p>
"""


def toc():
    items = [
        ("1", "我做了什么：环境、代码和测试", []),
        ("2", "BPE 分词器", ["2.1 代码位置", "2.2 测试", "2.3 tiny 语料上的合并", "2.4 中文、emoji 和特殊 token",
                          "2.5 10K 词表和压缩率", "2.6 选做的 B 版"]),
        ("3", "Transformer 模型", ["3.1 代码位置", "3.2 测试", "3.3 形状", "3.4 几个理解问题", "3.5 参数量和 FLOPs"]),
        ("4", "损失、优化器和日程", ["4.1 代码位置", "4.2 测试", "4.3 数值检查", "4.4 toy 实验", "4.5 问题回答",
                              "4.6 显存估算"]),
        ("5", "训练、恢复和生成", ["5.1 代码位置", "5.2 测试", "5.3 短训练", "5.4 生成", "5.5 我踩过的坑",
                              "5.6 一段训练代码"]),
        ("6", "我做的优化实验", ["6.1 想验证什么", "6.2 先做试跑", "6.3 正式对比", "6.4 曲线和生成", "6.5 结论和不足"]),
        ("7", "原 PDF 的书面题", []),
        ("8", "怎么复现和小结", []),
    ]
    rows = []
    for num, title, subs in items:
        rows.append(f"<div>{num}. {title}</div>")
        for sub in subs:
            rows.append(f'<div class="l2">{sub}</div>')
    heading = '<div style="margin-top:16pt;font-family:SimHei,\'黑体\',sans-serif;font-size:12pt;font-weight:700">目录</div>'
    return heading + '<div class="toc">' + "".join(rows) + "</div>"


def section_delivery(ctx):
    files = [
        ("tokenizer_lab_code/naive.py", "改", "A1 加权 pair 计数、A2 选 pair、A3 非重叠合并、A4 登记合并"),
        ("tokenizer_lab_code/tokenizer.py", "改", "C1 按 merge rank 编码、C2 拼 bytes 后解码"),
        ("tokenizer_lab_code/incremental.py", "改（选做）", "B1 索引、B2 局部计数、B3 增量更新"),
        ("transformer_lab_code/layers.py", "改", "T1–T6：Linear、Embedding、RMSNorm、SiLU、SwiGLU、softmax"),
        ("transformer_lab_code/attention.py", "改", "T7–T9：scaled dot-product attention、RoPE、因果 mask"),
        ("transformer_lab_code/model.py", "改", "T10/T11：TransformerBlock 和 TransformerLM 的前向"),
        ("training_lab_code/losses.py", "改", "O1：交叉熵"),
        ("training_lab_code/optimizer.py", "改", "O2–O5：AdamW、cosine 日程、梯度裁剪"),
        ("training_lab_code/data.py", "改", "S1：next-token 采样"),
        ("training_lab_code/student.py", "改", "S2/S3：训练一步、加权验证损失"),
        ("generation_lab_code/sampling.py", "改", "G1–G3：最后位置 logits、温度、top-p"),
        ("configs/m4_pilot_cpu.json", "新增", "M4 CPU 短训练配置"),
        ("configs/m5_*_cpu.json、m5_trial_*.json", "新增", "M5 基线和四个试跑的配置"),
        ("scripts/", "新增", "数据准备、统计、画图、报告生成脚本"),
        ("report/", "新增", "本报告 PDF、图和中间数据"),
        ("README.md", "改", "加了一节说明改了哪些文件"),
        (".gitignore", "改", "忽略 data/ 等大文件"),
    ]
    rows = [[f"<code>{a}</code>", b, c] for a, b, c in files]
    return f"""
<h2>1&nbsp;&nbsp;我做了什么：环境、代码和测试</h2>
<p>这一节先把整体情况说清楚，后面的章节再按阶段展开。课程平台的数据目录这次没有发放，所以数据是我自己
准备的：用 M1 训练出来的 10K 词表，把 TinyStoriesV2-GPT4 的前 100 MB 编码成了
<code>cs336-course-data-v1</code> 格式（train 21,649,748 token，valid 3,820,891 token）。
这一步有个副作用要提前说明：因为数据、词表都和课程统一数据不同，我这里的 loss 不能和平台排行榜直接比。</p>

<h3>1.1 环境</h3>
{code('''python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
# 2.15.0+cpu False''')}
<p>机器是 Windows 11，i9-14900HX（24 核 32 线程），16 GB 内存，没有可用的 CUDA。训练时我把线程数设成
16（试跑是 8），精度统一用 fp32，框架里的 BF16 autocast 分支没有用到。模型和数据规模也因此缩小了，
具体配置在每一节都写了。</p>

<h3>1.2 我改的文件</h3>
{table(["文件", "类型", "内容"], rows, widths=["34%", "12%", "54%"])}
<p>测试、<code>lab_tools</code> 和 <code>tests/adapters.py</code> 我都没有动。</p>

<h3>1.3 测试结果</h3>
{table(["阶段", "命令", "结果"], [
    ["M1", "<code>python -m lab_tools.check m1</code>", "49 passed"],
    ["M2", "<code>python -m lab_tools.check m2</code>", "68 passed"],
    ["M3", "<code>python -m lab_tools.check m3</code>", "77 passed"],
    ["M4", "<code>python -m lab_tools.check m4</code>", "86 passed"],
    ["M4 实验", "<code>check m4 --submission var/m4_submission/submission.json</code>", "通过"],
    ["M5", "<code>python -m lab_tools.check m5</code>", "91 passed"],
    ["M5 实验", "<code>check m5 --submission var/m5_submission/submission.json</code>", "通过"],
], widths=["10%", "66%", "24%"])}
<p>M1 到 M4 的测试包含原作业的数值快照，所以除了自己写的单元测试，模型各层的数值也一起对过了。
M4/M5 的 <code>--submission</code> 检查会核对实验清单里的文件、曲线、token 数和数据身份是否一致。</p>
"""
