"""报告封面、目录与交付说明。"""

from build_report import code, table


def cover(ctx):
    return f"""
<div class="cover">
  <div class="kicker">STANFORD CS336 · ASSIGNMENT 1（基础）</div>
  <h1>从分词器到语言模型：<br>五阶段实现、训练与优化研究报告</h1>
  <div class="sub">BPE Tokenizer · Transformer LM · Cross-Entropy &amp; AdamW · Training &amp; Sampling · Controlled Experiments</div>
  <div class="meta">
    <table>
      <tr><th>项目</th><th>内容</th></tr>
      <tr><td>课程</td><td>CS336 Language Modeling from Scratch（课程改编五阶段版）</td></tr>
      <tr><td>作业</td><td>Assignment 1: Basics（M1–M5）</td></tr>
      <tr><td>最终代码 commit</td><td><code>{ctx['commit']}</code></td></tr>
      <tr><td>代码仓库</td><td>本地 Git 仓库 <code>CS336-assignment1-main</code>（按要求未创建远程 GitHub 仓库）</td></tr>
      <tr><td>运行环境</td><td>Windows 11 · Intel Core i9-14900HX（24 核 / 32 线程）· 15.7 GB RAM<br>
          Python 3.13.5 · PyTorch 2.15.0+cpu · NumPy 2.5.5 · <b>CPU-only（无 CUDA）</b></td></tr>
      <tr><td>完成日期</td><td>2026-12-10</td></tr>
    </table>
  </div>
</div>
<div style="page-break-after: always"></div>
"""


def toc():
    items = [
        ("0", "交付说明：仓库、提交与文件清单", []),
        ("1", "M1 文本变成 token：BPE 分词器", ["1.1 实现位置", "1.2 正确性验收", "1.3 tiny 语料实验与合并序列",
                                              "1.4 关键概念问答", "1.5 10K 词表：规模、耗时与压缩率", "1.6 选做 B 版与 A/B 对照"]),
        ("2", "M2 token 变成预测：Transformer", ["2.1 实现位置", "2.2 正确性验收", "2.3 张量形状",
                                                "2.4 理解问答", "2.5 参数量与 FLOPs"]),
        ("3", "M3 让参数学习：损失与优化器", ["3.1 实现位置", "3.2 正确性验收", "3.3 toy 实验",
                                            "3.4 理解问答", "3.5 显存估算"]),
        ("4", "M4 训练并生成", ["4.1 实现位置", "4.2 正确性验收", "4.3 短训练实验", "4.4 生成实验",
                              "4.5 排错记录", "4.6 流程理解"]),
        ("5", "M5 优化研究：受控对照实验", ["5.1 假设与计划", "5.2 探索性试跑", "5.3 基线与候选结果",
                                         "5.4 曲线与生成比较", "5.5 解释与局限"]),
        ("6", "原作业 PDF 书面题回答", []),
        ("7", "复现指南与提交清单", []),
    ]
    rows = []
    for num, title, subs in items:
        rows.append(f"<div><b>{num}</b>&nbsp;&nbsp;{title}</div>")
        for sub in subs:
            rows.append(f'<div class="l2">— {sub}</div>')
    return f'<h2 class="nobreak">目录</h2><div class="toc">{"".join(rows)}</div>'


def section_delivery(ctx):
    files = [
        ("tokenizer_lab_code/naive.py", "修改", "A1 加权 pair 计数、A2 tie-break 选 pair、A3 非重叠合并、A4 登记合并"),
        ("tokenizer_lab_code/tokenizer.py", "修改", "C1 按 merge rank 编码 pre-token、C2 拼接 bytes 后 UTF-8 解码"),
        ("tokenizer_lab_code/incremental.py", "修改（选做）", "B1 pair→word 索引、B2 局部计数更新、B3 索引增量维护"),
        ("transformer_lab_code/layers.py", "修改", "T1 Linear（含截断正态初始化）、T2 Embedding、T3 RMSNorm、T4 SiLU、T5 SwiGLU、T6 softmax"),
        ("transformer_lab_code/attention.py", "修改", "T7 scaled dot-product attention、T8 RoPE、T9 causal mask"),
        ("transformer_lab_code/model.py", "修改", "T10 pre-norm 残差块、T11 TransformerLM 完整前向"),
        ("training_lab_code/losses.py", "修改", "O1 数值稳定交叉熵（log-sum-exp）"),
        ("training_lab_code/optimizer.py", "修改", "O2 AdamW 一/二阶矩、O3 参数更新、O4 warmup+cosine、O5 全局梯度裁剪"),
        ("training_lab_code/data.py", "修改", "S1 next-token 窗口采样"),
        ("training_lab_code/student.py", "修改", "S2 梯度累积训练一步、S3 按 token 数加权的验证损失"),
        ("generation_lab_code/sampling.py", "修改", "G1 取最后位置 logits、G2 temperature softmax、G3 top-p nucleus"),
        ("configs/m4_pilot_cpu.json", "新增", "M4 CPU pilot 配置（500 步 × 8192 token）"),
        ("configs/m5_baseline_cpu.json", "新增", "M5 基线配置"),
        ("configs/m5_candidate_cpu.json", "新增", "M5 候选配置（只改动被检验的变量）"),
        ("configs/m5_trial_*.json", "新增", "M5 探索性试跑配置（150 步，500 步日程前缀）"),
        ("scripts/prepare_corpus.py", "新增", "下载并切分 TinyStories 语料"),
        ("scripts/m1_stats.py", "新增", "汇总 M1 合并序列、最长 token、压缩率"),
        ("scripts/m2_resources.py", "新增", "计算参数量与逐项 FLOPs"),
        ("scripts/m5_trials.py", "新增", "运行并汇总 M5 探索性试跑"),
        ("scripts/make_charts.py", "新增", "从 metrics.jsonl 生成报告图"),
        ("scripts/build_report.py", "新增", "组装 HTML 并调用 Edge 打印 PDF"),
        ("scripts/report_*.py", "新增", "报告各章节内容生成器"),
        ("README.md", "修改", "新增“本次作业修改说明”一节，列出上述文件"),
        (".gitignore", "修改", "忽略 data/ 与本地环境"),
    ]
    rows = [[f"<code>{a}</code>", b, c] for a, b, c in files]
    return f"""
<h2>0&nbsp;&nbsp;交付说明：仓库、提交与文件清单</h2>
<h3>0.1 仓库与 commit</h3>
<p>本报告对应本地 Git 仓库（工作目录 <code>C:\\Users\\Lenovo\\Desktop\\CS336-assignment1-main</code>）。
按题目要求，本次没有代为创建 GitHub 远程仓库；把仓库推送到自己的账号后，将地址填入下表即可。</p>
<table>
<tr><th style="width:26%">项</th><th>值</th></tr>
<tr><td>仓库（待推送）</td><td><code>https://github.com/&lt;your-account&gt;/cs336-assignment1</code></td></tr>
<tr><td>最终代码 commit id</td><td><code>{ctx['commit']}</code></td></tr>
<tr><td>分支 / 提交</td><td><code>main</code>；按阶段提交 5 次，可配合 tag <code>m1-submission</code> … <code>m5-submission</code>；
    报告 PDF 与生成器在其后的 docs 提交中（不影响代码状态）</td></tr>
<tr><td>README 说明</td><td>仓库 <code>README.md</code> 的“本次作业修改说明”一节逐条列出新增/修改文件</td></tr>
</table>
<p class="small">说明：<code>var/</code>（运行产物、checkpoint、数据）被 <code>.gitignore</code> 忽略；
报告所需的少量结果 JSON 复制在 <code>report/data/</code> 中随仓库提交。</p>

<h3>0.2 新增与修改的代码文件</h3>
{table(["文件", "类型", "内容"], rows, widths=["31%", "12%", "57%"])}

<h3>0.3 环境与可复现性</h3>
<p>本机没有可用的 CUDA 设备（<code>torch.cuda.is_available() == False</code>），因此全部实验在 CPU 上完成。
所有配置中的 <code>cpu_threads = 16</code>（试跑为 8），精度固定为 fp32；课程框架的 BF16 autocast 分支未使用。
训练规模据此缩小，报告中的每一个数字都来自本机实际运行，未复制课程示例值。</p>
{code('''python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
# 2.15.0+cpu False
python -m lab_tools.check m1   # 49 passed
python -m lab_tools.check m2   # 68 passed
python -m lab_tools.check m3   # 77 passed
python -m lab_tools.check m4   # 86 passed
python -m lab_tools.check m5   # 设施测试 + 提交清单检查''')}
"""
