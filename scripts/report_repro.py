"""第 8 节：复现和小结（学生报告口吻）。"""

from build_report import code, table


def section(ctx):
    commit = ctx["commit"]
    return f"""
<h2>8&nbsp;&nbsp;怎么复现和小结</h2>
<h3>8.1 复现</h3>
<p>环境是 Python 3.13.5 + PyTorch 2.15.0+cpu。测试可以直接跑：</p>
{code('''python -m lab_tools.check m1      # 49 passed
python -m lab_tools.check m2      # 68 passed
python -m lab_tools.check m3      # 77 passed
python -m lab_tools.check m4      # 86 passed
python -m lab_tools.check m5      # 91 passed''')}
<p>实验部分的命令大致是这些（完整版见仓库 <code>README.md</code> 和 <code>scripts/</code>）：</p>
{code('''# 1) 语料：TinyStories 前 100MB，按 <|endoftext|> 切成 train/valid
python scripts/prepare_corpus.py

# 2) M1：预分词 + 10K 词表
python -m tokenizer_lab_code.cli pretokenize --input data/corpus_train.txt --workers 8 \\
    --special-token '<|endoftext|>' --output var/m1/corpus-counts.json
python -m tokenizer_lab_code.cli train --cache var/m1/corpus-counts.json --variant incremental \\
    --vocab-size 10000 --output var/m1/tinystories-10k.json

# 3) 编码成课程数据格式
python -m lab_tools.prepare --tokenizer var/m1/tinystories-10k.json \\
    --train data/corpus_train.txt --valid data/corpus_valid.txt --out var/tinystories_data

# 4) M4：短训练 + 生成
python -m lab_tools.train --config configs/m4_pilot_cpu.json --data var/tinystories_data --out var/m4_pilot
python -m lab_tools.generate --checkpoint var/m4_pilot/last.pt --data var/tinystories_data \\
    --prompt "Once upon a time" --out var/m4_sample.json --max-new-tokens 128

# 5) M5：baseline 和候选各 500 步
python -m lab_tools.train --config configs/m5_baseline_cpu.json --data var/tinystories_data --out var/m5_baseline
python -m lab_tools.train --config configs/m5_candidate_cpu.json --data var/tinystories_data --out var/m5_candidate''')}
<p>报告里的图是 <code>scripts/make_charts.py</code> 生成的，PDF 是 <code>scripts/build_report.py</code> 生成 HTML 后
用 Edge 打印的。</p>

<h3>8.2 小结</h3>
<p>这次最大的感受是框架把“接口”和“算法”分得很清楚：每层、每个优化器只让我填一小段计算，但测试会检查数值、
形状、梯度这些不变量，所以哪怕公式看起来简单，也得自己算一遍才敢交。印象比较深的地方有：
因果 mask 包含对角线、softmax 要沿 key 维、AdamW 的 eps 在 sqrt(v) 外面、梯度累积要除以 microbatch 数。</p>
<p>不足也很明显：我没有 GPU，训练规模只能缩到 4.1M token；没有跑 OWT 的 32K 词表和原规模 TinyStories；
M5 也只做了一个种子和一个改动。如果时间允许，我最想补的是第二个种子和一组更细的学习率扫描，
再把训练延长看看那个学习率优势会不会消失。</p>
<p>最后，代码的最终 commit 是 <code>{commit}</code>，仓库地址是
<code>https://github.com/wshy07/assignment</code>；<code>var/</code> 里的 checkpoint 和运行记录因为太大没有提交，
不过报告的图片和数据都放在 <code>report/</code> 里了。</p>
"""
