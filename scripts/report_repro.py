"""报告第 7 节：复现指南与提交清单。"""

from build_report import code, table


def section(ctx):
    commit = ctx["commit"]
    return f"""
<h2>7&nbsp;&nbsp;复现指南与提交清单</h2>
<h3>7.1 环境与测试</h3>
{code('''# Python 3.13.5 / PyTorch 2.15.0+cpu / NumPy 2.5.5
python -m lab_tools.check m1      # 49 passed
python -m lab_tools.check m2      # 68 passed
python -m lab_tools.check m3      # 77 passed
python -m lab_tools.check m4      # 86 passed
python -m lab_tools.check m5      # M5 设施测试（实验证据见下）''')}

<h3>7.2 从零复现实验（CPU，单机）</h3>
{code('''# 1) 语料：TinyStoriesV2-GPT4 前 100MB，按 <|endoftext|> 文档边界切成 train/valid
python scripts/prepare_corpus.py            # 生成 data/corpus_train.txt / corpus_valid.txt（需先下载）

# 2) M1：预分词 + 10K 词表（B 版）
python -m tokenizer_lab_code.cli pretokenize --input data/corpus_train.txt --workers 8 \\
    --special-token '<|endoftext|>' --output var/m1/corpus-counts.json
python -m tokenizer_lab_code.cli train --cache var/m1/corpus-counts.json --variant incremental \\
    --vocab-size 10000 --output var/m1/tinystories-10k.json

# 3) 编码为课程数据格式（train.npy / valid.npy / manifest.json / tokenizer.json）
python -m lab_tools.prepare --tokenizer var/m1/tinystories-10k.json \\
    --train data/corpus_train.txt --valid data/corpus_valid.txt --out var/tinystories_data

# 4) M4：demo 流程、过拟合/恢复检查、pilot 训练、生成、作图
python -m lab_tools.prepare --demo --out var/demo_data
python -m lab_tools.verify_training --data var/demo_data --out var/m4_checks
python -m lab_tools.train --config configs/m4_pilot_cpu.json --data var/tinystories_data --out var/m4_pilot --device cpu
python -m lab_tools.generate --checkpoint var/m4_pilot/last.pt --data var/tinystories_data \\
    --prompt "Once upon a time" --out var/m4_sample.json --max-new-tokens 128 --seed 42

# 5) M5：基线 vs 候选（相同 token 数）
python -m lab_tools.train --config configs/m5_baseline_cpu.json --data var/tinystories_data --out var/m5_baseline --device cpu
python -m lab_tools.train --config configs/m5_candidate_cpu.json --data var/tinystories_data --out var/m5_candidate --device cpu
python -m lab_tools.generate --checkpoint var/m5_baseline/last.pt --data var/tinystories_data \\
    --prompt "Once upon a time" --out var/m5_baseline_sample.json --max-new-tokens 128 --seed 42
python -m lab_tools.generate --checkpoint var/m5_candidate/last.pt --data var/tinystories_data \\
    --prompt "Once upon a time" --out var/m5_candidate_sample.json --max-new-tokens 128 --seed 42

# 6) 曲线、统计与报告
python scripts/make_charts.py
python scripts/build_report.py''')}

<h3>7.3 提交产物清单</h3>
{table(["阶段", "产物", "位置"], [
    ["M1", "测试结果、10K 词表（vocab/merges 双文件）、合并 trace、压缩率统计",
     "<code>var/m1/</code>、<code>report/data/m1_stats.json</code>"],
    ["M2", "68 项数值/不变量测试，参数量与 FLOPs 表", "本报告 §2；<code>report/data/m2_resources.json</code>"],
    ["M3", "77 项测试、toy 结果、学习率曲线", "<code>var/m3/toy_results.json</code>、<code>var/m3/schedule.svg</code>"],
    ["M4", "86 项测试、过拟合/恢复检查、pilot 训练记录、生成记录、曲线",
     "<code>var/m4_checks/verification.json</code>、<code>var/m4_pilot/</code>、<code>var/m4_sample.json</code>"],
    ["M5", "两次完整运行（baseline/candidate）、试跑记录、两条曲线、生成比较",
     "<code>var/m5_baseline/</code>、<code>var/m5_candidate/</code>、<code>report/data/m5_trials.json</code>"],
], widths=["8%", "54%", "38%"])}

<h3>7.4 学术诚信与边界说明</h3>
<ul>
<li>所有测试均为课程原始测试，<b>没有修改期望值、没有跳过、没有硬编码测试输出</b>；<code>_course_call</code> 等适配器未改。</li>
<li>所有 loss、耗时、tokens/s 数字都来自本机实际运行（<code>metrics.jsonl</code> / <code>summary.json</code>），未使用课程示例值。</li>
<li>由于无 CUDA，训练规模远小于 PDF 的 40.96M token 建议，且使用的是自己 M1 训练的 tokenizer；
因此本报告的 loss 不能与平台排行榜直接比较，文中已在相应位置标注。</li>
<li>最终 commit：<code>{commit}</code>；<code>var/</code> 为运行产物，按课程要求不提交，关键结果 JSON 已复制到 <code>report/data/</code>。</li>
</ul>
"""
