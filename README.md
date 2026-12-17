# 从分词器到语言模型：五阶段实验

本仓库是基于 Stanford CS336 Assignment 1 的课程版。你将补齐关键算法，逐步得到一个可以训练、恢复和生成文本的语言模型。Python/PyTorch 的工程框架、测试接线、数据管理和日志工具已经提供。课程平台已经配置环境，无需重新安装。

## 本次作业提交说明（实现与修改清单）

代码仓库：<https://github.com/wshy07/assignment>。

本仓库已按五阶段实验要求完成 M1–M5，并补齐选做的增量 BPE。环境为 Windows 11 + Python 3.13.5 +
PyTorch 2.15.0+cpu（**CPU-only，无 CUDA**），因此训练规模相对课程示例缩小，具体配置与结果见
[`report/CS336_Assignment1_Report.pdf`](report/CS336_Assignment1_Report.pdf)。

### 新增与修改的代码文件

| 文件 | 类型 | 内容 |
|---|---|---|
| `tokenizer_lab_code/naive.py` | 修改 | A1 加权 pair 计数、A2 tie-break 选 pair、A3 非重叠合并、A4 登记合并 |
| `tokenizer_lab_code/tokenizer.py` | 修改 | C1 按 merge rank 编码、C2 拼接 bytes 后 UTF-8 解码 |
| `tokenizer_lab_code/incremental.py` | 修改（选做 B） | B1 pair→word 索引、B2 局部计数更新、B3 索引增量维护 |
| `transformer_lab_code/layers.py` | 修改 | T1 Linear（截断正态初始化）、T2 Embedding、T3 RMSNorm、T4 SiLU、T5 SwiGLU、T6 softmax |
| `transformer_lab_code/attention.py` | 修改 | T7 scaled dot-product attention、T8 RoPE、T9 causal mask |
| `transformer_lab_code/model.py` | 修改 | T10 pre-norm 残差块、T11 TransformerLM 前向 |
| `training_lab_code/losses.py` | 修改 | O1 数值稳定交叉熵 |
| `training_lab_code/optimizer.py` | 修改 | O2/O3 AdamW、O4 warmup+cosine、O5 全局梯度裁剪 |
| `training_lab_code/data.py` | 修改 | S1 next-token 窗口采样 |
| `training_lab_code/student.py` | 修改 | S2 梯度累积训练一步、S3 token 加权验证损失 |
| `generation_lab_code/sampling.py` | 修改 | G1 最后位置 logits、G2 temperature softmax、G3 top-p |
| `configs/m4_pilot_cpu.json` | 新增 | M4 CPU pilot 配置（500 步 × 8192 token） |
| `configs/m5_baseline_cpu.json`, `configs/m5_candidate_cpu.json` | 新增 | M5 对照实验配置 |
| `configs/m5_trial_*.json` | 新增 | M5 探索性试跑配置（150 步，500 步日程前缀） |
| `scripts/prepare_corpus.py` | 新增 | 下载并切分 TinyStories 语料 |
| `scripts/m1_stats.py` | 新增 | 汇总合并序列、最长 token、压缩率 |
| `scripts/m2_resources.py` | 新增 | 参数量与逐项 FLOPs |
| `scripts/m5_trials.py` | 新增 | 并行运行并汇总 M5 试跑 |
| `scripts/make_charts.py` | 新增 | 由 `metrics.jsonl` 生成报告图 |
| `scripts/build_report.py`、`scripts/report_*.py` | 新增 | 生成 HTML 并打印为 PDF 报告 |
| `README.md` | 修改 | 本节说明 |
| `.gitignore` | 修改 | 忽略 `data/` 与本地环境 |

未修改任何测试、测试期望值或 `tests/adapters.py`；`lab_tools`、`milestone_tests` 保持原状。

### 复现

```sh
python -m lab_tools.check m1   # 49 passed
python -m lab_tools.check m2   # 68 passed
python -m lab_tools.check m3   # 77 passed
python -m lab_tools.check m4   # 86 passed
python -m lab_tools.check m4 --submission var/m4_submission/submission.json
python -m lab_tools.check m5 --submission var/m5_submission/submission.json
```

完整实验流程（语料准备 → 分词器 → 数据编码 → 训练/生成 → 报告）见报告第 7 节。


**所有阶段在同一个分支、同一套代码中完成。后面的阶段直接调用你前面写的实现，没有附带前面阶段的答案。** 每完成一个阶段提交一次 Git commit；如需标记提交，可使用 `m1-submission` 等 tag，不必切换 milestone 分支。

## 从哪里开始

作业说明 PDF：[中文翻译版](cs336_assignment1_basics_zh_cn.pdf) · [英文原版](cs336_assignment1_basics.pdf)。阅读时可结合下方各阶段实验说明；本课程的必做与选做范围以五份实验说明为准。

| 阶段 | 实验说明 | 待填写代码 | 阶段能力 |
|---|---|---|---|
| M1 文本变成 token | [M1](docs/m1_tokenizer.md) | [A版](tokenizer_lab_code/naive.py)、[编码器](tokenizer_lab_code/tokenizer.py) | 小语料 BPE 训练、编码解码 |
| M2 token 变成预测 | [M2](docs/m2_transformer.md) | [基础层](transformer_lab_code/layers.py)、[Attention](transformer_lab_code/attention.py)、[模型](transformer_lab_code/model.py) | Transformer 前向、因果性与梯度 |
| M3 让参数学习 | [M3](docs/m3_optimization.md) | [损失](training_lab_code/losses.py)、[优化器](training_lab_code/optimizer.py) | 交叉熵、AdamW、调度、裁剪 |
| M4 训练并生成 | [M4](docs/m4_training.md) | [数据采样](training_lab_code/data.py)、[训练核心](training_lab_code/student.py)、[采样](generation_lab_code/sampling.py) | 可恢复训练、验证、文本生成 |
| M5 优化与研究 | [M5](docs/m5_experiments.md) | 自己的模型与 [配置](configs) | 基线与改动方案的受控实验 |

先读 [PDF 接口与 TODO 对照表](docs/pdf_interfaces.md) 和 [课程约定、环境与阶段验收](docs/course_guide.md)。构造参数、方法名与输入输出直接对应原 PDF 的橙黄色作业框。

```sh
# 从仓库根目录运行。设施检查不调用学生 TODO。
uv run python -m lab_tools.check --support

# 完成哪个阶段，运行哪个命令；默认回归此前所有必做阶段。
uv run python -m lab_tools.check m1
uv run python -m lab_tools.check m2
uv run python -m lab_tools.check m3
uv run python -m lab_tools.check m4
uv run python -m lab_tools.check m5
```

未填写的 TODO 抛出 `NotImplementedError` 是正常状态。M1 验收不会收集 M2–M5 的测试；选做的增量 BPE 不影响后续必做验收。不要通过删除测试、标记跳过或硬编码测试输出取得通过。

M4/M5 的上述命令只验证代码；正式提交还需加 `--submission` 检查实验产物，详见对应说明。`--only` 用于仅调试当前阶段，不替代正式的累计验收。

## 文件导航

- `tokenizer_lab_code/`：M1 的实现，后续继续使用。
- `transformer_lab_code/`：M2 模型，也是 M4/M5 真正训练的模型。
- `training_lab_code/`：M3 算法、M4 训练核心与已提供的数据/恢复设施。
- `generation_lab_code/`：M4 自回归采样。
- `lab_tools/`：已经接好的命令入口，不要求从零编写工具。
- `configs/`：debug、短训练、正式实验和原规模选做配置。
- `templates/`：报告和实验提交清单模板。
- `milestone_tests/`、`tokenizer_lab_tests/`：课程验收；`tests/`：原测试与已接好的 adapters。
- `var/`：运行结果、数据和 checkpoint，已被 Git 忽略。

根目录 `test.py` 和 `tests/parallel_tokenizer.py` 是保留的早期原型，不是正式入口。公开接口对照原始 [作业 PDF](cs336_assignment1_basics.pdf) 的橙黄色作业框；本课程以五份实验说明的必做/选做边界为准。

## 提交与实验记录

每阶段保留代码版本、配置与真实运行记录。后续实验继续调用前面完成的实现。

正式训练用平台发放的 tokenizer 与配套数据；本地 demo 可通过自己的 M1 实现生成。数据/tokenizer 不配套时框架会报错。配置含义和实验记录方法见 [配置说明](docs/resources.md)。配置中的数值是可调整的示例。

`python -m lab_tools.submit` 会先验收再打包。不要直接运行全仓库 pytest 作为阶段验收，原测试还包含课程未要求的速度门槛与平台相关测试。

## 来源

基于 Stanford CS336 的 [assignment1-basics](https://github.com/stanford-cs336/assignment1-basics)。原始许可证保留于 [LICENSE](LICENSE)。课程版增加中文引导、填空框架和分阶段验收，保留核心算法的学习任务。
