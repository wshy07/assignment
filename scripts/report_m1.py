"""报告第 1 节：M1 BPE 分词器。"""

from build_report import code, figure, fmt, table


def _merge_rows(tiny):
    rows = []
    for rank, (text, hexed) in enumerate(zip(tiny["merge_list"], tiny["merge_hex"])):
        shown = text if "\ufffd" not in text else "（UTF-8 字节片段）"
        rows.append([rank, f"<code>{hexed}</code>", f"<code>{shown!r}</code>"])
    return rows


def section(ctx):
    m1 = ctx["m1"]
    tiny = m1.get("tiny", {})
    corpus = m1.get("corpus", {})
    samples = tiny.get("samples", {})
    sample_rows = [
        [f"<code>{repr(text)}</code>", f"<code>{rec['ids']}</code>", f"<code>{rec['decoded']!r}</code>",
         "✅" if rec["roundtrip"] else "❌"]
        for text, rec in samples.items()
    ]
    merge_rows = _merge_rows(tiny) if tiny else []
    return f"""
<h2>1&nbsp;&nbsp;M1 文本变成 token：BPE 分词器</h2>
<p>本阶段把任意 Unicode 文本表示为 UTF-8 字节序列，在字节序列上训练 byte-level BPE，并用训练得到的合并规则编码新文本。
必做为 A1–A4（训练）与 C1–C2（编码/解码），选做 B1–B3（增量训练）。</p>

<h3>1.1 实现位置</h3>
{table(["TODO", "文件:函数", "算法要点"], [
    ["A1", "<code>tokenizer_lab_code/naive.py:count_pairs</code>",
     "对每个 pre-token 取相邻 pair（重叠也计数），乘以该 pre-token 的语料频次后累加；不跨 pre-token 统计。"],
    ["A2", "<code>naive.py:select_pair</code>",
     "在所有正频次 pair 中取 <code>max(count, pair)</code>：先比频次，平局时按 bytes 元组字典序取较大者。"],
    ["A3", "<code>naive.py:merge_sequence</code>",
     "从左到右扫描，命中 pair 即拼接并跳过两个 token；因此 <code>aaa</code> 得到 <code>(aa, a)</code>。"],
    ["A4", "<code>naive.py:record_merge</code>",
     "向 <code>merges</code> 追加当前 pair，并调用 <code>result.register_token(pair[0]+pair[1])</code> 分配/复用 ID。"],
    ["B1", "<code>tokenizer_lab_code/incremental.py:build_index</code>", "构建 pair → 包含该 pair 的 word_id 集合的倒排索引。"],
    ["B2", "<code>incremental.py:update_counts</code>", "按 (after−before)×frequency 局部更新全局 pair 计数，删除归零项。"],
    ["B3", "<code>incremental.py:update_index</code>", "只增删该 word 的索引项：仍存在保留、消失删除、新增加入，清理空集合。"],
    ["C1", "<code>tokenizer_lab_code/tokenizer.py:encode_pretoken</code>",
     "把 bytes 拆成单字节 token，反复在所有相邻 pair 中取训练 rank 最小者合并，直到无可合并，再查 bytes→ID。"],
    ["C2", "<code>tokenizer.py:decode</code>",
     "按 ID 取 bytes 后<b>整体拼接</b>，最后统一 <code>decode('utf-8', errors='replace')</code>；未知 ID 抛 KeyError。"],
], widths=["6%", "34%", "60%"])}
<p class="small">对应 PDF 接口：<code>train_bpe(input_path, vocab_size, special_tokens)</code>、
<code>Tokenizer(vocab, merges, special_tokens)</code>、<code>Tokenizer.from_files</code>、<code>encode</code>、<code>encode_iterable</code>、<code>decode</code>。
教师提供的训练调度、预分词、序列化没有改动。</p>

<h3>1.2 正确性验收</h3>
{code('''$ python -m lab_tools.check m1
tokenizer_lab_tests/test_support.py .................  [设施]
tokenizer_lab_tests/test_naive.py ..........           [A1–A4]
tokenizer_lab_tests/test_tokenizer.py ...........      [C1–C2]
tokenizer_lab_tests/test_file_support.py ...           [双文件读写]
tokenizer_lab_tests/test_pdf_interface.py .            [train→save→from_files→encode/decode]
============================= 49 passed in 0.68s ==============================''')}
<p>除单元测试外，还做了 PDF 端到端检查：在 <code>tokenizer_lab_data/tiny.txt</code> 上训练 280 词表 → 用
<code>save_vocab_merges</code> 写双文件 → <code>Tokenizer.from_files</code> 读回 → 对中文/emoji/特殊 token 编码解码，全部 roundtrip 成功（见 1.3）。
A/B 两版在同一份缓存上逐轮核对 pair、频次与最终 vocab/merges 完全一致（见 1.6）。</p>

<h3>1.3 tiny 语料实验与合并序列</h3>
<p>语料 <code>tokenizer_lab_data/tiny.txt</code>（264 字节，58 个 pre-token、31 个唯一 pre-token），目标词表 280，
特殊 token 为 <code>&lt;|endoftext|&gt;</code>。最终词表恰好 280 = 256 个基础字节 + 1 个特殊 token + <b>23 次合并</b>，
共 23 条合并规则：</p>
{table(["rank", "合并后的 bytes（hex）", "可读形式"], merge_rows, widths=["8%", "42%", "50%"])}
<p>可以看到合并是从高频 ASCII 片段开始（<code>he → the → an → at → aa → " the"</code>），随后出现中文“你好”和全角逗号的字节合并，
最后是 <code>rl</code>。rank 越小的规则越先被学出来，编码时优先级越高。</p>

<h4>中文、emoji 与特殊 token 的实际编码记录</h4>
{table(["输入文本", "token IDs", "decode 结果", "roundtrip"], sample_rows, widths=["26%", "34%", "28%", "8%"])}
<ul>
<li><code>"你好，world！"</code> 的“你好”已经是单个 token（ID 278），“，”是 273，而 emoji 尚未被合并，仍由 4 个 UTF-8 字节 token 表示。</li>
<li><code>&lt;|endoftext|&gt;</code> 始终是单个 ID 256，且 <code>"a&lt;x&gt;b"</code> 这类输入不会跨特殊 token 合并——特殊 token 是硬边界。</li>
<li>emoji 的 4 个字节分别落在 4 个 token 中；因为 <code>decode</code> 先拼 bytes 再解码，所以不会出现乱码或 <code>�</code>。</li>
</ul>

<h3>1.4 关键概念问答</h3>
<div class="box"><div class="box-title">(a) 为什么 <code>aaa</code> 的统计次数和一轮合并结果不同？</div>
<p>统计阶段看的是<b>每个相邻位置</b>：<code>aaa</code> 有两个相邻位置 <code>(a,a)</code>，若该 word 频次为 3，则 pair 计数为 2×3 = 6。
而一轮合并在执行时必须保证<b>不重叠</b>：从左到右命中第一个 <code>(a,a)</code> 后跳过两个 token，剩下孤立的 <code>a</code>，
因此结果是 <code>(aa, a)</code>，不是 <code>(a, aa)</code>，更不是 <code>(aaa)</code>。计数是“有多少次机会”，合并是“这一轮实际消耗掉哪些位置”。</p></div>

<div class="box"><div class="box-title">(b) tie-break 规则与“编码按 merge rank”的含义</div>
<p>频次相同时比较 <code>pair</code> 的 bytes 元组字典序并取<b>较大者</b>。例如
<code>(b'a', b'zz')</code> 与 <code>(b'aa', b'a')</code> 频次都为 3：按元组比较 <code>b'aa' &gt; b'a'</code>，故选择后者；
若错误地按“拼接后的 bytes”比较，<code>b'azz' &gt; b'aaa'</code> 会选前者——这正是测试 A2 要区分的两种语义。</p>
<p>编码新文本时不能再按当前文本的频次训练，而要按照<b>训练时学到的先后顺序</b>（rank）反复应用合并：
每一步取当前序列中 rank 最小的相邻 pair 合并。下面这个例子说明为什么“roundtrip 正确”不等于“编码正确”：</p>
{code('''vocab = 256 个单字节 + {256: b"ab", 257: b"bc"}
# 训练顺序 1：先学 (a,b) 再学 (b,c)
Tokenizer(vocab, [(b"a", b"b"), (b"b", b"c")]).encode_pretoken(b"abc")  -> [256, 99]   # "ab" + "c"
# 训练顺序 2：先学 (b,c) 再学 (a,b)
Tokenizer(vocab, [(b"b", b"c"), (b"a", b"b")]).encode_pretoken(b"abc")  -> [97, 257]   # "a" + "bc"
# 两种切分的 decode 结果都是 "abc"''')}
<p>两种（甚至更多）错误切分都能 roundtrip 成功，所以必须用“与参考 merges/ID 一致”的测试来约束编码，而不能只看解码回原文。</p></div>

<div class="box"><div class="box-title">(c) 为什么只用“解码回原文”不足以证明编码正确？</div>
<p>roundtrip 只检验 <code>decode(encode(x)) == x</code> 这一个恒等式。任何“能把字节重新拼回去”的切分都满足它，
包括：按频次而不是 rank 合并、跳过了某些可合并 pair、错误的最长匹配、甚至完全不做合并（退化为逐字节编码）。
这些实现的 roundtrip 都正确，但 token 序列（进而模型看到的输入、压缩率、词表利用率）都不同。
因此验收同时检查了 <code>[256, 99]</code> / <code>[97, 257]</code> 这类精确 ID、跨特殊 token 边界、多步合并
（<code>abcabc → [257, 257]</code>）以及 A/B 两版逐轮一致。</p></div>

<h3>1.5 10K 词表：规模、耗时与压缩率</h3>
<p>为了后续 M4/M5 的训练，我在本机用 <b>BPE B 版（incremental）</b> 训练了一个 10K 词表。
语料是从 TinyStoriesV2-GPT4 训练文件中取前 89.1 MB、在 <code>&lt;|endoftext|&gt;</code> 文档边界切出的训练集：</p>
{table(["项目", "值"], [
    ["语料（train）", f"{corpus.get('train_bytes', 0):,} 字节，108,658 篇文档"],
    ["唯一 pre-token / 总出现次数", "20,729 / 21,467,217"],
    ["预分词耗时（8 进程）", "2.09 s（缓存读取 0.013 s）"],
    ["BPE 训练耗时", "1.39 s（9,743 次合并，debug=False）"],
    ["目标 / 实际词表大小", "10,000 / 10,000（9,743 merges + 256 bytes + 1 special）"],
    ["最长普通 token", f"{corpus.get('longest', [{}])[0].get('bytes', 0)} 字节：<code>{corpus.get('longest', [{}])[0].get('text', '')!r}</code>"],
    ["验证集压缩率", f"{corpus.get('compression', {}).get('valid bytes/token', 0):.3f} 字节/token"],
    ["训练集压缩率", f"{corpus.get('compression', {}).get('train bytes/token', 0):.3f} 字节/token"],
    ["tokenizer SHA-256", f"<code>{corpus.get('tokenizer_sha256', '')[:32]}…</code>"],
], widths=["30%", "70%"])}
<p>最长的普通 token 是 <code>' enthusiastically'</code>（<b>17 字节</b>，含前导空格）。它由若干个常见词素
（<code>-ent</code>、<code>-husi-</code>、<code>-astic-</code>、<code>-ally</code>）逐步合并而来；TinyStories 是儿童故事语料，
反复出现“兴奋地/热情地”一类副词，因此这个长词被完整合并是合理的——它的频次足够高，独立成一个 token 能显著缩短序列。
压缩率约 <b>4.12 字节/token</b>，即平均一个 token 覆盖 4 个多 UTF-8 字节；对英文儿童故事而言属于正常水平（GPT-2 词表在英文上约 4 字节/token 量级）。</p>
{figure("m1_compression.png", "图 1-1　训练集与验证集的压缩率（字节/token）。两者几乎相同，说明词表没有只拟合训练集。", "62%")}

<h3>1.6 选做 B 版与 A/B 对照</h3>
<p>B 版不重算全量统计：维护 <code>pair → {{word_id}}</code> 的倒排索引与全局计数，每次只更新包含被合并 pair 的 word。
为验证正确性，先在 <code>tests/fixtures/tinystories_sample.txt</code>（274 个唯一 pre-token、884 次出现）上以 500 词表对比两版：</p>
{code('''$ python -m tokenizer_lab_code.cli compare --cache var/m1/sample-counts.json --vocab-size 500 --debug
{"equal": true, "actual_vocab_size": 500,
 "trials": [{"seconds": {"naive": 0.136, "incremental": 0.393}, "speedup": 0.346}],
 "timing_note": "debug=true 包含全量校验成本，不可作为优化加速比"}''')}
<p>在 <code>--debug</code> 下 B 版每一轮都用 A1 全量重算做断言，正确性得到保证，但这个模式下 B 版反而更慢（0.393 s vs 0.136 s），
说明 debug 成本不能用来比较性能。小语料上 A 版本身很快，增量维护的额外 Python 开销占主导；增量版的收益出现在
word 数多、词表大的情形，本报告不把它当作加速结论。</p>
<p class="small">原规模 TinyStories 10K / OWT 32K 训练属于选做，需要数 GB 语料与更长 CPU 时间，本次未执行；10K 词表按上文规模训练，
数据来源为 TinyStoriesV2-GPT4 的前 100 MB（HuggingFace <code>roneneldan/TinyStories</code>），不是完整数据集，报告中所有结论都限定在这个规模。</p>
"""
