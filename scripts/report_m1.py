"""第 2 节：BPE 分词器（学生报告口吻）。"""

from build_report import code, figure, table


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
         "一致" if rec["roundtrip"] else "不一致"]
        for text, rec in samples.items()
    ]
    merge_rows = _merge_rows(tiny) if tiny else []
    return f"""
<h2>2&nbsp;&nbsp;BPE 分词器</h2>
<p>这一阶段要把文本变成 token。我按 PDF 橙黄色框的接口，在 <code>naive.py</code> 里补了 A1–A4 的训练循环，
在 <code>tokenizer.py</code> 里补了 C1–C2 的编解码，另外把选做的 B 版 <code>incremental.py</code> 也写了。
下面先列我改的地方，再回答几个问题，最后是 tiny 语料和 10K 词表的实验。</p>

<h3>2.1 代码位置</h3>
{table(["TODO", "文件 / 函数", "我写的部分"], [
    ["A1", "<code>naive.py:count_pairs</code>",
     "对每个 pre-token 数相邻 pair（重叠位置也算），再乘以这个词在语料里的频次，最后汇总。"],
    ["A2", "<code>naive.py:select_pair</code>",
     "在所有正频次的 pair 里取频次最大的；频次一样时按 bytes 元组的字典序取较大的那个。"],
    ["A3", "<code>naive.py:merge_sequence</code>",
     "从左往右扫，碰到指定 pair 就拼起来并跳过第二个 token，保证不重叠。"],
    ["A4", "<code>naive.py:record_merge</code>",
     "把当前 pair 追加到 merges，并用 <code>result.register_token</code> 登记合并后的 bytes。"],
    ["B1", "<code>incremental.py:build_index</code>", "建一个 pair → 哪些 word 含有它的索引。"],
    ["B2", "<code>incremental.py:update_counts</code>", "按合并前后的差值乘频次，局部更新全局计数。"],
    ["B3", "<code>incremental.py:update_index</code>", "只改这个 word 相关的索引项，空了就删掉。"],
    ["C1", "<code>tokenizer.py:encode_pretoken</code>",
     "把 bytes 拆成单字节，反复在所有相邻 pair 里找训练时 rank 最小的合并，直到不能合为止，再查 ID。"],
    ["C2", "<code>tokenizer.py:decode</code>",
     "按 ID 取 bytes，先全部拼起来，再统一按 UTF-8 解码（errors='replace'）。"],
], widths=["7%", "30%", "63%"])}

<h3>2.2 测试</h3>
{code('''$ python -m lab_tools.check m1
...
tokenizer_lab_tests/test_naive.py ..........           [A1-A4]
tokenizer_lab_tests/test_tokenizer.py ...........      [C1-C2]
tokenizer_lab_tests/test_file_support.py ...           [双文件读写]
tokenizer_lab_tests/test_pdf_interface.py .            [train -> save -> from_files -> encode/decode]
============================= 49 passed in 0.68s ==============================''')}
<p>除了这些单元测试，我还手动跑了一遍完整流程：在 <code>tiny.txt</code> 上训练 280 词表，用
<code>save_vocab_merges</code> 存成两个文件，再用 <code>Tokenizer.from_files</code> 读回来编码、解码。
中文、emoji、特殊 token 都试了，结果放在 2.4 节。</p>

<h3>2.3 tiny 语料上的合并</h3>
<p><code>tiny.txt</code> 只有 264 字节、58 个 pre-token（31 个不同的）。目标词表 280，特殊 token 是
<code>&lt;|endoftext|&gt;</code>。最后词表是 280 = 256 个单字节 + 1 个特殊 token + 23 次合并，23 条合并规则如下：</p>
{table(["rank", "合并后的 bytes（hex）", "可读形式"], merge_rows, widths=["8%", "42%", "50%"])}
<p>可以看出前几条都在合并常见的英文片段（<code>he</code>、<code>the</code>、<code>an</code>、<code>at</code>），
后面才有中文“你好”和全角逗号的字节合并，最后一条是 <code>rl</code>。rank 越小说明学得越早，编码的时候优先级越高。</p>

<h4>问：<code>aaa</code> 的统计次数和合并结果为什么不一样？</h4>
<p>统计时看的是所有相邻位置：<code>aaa</code> 有两个 <code>aa</code> 位置，如果这个词频次是 3，计数就是 2×3=6。
但一轮合并必须不重叠：从左往右合并第一个 <code>aa</code> 后，第二个 <code>a</code> 前面的位置已经被用掉了，
所以结果是 <code>(aa, a)</code>，不会变成 <code>(a, aa)</code> 或 <code>(aaa)</code>。一个是“有多少次机会”，
一个是“这一轮实际合并掉哪些位置”。</p>

<h4>问：频次相同的时候怎么选？为什么不能按拼接后的 bytes 比？</h4>
<p>我按 pair 的 bytes 元组字典序取较大的。比如 <code>(b'a', b'zz')</code> 和 <code>(b'aa', b'a')</code> 并列时，
元组比较是 <code>b'aa' &gt; b'a'</code>，所以选 <code>(b'aa', b'a')</code>。如果按拼接后的 bytes 比，
<code>b'azz' &gt; b'aaa'</code>，就会选到另一个。测试 A2 专门检查了这两者的区别。</p>

<h4>问：为什么 roundtrip 对了还不能说明编码是对的？</h4>
<p>因为 <code>decode(encode(x)) == x</code> 只说明字节能拼回去，很多错误的切分都满足它。比如下面这个例子，
两组 merges 的顺序不同，编码 <code>abc</code> 得到的 ID 就不同（<code>[256, 99]</code> 和 <code>[97, 257]</code>），
但两边 decode 出来都是 <code>"abc"</code>：</p>
{code('''vocab = 256 个单字节 + {256: b"ab", 257: b"bc"}
# 先学 (a,b) 再学 (b,c)
Tokenizer(vocab, [(b"a", b"b"), (b"b", b"c")]).encode_pretoken(b"abc")  -> [256, 99]
# 先学 (b,c) 再学 (a,b)
Tokenizer(vocab, [(b"b", b"c"), (b"a", b"b")]).encode_pretoken(b"abc")  -> [97, 257]
# 两组 decode 都是 "abc"''')}
<p>所以只看 roundtrip 不够，必须检查编码出来的 ID 是否和训练规则一致。测试里还检查了多步合并
（<code>abcabc → [257, 257]</code>）和特殊 token 不跨边界合并。</p>

<h3>2.4 中文、emoji 和特殊 token</h3>
{table(["文本", "token IDs", "decode 结果", "roundtrip"], sample_rows, widths=["26%", "34%", "28%", "12%"])}
<ul>
<li>“你好”已经合并成一个 token（ID 278），emoji 还没有合并，是 4 个字节 token。</li>
<li><code>&lt;|endoftext|&gt;</code> 永远是单独的 ID 256，编码 <code>a&lt;x&gt;b</code> 这种输入时也不会跨过它合并。</li>
<li>因为 decode 是先拼 bytes 再解码，所以一个汉字或 emoji 的字节分散在多个 token 里也不会乱码。</li>
</ul>

<h3>2.5 10K 词表和压缩率</h3>
<p>后面的 M4/M5 需要一个能用的词表，我就用 B 版在 TinyStories 的前 89.1 MB 上训练了一个 10K 词表
（语料是从 TinyStoriesV2-GPT4 训练文件开头取的，按 <code>&lt;|endoftext|&gt;</code> 切文档）：</p>
{table(["项目", "值"], [
    ["训练语料", f"{corpus.get('train_bytes', 0):,} 字节，108,658 篇文档"],
    ["唯一 pre-token / 出现次数", "20,729 / 21,467,217"],
    ["预分词（8 进程）/ BPE 训练", "2.09 s / 1.39 s"],
    ["词表大小", f"{corpus.get('vocab_size', 0):,}（256 字节 + 1 special + {corpus.get('merges', 0):,} merges）"],
    ["最长普通 token", f"{corpus.get('longest', [{}])[0].get('bytes', 0)} 字节：<code>{corpus.get('longest', [{}])[0].get('text', '')!r}</code>"],
    ["压缩率（验证集）", f"{corpus.get('compression', {}).get('valid bytes/token', 0):.3f} 字节/token"],
    ["压缩率（训练集）", f"{corpus.get('compression', {}).get('train bytes/token', 0):.3f} 字节/token"],
], widths=["32%", "68%"])}
<p>最长的 token 是 <code>' enthusiastically'</code>，17 字节（带一个前导空格）。它是从几个常见词素慢慢合并来的，
TinyStories 里这种“兴奋地”的副词出现得多，所以我感觉合进来是合理的。验证集和训练集的压缩率几乎一样，
说明词表没有只记住训练集。</p>
{figure("m1_compression.png", "图 2-1　训练集和验证集的压缩率。", "62%")}

<h3>2.6 选做的 B 版</h3>
<p>B 版不重新扫描所有 word，而是维护 <code>pair → {{word_id}}</code> 的索引，每次只改受影响的 word。
我先在 <code>tinystories_sample.txt</code>（274 个唯一 pre-token）上用 500 词表把两版放在一起比：</p>
{code('''$ python -m tokenizer_lab_code.cli compare --cache var/m1/sample-counts.json --vocab-size 500 --debug
{"equal": true, "actual_vocab_size": 500,
 "trials": [{"seconds": {"naive": 0.136, "incremental": 0.393}}],
 "timing_note": "debug=true 包含全量校验成本，不可作为优化加速比"}''')}
<p>两版最终的 vocab 和 merges 完全一致，每轮的 pair 和频次也一致。不过这个 <code>--debug</code> 模式下 B 版
反而更慢，因为每一轮都额外做了一次 A1 的全量重算；这个数只能说明“对上了”，不能当性能结果。
在这个小语料上 A 版本来就很快，增量版的 Python 开销显得更大，所以我没有得出“B 版更快”的结论。</p>
<p class="small">原规模 TinyStories 10K / OWT 32K 训练是选做，需要好几 GB 的语料和很长时间，我没有跑；
上面的 10K 词表是在前 100 MB 上训练的，不是完整数据集。</p>
"""
