"""汇总 M1 报告数据：tiny 语料的合并序列、中文/emoji 记录、10K 词表统计与压缩率。

用法：python scripts/m1_stats.py
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "data" / "m1_stats.json"
sys.path.insert(0, str(ROOT))

from tokenizer_lab_code.storage import load_model  # noqa: E402


def tiny_section():
    tokenizer = load_model(ROOT / "var/m1/tiny-tokenizer.json")
    merges = [(a + b).decode("utf-8", "replace") for a, b in tokenizer.merges]
    merge_hex = [(a + b).hex() for a, b in tokenizer.merges]
    samples = {}
    for text in ("你好，world！", "once upon a time 🙂", "<|endoftext|>the cat", "aaa"):
        ids = tokenizer.encode(text)
        samples[text] = {"ids": ids, "decoded": tokenizer.decode(ids), "roundtrip": tokenizer.decode(ids) == text}
    return {
        "vocab_size": len(tokenizer.vocab),
        "merges": len(tokenizer.merges),
        "merge_list": merges,
        "merge_hex": merge_hex,
        "samples": samples,
    }


def corpus_section():
    tokenizer = load_model(ROOT / "var/m1/tinystories-10k.json")
    specials = {s.encode("utf-8") for s in tokenizer.special_tokens}
    ordinary = [(i, b) for i, b in tokenizer.vocab.items() if b not in specials]
    longest = sorted(ordinary, key=lambda item: -len(item[1]))[:10]
    manifest = json.loads((ROOT / "var/tinystories_data/manifest.json").read_text(encoding="utf-8"))
    valid_bytes = (ROOT / "data/corpus_valid.txt").stat().st_size
    train_bytes = (ROOT / "data/corpus_train.txt").stat().st_size
    return {
        "vocab_size": len(tokenizer.vocab),
        "merges": len(tokenizer.merges),
        "longest": [
            {"id": i, "bytes": len(b), "text": b.decode("utf-8", "replace")} for i, b in longest
        ],
        "train_tokens": manifest["train"]["tokens"],
        "valid_tokens": manifest["valid"]["tokens"],
        "train_bytes": train_bytes,
        "valid_bytes": valid_bytes,
        "compression": {
            "train bytes/token": train_bytes / manifest["train"]["tokens"],
            "valid bytes/token": valid_bytes / manifest["valid"]["tokens"],
        },
        "tokenizer_sha256": manifest["tokenizer_sha256"],
        "eos_id": manifest["eos_id"],
    }


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    stats = {"tiny": tiny_section(), "corpus": corpus_section()}
    OUT.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=1)[:2000])
