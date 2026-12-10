"""准备本报告使用的语料：TinyStoriesV2-GPT4 前 100 MB，按 <|endoftext|> 文档边界切分。

用法：python scripts/prepare_corpus.py [--megabytes 100]
输出：data/TinyStoriesV2-GPT4-train-100MB.txt, data/corpus_train.txt, data/corpus_valid.txt
"""

import argparse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt"
EOT = b"<|endoftext|>"


def download(path: Path, megabytes: int) -> None:
    if path.exists() and path.stat().st_size >= megabytes * 1024 * 1024:
        print(f"复用已有语料 {path} ({path.stat().st_size:,} bytes)")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    size = megabytes * 1024 * 1024
    request = urllib.request.Request(URL, headers={"Range": f"bytes=0-{size - 1}"})
    with urllib.request.urlopen(request, timeout=120) as response, path.open("wb") as stream:
        while chunk := response.read(1 << 20):
            stream.write(chunk)
    print(f"下载 {path} ({path.stat().st_size:,} bytes)")


def boundary(raw: bytes, target: int) -> int:
    index = raw.find(EOT, target)
    if index < 0:
        raise ValueError("目标位置之后没有文档边界，请增大下载规模")
    return index + len(EOT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--megabytes", type=int, default=100)
    args = parser.parse_args()

    raw_path = ROOT / "data" / f"TinyStoriesV2-GPT4-train-{args.megabytes}MB.txt"
    download(raw_path, args.megabytes)
    raw = raw_path.read_bytes()
    cut = boundary(raw, int(len(raw) * 0.85))
    train, valid = raw[:cut], raw[cut:]
    last = valid.rfind(EOT)
    valid = valid[: last + len(EOT)]
    (ROOT / "data/corpus_train.txt").write_bytes(train)
    (ROOT / "data/corpus_valid.txt").write_bytes(valid)
    print(f"train {len(train):,} bytes ({train.count(EOT):,} docs)")
    print(f"valid {len(valid):,} bytes ({valid.count(EOT):,} docs)")


if __name__ == "__main__":
    main()
