"""M2 资源计算：参数量与逐项 FLOPs，输出 report/data/m2_resources.json。

用法：python scripts/m2_resources.py
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "data" / "m2_resources.json"


def parameters(vocab, d_model, num_layers, d_ff, tie=False):
    embedding = vocab * d_model if tie else 2 * vocab * d_model
    return embedding + num_layers * (4 * d_model**2 + 3 * d_model * d_ff + 2 * d_model) + d_model


def flops(seq_len, d_model, d_ff, vocab, num_layers):
    qkv = 6 * seq_len * d_model**2
    scores = 2 * seq_len**2 * d_model
    weighted = 2 * seq_len**2 * d_model
    out = 2 * seq_len * d_model**2
    ffn = 6 * seq_len * d_model * d_ff
    head = 2 * seq_len * d_model * vocab
    per_layer = qkv + scores + weighted + out + ffn
    return {
        "qkv": qkv,
        "attention_scores": scores,
        "weighted_values": weighted,
        "output_projection": out,
        "ffn": ffn,
        "lm_head": head,
        "per_layer": per_layer,
        "forward_total": num_layers * per_layer + head,
    }


def main():
    config = dict(vocab=10000, d_model=256, num_layers=4, d_ff=704, seq_len=256)
    result = {
        "config": config,
        "parameters": parameters(**{k: v for k, v in config.items() if k != "seq_len"}),
        "flops": flops(**config),
        "flops_1024": flops(1024, 256, 704, 10000, 4),
        "gpt2_xl": dict(
            parameters=parameters(50257, 1600, 48, 6400),
            flops=flops(1024, 1600, 6400, 50257, 48),
        ),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result["flops"], indent=1))
    print("parameters", result["parameters"])


if __name__ == "__main__":
    main()
