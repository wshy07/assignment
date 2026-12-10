"""运行 M5 的探索性试跑（150 步、500 步日程前缀）并汇总到 report/data/m5_trials.json。

用法：python scripts/m5_trials.py
四个试跑并行执行（每个 8 线程），只比较验证 loss，不用其墙钟时间做性能结论。
"""

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAMES = {
    "base": ("baseline", "无改动"),
    "lr2": ("lr2", "αmax 1e-3 → 2e-3"),
    "nope": ("nope", "关闭 RoPE（use_rope=False）"),
    "tie": ("tie", "共享输入/输出 embedding（tie_embeddings=True）"),
}


def main():
    python = sys.executable
    processes = []
    start = time.perf_counter()
    for key in NAMES:
        out = ROOT / "var" / f"m5_trial_{key}"
        if (out / "summary.json").exists():
            print(f"复用 {out}")
            continue
        log = (ROOT / "var" / f"m5_trial_{key}.log").open("w", encoding="utf-8")
        process = subprocess.Popen(
            [python, "-m", "lab_tools.train",
             "--config", f"configs/m5_trial_{key}.json",
             "--data", "var/tinystories_data",
             "--out", str(out.relative_to(ROOT)),
             "--device", "cpu"],
            cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
        )
        processes.append((key, process, log))
    for key, process, log in processes:
        code = process.wait()
        log.close()
        print(f"{key}: exit {code}")

    runs = []
    for key, (short, change) in NAMES.items():
        summary_path = ROOT / "var" / f"m5_trial_{key}" / "summary.json"
        if not summary_path.exists():
            continue
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        runs.append({
            "name": short,
            "change": change,
            "steps": summary["step"],
            "tokens": summary["tokens"],
            "val_loss": summary["val_loss"],
            "seconds": summary["wall_seconds"],
            "status": summary["status"],
        })
    baseline = next((r["val_loss"] for r in runs if r["name"] == "baseline"), None)
    for item in runs:
        if baseline is not None:
            item["verdict"] = "基线" if item["name"] == "baseline" else (
                f"{'优于' if item['val_loss'] < baseline else '差于'}基线 "
                f"{abs(item['val_loss'] - baseline):.4f}"
            )
    payload = {"wall_seconds_total": time.perf_counter() - start, "runs": runs}
    target = ROOT / "report" / "data" / "m5_trials.json"
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
