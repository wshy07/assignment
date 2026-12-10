"""生成报告所需的图表（PNG）。读取 var/ 下的真实运行记录，不伪造数据。

用法：python scripts/make_charts.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "figure.dpi": 160,
        "savefig.dpi": 160,
        "font.size": 9,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.autolayout": True,
    }
)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_metrics(path):
    return [json.loads(s) for s in Path(path).read_text(encoding="utf-8").splitlines() if s.strip()]


def m3_charts():
    data = read_json(ROOT / "var/m3/toy_results.json")
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    for lr, losses in data["sgd"].items():
        values = [v if isinstance(v, (int, float)) else float("nan") for v in losses]
        ax.plot(range(len(values)), values, marker="o", ms=3, label=f"lr={lr}")
    ax.set_yscale("log")
    ax.set_xlabel("step")
    ax.set_ylabel("loss (log scale)")
    ax.set_title("SGD on quadratic toy objective")
    ax.legend(fontsize=7, frameon=False)
    fig.savefig(FIG / "m3_sgd.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    ax.plot(range(len(data["adamw"])), data["adamw"], color="#2563eb")
    ax.set_xlabel("step")
    ax.set_ylabel("loss")
    ax.set_title("AdamW toy regression (lr=0.05)")
    fig.savefig(FIG / "m3_adamw.png")
    plt.close(fig)

    schedule = data["schedule"]
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    ax.plot(range(len(schedule)), schedule, color="#059669")
    ax.set_xlabel("step")
    ax.set_ylabel("learning rate")
    ax.set_title("warmup + cosine schedule (Tw=10, Tc=100)")
    fig.savefig(FIG / "m3_schedule.png")
    plt.close(fig)


def m4_charts():
    path = ROOT / "var/m4_pilot/metrics.jsonl"
    if not path.exists():
        return
    rows = read_metrics(path)
    train = [(r["tokens"], r["train_loss"]) for r in rows if "train_loss" in r]
    valid = [(r["tokens"], r["val_loss"]) for r in rows if "val_loss" in r]
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    ax.plot(*zip(*train), lw=1.0, color="#94a3b8", label="train (per step)")
    ax.plot(*zip(*valid), marker="o", ms=3.5, color="#2563eb", label="validation")
    ax.set_xlabel("training tokens")
    ax.set_ylabel("cross-entropy loss")
    ax.set_title("M4 pilot: TinyStories, 4.10M tokens")
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(FIG / "m4_pilot_curve.png")
    plt.close(fig)


def m5_charts():
    runs = []
    for name, label, color in (
        ("m5_baseline", "baseline", "#2563eb"),
        ("m5_candidate", "candidate", "#dc2626"),
    ):
        path = ROOT / "var" / name / "metrics.jsonl"
        if path.exists():
            rows = read_metrics(path)
            runs.append((label, color, rows))
    if not runs:
        return
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    for label, color, rows in runs:
        points = [(r["tokens"], r["val_loss"]) for r in rows if "val_loss" in r]
        ax.plot(*zip(*points), marker="o", ms=3.5, color=color, label=label)
    ax.set_xlabel("training tokens")
    ax.set_ylabel("validation loss")
    ax.set_title("M5: validation loss vs training tokens")
    ax.legend(frameon=False)
    fig.savefig(FIG / "m5_tokens.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    for label, color, rows in runs:
        points = [(r["wall_seconds"], r["val_loss"]) for r in rows if "val_loss" in r]
        ax.plot(*zip(*points), marker="o", ms=3.5, color=color, label=label)
    ax.set_xlabel("wall-clock seconds (single run, 16 CPU threads)")
    ax.set_ylabel("validation loss")
    ax.set_title("M5: validation loss vs wall time")
    ax.legend(frameon=False)
    fig.savefig(FIG / "m5_time.png")
    plt.close(fig)


def m5_trial_chart():
    trials = []
    for path in sorted((ROOT / "var").glob("m5_trial_*/metrics.jsonl")):
        rows = read_metrics(path)
        points = [(r["tokens"], r["val_loss"]) for r in rows if "val_loss" in r]
        if points:
            trials.append((path.parent.name.replace("m5_trial_", ""), points))
    if not trials:
        return
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    for label, points in trials:
        ax.plot(*zip(*points), marker="o", ms=3.5, label=label)
    ax.set_yscale("log")
    ax.set_xlabel("training tokens")
    ax.set_ylabel("validation loss (log scale)")
    ax.set_title("M5 exploratory trials (150 steps, prefix of 500-step schedule)")
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(FIG / "m5_trials.png")
    plt.close(fig)


def m1_chart():
    path = ROOT / "report" / "data" / "m1_stats.json"
    if not path.exists():
        return
    stats = read_json(path)
    summary = stats["corpus"] if "corpus" in stats else stats
    labels = list(summary["compression"].keys())
    values = [summary["compression"][k] for k in labels]
    fig, ax = plt.subplots(figsize=(4.8, 2.6))
    ax.bar(labels, values, color="#0891b2")
    ax.set_ylabel("UTF-8 bytes per token")
    ax.set_title("Compression of the trained 10K vocabulary")
    fig.savefig(FIG / "m1_compression.png")
    plt.close(fig)


if __name__ == "__main__":
    m3_charts()
    m4_charts()
    m5_charts()
    m5_trial_chart()
    m1_chart()
    print("figures written to", FIG)
