import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt


def load_metrics(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def as_percent(v):
    if v is None:
        return None
    return float(v) * 100.0


def main() -> None:
    parser = argparse.ArgumentParser(description="将 NL2SQL 指标绘制为 PNG 图像。")
    parser.add_argument("--metrics_file", type=Path, required=True)
    parser.add_argument("--output_png", type=Path, required=True)
    args = parser.parse_args()

    data = load_metrics(args.metrics_file)
    summary = data.get("summary", {})
    by_diff = data.get("by_difficulty", {})

    metric_order = ["exact_match", "valid_sql_rate", "token_f1", "execution_accuracy"]
    metric_names = {
        "exact_match": "精确匹配 (Exact Match)",
        "valid_sql_rate": "可解析 SQL 比例",
        "token_f1": "词级 F1 (Token F1)",
        "execution_accuracy": "执行准确率 (Execution Acc)",
    }
    xs: List[str] = []
    ys: List[float] = []
    for key in metric_order:
        v = as_percent(summary.get(key))
        if v is not None:
            xs.append(metric_names[key])
            ys.append(v)

    has_diff = len(by_diff) > 0
    if has_diff:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        ax0, ax1 = axes
    else:
        fig, ax0 = plt.subplots(1, 1, figsize=(7, 5))
        ax1 = None

    ax0.bar(xs, ys)
    ax0.set_ylim(0, 100)
    ax0.set_ylabel("百分比")
    ax0.set_title("总体指标")
    for i, v in enumerate(ys):
        ax0.text(i, min(v + 1, 99), f"{v:.1f}", ha="center", va="bottom", fontsize=9)

    if ax1 is not None:
        diffs = []
        em_vals = []
        f1_vals = []
        for diff in ["simple", "moderate", "challenging", "unknown"]:
            if diff in by_diff:
                diffs.append(diff)
                em_vals.append(as_percent(by_diff[diff].get("exact_match")) or 0.0)
                f1_vals.append(as_percent(by_diff[diff].get("token_f1")) or 0.0)

        x = list(range(len(diffs)))
        width = 0.35
        ax1.bar([i - width / 2 for i in x], em_vals, width=width, label="Exact Match")
        ax1.bar([i + width / 2 for i in x], f1_vals, width=width, label="Token F1")
        ax1.set_xticks(x)
        ax1.set_xticklabels(diffs)
        ax1.set_ylim(0, 100)
        ax1.set_ylabel("百分比")
        ax1.set_title("按难度分组")
        ax1.legend()

    fig.suptitle("NL2SQL 评估结果总览")
    fig.tight_layout()
    args.output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output_png, dpi=200)
    print(f"已保存图像：{args.output_png}")


if __name__ == "__main__":
    main()
