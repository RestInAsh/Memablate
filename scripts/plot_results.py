"""把 results/*.jsonl 汇总成表格和两张图。

用法：
    python scripts/plot_results.py --results results/run.jsonl --outdir results
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 不弹窗，直接存文件
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from memablate.metrics import normalize  # noqa: E402


def load(path: str | Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return [r for r in rows if not r.get("error")]


def summarize(rows: list[dict]) -> dict[str, dict]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        grouped[r["strategy"]].append(r)
    return {
        name: {
            "n": len(rs),
            "em": statistics.mean(r["em"] for r in rs),
            "em_relaxed": statistics.mean(
                float(bool(normalize(r["gold"])) and normalize(r["gold"]) in normalize(r["pred"])) for r in rs
            ),
            "f1": statistics.mean(r["f1"] for r in rs),
            "tokens": statistics.mean(r["total_input_tokens"] for r in rs),
            "latency": statistics.mean(r["latency_s"] for r in rs),
        }
        for name, rs in grouped.items()
    }


def plot_accuracy_vs_tokens(table: dict[str, dict], outdir: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for name, row in table.items():
        ax.scatter(row["tokens"], row["em"], s=80, label=name)
        ax.annotate(name, (row["tokens"], row["em"]), textcoords="offset points", xytext=(6, 6))
    ax.set_xlabel("Average input tokens per question")
    ax.set_ylabel("Exact Match")
    ax.set_title("Accuracy vs. token cost")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(outdir / "accuracy_vs_tokens.png", dpi=150)
    plt.close(fig)


def plot_by_type(rows: list[dict], outdir: Path) -> None:
    cells: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        cells[r["qtype"]][r["strategy"]].append(r["em"])

    qtypes = sorted(cells)
    strategies = sorted({r["strategy"] for r in rows})
    width = 0.8 / max(1, len(strategies))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, strategy in enumerate(strategies):
        values = [statistics.mean(cells[q][strategy]) if cells[q][strategy] else 0 for q in qtypes]
        xs = [j + i * width for j in range(len(qtypes))]
        ax.bar(xs, values, width=width, label=strategy)
    ax.set_xticks([j + width * (len(strategies) - 1) / 2 for j in range(len(qtypes))])
    ax.set_xticklabels(qtypes)
    ax.set_ylabel("Exact Match")
    ax.set_title("Exact Match by question type")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(outdir / "em_by_qtype.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results/run.jsonl")
    parser.add_argument("--outdir", default="results")
    args = parser.parse_args()

    rows = load(args.results)
    if not rows:
        raise SystemExit("没有可用结果（可能全部是 error）")
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    table = summarize(rows)
    print(f"{'strategy':<10}{'n':>5}{'EM':>7}{'EM_r':>7}{'F1':>7}{'tokens':>8}{'lat_s':>7}")
    print("-" * 51)
    for name, row in table.items():
        print(f"{name:<10}{row['n']:>5}{row['em']:>7.3f}{row['em_relaxed']:>7.3f}"
              f"{row['f1']:>7.3f}{row['tokens']:>8.0f}{row['latency']:>7.2f}")

    plot_accuracy_vs_tokens(table, outdir)
    plot_by_type(rows, outdir)
    print(f"\n图已保存到 {outdir}/accuracy_vs_tokens.png 和 {outdir}/em_by_qtype.png")


if __name__ == "__main__":
    main()
