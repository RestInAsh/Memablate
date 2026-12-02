"""命令行入口：

    python -m memablate run    --data data/synthetic.jsonl --limit 10
    python -m memablate report --results results/pilot.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .config import Config
from .data import load_dataset
from .llm import build_llm
from .runner import run_experiment, summarize_records


def _load_dotenv(path: str = ".env") -> None:
    """极简 .env 读取，避免再装一个依赖。已存在的环境变量优先。"""
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


def _cmd_run(args: argparse.Namespace) -> None:
    cfg = Config.from_env()
    # 命令行参数覆盖环境变量
    if args.provider:
        cfg.provider = args.provider
    if args.model:
        cfg.model = args.model

    samples = load_dataset(args.data, args.format)
    strategy_names = [s.strip() for s in args.strategies.split(",") if s.strip()]

    print(f"数据: {len(samples)} 条 | 策略: {strategy_names} | provider: {cfg.provider} | model: {cfg.model}")
    llm = build_llm(cfg)
    records = run_experiment(samples, strategy_names, cfg, llm, args.out, limit=args.limit)
    print(f"\n本次新增 {len(records)} 条，写入 {args.out}")


def _cmd_report(args: argparse.Namespace) -> None:
    path = Path(args.results)
    if not path.exists():
        sys.exit(f"结果文件不存在: {path}")
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    table = summarize_records(records)

    print(f"{'strategy':<10}{'n':>5}{'err':>5}{'EM':>7}{'EM_r':>7}{'F1':>7}{'in_tok':>8}{'lat_s':>7}")
    print("-" * 56)
    for name, row in table.items():
        print(
            f"{name:<10}{row['n']:>5}{row['errors']:>5}{row['em']:>7.3f}{row['em_relaxed']:>7.3f}"
            f"{row['f1']:>7.3f}{row['input_tokens']:>8.0f}{row['latency_s']:>7.2f}"
        )
    print("注：EM_r 是宽松匹配（标准答案是预测的子串），两者差距 = 格式导致的假阴性。")

    # 按问题类型再切一刀，方便写讨论
    print("\n按题型：")
    by_type: dict[str, dict[str, list[dict]]] = {}
    for rec in records:
        if rec.get("error"):
            continue
        by_type.setdefault(rec["qtype"], {}).setdefault(rec["strategy"], []).append(rec)
    for qtype, per_strategy in sorted(by_type.items()):
        cells = "  ".join(
            f"{name}:EM={sum(r['em'] for r in rows) / len(rows):.2f}"
            for name, rows in sorted(per_strategy.items())
        )
        print(f"  {qtype:<12}{cells}")


def main() -> None:
    _load_dotenv()
    parser = argparse.ArgumentParser(prog="memablate", description="长对话记忆策略消融实验")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="跑实验")
    p_run.add_argument("--data", default="data/synthetic.jsonl")
    p_run.add_argument("--format", default="auto", choices=["auto", "jsonl", "locomo"])
    p_run.add_argument("--strategies", default="full,summary,retrieval")
    p_run.add_argument("--limit", type=int, default=None, help="只跑前 N 条样本")
    p_run.add_argument("--provider", default=None, choices=["mock", "zhipu"])
    p_run.add_argument("--model", default=None)
    p_run.add_argument("--out", default="results/run.jsonl")
    p_run.set_defaults(func=_cmd_run)

    p_report = sub.add_parser("report", help="汇总已有结果")
    p_report.add_argument("--results", default="results/run.jsonl")
    p_report.set_defaults(func=_cmd_report)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
