"""实验主循环：样本 × 策略 → 调模型 → 打分 → 逐条写 JSONL。

两个设计要点：
1. **逐条 flush**：跑 50 题可能要好几分钟，中途断了不会全丢。
2. **断点续跑**：启动时读已有结果，跳过 (sample_id, strategy) 已完成的对。
   这样 API 报错或额度用完时，修好后重跑同一条命令即可。
"""

from __future__ import annotations

import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

from .config import Config
from .data import Sample
from .metrics import exact_match, normalize, token_f1
from .strategies import build_messages


def _load_done(path: Path) -> set[str]:
    done: set[str] = set()
    if not path.exists():
        return done
    with path.open(encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
                done.add(f"{rec['sample_id']}::{rec['strategy']}")
            except (json.JSONDecodeError, KeyError):
                continue
    return done


def run_experiment(
    samples: list[Sample],
    strategy_names: list[str],
    cfg: Config,
    llm,
    out_path: str | Path,
    limit: int | None = None,
) -> list[dict]:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = _load_done(out)
    records: list[dict] = []
    total = len(samples[:limit]) * len(strategy_names)
    step = 0

    with out.open("a", encoding="utf-8") as f:
        for sample in samples[:limit]:
            for name in strategy_names:
                key = f"{sample.id}::{name}"
                if key in done:
                    continue
                step += 1
                started = time.perf_counter()
                try:
                    messages, aux_tokens = build_messages(name, sample, cfg, llm)
                    pred, usage = llm.complete(messages)
                    error = None
                except Exception as exc:  # noqa: BLE001 - 单条失败不应该中断整轮实验
                    pred, usage, aux_tokens, error = "", {}, 0, str(exc)

                latency = time.perf_counter() - started
                record = {
                    "sample_id": sample.id,
                    "strategy": name,
                    "qtype": sample.qtype,
                    "n_turns": len(sample.conversation),
                    "question": sample.question,
                    "gold": sample.answer,
                    "pred": pred,
                    "em": exact_match(pred, sample.answer),
                    "f1": token_f1(pred, sample.answer),
                    "prompt_tokens": usage.get("prompt_tokens", 0),
                    "completion_tokens": usage.get("completion_tokens", 0),
                    "aux_prompt_tokens": aux_tokens,
                    "total_input_tokens": usage.get("prompt_tokens", 0) + aux_tokens,
                    "latency_s": round(latency, 3),
                    "provider": cfg.provider,
                    "model": cfg.model,
                    "error": error,
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()
                records.append(record)

                status = "ERR" if error else f"em={record['em']:.0f} f1={record['f1']:.2f}"
                print(f"[{step}/{total}] {sample.id} {name}: {status} tokens={record['total_input_tokens']}")
                if cfg.request_interval > 0:
                    time.sleep(cfg.request_interval)

    return records


def _contains_gold(pred: str, gold: str) -> float:
    """宽松匹配：标准答案作为子串出现在预测里。

    用来把「答对但啰嗦」和「答错」分开，例如 gold="400"、pred="400 dollars"。
    不是主指标，只用于错误归因。
    """
    g = normalize(gold)
    return float(bool(g) and g in normalize(pred))


def summarize_records(records: list[dict]) -> dict[str, dict]:
    """按策略聚合成一张表需要的数字。"""
    by_strategy: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        by_strategy[rec["strategy"]].append(rec)

    table: dict[str, dict] = {}
    for name, rows in sorted(by_strategy.items()):
        ok = [r for r in rows if not r.get("error")]
        table[name] = {
            "n": len(rows),
            "errors": len(rows) - len(ok),
            "em": statistics.mean(r["em"] for r in ok) if ok else 0.0,
            "em_relaxed": statistics.mean(_contains_gold(r["pred"], r["gold"]) for r in ok) if ok else 0.0,
            "f1": statistics.mean(r["f1"] for r in ok) if ok else 0.0,
            "input_tokens": statistics.mean(r["total_input_tokens"] for r in ok) if ok else 0.0,
            "latency_s": statistics.mean(r["latency_s"] for r in ok) if ok else 0.0,
        }
    return table
