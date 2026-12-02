"""数据加载。

统一的数据结构只有一种：一条样本 = 一段历史对话 + 一个问题 + 标准答案。

支持两种输入：
1. 本项目自己的 JSONL（每行一条，见 README）
2. LoCoMo 的 locomo10.json（长对话记忆评测集）
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Sample:
    id: str
    conversation: list[dict]      # [{"role": "user"/"assistant", "content": "..."}]
    question: str
    answer: str
    qtype: str = "unknown"
    meta: dict = field(default_factory=dict)


# LoCoMo 的 category 编号含义
LOCOMO_CATEGORY = {
    1: "multi-hop",
    2: "temporal",
    3: "open-domain",
    4: "single-hop",
    5: "adversarial",
}


def _to_answer(value) -> str:
    """答案可能是 int / list / None，统一成字符串。"""
    if value is None:
        return ""
    if isinstance(value, list):
        return "; ".join(str(v) for v in value)
    return str(value).strip()


def load_jsonl(path: str | Path) -> list[Sample]:
    """读本项目格式的 JSONL。"""
    samples: list[Sample] = []
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            conv = row["conversation"]
            # 允许写成 {"speaker": ..., "text": ...} 的形式
            turns = [
                {
                    "role": t.get("role") or ("user" if t.get("speaker") == "user" else "assistant"),
                    "content": t.get("content", t.get("text", "")),
                }
                for t in conv
            ]
            samples.append(
                Sample(
                    id=str(row.get("id", f"line{line_no}")),
                    conversation=turns,
                    question=row["question"],
                    answer=_to_answer(row["answer"]),
                    qtype=row.get("qtype", row.get("type", "unknown")),
                    meta=row.get("meta", {}),
                )
            )
    return samples


def _ordered_session_keys(conversation: dict) -> list[str]:
    """按 session 编号排序，避免 session_10 排到 session_2 前面。"""
    keys = [k for k in conversation if re.fullmatch(r"session_\d+", k)]
    return sorted(keys, key=lambda k: int(k.split("_")[1]))


def load_locomo(path: str | Path, max_samples: int | None = None) -> list[Sample]:
    """读 LoCoMo 的 locomo10.json。

    每个 QA 变成一条样本，历史对话是该 QA 之前的所有 session。
    speaker_a 映射成 user，speaker_b 映射成 assistant。
    """
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)

    samples: list[Sample] = []
    for item in raw:
        conv_id = item.get("sample_id", f"conv{len(samples)}")
        conv = item.get("conversation", {})
        turns: list[dict] = []

        for key in _ordered_session_keys(conv):
            date_time = conv.get(f"{key}_date_time", "")
            if date_time:
                # 把 session 时间作为一条上下文，帮助回答时间类问题
                turns.append({"role": "user", "content": f"[{key} happened at {date_time}]"})
            for t in conv[key]:
                speaker = t.get("speaker", "")
                text = t.get("text", "")
                if t.get("blip_caption"):
                    text += f" (shared an image: {t['blip_caption']})"
                role = "assistant" if speaker == conv.get("speaker_b") else "user"
                turns.append({"role": role, "content": text})

        for qi, qa in enumerate(item.get("qa", [])):
            answer = _to_answer(qa.get("answer"))
            if not answer:
                continue
            samples.append(
                Sample(
                    id=f"{conv_id}_{qi}",
                    conversation=turns,
                    question=qa.get("question", ""),
                    answer=answer,
                    qtype=LOCOMO_CATEGORY.get(qa.get("category"), "unknown"),
                    meta={"evidence": qa.get("evidence", [])},
                )
            )
            if max_samples and len(samples) >= max_samples:
                return samples
    return samples


def load_dataset(path: str | Path, fmt: str = "auto") -> list[Sample]:
    """按扩展名 / 显式参数选择 loader。"""
    p = Path(path)
    if fmt == "auto":
        fmt = "locomo" if p.name.startswith("locomo") else "jsonl"
    if fmt == "locomo":
        return load_locomo(p)
    if fmt == "jsonl":
        return load_jsonl(p)
    raise ValueError(f"未知数据格式: {fmt}")
