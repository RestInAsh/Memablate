"""三种记忆策略：把「一段历史对话 + 一个问题」变成发给模型的 messages。

这是整个实验的自变量。三个函数签名一致：
    builder(sample, cfg, llm) -> (messages, extra_prompt_tokens)

`extra_prompt_tokens` 是这个策略为了让历史变短而额外花掉的钱
（目前只有 summary 会调用模型写摘要，所以只有它非零）。
"""

from __future__ import annotations

import math
import re
from collections import Counter

from .config import Config
from .data import Sample

SYSTEM_PROMPT = (
    "You are a helpful assistant with access to the conversation history. "
    "Answer the final question using only that history. "
    "Reply with a short answer (a few words), no explanation. "
    'If the answer is not in the history, reply "unknown".'
)

QA_TEMPLATE = "Question: {question}\nAnswer:"

SUMMARY_PROMPT = (
    "Summarize the conversation below in under 120 words. "
    "Keep every name, date, number, place and personal preference verbatim. "
    "Do not add information.\n\nConversation:\n{transcript}"
)


# ---------------------------------------------------------------- 工具函数

def format_transcript(turns: list[dict]) -> str:
    """把对话渲染成纯文本，用于摘要或检索片段。"""
    lines = []
    for t in turns:
        who = "User" if t["role"] == "user" else "Assistant"
        lines.append(f"{who}: {t['content']}")
    return "\n".join(lines)


def _tokenize(text: str) -> list[str]:
    """BM25 用的极简分词：英文数字按词切。"""
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25:
    """一个够用的 BM25 实现（不引入 rank_bm25 依赖）。"""

    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.docs = [_tokenize(d) for d in docs]
        self.k1, self.b = k1, b
        self.n = len(self.docs)
        self.avgdl = sum(len(d) for d in self.docs) / max(1, self.n)
        self.tf = [Counter(d) for d in self.docs]
        df = Counter()
        for d in self.docs:
            df.update(set(d))
        self.idf = {t: math.log(1 + (self.n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def scores(self, query: str) -> list[float]:
        q_tokens = _tokenize(query)
        out = []
        for i in range(self.n):
            dl = len(self.docs[i]) or 1
            score = 0.0
            for token in q_tokens:
                f = self.tf[i].get(token, 0)
                if f == 0:
                    continue
                score += self.idf.get(token, 0.0) * f * (self.k1 + 1) / (
                    f + self.k1 * (1 - self.b + self.b * dl / max(1.0, self.avgdl))
                )
            out.append(score)
        return out


def _qa_message(sample: Sample) -> dict:
    return {"role": "user", "content": QA_TEMPLATE.format(question=sample.question)}


# ---------------------------------------------------------------- 策略一：全量

def build_full(sample: Sample, cfg: Config, llm) -> tuple[list[dict], int]:
    """把所有历史原封不动放进 prompt。"""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(sample.conversation)
    messages.append(_qa_message(sample))
    return messages, 0


# ---------------------------------------------------------------- 策略二：摘要

def build_summary(sample: Sample, cfg: Config, llm) -> tuple[list[dict], int]:
    """最近 N 条原文 + 更早内容的滚动摘要。"""
    turns = sample.conversation
    recent = turns[-cfg.recent_turns :]
    older = turns[: -cfg.recent_turns] if cfg.recent_turns > 0 else turns

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    extra_tokens = 0

    if older:
        summary, usage = llm.complete(
            [{"role": "user", "content": SUMMARY_PROMPT.format(transcript=format_transcript(older))}],
            max_tokens=200,
        )
        extra_tokens = usage.get("prompt_tokens", 0)
        messages.append(
            {"role": "system", "content": "Summary of the earlier conversation:\n" + summary}
        )

    messages.extend(recent)
    messages.append(_qa_message(sample))
    return messages, extra_tokens


# ---------------------------------------------------------------- 策略三：检索

def build_retrieval(sample: Sample, cfg: Config, llm) -> tuple[list[dict], int]:
    """历史切成小块，用问题做 BM25 检索，只保留 top-k 块。"""
    turns = sample.conversation
    chunks = [turns[i : i + cfg.chunk_size] for i in range(0, len(turns), cfg.chunk_size)]
    if not chunks:
        return [{"role": "system", "content": SYSTEM_PROMPT}, _qa_message(sample)], 0

    texts = [format_transcript(c) for c in chunks]
    scores = BM25(texts).scores(sample.question)
    top = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)[: cfg.top_k]
    top = sorted(top)  # 按原始时间顺序拼接，读起来更像上下文

    excerpts = "\n\n".join(f"[excerpt {rank + 1}]\n{texts[i]}" for rank, i in enumerate(top))
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "system", "content": "Relevant excerpts from the conversation:\n" + excerpts},
        _qa_message(sample),
    ]
    return messages, 0


STRATEGIES = {
    "full": build_full,
    "summary": build_summary,
    "retrieval": build_retrieval,
}


def build_messages(name: str, sample: Sample, cfg: Config, llm) -> tuple[list[dict], int]:
    if name not in STRATEGIES:
        raise ValueError(f"未知策略: {name}，可选 {list(STRATEGIES)}")
    return STRATEGIES[name](sample, cfg, llm)
