"""模型客户端。

真实调用走智谱的 OpenAI 兼容接口（/chat/completions），只用 requests，不引入 SDK，
这样依赖最少、出问题时也容易看清请求体。

`MockLLM` 不联网，只用来验证「数据 → 策略 → 打分 → 落盘」这条链路是否通。
它的输出没有任何学术意义。
"""

from __future__ import annotations

import time

import requests

from .config import Config


class LLMError(RuntimeError):
    """调用模型失败（网络、鉴权、限流等）。"""


def estimate_tokens(text: str) -> int:
    """粗略 token 估算，仅用于 mock 模式和兜底。

    真实调用应该用 API 返回的 usage，那才是计费口径。
    """
    return max(1, len(text) // 4)


class MockLLM:
    """假模型：把最后一条 user 消息截断回显，保证流程可跑通。"""

    name = "mock"

    def complete(self, messages: list[dict], max_tokens: int | None = None) -> tuple[str, dict]:
        last = messages[-1]["content"]
        text = "[MOCK] " + last[:80]
        prompt_tokens = sum(estimate_tokens(m["content"]) for m in messages)
        return text, {"prompt_tokens": prompt_tokens, "completion_tokens": estimate_tokens(text)}


class ZhipuLLM:
    """智谱 OpenAI 兼容客户端，带简单的重试。"""

    name = "zhipu"

    def __init__(self, cfg: Config):
        if not cfg.api_key:
            raise LLMError("缺少 ZHIPU_API_KEY：请在 .env 或环境变量里配置")
        self.cfg = cfg

    def complete(self, messages: list[dict], max_tokens: int | None = None) -> tuple[str, dict]:
        url = self.cfg.base_url.rstrip("/") + "/chat/completions"
        payload = {
            "model": self.cfg.model,
            "messages": messages,
            "temperature": self.cfg.temperature,
            "max_tokens": max_tokens or self.cfg.max_tokens,
            "stream": False,
        }
        headers = {
            "Authorization": f"Bearer {self.cfg.api_key}",
            "Content-Type": "application/json",
        }

        last_error: Exception | None = None
        for attempt in range(3):
            try:
                resp = requests.post(url, json=payload, headers=headers, timeout=120)
                # 429/5xx 值得重试，4xx（除限流）直接报错
                if resp.status_code == 429 or resp.status_code >= 500:
                    raise LLMError(f"HTTP {resp.status_code}: {resp.text[:200]}")
                resp.raise_for_status()
                data = resp.json()
                text = data["choices"][0]["message"]["content"] or ""
                usage = data.get("usage") or {}
                return text.strip(), {
                    "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                    "completion_tokens": int(usage.get("completion_tokens", 0)),
                }
            except Exception as exc:  # noqa: BLE001 - 这里就是要兜住所有网络异常
                last_error = exc
                if attempt < 2:
                    time.sleep(2 ** attempt)
        raise LLMError(f"调用模型失败：{last_error}")


def build_llm(cfg: Config):
    """根据配置返回客户端。"""
    if cfg.provider == "mock":
        return MockLLM()
    if cfg.provider == "zhipu":
        return ZhipuLLM(cfg)
    raise ValueError(f"未知 provider: {cfg.provider}（可选 mock / zhipu）")
