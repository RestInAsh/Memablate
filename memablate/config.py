"""全局配置。

所有参数都可以用环境变量覆盖，这样「跑实验用的参数」和「代码」分开，
复现时只需要记录环境变量 + 随机种子。
"""

from __future__ import annotations

import os
from dataclasses import dataclass

ZHIPU_BASE_URL = "https://open.bigmodel.cn/api/paas/v4"


@dataclass
class Config:
    # 模型
    provider: str = "mock"          # "mock"（不联网）或 "zhipu"
    model: str = "glm-4-flash"
    api_key: str = ""
    base_url: str = ZHIPU_BASE_URL
    temperature: float = 0.0
    max_tokens: int = 256

    # summary 策略：保留最近多少条原始对话（注意单位是「条」，不是轮）
    recent_turns: int = 6
    # retrieval 策略：每个块多少条对话、取回多少个块
    chunk_size: int = 4
    top_k: int = 3

    # 两次请求之间的间隔（秒），避免免费额度被限流
    request_interval: float = 0.0

    @classmethod
    def from_env(cls) -> "Config":
        """从环境变量构造配置；缺省时用上面的默认值。"""
        return cls(
            provider=os.getenv("MEMABLATE_PROVIDER", "mock"),
            model=os.getenv("MEMABLATE_MODEL", "glm-4-flash"),
            api_key=os.getenv("ZHIPU_API_KEY", ""),
            base_url=os.getenv("MEMABLATE_BASE_URL", ZHIPU_BASE_URL),
            temperature=float(os.getenv("MEMABLATE_TEMPERATURE", "0")),
            max_tokens=int(os.getenv("MEMABLATE_MAX_TOKENS", "256")),
            recent_turns=int(os.getenv("MEMABLATE_RECENT_TURNS", "6")),
            chunk_size=int(os.getenv("MEMABLATE_CHUNK_SIZE", "4")),
            top_k=int(os.getenv("MEMABLATE_TOP_K", "3")),
            request_interval=float(os.getenv("MEMABLATE_REQUEST_INTERVAL", "0")),
        )
