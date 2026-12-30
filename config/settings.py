"""项目运行参数。

所有可调参数集中在这里，既支持通过环境变量 / .env 覆盖，
也支持在测试中直接构造 ``Settings(...)`` 做隔离。
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


@dataclass
class Settings:
    """Agent 运行配置。"""

    # 通义千问（DashScope）配置：必须提供 DASHSCOPE_API_KEY
    dashscope_api_key: str = ""
    dashscope_model: str = "qwen-plus"

    # 短期上下文管理（只统计“历史消息 + 摘要”的预算，不含系统提示与工具 schema）
    max_context_tokens: int = 600
    max_history_messages: int = 10
    keep_recent_messages: int = 4

    # 输入 / 输出长度保护
    max_input_chars: int = 300
    max_reply_chars: int = 220

    # ReAct 最多调用工具次数，防止模型陷入工具死循环
    max_tool_calls: int = 3
    # 后置反思校验失败后，最多“重新生成”的次数
    max_reflection_retries: int = 2
    # 是否启用 LLM-as-a-judge 做后置语义校验（确定性规则始终开启）
    enable_llm_reflection: bool = True
    # 终端是否打印每轮的状态轨迹，方便调试观察
    show_trace: bool = True

    data_dir: Path = PROJECT_ROOT / "data"
    knowledge_path: Path = PROJECT_ROOT / "rag" / "plot_knowledge.json"

    @property
    def memory_dir(self) -> Path:
        return Path(self.data_dir) / "long_term_memory"

    def require_api_key(self) -> str:
        """返回可用的 DashScope API Key；缺失时给出明确的配置指引。"""
        api_key = (self.dashscope_api_key or "").strip()
        if not api_key:
            raise ValueError(
                "未配置 DASHSCOPE_API_KEY：请复制 .env.example 为 .env 并填入 Key，"
                "或直接在环境变量中设置 DASHSCOPE_API_KEY。"
            )
        return api_key


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"环境变量 {name} 必须是整数，当前值：{raw!r}") from exc


def load_settings() -> Settings:
    """从环境变量加载配置。"""
    data_dir = Path(os.getenv("DATA_DIR", str(PROJECT_ROOT / "data"))).expanduser()
    knowledge_path = Path(
        os.getenv("KNOWLEDGE_PATH", str(PROJECT_ROOT / "rag" / "plot_knowledge.json"))
    ).expanduser()
    return Settings(
        dashscope_api_key=os.getenv("DASHSCOPE_API_KEY", ""),
        dashscope_model=os.getenv("DASHSCOPE_MODEL", "qwen-plus"),
        max_context_tokens=_env_int("MAX_CONTEXT_TOKENS", 600),
        max_history_messages=_env_int("MAX_HISTORY_MESSAGES", 10),
        keep_recent_messages=_env_int("KEEP_RECENT_MESSAGES", 4),
        max_input_chars=_env_int("MAX_INPUT_CHARS", 300),
        max_reply_chars=_env_int("MAX_REPLY_CHARS", 220),
        max_tool_calls=_env_int("MAX_TOOL_CALLS", 3),
        max_reflection_retries=_env_int("MAX_REFLECTION_RETRIES", 2),
        enable_llm_reflection=_env_bool("ENABLE_LLM_REFLECTION", True),
        show_trace=_env_bool("NPC_SHOW_TRACE", True),
        data_dir=data_dir,
        knowledge_path=knowledge_path,
    )
