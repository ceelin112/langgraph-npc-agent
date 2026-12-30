"""短期记忆 & 上下文窗口管理。

短期记忆就是 State.messages 里的“本次会话对话历史”。
每次调用 LLM 前，ContextManager 会检查：
1. 消息条数是否超过 max_history_messages；
2. “历史消息 + 摘要”的估算 token 是否超过 max_context_tokens。

任一超限就触发两层压缩：
- 滑动窗口：只保留最近 keep_recent_messages 条原文；
- 摘要压缩：更早的消息交给 summarizer（默认用通义千问生成摘要，异常时降级为规则摘要）压成 context_summary。

说明：token 数用轻量启发式估算（中文约 1 字 1 token，英文按词），
好处是零依赖、无网络；真实生产可换成 ChatTongyi 对应的 tokenizer 精确计数。
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Optional

from state_schema import ChatMessage

_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
_ASCII_WORD_RE = re.compile(r"[A-Za-z0-9]+")
_PUNCT_RE = re.compile(r"[，。！？；：、“”‘’（）《》…,.!?;:()\-]")
_MESSAGE_OVERHEAD_TOKENS = 3

Summarizer = Callable[[list[ChatMessage], str], str]


def estimate_tokens(text: str) -> int:
    """轻量 token 估算：中文按字，英文/数字按词，标点折半。"""
    if not text:
        return 0
    cjk_count = len(_CJK_RE.findall(text))
    without_cjk = _CJK_RE.sub("", text)
    ascii_words = len(_ASCII_WORD_RE.findall(without_cjk))
    punctuation = len(_PUNCT_RE.findall(without_cjk))
    return cjk_count + ascii_words + (punctuation + 1) // 2 + 1


def conversation_tokens(messages: list[ChatMessage], summary: str = "") -> int:
    """统计“摘要 + 历史消息”的估算 token。"""
    total = estimate_tokens(summary) if summary else 0
    for message in messages:
        total += _MESSAGE_OVERHEAD_TOKENS + estimate_tokens(str(message.get("content", "")))
    return total


def rule_based_summary(old_messages: list[ChatMessage], existing_summary: str = "") -> str:
    """不依赖 LLM 的规则摘要：保留角色与发言要点，截断到 120 字；用于异常降级与单测。"""
    parts: list[str] = []
    if existing_summary.strip():
        parts.append(existing_summary.strip())
    for message in old_messages:
        role = "客官" if message.get("role") == "user" else "阿禾"
        content = re.sub(r"\s+", " ", str(message.get("content", ""))).strip()
        if not content:
            continue
        if len(content) > 36:
            content = content[:36] + "…"
        parts.append(f"{role}：{content}")
    text = "；".join(parts)
    if len(text) > 120:
        text = text[:119] + "…"
    return text


def _truncate_to_tokens(text: str, max_tokens: int) -> str:
    """把文本裁剪到不超过 max_tokens（末尾加省略号）。"""
    if not text or max_tokens <= 0:
        return ""
    if estimate_tokens(text) <= max_tokens:
        return text
    low, high = 0, len(text)
    while low < high:
        mid = (low + high + 1) // 2
        candidate = text[:mid] + "…"
        if estimate_tokens(candidate) <= max_tokens:
            low = mid
        else:
            high = mid - 1
    if low <= 0:
        return "…" if estimate_tokens("…") <= max_tokens else ""
    return text[:low].rstrip() + "…"


@dataclass
class ContextResult:
    messages: list[ChatMessage]
    summary: str
    truncated: bool


class ContextManager:
    """上下文窗口管理：滑动窗口截断 + 摘要压缩。"""

    def __init__(
        self,
        *,
        max_context_tokens: int = 600,
        max_history_messages: int = 10,
        keep_recent_messages: int = 4,
        summarizer: Optional[Summarizer] = None,
    ) -> None:
        if max_context_tokens < 60:
            raise ValueError("max_context_tokens 不能小于 60")
        if max_history_messages < 2:
            raise ValueError("max_history_messages 不能小于 2")
        self.max_context_tokens = max_context_tokens
        self.max_history_messages = max_history_messages
        self.keep_recent_messages = max(1, min(keep_recent_messages, max_history_messages - 1))
        self.summarizer: Summarizer = summarizer or rule_based_summary

    def manage(self, messages: list[ChatMessage], summary: str = "") -> ContextResult:
        """返回裁剪后的消息列表、摘要与截断标记；不修改传入的列表。"""
        current = [
            {"role": str(item.get("role", "user")), "content": str(item.get("content", ""))}
            for item in (messages or [])
        ]
        current_summary = (summary or "").strip()
        if not current:
            return ContextResult(messages=[], summary=current_summary, truncated=False)

        budget = self.max_context_tokens
        max_summary_tokens = max(20, budget // 3)
        over_count = len(current) > self.max_history_messages
        over_tokens = conversation_tokens(current, current_summary) > budget
        if not over_count and not over_tokens:
            return ContextResult(messages=current, summary=current_summary, truncated=False)

        # 1) 先切出 overflow：条数超限时保留最近 keep_recent 条；仅 token 超限时先压最旧 1 条
        if over_count:
            overflow = current[: -self.keep_recent_messages]
            kept = current[-self.keep_recent_messages :]
        else:
            overflow = current[:1]
            kept = current[1:]

        new_summary = self._safe_summarize(overflow, current_summary, max_summary_tokens)

        # 2) 压缩后仍然超预算：继续从最旧的保留消息开始滑窗丢弃，并把丢弃内容补进摘要
        dropped: list[ChatMessage] = []
        while len(kept) > 1 and conversation_tokens(kept, new_summary) > budget:
            dropped.append(kept.pop(0))

        if dropped:
            new_summary = self._safe_summarize(dropped, new_summary, max_summary_tokens)
            while len(kept) > 1 and conversation_tokens(kept, new_summary) > budget:
                kept.pop(0)

        # 3) 最后兜底：先压缩摘要，再裁剪极端超长的单条消息，确保绝不突破预算
        if conversation_tokens(kept, new_summary) > budget:
            remaining = budget - sum(
                _MESSAGE_OVERHEAD_TOKENS + estimate_tokens(item["content"]) for item in kept
            )
            new_summary = _truncate_to_tokens(new_summary, max(0, remaining))

        while kept and conversation_tokens(kept, new_summary) > budget:
            message = kept[-1]
            allowed_content_tokens = max(
                1,
                budget
                - estimate_tokens(new_summary)
                - sum(
                    _MESSAGE_OVERHEAD_TOKENS + estimate_tokens(item["content"])
                    for item in kept[:-1]
                )
                - _MESSAGE_OVERHEAD_TOKENS,
            )
            message["content"] = _truncate_to_tokens(message["content"], allowed_content_tokens)
            if len(kept) == 1:
                break
            kept.pop(0)

        return ContextResult(messages=kept, summary=new_summary, truncated=True)

    def _safe_summarize(
        self,
        messages: list[ChatMessage],
        existing_summary: str,
        max_summary_tokens: int,
    ) -> str:
        if not messages:
            return _truncate_to_tokens(existing_summary, max_summary_tokens)
        try:
            raw_summary = self.summarizer(messages, existing_summary)
        except Exception:  # noqa: BLE001 - 摘要失败不能阻塞主流程，降级到规则摘要
            raw_summary = rule_based_summary(messages, existing_summary)
        return _truncate_to_tokens((raw_summary or "").strip(), max_summary_tokens)
