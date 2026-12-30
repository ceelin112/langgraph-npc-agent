"""测试替身：按脚本返回 ReAct 决策的 LLM，不访问网络。

生产代码只保留真实的通义千问适配器；单元测试通过 ``BaseNPCLLM`` 接口注入
确定性的 ``ScriptedNPCLLM``，从而不触网、可重复地验证图的流转与护栏逻辑。
"""
from __future__ import annotations

from collections import deque
from typing import Any, Callable, Iterable

from llm.npc_llm import BaseNPCLLM

# 一版通过后置护栏的“重写后台词”，供反思重写测试复用
CLEAN_REWRITE = (
    "客官恕罪，方才阿禾一时口快，说了不该说的话。咱这听雨楼只讲茶酒与旧事，"
    "您要问什么，慢慢说，我听着。"
)


def final(reply: str, thought: str = "无需调用工具，直接回答。") -> dict[str, Any]:
    """构造一个“直接回答”的决策。"""
    return {
        "thought": thought,
        "action": "final",
        "tool_name": None,
        "arguments": {},
        "reply": reply,
    }


def tool(name: str, arguments: dict[str, Any], thought: str = "需要调用工具。") -> dict[str, Any]:
    """构造一个“调用工具”的决策。"""
    return {
        "thought": thought,
        "action": "tool",
        "tool_name": name,
        "arguments": arguments,
        "reply": "",
    }


class ScriptedNPCLLM(BaseNPCLLM):
    """按预设脚本逐次返回决策的测试替身。

    - decisions 里的元素可以是决策 dict，也可以是接收 ctx 返回决策的函数；
    - 脚本耗尽后再被调用会直接抛错，便于发现多余或意料之外的 LLM 调用；
    - summarize 走 BaseNPCLLM 默认的规则摘要，不访问网络。
    """

    mode = "scripted"

    def __init__(self, decisions: Iterable[dict[str, Any] | Callable[[dict[str, Any]], dict[str, Any]]]) -> None:
        self._decisions: deque[Any] = deque(decisions)
        self.calls: list[dict[str, Any]] = []

    def think(self, ctx: dict[str, Any]) -> dict[str, Any]:
        self.calls.append(ctx)
        if not self._decisions:
            raise AssertionError("ScriptedNPCLLM 的决策脚本已用完，出现意料之外的 LLM 调用")
        decision = self._decisions.popleft()
        return decision(ctx) if callable(decision) else decision
