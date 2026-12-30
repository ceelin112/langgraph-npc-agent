"""LangGraph 状态定义。

为什么用 TypedDict？
- LangGraph 的 StateGraph 原生按“字段名 -> 类型”合并节点返回值；
- TypedDict 轻量、无运行时校验开销，字段语义一目了然；
- 每个节点只返回自己改动的字段，不需要手写状态合并逻辑。

注意：这里所有字段都是“整字段覆盖”语义（没有挂 reducer）。
这对本项目更直观：messages 的追加、滑动窗口截断都由节点显式完成，
调试时能清楚看到短期记忆是怎么被裁剪的。
"""
from __future__ import annotations

from typing import Any, Optional, TypedDict

from config.character import DEFAULT_PLOT_NODE


class ChatMessage(TypedDict):
    """一条短期对话消息。role 取 user / assistant。"""

    role: str
    content: str


class AgentState(TypedDict):
    """NPC Agent 的完整状态（StateSchema）。

    必填核心字段对应需求清单：
    - user_message: 本轮用户输入
    - messages: 短期记忆（本次会话的对话历史）
    - long_term_memory_refs: 从长期存储召回的“记忆引用”（供 prompt 参考，不等于全量写入）
    - current_plot_node: 当前剧情节点 id
    - need_tool: ReAct 判断本轮是否要调用工具
    - tool_result: 最近一次工具执行返回的观测文本
    - llm_output: LLM 生成的候选台词 / 最终角色台词
    - reflection_flag: 反思标记——本轮是否因后置校验失败而进入重写流程
    - context_truncated: 上下文截断标记——本轮上下文管理是否触发截断/摘要压缩
    - guardrail_alert: 护栏告警标记——本轮是否触发过前置或后置护栏
    """

    # ---- 身份与输入 ----
    player_id: str
    user_message: str

    # ---- 短期记忆 ----
    messages: list[ChatMessage]
    context_summary: str
    context_truncated: bool

    # ---- 长期记忆引用 ----
    long_term_memory_refs: list[dict[str, Any]]

    # ---- 剧情与 ReAct ----
    current_plot_node: str
    need_tool: bool
    planned_tool: Optional[str]
    tool_args: dict[str, Any]
    tool_result: Optional[str]
    llm_output: str
    react_steps: list[dict[str, Any]]
    tool_call_count: int

    # ---- 后置反思 / 护栏 ----
    reflection_flag: bool
    reflection_notes: str
    reflection_retry_count: int
    post_check_passed: bool
    guardrail_alert: bool
    guardrail_source: str  # "" / "pre" / "post"
    guardrail_reason: str


def create_initial_state(
    player_id: str,
    user_message: str = "",
    current_plot_node: str = DEFAULT_PLOT_NODE,
) -> AgentState:
    """构造一份字段齐全的初始状态。

    每轮对话开始时由 NPCAgent.chat 拷贝会话级字段（messages / context_summary /
    current_plot_node）填充，保证单轮内的临时字段都是干净的。
    """
    return AgentState(
        player_id=player_id,
        user_message=user_message,
        messages=[],
        context_summary="",
        context_truncated=False,
        long_term_memory_refs=[],
        current_plot_node=current_plot_node,
        need_tool=False,
        planned_tool=None,
        tool_args={},
        tool_result=None,
        llm_output="",
        react_steps=[],
        tool_call_count=0,
        reflection_flag=False,
        reflection_notes="",
        reflection_retry_count=0,
        post_check_passed=False,
        guardrail_alert=False,
        guardrail_source="",
        guardrail_reason="",
    )
