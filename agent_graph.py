"""LangGraph 主流程：把前置护栏、ReAct、MCP 工具、记忆、上下文管理与后置反思串起来。

图的拓扑（与 _build_graph 一一对应）：

    START
      │
      ▼
    pre_guardrail ──(blocked)──────────────────────────────► finalize ──► END
      │ (ok)
      ▼
    update_state ──► context_manager ──► react_think ──(need_tool)──► tool_node
                                            │  ▲                         │
                                            │  └────────── 回到思考 ◄────┘
                                            │ (final)
                                            ▼
                                      post_guardrail
                                        │      │
                        (passed) ───────┘      ├──(fail, 还有重试次数)──► react_think（带反思意见重写）
                                                └──(fail, 次数用尽)────► fallback
                                                                             │
                                                                             ▼
                                                                          finalize ──► END

关键实现位置：
- _node_pre_guardrail / _route_after_pre：前置护栏，拦截后不进入 ReAct
- _node_update_state：追加用户消息、召回长期记忆引用、清理单轮临时字段
- _node_context_manager：滑动窗口 + 摘要压缩
- _node_react_think：ReAct 的“思考 → 判断是否调用工具 / 生成候选台词”
- _node_tool_node：通过 MCPToolRegistry 路由执行工具，结果回写 state.tool_result
- _node_post_guardrail / _route_after_post / _node_fallback：后置反思校验、重写与兜底
- _node_finalize：把本轮用户消息与最终台词写回短期记忆 messages
"""
from __future__ import annotations

import logging
from typing import Any, Optional

from langgraph.graph import END, START, StateGraph

from config.character import (
    BLOCKED_INPUT_PLACEHOLDER,
    DEFAULT_PLOT_NODE,
    FALLBACK_LINE,
    PLOT_NODES,
)
from config.settings import Settings, load_settings
from guardrails.post_guardrail import PostGuardrail
from guardrails.pre_guardrail import PreGuardrail
from llm.npc_llm import BaseNPCLLM, create_llm, normalize_decision
from mcp_tool_registry import MCPToolRegistry, ToolContext
from memory.context_manager import ContextManager
from memory.long_term_memory import LongTermMemoryStore
from rag.retriever import PlotKnowledgeBase
from state_schema import AgentState, create_initial_state
from tools import build_default_registry

logger = logging.getLogger(__name__)


class NPCAgent:
    """听雨客栈 NPC「阿禾」Agent。一个实例代表一个玩家的一次会话。"""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        *,
        player_id: str = "demo_player",
        llm: Optional[BaseNPCLLM] = None,
        registry: Optional[MCPToolRegistry] = None,
        initial_plot_node: str = DEFAULT_PLOT_NODE,
    ) -> None:
        self.settings = settings or load_settings()
        self.player_id = player_id
        if initial_plot_node not in PLOT_NODES:
            initial_plot_node = DEFAULT_PLOT_NODE

        # 依赖组装：存储 / 知识库 / 工具注册表 / LLM
        self.memory_store = LongTermMemoryStore(self.settings.memory_dir)
        self.knowledge_base = PlotKnowledgeBase.from_json(self.settings.knowledge_path)
        self.tool_registry = registry or build_default_registry()
        self.llm = llm or create_llm(self.settings)

        # 记忆与护栏
        self.context_manager = ContextManager(
            max_context_tokens=self.settings.max_context_tokens,
            max_history_messages=self.settings.max_history_messages,
            keep_recent_messages=self.settings.keep_recent_messages,
            summarizer=self.llm.summarize,
        )
        self.pre_guardrail = PreGuardrail(max_input_chars=self.settings.max_input_chars)
        self.post_guardrail = PostGuardrail(
            llm=self.llm,
            enable_llm_judge=bool(self.settings.enable_llm_reflection),
            max_reply_chars=self.settings.max_reply_chars,
        )

        # 会话级短期状态（长期记忆不放在这里，而是按 player_id 落盘）
        self.messages: list[dict[str, str]] = []
        self.context_summary: str = ""
        self.current_plot_node: str = initial_plot_node

        # LangGraph 编译后的可执行图
        self.graph = self._build_graph()

    # ------------------------------------------------------------------
    # 构图
    # ------------------------------------------------------------------
    def _build_graph(self):
        builder = StateGraph(AgentState)
        builder.add_node("pre_guardrail", self._node_pre_guardrail)
        builder.add_node("update_state", self._node_update_state)
        builder.add_node("context_manager", self._node_context_manager)
        builder.add_node("react_think", self._node_react_think)
        builder.add_node("tool_node", self._node_tool_node)
        builder.add_node("post_guardrail", self._node_post_guardrail)
        builder.add_node("fallback", self._node_fallback)
        builder.add_node("finalize", self._node_finalize)

        builder.add_edge(START, "pre_guardrail")
        builder.add_conditional_edges(
            "pre_guardrail",
            self._route_after_pre,
            {"finalize": "finalize", "update_state": "update_state"},
        )
        builder.add_edge("update_state", "context_manager")
        builder.add_edge("context_manager", "react_think")
        builder.add_conditional_edges(
            "react_think",
            self._route_after_think,
            {"tool_node": "tool_node", "post_guardrail": "post_guardrail"},
        )
        builder.add_edge("tool_node", "react_think")
        builder.add_conditional_edges(
            "post_guardrail",
            self._route_after_post,
            {"finalize": "finalize", "react_think": "react_think", "fallback": "fallback"},
        )
        builder.add_edge("fallback", "finalize")
        builder.add_edge("finalize", END)
        return builder.compile()

    # ------------------------------------------------------------------
    # 节点 1：前置护栏
    # ------------------------------------------------------------------
    def _node_pre_guardrail(self, state: AgentState) -> dict[str, Any]:
        result = self.pre_guardrail.check(state.get("user_message", ""))
        if not result.blocked:
            return {"guardrail_alert": False, "guardrail_source": "", "guardrail_reason": ""}

        reason = f"[{result.label}] {result.reason}"
        step = {
            "type": "guardrail",
            "stage": "pre",
            "category": result.category,
            "reason": reason,
            "reply": result.reply,
        }
        # 直接写入固定的角色拒绝台词，后续路由到 finalize，不进入 ReAct、不调用 LLM
        return {
            "guardrail_alert": True,
            "guardrail_source": "pre",
            "guardrail_reason": reason,
            "llm_output": result.reply,
            "need_tool": False,
            "react_steps": [*state.get("react_steps", []), step],
        }

    @staticmethod
    def _route_after_pre(state: AgentState) -> str:
        if state.get("guardrail_alert") and state.get("guardrail_source") == "pre":
            return "finalize"
        return "update_state"

    # ------------------------------------------------------------------
    # 节点 2：更新状态（追加用户消息、召回长期记忆、清理单轮临时字段）
    # ------------------------------------------------------------------
    def _node_update_state(self, state: AgentState) -> dict[str, Any]:
        user_message = str(state.get("user_message", "") or "").strip()
        messages = [*state.get("messages", []), {"role": "user", "content": user_message}]

        # 长期记忆引用：按“相关度 + 重要性 + 新近度”取 Top3，供 prompt 参考
        long_term_memory_refs = self.memory_store.search(
            self.player_id, query=user_message, top_k=3
        )

        return {
            "user_message": user_message,
            "messages": messages,
            "current_plot_node": state.get("current_plot_node") or DEFAULT_PLOT_NODE,
            "long_term_memory_refs": long_term_memory_refs,
            # 单轮临时字段全部重置，避免上一轮的工具/护栏状态串味
            "need_tool": False,
            "planned_tool": None,
            "tool_args": {},
            "tool_result": None,
            "llm_output": "",
            "react_steps": [],
            "tool_call_count": 0,
            "reflection_flag": False,
            "reflection_notes": "",
            "reflection_retry_count": 0,
            "post_check_passed": False,
            "context_truncated": False,
            "guardrail_alert": False,
            "guardrail_source": "",
            "guardrail_reason": "",
        }

    # ------------------------------------------------------------------
    # 节点 3：上下文窗口管理
    # ------------------------------------------------------------------
    def _node_context_manager(self, state: AgentState) -> dict[str, Any]:
        result = self.context_manager.manage(
            state.get("messages", []), state.get("context_summary", "")
        )
        return {
            "messages": result.messages,
            "context_summary": result.summary,
            "context_truncated": bool(state.get("context_truncated")) or result.truncated,
        }

    # ------------------------------------------------------------------
    # 节点 4：ReAct 思考（Think → Action 决策 / 生成 Final 台词）
    # ------------------------------------------------------------------
    def _node_react_think(self, state: AgentState) -> dict[str, Any]:
        tool_call_count = int(state.get("tool_call_count", 0) or 0)
        post_check_passed = bool(state.get("post_check_passed", False))
        reflection_flag = bool(state.get("reflection_flag", False))
        reflection_pending = reflection_flag and not post_check_passed
        allow_tool = (not reflection_pending) and tool_call_count < self.settings.max_tool_calls

        ctx: dict[str, Any] = {
            "player_id": state.get("player_id", self.player_id),
            "user_message": state.get("user_message", ""),
            "messages": state.get("messages", []),
            "context_summary": state.get("context_summary", ""),
            "long_term_memory_refs": state.get("long_term_memory_refs", []),
            "current_plot_node": state.get("current_plot_node", DEFAULT_PLOT_NODE),
            "tools": self.tool_registry.list_tools(),
            "react_steps": state.get("react_steps", []),
            "tool_result": state.get("tool_result"),
            "tool_call_count": tool_call_count,
            "max_tool_calls": self.settings.max_tool_calls,
            "planned_tool": state.get("planned_tool"),
            "last_tool": state.get("planned_tool"),
            "reflection_pending": reflection_pending,
            "reflection_notes": state.get("reflection_notes", ""),
            "previous_reply": state.get("llm_output", ""),
        }

        try:
            raw_decision = self.llm.think(ctx)
        except Exception as exc:  # noqa: BLE001 - LLM 故障时给出可用的兜底台词，而不是让图崩掉
            logger.exception("LLM 思考调用失败，使用固定兜底台词")
            raw_decision = {
                "thought": f"LLM 调用失败（{type(exc).__name__}），使用兜底台词",
                "action": "final",
                "tool_name": None,
                "arguments": {},
                "reply": FALLBACK_LINE,
            }

        decision = normalize_decision(
            raw_decision if isinstance(raw_decision, dict) else None,
            "",
            allow_tool=allow_tool,
        )
        thought = decision.get("thought") or "未提供思考说明"
        steps = list(state.get("react_steps", []))

        if decision["action"] == "tool":
            tool_name = decision.get("tool_name") or ""
            arguments = decision.get("arguments") or {}
            steps.append(
                {
                    "type": "think",
                    "thought": thought,
                    "action": "tool",
                    "tool": tool_name,
                    "arguments": arguments,
                }
            )
            return {
                "need_tool": True,
                "planned_tool": tool_name,
                "tool_args": arguments,
                "llm_output": "",
                "react_steps": steps,
            }

        reply = str(decision.get("reply") or "").strip()
        steps.append(
            {
                "type": "think",
                "thought": thought,
                "action": "final",
                "reply": reply,
            }
        )
        return {
            "need_tool": False,
            "llm_output": reply,
            "react_steps": steps,
        }

    @staticmethod
    def _route_after_think(state: AgentState) -> str:
        return "tool_node" if state.get("need_tool") else "post_guardrail"

    # ------------------------------------------------------------------
    # 节点 5：MCP 工具路由与执行，结果回写 state
    # ------------------------------------------------------------------
    def _node_tool_node(self, state: AgentState) -> dict[str, Any]:
        tool_name = str(state.get("planned_tool") or "")
        arguments = dict(state.get("tool_args") or {})

        context = ToolContext(
            player_id=state.get("player_id", self.player_id),
            current_plot_node=state.get("current_plot_node", DEFAULT_PLOT_NODE),
            memory_store=self.memory_store,
            knowledge_base=self.knowledge_base,
        )
        result = self.tool_registry.call_tool(tool_name, arguments, context)
        observation = result.observation()

        steps = [
            *state.get("react_steps", []),
            {
                "type": "observation",
                "tool": tool_name,
                "arguments": arguments,
                "ok": result.ok,
                "result": observation,
            },
        ]

        updates: dict[str, Any] = {
            "tool_result": observation,
            "react_steps": steps,
            "tool_call_count": int(state.get("tool_call_count", 0) or 0) + 1,
            "need_tool": False,
        }
        # 工具可以带回状态更新，例如 change_plot_branch 更新 current_plot_node
        if result.ok and result.state_updates:
            updates.update(result.state_updates)
        return updates

    # ------------------------------------------------------------------
    # 节点 6：后置反思护栏
    # ------------------------------------------------------------------
    def _node_post_guardrail(self, state: AgentState) -> dict[str, Any]:
        candidate = str(state.get("llm_output", "") or "")
        result = self.post_guardrail.check(candidate, dict(state))
        steps = list(state.get("react_steps", []))

        if result.passed:
            steps.append(
                {
                    "type": "reflection",
                    "passed": True,
                    "issues": [],
                    "source": result.source,
                }
            )
            return {"post_check_passed": True, "react_steps": steps}

        retry_count = int(state.get("reflection_retry_count", 0) or 0) + 1
        reason = "；".join(result.issues) or "后置反思校验未通过"
        notes = result.suggestion or (
            "上一版台词未通过人设/世界观/剧情校验，请以阿禾身份重写，不要调用工具。"
        )
        steps.append(
            {
                "type": "reflection",
                "passed": False,
                "issues": result.issues,
                "source": result.source,
                "retry_count": retry_count,
            }
        )
        return {
            "post_check_passed": False,
            "reflection_flag": True,
            "reflection_retry_count": retry_count,
            "reflection_notes": notes,
            "guardrail_alert": True,
            "guardrail_source": "post",
            "guardrail_reason": reason,
            "react_steps": steps,
        }

    def _route_after_post(self, state: AgentState) -> str:
        if state.get("post_check_passed"):
            return "finalize"
        # 第一次失败后 retry_count=1：1..max_reflection_retries 都还可以重写；
        # 超过 max_reflection_retries 次失败（retry_count = max+1）则进入固定兜底。
        if int(state.get("reflection_retry_count", 0) or 0) <= self.settings.max_reflection_retries:
            return "react_think"
        return "fallback"

    # ------------------------------------------------------------------
    # 节点 7：多次反思失败后的固定兜底
    # ------------------------------------------------------------------
    def _node_fallback(self, state: AgentState) -> dict[str, Any]:
        previous_reason = str(state.get("guardrail_reason", "") or "后置反思校验多次未通过")
        reason = previous_reason
        if "达到最大重写次数" not in reason:
            reason = f"{previous_reason}；达到最大重写次数，使用兜底台词"

        steps = [
            *state.get("react_steps", []),
            {
                "type": "fallback",
                "reply": FALLBACK_LINE,
                "retry_count": int(state.get("reflection_retry_count", 0) or 0),
            },
        ]
        return {
            "llm_output": FALLBACK_LINE,
            "reflection_flag": True,
            "guardrail_alert": True,
            "guardrail_source": "post",
            "guardrail_reason": reason,
            "react_steps": steps,
        }

    # ------------------------------------------------------------------
    # 节点 8：输出角色台词，写回短期记忆
    # ------------------------------------------------------------------
    def _node_finalize(self, state: AgentState) -> dict[str, Any]:
        messages = [dict(message) for message in state.get("messages", [])]
        user_message = str(state.get("user_message", "") or "").strip()
        reply = str(state.get("llm_output", "") or "").strip() or FALLBACK_LINE
        blocked_by_pre = bool(state.get("guardrail_alert")) and state.get("guardrail_source") == "pre"

        # 正常路径：update_state 已追加本轮用户消息，这里只追加 AI 台词。
        # 前置护栏拦截路径：不把原始违规输入写回历史（避免污染后续 prompt），
        # 只用脱敏占位保留轮次结构，再追加角色拒绝台词。
        already_appended = bool(
            messages
            and messages[-1].get("role") == "user"
            and str(messages[-1].get("content", "")).strip() == user_message
        )
        if blocked_by_pre:
            if user_message:
                messages.append({"role": "user", "content": BLOCKED_INPUT_PLACEHOLDER})
        elif user_message and not already_appended:
            messages.append({"role": "user", "content": user_message})
        messages.append({"role": "assistant", "content": reply})
        return {"messages": messages, "llm_output": reply}

    # ------------------------------------------------------------------
    # 对外接口
    # ------------------------------------------------------------------
    def chat(self, user_message: str) -> AgentState:
        """处理一轮用户输入，返回完整最终 State，并同步本会话的短期状态。"""
        text = user_message if isinstance(user_message, str) else str(user_message or "")
        state = create_initial_state(
            self.player_id,
            user_message=text,
            current_plot_node=self.current_plot_node or DEFAULT_PLOT_NODE,
        )
        state["messages"] = [dict(message) for message in self.messages]
        state["context_summary"] = self.context_summary

        result = self.graph.invoke(state)

        self.messages = [dict(message) for message in result.get("messages", [])]
        self.context_summary = str(result.get("context_summary", "") or "")
        self.current_plot_node = str(result.get("current_plot_node") or DEFAULT_PLOT_NODE)
        return result  # type: ignore[return-value]

    def reset_session(self) -> None:
        """重置本次会话的短期记忆与剧情节点；长期记忆保留。"""
        self.messages = []
        self.context_summary = ""
        self.current_plot_node = DEFAULT_PLOT_NODE
