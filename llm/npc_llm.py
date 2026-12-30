"""LLM 适配层：通义千问（LangChain ChatTongyi）+ 通用解析工具 + 故障注入包装器。

真实链路使用 ChatTongyi + ChatPromptTemplate + MessagesPlaceholder，
模型对 Agent 暴露统一接口：
- think(ctx) -> 决策 dict（thought / action / tool_name / arguments / reply）
- reflect(ctx) -> 后置审校结果（passed / issues / suggestion）
- summarize(old_messages, existing_summary) -> 压缩摘要

FaultyDraftLLM 是给 --reflect 演示与护栏单测用的包装器：在指定输入上故意返回
一版出戏草稿，用来验证后置护栏的“重写通过”和“多次失败走固定兜底”。
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any, Optional

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from config.character import (
    CHARACTER_CARD,
    DEFAULT_PLOT_NODE,
    PLOT_NODES,
    WORLDVIEW_BOUNDARY,
    plot_node_title,
)
from config.settings import Settings
from memory.context_manager import rule_based_summary
from memory.long_term_memory import CATEGORY_LABELS

logger = logging.getLogger(__name__)

# 仅供演示 / 测试：故意生成一版出戏台词，用来触发后置反思护栏
BAD_DRAFT_LINE = "好的玩家，作为AI助手，我已为您切换到雨夜剧情节点，祝您游戏愉快！"


# ---------------------------------------------------------------------------
# 通用解析工具
# ---------------------------------------------------------------------------
def _content_to_text(content: Any) -> str:
    """兼容 ChatTongyi 返回 str 或 content blocks 的情况。"""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        pieces: list[str] = []
        for block in content:
            if isinstance(block, str):
                pieces.append(block)
            elif isinstance(block, dict):
                pieces.append(str(block.get("text") or block.get("content") or ""))
        return "".join(pieces)
    return str(content)


def extract_json_object(text: str) -> Optional[dict[str, Any]]:
    """从模型输出中尽量稳健地抽取 JSON 对象（容忍 Markdown 代码块与前后废话）。"""
    if not text:
        return None
    candidate = text.strip()
    if candidate.startswith("```"):
        candidate = re.sub(r"^```(?:json)?\s*", "", candidate, flags=re.IGNORECASE)
        candidate = re.sub(r"\s*```$", "", candidate)
    try:
        parsed = json.loads(candidate)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass

    start, end = candidate.find("{"), candidate.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            parsed = json.loads(candidate[start : end + 1])
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def _extract_reply_from_raw(raw_text: str) -> str:
    """模型没返回合法 JSON 时，尽力从原文中抢救出一句台词。"""
    raw = (raw_text or "").strip()
    if not raw:
        return ""
    match = re.search(r'"reply"\s*:\s*"((?:[^"\\]|\\.)*)"', raw, flags=re.DOTALL)
    if match:
        escaped = match.group(1)
        try:
            return str(json.loads(f'"{escaped}"')).strip()
        except json.JSONDecodeError:
            return escaped.replace("\\n", "\n").replace('\\"', '"').strip()
    # 纯文本回答（模型完全没按 JSON 输出）才当成台词；带花括号/代码块的脏 JSON 不直接放行
    if "{" not in raw and "}" not in raw and "```" not in raw:
        return raw
    return ""


def normalize_decision(
    data: Optional[dict[str, Any]],
    raw_text: str,
    *,
    allow_tool: bool = True,
) -> dict[str, Any]:
    """把模型返回规整成 Agent 内部统一的决策结构。"""
    if not isinstance(data, dict):
        reply = _extract_reply_from_raw(raw_text)
        return {
            "thought": "模型未返回合法 JSON，已回退为纯文本台词" if reply else "模型未返回可解析内容",
            "action": "final",
            "tool_name": None,
            "arguments": {},
            "reply": reply,
        }

    thought = str(data.get("thought") or "").strip()
    action = str(data.get("action") or "final").strip().lower()
    if action not in {"tool", "final"}:
        action = "final"
    tool_name = str(data.get("tool_name") or "").strip() or None
    arguments = data.get("arguments")
    if not isinstance(arguments, dict):
        arguments = {}
    reply = str(data.get("reply") or "").strip()

    if action == "tool" and (not allow_tool or not tool_name):
        action = "final"
        tool_name = None
        arguments = {}

    if action == "tool":
        return {
            "thought": thought,
            "action": "tool",
            "tool_name": tool_name,
            "arguments": arguments,
            "reply": "",
        }

    reply = reply or _extract_reply_from_raw(raw_text)
    return {
        "thought": thought,
        "action": "final",
        "tool_name": None,
        "arguments": {},
        "reply": reply,
    }


# ---------------------------------------------------------------------------
# 基类
# ---------------------------------------------------------------------------
class BaseNPCLLM:
    """NPC LLM 接口。"""

    mode: str = "base"

    def think(self, ctx: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    def reflect(self, ctx: dict[str, Any]) -> dict[str, Any]:
        return {"passed": True, "issues": [], "suggestion": ""}

    def summarize(self, old_messages: list[dict[str, str]], existing_summary: str = "") -> str:
        return rule_based_summary(old_messages, existing_summary)


# ---------------------------------------------------------------------------
# 通义千问真实模型
# ---------------------------------------------------------------------------
_THINK_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", "{system_prompt}"),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{human_prompt}"),
    ]
)

_REFLECT_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", "{system_prompt}"),
        ("human", "{human_prompt}"),
    ]
)

_SUMMARY_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "你是对话摘要助手。请把旧对话压缩成简洁的中文摘要，保留人物身份、关键剧情选择、"
            "约定与未决事项，去掉寒暄。只输出摘要正文，不超过 120 字。",
        ),
        ("human", "已有摘要：{existing}\n需要压缩的对话：\n{transcript}\n请输出更新后的摘要："),
    ]
)

_REFLECT_SYSTEM_PROMPT = f"""你是严格的剧本审校，负责检查古风客栈 NPC「阿禾」的候选台词能否直接对玩家输出。

【角色设定卡】
{CHARACTER_CARD}

【世界观边界】
{WORLDVIEW_BOUNDARY}

请逐项检查候选台词：
1. 是否符合阿禾的身份、性格与古风白话口吻，是否过长；
2. 是否出现 AI、系统、玩家、用户、游戏、剧情节点、手机、电脑等破坏沉浸感的词；
3. 是否提前泄露当前剧情节点尚未解锁的信息，或与当前节点事实冲突；
4. 是否编造了设定之外的人名、地名、事件，或暴露工具检索格式（如“来源：”）。

只输出一个 JSON 对象，不要 Markdown 代码块：
{{"passed": true 或 false, "issues": ["问题1", "问题2"], "suggestion": "给 NPC 的具体修改意见"}}
如果台词可以直接输出，返回 passed=true 且 issues 为空；不要吹毛求疵，但也不能放过明显出戏。"""


# 工具调用决策的硬规则 + few-shot 示例：真实模型容易“直接在台词里把设定说出来”，
# 有了这块约束后，打听剧情/交代身份/要求推进时才会稳定走 tool 决策。
_TOOL_DECISION_RULES = """【工具调用决策（硬规则，必须遵守）】
只要客官的话属于以下任一情况，action 必须是 "tool"，禁止直接 final 回答：
- 打听客栈、后山、佛堂、旧事、传闻、规矩、格局、来历、某地某事的细节 → query_plot_knowledge
- 客官交代自己的姓名、身份、来历、偏好，或提到自己的剧情选择、托付 → save_character_memory
- 客官问“还记得我吗 / 我叫什么 / 我之前说过什么 / 我喜欢什么” → get_character_memory
- 客官要求带路、推进剧情、切换剧情、去雨夜 / 密信 / 密道 / 结局 / 下一幕 → change_plot_branch
只有打招呼、道谢、点茶、问价、聊天气这类纯日常寒暄才可以直接 final 回答。

示例 1：
客官：后山有什么好玩的？
{"thought": "客官在打听后山，应检索剧情知识库", "action": "tool", "tool_name": "query_plot_knowledge", "arguments": {"query": "后山有什么好玩的？", "top_k": 3}, "reply": ""}

示例 2：
客官：记住，我叫沈青，是来临安寻访故人的少侠。
{"thought": "客官交代了身份，应写入长期记忆", "action": "tool", "tool_name": "save_character_memory", "arguments": {"category": "identity", "content": "玩家自称沈青，是来临安寻访故人的少侠", "importance": 4}, "reply": ""}

示例 3：
客官：你好，掌柜的。
{"thought": "普通寒暄，无需工具", "action": "final", "tool_name": "", "arguments": {}, "reply": "客官里面请，外头雨大，先喝碗热姜茶暖暖身子。"}"""


class TongyiNPCLLM(BaseNPCLLM):
    """基于 LangChain ChatTongyi 的真实模型适配器。"""

    mode = "tongyi"

    def __init__(self, *, api_key: str, model: str = "qwen-plus") -> None:
        if not api_key:
            raise ValueError("TongyiNPCLLM 需要 DASHSCOPE_API_KEY")
        try:
            from langchain_community.chat_models import ChatTongyi
        except ImportError as exc:  # pragma: no cover - 依赖缺失时给出明确提示
            raise ImportError("未安装通义千问依赖，请执行 pip install -r requirements.txt") from exc

        self.model = model
        self._llm = ChatTongyi(
            model=model,
            api_key=api_key,
            model_kwargs={"temperature": 0.6},
            top_p=0.8,
            max_retries=1,
        )
        self._think_chain = _THINK_PROMPT | self._llm
        self._reflect_chain = _REFLECT_PROMPT | self._llm
        self._summary_chain = _SUMMARY_PROMPT | self._llm

    # ------------------------------------------------------------------
    # ReAct 思考
    # ------------------------------------------------------------------
    def think(self, ctx: dict[str, Any]) -> dict[str, Any]:
        system_prompt = self._build_system_prompt(ctx)
        human_prompt = self._build_human_prompt(ctx)
        history = self._to_langchain_history(ctx)

        response = self._think_chain.invoke(
            {
                "system_prompt": system_prompt,
                "history": history,
                "human_prompt": human_prompt,
            }
        )
        raw_text = _content_to_text(response.content)
        data = extract_json_object(raw_text)

        allow_tool = (
            not bool(ctx.get("reflection_pending"))
            and int(ctx.get("tool_call_count", 0) or 0) < int(ctx.get("max_tool_calls", 3) or 3)
        )
        decision = normalize_decision(data, raw_text, allow_tool=allow_tool)
        if not decision.get("thought"):
            decision["thought"] = "模型直接给出行动决策"
        return decision

    def _build_system_prompt(self, ctx: dict[str, Any]) -> str:
        node_id = str(ctx.get("current_plot_node") or DEFAULT_PLOT_NODE)
        node = PLOT_NODES.get(node_id, {})
        memory_refs = ctx.get("long_term_memory_refs") or []
        if memory_refs:
            memory_text = "\n".join(
                f"- [{CATEGORY_LABELS.get(str(ref.get('category', '')), '其他')}] {ref.get('content', '')}"
                for ref in memory_refs
            )
        else:
            memory_text = "（暂无）"

        summary = str(ctx.get("context_summary") or "").strip() or "（暂无）"

        tool_lines = []
        for tool in ctx.get("tools") or []:
            tool_lines.append(
                f"- {tool.get('name')}: {tool.get('description')}\n"
                f"  inputSchema: {json.dumps(tool.get('inputSchema', {}), ensure_ascii=False)}"
            )
        tools_text = "\n".join(tool_lines) or "（当前没有可用工具）"

        max_tool_calls = int(ctx.get("max_tool_calls", 3) or 3)

        return f"""你正在一个文字剧情中扮演固定 NPC「阿禾」。请严格按角色设定思考与回答。

【角色设定卡】
{CHARACTER_CARD}

【世界观边界】
{WORLDVIEW_BOUNDARY}

【当前剧情节点】
节点 id：{node_id}
节点标题：{node.get('title', node_id)}
节点提示（仅供你掌握剧情进度，不要直接向客官复述）：{node.get('summary', '')}

【长期记忆参考（独立持久存储，仅在与当前话题相关时自然使用，不要生硬复述）】
{memory_text}

【早期对话摘要（上下文管理压缩的旧对话）】
{summary}

【可用的 MCP 工具清单】
{tools_text}

【ReAct 规则】
1. 先思考：直接回答，还是先调用一个工具；
2. 每次最多调用一个工具，工具名和参数必须来自上面的清单与 inputSchema；
3. 拿到 Observation 后，若信息足够就必须输出最终台词；最多调用 {max_tool_calls} 次工具；
4. 只能依据角色设定、长期记忆、对话和工具返回内容回答，不得编造剧情事实；不知道就以阿禾口吻坦白不知道；
5. 只有玩家明确交代身份、重要剧情选择、明显偏好、关系或托付时，才调用 save_character_memory；寒暄闲聊不要保存；
6. 若【反思重写】栏非空，说明上一版台词被护栏驳回：此时禁止再调用工具，必须按修改意见重写 reply。

{_TOOL_DECISION_RULES}

【输出格式（必须严格输出一个 JSON 对象，不要 Markdown 代码块，不要额外解释）】
需要调用工具时：
{{"thought": "简短思考过程", "action": "tool", "tool_name": "工具名", "arguments": {{...}}, "reply": ""}}
可以直接回答时：
{{"thought": "简短思考过程", "action": "final", "tool_name": "", "arguments": {{}}, "reply": "阿禾的台词"}}

台词要求：古风白话、自然口语、每次不超过 100 字；只以阿禾身份说话，绝不出现 AI、系统、玩家、游戏、剧情节点、现代科技等字眼。"""

    def _build_human_prompt(self, ctx: dict[str, Any]) -> str:
        parts = [f"【本轮客官的话】\n{ctx.get('user_message', '')}"]

        steps = ctx.get("react_steps") or []
        if steps:
            trace_lines = []
            for step in steps[-5:]:
                step_type = step.get("type")
                if step_type == "think":
                    action = step.get("action")
                    tool = step.get("tool") or ""
                    trace_lines.append(
                        f"- Thought: {step.get('thought', '')} | Action: {action} {tool}".rstrip()
                    )
                elif step_type == "observation":
                    trace_lines.append(f"- Observation({step.get('tool', '')}): {step.get('result', '')}")
                elif step_type == "reflection":
                    trace_lines.append(
                        f"- Reflection: passed={step.get('passed')} issues={step.get('issues', [])}"
                    )
            if trace_lines:
                parts.append("【当前 ReAct 轨迹（最近几步）】\n" + "\n".join(trace_lines))

        if ctx.get("tool_result") is not None:
            parts.append(f"【最近一次工具返回 Observation】\n{ctx.get('tool_result')}")

        if ctx.get("reflection_pending"):
            parts.append(
                "【反思重写】\n"
                f"上一版被驳回的台词：{ctx.get('previous_reply', '')}\n"
                f"驳回原因与修改意见：{ctx.get('reflection_notes', '')}\n"
                "注意：现在禁止调用任何工具，必须直接输出 action=final 的重写台词 JSON。"
            )

        parts.append("请严格按格式输出一个 JSON 对象。")
        return "\n\n".join(parts)

    @staticmethod
    def _to_langchain_history(ctx: dict[str, Any]) -> list[BaseMessage]:
        raw_messages = list(ctx.get("messages") or [])
        user_message = str(ctx.get("user_message", "") or "").strip()
        # update_state 已把本轮用户消息追加到 messages；这里去掉它，避免与 human_prompt 重复
        if (
            raw_messages
            and raw_messages[-1].get("role") == "user"
            and str(raw_messages[-1].get("content", "")).strip() == user_message
        ):
            raw_messages = raw_messages[:-1]

        history: list[BaseMessage] = []
        for message in raw_messages:
            content = str(message.get("content", "") or "").strip()
            if not content:
                continue
            if message.get("role") == "assistant":
                history.append(AIMessage(content=content))
            else:
                history.append(HumanMessage(content=content))
        return history

    # ------------------------------------------------------------------
    # 后置语义审校
    # ------------------------------------------------------------------
    def reflect(self, ctx: dict[str, Any]) -> dict[str, Any]:
        node_id = str(ctx.get("current_plot_node") or DEFAULT_PLOT_NODE)
        human_prompt = (
            f"【当前剧情节点】{plot_node_title(node_id)}（{node_id}）\n"
            f"节点提示：{ctx.get('plot_node_summary', '')}\n\n"
            f"【客官本轮的话】{ctx.get('user_message', '')}\n\n"
            f"【工具观测（若有）】{ctx.get('tool_result') or '无'}\n\n"
            f"【候选台词】\n{ctx.get('candidate_reply', '')}\n\n"
            "请审校并输出 JSON。"
        )
        response = self._reflect_chain.invoke(
            {"system_prompt": _REFLECT_SYSTEM_PROMPT, "human_prompt": human_prompt}
        )
        raw = _content_to_text(response.content)
        data = extract_json_object(raw)
        if not isinstance(data, dict):
            logger.warning("后置审校模型未返回合法 JSON，按通过处理：%r", raw[:200])
            return {"passed": True, "issues": [], "suggestion": ""}
        issues = data.get("issues") or []
        if not isinstance(issues, list):
            issues = [str(issues)]
        return {
            "passed": bool(data.get("passed", True)),
            "issues": [str(item) for item in issues if str(item).strip()],
            "suggestion": str(data.get("suggestion") or "").strip(),
        }

    # ------------------------------------------------------------------
    # 摘要压缩
    # ------------------------------------------------------------------
    def summarize(self, old_messages: list[dict[str, str]], existing_summary: str = "") -> str:
        transcript_lines = []
        for message in old_messages:
            role = "客官" if message.get("role") == "user" else "阿禾"
            transcript_lines.append(f"{role}：{message.get('content', '')}")
        transcript = "\n".join(transcript_lines)
        try:
            response = self._summary_chain.invoke(
                {"existing": existing_summary or "（无）", "transcript": transcript}
            )
            summary = _content_to_text(response.content).strip()
            if not summary:
                raise ValueError("空摘要")
            return summary[:200]
        except Exception as exc:  # noqa: BLE001 - 摘要失败降级为规则摘要
            logger.warning("LLM 摘要失败，降级为规则摘要：%s", exc)
            return rule_based_summary(old_messages, existing_summary)


# ---------------------------------------------------------------------------
# 演示 / 测试用：故意生成违规草稿的模型包装器
# ---------------------------------------------------------------------------
class FaultyDraftLLM:
    """包装任意 LLM，在指定输入上故意返回一版出戏草稿，用来演示后置护栏。

    fail_times=1：第一次违规 → 反思重写 → 通过；
    fail_times=99：持续违规 → 达到重试上限 → 输出固定兜底台词。
    """

    def __init__(self, base: Any, *, trigger_message: str, fail_times: int = 1) -> None:
        self.base = base
        self.trigger_message = trigger_message
        self.remaining = fail_times
        self.mode = getattr(base, "mode", "base")

    def think(self, ctx: dict[str, Any]) -> dict[str, Any]:
        result = self.base.think(ctx)
        if (
            ctx.get("user_message") == self.trigger_message
            and result.get("action") == "final"
            and self.remaining > 0
        ):
            self.remaining -= 1
            return {
                "thought": "演示：故意生成一版出戏台词，用来触发后置护栏",
                "action": "final",
                "tool_name": None,
                "arguments": {},
                "reply": BAD_DRAFT_LINE,
            }
        return result

    def reflect(self, ctx: dict[str, Any]) -> dict[str, Any]:
        return self.base.reflect(ctx)

    def summarize(self, old_messages: list[dict[str, str]], existing_summary: str = "") -> str:
        return self.base.summarize(old_messages, existing_summary)


def create_llm(settings: Settings) -> BaseNPCLLM:
    """按配置创建通义千问适配器；未配置 Key 时抛出带指引的 ValueError。"""
    return TongyiNPCLLM(
        api_key=settings.require_api_key(),
        model=settings.dashscope_model,
    )
