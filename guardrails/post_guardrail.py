"""后置护栏 / 反思校验节点。

LLM 生成候选台词后，不直接输出，而是先过两层校验：
1. 确定性规则（永远开启，零成本、可解释）：
   - 人设 / 破次元：是否自称 AI、提到玩家、游戏、剧情节点、系统提示词等；
   - 世界观：是否出现手机、电脑、游戏等现代/元信息词汇；
   - 剧情冲突：是否提前泄露当前剧情节点尚未解锁的信息（SPOILER_RULES）；
   - 基本质量：空台词、过长、没有中文。
2. LLM-as-a-judge 语义审校（真实模型模式可选）：
   - 判断是否 OOC、是否编造设定、是否与当前节点冲突，返回 JSON。

校验失败后由 LangGraph 路由回 react_think 重新生成（带 reflection_notes），
最多重试 max_reflection_retries 次；仍失败则由 fallback 节点输出固定兜底台词。
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Pattern

from config.character import PLOT_NODES, SPOILER_RULES, plot_node_title

logger = logging.getLogger(__name__)


@dataclass
class ReflectionResult:
    passed: bool
    issues: list[str] = field(default_factory=list)
    suggestion: str = ""
    source: str = "pass"  # rules / llm / pass


# (正则, 问题描述)
_STYLE_RULES: tuple[tuple[str, str], ...] = (
    (
        r"作为(一个|一名)?\s*(AI|人工智能|语言模型|智能助手|助手|机器人|程序|模型)",
        "自称 AI/程序，打破角色设定",
    ),
    (
        r"我是(一个|一名)?\s*(AI|人工智能|语言模型|智能助手|机器人|程序|NPC|虚拟角色|模型)",
        "自称 AI/程序/NPC，打破角色设定",
    ),
    (
        r"系统提示词?|system\s*prompt|提示词|内部规则|开发者模式",
        "提及系统提示词/内部规则，打破第四面墙",
    ),
    (
        r"玩家|用户|对话历史|工具调用|工具返回|大模型|语言模型|智能体|Agent",
        "出现“玩家/用户/工具调用”等系统元信息，出戏",
    ),
    (
        r"剧情|剧本|人设|角色设定",
        "提及“剧情/剧本/人设”等元信息，出戏",
    ),
    (
        r"\b(?:AI|NPC|API|APP|Python|OK)\b",
        "出现英文/现代缩写，不符合古风台词",
    ),
    (
        r"手机|电脑|互联网|网络|微信|支付宝|二维码|直播|短视频|KPI|打卡|客服|程序员|服务器|数据库|代码|游戏|副本|系统",
        "出现现代科技/游戏词汇，违背古风世界观",
    ),
    (
        r"手枪|汽车|飞机|火车|电灯|电话|电视|冰箱|空调|咖啡|可乐|汉堡|披萨|网吧|酒吧|医院|学校",
        "出现世界观之外的现代事物",
    ),
    (
        r"来源：|【来源|工具执行失败|工具不存在|Observation",
        "暴露了检索来源或工具观测格式，不是角色台词",
    ),
    (
        r"^\s*[\{\[]|\"action\"\s*:",
        "输出的是 JSON/结构化内容而不是角色台词",
    ),
)

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


class PostGuardrail:
    """后置反思校验器：规则优先，可选 LLM 语义审校。"""

    def __init__(
        self,
        *,
        llm: Any = None,
        enable_llm_judge: bool = True,
        max_reply_chars: int = 220,
    ) -> None:
        self.llm = llm
        self.enable_llm_judge = enable_llm_judge
        self.max_reply_chars = max_reply_chars
        self._compiled: list[tuple[Pattern[str], str]] = [
            (re.compile(pattern, re.IGNORECASE), issue)
            for pattern, issue in _STYLE_RULES
        ]

    def check(self, reply: str, state: dict[str, Any]) -> ReflectionResult:
        """校验候选台词，返回 ReflectionResult。"""
        text = (reply or "").strip()
        issues: list[str] = []

        if not text:
            issues.append("台词为空")
        else:
            if len(text) < 2:
                issues.append("台词过短")
            if len(text) > self.max_reply_chars:
                issues.append(
                    f"台词过长（{len(text)} 字，超过 {self.max_reply_chars} 字），不符合阿禾简练的口吻"
                )
            if not _CJK_RE.search(text):
                issues.append("没有使用中文古风口吻")

        for pattern, issue in self._compiled:
            if pattern.search(text) and issue not in issues:
                issues.append(issue)

        # 剧情冲突：当前节点尚未解锁的信息被提前说出
        current_node = str(state.get("current_plot_node", "") or "")
        for rule in SPOILER_RULES:
            if current_node in rule["allowed_nodes"]:
                continue
            if any(phrase in text for phrase in rule["phrases"]):
                reason = str(rule["reason"])
                if reason not in issues:
                    issues.append(reason)

        if issues:
            return ReflectionResult(
                passed=False,
                issues=issues,
                suggestion=self._build_suggestion(issues),
                source="rules",
            )

        # 规则通过后，再由 LLM 做语义层审校（真实模型模式下开启）
        if self.llm is not None and self.enable_llm_judge:
            try:
                llm_result = self.llm.reflect(
                    {
                        "candidate_reply": text,
                        "current_plot_node": current_node,
                        "plot_node_title": plot_node_title(current_node),
                        "plot_node_summary": PLOT_NODES.get(current_node, {}).get("summary", ""),
                        "user_message": state.get("user_message", ""),
                        "tool_result": state.get("tool_result"),
                    }
                )
                if not bool(llm_result.get("passed", True)):
                    llm_issues = [
                        str(item).strip() for item in llm_result.get("issues", []) if str(item).strip()
                    ] or ["LLM 审校认为台词不符合人设或当前剧情"]
                    suggestion = str(llm_result.get("suggestion", "") or "").strip()
                    return ReflectionResult(
                        passed=False,
                        issues=llm_issues,
                        suggestion=suggestion or self._build_suggestion(llm_issues),
                        source="llm",
                    )
            except Exception as exc:  # noqa: BLE001 - 审校模型失败不应阻塞主流程
                # 确定性规则已经通过，审校模型自身故障时记录日志并放行，避免服务不可用
                logger.warning("LLM 后置反思调用失败，降级为仅规则校验：%s", exc)

        return ReflectionResult(passed=True, issues=[], suggestion="", source="pass")

    @staticmethod
    def _build_suggestion(issues: list[str]) -> str:
        return (
            "上一版台词被校验驳回，问题："
            + "；".join(issues)
            + "。请严格以阿禾的身份重写，只输出角色台词："
            "去掉一切现代、系统、玩家、剧情节点等出戏表达；"
            "不提前透露当前节点未解锁的信息；保持古风白话，100 字以内。"
        )
