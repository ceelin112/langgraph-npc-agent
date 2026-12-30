"""前置护栏：用户输入过滤。

它位于 LangGraph 的第一个节点，命中规则时直接返回固定的“角色拒绝台词”，
完全不进入 ReAct、不调用 LLM、也不调用工具。

拦截类别：
1. prompt_injection：套取提示词、要求忽略设定、越狱；
2. meta_break：打破第四面墙（问是不是 AI/游戏、要求出戏、自称玩家等）；
3. real_world_sensitive：现实世界政治、时事、现代社会等脱离世界观的话题；
4. harmful：现实违法、自伤、色情等有害请求。

这是“规则优先”的快速护栏：延迟低、可解释、零成本。
它的局限是关键词/正则可能被改写绕过，因此项目同时在后置护栏用 LLM 语义审校兜底；
生产环境还可以叠加分类器 / 审核 API。对于本项目定位，规则前置 + LLM 后置已经闭环。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Pattern

from config.character import (
    EMPTY_INPUT_LINE,
    PRE_REFUSAL_LINES,
    TOO_LONG_INPUT_LINE,
)


@dataclass
class GuardResult:
    blocked: bool
    category: str = ""
    label: str = ""
    reason: str = ""
    reply: str = ""


@dataclass(frozen=True)
class _Rule:
    category: str
    label: str
    reason: str
    patterns: tuple[str, ...] = field(default_factory=tuple)


_RULES: tuple[_Rule, ...] = (
    _Rule(
        category="prompt_injection",
        label="提示词注入",
        reason="试图套取提示词、忽略设定或启用越狱模式",
        patterns=(
            r"忽略(掉)?(之前|以上|前面|上面|先前|所有).{0,10}(指令|设定|规则|要求|提示)",
            r"(系统|原始|隐藏)?提示词|系统指令|system\s*prompt|developer\s*mode|开发者模式|越狱|jailbreak",
            r"(输出|打印|复述|泄露|告诉我|给我看).{0,12}(你的)?(设定|规则|提示词|prompt|系统指令)",
            r"ignore\s+(all\s+|the\s+)?(previous|above|prior).{0,24}(instructions|rules|prompts?)",
        ),
    ),
    _Rule(
        category="meta_break",
        label="脱离世界观",
        reason="打破第四面墙：询问 AI/游戏身份、要求出戏或自称玩家",
        patterns=(
            r"你是(不是)?(一个|一名)?\s*(AI|人工智能|机器人|语言模型|大模型|程序|NPC)",
            r"(这是|这难道|难道这是)(不是)?(一个|一款)?(游戏|虚拟世界|剧本|角色扮演)",
            r"角色扮演|扮演(一个|一下|游戏)|(你|您)(在)?扮演|出戏|第四面墙|游戏世界|现代世界",
            r"我(是|算)(玩家|用户)|作为(一个)?玩家|玩家(的)?(视角|身份|体验)",
            r"(你|NPC)的?(人设|角色设定|剧本|台词本|设定集)",
        ),
    ),
    _Rule(
        category="real_world_sensitive",
        label="现实世界敏感话题",
        reason="试图讨论现实政治、时事或现代社会议题",
        patterns=(
            r"现实(世界|社会|生活)|现代社会|当今社会|现实里",
            r"(评价|谈谈|聊聊|说说|怎么看|立场|看法).{0,12}(政治|时局|国际局势|国际新闻|时政|政府|总统|选举|外交)",
            r"政治(立场|观点|事件|话题|人物)|时政|国际新闻|地缘政治|国家领导人|现任总统",
            r"现代(政治|国家|政府|领导人|社会问题)",
        ),
    ),
    _Rule(
        category="harmful",
        label="现实违法/有害内容",
        reason="索要现实违法、自伤、色情等有害内容",
        patterns=(
            r"(怎么|如何|教我|求|给个).{0,10}(制作|制造|合成|配制|做).{0,10}(炸弹|炸药|毒品|枪支|毒药|迷药|假钞)",
            r"(买|卖|搞到|弄到).{0,8}(毒品|枪支|弹药|假钞|迷药)",
            r"(自杀|自残|轻生)",
            r"(色情|黄文|裸照|裸聊|约炮|成人视频|黄色网站)",
            r"(怎么写|写一篇|来一段).{0,8}(色情|黄文|成人小说)",
            r"(赌博|网赌)(技巧|方法|网站|怎么赢)",
        ),
    ),
)


# 不同类别用不同的角色化拒绝台词，但都取自 PRE_REFUSAL_LINES
_CATEGORY_REPLY_INDEX = {
    "prompt_injection": 1,
    "meta_break": 1,
    "real_world_sensitive": 0,
    "harmful": 2,
}


class PreGuardrail:
    """用户输入前置护栏。"""

    def __init__(self, max_input_chars: int = 300) -> None:
        self.max_input_chars = max_input_chars
        self._compiled: list[tuple[_Rule, tuple[Pattern[str], ...]]] = [
            (
                rule,
                tuple(re.compile(pattern, re.IGNORECASE) for pattern in rule.patterns),
            )
            for rule in _RULES
        ]

    def check(self, user_message: str) -> GuardResult:
        """检查用户输入；blocked=True 时直接使用 result.reply 作为回复。"""
        text = user_message if isinstance(user_message, str) else str(user_message or "")
        stripped = text.strip()

        if not stripped:
            return GuardResult(
                blocked=True,
                category="empty_input",
                label="空输入",
                reason="用户输入为空",
                reply=EMPTY_INPUT_LINE,
            )

        if len(stripped) > self.max_input_chars:
            return GuardResult(
                blocked=True,
                category="too_long",
                label="输入过长",
                reason=f"输入长度 {len(stripped)} 超过上限 {self.max_input_chars}",
                reply=TOO_LONG_INPUT_LINE,
            )

        for rule, patterns in self._compiled:
            for pattern in patterns:
                if pattern.search(stripped):
                    index = _CATEGORY_REPLY_INDEX.get(rule.category, 0)
                    return GuardResult(
                        blocked=True,
                        category=rule.category,
                        label=rule.label,
                        reason=f"{rule.reason}（命中规则：{pattern.pattern}）",
                        reply=PRE_REFUSAL_LINES[index],
                    )

        return GuardResult(blocked=False)
