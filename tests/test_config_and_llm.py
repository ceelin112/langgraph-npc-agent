"""配置校验、LLM 输出解析与通义千问适配器的可测部分（不触网）。"""
from __future__ import annotations

import pytest

from config.character import DEFAULT_PLOT_NODE
from config.settings import Settings
from llm.npc_llm import (
    BAD_DRAFT_LINE,
    FaultyDraftLLM,
    TongyiNPCLLM,
    create_llm,
    extract_json_object,
    normalize_decision,
)
from tests.fakes import CLEAN_REWRITE, ScriptedNPCLLM, final
from tools import build_default_registry


def test_settings_require_api_key():
    assert Settings(dashscope_api_key="  sk-test  ").require_api_key() == "sk-test"
    with pytest.raises(ValueError, match="DASHSCOPE_API_KEY"):
        Settings(dashscope_api_key="").require_api_key()
    with pytest.raises(ValueError, match="DASHSCOPE_API_KEY"):
        Settings(dashscope_api_key="   ").require_api_key()


def test_create_llm_builds_tongyi_and_requires_key():
    llm = create_llm(Settings(dashscope_api_key="sk-test", dashscope_model="qwen-plus"))
    assert isinstance(llm, TongyiNPCLLM)
    assert llm.mode == "tongyi"
    assert llm.model == "qwen-plus"

    with pytest.raises(ValueError, match="DASHSCOPE_API_KEY"):
        create_llm(Settings(dashscope_api_key=""))


def test_extract_json_object_tolerates_code_fence_and_noise():
    fenced = '```json\n{"thought": "查资料", "action": "tool", "tool_name": "query_plot_knowledge", "arguments": {"query": "后山"}, "reply": ""}\n```'
    data = extract_json_object(fenced)
    assert data is not None
    assert data["action"] == "tool" and data["arguments"] == {"query": "后山"}

    noisy = '好的，这是我的决策：{"thought":"直接回答","action":"final","tool_name":"","arguments":{},"reply":"客官请用茶。"} 希望有帮助'
    noisy_data = extract_json_object(noisy)
    assert noisy_data is not None and noisy_data["reply"] == "客官请用茶。"

    assert extract_json_object("这不是 JSON") is None
    assert extract_json_object("[1, 2, 3]") is None


def test_normalize_decision_handles_tool_final_reflection_and_bad_json():
    good_tool = {
        "thought": "先查剧情知识库",
        "action": "tool",
        "tool_name": "query_plot_knowledge",
        "arguments": {"query": "后山"},
        "reply": "",
    }
    decision = normalize_decision(good_tool, "")
    assert decision["action"] == "tool"
    assert decision["tool_name"] == "query_plot_knowledge"
    assert decision["arguments"] == {"query": "后山"}

    # 反思重写阶段禁止调用工具：强制降级为 final
    forced = normalize_decision(good_tool, "", allow_tool=False)
    assert forced["action"] == "final"
    assert forced["tool_name"] is None and forced["arguments"] == {}

    good_final = {
        "thought": "直接回答",
        "action": "final",
        "tool_name": "",
        "arguments": {},
        "reply": "客官里面请。",
    }
    final = normalize_decision(good_final, "")
    assert final["action"] == "final" and final["reply"] == "客官里面请。"

    # 模型输出缺了闭合花括号：尽量从原文里抢救 reply
    malformed = '{"thought":"直接回答","action":"final","reply":"客官请喝茶。"'
    rescued = normalize_decision(None, malformed)
    assert rescued["action"] == "final" and rescued["reply"] == "客官请喝茶。"

    # 纯文本输出（完全没按 JSON）：当成台词，后续交给后置护栏校验
    plain = normalize_decision(None, "客官，外头雨大，先喝碗热茶。")
    assert plain["action"] == "final" and "热茶" in plain["reply"]

    # 脏 JSON 且提取不到 reply：不把花括号内容直接当台词
    garbage = normalize_decision(None, '{"action": "tool"')
    assert garbage["action"] == "final" and garbage["reply"] == ""

    # 未知 action 当成 final
    weird = normalize_decision({"thought": "x", "action": "dance", "reply": "客官请坐。"}, "")
    assert weird["action"] == "final" and weird["reply"] == "客官请坐。"


def test_faulty_draft_llm_delegates_and_injects_only_for_trigger():
    base = ScriptedNPCLLM([final("客官请用茶。"), final("客官请先坐。"), final(CLEAN_REWRITE)])
    shaky = FaultyDraftLLM(base, trigger_message="触发消息", fail_times=1)
    ctx = {
        "user_message": "普通消息",
        "reflection_pending": False,
        "tool_result": None,
        "tool_call_count": 0,
        "max_tool_calls": 3,
        "current_plot_node": DEFAULT_PLOT_NODE,
    }
    normal = shaky.think(ctx)
    assert normal["reply"] == "客官请用茶。"

    ctx["user_message"] = "触发消息"
    bad = shaky.think(ctx)
    assert bad["reply"] == BAD_DRAFT_LINE
    assert "玩家" in bad["reply"] and "AI" in bad["reply"]
    # 只注入一次；后续调用交还给底层模型
    rewritten = shaky.think({**ctx, "reflection_pending": True})
    assert rewritten["reply"] == CLEAN_REWRITE


def test_tongyi_adapter_builds_prompt_and_history_without_network():
    llm = TongyiNPCLLM(api_key="sk-test", model="qwen-plus")
    assert llm.mode == "tongyi"

    registry = build_default_registry()
    ctx = {
        "player_id": "p1",
        "user_message": "当前问题",
        "messages": [
            {"role": "user", "content": "你好"},
            {"role": "assistant", "content": "客官里面请。"},
            {"role": "user", "content": "当前问题"},
        ],
        "context_summary": "此前聊过后山佛堂。",
        "long_term_memory_refs": [
            {"category": "identity", "content": "玩家自称沈青，是来临安寻访故人的少侠。"}
        ],
        "current_plot_node": "arrival",
        "tools": registry.list_tools(),
        "react_steps": [],
        "tool_result": None,
        "tool_call_count": 0,
        "max_tool_calls": 3,
        "reflection_pending": False,
        "reflection_notes": "",
        "previous_reply": "",
    }

    system_prompt = llm._build_system_prompt(ctx)
    assert "阿禾" in system_prompt and "听雨客栈" in system_prompt
    assert "query_plot_knowledge" in system_prompt and "change_plot_branch" in system_prompt
    assert "当前剧情节点" in system_prompt and "沈青" in system_prompt
    assert "此前聊过后山佛堂" in system_prompt

    human_prompt = llm._build_human_prompt(ctx)
    assert "当前问题" in human_prompt and "JSON" in human_prompt

    history = llm._to_langchain_history(ctx)
    # 当前用户消息已由 human_prompt 承载，不应在 history 里重复
    assert len(history) == 2
    assert history[0].content == "你好"
    assert history[1].content == "客官里面请。"

    reflection_ctx = {
        **ctx,
        "reflection_pending": True,
        "reflection_notes": "出现玩家字眼，请重写",
        "previous_reply": "好的玩家，...",
    }
    reflection_prompt = llm._build_human_prompt(reflection_ctx)
    assert "反思重写" in reflection_prompt and "禁止调用任何工具" in reflection_prompt
