"""MCP 风格工具管理层测试：注册/删除/替换、JSON Schema 校验、四个默认工具。"""
from __future__ import annotations

import pytest

from config.settings import PROJECT_ROOT
from mcp_tool_registry import MCPToolRegistry, ToolContext, ToolDefinition
from memory.long_term_memory import LongTermMemoryStore
from rag.retriever import PlotKnowledgeBase
from tools import build_default_registry

KNOWLEDGE_PATH = PROJECT_ROOT / "rag" / "plot_knowledge.json"


def echo_handler(args, context):  # noqa: ARG001
    return {"ok": True, "content": f"echo:{args['text']}"}


ECHO_TOOL = ToolDefinition(
    name="echo",
    description="回显输入文本（测试用工具）",
    input_schema={
        "type": "object",
        "properties": {"text": {"type": "string", "minLength": 1}},
        "required": ["text"],
    },
    handler=echo_handler,
)


@pytest.fixture
def tool_ctx(tmp_path):
    store = LongTermMemoryStore(tmp_path / "memory")
    knowledge_base = PlotKnowledgeBase.from_json(KNOWLEDGE_PATH)
    ctx = ToolContext(
        player_id="p1",
        current_plot_node="arrival",
        memory_store=store,
        knowledge_base=knowledge_base,
    )
    return ctx, store, knowledge_base


def test_default_registry_exposes_mcp_style_manifests():
    registry = build_default_registry()
    assert registry.names() == [
        "get_character_memory",
        "save_character_memory",
        "query_plot_knowledge",
        "change_plot_branch",
    ]
    manifests = {tool["name"]: tool for tool in registry.list_tools()}
    for name, manifest in manifests.items():
        assert set(manifest.keys()) == {"name", "description", "inputSchema"}
        assert manifest["description"]
        assert manifest["inputSchema"]["type"] == "object"

    assert manifests["query_plot_knowledge"]["inputSchema"]["required"] == ["query"]
    assert manifests["change_plot_branch"]["inputSchema"]["required"] == ["target_node"]
    assert manifests["save_character_memory"]["inputSchema"]["required"] == ["category", "content"]
    assert manifests["get_character_memory"]["inputSchema"].get("required", []) == []


def test_register_replace_unregister_and_route():
    registry = MCPToolRegistry()
    registry.register(ECHO_TOOL)
    assert registry.has_tool("echo")
    assert registry.describe("echo")["name"] == "echo"

    result = registry.call_tool("echo", {"text": "hello"}, ToolContext(player_id="u1"))
    assert result.ok and result.content == "echo:hello"

    with pytest.raises(ValueError):
        registry.register(ECHO_TOOL)

    updated = ToolDefinition(
        name="echo",
        description="回显输入文本 V2",
        input_schema=ECHO_TOOL.input_schema,
        handler=echo_handler,
    )
    registry.register(updated, replace=True)
    assert registry.describe("echo")["description"] == "回显输入文本 V2"

    removed = registry.unregister("echo")
    assert removed.name == "echo"
    assert not registry.has_tool("echo")
    with pytest.raises(KeyError):
        registry.describe("echo")
    with pytest.raises(KeyError):
        registry.unregister("echo")

    missing = registry.call_tool("echo", {"text": "hello"})
    assert not missing.ok
    assert "未知工具" in missing.content
    assert missing.observation().startswith("工具执行失败：")


def test_tool_returned_state_updates_are_exposed(tool_ctx):
    ctx, _, _ = tool_ctx
    registry = build_default_registry()
    result = registry.call_tool("change_plot_branch", {"target_node": "rain_night"}, ctx)
    assert result.ok
    assert result.state_updates == {"current_plot_node": "rain_night"}
    # 工具本身不直接改 ctx，状态更新由 Agent 的 tool_node 回写 State
    assert ctx.current_plot_node == "arrival"


def test_json_schema_validation_and_handler_errors():
    registry = MCPToolRegistry()
    registry.register(ECHO_TOOL)

    missing = registry.call_tool("echo", {})
    assert not missing.ok and "参数校验失败" in missing.content and "缺少必填参数" in missing.content

    empty = registry.call_tool("echo", {"text": ""})
    assert not empty.ok and "长度不能小于 1" in empty.content

    wrong_type = registry.call_tool("echo", {"text": 123})
    assert not wrong_type.ok and "必须是字符串" in wrong_type.content

    not_object = registry.call_tool("echo", "oops")  # type: ignore[arg-type]
    assert not not_object.ok and "必须是 JSON 对象" in not_object.content

    def boom_handler(args, context):  # noqa: ARG001
        raise RuntimeError("boom")

    registry.register(
        ToolDefinition(
            name="boom",
            description="故意抛异常的工具",
            input_schema={"type": "object", "properties": {}},
            handler=boom_handler,
        )
    )
    failed = registry.call_tool("boom", {})
    assert not failed.ok
    assert "执行异常" in failed.content and "boom" in failed.content
    assert failed.observation().startswith("工具执行失败：")


def test_memory_tools_filter_save_and_read_long_term_memory(tool_ctx):
    ctx, store, _ = tool_ctx
    registry = build_default_registry()

    low = registry.call_tool(
        "save_character_memory",
        {"category": "identity", "content": "玩家自称沈青，是来临安寻访故人的少侠", "importance": 2},
        ctx,
    )
    assert not low.ok and "不够关键" in low.content

    chitchat = registry.call_tool(
        "save_character_memory",
        {"category": "identity", "content": "今天天气不错", "importance": 5},
        ctx,
    )
    assert not chitchat.ok and "闲聊" in chitchat.content

    invalid_category = registry.call_tool(
        "save_character_memory",
        {"category": "chitchat", "content": "随便聊聊", "importance": 3},
        ctx,
    )
    assert not invalid_category.ok and "参数校验失败" in invalid_category.content

    saved = registry.call_tool(
        "save_character_memory",
        {"category": "identity", "content": "玩家自称沈青，是来临安寻访故人的少侠", "importance": 4},
        ctx,
    )
    assert saved.ok and "已写入长期记忆（身份）" in saved.content
    assert len(store.load("p1")) == 1

    duplicated = registry.call_tool(
        "save_character_memory",
        {"category": "identity", "content": "玩家自称沈青，是来临安寻访故人的少侠", "importance": 4},
        ctx,
    )
    assert duplicated.ok and "已有相同记录" in duplicated.content

    recalled = registry.call_tool("get_character_memory", {"query": "沈青"}, ctx)
    assert recalled.ok
    assert "沈青" in recalled.content and "（身份）" in recalled.content

    empty = registry.call_tool(
        "get_character_memory",
        {},
        ToolContext(
            player_id="p2",
            memory_store=store,
            knowledge_base=ctx.knowledge_base,
        ),
    )
    assert empty.ok and "暂无长期记忆" in empty.content


def test_plot_tools_branch_transition_and_rag(tool_ctx):
    ctx, _, _ = tool_ctx
    registry = build_default_registry()

    # 不能跨节点跳转：arrival 只能到 rain_night
    invalid = registry.call_tool("change_plot_branch", {"target_node": "secret_passage"}, ctx)
    assert not invalid.ok
    assert "只能进入" in invalid.content and "rain_night" in invalid.content
    assert invalid.state_updates == {}

    # 同节点也拒绝
    same = registry.call_tool("change_plot_branch", {"target_node": "arrival"}, ctx)
    assert not same.ok and "已经处于" in same.content

    valid = registry.call_tool("change_plot_branch", {"target_node": "rain_night"}, ctx)
    assert valid.ok
    assert valid.state_updates == {"current_plot_node": "rain_night"}

    ctx.current_plot_node = "rain_night"
    rag = registry.call_tool("query_plot_knowledge", {"query": "东厢雨夜叩门"}, ctx)
    assert rag.ok
    assert "叩响" in rag.content and "黑衣人" in rag.content
    assert "来源：" in rag.content

    missing_query = registry.call_tool("query_plot_knowledge", {}, ctx)
    assert not missing_query.ok and "缺少必填参数：query" in missing_query.content

    bad_column = registry.call_tool(
        "change_plot_branch",
        {"target_node": "rain_night"},
        ToolContext(
            player_id="p1",
            current_plot_node="unknown_node",
            memory_store=ctx.memory_store,
            knowledge_base=ctx.knowledge_base,
        ),
    )
    assert not bad_column.ok and "未知的当前剧情节点" in bad_column.content
