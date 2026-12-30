"""长期记忆相关工具：get_character_memory / save_character_memory。

每个工具独立定义 handler 与 JSON Schema，不依赖 Agent 或 LangGraph；
依赖通过 ToolContext 注入，方便单测和替换存储实现。
"""
from __future__ import annotations

from mcp_tool_registry import ToolContext, ToolDefinition
from memory.long_term_memory import CATEGORY_LABELS, MAX_CONTENT_CHARS, SAVEABLE_CATEGORIES

GET_CHARACTER_MEMORY_SCHEMA = {
    "type": "object",
    "properties": {
        "query": {
            "type": "string",
            "description": "检索关键词（如玩家姓名、约定、剧情选择）。留空时按重要性和新近度返回。",
            "maxLength": 100,
        },
        "top_k": {
            "type": "integer",
            "description": "最多返回几条，默认 3。",
            "minimum": 1,
            "maximum": 5,
        },
    },
}

SAVE_CHARACTER_MEMORY_SCHEMA = {
    "type": "object",
    "properties": {
        "category": {
            "type": "string",
            "enum": list(SAVEABLE_CATEGORIES),
            "description": (
                "记忆类别：identity=玩家身份，plot_choice=过往剧情选择，"
                "preference=明显偏好，relationship=人物关系，goal=目标/托付。"
            ),
        },
        "content": {
            "type": "string",
            "description": (
                "用第三人称简洁记录关键信息，例如：玩家自称沈青，选了帮黑衣人。"
                "只保存身份、剧情选择等关键剧情信息，寒暄闲聊不要保存。"
            ),
            "minLength": 4,
            "maxLength": MAX_CONTENT_CHARS,
        },
        "importance": {
            "type": "integer",
            "description": "重要性 1-5，关键身份/剧情选择建议 4-5；低于 3 不会写入。默认 3。",
            "minimum": 1,
            "maximum": 5,
        },
    },
    "required": ["category", "content"],
}


def get_character_memory(arguments: dict, context: ToolContext) -> dict:
    """读取 NPC 保存的玩家长期记忆。"""
    store = context.memory_store
    if store is None:
        return {"ok": False, "content": "长期记忆存储未初始化"}

    query = str(arguments.get("query", "") or "").strip()
    top_k = int(arguments.get("top_k", 3) or 3)
    memories = store.search(context.player_id, query=query, top_k=top_k)
    if not memories:
        return {
            "ok": True,
            "content": "暂无长期记忆：这位客官此前没有留下重要记录。",
        }

    lines = []
    for index, memory in enumerate(memories, start=1):
        label = CATEGORY_LABELS.get(memory.get("category", ""), "其他")
        lines.append(f"{index}. （{label}）{memory.get('content', '')}")
    return {"ok": True, "content": "\n".join(lines)}


def save_character_memory(arguments: dict, context: ToolContext) -> dict:
    """把玩家身份、过往剧情选择等关键信息写入长期记忆。"""
    store = context.memory_store
    if store is None:
        return {"ok": False, "content": "长期记忆存储未初始化"}

    category = str(arguments["category"])
    content = str(arguments["content"]).strip()
    importance = int(arguments.get("importance", 3))

    entry, message = store.save(
        context.player_id,
        category=category,
        content=content,
        importance=importance,
        source="npc_tool",
    )
    if entry is None:
        # 重复记录不算错误：告诉模型“已经记着”，避免它反复重试保存
        if "已有相同记录" in message:
            return {"ok": True, "content": message}
        return {"ok": False, "content": message}

    label = CATEGORY_LABELS.get(category, category)
    return {
        "ok": True,
        "content": f"已写入长期记忆（{label}）：{content}",
    }


get_character_memory_tool = ToolDefinition(
    name="get_character_memory",
    description=(
        "读取 NPC 保存的玩家长期记忆（玩家身份、过往剧情选择、偏好、关系、目标）。"
        "当玩家问你是否还记得他/她、问以前发生过什么、或你需要回忆之前的约定时调用。"
    ),
    input_schema=GET_CHARACTER_MEMORY_SCHEMA,
    handler=get_character_memory,
)

save_character_memory_tool = ToolDefinition(
    name="save_character_memory",
    description=(
        "把玩家的关键信息持久化到长期记忆，跨会话可读取。只保存玩家明确交代的身份、"
        "重要剧情选择、明显偏好、人物关系或托付目标；寒暄、天气、闲话等不重要内容不要调用。"
        "content 用第三人称简洁记录，importance 建议 4 或 5。"
    ),
    input_schema=SAVE_CHARACTER_MEMORY_SCHEMA,
    handler=save_character_memory,
)
