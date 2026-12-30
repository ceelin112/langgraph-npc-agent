"""剧情相关工具：query_plot_knowledge / change_plot_branch。"""
from __future__ import annotations

from config.character import PLOT_NODES, allowed_next_nodes, plot_node_title
from mcp_tool_registry import ToolContext, ToolDefinition, ToolCallResult

QUERY_PLOT_KNOWLEDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "query": {
            "type": "string",
            "description": "要检索的剧情问题或关键词，例如：后山旧佛堂有什么传闻。",
            "minLength": 1,
            "maxLength": 200,
        },
        "top_k": {
            "type": "integer",
            "description": "最多返回几条资料，默认 3，最大 5。",
            "minimum": 1,
            "maximum": 5,
        },
    },
    "required": ["query"],
}

CHANGE_PLOT_BRANCH_SCHEMA = {
    "type": "object",
    "properties": {
        "target_node": {
            "type": "string",
            "enum": list(PLOT_NODES.keys()),
            "description": (
                "目标剧情节点 id。只能进入当前节点 next 列表里的节点："
                "arrival→rain_night→letter→(secret_passage 或 ending)→ending。"
            ),
        },
        "reason": {
            "type": "string",
            "description": "切换原因（可选），例如玩家选择开门、追查佛堂等。",
            "maxLength": 100,
        },
    },
    "required": ["target_node"],
}


def query_plot_knowledge(arguments: dict, context: ToolContext) -> dict:
    """RAG 检索剧情知识库；检索层按当前剧情节点过滤，防止提前剧透。"""
    knowledge_base = context.knowledge_base
    if knowledge_base is None:
        return {"ok": False, "content": "剧情知识库未初始化"}

    query = str(arguments["query"]).strip()
    top_k = int(arguments.get("top_k", 3) or 3)
    hits = knowledge_base.search(query, current_plot_node=context.current_plot_node, top_k=top_k)
    if not hits:
        return {"ok": True, "content": "未找到相关剧情资料。"}

    lines = []
    for index, hit in enumerate(hits, start=1):
        lines.append(f"{index}. {hit.content}（来源：{hit.citation()}）")
    return {"ok": True, "content": "\n".join(lines)}


def change_plot_branch(arguments: dict, context: ToolContext) -> dict | ToolCallResult:
    """切换剧情分支节点，校验当前节点是否允许进入目标节点。"""
    current_node = context.current_plot_node
    if current_node not in PLOT_NODES:
        return {"ok": False, "content": f"未知的当前剧情节点：{current_node}"}

    target_node = str(arguments["target_node"])
    if target_node == current_node:
        return {"ok": False, "content": f"已经处于「{plot_node_title(current_node)}」节点"}

    allowed = allowed_next_nodes(current_node)
    if target_node not in allowed:
        allowed_text = "、".join(f"「{plot_node_title(node)}」({node})" for node in allowed) or "无"
        return {
            "ok": False,
            "content": (
                f"当前节点「{plot_node_title(current_node)}」之后只能进入：{allowed_text}，"
                f"不能直接跳到「{plot_node_title(target_node)}」。"
            ),
        }

    target = PLOT_NODES[target_node]
    content = (
        f"已切换剧情分支：从「{plot_node_title(current_node)}」进入「{target['title']}」"
        f"（节点 id：{target_node}）。当前节点提示：{target['summary']}"
    )
    return {
        "ok": True,
        "content": content,
        "state_updates": {"current_plot_node": target_node},
    }


query_plot_knowledge_tool = ToolDefinition(
    name="query_plot_knowledge",
    description=(
        "检索听雨楼剧情知识库，获取世界观、客栈格局、人物旧事、当前节点已解锁的剧情事实。"
        "当玩家打听传闻、旧事、地点、人物来历，或你需要确认剧情细节以防编造时调用。"
        "检索结果已经按当前剧情节点过滤，不会返回未解锁的剧透。"
    ),
    input_schema=QUERY_PLOT_KNOWLEDGE_SCHEMA,
    handler=query_plot_knowledge,
)

change_plot_branch_tool = ToolDefinition(
    name="change_plot_branch",
    description=(
        "切换剧情分支节点（推动剧情进入下一幕或选择分支）。"
        "只有玩家明确要推进剧情、做出关键选择，或剧情条件满足时才调用；"
        "目标节点必须在当前节点允许的 next 列表内，不能跨节点跳跃。"
    ),
    input_schema=CHANGE_PLOT_BRANCH_SCHEMA,
    handler=change_plot_branch,
)
