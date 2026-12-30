"""工具集合：统一构建默认 MCP 风格工具注册表。"""
from __future__ import annotations

from mcp_tool_registry import MCPToolRegistry
from tools.memory_tools import get_character_memory_tool, save_character_memory_tool
from tools.plot_tools import change_plot_branch_tool, query_plot_knowledge_tool

DEFAULT_TOOLS = (
    get_character_memory_tool,
    save_character_memory_tool,
    query_plot_knowledge_tool,
    change_plot_branch_tool,
)


def build_default_registry() -> MCPToolRegistry:
    """注册四个默认工具，返回可继续增删工具的注册表实例。"""
    registry = MCPToolRegistry()
    for tool in DEFAULT_TOOLS:
        registry.register(tool)
    return registry


__all__ = [
    "DEFAULT_TOOLS",
    "build_default_registry",
    "change_plot_branch_tool",
    "get_character_memory_tool",
    "query_plot_knowledge_tool",
    "save_character_memory_tool",
]
