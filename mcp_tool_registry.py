"""MCP 风格的进程内工具管理层。

MCP（Model Context Protocol）把工具抽象成三件事：
1. 工具清单 tools/list：name + description + inputSchema（JSON Schema）
2. 工具调用 tools/call：按 name 路由，传入 arguments
3. 统一错误语义：工具失败不抛异常给 Agent，而是转成可观测的失败结果

本项目为了轻量，没有起真正的 MCP Server 进程，而是在进程内实现同样的
“注册 - 描述 - 路由 - 调用”协议。工具本身独立封装在 tools/ 下，新增/删除
工具只需要 register / unregister，Agent 与图结构都不用改。

如果未来要换成真正的 MCP Server，只要把：
- list_tools() 映射为 MCP 的 tools/list
- call_tool() 映射为 MCP 的 tools/call
- ToolContext 里的依赖改成 Server 端资源
即可，Agent 侧调用方式保持不变。
"""
from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from config.character import DEFAULT_PLOT_NODE


@dataclass
class ToolContext:
    """工具执行上下文。

    工具不直接持有全局状态，而是从 context 里拿依赖（依赖注入），
    这样方便单测，也方便未来把存储换成数据库 / 远程服务。
    """

    player_id: str
    current_plot_node: str = DEFAULT_PLOT_NODE
    memory_store: Any = None
    knowledge_base: Any = None


@dataclass
class ToolCallResult:
    """一次工具调用的统一返回结构。"""

    ok: bool
    content: str
    state_updates: dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    tool_name: str = ""

    def observation(self) -> str:
        """转成写回 state.tool_result、供 LLM 观测的文本。"""
        if self.ok:
            return self.content or "（工具执行成功，无返回内容）"
        text = self.content or self.error or "未知错误"
        if text.startswith("工具执行失败"):
            return text
        return f"工具执行失败：{text}"


ToolHandler = Callable[[dict[str, Any], ToolContext], Any]


@dataclass
class ToolDefinition:
    """工具定义：名称、描述、JSON Schema 入参、独立处理函数。"""

    name: str
    description: str
    input_schema: dict[str, Any]
    handler: ToolHandler

    def manifest(self) -> dict[str, Any]:
        """MCP tools/list 风格的工具描述。"""
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": copy.deepcopy(self.input_schema),
        }


_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class MCPToolRegistry:
    """工具注册表：统一注册、描述、路由工具，支持增删。"""

    def __init__(self) -> None:
        self._tools: dict[str, ToolDefinition] = {}

    # ------------------------------------------------------------------
    # 增删查
    # ------------------------------------------------------------------
    def register(self, tool: ToolDefinition, *, replace: bool = False) -> None:
        """注册工具。默认不允许重名；replace=True 可覆盖（更新工具）。"""
        if not isinstance(tool, ToolDefinition):
            raise TypeError("register 只接受 ToolDefinition")
        if not _NAME_RE.match(tool.name):
            raise ValueError(f"非法工具名：{tool.name!r}")
        if not tool.description.strip():
            raise ValueError(f"工具 {tool.name} 缺少 description")
        if not isinstance(tool.input_schema, dict) or tool.input_schema.get("type") != "object":
            raise ValueError(f"工具 {tool.name} 的 input_schema 必须是 object 类型的 JSON Schema")
        if not callable(tool.handler):
            raise TypeError(f"工具 {tool.name} 的 handler 必须可调用")
        if tool.name in self._tools and not replace:
            raise ValueError(f"工具已存在：{tool.name}（如需覆盖请传 replace=True）")
        self._tools[tool.name] = tool

    def unregister(self, name: str) -> ToolDefinition:
        """删除工具；不存在时抛 KeyError。"""
        if name not in self._tools:
            raise KeyError(f"工具不存在：{name}")
        return self._tools.pop(name)

    def has_tool(self, name: str) -> bool:
        return name in self._tools

    def describe(self, name: str) -> dict[str, Any]:
        """返回单个工具的 MCP 风格描述。"""
        if name not in self._tools:
            raise KeyError(f"工具不存在：{name}")
        return self._tools[name].manifest()

    def list_tools(self) -> list[dict[str, Any]]:
        """列出所有工具描述，对应 MCP 的 tools/list。"""
        return [tool.manifest() for tool in self._tools.values()]

    def names(self) -> list[str]:
        return list(self._tools.keys())

    # ------------------------------------------------------------------
    # 调用路由
    # ------------------------------------------------------------------
    def call_tool(
        self,
        name: str,
        arguments: Optional[dict[str, Any]] = None,
        context: Optional[ToolContext] = None,
    ) -> ToolCallResult:
        """按名字路由并执行工具，对应 MCP 的 tools/call。

        约定：任何可预期错误（未知工具、参数不合法、业务校验失败、handler 异常）
        都返回 ok=False 的 ToolCallResult，由 ReAct 把错误当成 Observation 处理。
        """
        if name not in self._tools:
            return ToolCallResult(
                ok=False,
                content=f"未知工具：{name}",
                error="unknown_tool",
                tool_name=name,
            )

        tool = self._tools[name]
        args = {} if arguments is None else arguments
        if not isinstance(args, dict):
            return ToolCallResult(
                ok=False,
                content="参数校验失败：arguments 必须是 JSON 对象",
                error="invalid_arguments",
                tool_name=name,
            )

        try:
            self._validate(tool.input_schema, args, "arguments")
        except ValueError as exc:
            return ToolCallResult(
                ok=False,
                content=f"参数校验失败：{exc}",
                error="invalid_arguments",
                tool_name=name,
            )

        ctx = context or ToolContext(player_id="anonymous", current_plot_node=DEFAULT_PLOT_NODE)
        try:
            raw = tool.handler(args, ctx)
        except Exception as exc:  # noqa: BLE001 - 工具层统一兜底，避免打断 Agent 图
            return ToolCallResult(
                ok=False,
                content=f"工具 {name} 执行异常：{exc}",
                error=type(exc).__name__,
                tool_name=name,
            )

        if isinstance(raw, ToolCallResult):
            raw.tool_name = raw.tool_name or name
            return raw

        if isinstance(raw, dict):
            content = str(raw.get("content", ""))
            ok = bool(raw.get("ok", True))
            updates = raw.get("state_updates") or {}
            if not isinstance(updates, dict):
                return ToolCallResult(
                    ok=False,
                    content="工具返回值不合法：state_updates 必须是 dict",
                    error="invalid_tool_return",
                    tool_name=name,
                )
            return ToolCallResult(
                ok=ok,
                content=content,
                state_updates=updates,
                error=raw.get("error"),
                tool_name=name,
            )

        return ToolCallResult(ok=True, content=str(raw), tool_name=name)

    # ------------------------------------------------------------------
    # 轻量 JSON Schema 校验（只覆盖工具入参用到的子集，避免引入重依赖）
    # ------------------------------------------------------------------
    @classmethod
    def _validate(cls, schema: dict[str, Any], value: Any, path: str) -> None:
        expected_type = schema.get("type")

        if expected_type == "object":
            if not isinstance(value, dict):
                raise ValueError(f"{path} 必须是对象")
            for required in schema.get("required", []):
                if required not in value:
                    raise ValueError(f"缺少必填参数：{required}")
            properties = schema.get("properties", {})
            for key, sub_value in value.items():
                if key in properties:
                    cls._validate(properties[key], sub_value, f"{path}.{key}")
            return

        if expected_type == "string":
            if not isinstance(value, str):
                raise ValueError(f"{path} 必须是字符串")
            if "enum" in schema and value not in schema["enum"]:
                allowed = "、".join(str(x) for x in schema["enum"])
                raise ValueError(f"{path} 必须是以下之一：{allowed}")
            if "minLength" in schema and len(value) < int(schema["minLength"]):
                raise ValueError(f"{path} 长度不能小于 {schema['minLength']}")
            if "maxLength" in schema and len(value) > int(schema["maxLength"]):
                raise ValueError(f"{path} 长度不能超过 {schema['maxLength']}")
            return

        if expected_type == "integer":
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{path} 必须是整数")
            if "minimum" in schema and value < int(schema["minimum"]):
                raise ValueError(f"{path} 不能小于 {schema['minimum']}")
            if "maximum" in schema and value > int(schema["maximum"]):
                raise ValueError(f"{path} 不能大于 {schema['maximum']}")
            return

        if expected_type == "number":
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{path} 必须是数字")
            return

        if expected_type == "boolean":
            if not isinstance(value, bool):
                raise ValueError(f"{path} 必须是布尔值")
            return

        if expected_type == "array":
            if not isinstance(value, list):
                raise ValueError(f"{path} 必须是数组")
            item_schema = schema.get("items")
            if isinstance(item_schema, dict):
                for index, item in enumerate(value):
                    cls._validate(item_schema, item, f"{path}[{index}]")
            return

        # 未声明 type 的 schema 视为不做类型限制（JSON Schema 的默认语义）
