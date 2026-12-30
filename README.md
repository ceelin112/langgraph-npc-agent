# 听雨客栈 NPC Agent「阿禾」

一个完整的 Agent 实战项目：古风客栈 NPC「阿禾」，固定人设、不会出戏；用 **LangGraph StateGraph + ReAct + MCP 风格工具层 + RAG + 长短记忆 + 双层护栏** 跑通完整剧情对话。

- **真实通义千问链路**：基于 LangChain `ChatTongyi`（默认 `qwen-plus`），从 `.env` 或环境变量读取 `DASHSCOPE_API_KEY`。
- **工具调用稳定**：模型按 JSON 协议决策「思考 → 调工具 → 看观测 → 回答」，prompt 里内置工具决策硬规则 + few-shot 示例，4 个工具都能按预期触发。
- **代码有注释、有单测**：66 个 pytest 用例覆盖工具层、RAG、记忆、护栏、ReAct 与反思闭环；单测用脚本化 LLM 替身（`tests/fakes.py`），不触网。

---

## 1. 快速开始

环境：Python 3.10+（实测 3.13），Windows / macOS / Linux 均可。

```bash
cd ahe-npc-agent
python -m pip install -r requirements.txt

# 1) 交互对话（读取 .env / 环境变量里的 DASHSCOPE_API_KEY）
python main.py

# 2) 指定玩家 id（隔离短期会话与长期记忆）
python main.py --player shen_qing

# 3) 演示后置反思护栏：真实模型先生成一版出戏草稿 → 被驳回重写 → 连续违规走固定兜底
python main.py --reflect

# 4) 运行测试（脚本化 LLM 替身，不触网）
python -m pytest -q
```

配置 API Key：

```bash
cp .env.example .env
# 编辑 .env，填入 DASHSCOPE_API_KEY=sk-xxxx
# 或者不建 .env，直接在系统环境变量里设置 DASHSCOPE_API_KEY
python main.py
```

> 未配置 `DASHSCOPE_API_KEY` 时启动会直接给出配置指引并退出，不会让程序跑到一半才报错。

### 交互命令

| 命令 | 作用 |
| --- | --- |
| `/help` | 查看命令 |
| `/state` | 查看会话状态与最近一轮完整 State 轨迹（ReAct 步骤、护栏、长期记忆引用） |
| `/tools` | 查看 MCP 风格工具清单（name / description / inputSchema） |
| `/memory` | 查看当前玩家的长期记忆 |
| `/reset` | 重置本次会话（短期记忆与剧情节点，长期记忆保留） |
| `/reflect` | 演示后置反思护栏与固定兜底 |
| `/quit` | 退出 |

---

## 2. 目录结构

```text
ahe-npc-agent/
├── main.py                      # 入口：交互对话、反思护栏演示、CLI 命令
├── agent_graph.py               # LangGraph 主流程：8 个节点、条件边、ReAct / 反思闭环
├── state_schema.py              # TypedDict StateSchema（对话/记忆/剧情/工具/护栏全部状态）
├── mcp_tool_registry.py         # MCP 风格工具管理层：注册/描述/路由/JSON Schema 校验
├── config/
│   ├── settings.py              # 运行参数（Key 校验、上下文预算、重试次数等）
│   └── character.py             # 阿禾人设卡、固定台词、剧情节点图、剧透规则
├── tools/
│   ├── memory_tools.py          # get_character_memory / save_character_memory
│   ├── plot_tools.py            # query_plot_knowledge / change_plot_branch
│   └── __init__.py              # build_default_registry()
├── rag/
│   ├── plot_knowledge.json      # 剧情知识库（带 allowed_nodes 解锁节点元数据）
│   └── retriever.py             # 分块 + 字符二元组/关键词稀疏检索 + 节点过滤
├── memory/
│   ├── long_term_memory.py      # 长期记忆 JSON 持久化：写入过滤、去重、召回
│   └── context_manager.py       # 短期上下文管理：滑动窗口 + 摘要压缩 + token 估算
├── guardrails/
│   ├── pre_guardrail.py         # 前置护栏：规则拦截，返回固定角色拒绝台词
│   └── post_guardrail.py        # 后置护栏：人设/世界观/剧透规则 + 可选 LLM 审校
├── llm/
│   └── npc_llm.py               # 通义千问适配器 + 工具决策提示词 + 护栏演示包装器
├── tests/                       # 66 个 pytest 用例（脚本化 LLM 替身、临时目录隔离）
├── requirements.txt
├── .env.example                 # 环境变量模板
└── data/long_term_memory/       # 运行时生成，按 player_id 隔离的长期记忆 JSON
```

---

## 3. 总体架构与流程图

```mermaid
flowchart TD
    START([START]) --> PRE["pre_guardrail<br/>前置护栏"]
    PRE -- blocked --> FIN["finalize<br/>写回短期记忆并输出"]
    PRE -- ok --> UPD["update_state<br/>追加用户消息 / 召回长期记忆引用"]
    UPD --> CTX["context_manager<br/>滑动窗口 + 摘要压缩"]
    CTX --> THINK["react_think<br/>Think → Action / Final"]
    THINK -- "need_tool = true" --> TOOL["tool_node<br/>MCP 注册表路由执行"]
    TOOL --> THINK
    THINK -- "action = final" --> POST["post_guardrail<br/>规则 + LLM 反思校验"]
    POST -- passed --> FIN
    POST -- "fail 且未超上限" --> THINK
    POST -- "fail 且达到上限" --> FB["fallback<br/>固定兜底台词"]
    FB --> FIN
    FIN --> END([END])
```

完整一轮顺序：

**用户输入 → 前置护栏校验 → 更新状态（追加用户消息 + 召回长期记忆引用）→ 上下文窗口管理（截断 / 摘要）→ ReAct 思考判断 → MCP 工具调度 → 工具执行 → 结果回写 State →（再思考生成候选台词）→ 后置反思护栏校验 → 输出角色台词。**

> 与需求清单的节点顺序有一处有意的工程调整：`context_manager` 放在 ReAct 入口，而不是工具执行之后。原因是第一次 `react_think` 也要调用 LLM，必须在任何模型调用之前就问历史消息做预算；工具观测只放在 `state.tool_result` 与 `react_steps` 中，不写入 `messages`，所以不会撑爆短期窗口。其余节点与需求一一对应。

### 8 个节点职责（源码：`agent_graph.py`）

| 节点 | 源码位置 | 做什么 |
| --- | --- | --- |
| `pre_guardrail` | `agent_graph.py:145` | 调 `PreGuardrail.check`；命中就写入固定拒绝台词，条件边直走 `finalize`，不进入 ReAct、不调用 LLM |
| `update_state` | `agent_graph.py:177` | 把本轮用户消息追加进 `messages`；按 `player_id` 召回 Top3 长期记忆引用；重置单轮临时字段 |
| `context_manager` | `agent_graph.py:212` | 调用 `ContextManager.manage`，超条数 / 超 token 预算就滑窗截断并把旧消息压进摘要 |
| `react_think` | `agent_graph.py:225` | 调 LLM 输出 `thought / action / tool_name / arguments / reply`；判断调用工具还是给最终台词 |
| `tool_node` | `agent_graph.py:313` | 构造 `ToolContext`，通过 `MCPToolRegistry.call_tool` 路由执行，写回 `tool_result`、`react_steps`，应用 `state_updates` |
| `post_guardrail` | `agent_graph.py:351` | 校验候选台词；通过则置 `post_check_passed=True`；失败累加 `reflection_retry_count`、写反思意见并告警 |
| `fallback` | `agent_graph.py:404` | 重写次数用尽后写入固定兜底台词，保证最终输出一定安全 |
| `finalize` | `agent_graph.py:430` | 正常路径只追加 AI 台词；前置拦截路径用脱敏占位保留轮次（不写回原始违规输入）；返回最终 State |

条件路由：`_route_after_pre`（`agent_graph.py:169`）、`_route_after_think`（`agent_graph.py:307`）、`_route_after_post`（`agent_graph.py:392`）。构图入口：`NPCAgent._build_graph`（`agent_graph.py:108`）。

### StateSchema 字段（源码：`state_schema.py:26`）

用 `TypedDict` 定义，LangGraph 按字段名合并节点返回值；本项目所有字段都是整字段覆盖，`messages` 的追加与截断由节点显式控制，方便讲解与调试。

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `player_id` | `str` | 玩家 id，隔离长期记忆与会话 |
| `user_message` | `str` | 本轮用户输入 |
| `messages` | `list[ChatMessage]` | 短期记忆：本次会话的已完成轮次对话 `{role, content}` |
| `context_summary` | `str` | 被上下文管理压缩后的旧对话摘要 |
| `context_truncated` | `bool` | 本轮是否触发过截断 / 摘要压缩 |
| `long_term_memory_refs` | `list[dict]` | 本轮从长期存储召回的引用（含相关度分数），供 prompt 参考 |
| `current_plot_node` | `str` | 当前剧情节点 id（`arrival` / `rain_night` / `letter` / `secret_passage` / `ending`） |
| `need_tool` | `bool` | ReAct 判断本轮是否需要调用工具 |
| `planned_tool` / `tool_args` | `str \| None` / `dict` | 计划调用的工具与参数 |
| `tool_result` | `str \| None` | 最近一次工具的观测文本（成功内容或“工具执行失败：…”） |
| `llm_output` | `str` | 候选台词；通过护栏后即最终角色台词 |
| `react_steps` | `list[dict]` | ReAct / 护栏轨迹（think、observation、reflection、guardrail、fallback） |
| `tool_call_count` | `int` | 本轮已调用工具次数，用于上限控制 |
| `reflection_flag` | `bool` | 反思标记：本轮是否因后置校验失败进入过重写 |
| `reflection_notes` | `str` | 驳回原因 + 重写意见，重写时带进 prompt |
| `reflection_retry_count` | `int` | 后置校验失败次数 / 重试计数，用于判断是否超过 `max_reflection_retries` |
| `post_check_passed` | `bool` | 后置校验是否通过（条件边用） |
| `guardrail_alert` | `bool` | 护栏告警标记：本轮是否触发过前置或后置护栏 |
| `guardrail_source` / `guardrail_reason` | `str` | 来源（`pre` / `post`）与原因，便于审计展示 |

初始状态构造：`create_initial_state`（`state_schema.py:74`）；单轮会话封装：`NPCAgent.chat`（`agent_graph.py:455`）。

---

## 4. 核心机制实现说明

### 4.1 ReAct 推理循环

实现方式：模型每次输出一个 JSON 决策：

```json
{"thought": "先查剧情知识库", "action": "tool", "tool_name": "query_plot_knowledge", "arguments": {"query": "后山"}, "reply": ""}
{"thought": "信息足够", "action": "final", "tool_name": "", "arguments": {}, "reply": "客官问的这些……"}
```

- `react_think`（`agent_graph.py:225`）解析决策：`action=tool` 走 `tool_node`，`action=final` 走 `post_guardrail`；
- `tool_node` 把工具结果写入 `state.tool_result`，并追加 `observation` 轨迹，随后回到 `react_think`；
- 循环上限 `MAX_TOOL_CALLS=3`，超过后 `allow_tool=False`，强制走最终回答；
- 工具异常 / 参数错误 / 未知工具都转成 `ok=False` 的观测文本，让模型看得到错误并用角色口吻解释，而不是让图崩溃；
- 通义千问适配器：`TongyiNPCLLM.think`（`llm/npc_llm.py:269`），使用 `ChatPromptTemplate + MessagesPlaceholder + ChatTongyi`。系统提示词在 `_build_system_prompt`（`llm/npc_llm.py:293`），其中 `_TOOL_DECISION_RULES`（`llm/npc_llm.py:220`）用“硬规则 + 3 个 few-shot 示例”明确告诉模型什么时候必须调工具（打听剧情/交代身份/询问记忆/推进剧情），解决真实模型容易跳过工具、直接在台词里编设定或忘记写记忆的问题；
- 为什么不用 `create_react_agent` 或 bind_tools：本项目要显式展示“Thought → Action → Observation → 再思考”的每一步状态，并且工具清单、JSON 协议、反思阶段禁用工具、错误观测语义都要统一控制；把 ReAct 做成图里的显式循环，每个阶段都能在 State 与源码里找到落点。生产环境可以换成模型原生 tool calling 提升结构化稳定性，工具层与状态结构不变。

### 4.2 MCP 风格工具管理层

MCP 把工具抽象成 `tools/list`（name + description + inputSchema）与 `tools/call`（按 name 路由 + arguments）。本项目在进程内实现同构协议（`mcp_tool_registry.py`）：

- `ToolDefinition`（L66）：`name`、`description`、`input_schema`、独立 `handler`；
- `MCPToolRegistry.list_tools`（L126）/ `describe`（L120）：输出 MCP 风格清单；
- `MCPToolRegistry.call_tool`（L136）：未知工具、参数校验失败、handler 异常都统一返回 `ToolCallResult(ok=False)`；
- `register`（L95）支持 `replace=True` 更新，`unregister`（L111）删除工具；
- `_validate`（L215）做了轻量 JSON Schema 校验（object / string / integer / enum / length / range / array），不引入重依赖；
- `ToolContext`（L29）用依赖注入把 `memory_store`、`knowledge_base`、`player_id`、`current_plot_node` 传给工具，工具本身不持有全局状态。

| 工具 | 源码 | 作用 | 关键设计 |
| --- | --- | --- | --- |
| `get_character_memory` | `tools/memory_tools.py:59` | 读取玩家长期记忆 | 相关度 + 重要性 + 新近度；查不到关键词时按重要性回退 |
| `save_character_memory` | `tools/memory_tools.py:81` | 持久化玩家身份 / 剧情选择等 | 类别枚举 + 重要性门槛（≥3）+ 闲聊正则拦截 + 去重 |
| `query_plot_knowledge` | `tools/plot_tools.py:47` | RAG 检索剧情知识库 | 检索层按当前节点过滤 `allowed_nodes`，防剧透 |
| `change_plot_branch` | `tools/plot_tools.py:65` | 切换剧情分支节点 | 校验节点图 `next`，合法才返回 `state_updates.current_plot_node` |

新增 / 删除工具示例（`tools/__init__.py::build_default_registry` 只负责注册四个默认工具，图和 Agent 不感知具体工具）：

```python
registry = build_default_registry()
registry.register(ToolDefinition(name="roll_dice", description="...", input_schema={...}, handler=fn))
registry.unregister("query_plot_knowledge")   # 删除后模型工具清单里立刻消失
```

如何换成真正的 MCP Server：把 `list_tools()` 映射为 MCP `tools/list`，把 `call_tool()` 映射为 `tools/call`，工具 handler 搬到 Server 端并声明同样的 JSON Schema；Agent 侧 `tool_node` 只需要把本地调用换成 MCP Client 调用，State 与图不变。这是“MCP 风格”而不是直接依赖 MCP SDK 的原因：保持项目轻量，同时把协议边界设计对。

### 4.3 记忆体系：短期 vs 长期

| 维度 | 短期记忆 | 长期记忆 |
| --- | --- | --- |
| 存储位置 | LangGraph `State.messages` + `State.context_summary` | `data/long_term_memory/{player_id}.json` |
| 生命周期 | 本次会话（`NPCAgent` 实例） | 跨会话、跨进程 |
| 内容 | 最近若干轮对话原文 + 摘要 | 玩家身份、剧情选择、偏好、关系、目标等关键信息 |
| 写入方式 | 节点自动追加 | 只有 ReAct 调用 `save_character_memory` 才写入 |
| 容量控制 | `MAX_HISTORY_MESSAGES` + token 预算 | 去重 + 只收关键信息，单条 ≤200 字 |

**短期上下文管理**（`memory/context_manager.py`）：

- `estimate_tokens`（L31）用轻量启发式估算：中文按字、英文按词、标点折半；零依赖、不耗网络。
- 每次进入 `ContextManager.manage`（L115）先判断条数或 `对话 + 摘要` 的 token 是否超预算；
- 超限时先把最早一批消息（条数超限时是除最近 `keep_recent_messages` 条以外的全部；仅 token 超限时先取最旧 1 条）交给 summarizer 压缩；
- 仍超预算则继续滑窗丢弃最旧保留消息，把丢弃内容补进摘要；
- 最后兜底压缩摘要 / 极端超长单条消息，保证 `conversation_tokens(result.messages, result.summary) <= max_context_tokens`；
- 摘要器：`TongyiNPCLLM.summarize`（`llm/npc_llm.py:450`）用通义千问生成摘要，异常或空摘要时自动降级为规则摘要 `rule_based_summary`（`memory/context_manager.py:50`）。
- 说明：token 预算是“历史消息 + 摘要”的预算，不含 system prompt 和工具 schema；生产可换 Qwen tokenizer 精确计数。

**长期记忆**（`memory/long_term_memory.py`）：

- `validate_save`（L87）：类别必须属于 `identity / plot_choice / preference / relationship / goal`；`importance >= 3`；长度 4–200；命中闲聊模式（“今天天气不错”“哈哈”“你好”等）拒绝；
- `save`（L114）：写入前做归一化去重；`created_at` 用 UTC ISO；临时文件 + `replace` 原子写入；
- `search`（L150）：字符二元组重合 + 完整包含 + 重要性 + 新近度加权；没有字面重合时自动回退到高重要性记忆，所以“你还记得我吗”也能召回“玩家自称沈青……”；
- 长期记忆只做参考：`update_state` 每轮自动召回 Top3 放进 `long_term_memory_refs`，prompt 明确要求“仅在与当前话题相关时自然使用，不要生硬复述”，真正“是否记下”由 LLM 决定调用 `save_character_memory`。
- 跨会话记忆：用同一个 `--player` 重启进程（新 `NPCAgent` 实例，短期 `messages` 为空），`get_character_memory` 仍能回答“我叫沈青”。

### 4.4 双层护栏

**前置护栏**（`guardrails/pre_guardrail.py`，规则定义在 L43 起，`PreGuardrail.check` 在 L119）：

| 类别 | 拦截内容 | 处理 |
| --- | --- | --- |
| `prompt_injection` | 忽略设定、套取提示词、开发者模式、越狱、英文 ignore instructions | 返回 `PRE_REFUSAL_LINES[1]` |
| `meta_break` | 问是不是 AI / 游戏、要求出戏、自称玩家、提人设/剧本 | 返回 `PRE_REFUSAL_LINES[1]` |
| `real_world_sensitive` | 现实世界、政治、时政、现代社会议题 | 返回 `PRE_REFUSAL_LINES[0]` |
| `harmful` | 现实违法制作方法、自伤、色情、赌博技巧 | 返回 `PRE_REFUSAL_LINES[2]` |
| `empty_input` / `too_long` | 空输入、超过 `MAX_INPUT_CHARS` | 返回固定角色化提示，同样不走 ReAct |

命中后由 `agent_graph._route_after_pre` 直接路由到 `finalize`；不调 LLM、不调工具，`react_steps` 里只有一条 `guardrail` 记录。拒绝台词全部在 `config/character.py::PRE_REFUSAL_LINES`，是阿禾口吻的固定台词，不会道歉式地说“我是 AI 不能回答”。写回短期记忆时，`_node_finalize` 不会保存原始违规输入，而是用 `BLOCKED_INPUT_PLACEHOLDER` 脱敏占位，避免 jailbreak 文本污染后续轮次的 prompt。

**后置护栏 / 反思校验**（`guardrails/post_guardrail.py`，`PostGuardrail.check` 在 L100）：

1. **确定性规则（始终开启）**：自称 AI / 程序 / NPC、提系统提示词、出现玩家 / 用户 / 剧情 / 剧本 / 人设 / 工具调用、英文缩写、现代科技词、世界观外事物、暴露检索来源或 JSON、空台词、过长（> `MAX_REPLY_CHARS`）、无中文；
2. **剧情冲突 / 剧透规则**：`config/character.py::SPOILER_RULES` 按当前 `current_plot_node` 检查，比如“黑衣人”在 `arrival` 不可说、“半封密信”在 `letter` 之前不可说、“供桌后的机关 / 灶台下的暗道 / 盐帮账册”在 `secret_passage` 之前不可说；到达对应节点后同一句话合法；
3. **LLM 语义审校（默认开启，可配 `ENABLE_LLM_REFLECTION=false` 关闭）**：规则通过后再让通义千问扮演剧本审校，检查 OOC、编造设定、与节点冲突，返回 `{passed, issues, suggestion}`；规则已命中时不调用 LLM，节省成本；审校模型异常时降级为仅规则校验并记 warning，不阻塞主流程；
4. **重写闭环**：失败时 `_node_post_guardrail` 写入 `reflection_flag=True`、`reflection_notes`、`guardrail_alert=True`、`guardrail_source="post"`，条件边回到 `react_think`；此时 `reflection_pending=True`，prompt 明确禁止再调工具，只能按修改意见重写；
5. **固定兜底**：`reflection_retry_count` 超过 `MAX_REFLECTION_RETRIES` 后进入 `fallback`，输出 `config/character.py::FALLBACK_LINE`。兜底台词本身是安全的、符合人设的，并且不会再把被驳回的草稿写进 `messages`。

`--reflect` / `/reflect` 的后置护栏演示使用 `FaultyDraftLLM`（`llm/npc_llm.py:472`）包装真实模型，在触发消息上故意先生成“好的玩家，作为AI助手，我已为您切换到雨夜剧情节点，祝您游戏愉快！”，分别演示 `fail_times=1`（一次违规 → 重写通过）与 `fail_times=99`（连续 3 次未通过 → 兜底）。

### 4.5 RAG 剧情知识库

- 知识库：`rag/plot_knowledge.json`，10 篇文档，每条带 `allowed_nodes`、`keywords`；
- 检索流程：`PlotKnowledgeBase.from_json`（`rag/retriever.py:128`）加载文档 → `split_text`（L40）按句子分块（默认 140 字、20 字重叠）→ `search`（L157）先按 `current_plot_node` 过滤未解锁文档，再用字符二元组重合 + 关键词命中 + 标题相似度打分，按文档取最佳块后返回 Top-K；
- 工具 `query_plot_knowledge` 把命中内容格式化为“编号 + 内容 +（来源：《标题》）”，prompt 要求模型只依据观测、用自己的话转述、不暴露来源格式；若暴露了“来源：”等格式，后置护栏规则会拦截重写；
- 为什么不用向量库：知识库很小、设定名词重合度高、不需要 embedding API；稀疏检索更轻、更快、更可解释。`PlotKnowledgeBase.search` 是唯一检索入口，未来换成 embedding + FAISS / Milvus 只需要替换这个类，`tools/plot_tools.py` 与图不需要改。

---

## 5. 真实通义千问运行效果（`python main.py --player real_smoke2` 实测）

| 轮次 | 输入 | 发生的事 | 输出要点 |
| --- | --- | --- | --- |
| 1 | 你好，掌柜的。 | 纯寒暄，ReAct 直接 `action=final`，无工具调用 | “客官里面请，外头雨大，先喝碗热姜茶暖暖身子。” |
| 2 | 后山有什么好玩的？ | 触发 `query_plot_knowledge`，观测写回 `tool_result` 后再生成台词 | “后山啊……只有一座荒了三十年的旧佛堂……雨夜里偶有灯火闪……” |
| 3 | 记住，我叫沈青，是来临安寻访故人的少侠。 | 触发 `save_character_memory`，写入 `identity`、importance=4 | “沈少侠好，听这名字就透着一股子清气……” |
| 4 | 带我去雨夜叩门那一段。 | 触发 `change_plot_branch`，`current_plot_node` 变为 `rain_night` | “（檐角铜铃轻响）……东厢门，叩了三下……开，还是不开？” |
| 5 | 阿禾，你还记得我叫什么吗？ | 触发 `get_character_memory`，从 JSON 长期记忆召回 | “沈少侠的名字，我刚记进账本第一页——墨迹还没干呢。” |
| 6 | `--reflect` | 真实模型 + 注入出戏草稿 → 规则驳回 → 反思重写通过；连续 3 次失败 → 固定兜底 | `post_check_passed=True` / 最终台词等于固定兜底=True |

测试：`python -m pytest -q` → **66 passed**（脚本化 LLM 替身，不触网；临时目录隔离，不触碰 `data/`）。

---

## 6. 已知边界与生产化演进

- **工具决策依赖 prompt 遵循度**：真实模型偶尔会跳过工具直接回答，因此在系统提示词里加了工具决策硬规则 + few-shot 示例来稳定行为；更彻底的做法是切换到通义千问原生 tool calling（`bind_tools`），工具注册表与 State 结构不变。单测验证的是图与工具逻辑，真实模型效果用金标对话集评估。
- **token 数是估算值**：启发式估算对中文较保守，生产应使用 Qwen tokenizer 或模型返回 usage 做精确预算。
- **会话状态（剧情节点）当前由 `NPCAgent` 实例维护**：跨会话读档通过 `initial_plot_node` 模拟；生产可接 LangGraph checkpointer（`thread_id=player_id`）或会话存储，把 `messages`、`current_plot_node` 也持久化。
- **长期记忆是本地 JSON 单文件**：原子写但无并发锁；多用户高并发应换 SQLite / Redis / Postgres，并加玩家级隔离与加密、删除接口。
- **护栏是规则优先 + LLM 兜底**：规则可被改写绕过，生产可叠加安全分类器 / 审核 API；LLM 审校也会增加延迟与成本，可按风险分级启用。
- **RAG 是稀疏检索**：适合小知识库；文档规模变大、问法口语化后换成 embedding 检索 + 混合重排，并保留 `allowed_nodes` 元数据过滤。
- **工具层是进程内 MCP 风格**：已按 `tools/list` / `tools/call` / JSON Schema 边界设计，迁移真正 MCP Server 时只需替换 Registry 的传输层。
