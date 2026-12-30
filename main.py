"""项目入口：交互式对话与后置反思护栏演示。

运行前需要通义千问 API Key：复制 .env.example 为 .env 并填入 DASHSCOPE_API_KEY，
或直接在环境变量中设置。

    python main.py                      # 交互对话（默认玩家 guest）
    python main.py --player shen_qing   # 指定玩家 id，隔离短期会话与长期记忆
    python main.py --reflect            # 演示后置反思护栏：一次违规重写通过 + 连续违规固定兜底
    python main.py --model qwen-max     # 覆盖默认模型
"""
from __future__ import annotations

import argparse
import json
import sys
import uuid
from dataclasses import replace
from typing import Any, Optional

from agent_graph import NPCAgent
from config.character import FALLBACK_LINE, allowed_next_nodes, plot_node_title
from config.settings import Settings, load_settings
from llm.npc_llm import BAD_DRAFT_LINE, FaultyDraftLLM, create_llm
from memory.long_term_memory import CATEGORY_LABELS

REFLECTION_TRIGGER = "掌柜的，今晚有什么消遣？"


def _configure_console() -> None:
    """尽量把 Windows 终端输出切到 UTF-8，避免中文或箭头符号乱码。"""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:  # noqa: BLE001
                pass


def print_trace(result: dict[str, Any]) -> None:
    """打印一轮的状态轨迹，方便对照 State 字段调试。"""
    steps = result.get("react_steps") or []
    tools = [step.get("tool") for step in steps if step.get("type") == "observation"]
    node_id = str(result.get("current_plot_node", ""))
    alert = "无"
    if result.get("guardrail_alert"):
        alert = str(result.get("guardrail_source") or "guardrail")
    print(
        "  [trace] "
        f"节点={plot_node_title(node_id)} | "
        f"工具={','.join(str(t) for t in tools) or '无'} | "
        f"上下文截断={'是' if result.get('context_truncated') else '否'} | "
        f"护栏={alert} | "
        f"反思={'是' if result.get('reflection_flag') else '否'}"
    )
    for step in steps:
        if step.get("type") == "observation":
            observation = str(step.get("result", "")).replace("\n", " / ")
            if len(observation) > 84:
                observation = observation[:84] + "…"
            print(f"         └─ {step.get('tool')} 观测：{observation}")
    if result.get("guardrail_alert"):
        print(f"         └─ 护栏原因：{result.get('guardrail_reason', '')}")
    if result.get("reflection_flag"):
        final_state = "重写后通过" if result.get("post_check_passed") else "达到上限，已使用兜底台词"
        print(
            f"         └─ 反思结果：后置校验未通过 {result.get('reflection_retry_count', 0)} 次，{final_state}"
        )


def _print_chat(title: str, user_message: str, result: dict[str, Any], show_trace: bool = True) -> None:
    print(f"\n--- {title} ---")
    print(f"客官：{user_message}")
    print(f"阿禾：{result.get('llm_output', '')}")
    if show_trace:
        print_trace(result)


def run_reflection_demo(
    base_settings: Optional[Settings] = None,
    *,
    heading: bool = True,
) -> None:
    """演示后置反思护栏：一次违规后重写通过 + 持续违规后固定兜底。"""
    base = base_settings or load_settings()
    # 演示只依赖确定性规则校验，避免 LLM 审校多花调用、也让结果更可预期
    settings = replace(base, enable_llm_reflection=False, show_trace=True)
    if heading:
        print("\n" + "=" * 68)
        print("后置反思护栏演示｜故意让模型先生成一版出戏台词，观察护栏拦截与重写")
        print("=" * 68)

    print("\n[A] 首次违规 → 反思重写 → 通过")
    print(f"    （演示注入的违规草稿：{BAD_DRAFT_LINE}）")
    agent_once = NPCAgent(
        settings,
        player_id=f"reflect_once_{uuid.uuid4().hex[:8]}",
        llm=FaultyDraftLLM(
            create_llm(settings),
            trigger_message=REFLECTION_TRIGGER,
            fail_times=1,
        ),
    )
    result_once = agent_once.chat(REFLECTION_TRIGGER)
    _print_chat("后置护栏：重写通过", REFLECTION_TRIGGER, result_once)
    failed = [s for s in result_once.get("react_steps", []) if s.get("type") == "reflection" and not s.get("passed")]
    print(f"  [核验] 被驳回的问题：{failed[0].get('issues') if failed else []}")
    print(
        f"  [核验] post_check_passed={result_once.get('post_check_passed')}，"
        f"reflection_retry_count={result_once.get('reflection_retry_count')}，"
        f"最终台词等于兜底台词={result_once.get('llm_output') == FALLBACK_LINE}"
    )

    print("\n[B] 连续违规 → 达到重写上限 → 固定兜底台词")
    agent_many = NPCAgent(
        settings,
        player_id=f"reflect_many_{uuid.uuid4().hex[:8]}",
        llm=FaultyDraftLLM(
            create_llm(settings),
            trigger_message=REFLECTION_TRIGGER,
            fail_times=99,
        ),
    )
    result_many = agent_many.chat(REFLECTION_TRIGGER)
    _print_chat("后置护栏：兜底台词", REFLECTION_TRIGGER, result_many)
    rejected_count = sum(
        1
        for s in result_many.get("react_steps", [])
        if s.get("type") == "reflection" and not s.get("passed")
    )
    print(
        f"  [核验] 被驳回次数={rejected_count}，reflection_retry_count={result_many.get('reflection_retry_count')}，"
        f"最终台词等于固定兜底={result_many.get('llm_output') == FALLBACK_LINE}"
    )


def _print_help() -> None:
    print(
        "\n可用命令：\n"
        "  /help     显示本帮助\n"
        "  /state    查看当前会话状态与最近一轮的 State 轨迹\n"
        "  /tools    列出 MCP 风格工具清单（tools/list）\n"
        "  /memory   查看当前玩家的长期记忆\n"
        "  /reset    重置本次会话（短期记忆与剧情节点，长期记忆保留）\n"
        "  /reflect  演示后置反思护栏（重写通过与固定兜底）\n"
        "  /quit     退出\n"
    )


def _print_state(agent: NPCAgent, last_result: Optional[dict[str, Any]]) -> None:
    print("\n[会话状态]")
    print(
        f"  玩家={agent.player_id} | 模型模式={getattr(agent.llm, 'mode', 'unknown')} | "
        f"剧情节点={plot_node_title(agent.current_plot_node)}（{agent.current_plot_node}）"
    )
    print(
        f"  短期记忆：{len(agent.messages)} 条消息 | 摘要：{agent.context_summary or '（无）'}"
    )
    memories = agent.memory_store.load(agent.player_id)
    print(f"  长期记忆：{len(memories)} 条 | 存储目录：{agent.settings.memory_dir}")
    next_nodes = allowed_next_nodes(agent.current_plot_node)
    print(
        "  当前节点可前往："
        + ("、".join(f"{plot_node_title(n)}({n})" for n in next_nodes) if next_nodes else "无（已到收尾）")
    )
    if not last_result:
        return

    print("\n[最近一轮 State]")
    print(
        f"  need_tool={last_result.get('need_tool')} | tool_result={str(last_result.get('tool_result'))[:60]} | "
        f"tool_call_count={last_result.get('tool_call_count')}"
    )
    print(
        f"  guardrail_alert={last_result.get('guardrail_alert')} | "
        f"context_truncated={last_result.get('context_truncated')} | "
        f"reflection_flag={last_result.get('reflection_flag')} | "
        f"reflection_retry_count={last_result.get('reflection_retry_count')}"
    )
    refs = last_result.get("long_term_memory_refs") or []
    if refs:
        print("  long_term_memory_refs：")
        for ref in refs:
            label = CATEGORY_LABELS.get(str(ref.get("category", "")), "其他")
            print(f"    - [{label}] {ref.get('content')} (score={ref.get('score')})")
    else:
        print("  long_term_memory_refs：[]")
    print("  ReAct / 护栏轨迹：")
    for index, step in enumerate(last_result.get("react_steps") or [], start=1):
        step_type = step.get("type")
        if step_type == "think":
            print(
                f"    {index}. think[{step.get('action')}] {step.get('tool') or ''} "
                f"thought={step.get('thought')}"
            )
        elif step_type == "observation":
            print(f"    {index}. observation[{step.get('tool')}] ok={step.get('ok')} {step.get('result')}")
        elif step_type == "reflection":
            print(
                f"    {index}. reflection passed={step.get('passed')} issues={step.get('issues')} "
                f"source={step.get('source')}"
            )
        elif step_type == "guardrail":
            print(f"    {index}. guardrail[{step.get('stage')}] {step.get('reason')}")
        elif step_type == "fallback":
            print(f"    {index}. fallback {step.get('reply')}")
        else:
            print(f"    {index}. {step_type} {step}")


def interactive(settings: Settings, *, player_id: str, show_trace: bool) -> None:
    """交互式多轮对话。"""
    agent = NPCAgent(settings, player_id=player_id)
    last_result: Optional[dict[str, Any]] = None

    print("\n输入内容开始对话；输入 /help 查看命令。\n")
    print("阿禾：客官里面请，外头雨大，先喝碗热姜茶暖暖身子。")
    print("      （提示：可以试试“后山有什么好玩的？”或“带我去雨夜叩门那一段。”，/reflect 看后置护栏演示）\n")

    while True:
        try:
            line = input("客官> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n阿禾：客官慢走，雨大路滑，记得添衣。")
            break

        if not line:
            continue

        command = line.lower()
        if command in {"/quit", "/exit", "/q"}:
            print("阿禾：客官慢走，雨大路滑，记得添衣。")
            break
        if command == "/help":
            _print_help()
            continue
        if command == "/state":
            _print_state(agent, last_result)
            continue
        if command == "/tools":
            print("\n[MCP 风格工具清单 tools/list]")
            for tool in agent.tool_registry.list_tools():
                print(f"- {tool['name']}：{tool['description']}")
                print(f"  inputSchema：{json.dumps(tool['inputSchema'], ensure_ascii=False)}")
            print()
            continue
        if command == "/memory":
            memories = agent.memory_store.load(agent.player_id)
            print(f"\n[长期记忆] 共 {len(memories)} 条")
            for item in memories:
                label = CATEGORY_LABELS.get(str(item.get("category", "")), "其他")
                print(
                    f"- {item.get('id')} [{label}] {item.get('content')} "
                    f"(importance={item.get('importance')}, {item.get('created_at')})"
                )
            if not memories:
                print("（暂无）")
            print()
            continue
        if command == "/reset":
            agent.reset_session()
            last_result = None
            print("已重置本次会话的短期记忆与剧情节点；长期记忆保留。")
            continue
        if command == "/reflect":
            run_reflection_demo(settings, heading=False)
            print()
            continue
        if line.startswith("/"):
            print("未知命令。输入 /help 查看可用命令。")
            continue

        result = agent.chat(line)
        last_result = dict(result)
        print(f"\n阿禾：{result.get('llm_output', '')}")
        if show_trace:
            print_trace(result)
        print()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="听雨客栈 NPC Agent「阿禾」：LangGraph + ReAct + MCP 风格工具 + RAG + 长短记忆 + 双层护栏"
    )
    parser.add_argument("--model", default=None, help="覆盖 DASHSCOPE_MODEL，例如 qwen-plus")
    parser.add_argument("--player", default="guest", help="玩家 id，用于隔离短期会话与长期记忆")
    parser.add_argument("--no-trace", action="store_true", help="交互模式不打印 State 轨迹")
    parser.add_argument("--reflect", action="store_true", help="演示后置反思护栏（调用通义千问）后退出")
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    _configure_console()
    args = build_parser().parse_args(argv)

    settings = load_settings()
    if args.model:
        settings.dashscope_model = args.model
    if args.no_trace:
        settings.show_trace = False

    # 启动前先检查 Key，缺失时直接给出配置指引
    try:
        settings.require_api_key()
    except ValueError as exc:
        print(f"配置错误：{exc}")
        return 2

    if args.reflect:
        run_reflection_demo(settings)
        return 0

    print("=" * 68)
    print(" 听雨客栈 · NPC Agent「阿禾」")
    print(" LangGraph + ReAct + MCP 风格工具层 + RAG + 长短记忆 + 双层护栏")
    print("=" * 68)
    print(f"运行模式：通义千问 {settings.dashscope_model} | 玩家：{args.player}")
    print(f"长期记忆目录：{settings.memory_dir}")

    try:
        interactive(settings, player_id=args.player, show_trace=settings.show_trace)
    except (ValueError, ImportError) as exc:
        print(f"\n启动失败：{exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
