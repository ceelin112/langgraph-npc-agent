"""RAG 检索、长期记忆、短期上下文窗口管理测试。"""
from __future__ import annotations

from config.settings import PROJECT_ROOT
from memory.context_manager import (
    ContextManager,
    conversation_tokens,
    estimate_tokens,
    rule_based_summary,
)
from memory.long_term_memory import LongTermMemoryStore
from rag.retriever import PlotKnowledgeBase, split_text

KNOWLEDGE_PATH = PROJECT_ROOT / "rag" / "plot_knowledge.json"


# ---------------------------------------------------------------------------
# RAG
# ---------------------------------------------------------------------------
def test_split_text_produces_sentence_level_chunks():
    text = "第一句话很短。第二句话稍微长一点点。第三句话也不短。第四句话结束。第五句话收尾。"
    chunks = split_text(text, chunk_size=20, overlap=0)
    assert len(chunks) >= 3
    assert all(chunk.strip() for chunk in chunks)
    assert "".join(chunks) == text


def test_split_text_handles_single_long_sentence():
    text = "长" * 95
    chunks = split_text(text, chunk_size=30, overlap=5)
    assert len(chunks) >= 3
    assert all(chunk for chunk in chunks)
    assert chunks[0].startswith("长" * 30)


def test_knowledge_base_filters_by_plot_node_to_prevent_spoilers():
    kb = PlotKnowledgeBase.from_json(KNOWLEDGE_PATH)
    assert kb.chunk_count >= len(kb.documents)

    # 起点节点：可以检索到后山旧闻，但拿不到密信/密道等未解锁资料
    arrival_hits = kb.search("后山旧佛堂有什么传闻", "arrival", top_k=3)
    assert arrival_hits
    assert arrival_hits[0].doc_id == "back_mountain_rumor"
    assert all("黑衣人" not in hit.content for hit in arrival_hits)

    secret_query = "供桌机关密道账册"
    arrival_secret_hits = kb.search(secret_query, "arrival", top_k=3)
    assert all(hit.doc_id not in {"secret_passage_details", "half_letter", "east_wing_rain_night"} for hit in arrival_secret_hits)
    assert all("盐帮账册" not in hit.content for hit in arrival_secret_hits)

    # 到达对应节点后，同一 query 才能解锁对应资料
    letter_hits = kb.search("密信铜鱼符盐帮旧账", "letter", top_k=3)
    assert letter_hits and letter_hits[0].doc_id == "half_letter"

    secret_hits = kb.search(secret_query, "secret_passage", top_k=3)
    assert secret_hits and secret_hits[0].doc_id == "secret_passage_details"
    assert "盐帮" in secret_hits[0].content and "账册" in secret_hits[0].content


def test_knowledge_base_search_respects_top_k_and_empty_query():
    kb = PlotKnowledgeBase.from_json(KNOWLEDGE_PATH)
    assert kb.search("", "arrival", top_k=3) == []
    hits = kb.search("客栈 规矩 后山 老掌柜 桂花酿", "arrival", top_k=2)
    assert len(hits) <= 2
    assert all(hit.score > 0 for hit in hits)


# ---------------------------------------------------------------------------
# 长期记忆
# ---------------------------------------------------------------------------
def test_long_term_memory_write_filter_dedupe_and_persistence(tmp_path):
    store = LongTermMemoryStore(tmp_path / "ltm")
    ok, reason = store.validate_save("identity", "今天天气不错", 5)
    assert not ok and "闲聊" in reason

    assert store.save("p1", category="unknown", content="不支持的类别", importance=4)[0] is None
    assert store.save("p1", category="identity", content="短", importance=4)[0] is None
    assert store.save("p1", category="identity", content="玩家自称沈青，是来临安寻访故人的少侠", importance=2)[0] is None
    assert store.save("p1", category="identity", content="长" * 201, importance=4)[0] is None

    entry, message = store.save(
        "p1",
        category="identity",
        content="玩家自称沈青，是来临安寻访故人的少侠",
        importance=4,
    )
    assert entry is not None and message == "已写入长期记忆"
    assert entry["category"] == "identity" and entry["importance"] == 4

    duplicate, duplicate_msg = store.save(
        "p1",
        category="identity",
        content="玩家自称沈青，是来临安寻访故人的少侠",
        importance=5,
    )
    assert duplicate is None and "已有相同记录" in duplicate_msg

    choice, _ = store.save(
        "p1",
        category="plot_choice",
        content="玩家选择了帮黑衣人，并答应替他保管油纸包",
        importance=5,
    )
    assert choice is not None

    # 重新实例化，验证跨会话持久化
    reloaded = LongTermMemoryStore(tmp_path / "ltm")
    entries = reloaded.load("p1")
    assert len(entries) == 2
    assert any("沈青" in item["content"] for item in entries)

    # 不同玩家互相隔离
    assert reloaded.load("p2") == []

    hits = reloaded.search("p1", "沈青", top_k=3)
    assert hits and "沈青" in hits[0]["content"]
    choice_hits = reloaded.search("p1", "黑衣人 油纸包", top_k=3)
    assert choice_hits and "黑衣人" in choice_hits[0]["content"]
    # 没有字面关键词时，按重要性回退召回
    fallback_hits = reloaded.search("p1", "你还记得我吗", top_k=3)
    assert fallback_hits and fallback_hits[0]["category"] == "plot_choice"

    assert reloaded.path_for("p1").exists()
    assert reloaded.clear("p1") is True
    assert reloaded.load("p1") == []


# ---------------------------------------------------------------------------
# 短期上下文管理
# ---------------------------------------------------------------------------
def test_context_manager_keeps_short_history_unchanged():
    manager = ContextManager(
        max_context_tokens=600, max_history_messages=10, keep_recent_messages=4
    )
    messages = [
        {"role": "user", "content": "你好"},
        {"role": "assistant", "content": "客官里面请。"},
    ]
    result = manager.manage(messages, "")
    assert result.truncated is False
    assert result.messages == messages
    assert result.summary == ""


def test_context_manager_slides_window_and_summarizes_old_messages():
    messages = [
        {"role": "user" if index % 2 == 0 else "assistant", "content": f"第{index}条消息内容"}
        for index in range(6)
    ]
    manager = ContextManager(
        max_context_tokens=600, max_history_messages=4, keep_recent_messages=2
    )
    result = manager.manage(messages, "")

    assert result.truncated is True
    assert len(result.messages) == 2
    assert result.messages == messages[-2:]  # 保留最近两条原文
    assert result.summary  # 更早的四条进入摘要
    assert "第0条" in result.summary
    assert len(messages) == 6  # 不修改传入列表


def test_context_manager_enforces_token_budget():
    manager = ContextManager(
        max_context_tokens=120, max_history_messages=10, keep_recent_messages=3
    )
    messages = [
        {
            "role": "user" if index % 2 == 0 else "assistant",
            "content": "这是一段比较长的测试对话内容用来触发预算限制",
        }
        for index in range(8)
    ]
    result = manager.manage(messages, "")

    assert result.truncated is True
    assert len(result.messages) < len(messages)
    assert result.summary
    assert conversation_tokens(result.messages, result.summary) <= 120


def test_context_manager_uses_custom_summarizer_and_falls_back_on_error():
    messages = [
        {"role": "user" if index % 2 == 0 else "assistant", "content": f"消息{index}"}
        for index in range(6)
    ]

    calls = []

    def custom_summarizer(old_messages, existing_summary):
        calls.append((len(old_messages), existing_summary))
        return "旧对话摘要"

    manager = ContextManager(
        max_context_tokens=600,
        max_history_messages=4,
        keep_recent_messages=2,
        summarizer=custom_summarizer,
    )
    result = manager.manage(messages, "已有摘要")
    assert calls and calls[0] == (4, "已有摘要")
    assert result.summary == "旧对话摘要"

    def broken_summarizer(old_messages, existing_summary):
        raise RuntimeError("summarizer down")

    fallback_manager = ContextManager(
        max_context_tokens=600,
        max_history_messages=4,
        keep_recent_messages=2,
        summarizer=broken_summarizer,
    )
    fallback_result = fallback_manager.manage(messages, "")
    assert fallback_result.truncated is True
    assert "消息0" in fallback_result.summary

    empty = manager.manage([], "保留的摘要")
    assert empty.messages == [] and empty.summary == "保留的摘要" and not empty.truncated


def test_token_estimation_and_rule_summary_smoke():
    assert estimate_tokens("") == 0
    assert estimate_tokens("你好，客官") >= 4
    assert estimate_tokens("hello world") >= 2
    summary = rule_based_summary(
        [
            {"role": "user", "content": "我叫沈青，是来临安寻访故人的少侠。"},
            {"role": "assistant", "content": "客官里面请。"},
        ],
        "早先聊过后山佛堂。",
    )
    assert "早先聊过后山佛堂" in summary
    assert "客官：" in summary and "阿禾：" in summary
    assert len(summary) <= 120
