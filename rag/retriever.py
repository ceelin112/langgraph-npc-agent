"""剧情知识库检索（RAG 中的 Retriever）。

技术选型：轻量“字符二元组 + 关键词”的稀疏检索，而不是向量库。
原因：
- 剧情知识库只有十几条、几千字，关键词与设定名词重合度高，稀疏检索已经够准；
- 不依赖 embedding API / 向量数据库，本地即可运行、结果可复现、延迟低；
- 仍然完整实现了 RAG 的“加载 → 分块 → 建索引 → 按 query 检索 Top-K → 注入 prompt”。

接口设计成 ``search(query, current_plot_node, top_k)``，
未来要换向量库，只需要替换本类实现，tools/plot_tools.py 不需要改。
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？；])")


def normalize_text(text: str) -> str:
    """去掉空白与标点、英文转小写，保留中文和字母数字。"""
    lowered = (text or "").lower()
    return "".join(re.findall(r"[\u3400-\u4dbf\u4e00-\u9fffa-z0-9]", lowered))


def char_bigrams(text: str) -> set[str]:
    """字符二元组集合，中文检索里比单字匹配更有区分度。"""
    normalized = normalize_text(text)
    if not normalized:
        return set()
    if len(normalized) == 1:
        return {normalized}
    return {normalized[i : i + 2] for i in range(len(normalized) - 1)}


def split_text(text: str, chunk_size: int = 90, overlap: int = 12) -> list[str]:
    """按句子边界做轻量分块，超长单句再滑窗切开。"""
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if not clean:
        return []
    if len(clean) <= chunk_size:
        return [clean]

    sentences = [part.strip() for part in _SENTENCE_SPLIT_RE.split(clean) if part.strip()]
    chunks: list[str] = []
    buffer = ""
    for sentence in sentences:
        if len(buffer) + len(sentence) <= chunk_size or not buffer:
            buffer += sentence
        else:
            chunks.append(buffer)
            tail = buffer[-overlap:] if overlap > 0 else ""
            buffer = tail + sentence
    if buffer:
        chunks.append(buffer)

    # 处理“一个句子就超过 chunk_size”的极端情况
    final_chunks: list[str] = []
    for chunk in chunks:
        if len(chunk) <= chunk_size:
            final_chunks.append(chunk)
            continue
        step = max(1, chunk_size - overlap)
        for start in range(0, len(chunk), step):
            piece = chunk[start : start + chunk_size]
            if piece:
                final_chunks.append(piece)
            if start + chunk_size >= len(chunk):
                break
    return final_chunks


@dataclass(frozen=True)
class RetrievedChunk:
    """一条检索结果。"""

    doc_id: str
    title: str
    content: str
    score: float
    allowed_nodes: tuple[str, ...]
    keywords: tuple[str, ...]

    def citation(self) -> str:
        return f"《{self.title}》"


class PlotKnowledgeBase:
    """剧情知识库：加载 JSON → 分块 → 按当前剧情节点过滤 + 相关性排序。"""

    def __init__(
        self,
        documents: list[dict[str, Any]],
        *,
        chunk_size: int = 140,
        overlap: int = 20,
    ) -> None:
        self.chunk_size = chunk_size
        self.overlap = overlap
        self._chunks: list[RetrievedChunk] = []
        self.documents: list[dict[str, Any]] = []
        for doc in documents:
            doc_id = str(doc.get("id", "")).strip()
            title = str(doc.get("title", "")).strip()
            content = str(doc.get("content", "")).strip()
            if not doc_id or not content:
                continue
            allowed_nodes = tuple(doc.get("allowed_nodes") or [])
            keywords = tuple(str(k) for k in (doc.get("keywords") or []))
            self.documents.append(doc)
            for piece in split_text(content, chunk_size=chunk_size, overlap=overlap):
                self._chunks.append(
                    RetrievedChunk(
                        doc_id=doc_id,
                        title=title or doc_id,
                        content=piece,
                        score=0.0,
                        allowed_nodes=allowed_nodes,
                        keywords=keywords,
                    )
                )

    @classmethod
    def from_json(
        cls,
        path: str | Path,
        *,
        chunk_size: int = 140,
        overlap: int = 20,
    ) -> "PlotKnowledgeBase":
        file_path = Path(path)
        if not file_path.exists():
            raise FileNotFoundError(f"剧情知识库不存在：{file_path}")
        with file_path.open("r", encoding="utf-8") as handle:
            raw = json.load(handle)
        documents = raw.get("documents", []) if isinstance(raw, dict) else raw
        if not isinstance(documents, list):
            raise ValueError("剧情知识库格式错误：documents 必须是列表")
        return cls(documents, chunk_size=chunk_size, overlap=overlap)

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    def visible_chunks(self, current_plot_node: str) -> list[RetrievedChunk]:
        """当前剧情节点下可见的资料块（未解锁的会被过滤）。"""
        return [
            chunk
            for chunk in self._chunks
            if not chunk.allowed_nodes or current_plot_node in chunk.allowed_nodes
        ]

    def search(
        self,
        query: str,
        current_plot_node: str,
        top_k: int = 3,
    ) -> list[RetrievedChunk]:
        """检索与 query 最相关的剧情资料，并严格按剧情节点过滤防剧透。"""
        query_norm = normalize_text(query)
        if not query_norm or top_k <= 0:
            return []
        query_bigrams = char_bigrams(query_norm)

        best_by_doc: dict[str, tuple[float, int, RetrievedChunk]] = {}
        for index, chunk in enumerate(self._chunks):
            if chunk.allowed_nodes and current_plot_node not in chunk.allowed_nodes:
                continue

            text_norm = normalize_text(
                f"{chunk.title} {chunk.content} {' '.join(chunk.keywords)}"
            )
            doc_bigrams = char_bigrams(text_norm)
            overlap = len(query_bigrams & doc_bigrams)
            bigram_score = overlap / max(1, len(query_bigrams))

            keyword_hits = sum(
                1 for keyword in chunk.keywords if normalize_text(keyword) in query_norm
            )
            keyword_score = min(1.0, keyword_hits / 2.0)

            title_bigrams = char_bigrams(chunk.title)
            title_score = len(query_bigrams & title_bigrams) / max(1, len(query_bigrams))

            score = 0.55 * bigram_score + 0.35 * keyword_score + 0.30 * title_score
            if score <= 0:
                continue

            scored_chunk = RetrievedChunk(
                doc_id=chunk.doc_id,
                title=chunk.title,
                content=chunk.content,
                score=round(score, 4),
                allowed_nodes=chunk.allowed_nodes,
                keywords=chunk.keywords,
            )
            previous = best_by_doc.get(chunk.doc_id)
            if previous is None or score > previous[0]:
                best_by_doc[chunk.doc_id] = (score, index, scored_chunk)

        ranked = sorted(
            best_by_doc.values(),
            key=lambda item: (-item[0], item[1]),
        )
        return [item[2] for item in ranked[:top_k]]
