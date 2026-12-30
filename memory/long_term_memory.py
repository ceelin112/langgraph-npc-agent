"""长期记忆存储：跨会话持久化关键剧情信息。

设计要点：
- 与短期 messages 完全分开，按 player_id 存成独立 JSON 文件；
- 写入前做“重要性过滤”：只接受身份、剧情选择、偏好、关系、目标等关键信息，
  重要性低于 3 或明显是寒暄闲聊的内容直接拒绝；
- 相同内容去重；
- 检索用轻量“字符二元组 + 关键词 + 重要性”打分；查不到相关词时回退到高重要性记忆，
  保证“你还记得我吗”这类没有字面重合的问题也能召回。
"""
from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from rag.retriever import char_bigrams, normalize_text

# 可写入长期记忆的类别（与 save_character_memory 工具的 enum 保持一致）
CATEGORY_LABELS: dict[str, str] = {
    "identity": "身份",
    "plot_choice": "剧情选择",
    "preference": "偏好",
    "relationship": "关系",
    "goal": "目标",
}
SAVEABLE_CATEGORIES = tuple(CATEGORY_LABELS.keys())
MIN_IMPORTANCE = 3
MAX_CONTENT_CHARS = 200

# 明显属于闲聊的内容，不允许写入长期记忆（规则兜底，主判断仍由 LLM 工具决策负责）
_CHITCHAT_PATTERNS = [
    re.compile(r"^(你好|您好|嗨|在吗|哈哈+|嗯+|哦+|好的|谢谢|再见|晚安)[！!。.\s]*$"),
    re.compile(r"^(玩家)?(今天|明天|昨天).{0,10}(天气|心情|吃了什么|过得怎么样)"),
    re.compile(r"^(今天|明天|昨天)?(天气|气温|下雨|出太阳).{0,8}(真|很|不错|挺好|好|坏)"),
]

_SAFE_PLAYER_RE = re.compile(r"[^0-9A-Za-z_\-\u4e00-\u9fff]")


class LongTermMemoryStore:
    """按玩家隔离的 JSON 长期记忆仓库。"""

    def __init__(self, base_dir: str | Path) -> None:
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 路径与文件读写
    # ------------------------------------------------------------------
    def _path(self, player_id: str) -> Path:
        safe = _SAFE_PLAYER_RE.sub("_", (player_id or "").strip())[:64] or "anonymous"
        return self.base_dir / f"{safe}.json"

    def path_for(self, player_id: str) -> Path:
        """返回某个玩家的长期记忆文件路径（便于调试与展示）。"""
        return self._path(player_id)

    def _read(self, player_id: str) -> list[dict[str, Any]]:
        path = self._path(player_id)
        if not path.exists():
            return []
        try:
            with path.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, json.JSONDecodeError):
            return []
        if not isinstance(data, list):
            return []
        return [item for item in data if isinstance(item, dict)]

    def _write(self, player_id: str, entries: list[dict[str, Any]]) -> None:
        path = self._path(player_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        payload = json.dumps(entries, ensure_ascii=False, indent=2)
        tmp_path.write_text(payload, encoding="utf-8")
        tmp_path.replace(path)  # 原子替换，避免写一半损坏文件

    # ------------------------------------------------------------------
    # 写入门槛
    # ------------------------------------------------------------------
    @staticmethod
    def validate_save(category: str, content: str, importance: int) -> tuple[bool, str]:
        """判断一条信息值不值得写入长期记忆。"""
        content = (content or "").strip()
        if category not in CATEGORY_LABELS:
            return False, f"不支持的记忆类别：{category}"
        if len(content) < 4:
            return False, "内容太短，无法作为有效的长期记忆"
        if len(content) > MAX_CONTENT_CHARS:
            return False, f"内容超过 {MAX_CONTENT_CHARS} 字，请精简后再保存"
        if not isinstance(importance, int) or isinstance(importance, bool):
            return False, "importance 必须是整数"
        if importance < MIN_IMPORTANCE:
            return False, (
                f"该信息不够关键（importance={importance}，至少需要 {MIN_IMPORTANCE}），"
                "不写入长期记忆"
            )
        if any(pattern.search(content) for pattern in _CHITCHAT_PATTERNS):
            return False, "这是无关紧要的寒暄闲聊，不写入长期记忆"
        return True, ""

    # ------------------------------------------------------------------
    # 公开 API
    # ------------------------------------------------------------------
    def load(self, player_id: str) -> list[dict[str, Any]]:
        """读取某个玩家的全部长期记忆。"""
        return [dict(item) for item in self._read(player_id)]

    def save(
        self,
        player_id: str,
        *,
        category: str,
        content: str,
        importance: int = 3,
        source: str = "npc_tool",
    ) -> tuple[Optional[dict[str, Any]], str]:
        """保存一条长期记忆，返回 (entry, message)。

        entry 为 None 表示没有写入（被过滤或重复），message 说明原因。
        """
        content = (content or "").strip()
        ok, reason = self.validate_save(category, content, importance)
        if not ok:
            return None, reason

        entries = self._read(player_id)
        normalized_new = normalize_text(content)
        for existing in entries:
            if normalize_text(str(existing.get("content", ""))) == normalized_new:
                return None, "长期记忆中已有相同记录，无需重复保存"

        entry: dict[str, Any] = {
            "id": uuid.uuid4().hex[:8],
            "category": category,
            "content": content,
            "importance": int(importance),
            "source": source,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        entries.append(entry)
        self._write(player_id, entries)
        return entry, "已写入长期记忆"

    def search(
        self,
        player_id: str,
        query: str = "",
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        """检索长期记忆：相关度 + 重要性 + 新近度的轻量加权。"""
        if top_k <= 0:
            return []
        entries = self._read(player_id)
        if not entries:
            return []

        query_norm = normalize_text(query)
        query_bigrams = char_bigrams(query_norm)
        total = len(entries)
        scored: list[tuple[float, int, int, dict[str, Any]]] = []

        for index, entry in enumerate(entries):
            content = str(entry.get("content", ""))
            category = str(entry.get("category", ""))
            importance = int(entry.get("importance", 3) or 3)

            lexical = 0.0
            if query_norm:
                doc_norm = normalize_text(
                    f"{content} {CATEGORY_LABELS.get(category, '')} {category}"
                )
                doc_bigrams = char_bigrams(doc_norm)
                overlap = len(query_bigrams & doc_bigrams) / max(1, len(query_bigrams))
                contains = 1.0 if query_norm in doc_norm else 0.0
                lexical = 0.7 * overlap + 0.3 * contains

            # 相关度为主；没有字面重合时，重要性和新近度决定召回顺序
            score = lexical + importance * 0.02 + (index / max(1, total)) * 0.001
            enriched = dict(entry)
            enriched["score"] = round(score, 4)
            scored.append((score, importance, index, enriched))

        scored.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
        return [item[3] for item in scored[:top_k]]

    def clear(self, player_id: str) -> bool:
        """清空某个玩家的长期记忆（用于演示 / 测试 / 用户主动遗忘）。"""
        path = self._path(player_id)
        if path.exists():
            path.unlink()
            return True
        return False
