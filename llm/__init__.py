"""LLM 适配层：通义千问（LangChain ChatTongyi）与护栏演示包装器。"""

from llm.npc_llm import (
    BAD_DRAFT_LINE,
    BaseNPCLLM,
    FaultyDraftLLM,
    TongyiNPCLLM,
    create_llm,
    extract_json_object,
    normalize_decision,
)

__all__ = [
    "BAD_DRAFT_LINE",
    "BaseNPCLLM",
    "FaultyDraftLLM",
    "TongyiNPCLLM",
    "create_llm",
    "extract_json_object",
    "normalize_decision",
]
