"""pytest 公共夹具：所有测试使用临时数据目录与脚本化 LLM，不触网、不碰真实数据。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

from agent_graph import NPCAgent
from config.settings import PROJECT_ROOT, Settings


@pytest.fixture
def test_settings(tmp_path):
    """每个测试独立的配置：长期记忆写到 tmp_path，不污染项目 data/。"""
    return Settings(
        dashscope_api_key="sk-test",
        data_dir=tmp_path / "data",
        knowledge_path=PROJECT_ROOT / "rag" / "plot_knowledge.json",
        enable_llm_reflection=False,
        show_trace=False,
        max_context_tokens=600,
        max_history_messages=10,
        keep_recent_messages=4,
        max_tool_calls=3,
        max_reflection_retries=2,
    )


@pytest.fixture
def make_agent(test_settings):
    """创建 NPCAgent 的工厂，测试通过 llm=ScriptedNPCLLM(...) 显式注入决策脚本。"""

    def _make(player_id: str = "tester", *, settings=None, **kwargs) -> NPCAgent:
        return NPCAgent(settings or test_settings, player_id=player_id, **kwargs)

    return _make
