"""Unit tests for the ToolExecutor class."""

from __future__ import annotations

from langchain_core.messages import AIMessage

from src.execution.tool_executor import ToolExecutor
from src.tools.definitions import calculate, get_current_weather


class TestToolExecutor:
    """Tests for ToolExecutor dispatch and error handling."""

    def setup_method(self) -> None:
        self.executor = ToolExecutor([get_current_weather, calculate])

    def test_tool_names(self) -> None:
        assert sorted(self.executor.tool_names) == sorted(
            ["get_current_weather", "calculate"]
        )

    def test_execute_single_tool_call(self) -> None:
        ai_msg = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "calculate",
                    "args": {"expression": "2 + 2"},
                    "id": "call_001",
                    "type": "tool_call",
                }
            ],
        )
        results = self.executor.execute_tool_calls(ai_msg)
        assert len(results) == 1
        assert results[0].tool_call_id == "call_001"
        assert results[0].content == "4"
        assert results[0].status == "success"

    def test_execute_multiple_tool_calls(self) -> None:
        ai_msg = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "calculate",
                    "args": {"expression": "10 * 5"},
                    "id": "call_001",
                    "type": "tool_call",
                },
                {
                    "name": "get_current_weather",
                    "args": {"location": "Tokyo"},
                    "id": "call_002",
                    "type": "tool_call",
                },
            ],
        )
        results = self.executor.execute_tool_calls(ai_msg)
        assert len(results) == 2
        assert results[0].content == "50"
        assert "Tokyo" in results[1].content

    def test_unknown_tool_returns_error(self) -> None:
        ai_msg = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "nonexistent_tool",
                    "args": {},
                    "id": "call_001",
                    "type": "tool_call",
                }
            ],
        )
        results = self.executor.execute_tool_calls(ai_msg)
        assert len(results) == 1
        assert results[0].status == "error"
        assert "not found" in results[0].content

    def test_no_tool_calls_returns_empty(self) -> None:
        ai_msg = AIMessage(content="Hello, how can I help?")
        results = self.executor.execute_tool_calls(ai_msg)
        assert results == []
