"""Tool executor that dispatches AIMessage tool calls to the correct tool.

This module handles Step 4 of the workflow: receiving tool_calls from an
AIMessage, looking up the corresponding tool by name, invoking it with the
provided arguments, and wrapping the result in a ToolMessage.

Source reference:
    - BaseTool.invoke: langchain_core/tools/base.py
    - ToolMessage: langchain_core/messages/tool.py
"""

from __future__ import annotations

import logging
from typing import Any, Sequence

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import BaseTool

logger = logging.getLogger(__name__)


class ToolExecutor:
    """Executes tool calls from AIMessage responses.

    Maintains a registry of available tools and dispatches incoming tool
    calls to the correct implementation.

    Args:
        tools: Sequence of BaseTool instances to register.
    """

    def __init__(self, tools: Sequence[BaseTool]) -> None:
        self._tools: dict[str, BaseTool] = {tool.name: tool for tool in tools}
        logger.info(
            "ToolExecutor initialized with %d tools: %s",
            len(self._tools),
            list(self._tools.keys()),
        )

    @property
    def tool_names(self) -> list[str]:
        """Return registered tool names."""
        return list(self._tools.keys())

    def execute_tool_calls(self, ai_message: AIMessage) -> list[ToolMessage]:
        """Execute all tool calls present in an AIMessage.

        For each tool call in the message, invokes the corresponding tool
        and wraps the result in a ToolMessage with the matching call ID.

        Args:
            ai_message: The AIMessage containing tool_calls to execute.

        Returns:
            A list of ToolMessage objects, one per tool call.
        """
        tool_messages: list[ToolMessage] = []

        if not ai_message.tool_calls:
            return tool_messages

        for tool_call in ai_message.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            tool_call_id = tool_call["id"]

            logger.info("Executing tool: %s with args: %s", tool_name, tool_args)

            result = self._invoke_single_tool(tool_name, tool_args, tool_call_id)
            tool_messages.append(result)

        return tool_messages

    def _invoke_single_tool(
        self,
        tool_name: str,
        tool_args: dict[str, Any],
        tool_call_id: str,
    ) -> ToolMessage:
        """Invoke a single tool and return the result as a ToolMessage.

        Args:
            tool_name: Name of the tool to invoke.
            tool_args: Arguments to pass to the tool.
            tool_call_id: The ID linking this result to the original call.

        Returns:
            A ToolMessage containing the tool result or error message.
        """
        tool = self._tools.get(tool_name)
        if tool is None:
            error_msg = f"Tool '{tool_name}' not found. Available: {self.tool_names}"
            logger.error(error_msg)
            return ToolMessage(
                content=error_msg,
                tool_call_id=tool_call_id,
                name=tool_name,
                status="error",
            )

        try:
            result = tool.invoke(tool_args)
            logger.info("Tool '%s' returned: %s", tool_name, str(result)[:200])
            return ToolMessage(
                content=str(result),
                tool_call_id=tool_call_id,
                name=tool_name,
                status="success",
            )
        except Exception as exc:
            error_msg = f"Error executing tool '{tool_name}': {exc}"
            logger.error(error_msg)
            return ToolMessage(
                content=error_msg,
                tool_call_id=tool_call_id,
                name=tool_name,
                status="error",
            )
