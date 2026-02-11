"""Conversation loop for multi-turn tool calling.

Implements Steps 3-5 of the workflow: invoke the model, execute any tool
calls, feed results back, and repeat until the model produces a final
text response.

Source reference:
    - BaseChatModel.invoke: langchain_core/language_models/chat_models.py
    - bind_tools: langchain_openai/chat_models/base.py
"""

from __future__ import annotations

import logging
from typing import Sequence

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.tools import BaseTool

from src.execution.tool_executor import ToolExecutor

logger = logging.getLogger(__name__)

DEFAULT_MAX_ITERATIONS = 10


def run_tool_calling_loop(
    model: BaseChatModel,
    tools: Sequence[BaseTool],
    user_message: str,
    *,
    tool_choice: str | dict | None = None,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
) -> AIMessage:
    """Run a complete tool-calling conversation loop.

    Binds tools to the model, sends the user message, and iterates
    through tool call / tool result rounds until the model produces
    a final response without tool calls.

    Args:
        model: A LangChain chat model instance.
        tools: Tools to make available to the model.
        user_message: The initial user prompt.
        tool_choice: Control which tools the model can call.
            "auto" (default) lets the model decide, "any" or "required"
            forces tool use, or pass a specific tool name.
        max_iterations: Maximum number of model invocations to prevent
            infinite loops.

    Returns:
        The final AIMessage containing the model's text response.

    Raises:
        RuntimeError: If the maximum iteration limit is reached.
    """
    # Step 2: Bind tools to model
    bind_kwargs: dict = {}
    if tool_choice is not None:
        bind_kwargs["tool_choice"] = tool_choice

    model_with_tools = model.bind_tools(tools, **bind_kwargs)
    executor = ToolExecutor(tools)

    # Initialize conversation
    messages: list[BaseMessage] = [HumanMessage(content=user_message)]

    for iteration in range(1, max_iterations + 1):
        logger.info("--- Iteration %d/%d ---", iteration, max_iterations)

        # Step 3: Invoke model
        response: AIMessage = model_with_tools.invoke(messages)
        messages.append(response)

        # Check if the model wants to call tools
        if not response.tool_calls:
            logger.info("Model produced final response (no tool calls).")
            return response

        logger.info(
            "Model requested %d tool call(s): %s",
            len(response.tool_calls),
            [tc["name"] for tc in response.tool_calls],
        )

        # Step 4: Execute tool calls
        tool_messages = executor.execute_tool_calls(response)
        messages.extend(tool_messages)

        # Step 5: Continue loop (next iteration sends updated messages)

    msg = (
        f"Tool calling loop exceeded {max_iterations} iterations. "
        "The model may be stuck in a tool-calling cycle."
    )
    raise RuntimeError(msg)
