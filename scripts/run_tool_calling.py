#!/usr/bin/env python3
"""Run the tool-calling workflow end-to-end.

Demonstrates binding tools to a chat model, invoking the model, executing
tool calls, and continuing the conversation loop until completion.

Usage:
    python scripts/run_tool_calling.py --provider openai --prompt "What's the weather in Tokyo?"
    python scripts/run_tool_calling.py --provider anthropic --prompt "Calculate sqrt(144) + 10"
    python scripts/run_tool_calling.py --help
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.execution.conversation_loop import run_tool_calling_loop
from src.models.chat import create_chat_model
from src.tools.definitions import calculate, get_current_weather, search_knowledge_base

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--provider",
        choices=["openai", "anthropic"],
        default="openai",
        help="LLM provider to use (default: openai).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model name override (uses provider default if not set).",
    )
    parser.add_argument(
        "--prompt",
        default="What's the weather like in San Francisco and Tokyo? Also, what is 25 * 4?",
        help="The user prompt to send to the model.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature (default: 0.0).",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=10,
        help="Maximum tool-calling loop iterations (default: 10).",
    )
    parser.add_argument(
        "--tool-choice",
        default=None,
        help='Tool choice: "auto", "any", "required", or a specific tool name.',
    )
    args = parser.parse_args()

    logger.info("Starting tool-calling workflow")
    logger.info("Provider: %s | Model: %s", args.provider, args.model or "default")
    logger.info("Prompt: %s", args.prompt)

    # Step 1: Create the chat model
    model = create_chat_model(
        provider=args.provider,
        model=args.model,
        temperature=args.temperature,
    )

    # Define tools
    tools = [get_current_weather, calculate, search_knowledge_base]

    # Steps 2-5: Run the tool-calling loop
    response = run_tool_calling_loop(
        model=model,
        tools=tools,
        user_message=args.prompt,
        tool_choice=args.tool_choice,
        max_iterations=args.max_iterations,
    )

    print("\n" + "=" * 60)
    print("FINAL RESPONSE:")
    print("=" * 60)
    print(response.content)

    if response.response_metadata:
        usage = response.response_metadata.get("usage", {})
        if usage:
            print(f"\nToken usage: {usage}")

    logger.info("Workflow completed successfully.")


if __name__ == "__main__":
    main()
