"""Tool definitions using LangChain's @tool decorator.

Each tool is a Python function decorated with @tool, which automatically
generates a JSON schema from the function signature and docstring. The
schema is sent to the LLM so it knows how to call the tool.

Source reference:
    - @tool decorator: langchain_core/tools/convert.py
    - BaseTool class: langchain_core/tools/base.py
"""

from __future__ import annotations

import json
import math
from typing import Literal

from langchain_core.tools import tool


@tool
def get_current_weather(
    location: str,
    unit: Literal["celsius", "fahrenheit"] = "celsius",
) -> str:
    """Get the current weather for a given location.

    Args:
        location: City and state/country, e.g. "San Francisco, CA".
        unit: Temperature unit, either "celsius" or "fahrenheit".

    Returns:
        JSON string with weather information.
    """
    # Simulated weather data for demonstration purposes.
    weather_data = {
        "san francisco": {"temp_c": 15, "condition": "Foggy"},
        "new york": {"temp_c": 22, "condition": "Sunny"},
        "london": {"temp_c": 12, "condition": "Rainy"},
        "tokyo": {"temp_c": 28, "condition": "Humid"},
    }

    city_key = location.lower().split(",")[0].strip()
    data = weather_data.get(city_key, {"temp_c": 20, "condition": "Clear"})

    temp = data["temp_c"]
    if unit == "fahrenheit":
        temp = round(temp * 9 / 5 + 32, 1)

    return json.dumps({
        "location": location,
        "temperature": temp,
        "unit": unit,
        "condition": data["condition"],
    })


@tool
def calculate(expression: str) -> str:
    """Evaluate a mathematical expression and return the result.

    Supports basic arithmetic operations: +, -, *, /, ** (power),
    sqrt, and common math functions.

    Args:
        expression: A mathematical expression to evaluate,
            e.g. "2 + 3 * 4" or "sqrt(144)".

    Returns:
        The result of the calculation as a string.
    """
    # Allowlist of safe names for evaluation
    safe_names = {
        "sqrt": math.sqrt,
        "abs": abs,
        "round": round,
        "pow": pow,
        "min": min,
        "max": max,
        "pi": math.pi,
        "e": math.e,
        "log": math.log,
        "sin": math.sin,
        "cos": math.cos,
        "tan": math.tan,
    }

    try:
        # Only allow safe mathematical operations
        result = eval(expression, {"__builtins__": {}}, safe_names)  # noqa: S307
        return str(result)
    except Exception as exc:
        return f"Error evaluating expression: {exc}"


@tool
def search_knowledge_base(query: str, max_results: int = 3) -> str:
    """Search a knowledge base for relevant information.

    Args:
        query: The search query string.
        max_results: Maximum number of results to return.

    Returns:
        JSON string with search results.
    """
    # Simulated knowledge base for demonstration purposes.
    knowledge = [
        {
            "title": "LangChain Overview",
            "content": (
                "LangChain is a framework for building applications "
                "powered by large language models."
            ),
        },
        {
            "title": "Tool Calling",
            "content": (
                "Tool calling allows LLMs to invoke external functions "
                "during a conversation to fetch data or perform actions."
            ),
        },
        {
            "title": "Structured Output",
            "content": (
                "Structured output forces the model to return responses "
                "conforming to a specific Pydantic or JSON schema."
            ),
        },
        {
            "title": "Chat Models",
            "content": (
                "Chat models in LangChain wrap LLM provider APIs and "
                "provide a unified interface via BaseChatModel."
            ),
        },
    ]

    # Simple keyword matching for demonstration
    query_lower = query.lower()
    scored = []
    for entry in knowledge:
        text = f"{entry['title']} {entry['content']}".lower()
        score = sum(1 for word in query_lower.split() if word in text)
        if score > 0:
            scored.append((score, entry))

    scored.sort(key=lambda x: x[0], reverse=True)
    results = [item for _, item in scored[:max_results]]

    if not results:
        results = [{"title": "No results", "content": "No matching documents found."}]

    return json.dumps(results, indent=2)
