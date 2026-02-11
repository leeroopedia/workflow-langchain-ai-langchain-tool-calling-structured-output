#!/usr/bin/env python3
"""Quick start example: tool calling and structured output in ~30 lines.

This is a minimal, self-contained example showing both workflows.
Requires: pip install langchain-openai
Set OPENAI_API_KEY in your environment before running.
"""

from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field


# --- Tool Calling Example ---
@tool
def multiply(a: int, b: int) -> int:
    """Multiply two numbers."""
    return a * b


model = ChatOpenAI(model="gpt-4o-mini", temperature=0)
model_with_tools = model.bind_tools([multiply])

# Invoke and handle tool calls
response = model_with_tools.invoke("What is 6 times 7?")
if response.tool_calls:
    for tc in response.tool_calls:
        result = multiply.invoke(tc["args"])
        print(f"Tool call: {tc['name']}({tc['args']}) = {result}")


# --- Structured Output Example ---
class Joke(BaseModel):
    """A joke with setup and punchline."""
    setup: str = Field(description="The setup of the joke.")
    punchline: str = Field(description="The punchline.")
    rating: int = Field(description="How funny from 1-10.", ge=1, le=10)


structured_model = model.with_structured_output(Joke)
joke = structured_model.invoke("Tell me a programming joke.")
print(f"\nJoke: {joke.setup}")
print(f"Punchline: {joke.punchline}")
print(f"Rating: {joke.rating}/10")
