"""Structured output extraction using with_structured_output().

Implements Step 6 of the workflow: using with_structured_output() to
force LLM responses into a specific Pydantic schema format.

Source reference:
    - BaseChatOpenAI.with_structured_output:
      langchain_openai/chat_models/base.py (L1961-2078)
    - ChatAnthropic.with_structured_output:
      langchain_anthropic/chat_models.py (L1548-1700)
"""

from __future__ import annotations

import logging
from typing import Any, Literal, TypeVar, overload

from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import BaseModel

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


@overload
def extract_structured_output(
    model: BaseChatModel,
    schema: type[T],
    prompt: str,
    *,
    method: Literal["function_calling", "json_mode", "json_schema"] = ...,
    include_raw: Literal[False] = ...,
) -> T: ...


@overload
def extract_structured_output(
    model: BaseChatModel,
    schema: type[T],
    prompt: str,
    *,
    method: Literal["function_calling", "json_mode", "json_schema"] = ...,
    include_raw: Literal[True],
) -> dict[str, Any]: ...


def extract_structured_output(
    model: BaseChatModel,
    schema: type[T],
    prompt: str,
    *,
    method: Literal["function_calling", "json_mode", "json_schema"] = "function_calling",
    include_raw: bool = False,
) -> T | dict[str, Any]:
    """Extract structured output from an LLM using a Pydantic schema.

    Wraps the model with with_structured_output() and invokes it with
    the given prompt. The model's response is automatically parsed into
    the specified Pydantic model.

    Args:
        model: A LangChain chat model instance.
        schema: A Pydantic BaseModel class defining the output structure.
        prompt: The input prompt for the model.
        method: The extraction method to use:
            - "function_calling": Uses tool/function calling (most compatible).
            - "json_mode": Instructs the model to output JSON.
            - "json_schema": Uses the provider's native JSON schema enforcement.
        include_raw: If True, returns a dict with "raw", "parsed", and
            "parsing_error" keys instead of just the parsed object.

    Returns:
        A Pydantic model instance if include_raw is False, or a dict
        with raw/parsed/parsing_error keys if include_raw is True.
    """
    logger.info(
        "Extracting structured output with schema=%s, method=%s",
        schema.__name__,
        method,
    )

    structured_model = model.with_structured_output(
        schema,
        method=method,
        include_raw=include_raw,
    )

    result = structured_model.invoke(prompt)

    if include_raw:
        logger.info(
            "Structured output (with raw): parsed=%s, error=%s",
            type(result.get("parsed")).__name__ if isinstance(result, dict) else "N/A",
            result.get("parsing_error") if isinstance(result, dict) else "N/A",
        )
    else:
        logger.info("Structured output: %s", type(result).__name__)

    return result
