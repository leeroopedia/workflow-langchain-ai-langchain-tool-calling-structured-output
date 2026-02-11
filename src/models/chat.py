"""Chat model factory for creating provider-specific model instances.

Supports OpenAI and Anthropic models. The factory abstracts away provider
differences so the rest of the workflow code is provider-agnostic.

Source reference:
    - ChatOpenAI: langchain_openai/chat_models/base.py (BaseChatOpenAI)
    - ChatAnthropic: langchain_anthropic/chat_models.py
"""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel

logger = logging.getLogger(__name__)

# Supported providers and their default models
PROVIDER_DEFAULTS: dict[str, dict[str, Any]] = {
    "openai": {
        "model": "gpt-4o-mini",
        "class_path": "langchain_openai.ChatOpenAI",
    },
    "anthropic": {
        "model": "claude-sonnet-4-20250514",
        "class_path": "langchain_anthropic.ChatAnthropic",
    },
}


def create_chat_model(
    provider: str = "openai",
    model: str | None = None,
    temperature: float = 0.0,
    **kwargs: Any,
) -> BaseChatModel:
    """Create a chat model instance for the specified provider.

    Args:
        provider: LLM provider name ("openai" or "anthropic").
        model: Model identifier. Uses provider default if not specified.
        temperature: Sampling temperature (0.0 = deterministic).
        **kwargs: Additional provider-specific parameters (e.g., api_key).

    Returns:
        An initialized chat model instance.

    Raises:
        ValueError: If the provider is not supported.
        ImportError: If the provider package is not installed.
    """
    provider = provider.lower()
    if provider not in PROVIDER_DEFAULTS:
        msg = (
            f"Unsupported provider: {provider!r}. "
            f"Supported: {list(PROVIDER_DEFAULTS.keys())}"
        )
        raise ValueError(msg)

    config = PROVIDER_DEFAULTS[provider]
    model_name = model or config["model"]
    class_path = config["class_path"]

    # Dynamic import of the provider class
    module_path, class_name = class_path.rsplit(".", 1)
    try:
        import importlib

        module = importlib.import_module(module_path)
        model_class = getattr(module, class_name)
    except ImportError as exc:
        msg = (
            f"Provider package not installed for {provider!r}. "
            f"Install it with: pip install {module_path.replace('_', '-')}"
        )
        raise ImportError(msg) from exc

    logger.info("Creating %s model: %s (temperature=%.2f)", provider, model_name, temperature)
    return model_class(model=model_name, temperature=temperature, **kwargs)
