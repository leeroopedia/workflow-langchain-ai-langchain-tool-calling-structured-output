"""Chat model initialization and configuration.

Provides factory functions for creating LangChain chat model instances
with tool-calling support.
"""

from src.models.chat import create_chat_model

__all__ = ["create_chat_model"]
