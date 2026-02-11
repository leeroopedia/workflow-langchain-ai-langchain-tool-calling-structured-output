"""Structured output extraction using with_structured_output().

Provides utilities for extracting structured data from LLM responses
using Pydantic schemas and JSON schema enforcement.
"""

from src.output_parsing.structured import extract_structured_output
from src.output_parsing.schemas import (
    PersonInfo,
    SentimentAnalysis,
    MovieReview,
)

__all__ = [
    "extract_structured_output",
    "PersonInfo",
    "SentimentAnalysis",
    "MovieReview",
]
