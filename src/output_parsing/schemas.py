"""Pydantic schemas for structured output extraction.

These schemas define the structure that the LLM's response must conform to
when using with_structured_output(). The schemas are converted to JSON
schema and sent to the provider's API for enforcement.

Source reference:
    - with_structured_output: langchain_openai/chat_models/base.py
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class PersonInfo(BaseModel):
    """Extracted information about a person.

    Use this schema to extract structured biographical data from
    unstructured text.
    """

    name: str = Field(description="The person's full name.")
    age: int | None = Field(default=None, description="The person's age, if mentioned.")
    occupation: str | None = Field(
        default=None, description="The person's job or occupation."
    )
    location: str | None = Field(
        default=None, description="Where the person lives or is located."
    )
    summary: str = Field(description="A brief one-sentence summary about the person.")


class SentimentAnalysis(BaseModel):
    """Sentiment analysis result for a piece of text.

    Use this schema for classifying text sentiment with a confidence score.
    """

    sentiment: Literal["positive", "negative", "neutral", "mixed"] = Field(
        description="The overall sentiment of the text."
    )
    confidence: float = Field(
        description="Confidence score between 0.0 and 1.0.",
        ge=0.0,
        le=1.0,
    )
    reasoning: str = Field(
        description="Brief explanation of why this sentiment was assigned."
    )
    key_phrases: list[str] = Field(
        default_factory=list,
        description="Key phrases that contributed to the sentiment classification.",
    )


class MovieReview(BaseModel):
    """Structured movie review extraction.

    Demonstrates a more complex nested schema for structured output.
    """

    title: str = Field(description="The movie title.")
    year: int | None = Field(default=None, description="Release year of the movie.")
    rating: float = Field(
        description="Rating on a scale of 1.0 to 10.0.",
        ge=1.0,
        le=10.0,
    )
    genres: list[str] = Field(
        default_factory=list,
        description="List of genres the movie belongs to.",
    )
    pros: list[str] = Field(
        default_factory=list,
        description="Positive aspects of the movie.",
    )
    cons: list[str] = Field(
        default_factory=list,
        description="Negative aspects of the movie.",
    )
    recommendation: Literal["must_watch", "worth_watching", "skip"] = Field(
        description="Overall recommendation."
    )
