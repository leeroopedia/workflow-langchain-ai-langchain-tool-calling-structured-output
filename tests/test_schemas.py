"""Unit tests for Pydantic output schemas."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.output_parsing.schemas import MovieReview, PersonInfo, SentimentAnalysis


class TestPersonInfo:
    def test_full_info(self) -> None:
        person = PersonInfo(
            name="John Doe",
            age=30,
            occupation="Engineer",
            location="NYC",
            summary="A software engineer in New York.",
        )
        assert person.name == "John Doe"
        assert person.age == 30

    def test_minimal_info(self) -> None:
        person = PersonInfo(name="Jane", summary="A person.")
        assert person.age is None
        assert person.occupation is None

    def test_json_schema(self) -> None:
        schema = PersonInfo.model_json_schema()
        assert "name" in schema["properties"]
        assert "summary" in schema["properties"]


class TestSentimentAnalysis:
    def test_valid_sentiment(self) -> None:
        sa = SentimentAnalysis(
            sentiment="positive",
            confidence=0.95,
            reasoning="Very positive language used.",
        )
        assert sa.sentiment == "positive"
        assert sa.confidence == 0.95

    def test_confidence_bounds(self) -> None:
        with pytest.raises(ValidationError):
            SentimentAnalysis(
                sentiment="positive",
                confidence=1.5,
                reasoning="Too high.",
            )


class TestMovieReview:
    def test_full_review(self) -> None:
        review = MovieReview(
            title="Inception",
            year=2010,
            rating=9.0,
            genres=["Sci-Fi", "Thriller"],
            pros=["Great visuals"],
            cons=["Complex plot"],
            recommendation="must_watch",
        )
        assert review.title == "Inception"
        assert review.recommendation == "must_watch"

    def test_rating_bounds(self) -> None:
        with pytest.raises(ValidationError):
            MovieReview(
                title="Bad",
                rating=0.5,
                recommendation="skip",
            )
