"""Unit tests for tool definitions.

These tests verify tool schemas, argument validation, and simulated
responses without making any network calls.
"""

from __future__ import annotations

import json

from src.tools.definitions import calculate, get_current_weather, search_knowledge_base


class TestGetCurrentWeather:
    """Tests for the get_current_weather tool."""

    def test_known_city_celsius(self) -> None:
        result = json.loads(get_current_weather.invoke({"location": "San Francisco, CA"}))
        assert result["location"] == "San Francisco, CA"
        assert result["unit"] == "celsius"
        assert result["temperature"] == 15
        assert result["condition"] == "Foggy"

    def test_known_city_fahrenheit(self) -> None:
        result = json.loads(
            get_current_weather.invoke(
                {"location": "San Francisco, CA", "unit": "fahrenheit"}
            )
        )
        assert result["unit"] == "fahrenheit"
        assert result["temperature"] == 59.0

    def test_unknown_city_defaults(self) -> None:
        result = json.loads(get_current_weather.invoke({"location": "Unknown City"}))
        assert result["temperature"] == 20
        assert result["condition"] == "Clear"

    def test_tool_schema(self) -> None:
        schema = get_current_weather.args_schema.model_json_schema()
        assert "location" in schema["properties"]
        assert "unit" in schema["properties"]


class TestCalculate:
    """Tests for the calculate tool."""

    def test_basic_arithmetic(self) -> None:
        assert calculate.invoke({"expression": "2 + 3"}) == "5"

    def test_multiplication(self) -> None:
        assert calculate.invoke({"expression": "6 * 7"}) == "42"

    def test_sqrt(self) -> None:
        assert calculate.invoke({"expression": "sqrt(144)"}) == "12.0"

    def test_power(self) -> None:
        assert calculate.invoke({"expression": "2 ** 10"}) == "1024"

    def test_invalid_expression(self) -> None:
        result = calculate.invoke({"expression": "invalid_function()"})
        assert "Error" in result


class TestSearchKnowledgeBase:
    """Tests for the search_knowledge_base tool."""

    def test_matching_query(self) -> None:
        result = json.loads(search_knowledge_base.invoke({"query": "tool calling"}))
        assert len(result) > 0
        assert any("Tool Calling" in r["title"] for r in result)

    def test_no_match(self) -> None:
        result = json.loads(
            search_knowledge_base.invoke({"query": "quantum_computing_xyz"})
        )
        assert result[0]["title"] == "No results"

    def test_max_results(self) -> None:
        result = json.loads(
            search_knowledge_base.invoke({"query": "LangChain models", "max_results": 1})
        )
        assert len(result) <= 1
