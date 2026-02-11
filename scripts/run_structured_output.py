#!/usr/bin/env python3
"""Run the structured output workflow end-to-end.

Demonstrates using with_structured_output() to extract data from text
into Pydantic models using function calling or JSON schema enforcement.

Usage:
    python scripts/run_structured_output.py --schema person --text "John is a 30-year-old engineer from NYC"
    python scripts/run_structured_output.py --schema sentiment --text "I absolutely loved the new restaurant!"
    python scripts/run_structured_output.py --schema movie --text "Inception is a mind-bending thriller"
    python scripts/run_structured_output.py --help
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Literal

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.chat import create_chat_model
from src.output_parsing.schemas import MovieReview, PersonInfo, SentimentAnalysis
from src.output_parsing.structured import extract_structured_output

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

SCHEMA_MAP = {
    "person": PersonInfo,
    "sentiment": SentimentAnalysis,
    "movie": MovieReview,
}

DEFAULT_TEXTS = {
    "person": (
        "Marie Curie was a Polish-born physicist and chemist who conducted "
        "pioneering research on radioactivity. She was the first woman to "
        "win a Nobel Prize and lived in Paris, France."
    ),
    "sentiment": (
        "The new product launch was incredible! Customers are raving about "
        "the improved design, though some noted the price increase. Overall, "
        "the reception has been overwhelmingly positive."
    ),
    "movie": (
        "Inception (2010) directed by Christopher Nolan is a masterpiece of "
        "science fiction. The dream-within-a-dream concept is brilliantly "
        "executed with stunning visuals. However, the plot can be confusing "
        "on first viewing and the emotional core feels somewhat underdeveloped."
    ),
}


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
        help="Model name override.",
    )
    parser.add_argument(
        "--schema",
        choices=list(SCHEMA_MAP.keys()),
        default="person",
        help="Output schema to use (default: person).",
    )
    parser.add_argument(
        "--text",
        default=None,
        help="Input text to extract structured data from (uses example if not set).",
    )
    parser.add_argument(
        "--method",
        choices=["function_calling", "json_mode", "json_schema"],
        default="function_calling",
        help="Extraction method (default: function_calling).",
    )
    parser.add_argument(
        "--include-raw",
        action="store_true",
        help="Include raw model output alongside parsed result.",
    )
    args = parser.parse_args()

    schema_class = SCHEMA_MAP[args.schema]
    input_text = args.text or DEFAULT_TEXTS[args.schema]

    logger.info("Starting structured output workflow")
    logger.info("Schema: %s | Method: %s", args.schema, args.method)
    logger.info("Input: %s", input_text[:100] + "..." if len(input_text) > 100 else input_text)

    # Create the chat model
    model = create_chat_model(
        provider=args.provider,
        model=args.model,
        temperature=0.0,
    )

    # Step 6: Extract structured output
    prompt = f"Extract the following information from this text:\n\n{input_text}"

    result = extract_structured_output(
        model=model,
        schema=schema_class,
        prompt=prompt,
        method=args.method,
        include_raw=args.include_raw,
    )

    print("\n" + "=" * 60)
    print("STRUCTURED OUTPUT:")
    print("=" * 60)

    if args.include_raw and isinstance(result, dict):
        print(f"\nRaw response: {result['raw'].content[:200]}...")
        print(f"Parsing error: {result['parsing_error']}")
        print(f"\nParsed ({schema_class.__name__}):")
        if result["parsed"]:
            print(result["parsed"].model_dump_json(indent=2))
        else:
            print("None (parsing failed)")
    else:
        print(f"\n{schema_class.__name__}:")
        print(result.model_dump_json(indent=2))

    logger.info("Workflow completed successfully.")


if __name__ == "__main__":
    main()
