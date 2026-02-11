# LangChain Tool Calling & Structured Output

> Bind external tools to LangChain chat models and extract structured data from LLM responses using Pydantic schemas.

## Overview

### What is this?

This project demonstrates two powerful LangChain capabilities: **tool calling** (letting an LLM invoke external functions during a conversation) and **structured output** (forcing the LLM to return data in a specific schema). Both features build on LangChain's chat model interface and work across providers like OpenAI and Anthropic.

### Why use this?

When building LLM-powered applications, you often need the model to either **do things** (look up data, run calculations, call APIs) or **return data in a specific format** (extract entities, classify text, fill forms). Without these capabilities, you'd need to manually parse free-text responses and hope the model follows your formatting instructions. Tool calling and structured output solve both problems reliably.

### When to use this?

- **Tool calling**: When the model needs to take actions — database lookups, API calls, calculations, file operations
- **Structured output**: When you need guaranteed schema compliance — data extraction, classification, form filling
- **Both together**: When building agents that both act and return structured results

**Example use cases:**
- A conversational assistant that checks weather, runs calculations, and searches a knowledge base
- An entity extraction pipeline that pulls structured person/company data from unstructured text
- A sentiment analysis service that returns typed results with confidence scores
- A movie review parser that extracts ratings, genres, and recommendations

---

## Quick Start

### Prerequisites

- Python 3.10+
- An OpenAI API key (or Anthropic API key)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-langchain-ai-langchain-tool-calling-structured-output.git
cd workflow-langchain-ai-langchain-tool-calling-structured-output
pip install -r requirements.txt
```

Set your API key:

```bash
export OPENAI_API_KEY="sk-..."
# Or for Anthropic:
# export ANTHROPIC_API_KEY="sk-ant-..."
```

### Basic Usage

**Tool calling** — the model calls weather, calculator, and search tools as needed:

```bash
python scripts/run_tool_calling.py --prompt "What's the weather in Tokyo and what is sqrt(256)?"
```

**Structured output** — extract typed data from text:

```bash
python scripts/run_structured_output.py --schema person --text "Marie Curie was a physicist from Poland who lived in Paris"
```

---

## Project Structure

```
workflow-langchain-ai-langchain-tool-calling-structured-output/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Default workflow configuration
├── src/
│   ├── __init__.py
│   ├── tools/                     # Step 1: Tool definitions
│   │   ├── __init__.py
│   │   └── definitions.py         # @tool-decorated functions
│   ├── models/                    # Model initialization
│   │   ├── __init__.py
│   │   └── chat.py                # Provider-agnostic model factory
│   ├── execution/                 # Steps 2-5: Tool binding & loop
│   │   ├── __init__.py
│   │   ├── tool_executor.py       # Dispatches tool calls to functions
│   │   └── conversation_loop.py   # Multi-turn tool-calling loop
│   └── output_parsing/            # Step 6: Structured output
│       ├── __init__.py
│       ├── schemas.py             # Pydantic output schemas
│       └── structured.py          # with_structured_output() wrapper
├── scripts/
│   ├── run_tool_calling.py        # Entry point: tool calling workflow
│   └── run_structured_output.py   # Entry point: structured output workflow
├── examples/
│   └── quick_start.py             # Minimal self-contained example
└── tests/
    ├── __init__.py
    ├── test_tools.py              # Tool definition tests
    ├── test_tool_executor.py      # Tool executor tests
    └── test_schemas.py            # Pydantic schema tests
```

**Why this structure?** The directory layout mirrors the six workflow steps:
1. `src/tools/` — Define tools or output schemas (Step 1)
2. `src/models/` — Initialize the chat model
3. `src/execution/` — Bind tools, invoke model, execute calls, loop (Steps 2-5)
4. `src/output_parsing/` — Extract structured output (Step 6)

Scripts in `scripts/` provide CLI entry points, while `examples/` has minimal copy-paste examples.

---

## Configuration

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--provider` | LLM provider (`openai` or `anthropic`) | `openai` |
| `--model` | Model name (e.g., `gpt-4o`, `claude-sonnet-4-20250514`) | Provider default |
| `--temperature` | Sampling temperature | `0.0` |
| `--tool-choice` | `auto`, `any`, `required`, or a tool name | `auto` |
| `--max-iterations` | Max tool-calling loop rounds | `10` |
| `--method` | Structured output method | `function_calling` |
| `--schema` | Output schema (`person`, `sentiment`, `movie`) | `person` |

### Environment Variables

| Variable | Purpose |
|----------|---------|
| `OPENAI_API_KEY` | OpenAI API authentication |
| `ANTHROPIC_API_KEY` | Anthropic API authentication |

---

## Detailed Usage

### Tool Calling Workflow

The tool calling workflow follows these steps:

1. **Define tools** as Python functions with the `@tool` decorator (`src/tools/definitions.py`)
2. **Bind tools** to the model with `model.bind_tools(tools)` — this sends tool schemas to the provider
3. **Invoke the model** — it decides whether to call tools based on the user's prompt
4. **Execute tool calls** — the `ToolExecutor` dispatches each call to the right function
5. **Loop** — feed tool results back to the model until it produces a final text response

```bash
# Use all three tools with OpenAI
python scripts/run_tool_calling.py \
    --prompt "What's the weather in NYC? Also search for info about LangChain."

# Force tool use
python scripts/run_tool_calling.py \
    --tool-choice required \
    --prompt "Tell me about the weather in London"

# Use Anthropic instead
python scripts/run_tool_calling.py \
    --provider anthropic \
    --prompt "Calculate 2^10 + sqrt(144)"
```

### Structured Output Workflow

The structured output workflow uses `with_structured_output()` to guarantee the response matches a Pydantic schema:

```bash
# Extract person information
python scripts/run_structured_output.py --schema person \
    --text "Elon Musk is a 53-year-old CEO based in Austin, Texas"

# Analyze sentiment
python scripts/run_structured_output.py --schema sentiment \
    --text "The product is decent but overpriced for what it offers"

# Parse a movie review
python scripts/run_structured_output.py --schema movie \
    --text "The Matrix (1999) is a groundbreaking sci-fi action film"

# Include raw model output for debugging
python scripts/run_structured_output.py --schema person --include-raw \
    --text "Ada Lovelace was a mathematician in 19th century England"

# Try different extraction methods
python scripts/run_structured_output.py --method json_schema --schema sentiment \
    --text "I'm extremely happy with the service!"
```

### Adding Custom Tools

Create a new tool by adding a decorated function to `src/tools/definitions.py`:

```python
@tool
def lookup_user(user_id: str) -> str:
    """Look up a user by their ID.

    Args:
        user_id: The unique user identifier.

    Returns:
        JSON string with user information.
    """
    # Your implementation here
    return json.dumps({"id": user_id, "name": "Example User"})
```

### Adding Custom Schemas

Add a new Pydantic model to `src/output_parsing/schemas.py`:

```python
class InvoiceData(BaseModel):
    """Extracted invoice information."""
    vendor: str = Field(description="The vendor or company name.")
    amount: float = Field(description="Total invoice amount.")
    currency: str = Field(description="Currency code (e.g., USD).")
    date: str = Field(description="Invoice date in YYYY-MM-DD format.")
```

---

## Development

### Running Tests

```bash
# Run all unit tests (no API keys needed)
pytest tests/ -v

# Run a specific test file
pytest tests/test_tools.py -v
```

### Code Style

The project follows standard Python conventions:
- Type hints on all functions
- Google-style docstrings
- `ruff` for linting and formatting

---

## Workflow Diagram

```
Define Tools or Schema
        │
        ▼
  ┌─────────────┐
  │ Tool Calling │     OR     ┌──────────────────┐
  │   Path       │            │ Structured Output │
  └──────┬──────┘            │   Path            │
         │                    └────────┬─────────┘
         ▼                             ▼
   bind_tools()              with_structured_output()
         │                             │
         ▼                             ▼
   Invoke Model               Invoke Model
         │                             │
         ▼                             ▼
  ┌──────────────┐            Parse Response
  │ Tool calls?  │─── No ──▶  to Schema
  └──────┬───────┘                    │
    Yes  │                            ▼
         ▼                    Return Pydantic/Dict
   Execute Tools
         │
         ▼
   Feed Results Back ──▶ (loop back to Invoke Model)
         │
    No more calls
         │
         ▼
   Return Final Response
```

---

## References

- [LangChain Documentation](https://docs.langchain.com/oss/python/langchain/overview)
- [LangChain GitHub Repository](https://github.com/langchain-ai/langchain)
- [OpenAI Function Calling](https://platform.openai.com/docs/guides/function-calling)
- [Pydantic Documentation](https://docs.pydantic.dev/)

---

## License

This project is provided under the MIT License.
