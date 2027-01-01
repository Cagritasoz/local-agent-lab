# local-agent-lab

Experiments with the building blocks of modern agentic systems, using local models through [Ollama](https://ollama.com). Each directory is a standalone example of one feature, with its own README.

## Examples

| Directory | Shows |
| --- | --- |
| [tool_calling_agent](tool_calling_agent/) | A LangGraph agent that loops between the model and its tools: vector search and multiplication |
| [conversation_memory](conversation_memory/) | A chatbot that remembers the conversation, using LangGraph's in-memory checkpointer |
| [persistent_memory](persistent_memory/) | The same chatbot with its conversations saved in Postgres, so they survive a restart |
| [hybrid_search](hybrid_search/) | Searching documents by meaning and by exact words, with Postgres and pgvector, and an agent that checks its answers |

## Setup

Requires Python 3.13+, [uv](https://docs.astral.sh/uv/) and a running Ollama server on `http://localhost:11434`.

```
uv sync
ollama pull qwen3-embedding:0.6b
```

All examples share one environment, defined by the `pyproject.toml` in the root. Run any of them from the root:

```
uv run <directory>/main.py
```

### Chat model

The examples use the model named in the `CHAT_MODEL` environment variable, or `qwen3.5:4b` if it is not set. Pull the one for the machine:

| Machine | Chat model | `CHAT_MODEL` | Pull it with |
| --- | --- | --- | --- |
| Desktop | Qwen 4B | not needed | `ollama pull qwen3.5:4b` |
| Laptop | MiMo 9B | `mimo-v2.6:9b-q4_K_M` | `ollama pull mimo-v2.6:9b-q4_K_M` |

To set it permanently on Windows, run this once and then restart the terminal and the IDE:

```
setx CHAT_MODEL "mimo-v2.6:9b-q4_K_M"
```

## Adding an example

1. Create a directory named after the feature, with a `main.py` and a `README.md`. Larger examples can add more modules next to `main.py` and import them directly.
2. Add any new dependencies from the root with `uv add <package>`.
3. Add a row to the table above.
