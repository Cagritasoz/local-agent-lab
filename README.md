# local-agent-lab

Experiments with the building blocks of modern agentic systems, using local models through [Ollama](https://ollama.com). Each Python file is standalone and demonstrates one feature.

## Setup

Requires Python 3.13+, [uv](https://docs.astral.sh/uv/) and a running Ollama server on `http://localhost:11434`.

```
uv sync
ollama pull qwen3.5:4b
ollama pull qwen3-embedding:0.6b
```

## Experiments

| File | Shows |
| --- | --- |
| `tool_calling_agent.py` | A LangGraph agent that loops between the model and its tools: vector search over a few shop documents, and multiplication |

Run one with:

```
uv run tool_calling_agent.py
```
