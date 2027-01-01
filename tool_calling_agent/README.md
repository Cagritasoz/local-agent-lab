# Tool-calling agent

A LangGraph agent that answers questions about a small shop. The model decides when to call a tool, reads the result, and repeats until it can answer.

```
START -> model -> tools -> model -> ... -> END
```

## What it shows

- Building the model/tools loop by hand with `StateGraph`, `ToolNode` and `tools_condition`
- `search_docs`: vector search over five sample documents, using a local embedding model and an in-memory store
- `multiply`: a plain Python function as a tool
- Stopping an agent that never finishes, with `recursion_limit`

## Run

Needs Ollama running with the [chat model](../README.md#chat-model) and `qwen3-embedding:0.6b`. From the repo root:

```
uv run tool_calling_agent/main.py
```

To ask something else, change `question` in `main()`. The default question has no answer in the documents, so the agent should say it doesn't know.
