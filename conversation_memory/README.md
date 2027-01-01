# Conversation memory

A chatbot that remembers what you said earlier in the conversation, such as your name. It uses LangGraph's `InMemorySaver` checkpointer, with no RAG and no tools.

## What it shows

- The model itself remembers nothing. The checkpointer saves the message history and loads it again on every call, so the model sees the whole conversation each time.
- `thread_id` picks which conversation to continue. A new `thread_id` starts with an empty history.
- Input tokens grow with every message, because the history is sent again each time.

## Run

Needs Ollama running with the [chat model](../README.md#chat-model). From the repo root:

```
uv run conversation_memory/main.py
```

Try this:

1. `My name is Alex.`
2. `What is my name?` It remembers.
3. `new`, then `What is my name?` It doesn't know, because this is a different conversation.
4. `switch 1`, then `What is my name?` It remembers again, because the first conversation was saved.

| Command | Does |
| --- | --- |
| `new` | Starts a new conversation |
| `switch 1` | Goes back to conversation 1 |
| `show` | Lists the conversations and the one you are in |
| `exit` | Quits |

## Limits

- The memory lives in RAM, so it is gone when the program exits. A database checkpointer such as `SqliteSaver` would keep it.
- Nothing is trimmed. Once a conversation outgrows the context size (`num_ctx=32768`), the model can no longer see all of it.
- The model supports up to 262,144 tokens, but memory is the real limit. On a 6 GB RTX 2060, 32K fits fully on the GPU (about 75 tokens/s), while 64K spills onto the CPU (about 18 tokens/s). Check yours with `ollama ps`, and lower `num_ctx` if it is not 100% GPU.
