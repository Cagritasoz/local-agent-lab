# Persistent memory

The chatbot from [conversation_memory](../conversation_memory/), with its conversations saved in Postgres. Close the program, start it again, and it still knows your name.

## What it shows

- Swapping `InMemorySaver` for `PostgresSaver`. The graph itself does not change.
- `checkpointer.setup()` creates the tables, so there is no ORM and no SQL schema to write.
- Reading the saved conversations at startup, so `show`, `switch` and `new` work across runs.

## Run

Needs Docker, and Ollama running with the [chat model](../README.md#chat-model). From the repo root:

```
docker compose -f persistent_memory/compose.yaml up -d --wait
uv run persistent_memory/main.py
```

Try this:

1. `My name is Alex.`, then `exit`
2. Run it again and ask `What is my name?`

| Command | Does |
| --- | --- |
| `new` | Starts a new conversation (saved once you send a message in it) |
| `switch 1` | Goes back to conversation 1 |
| `show` | Lists the conversations and the one you are in |
| `exit` | Quits |

## Database

| To | Run |
| --- | --- |
| Stop Postgres and keep the data | `docker compose -f persistent_memory/compose.yaml down` |
| Stop Postgres and **delete all conversations** | `docker compose -f persistent_memory/compose.yaml down -v` |
| Open a SQL prompt | `docker compose -f persistent_memory/compose.yaml exec postgres psql -U lab -d chat_memory` |

### What is stored

| Table | Holds | Type |
| --- | --- | --- |
| `checkpoints` | One row per saved step: IDs, timestamps, versions, step number | `jsonb` |
| `checkpoint_blobs` | The state itself, including the messages | `bytea` (MessagePack) |
| `checkpoint_writes` | The output of each node | `bytea` (MessagePack) |

SQL works well for the `jsonb` columns:

```sql
SELECT thread_id, max(checkpoint->>'ts') AS last_used, max((metadata->>'step')::int) AS last_step
FROM checkpoints
GROUP BY thread_id;
```

The messages are binary, so read them through the checkpointer instead:

```python
from langgraph.checkpoint.postgres import PostgresSaver

with PostgresSaver.from_conn_string("postgresql://lab:lab@127.0.0.1:5432/chat_memory") as checkpointer:
    saved = checkpointer.get({"configurable": {"thread_id": "chat-1"}})
    for message in saved["channel_values"]["messages"]:
        print(f"{message.type}: {message.content}")
```

## Limits

- The password is in the files because this database is only for local development and only reachable from your own computer.
- Every step keeps its own copy of the message list, so the database grows faster than the conversation does.
- Nothing is trimmed, so a very long conversation can still outgrow the context size (`num_ctx=32768`).
