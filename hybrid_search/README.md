# Hybrid search

Searching documents by meaning (vector search) and by exact words (keyword search), then merging the results. Everything runs in one Postgres table.

Built in steps:

- [x] 1. Database: save the documents with their embeddings
- [ ] 2. Vector search and keyword search, side by side
- [ ] 3. Merge the two with Reciprocal Rank Fusion
- [ ] 4. Measure vector, keyword and hybrid search on test questions
- [ ] 5. Give the search to an agent as a tool

## Files

| File | Holds |
| --- | --- |
| `documents.py` | The 20 sample documents |
| `database.py` | Creates the table and keeps it in sync with the documents |
| `main.py` | Runs the example |
| `compose.yaml` | Postgres 19 with the pgvector extension |

## Run

Needs Docker, and Ollama running with `qwen3-embedding:0.6b`. From the repo root:

```
docker compose -f hybrid_search/compose.yaml up -d --wait
uv run hybrid_search/main.py
```

You can edit `documents.py` and run it again. Only new or changed documents are embedded, and deleted ones are removed from the table.

## The table

| Column | Type | For |
| --- | --- | --- |
| `source` | `text`, unique | Naming the document |
| `content` | `text` | The text itself |
| `embedding` | `vector(1024)` | Vector search: the meaning as 1024 numbers |
| `search_words` | `tsvector` | Keyword search: the words, reduced to their stems |

Postgres fills in `search_words` by itself whenever `content` changes. To look inside:

```
docker compose -f hybrid_search/compose.yaml exec postgres psql -U lab -d hybrid_search
```

```sql
SELECT source, content, search_words FROM documents WHERE source = 'err-4012';
```

There are no indexes for searching yet. With 20 rows, Postgres is faster reading the whole table.

## Database

| To | Run |
| --- | --- |
| Stop Postgres and keep the data | `docker compose -f hybrid_search/compose.yaml down` |
| Stop Postgres and **delete the data** | `docker compose -f hybrid_search/compose.yaml down -v` |

Delete the data if you change the embedding model. Vectors from different models cannot be compared, and unchanged documents are not embedded again.
