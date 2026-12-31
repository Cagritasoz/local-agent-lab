# Hybrid search

Searching documents by meaning (vector search) and by exact words (keyword search), then merging the results. Everything runs in one Postgres table.

Built in steps:

- [x] 1. Database: save the documents with their embeddings
- [x] 2. Vector search and keyword search, side by side
- [x] 3. Merge the two with Reciprocal Rank Fusion
- [x] 4. Measure vector, keyword and hybrid search on test questions
- [x] 5. Give the search to an agent as a tool
- [ ] 6. Test the agent's answers (done), then add a second tool that compares laptops
- [ ] 7. Check each answer before the user sees it

## Files

| File | Holds |
| --- | --- |
| `documents.py` | The 20 sample documents |
| `database.py` | Creates the table and keeps it in sync with the documents |
| `search.py` | The vector, keyword and hybrid search |
| `main.py` | Runs all three searches and prints them side by side |
| `agent.py` | A LangGraph agent that uses the hybrid search as its tool |
| `questions.py` | The test questions, with the right document and the facts the answer needs |
| `evaluate.py` | Scores the three searches: was the right document found? |
| `evaluate_agent.py` | Scores the agent: does the answer contain the right facts? |
| `compose.yaml` | Postgres 19 with the pgvector extension |

## Run

Needs Docker, and Ollama running with `qwen3-embedding:0.6b` (and `qwen3.5:4b` for the agent). From the repo root:

```
docker compose -f hybrid_search/compose.yaml up -d --wait
uv run hybrid_search/main.py
```

That runs a few example questions. To ask your own:

```
uv run hybrid_search/main.py "Which laptop has 32 GB?"
```

To ask the agent instead, with or without your own question:

```
uv run hybrid_search/agent.py
uv run hybrid_search/agent.py "Can I get my money back?"
```

You can edit `documents.py` and run it again. Only new or changed documents are embedded, and deleted ones are removed from the table.

To check the type hints:

```
uv run mypy
```

It runs in strict mode, so a missing or wrong hint is an error. The settings are in the root `pyproject.toml`.

## The two searches

| | Vector | Keyword |
| --- | --- | --- |
| Compares | Meaning, using embeddings | Words, reduced to their stems |
| Score | Cosine similarity, 1 is identical | `ts_rank`, higher means more matching words |
| Fails on | `240 Hz`: the right laptop is only third | `Can I get my money back?`: the text says "refunds" |
| If nothing fits | Still returns the closest documents | Returns nothing, unless a common word happens to match |

The two scores are on different scales, so they cannot be compared with each other.

Things to know about keyword search in Postgres:

- By default every word of the question has to match, which full questions rarely do. `search.py` changes that to any word.
- `ts_rank` does not know which words are rare. In "I got ERR-5030 when my card was charged", the word "card" counts as much as the code, so the right document is not in the top three.
- Postgres would read the end of `ERR-4013` as the negative number `-4013`, and a search for `4013` would find nothing. Hyphens are replaced by spaces, in the table and in the question, to avoid that.

## Merging them

`hybrid_search` runs both searches and merges them with Reciprocal Rank Fusion (RRF). It ignores the scores and uses only the position: a document gets `1 / (60 + rank)` from each list it is in, and the points are added up. Documents that both searches find rise to the top.

What it does not fix:

- **A weak match in one search counts as much as a strong one.** For "Can I get my money back?", keyword search finds only `education-discount`, because of the word "get" ("teachers get 10% off"). That is first place, so it beats `refunds`, which vector search had right.
- **Both searches being wrong.** "I got ERR-5030 when my card was charged" still misses.
- **Comparisons.** "Which one has the best ram?" needs something that reads the numbers. Search only finds related text.

## Measuring it

```
uv run hybrid_search/evaluate.py
```

For each test question it checks where the right document ended up:

| | First | In top 3 | In top 5 |
| --- | --- | --- | --- |
| Vector | 26 of 36 (72%) | 35 (97%) | 36 (100%) |
| Keyword | 21 of 36 (58%) | 26 (72%) | 29 (81%) |
| Hybrid | 26 of 36 (72%) | 35 (97%) | 36 (100%) |

Overall, hybrid is no better than vector search here. It is better on some questions and worse on others:

| Right document first | Vector | Keyword | Hybrid |
| --- | --- | --- | --- |
| Exact codes, names and numbers (10) | 7 | 10 | **10** |
| Asked in other words than the text (10) | **9** | 2 | 6 |
| Full sentence with an important word (10) | 7 | 6 | 7 |
| Comparisons (6) | 3 | 3 | 3 |

- "First" matters if only one document is used. "In top 3" matters for an agent, because it reads all of them.
- With only 20 documents, being in the top 5 is easy. Expect lower numbers with more documents.
- With 36 questions, a difference of one or two is not proof of anything.
- After changing the search, run it again. Do not remove questions that fail.

## The agent

`agent.py` is the same loop as in `tool_calling_agent`: the model asks for a tool, reads the result, and repeats until it answers. It prints every search, so you can see what the answer is based on.

- **One tool, `search_docs`.** It runs the hybrid search, so the model does not have to choose between vector and keyword search.
- **The model writes its own search text.** "Can I get my money back?" becomes `refund`, so the scores above, measured on the original questions, do not carry over exactly.
- **It gets the text of the top 3 documents, but no scores.** An RRF score only says how high a document ranked, not how well it fits.

In one run over the 36 test questions, the right document was among those the agent read 34 times. The other two:

| Question | What went wrong |
| --- | --- |
| `4013` | It answered without searching |
| I got ERR-5030 when my card was charged | It searched for `ERR-5030 card charged error`, missed the document, and said the code is not in the documents |

The agent does not check its own answers. It stops when the model replies without asking for a tool, whether the answer is right or not.

Comparisons can also sound more certain than they are. "Which one has the best ram?" gives the Nimbus X210, but the documents do not say how much memory the Forge G7 and the Pebble S1 have.

## Testing the answers

```
uv run hybrid_search/evaluate_agent.py
```

It asks the agent all 58 questions, which takes about two minutes, and prints every answer. An answer is correct if it contains the expected facts, such as "14 days". The 36 search questions are used again, plus 22 only for the agent:

| Kind | Correct |
| --- | --- |
| Exact, meaning, mixed and comparison (the 36 search questions) | 33 of 36 |
| New: not used while building the agent | 8 of 12 |
| No answer: the documents do not say, so the agent has to admit it | 4 of 8 |
| Chat: nothing to look up | 2 of 2 |
| **Total** | **47 of 58 (81%)** |

Two runs gave the same score. What goes wrong:

- **It does not search** for a bare number, such as `4013`, `5030` or `15:00`.
- **It makes things up.** Asked about Linux, it said that all laptops come with Windows. No document says that.
- **It searches, but misses the document or a fact**, as with ERR-5030.

Small prompt changes matter. Without "and do not tell about the documents returned" in the prompt, one run scored 51 of 58.

The test only looks for words, so read the answers too. "Which one has the best ram?" counts as correct, but the agent never knew the memory of two of the four laptops.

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
