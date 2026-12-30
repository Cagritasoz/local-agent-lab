"""Create the table and keep it in sync with the documents."""

import psycopg
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings

OLLAMA_URL = "http://localhost:11434"
EMBEDDING_MODEL = "qwen3-embedding:0.6b"
EMBEDDING_SIZE = 1024  # how many numbers this model returns per text

# Matches compose.yaml
DB_URI = "postgresql://lab:lab@127.0.0.1:5433/hybrid_search?connect_timeout=5"

# search_words is for keyword search: Postgres fills it in from content by itself.
# 'english' reduces words to their stem, so "refunds" and "refund" count as the same word.
# Hyphens become spaces first. Otherwise Postgres reads the end of ERR-4013 as the negative number -4013,
# and a search for 4013 finds nothing. search.py does the same to the question.
CREATE_TABLE = f"""
CREATE TABLE IF NOT EXISTS documents (
    id           BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    source       TEXT NOT NULL UNIQUE,
    content      TEXT NOT NULL,
    embedding    VECTOR({EMBEDDING_SIZE}) NOT NULL,
    search_words TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', replace(content, '-', ' '))) STORED
)
"""

# If the source is already in the table, update that row instead of adding a second one
# "source" columns unique constraint could trigger ON CONFLICT.
SAVE_DOCUMENT = """
INSERT INTO documents (source, content, embedding)
VALUES (%s, %s, %s::vector)
ON CONFLICT (source) DO UPDATE
SET content = EXCLUDED.content, embedding = EXCLUDED.embedding
"""

embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL, base_url=OLLAMA_URL, num_gpu=0)  # 0 = run on the CPU


def create_table(conn: psycopg.Connection) -> None:
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")  # turns on pgvector for this database
    conn.execute(CREATE_TABLE)


def sync_documents(conn: psycopg.Connection, documents: list[Document]) -> tuple[int, int]:
    """Make the table match the documents. Returns how many were saved and how many were removed."""
    saved: dict[str, str] = dict(conn.execute("SELECT source, content FROM documents").fetchall())

    # Embedding is the slow part, so only do it for documents that are new or have changed
    # A document that is new or has changed is synced with the database.
    # Saved is a dict source:content, changed is a list of documents.
    changed = [doc for doc in documents if saved.get(doc.metadata["source"]) != doc.page_content]
    if changed:
        vectors: list[list[float]] = embeddings.embed_documents([doc.page_content for doc in changed])
        with conn.cursor() as cursor:
            cursor.executemany(SAVE_DOCUMENT, [
                (doc.metadata["source"], doc.page_content, vector)
                for doc, vector in zip(changed, vectors, strict=True) # zip pairs corresponding elements from two lists.
            ])

    sources = [doc.metadata["source"] for doc in documents]

    # <> ALL(array) means: Delete a row if its source is different from every element in the supplied array.
    removed = conn.execute("DELETE FROM documents WHERE source <> ALL(%s)", [sources]).rowcount
    return len(changed), removed
