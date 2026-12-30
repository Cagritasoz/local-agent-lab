"""Two ways to search the same table. Each returns (source, score) rows, best match first."""

import psycopg

from database import embeddings

# <=> is pgvector's cosine distance: 0 means the same direction, so a smaller distance is a better match.
# 1 - distance turns it into a similarity, where higher is better.
VECTOR_SEARCH = """
SELECT source, 1 - (embedding <=> %(vector)s::vector) AS score
FROM documents
ORDER BY embedding <=> %(vector)s::vector
LIMIT %(limit)s
"""

# plainto_tsquery turns the question into stems joined by & (AND), so every word would have to match.
# Full questions almost never match like that, so & is replaced by | (OR): any word is enough,
# and ts_rank puts the documents that match more of them higher.
KEYWORD_SEARCH = """
WITH question AS (
    SELECT replace(plainto_tsquery('english', %(question)s)::text, ' & ', ' | ')::tsquery AS words
)
SELECT source, ts_rank(search_words, words) AS score
FROM documents, question
WHERE search_words @@ words
ORDER BY score DESC, source
LIMIT %(limit)s
"""


def vector_search(conn: psycopg.Connection, question: str, limit: int = 3):
    """Find the documents closest in meaning. Always returns something, even if nothing fits."""
    vector = embeddings.embed_query(question)  # must be the same model that embedded the documents
    return conn.execute(VECTOR_SEARCH, {"vector": vector, "limit": limit}).fetchall()


def keyword_search(conn: psycopg.Connection, question: str, limit: int = 3):
    """Find the documents that share words with the question. Returns nothing if no word matches."""
    return conn.execute(KEYWORD_SEARCH, {"question": question, "limit": limit}).fetchall()
