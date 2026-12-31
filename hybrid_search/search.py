"""Three ways to search the same table. Each returns a list of SearchResult, best match first."""

from typing import NamedTuple

import psycopg
from psycopg.rows import class_row

from database import embeddings

CANDIDATES = 10  # how many results each search hands to the merge
RRF_K = 60       # the usual value; a higher number makes first place count for less

# <=> is pgvector's cosine distance: 0 means the same direction, so a smaller distance is a better match.
# 1 - distance turns it into a similarity, where higher is better.
VECTOR_SEARCH = """
SELECT source, content, 1 - (embedding <=> %(vector)s::vector) AS score
FROM documents
ORDER BY embedding <=> %(vector)s::vector
LIMIT %(limit)s
"""

# plainto_tsquery turns the question into stems joined by & (AND), so every word would have to match.
# Full questions almost never match like that, so & is replaced by | (OR): any word is enough,
# and ts_rank puts the documents that match more of them higher.
KEYWORD_SEARCH = """
WITH question AS (
    SELECT replace(plainto_tsquery('english', replace(%(question)s, '-', ' '))::text, ' & ', ' | ')::tsquery AS words
)
SELECT source, content, ts_rank(search_words, words) AS score
FROM documents, question
WHERE search_words @@ words
ORDER BY score DESC, source
LIMIT %(limit)s
"""


class SearchResult(NamedTuple):
    """One document that a search found."""
    source: str   # which document, for example "refunds"
    content: str  # the text itself, which is what the agent reads
    score: float  # higher is better, but each kind of search has its own scale


def vector_search(conn: psycopg.Connection, question: str, limit: int = 3) -> list[SearchResult]:
    """Find the documents closest in meaning. Always returns something, even if nothing fits."""
    vector: list[float] = embeddings.embed_query(question)  # must be the same model that embedded the documents
    with conn.cursor(row_factory=class_row(SearchResult)) as cursor:  # turns each row into a SearchResult
        return cursor.execute(VECTOR_SEARCH, {"vector": vector, "limit": limit}).fetchall()


def keyword_search(conn: psycopg.Connection, question: str, limit: int = 3) -> list[SearchResult]:
    """Find the documents that share words with the question. Returns nothing if no word matches."""
    with conn.cursor(row_factory=class_row(SearchResult)) as cursor:
        return cursor.execute(KEYWORD_SEARCH, {"question": question, "limit": limit}).fetchall()


def merge(rankings: list[list[SearchResult]], limit: int = 3) -> list[SearchResult]:
    """Merge ranked results with Reciprocal Rank Fusion: a document gets 1 / (60 + rank) from each list it is in."""
    scores: dict[str, float] = {}  # source: points so far
    contents: dict[str, str] = {}  # source: text
    for ranking in rankings:
        for rank, result in enumerate(ranking, start=1):  # result.score is not used, only the position
            scores[result.source] = scores.get(result.source, 0) + 1 / (RRF_K + rank)
            contents[result.source] = result.content

    merged = [SearchResult(source, contents[source], score) for source, score in scores.items()]
    merged.sort(key=lambda result: result.score, reverse=True)
    return merged[:limit]


def hybrid_search(conn: psycopg.Connection, question: str, limit: int = 3) -> list[SearchResult]:
    """Run both searches and merge them."""
    # Fetch more than we return, so a document that is only 5th in one search can still move up
    return merge([
        vector_search(conn, question, CANDIDATES),
        keyword_search(conn, question, CANDIDATES),
    ], limit)
