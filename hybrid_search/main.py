import sys
from itertools import zip_longest

import psycopg
from ollama import ResponseError

from database import DB_URI, create_table, sync_documents
from documents import DOCUMENTS
from search import SearchResult, hybrid_search, keyword_search, vector_search

EXAMPLES: list[str] = [
    "How long does the battery of the X210 last?",  # both find it
    "240 Hz",                                       # vector search ranks the right laptop only third, hybrid first
    "When can I call you?",                         # keyword search finds nothing, hybrid still works
    "Can I get my money back?",                     # hybrid is worse than vector search: "get" matches a wrong document
    "Do you sell phones?",                          # no document answers this, but both return something
]


def format_result(result: SearchResult | None) -> str:
    """Make the text for one cell. A search that found fewer documents leaves its cell empty."""
    if result is None:
        return "-"
    return f"{result.source:<20} {result.score:.4f}"


def compare(conn: psycopg.Connection, question: str) -> None:
    """Print the results of the three searches next to each other."""
    print(f"\n{question}")
    print(f"     {'VECTOR':<30}{'KEYWORD':<30}HYBRID")
    rows = zip_longest(  # one row per rank, with None where a search has no more results
        vector_search(conn, question),
        keyword_search(conn, question),
        hybrid_search(conn, question),
    )
    for rank, (vector, keyword, hybrid) in enumerate(rows, start=1):
        print(f"  {rank}. {format_result(vector):<30}{format_result(keyword):<30}{format_result(hybrid)}")


def main() -> None:
    # Use the question from the command line if there is one, otherwise the examples
    questions = [" ".join(sys.argv[1:])] if len(sys.argv) > 1 else EXAMPLES
    try:
        # Everything in this block is one transaction: it is saved at the end, or not at all if something fails
        with psycopg.connect(DB_URI) as conn:
            create_table(conn)
            saved, removed = sync_documents(conn, DOCUMENTS)
            print(f"Saved {saved} new or changed documents, removed {removed}.")
            for question in questions:
                compare(conn, question)
    except psycopg.OperationalError as error:
        print(f"Could not reach Postgres. Is the container running? See the README.\n{error}")
    except ConnectionError:
        print("Ollama is not running. Double-click start-ollama and try again.")
    except ResponseError as error:
        print(f"Ollama returned an error: {error}")


if __name__ == "__main__":
    main()
