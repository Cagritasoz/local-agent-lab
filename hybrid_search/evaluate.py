"""Score the three searches on the test questions: how often is the right document near the top?"""

from collections.abc import Callable

import psycopg
from ollama import ResponseError

from database import DB_URI, create_table, sync_documents
from documents import DOCUMENTS
from questions import QUESTIONS, TestQuestion
from search import SearchResult, hybrid_search, keyword_search, vector_search

# Any function that takes a connection, a question and a limit, and returns search results
SearchFunction = Callable[[psycopg.Connection, str, int], list[SearchResult]]

SEARCHES: dict[str, SearchFunction] = {
    "vector": vector_search,
    "keyword": keyword_search,
    "hybrid": hybrid_search,
}
DEPTH = 5  # how many results to look at per question


def find_position(results: list[SearchResult], expected: str) -> int | None:
    """Return the position of the right document (1 is first), or None if it was not found."""
    for position, result in enumerate(results, start=1):
        if result.source == expected:
            return position
    return None


def count_hits(positions: list[int | None], top: int) -> int:
    """Count how often the right document was in the first `top` results."""
    return sum(1 for position in positions if position is not None and position <= top)


def print_totals(positions: dict[str, list[int | None]]) -> None:
    total = len(QUESTIONS)
    print(f"\nRIGHT DOCUMENT FOUND ({total} questions)")
    print(f"{'':<12}{'first':<14}{'in top 3':<14}in top {DEPTH}")
    for name, found in positions.items():
        cells = [f"{count_hits(found, top)} ({count_hits(found, top) / total:.0%})" for top in (1, 3, DEPTH)]
        print(f"{name:<12}{cells[0]:<14}{cells[1]:<14}{cells[2]}")


def print_by_kind(positions: dict[str, list[int | None]]) -> None:
    print("\nBY KIND OF QUESTION (first / in top 3)")
    print(f"{'':<20}" + "".join(f"{name:<12}" for name in positions))
    for kind in dict.fromkeys(test.kind for test in QUESTIONS):  # each kind once, in order
        numbers = [i for i, test in enumerate(QUESTIONS) if test.kind == kind]
        line = f"{f'{kind} ({len(numbers)})':<20}"
        for found in positions.values():
            of_this_kind = [found[i] for i in numbers]
            line += f"{f'{count_hits(of_this_kind, 1)} / {count_hits(of_this_kind, 3)}':<12}"
        print(line)


def print_misses(positions: dict[str, list[int | None]]) -> None:
    print(f"\nHYBRID DID NOT PUT IT FIRST (position in each search, - is not in the top {DEPTH})")
    print("".join(f"{name:<9}" for name in positions) + "question -> right document")
    for i, test in enumerate(QUESTIONS):
        if positions["hybrid"][i] != 1:
            print("".join(f"{found[i] or '-':<9}" for found in positions.values()) + f"{test.question} -> {test.expected}")


def check_questions(questions: list[TestQuestion]) -> None:
    """Stop if a question expects a document that does not exist, because it could never be found."""
    sources = {doc.metadata["source"] for doc in DOCUMENTS}
    unknown = [test.expected for test in questions if test.expected not in sources]
    if unknown:
        raise SystemExit(f"questions.py expects documents that do not exist: {unknown}")


def main() -> None:
    check_questions(QUESTIONS)
    try:
        with psycopg.connect(DB_URI) as conn:
            create_table(conn)
            sync_documents(conn, DOCUMENTS)
            positions: dict[str, list[int | None]] = {
                name: [find_position(search(conn, test.question, DEPTH), test.expected) for test in QUESTIONS] for name, search in SEARCHES.items()
            }
    except psycopg.OperationalError as error:
        print(f"Could not reach Postgres. Is the container running? See the README.\n{error}")
    except ConnectionError:
        print("Ollama is not running. Double-click start-ollama and try again.")
    except ResponseError as error:
        print(f"Ollama returned an error: {error}")
    else:
        print_totals(positions)
        print_by_kind(positions)
        print_misses(positions)


if __name__ == "__main__":
    main()
