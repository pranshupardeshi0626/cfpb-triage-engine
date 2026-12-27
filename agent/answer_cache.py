"""SQLite memory of answered questions, so repeats cost no LLM tokens.

An entry keeps the answer and its SQL. The answer is valid only for the data it was written from.
After a data update the SQL can often be rerun for free; see ``sql_survives_data_change``.
"""

from __future__ import annotations

import difflib
import json
import re
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from src.predict import mask_pii

MAX_CACHED_QUESTION_CHARS = 300  # longer inputs are probably pasted complaint text

_SCHEMA = """
CREATE TABLE IF NOT EXISTS answers (
    key TEXT PRIMARY KEY, question TEXT NOT NULL, answer TEXT NOT NULL, sqls TEXT NOT NULL,
    reusable INTEGER NOT NULL, data_version TEXT NOT NULL, setup_version TEXT NOT NULL,
    created_at REAL NOT NULL, hits INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS usage_log (
    at REAL NOT NULL, model TEXT NOT NULL, calls INTEGER NOT NULL,
    input_tokens INTEGER NOT NULL, output_tokens INTEGER NOT NULL
);
"""
_RELATIVE_TIME = re.compile(
    r"\b(latest|last|recent|recently|newest|current|currently|now|today|yesterday|this|past|"
    r"previous|ago|so far|to date)\b"
)
_DATE = re.compile(r"\b(?:19|20)\d{2}(?:-\d{2})?")
_YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
_SQL_STRING = re.compile(r"'((?:[^']|'')*)'")
_WORD = re.compile(r"[a-z0-9]{4,}")


@dataclass
class SavedAnswer:
    """One remembered question."""

    question: str
    answer: str
    sqls: list[str]
    reusable: bool
    data_version: str


def normalize(question: str) -> str:
    """Lowercase, collapse whitespace, and drop end punctuation."""
    return " ".join(question.casefold().split()).rstrip(" ?!.")


def is_storable(question: str) -> bool:
    """Refuse long pasted text and anything containing emails, phones, or account numbers."""
    collapsed = " ".join(question.split())
    return len(collapsed) <= MAX_CACHED_QUESTION_CHARS and mask_pii(collapsed) == collapsed


def sql_survives_data_change(question: str, sqls: list[str]) -> bool:
    """Decide whether rerunning the SQL on new data would still answer the question.

    Not safe when several queries ran (a later one may contain an earlier result), when the
    question is relative to today, or when the SQL has a date or name the user never mentioned.
    """
    asked = normalize(question)
    if len(sqls) != 1 or _RELATIVE_TIME.search(asked):
        return False
    if _DATE.search(sqls[0]) and not _YEAR.search(asked):
        return False
    asked_words = set(_WORD.findall(asked))
    for literal in _SQL_STRING.findall(sqls[0]):
        words = set(_WORD.findall(_DATE.sub(" ", literal.lower())))
        if words and not words & asked_words:
            return False
    return True


class AnswerCache:
    """Small SQLite store; a connection is opened per call so threads and processes can share it."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        with self._open() as con:
            con.executescript(_SCHEMA)

    @contextmanager
    def _open(self) -> Iterator[sqlite3.Connection]:
        con = sqlite3.connect(self.path, timeout=5)
        try:
            with con:
                yield con
        finally:
            con.close()

    def get(self, question: str, setup_version: str) -> SavedAnswer | None:
        """Return the saved entry for the same question under the same schema/model/prompt."""
        key = normalize(question)
        with self._open() as con:
            row = con.execute(
                "SELECT question, answer, sqls, reusable, data_version FROM answers "
                "WHERE key = ? AND setup_version = ?",
                (key, setup_version),
            ).fetchone()
            if row is None:
                return None
            con.execute("UPDATE answers SET hits = hits + 1 WHERE key = ?", (key,))
        return SavedAnswer(row[0], row[1], json.loads(row[2]), bool(row[3]), row[4])

    def put(
        self, question: str, answer: str, sqls: list[str], data_version: str, setup_version: str
    ) -> None:
        """Save or replace an answer; questions that may hold personal data are skipped."""
        if not is_storable(question):
            return
        reusable = sql_survives_data_change(question, sqls)
        with self._open() as con:
            con.execute(
                "INSERT OR REPLACE INTO answers "
                "(key, question, answer, sqls, reusable, data_version, setup_version, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    normalize(question),
                    " ".join(question.split()),
                    answer,
                    json.dumps(sqls),
                    int(reusable),
                    data_version,
                    setup_version,
                    time.time(),
                ),
            )

    def similar(self, question: str, setup_version: str, limit: int = 3) -> list[str]:
        """Return saved questions with close wording, for the user to choose from."""
        with self._open() as con:
            saved = dict(
                con.execute(
                    "SELECT key, question FROM answers WHERE setup_version = ?", (setup_version,)
                ).fetchall()
            )
        key = normalize(question)
        saved.pop(key, None)
        return [saved[k] for k in difflib.get_close_matches(key, saved, n=limit, cutoff=0.6)]

    def record_usage(self, model: str, calls: int, input_tokens: int, output_tokens: int) -> None:
        """Log token counts for one question (never the question itself)."""
        with self._open() as con:
            con.execute(
                "INSERT INTO usage_log VALUES (?, ?, ?, ?, ?)",
                (time.time(), model, calls, input_tokens, output_tokens),
            )
