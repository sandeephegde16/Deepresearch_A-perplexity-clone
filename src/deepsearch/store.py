"""Conversation persistence: threads, turns, and the sources each turn found.

Plain ``sqlite3`` from the standard library -- no ORM and no extra
dependency. A thread is one conversation; a turn is one question-and-answer
inside it; sources are the pages that turn's agent run actually consulted.

A connection is opened per operation rather than held open on the module.
That is deliberate: answers are written by a background task *after* the
HTTP request that started them has already returned, so a single shared
connection would need cross-thread locking to be safe. SQLite opens are
cheap, and WAL mode (set on every connect) lets the reader serving the UI
proceed while a writer is finishing a turn.
"""
from __future__ import annotations

import sqlite3
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS threads (
    id          TEXT PRIMARY KEY,
    title       TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS turns (
    id          TEXT PRIMARY KEY,
    thread_id   TEXT NOT NULL REFERENCES threads(id) ON DELETE CASCADE,
    seq         INTEGER NOT NULL,
    question    TEXT NOT NULL,
    answer      TEXT,
    run_id      TEXT NOT NULL,
    status      TEXT NOT NULL,
    error       TEXT,
    created_at  TEXT NOT NULL,
    UNIQUE (thread_id, seq)
);

CREATE TABLE IF NOT EXISTS sources (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    turn_id  TEXT NOT NULL REFERENCES turns(id) ON DELETE CASCADE,
    url      TEXT NOT NULL,
    title    TEXT,
    snippet  TEXT
);

CREATE INDEX IF NOT EXISTS idx_turns_thread ON turns(thread_id, seq);
CREATE INDEX IF NOT EXISTS idx_sources_turn ON sources(turn_id);
"""

# A turn's lifecycle. It exists as RUNNING from the moment the question is
# asked -- before any answer exists -- because the UI needs something to
# attach live progress to while the agent works.
STATUS_RUNNING = "running"
STATUS_COMPLETED = "completed"
STATUS_FAILED = "failed"

_TITLE_MAX = 120


@dataclass(frozen=True, slots=True)
class Source:
    url: str
    title: str | None = None
    snippet: str | None = None


@dataclass(frozen=True, slots=True)
class Turn:
    id: str
    thread_id: str
    seq: int
    question: str
    answer: str | None
    run_id: str
    status: str
    error: str | None
    created_at: str
    sources: list[Source] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class Thread:
    id: str
    title: str
    created_at: str
    updated_at: str
    turn_count: int = 0


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _title_from(question: str) -> str:
    """A thread is titled by the question that started it -- the same thing
    a person would scan a history list for."""
    collapsed = " ".join(question.split())
    if len(collapsed) <= _TITLE_MAX:
        return collapsed
    return collapsed[: _TITLE_MAX - 1].rstrip() + "…"


class Store:
    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._memory_connection: sqlite3.Connection | None = None
        with self._connect() as conn:
            conn.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        # ":memory:" would be a *different* empty database on every connect,
        # so tests using it keep one connection for the Store's lifetime.
        if self.path == ":memory:":
            if self._memory_connection is None:
                self._memory_connection = sqlite3.connect(":memory:", check_same_thread=False)
                self._memory_connection.row_factory = sqlite3.Row
                self._memory_connection.execute("PRAGMA foreign_keys = ON")
            return self._memory_connection
        conn = sqlite3.connect(self.path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    # ------------------------------------------------------------- threads

    def create_thread(self, question: str) -> str:
        thread_id = uuid.uuid4().hex
        now = _now()
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO threads (id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (thread_id, _title_from(question), now, now),
            )
        return thread_id

    def list_threads(self) -> list[Thread]:
        """Newest activity first -- ``updated_at``, not ``created_at``, so a
        thread you just asked a follow-up in rises back to the top."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT t.id, t.title, t.created_at, t.updated_at,
                       (SELECT COUNT(*) FROM turns WHERE turns.thread_id = t.id) AS turn_count
                FROM threads t
                ORDER BY t.updated_at DESC
                """
            ).fetchall()
        return [
            Thread(id=r["id"], title=r["title"], created_at=r["created_at"],
                   updated_at=r["updated_at"], turn_count=r["turn_count"])
            for r in rows
        ]

    def get_thread(self, thread_id: str) -> Thread | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT t.id, t.title, t.created_at, t.updated_at,
                       (SELECT COUNT(*) FROM turns WHERE turns.thread_id = t.id) AS turn_count
                FROM threads t WHERE t.id = ?
                """,
                (thread_id,),
            ).fetchone()
        if row is None:
            return None
        return Thread(id=row["id"], title=row["title"], created_at=row["created_at"],
                      updated_at=row["updated_at"], turn_count=row["turn_count"])

    # --------------------------------------------------------------- turns

    def add_turn(self, thread_id: str, question: str, run_id: str) -> tuple[str, int]:
        """Record a question as RUNNING and return ``(turn_id, seq)``.

        Called before the agent run is awaited, so the UI can subscribe to
        live progress immediately. ``seq`` is assigned inside the same
        transaction that inserts the row, so two questions racing in the
        same thread cannot collide on it (the UNIQUE constraint would
        reject the loser rather than silently reorder the conversation).
        """
        turn_id = uuid.uuid4().hex
        now = _now()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(MAX(seq), 0) + 1 AS next FROM turns WHERE thread_id = ?",
                (thread_id,),
            ).fetchone()
            seq = int(row["next"])
            conn.execute(
                """
                INSERT INTO turns (id, thread_id, seq, question, answer, run_id, status, error, created_at)
                VALUES (?, ?, ?, ?, NULL, ?, ?, NULL, ?)
                """,
                (turn_id, thread_id, seq, question, run_id, STATUS_RUNNING, now),
            )
            conn.execute("UPDATE threads SET updated_at = ? WHERE id = ?", (now, thread_id))
        return turn_id, seq

    def complete_turn(self, turn_id: str, *, answer: str, sources: list[Source]) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE turns SET answer = ?, status = ?, error = NULL WHERE id = ?",
                (answer, STATUS_COMPLETED, turn_id),
            )
            conn.executemany(
                "INSERT INTO sources (turn_id, url, title, snippet) VALUES (?, ?, ?, ?)",
                [(turn_id, s.url, s.title, s.snippet) for s in sources],
            )
            self._touch_thread_of(conn, turn_id)

    def fail_turn(self, turn_id: str, error: str) -> None:
        """A failed run is recorded as failed, with its reason. It is never
        left RUNNING forever and never silently presented as an empty
        answer -- a person needs to be able to tell "this broke" from
        "this found nothing"."""
        with self._connect() as conn:
            conn.execute(
                "UPDATE turns SET status = ?, error = ? WHERE id = ?",
                (STATUS_FAILED, error, turn_id),
            )
            self._touch_thread_of(conn, turn_id)

    @staticmethod
    def _touch_thread_of(conn: sqlite3.Connection, turn_id: str) -> None:
        conn.execute(
            "UPDATE threads SET updated_at = ? WHERE id = (SELECT thread_id FROM turns WHERE id = ?)",
            (_now(), turn_id),
        )

    def get_turns(self, thread_id: str) -> list[Turn]:
        with self._connect() as conn:
            turn_rows = conn.execute(
                "SELECT * FROM turns WHERE thread_id = ? ORDER BY seq ASC", (thread_id,)
            ).fetchall()
            source_rows = conn.execute(
                """
                SELECT s.* FROM sources s
                JOIN turns t ON t.id = s.turn_id
                WHERE t.thread_id = ?
                ORDER BY s.id ASC
                """,
                (thread_id,),
            ).fetchall()

        by_turn: dict[str, list[Source]] = {}
        for row in source_rows:
            by_turn.setdefault(row["turn_id"], []).append(
                Source(url=row["url"], title=row["title"], snippet=row["snippet"])
            )
        return [
            Turn(id=r["id"], thread_id=r["thread_id"], seq=r["seq"], question=r["question"],
                 answer=r["answer"], run_id=r["run_id"], status=r["status"], error=r["error"],
                 created_at=r["created_at"], sources=by_turn.get(r["id"], []))
            for r in turn_rows
        ]

    def get_turn(self, turn_id: str) -> Turn | None:
        with self._connect() as conn:
            row = conn.execute("SELECT thread_id FROM turns WHERE id = ?", (turn_id,)).fetchone()
        if row is None:
            return None
        return next((t for t in self.get_turns(row["thread_id"]) if t.id == turn_id), None)
