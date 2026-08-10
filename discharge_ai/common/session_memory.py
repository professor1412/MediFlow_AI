"""
discharge_ai/common/session_memory.py
=====================================

The question log of the Clinical RAG Q&A Agent.

Agno already persists its own runs in SQLite (SqliteDb, spec 2.6), but what it
stores is the full generation prompt - retrieved context and all - so it cannot
answer a question about the conversation itself. This module keeps the bare
questions of one A2A conversation (the `context_id` of the task) beside it, so
the assistant can answer "what did I ask before?" from its own memory instead
of going to the vector store for it.

One row per question:

    session_id | asked_at | question | patient_id

Run:
    python -m discharge_ai.common.session_memory
"""

import re
import sqlite3
from datetime import datetime

from discharge_ai.common.config import SESSIONS_DIR

MEMORY_DB_FILE = SESSIONS_DIR / "rag_question_log.db"

# A question about the conversation, not about the patient records. These are
# answered from the log above, so the retrieval step is skipped entirely.
HISTORY_QUESTION = re.compile(
    r"(previous|last|earlier|before|first)\s+(question|query|prompt)s?"
    r"|(question|query|prompt)s?\s+(i|we)\s+(asked|typed|made)"
    r"|what\s+(did|have)\s+(i|we)\s+ask"
    r"|(list|show|give)\s+(me\s+)?(all\s+|my\s+|the\s+)*(question|query|prompt)s?"
    r"|my\s+(question|query|prompt)s?"
    r"|(conversation|chat|session)\s+(history|log)",
    re.IGNORECASE,
)


def _connect() -> sqlite3.Connection:
    SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(MEMORY_DB_FILE, timeout=10)
    connection.execute(
        """CREATE TABLE IF NOT EXISTS rag_question_log (
               id         INTEGER PRIMARY KEY AUTOINCREMENT,
               session_id TEXT NOT NULL,
               asked_at   TEXT NOT NULL,
               question   TEXT NOT NULL,
               patient_id TEXT
           )"""
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS rag_question_log_session "
        "ON rag_question_log (session_id, id)"
    )
    return connection


def is_history_question(question: str) -> bool:
    """True when the question is about the conversation, not about a patient."""
    return bool(HISTORY_QUESTION.search(question or ""))


def remember_question(session_id: str, question: str, patient_id: str = "") -> None:
    """Appends one question to the log of a session."""
    if not (session_id and (question or "").strip()):
        return
    with _connect() as connection:
        connection.execute(
            "INSERT INTO rag_question_log (session_id, asked_at, question, patient_id) "
            "VALUES (?, ?, ?, ?)",
            (session_id, datetime.now().isoformat(timespec="seconds"),
             question.strip(), patient_id or ""),
        )


def previous_questions(session_id: str, limit: int = 25) -> list[dict]:
    """The questions of one session, oldest first."""
    if not session_id:
        return []
    with _connect() as connection:
        rows = connection.execute(
            "SELECT question, asked_at, patient_id FROM rag_question_log "
            "WHERE session_id = ? ORDER BY id DESC LIMIT ?",
            (session_id, limit),
        ).fetchall()
    return [{"question": row[0], "asked_at": row[1], "patient_id": row[2]}
            for row in reversed(rows)]


def clear_session(session_id: str) -> int:
    """Forgets one conversation; returns how many questions were dropped."""
    with _connect() as connection:
        cursor = connection.execute(
            "DELETE FROM rag_question_log WHERE session_id = ?", (session_id,)
        )
        return cursor.rowcount


def history_answer(session_id: str) -> str:
    """
    The answer to a question about the conversation: the questions asked so
    far, newest last, exactly as they were typed.
    """
    asked = previous_questions(session_id)
    if not asked:
        return ("This is the first question of this session - there is nothing "
                "earlier to show.")

    lines = [f"{index}. “{entry['question']}”  _({entry['asked_at'].replace('T', ' ')})_"
             for index, entry in enumerate(asked, start=1)]
    latest = asked[-1]["question"]
    return (f"Your previous question was “{latest}”.\n\n"
            f"Everything you asked in this session, oldest first:\n\n"
            + "\n".join(lines))


if __name__ == "__main__":
    from rich import print as cprint

    cprint("[cyan1]Question log:[/cyan1]", str(MEMORY_DB_FILE))
    with _connect() as db:
        sessions = db.execute(
            "SELECT session_id, COUNT(*) FROM rag_question_log GROUP BY session_id"
        ).fetchall()
    for session_id, count in sessions:
        cprint(f"[green_yellow]{session_id}[/green_yellow]: {count} question(s)")
        for entry in previous_questions(session_id):
            cprint(f"   • {entry['asked_at']}  {entry['question']}")
