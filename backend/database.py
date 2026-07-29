"""
database.py

Sets up a SQLite database that stores every prediction the system makes,
so users can see their prediction history. SQLite is used instead of a
heavier database (Postgres, MySQL) because it needs zero setup - it is
just a single file on disk (saved_models/../history.db) - which fits a
project of this size perfectly.

When it runs: init_db() runs once at app.py startup. save_prediction()
and get_history() run on every POST /predict and GET /history request
respectively (Phase 7).

Which files call this: app.py.
"""

import os
import sqlite3
from datetime import datetime

# Relative to this file's location, not the caller's working directory -
# see predict.py for why (import path can vary: app.py, a notebook
# script, direct execution).
DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "history.db")


def get_connection():
    """
    Open a new connection to the SQLite database file.

    Output: sqlite3.Connection

    Working: SQLite connections are cheap and not thread-shared safely
    by default, so we open a fresh connection per operation rather than
    holding one global connection open for the whole app's lifetime -
    this avoids "database is locked" errors when FastAPI handles
    multiple requests concurrently.
    """
    return sqlite3.connect(DB_PATH)


def init_db():
    """
    Create the predictions table if it does not already exist.

    Working: CREATE TABLE IF NOT EXISTS is idempotent - calling init_db()
    every time the app starts is safe and never wipes existing data.

    Schema:
        id         INTEGER PRIMARY KEY - unique row id, auto-incremented
        subject    TEXT - the email subject the user submitted
        email      TEXT - the email body the user submitted
        prediction TEXT - "ham" | "spam" | "phishing"
        confidence REAL - probability of the predicted class, 0-1
        timestamp  TEXT - ISO-8601 datetime string of when the prediction was made
    """
    conn = get_connection()
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            subject TEXT,
            email TEXT,
            prediction TEXT NOT NULL,
            confidence REAL NOT NULL,
            timestamp TEXT NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()


def save_prediction(subject: str, email: str, prediction: str, confidence: float) -> int:
    """
    Insert one prediction record.

    Inputs:
        subject: the submitted subject line.
        email: the submitted email body.
        prediction: the predicted class label.
        confidence: probability of that class, 0-1.

    Output: the new row's id (int).

    Working: a parameterized query (the "?" placeholders) is used
    instead of an f-string/format-built SQL statement. If we built the
    query as "INSERT INTO predictions VALUES ('" + email + "', ...)"
    a user could paste an email body containing SQL syntax (a classic
    SQL injection) and corrupt or read the database. Parameterized
    queries send the values separately from the SQL command, so they
    are always treated as plain data, never as executable SQL.
    """
    conn = get_connection()
    cursor = conn.execute(
        """
        INSERT INTO predictions (subject, email, prediction, confidence, timestamp)
        VALUES (?, ?, ?, ?, ?)
        """,
        (subject, email, prediction, confidence, datetime.now().isoformat()),
    )
    conn.commit()
    new_id = cursor.lastrowid
    conn.close()
    return new_id


def get_history(limit: int = 50) -> list[dict]:
    """
    Fetch the most recent predictions, newest first.

    Inputs:
        limit: maximum number of rows to return (default 50, so the
               history table in the UI doesn't try to render the entire
               table at once).

    Output: list of dicts, one per row, newest first.

    Time Complexity: O(log n + limit) with the default rowid ordering
    SQLite maintains - ORDER BY id DESC on an indexed primary key plus
    LIMIT avoids scanning the whole table.
    """
    conn = get_connection()
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT * FROM predictions ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()
    conn.close()
    return [dict(row) for row in rows]


if __name__ == "__main__":
    init_db()
    print("Database initialized at", DB_PATH)
