"""SQLite query log: every question, its retrieval score, whether it was answered, and feedback."""
import sqlite3
from datetime import datetime, timezone

import pandas as pd

from config import QUERY_LOG

SCHEMA = """CREATE TABLE IF NOT EXISTS queries (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts TEXT, question TEXT, answer TEXT, top_score REAL, answered INTEGER,
  n_sources INTEGER, source_urls TEXT, latency_s REAL,
  input_tokens INTEGER, output_tokens INTEGER, feedback INTEGER, origin TEXT DEFAULT 'user')"""


def _conn():
    QUERY_LOG.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(QUERY_LOG)
    c.execute(SCHEMA)
    return c


def log(ans, origin: str = "user", ts: str | None = None) -> int:
    """origin is 'user' for real chats, 'simulated' for demo traffic from simulate_queries.py."""
    with _conn() as c:
        cur = c.execute(
            "INSERT INTO queries (ts,question,answer,top_score,answered,n_sources,source_urls,latency_s,"
            "input_tokens,output_tokens,origin) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (ts or datetime.now(timezone.utc).isoformat(), ans.question, ans.text, ans.top_score, int(ans.answered),
             len(ans.sources), "\n".join(h.url for h in ans.sources), ans.latency_s,
             ans.usage.get("input_tokens"), ans.usage.get("output_tokens"), origin))
        return cur.lastrowid


def set_feedback(qid: int, value: int):
    with _conn() as c:
        c.execute("UPDATE queries SET feedback=? WHERE id=?", (value, qid))


def load() -> pd.DataFrame:
    with _conn() as c:
        df = pd.read_sql("SELECT * FROM queries", c)
    if not df.empty:
        df["ts"] = pd.to_datetime(df["ts"], format="ISO8601")
    return df
