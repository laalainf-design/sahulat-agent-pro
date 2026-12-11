# db.py - the memory of the agent (SQLite file: sahulat.db)
import os, sqlite3, json
from datetime import datetime
from pathlib import Path

# In Docker we point SAHULAT_DB to a mounted folder so the data survives restarts
DB_PATH = Path(os.getenv("SAHULAT_DB", Path(__file__).parent / "sahulat.db"))


SCHEMA = """
CREATE TABLE IF NOT EXISTS messages(
    id INTEGER PRIMARY KEY AUTOINCREMENT, session TEXT, role TEXT, text TEXT, time TEXT);
CREATE TABLE IF NOT EXISTS tool_calls(
    id INTEGER PRIMARY KEY AUTOINCREMENT, session TEXT, tool TEXT, args TEXT, result TEXT, ok INTEGER, time TEXT);
CREATE TABLE IF NOT EXISTS bookings(
    id INTEGER PRIMARY KEY AUTOINCREMENT, session TEXT, customer_name TEXT, provider_id TEXT, slot TEXT, status TEXT, time TEXT);
CREATE TABLE IF NOT EXISTS tickets(
    id INTEGER PRIMARY KEY AUTOINCREMENT, session TEXT, booking_id TEXT, issue TEXT, priority TEXT, status TEXT, time TEXT);
"""


def _add_column_if_missing(con, table, column):
    """Old databases do not have the session column yet: add it without deleting any data."""
    cols = [r[1] for r in con.execute(f"PRAGMA table_info({table})")]
    if column not in cols:
        con.execute(f"ALTER TABLE {table} ADD COLUMN {column} TEXT")


def connect():
    """Open the database. Tables are created if missing, and old tables get the session column."""
    con = sqlite3.connect(DB_PATH)
    con.executescript(SCHEMA)
    _add_column_if_missing(con, "bookings", "session")
    _add_column_if_missing(con, "tickets", "session")
    return con


def init_db():
    """Make sure the database file and its 4 tables exist."""
    connect().close()


def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def save_message(session, role, text):
    with connect() as con:
        con.execute("INSERT INTO messages(session, role, text, time) VALUES (?,?,?,?)",
                    (session, role, text, now()))


def save_tool_call(session, tool, args, result):
    with connect() as con:
        con.execute("INSERT INTO tool_calls(session, tool, args, result, ok, time) VALUES (?,?,?,?,?,?)",
                    (session, tool, json.dumps(args), json.dumps(result), int(bool(result.get("ok"))), now()))