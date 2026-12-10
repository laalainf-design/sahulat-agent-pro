# db.py - the memory of the agent (SQLite file: sahulat.db)
import sqlite3, json
from datetime import datetime
from pathlib import Path

DB_PATH = Path(__file__).parent / "sahulat.db"


SCHEMA = """
CREATE TABLE IF NOT EXISTS messages(
    id INTEGER PRIMARY KEY AUTOINCREMENT, session TEXT, role TEXT, text TEXT, time TEXT);
CREATE TABLE IF NOT EXISTS tool_calls(
    id INTEGER PRIMARY KEY AUTOINCREMENT, session TEXT, tool TEXT, args TEXT, result TEXT, ok INTEGER, time TEXT);
CREATE TABLE IF NOT EXISTS bookings(
    id INTEGER PRIMARY KEY AUTOINCREMENT, customer_name TEXT, provider_id TEXT, slot TEXT, status TEXT, time TEXT);
CREATE TABLE IF NOT EXISTS tickets(
    id INTEGER PRIMARY KEY AUTOINCREMENT, booking_id TEXT, issue TEXT, priority TEXT, status TEXT, time TEXT);
"""


def connect():
    """Open the database. The tables are created if they are missing (even if sahulat.db was deleted)."""
    con = sqlite3.connect(DB_PATH)
    con.executescript(SCHEMA)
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