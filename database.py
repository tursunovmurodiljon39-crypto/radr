"""SQLite helpers."""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
DB_PATH = DATA_DIR / "plates.db"

COLUMNS = ["id", "plate", "region", "datetime", "location", "speed", "speed_limit",
           "violation", "confidence", "image_path"]


@contextmanager
def _conn():
    DATA_DIR.mkdir(exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    try:
        yield con
        con.commit()
    finally:
        con.close()


def init_db() -> None:
    with _conn() as con:
        con.execute("""CREATE TABLE IF NOT EXISTS records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            plate TEXT NOT NULL,
            region TEXT,
            datetime TEXT NOT NULL,
            location TEXT,
            speed REAL,
            speed_limit REAL,
            violation INTEGER DEFAULT 0,
            confidence REAL,
            image_path TEXT)""")


def insert(plate: str, region: str, dt: str, location: str = "", speed: float | None = None,
           speed_limit: float | None = None, confidence: float = 0.0, image_path: str = "") -> int:
    violation = int(speed is not None and speed_limit is not None and speed > speed_limit)
    with _conn() as con:
        cur = con.execute(
            "INSERT INTO records (plate, region, datetime, location, speed, speed_limit,"
            " violation, confidence, image_path) VALUES (?,?,?,?,?,?,?,?,?)",
            (plate, region, dt, location, speed, speed_limit, violation, confidence, image_path))
        return int(cur.lastrowid)


def insert_many(df: pd.DataFrame) -> None:
    with _conn() as con:
        df[[c for c in COLUMNS if c != "id"]].to_sql("records", con, if_exists="append", index=False)


def fetch(plate: str = "", date_from: str | None = None, date_to: str | None = None,
          violations_only: bool = False) -> pd.DataFrame:
    q, p = "SELECT * FROM records WHERE 1=1", []
    if plate:
        q += " AND plate LIKE ?"; p.append(f"%{plate.strip().upper()}%")
    if date_from:
        q += " AND datetime >= ?"; p.append(date_from + " 00:00:00")
    if date_to:
        q += " AND datetime <= ?"; p.append(date_to + " 23:59:59")
    if violations_only:
        q += " AND violation = 1"
    q += " ORDER BY datetime DESC"
    with _conn() as con:
        df = pd.read_sql_query(q, con, params=p)
    return df


def delete(record_id: int) -> None:
    with _conn() as con:
        con.execute("DELETE FROM records WHERE id = ?", (record_id,))


def clear_all() -> None:
    with _conn() as con:
        con.execute("DELETE FROM records")
