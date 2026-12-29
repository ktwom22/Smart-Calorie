from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import List, Literal, Optional

from flask_login import UserMixin

DB_PATH = Path(__file__).resolve().parent / "calorie_swap.db"
InputMode = Literal["restaurant", "plate", "recipe", "snack"]


@dataclass
class UserProfile:
    age: int = 39
    height_in: float = 67.0
    weight_lb: float = 190.0
    sex: Literal["male", "female"] = "male"
    activity_multiplier: float = 1.2
    goal_pace_lb_week: float = 0.75
    daily_steps_band: str = "desk_under_4k"
    eating_rhythm: str = "3_meals_snacks"
    budget_style: str = "weekly_smoothed"
    dislikes: List[str] = field(default_factory=list)
    guardrail_notes: str = ""
    onboarding_complete: bool = False

    @property
    def goal_pace_lb_per_week(self) -> float:
        return self.goal_pace_lb_week

    @goal_pace_lb_per_week.setter
    def goal_pace_lb_per_week(self, value: float) -> None:
        self.goal_pace_lb_week = value

    @property
    def dislikes_csv(self) -> str:
        return ", ".join(self.dislikes)


@dataclass
class LoggedEntry:
    entry_id: str
    mode: InputMode
    name: str
    calories: int
    protein_g: float = 0.0
    locked_at_log: bool = True
    micro_swap: str = ""
    swap_options_json: str = "[]"
    saved_calories_next_time: int = 0
    venue_name: str = ""
    meal_slot: str = "Dinner"
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat(timespec="seconds"))


class AuthUser(UserMixin):
    def __init__(self, user_id: int, email: str, password_hash: str) -> None:
        self.id = str(user_id)
        self.user_id = user_id
        self.email = email
        self.password_hash = password_hash


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def _ensure_column(conn: sqlite3.Connection, table: str, column: str, definition: str) -> None:
    cols = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}
    if column not in cols:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")


def init_db() -> None:
    with get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS profiles (
                user_id INTEGER PRIMARY KEY,
                age INTEGER DEFAULT 39,
                height_in REAL DEFAULT 67.0,
                weight_lb REAL DEFAULT 190.0,
                sex TEXT DEFAULT 'male',
                activity_multiplier REAL DEFAULT 1.2,
                goal_pace_lb_week REAL DEFAULT 0.75,
                daily_steps_band TEXT DEFAULT 'desk_under_4k',
                eating_rhythm TEXT DEFAULT '3_meals_snacks',
                budget_style TEXT DEFAULT 'weekly_smoothed',
                dislikes_csv TEXT DEFAULT '',
                guardrail_notes TEXT DEFAULT '',
                onboarding_complete INTEGER DEFAULT 0,
                FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS meal_entries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                mode TEXT NOT NULL,
                meal_slot TEXT DEFAULT 'Dinner',
                venue_name TEXT DEFAULT '',
                title TEXT NOT NULL,
                calories INTEGER NOT NULL,
                protein_g REAL DEFAULT 0.0,
                micro_swap TEXT DEFAULT '',
                swap_options_json TEXT DEFAULT '[]',
                saved_next_time INTEGER DEFAULT 0,
                locked_at_log INTEGER DEFAULT 1,
                created_at TEXT NOT NULL,
                FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS water_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                oz INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
            );
            """
        )
        _ensure_column(conn, "meal_entries", "meal_slot", "TEXT DEFAULT 'Dinner'")
        _ensure_column(conn, "meal_entries", "swap_options_json", "TEXT DEFAULT '[]'")


def get_user_by_id(user_id: int) -> Optional[AuthUser]:
    with get_conn() as conn:
        row = conn.execute("SELECT id, email, password_hash FROM users WHERE id = ?", (user_id,)).fetchone()
    return AuthUser(row["id"], row["email"], row["password_hash"]) if row else None


def get_user_by_email(email: str) -> Optional[AuthUser]:
    with get_conn() as conn:
        row = conn.execute("SELECT id, email, password_hash FROM users WHERE email = ?", (email,)).fetchone()
    return AuthUser(row["id"], row["email"], row["password_hash"]) if row else None


def create_user(email: str, password_hash: str) -> AuthUser:
    now = datetime.utcnow().isoformat(timespec="seconds")
    with get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO users (email, password_hash, created_at) VALUES (?, ?, ?)",
            (email, password_hash, now),
        )
        user_id = cur.lastrowid
        conn.execute("INSERT INTO profiles (user_id) VALUES (?)", (user_id,))
    return AuthUser(user_id, email, password_hash)


def load_profile(user_id: int) -> UserProfile:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM profiles WHERE user_id = ?", (user_id,)).fetchone()
    if not row:
        return UserProfile()
    dislikes = [x.strip() for x in (row["dislikes_csv"] or "").split(",") if x.strip()]
    return UserProfile(
        age=row["age"],
        height_in=row["height_in"],
        weight_lb=row["weight_lb"],
        sex=row["sex"],
        activity_multiplier=row["activity_multiplier"],
        goal_pace_lb_week=row["goal_pace_lb_week"],
        daily_steps_band=row["daily_steps_band"],
        eating_rhythm=row["eating_rhythm"],
        budget_style=row["budget_style"],
        dislikes=dislikes,
        guardrail_notes=row["guardrail_notes"] or "",
        onboarding_complete=bool(row["onboarding_complete"]),
    )


def save_profile(user_id: int, profile: UserProfile) -> None:
    with get_conn() as conn:
        conn.execute(
            """
            UPDATE profiles SET
                age = ?, height_in = ?, weight_lb = ?, sex = ?,
                activity_multiplier = ?, goal_pace_lb_week = ?, daily_steps_band = ?,
                eating_rhythm = ?, budget_style = ?, dislikes_csv = ?,
                guardrail_notes = ?, onboarding_complete = ?
            WHERE user_id = ?
            """,
            (
                profile.age,
                profile.height_in,
                profile.weight_lb,
                profile.sex,
                profile.activity_multiplier,
                profile.goal_pace_lb_week,
                profile.daily_steps_band,
                profile.eating_rhythm,
                profile.budget_style,
                profile.dislikes_csv,
                profile.guardrail_notes,
                int(profile.onboarding_complete),
                user_id,
            ),
        )


def add_meal_entry(user_id: int, entry: LoggedEntry) -> None:
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO meal_entries
                (user_id, mode, meal_slot, venue_name, title, calories, protein_g, micro_swap, swap_options_json, saved_next_time, locked_at_log, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                entry.mode,
                entry.meal_slot or "Dinner",
                entry.venue_name,
                entry.name,
                entry.calories,
                entry.protein_g,
                entry.micro_swap,
                entry.swap_options_json or "[]",
                entry.saved_calories_next_time,
                int(entry.locked_at_log),
                entry.created_at,
            ),
        )


def _row_to_entry(r: sqlite3.Row) -> LoggedEntry:
    keys = set(r.keys())
    return LoggedEntry(
        entry_id=str(r["id"]),
        mode=r["mode"],
        meal_slot=r["meal_slot"] if "meal_slot" in keys and r["meal_slot"] else "Dinner",
        venue_name=r["venue_name"] or "",
        name=r["title"],
        calories=r["calories"],
        protein_g=r["protein_g"] or 0.0,
        micro_swap=r["micro_swap"] or "",
        swap_options_json=r["swap_options_json"] if "swap_options_json" in keys and r["swap_options_json"] else "[]",
        saved_calories_next_time=r["saved_next_time"] or 0,
        locked_at_log=bool(r["locked_at_log"]),
        created_at=r["created_at"],
    )


def list_today_entries(user_id: int, day_prefix: str) -> List[LoggedEntry]:
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT * FROM meal_entries
            WHERE user_id = ? AND created_at LIKE ?
            ORDER BY id DESC
            """,
            (user_id, f"{day_prefix}%"),
        ).fetchall()
    return [_row_to_entry(r) for r in rows]


def list_entries_since(user_id: int, start_iso: str) -> List[LoggedEntry]:
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT * FROM meal_entries
            WHERE user_id = ? AND created_at >= ?
            ORDER BY created_at DESC, id DESC
            """,
            (user_id, start_iso),
        ).fetchall()
    return [_row_to_entry(r) for r in rows]


def add_water_log(user_id: int, oz: int) -> None:
    now = datetime.utcnow().isoformat(timespec="seconds")
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO water_logs (user_id, oz, created_at) VALUES (?, ?, ?)",
            (user_id, oz, now),
        )


def get_today_water_oz(user_id: int, day_prefix: str) -> int:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT COALESCE(SUM(oz), 0) AS total FROM water_logs WHERE user_id = ? AND created_at LIKE ?",
            (user_id, f"{day_prefix}%"),
        ).fetchone()
    return int(row["total"] or 0) if row else 0


def undo_last_water_log(user_id: int, day_prefix: str) -> None:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT id FROM water_logs WHERE user_id = ? AND created_at LIKE ? ORDER BY id DESC LIMIT 1",
            (user_id, f"{day_prefix}%"),
        ).fetchone()
        if row:
            conn.execute("DELETE FROM water_logs WHERE id = ?", (row["id"],))