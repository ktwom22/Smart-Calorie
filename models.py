from __future__ import annotations

import json
import os
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

DB_PATH = Path(os.getenv("SWAPBUDGET_DB_PATH", "swapbudget.db"))


@dataclass
class UserProfile:
    user_id: int
    age: int = 39
    height_in: float = 67.0
    weight_lb: float = 190.0
    sex: str = "male"
    activity_multiplier: float = 1.2
    goal_pace_lb_week: float = 0.75
    daily_steps_band: str = "desk_under_4k"
    eating_rhythm: str = "3_meals_snacks"
    budget_style: str = "weekly_smoothed"
    dislikes: list[str] = field(default_factory=list)
    guardrail_notes: str = ""
    onboarding_complete: bool = False


@dataclass
class LoggedEntry:
    entry_id: str
    mode: str
    meal_slot: str
    name: str
    calories: int
    protein_g: float
    venue_name: str = ""
    micro_swap: str = ""
    swap_options_json: str = "[]"
    saved_calories_next_time: int = 0
    locked_at_log: bool = True
    logged_at: str = ""


@dataclass
class WeightLog:
    log_id: str
    weight_lb: float
    logged_at: str


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                user_id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS profiles (
                user_id INTEGER PRIMARY KEY,
                age INTEGER NOT NULL DEFAULT 39,
                height_in REAL NOT NULL DEFAULT 67.0,
                weight_lb REAL NOT NULL DEFAULT 190.0,
                sex TEXT NOT NULL DEFAULT 'male',
                activity_multiplier REAL NOT NULL DEFAULT 1.2,
                goal_pace_lb_week REAL NOT NULL DEFAULT 0.75,
                daily_steps_band TEXT NOT NULL DEFAULT 'desk_under_4k',
                eating_rhythm TEXT NOT NULL DEFAULT '3_meals_snacks',
                budget_style TEXT NOT NULL DEFAULT 'weekly_smoothed',
                dislikes_json TEXT NOT NULL DEFAULT '[]',
                guardrail_notes TEXT NOT NULL DEFAULT '',
                onboarding_complete INTEGER NOT NULL DEFAULT 0
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS entries (
                entry_id TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                mode TEXT NOT NULL,
                meal_slot TEXT NOT NULL DEFAULT 'Dinner',
                venue_name TEXT NOT NULL DEFAULT '',
                name TEXT NOT NULL,
                calories INTEGER NOT NULL,
                protein_g REAL NOT NULL DEFAULT 0.0,
                micro_swap TEXT NOT NULL DEFAULT '',
                swap_options_json TEXT NOT NULL DEFAULT '[]',
                saved_calories_next_time INTEGER NOT NULL DEFAULT 0,
                locked_at_log INTEGER NOT NULL DEFAULT 1,
                logged_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS water_logs (
                log_id TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                oz INTEGER NOT NULL,
                logged_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS weight_logs (
                log_id TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                weight_lb REAL NOT NULL,
                logged_at TEXT NOT NULL
            )
            """
        )


def create_user(email: str, password_hash: str) -> int:
    now = datetime.utcnow().isoformat(timespec="seconds")
    with _connect() as conn:
        cur = conn.execute(
            "INSERT INTO users (email, password_hash, created_at) VALUES (?, ?, ?)",
            (email.strip().lower(), password_hash, now),
        )
        user_id = int(cur.lastrowid)
        conn.execute("INSERT OR IGNORE INTO profiles (user_id) VALUES (?)", (user_id,))
    return user_id


def get_user_by_email(email: str) -> dict[str, Any] | None:
    with _connect() as conn:
        row = conn.execute(
            "SELECT user_id, email, password_hash FROM users WHERE email = ?",
            (email.strip().lower(),),
        ).fetchone()
    return dict(row) if row else None


@dataclass
class AuthUser:
    user_id: int
    email: str
    is_authenticated: bool = True
    is_active: bool = True
    is_anonymous: bool = False

    def get_id(self) -> str:
        return str(self.user_id)


def get_user_by_id(user_id: int) -> AuthUser | None:
    with _connect() as conn:
        row = conn.execute(
            "SELECT user_id, email FROM users WHERE user_id = ?",
            (user_id,),
        ).fetchone()
    return AuthUser(user_id=int(row["user_id"]), email=row["email"]) if row else None


def load_profile(user_id: int) -> UserProfile:
    with _connect() as conn:
        row = conn.execute("SELECT * FROM profiles WHERE user_id = ?", (user_id,)).fetchone()
    if not row:
        return UserProfile(user_id=user_id)
    try:
        dislikes = json.loads(row["dislikes_json"] or "[]")
    except Exception:
        dislikes = []
    return UserProfile(
        user_id=user_id,
        age=int(row["age"]),
        height_in=float(row["height_in"]),
        weight_lb=float(row["weight_lb"]),
        sex=row["sex"],
        activity_multiplier=float(row["activity_multiplier"]),
        goal_pace_lb_week=float(row["goal_pace_lb_week"]),
        daily_steps_band=row["daily_steps_band"],
        eating_rhythm=row["eating_rhythm"],
        budget_style=row["budget_style"],
        dislikes=dislikes if isinstance(dislikes, list) else [],
        guardrail_notes=row["guardrail_notes"] or "",
        onboarding_complete=bool(row["onboarding_complete"]),
    )


def save_profile(user_id: int, profile: UserProfile) -> None:
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO profiles (
                user_id, age, height_in, weight_lb, sex, activity_multiplier,
                goal_pace_lb_week, daily_steps_band, eating_rhythm, budget_style,
                dislikes_json, guardrail_notes, onboarding_complete
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                age = excluded.age,
                height_in = excluded.height_in,
                weight_lb = excluded.weight_lb,
                sex = excluded.sex,
                activity_multiplier = excluded.activity_multiplier,
                goal_pace_lb_week = excluded.goal_pace_lb_week,
                daily_steps_band = excluded.daily_steps_band,
                eating_rhythm = excluded.eating_rhythm,
                budget_style = excluded.budget_style,
                dislikes_json = excluded.dislikes_json,
                guardrail_notes = excluded.guardrail_notes,
                onboarding_complete = excluded.onboarding_complete
            """,
            (
                user_id,
                profile.age,
                profile.height_in,
                profile.weight_lb,
                profile.sex,
                profile.activity_multiplier,
                profile.goal_pace_lb_week,
                profile.daily_steps_band,
                profile.eating_rhythm,
                profile.budget_style,
                json.dumps(profile.dislikes),
                profile.guardrail_notes,
                1 if profile.onboarding_complete else 0,
            ),
        )


def _row_to_entry(r: sqlite3.Row) -> LoggedEntry:
    return LoggedEntry(
        entry_id=r["entry_id"],
        mode=r["mode"],
        meal_slot=r["meal_slot"],
        venue_name=r["venue_name"],
        name=r["name"],
        calories=int(r["calories"]),
        protein_g=float(r["protein_g"]),
        micro_swap=r["micro_swap"],
        swap_options_json=r["swap_options_json"],
        saved_calories_next_time=int(r["saved_calories_next_time"]),
        locked_at_log=bool(r["locked_at_log"]),
        logged_at=r["logged_at"],
    )


def add_meal_entry(user_id: int, entry: LoggedEntry) -> None:
    logged_at = entry.logged_at or datetime.utcnow().isoformat(timespec="seconds")
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO entries (
                entry_id, user_id, mode, meal_slot, venue_name, name,
                calories, protein_g, micro_swap, swap_options_json,
                saved_calories_next_time, locked_at_log, logged_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                entry.entry_id,
                user_id,
                entry.mode,
                entry.meal_slot,
                entry.venue_name,
                entry.name,
                entry.calories,
                entry.protein_g,
                entry.micro_swap,
                entry.swap_options_json,
                entry.saved_calories_next_time,
                1 if entry.locked_at_log else 0,
                logged_at,
            ),
        )


def list_today_entries(user_id: int, day_prefix: str) -> list[LoggedEntry]:
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT * FROM entries
            WHERE user_id = ? AND logged_at LIKE ?
            ORDER BY logged_at ASC
            """,
            (user_id, f"{day_prefix}%"),
        ).fetchall()
    return [_row_to_entry(r) for r in rows]


def list_entries_since(user_id: int, start_iso: str) -> list[LoggedEntry]:
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT * FROM entries
            WHERE user_id = ? AND logged_at >= ?
            ORDER BY logged_at ASC
            """,
            (user_id, start_iso),
        ).fetchall()
    return [_row_to_entry(r) for r in rows]


def add_water_log(user_id: int, oz: int) -> None:
    with _connect() as conn:
        conn.execute(
            "INSERT INTO water_logs (log_id, user_id, oz, logged_at) VALUES (?, ?, ?, ?)",
            (str(uuid4()), user_id, int(oz), datetime.utcnow().isoformat(timespec="seconds")),
        )


def get_today_water_oz(user_id: int, day_prefix: str) -> int:
    with _connect() as conn:
        row = conn.execute(
            "SELECT COALESCE(SUM(oz), 0) AS total FROM water_logs WHERE user_id = ? AND logged_at LIKE ?",
            (user_id, f"{day_prefix}%"),
        ).fetchone()
    return int(row["total"]) if row else 0


def undo_last_water_log(user_id: int, day_prefix: str) -> None:
    with _connect() as conn:
        row = conn.execute(
            "SELECT log_id FROM water_logs WHERE user_id = ? AND logged_at LIKE ? ORDER BY logged_at DESC LIMIT 1",
            (user_id, f"{day_prefix}%"),
        ).fetchone()
        if row:
            conn.execute("DELETE FROM water_logs WHERE log_id = ?", (row["log_id"],))


def add_weight_log(user_id: int, weight_lb: float) -> WeightLog:
    entry = WeightLog(
        log_id=str(uuid4()),
        weight_lb=round(float(weight_lb), 1),
        logged_at=datetime.utcnow().isoformat(timespec="seconds"),
    )
    with _connect() as conn:
        conn.execute(
            "INSERT INTO weight_logs (log_id, user_id, weight_lb, logged_at) VALUES (?, ?, ?, ?)",
            (entry.log_id, user_id, entry.weight_lb, entry.logged_at),
        )
    return entry


def list_weight_logs_since(user_id: int, start_iso: str) -> list[WeightLog]:
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT log_id, weight_lb, logged_at
            FROM weight_logs
            WHERE user_id = ? AND logged_at >= ?
            ORDER BY logged_at ASC
            """,
            (user_id, start_iso),
        ).fetchall()
    return [
        WeightLog(
            log_id=r["log_id"],
            weight_lb=float(r["weight_lb"]),
            logged_at=r["logged_at"],
        )
        for r in rows
    ]


def compute_smoothed_weight_series(logs: list[WeightLog], window: int = 7) -> list[dict[str, Any]]:
    series: list[dict[str, Any]] = []
    vals: list[float] = []
    for item in logs:
        vals.append(item.weight_lb)
        chunk = vals[-window:]
        smooth = round(sum(chunk) / len(chunk), 1)
        series.append({
            "date": item.logged_at[:10],
            "raw": item.weight_lb,
            "smooth": smooth,
        })
    return series