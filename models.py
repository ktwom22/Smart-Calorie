from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from flask_login import UserMixin

try:
    import psycopg
    from psycopg.rows import dict_row
except Exception:  # pragma: no cover
    psycopg = None
    dict_row = None


SQLITE_PATH = Path(os.getenv("SQLITE_PATH", "smartcalorie.db"))


@dataclass
class AuthUser(UserMixin):
    user_id: int
    email: str
    password_hash: str = ""

    def get_id(self) -> str:
        return str(self.user_id)


@dataclass
class UserProfile:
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
    mode: str = "plate"
    meal_slot: str = "Dinner"
    venue_name: str = ""
    name: str = ""
    calories: int = 0
    protein_g: float = 0.0
    micro_swap: str = ""
    swap_options_json: str = "[]"
    saved_calories_next_time: int = 0
    locked_at_log: bool = True
    logged_at: str = ""
    created_at: str = ""


@dataclass
class WeightPoint:
    logged_at: str
    weight_lb: float


def _database_url() -> str:
    url = (os.getenv("DATABASE_URL") or "").strip()
    if url.startswith("postgres://"):
        url = "postgresql://" + url[len("postgres://") :]
    return url


def is_postgres() -> bool:
    return bool(_database_url())


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class _DbCursorWrapper:
    def __init__(self, cursor: Any, use_pg: bool) -> None:
        self._cur = cursor
        self._use_pg = use_pg

    def _adapt_sql(self, sql: str) -> str:
        if not self._use_pg:
            return sql
        adapted = sql.replace("?", "%s")
        adapted = adapted.replace("INSERT OR IGNORE INTO", "INSERT INTO")
        return adapted

    def execute(self, sql: str, params: tuple[Any, ...] | list[Any] = ()) -> "_DbCursorWrapper":
        query = self._adapt_sql(sql)
        if self._use_pg and "INSERT INTO " in query and "ON CONFLICT" not in query and "RETURNING" not in query:
            if "INSERT INTO users" in query:
                query = query.rstrip().rstrip(";") + " ON CONFLICT (email) DO NOTHING"
        self._cur.execute(query, params)
        return self

    def fetchone(self) -> dict[str, Any] | None:
        row = self._cur.fetchone()
        if row is None:
            return None
        return dict(row)

    def fetchall(self) -> list[dict[str, Any]]:
        return [dict(r) for r in self._cur.fetchall()]

    @property
    def lastrowid(self) -> int | None:
        return getattr(self._cur, "lastrowid", None)


class _DbConnWrapper:
    def __init__(self, conn: Any, use_pg: bool) -> None:
        self._conn = conn
        self._use_pg = use_pg

    def execute(self, sql: str, params: tuple[Any, ...] | list[Any] = ()) -> _DbCursorWrapper:
        cur = self._conn.cursor()
        wrapper = _DbCursorWrapper(cur, self._use_pg)
        return wrapper.execute(sql, params)

    def commit(self) -> None:
        self._conn.commit()


@contextmanager
def get_db():
    url = _database_url()
    if url:
        if psycopg is None or dict_row is None:
            raise RuntimeError("psycopg is not installed; install psycopg[binary] for PostgreSQL.")
        with psycopg.connect(url, row_factory=dict_row) as pg_conn:
            wrapper = _DbConnWrapper(pg_conn, use_pg=True)
            try:
                yield wrapper
                pg_conn.commit()
            except Exception:
                pg_conn.rollback()
                raise
    else:
        SQLITE_PATH.parent.mkdir(parents=True, exist_ok=True)
        sq_conn = sqlite3.connect(SQLITE_PATH)
        sq_conn.row_factory = sqlite3.Row
        wrapper = _DbConnWrapper(sq_conn, use_pg=False)
        try:
            yield wrapper
            sq_conn.commit()
        except Exception:
            sq_conn.rollback()
            raise
        finally:
            sq_conn.close()


def init_db() -> None:
    if is_postgres():
        with get_db() as db:
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    user_id SERIAL PRIMARY KEY,
                    email TEXT UNIQUE NOT NULL,
                    password_hash TEXT NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
                """
            )
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS user_profiles (
                    user_id INTEGER PRIMARY KEY REFERENCES users(user_id) ON DELETE CASCADE,
                    age INTEGER NOT NULL DEFAULT 39,
                    height_in DOUBLE PRECISION NOT NULL DEFAULT 67,
                    weight_lb DOUBLE PRECISION NOT NULL DEFAULT 190,
                    sex TEXT NOT NULL DEFAULT 'male',
                    activity_multiplier DOUBLE PRECISION NOT NULL DEFAULT 1.2,
                    goal_pace_lb_week DOUBLE PRECISION NOT NULL DEFAULT 0.75,
                    daily_steps_band TEXT NOT NULL DEFAULT 'desk_under_4k',
                    eating_rhythm TEXT NOT NULL DEFAULT '3_meals_snacks',
                    budget_style TEXT NOT NULL DEFAULT 'weekly_smoothed',
                    dislikes_json TEXT NOT NULL DEFAULT '[]',
                    guardrail_notes TEXT NOT NULL DEFAULT '',
                    onboarding_complete BOOLEAN NOT NULL DEFAULT FALSE
                )
                """
            )
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS meal_entries (
                    entry_id TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
                    mode TEXT NOT NULL DEFAULT 'plate',
                    meal_slot TEXT NOT NULL DEFAULT 'Dinner',
                    venue_name TEXT NOT NULL DEFAULT '',
                    name TEXT NOT NULL,
                    calories INTEGER NOT NULL DEFAULT 0,
                    protein_g DOUBLE PRECISION NOT NULL DEFAULT 0,
                    micro_swap TEXT NOT NULL DEFAULT '',
                    swap_options_json TEXT NOT NULL DEFAULT '[]',
                    saved_calories_next_time INTEGER NOT NULL DEFAULT 0,
                    locked_at_log BOOLEAN NOT NULL DEFAULT TRUE,
                    logged_at TEXT NOT NULL
                )
                """
            )
            db.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_meal_entries_user_logged
                ON meal_entries (user_id, logged_at DESC)
                """
            )
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS water_logs (
                    id SERIAL PRIMARY KEY,
                    user_id INTEGER NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
                    oz INTEGER NOT NULL,
                    logged_at TEXT NOT NULL
                )
                """
            )
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS weight_logs (
                    id SERIAL PRIMARY KEY,
                    user_id INTEGER NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
                    weight_lb DOUBLE PRECISION NOT NULL,
                    logged_at TEXT NOT NULL
                )
                """
            )
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS food_search_cache (
                    cache_key TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL,
                    expires_at TIMESTAMPTZ NOT NULL
                )
                """
            )
    else:
        with get_db() as db:
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    user_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    email TEXT UNIQUE NOT NULL,
                    password_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS user_profiles (
                    user_id INTEGER PRIMARY KEY,
                    age INTEGER NOT NULL DEFAULT 39,
                    height_in REAL NOT NULL DEFAULT 67,
                    weight_lb REAL NOT NULL DEFAULT 190,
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
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS meal_entries (
                    entry_id TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL,
                    mode TEXT NOT NULL DEFAULT 'plate',
                    meal_slot TEXT NOT NULL DEFAULT 'Dinner',
                    venue_name TEXT NOT NULL DEFAULT '',
                    name TEXT NOT NULL,
                    calories INTEGER NOT NULL DEFAULT 0,
                    protein_g REAL NOT NULL DEFAULT 0,
                    micro_swap TEXT NOT NULL DEFAULT '',
                    swap_options_json TEXT NOT NULL DEFAULT '[]',
                    saved_calories_next_time INTEGER NOT NULL DEFAULT 0,
                    locked_at_log INTEGER NOT NULL DEFAULT 1,
                    logged_at TEXT NOT NULL
                )
                """
            )
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS water_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    oz INTEGER NOT NULL,
                    logged_at TEXT NOT NULL
                )
                """
            )
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS weight_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    weight_lb REAL NOT NULL,
                    logged_at TEXT NOT NULL
                )
                """
            )
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS food_search_cache (
                    cache_key TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL,
                    expires_at TEXT NOT NULL
                )
                """
            )


def get_user_by_email(email: str) -> dict[str, Any] | None:
    norm = (email or "").strip().lower()
    if not norm:
        return None
    with get_db() as db:
        return db.execute(
            "SELECT user_id, email, password_hash FROM users WHERE LOWER(email) = LOWER(?)",
            (norm,),
        ).fetchone()


def get_user_by_id(user_id: int) -> AuthUser | None:
    with get_db() as db:
        row = db.execute(
            "SELECT user_id, email, password_hash FROM users WHERE user_id = ?",
            (int(user_id),),
        ).fetchone()
    if not row:
        return None
    return AuthUser(
        user_id=int(row["user_id"]),
        email=str(row["email"]),
        password_hash=str(row.get("password_hash") or ""),
    )


def create_user(email: str, password_hash: str) -> int:
    norm = (email or "").strip().lower()
    now_iso = _now_iso()
    with get_db() as db:
        if is_postgres():
            row = db.execute(
                """
                INSERT INTO users (email, password_hash, created_at)
                VALUES (?, ?, ?)
                ON CONFLICT (email) DO NOTHING
                RETURNING user_id
                """,
                (norm, password_hash, now_iso),
            ).fetchone()
            if row:
                user_id = int(row["user_id"])
            else:
                existing = get_user_by_email(norm)
                user_id = int(existing["user_id"]) if existing else 0
        else:
            cur = db.execute(
                "INSERT OR IGNORE INTO users (email, password_hash, created_at) VALUES (?, ?, ?)",
                (norm, password_hash, now_iso),
            )
            user_id = int(cur.lastrowid or 0)
            if not user_id:
                existing = get_user_by_email(norm)
                user_id = int(existing["user_id"]) if existing else 0

        if user_id:
            if is_postgres():
                db.execute(
                    "INSERT INTO user_profiles (user_id) VALUES (?) ON CONFLICT (user_id) DO NOTHING",
                    (user_id,),
                )
            else:
                db.execute(
                    "INSERT OR IGNORE INTO user_profiles (user_id) VALUES (?)",
                    (user_id,),
                )
    return user_id


def load_profile(user_id: int) -> UserProfile:
    with get_db() as db:
        row = db.execute(
            "SELECT * FROM user_profiles WHERE user_id = ?",
            (int(user_id),),
        ).fetchone()
    if not row:
        return UserProfile()
    try:
        dislikes = json.loads(row.get("dislikes_json") or "[]")
        if not isinstance(dislikes, list):
            dislikes = []
    except Exception:
        dislikes = []
    return UserProfile(
        age=int(row.get("age") or 39),
        height_in=float(row.get("height_in") or 67.0),
        weight_lb=float(row.get("weight_lb") or 190.0),
        sex=str(row.get("sex") or "male"),
        activity_multiplier=float(row.get("activity_multiplier") or 1.2),
        goal_pace_lb_week=float(row.get("goal_pace_lb_week") or 0.75),
        daily_steps_band=str(row.get("daily_steps_band") or "desk_under_4k"),
        eating_rhythm=str(row.get("eating_rhythm") or "3_meals_snacks"),
        budget_style=str(row.get("budget_style") or "weekly_smoothed"),
        dislikes=[str(d) for d in dislikes],
        guardrail_notes=str(row.get("guardrail_notes") or ""),
        onboarding_complete=bool(row.get("onboarding_complete")),
    )


def save_profile(user_id: int, profile: UserProfile) -> None:
    dislikes_json = json.dumps(profile.dislikes or [])
    onboarding_val = True if is_postgres() else int(bool(profile.onboarding_complete))
    with get_db() as db:
        if is_postgres():
            db.execute(
                """
                INSERT INTO user_profiles (
                    user_id, age, height_in, weight_lb, sex, activity_multiplier,
                    goal_pace_lb_week, daily_steps_band, eating_rhythm, budget_style,
                    dislikes_json, guardrail_notes, onboarding_complete
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (user_id) DO UPDATE SET
                    age = EXCLUDED.age,
                    height_in = EXCLUDED.height_in,
                    weight_lb = EXCLUDED.weight_lb,
                    sex = EXCLUDED.sex,
                    activity_multiplier = EXCLUDED.activity_multiplier,
                    goal_pace_lb_week = EXCLUDED.goal_pace_lb_week,
                    daily_steps_band = EXCLUDED.daily_steps_band,
                    eating_rhythm = EXCLUDED.eating_rhythm,
                    budget_style = EXCLUDED.budget_style,
                    dislikes_json = EXCLUDED.dislikes_json,
                    guardrail_notes = EXCLUDED.guardrail_notes,
                    onboarding_complete = EXCLUDED.onboarding_complete
                """,
                (
                    int(user_id),
                    int(profile.age),
                    float(profile.height_in),
                    float(profile.weight_lb),
                    str(profile.sex),
                    float(profile.activity_multiplier),
                    float(profile.goal_pace_lb_week),
                    str(profile.daily_steps_band),
                    str(profile.eating_rhythm),
                    str(profile.budget_style),
                    dislikes_json,
                    str(profile.guardrail_notes or ""),
                    onboarding_val,
                ),
            )
        else:
            db.execute(
                """
                INSERT OR REPLACE INTO user_profiles (
                    user_id, age, height_in, weight_lb, sex, activity_multiplier,
                    goal_pace_lb_week, daily_steps_band, eating_rhythm, budget_style,
                    dislikes_json, guardrail_notes, onboarding_complete
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(user_id),
                    int(profile.age),
                    float(profile.height_in),
                    float(profile.weight_lb),
                    str(profile.sex),
                    float(profile.activity_multiplier),
                    float(profile.goal_pace_lb_week),
                    str(profile.daily_steps_band),
                    str(profile.eating_rhythm),
                    str(profile.budget_style),
                    dislikes_json,
                    str(profile.guardrail_notes or ""),
                    int(bool(profile.onboarding_complete)),
                ),
            )


def add_meal_entry(user_id: int, entry: LoggedEntry) -> None:
    logged_at = entry.logged_at or entry.created_at or _now_iso()
    locked_val = True if is_postgres() else int(bool(entry.locked_at_log))
    with get_db() as db:
        db.execute(
            """
            INSERT INTO meal_entries (
                entry_id, user_id, mode, meal_slot, venue_name, name,
                calories, protein_g, micro_swap, swap_options_json,
                saved_calories_next_time, locked_at_log, logged_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                entry.entry_id,
                int(user_id),
                entry.mode,
                entry.meal_slot,
                entry.venue_name,
                entry.name,
                int(entry.calories),
                float(entry.protein_g),
                entry.micro_swap,
                entry.swap_options_json or "[]",
                int(entry.saved_calories_next_time),
                locked_val,
                logged_at,
            ),
        )


def _row_to_entry(row: dict[str, Any]) -> LoggedEntry:
    ts = str(row.get("logged_at") or "")
    return LoggedEntry(
        entry_id=str(row["entry_id"]),
        mode=str(row.get("mode") or "plate"),
        meal_slot=str(row.get("meal_slot") or "Dinner"),
        venue_name=str(row.get("venue_name") or ""),
        name=str(row.get("name") or ""),
        calories=int(row.get("calories") or 0),
        protein_g=float(row.get("protein_g") or 0.0),
        micro_swap=str(row.get("micro_swap") or ""),
        swap_options_json=str(row.get("swap_options_json") or "[]"),
        saved_calories_next_time=int(row.get("saved_calories_next_time") or 0),
        locked_at_log=bool(row.get("locked_at_log", True)),
        logged_at=ts,
        created_at=ts,
    )


def list_today_entries(user_id: int, day_prefix: str) -> list[LoggedEntry]:
    with get_db() as db:
        rows = db.execute(
            """
            SELECT * FROM meal_entries
            WHERE user_id = ? AND logged_at LIKE ?
            ORDER BY logged_at ASC
            """,
            (int(user_id), f"{day_prefix}%"),
        ).fetchall()
    return [_row_to_entry(r) for r in rows]


def list_entries_since(user_id: int, since_iso: str) -> list[LoggedEntry]:
    with get_db() as db:
        rows = db.execute(
            """
            SELECT * FROM meal_entries
            WHERE user_id = ? AND logged_at >= ?
            ORDER BY logged_at ASC
            """,
            (int(user_id), since_iso),
        ).fetchall()
    return [_row_to_entry(r) for r in rows]


def add_water_log(user_id: int, oz: int) -> None:
    with get_db() as db:
        db.execute(
            "INSERT INTO water_logs (user_id, oz, logged_at) VALUES (?, ?, ?)",
            (int(user_id), int(oz), _now_iso()),
        )


def undo_last_water_log(user_id: int, day_prefix: str) -> None:
    with get_db() as db:
        row = db.execute(
            """
            SELECT id FROM water_logs
            WHERE user_id = ? AND logged_at LIKE ?
            ORDER BY id DESC LIMIT 1
            """,
            (int(user_id), f"{day_prefix}%"),
        ).fetchone()
        if row:
            db.execute("DELETE FROM water_logs WHERE id = ?", (int(row["id"]),))


def get_today_water_oz(user_id: int, day_prefix: str) -> int:
    with get_db() as db:
        row = db.execute(
            """
            SELECT COALESCE(SUM(oz), 0) AS total_oz FROM water_logs
            WHERE user_id = ? AND logged_at LIKE ?
            """,
            (int(user_id), f"{day_prefix}%"),
        ).fetchone()
    return int((row or {}).get("total_oz") or 0)


def add_weight_log(user_id: int, weight_lb: float) -> None:
    with get_db() as db:
        db.execute(
            "INSERT INTO weight_logs (user_id, weight_lb, logged_at) VALUES (?, ?, ?)",
            (int(user_id), float(weight_lb), _now_iso()),
        )


def list_weight_logs_since(user_id: int, since_iso: str) -> list[WeightPoint]:
    with get_db() as db:
        rows = db.execute(
            """
            SELECT weight_lb, logged_at FROM weight_logs
            WHERE user_id = ? AND logged_at >= ?
            ORDER BY logged_at ASC
            """,
            (int(user_id), since_iso),
        ).fetchall()
    return [
        WeightPoint(logged_at=str(r["logged_at"]), weight_lb=float(r["weight_lb"]))
        for r in rows
    ]


def compute_smoothed_weight_series(
    logs: list[WeightPoint],
    window: int = 7,
) -> list[dict[str, Any]]:
    if not logs:
        return []
    win = max(1, int(window))
    series: list[dict[str, Any]] = []
    for idx, pt in enumerate(logs):
        chunk = logs[max(0, idx - win + 1) : idx + 1]
        smooth = round(sum(p.weight_lb for p in chunk) / len(chunk), 1)
        series.append(
            {
                "date": (pt.logged_at or "")[:10],
                "raw": round(pt.weight_lb, 1),
                "smooth": smooth,
            }
        )
    return series


def get_cached_food_payload(cache_key: str) -> list[dict[str, Any]] | None:
    now_iso = _now_iso()
    with get_db() as db:
        row = db.execute(
            "SELECT payload_json, expires_at FROM food_search_cache WHERE cache_key = ?",
            (cache_key,),
        ).fetchone()
    if not row:
        return None
    if str(row.get("expires_at") or "") <= now_iso:
        return None
    try:
        data = json.loads(row.get("payload_json") or "[]")
        return data if isinstance(data, list) else None
    except Exception:
        return None


def set_cached_food_payload(cache_key: str, items: list[dict[str, Any]], ttl_seconds: int = 86400) -> None:
    expires_at = (datetime.now(timezone.utc) + timedelta(seconds=ttl_seconds)).isoformat(timespec="seconds")
    payload_json = json.dumps(items)
    with get_db() as db:
        if is_postgres():
            db.execute(
                """
                INSERT INTO food_search_cache (cache_key, payload_json, expires_at)
                VALUES (?, ?, ?)
                ON CONFLICT (cache_key) DO UPDATE SET
                    payload_json = EXCLUDED.payload_json,
                    expires_at = EXCLUDED.expires_at
                """,
                (cache_key, payload_json, expires_at),
            )
        else:
            db.execute(
                """
                INSERT OR REPLACE INTO food_search_cache (cache_key, payload_json, expires_at)
                VALUES (?, ?, ?)
                """,
                (cache_key, payload_json, expires_at),
            )