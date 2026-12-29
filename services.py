from __future__ import annotations

import base64
import json
import os
import sqlite3
from datetime import datetime, timedelta
from typing import Any, Dict, List

import requests
from openai import OpenAI
from pydantic import BaseModel, Field

from models import DB_PATH, LoggedEntry, UserProfile

CACHE_TTL_HOURS = 24


class SwapOption(BaseModel):
    tier: str = "Smart Swap"
    label: str
    detail: str
    saved_calories: int = Field(ge=0)
    protein_delta_g: float = 0.0


class FoodCandidate(BaseModel):
    name: str
    brand: str
    serving: str
    calories: int = Field(ge=0)
    protein_g: float = Field(ge=0)
    carbs_g: float = Field(ge=0)
    fat_g: float = Field(ge=0)
    micro_swap: str = ""
    saved_calories_next_time: int = Field(default=0, ge=0)
    swap_options: List[SwapOption] = Field(default_factory=list)


class FoodSearchResponse(BaseModel):
    candidates: List[FoodCandidate]


class IngredientEstimate(BaseModel):
    name: str
    serving: str = "1 serving"
    qty: float = Field(default=1.0, ge=0.0)
    calories: int = Field(ge=0)
    protein_g: float = Field(ge=0)
    carbs_g: float = Field(ge=0)
    fat_g: float = Field(ge=0)


class VisionMealAnalysis(BaseModel):
    title: str
    calories: int = Field(ge=0)
    protein_g: float = Field(ge=0)
    carbs_g: float = Field(default=0.0, ge=0)
    fat_g: float = Field(default=0.0, ge=0)
    portion_candidates: List[str] = Field(default_factory=list)
    ingredients: List[IngredientEstimate] = Field(default_factory=list)
    micro_swap: str
    estimated_savings_next_time: int = Field(ge=0)
    swap_options: List[SwapOption] = Field(default_factory=list)


class RecapActionItem(BaseModel):
    category: str
    habit_name: str
    times_logged: int = Field(ge=1)
    avg_calories: int = Field(ge=0)
    total_habit_calories: int = Field(ge=0)
    avg_protein_g: float = Field(ge=0)
    pattern_insight: str
    order_script: str
    recommendation: str
    estimated_savings_per_time: int = Field(ge=0)
    estimated_daily_or_weekly_savings: str
    swap_options: List[SwapOption] = Field(default_factory=list)


class WeeklyRecap(BaseModel):
    headline: str
    performance_score: int = Field(default=75, ge=0, le=100)
    total_logged_calories: int = Field(ge=0)
    avg_daily_calories: int = Field(ge=0)
    total_protein_g: float = Field(default=0.0, ge=0)
    potential_weekly_savings: int = Field(ge=0)
    projected_fat_loss_lb_per_month: float = Field(default=0.0, ge=0)
    biggest_lever: str = ""
    snack_swaps: List[RecapActionItem] = Field(default_factory=list)
    restaurant_swaps: List[RecapActionItem] = Field(default_factory=list)
    next_week_game_plan: List[str] = Field(default_factory=list)
    summary_note: str


SWAP_OPTION_SCHEMA: Dict[str, Any] = {
    "type": "array",
    "items": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "tier": {"type": "string"},
            "label": {"type": "string"},
            "detail": {"type": "string"},
            "saved_calories": {"type": "integer"},
            "protein_delta_g": {"type": "number"},
        },
        "required": ["tier", "label", "detail", "saved_calories", "protein_delta_g"],
    },
}


def _init_food_cache(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS food_search_cache (
            query_key TEXT PRIMARY KEY,
            payload_json TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )


def _read_cached_foods(query_key: str) -> List[Dict[str, Any]] | None:
    cutoff = (datetime.utcnow() - timedelta(hours=CACHE_TTL_HOURS)).isoformat()
    with sqlite3.connect(DB_PATH) as conn:
        _init_food_cache(conn)
        row = conn.execute(
            "SELECT payload_json, updated_at FROM food_search_cache WHERE query_key = ?",
            (query_key,),
        ).fetchone()
    if not row:
        return None
    payload_json, updated_at = row
    if updated_at < cutoff:
        return None
    try:
        data = json.loads(payload_json)
        return data if isinstance(data, list) else None
    except Exception:
        return None


def _write_cached_foods(query_key: str, items: List[Dict[str, Any]]) -> None:
    now = datetime.utcnow().isoformat()
    with sqlite3.connect(DB_PATH) as conn:
        _init_food_cache(conn)
        conn.execute(
            """
            INSERT INTO food_search_cache (query_key, payload_json, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(query_key) DO UPDATE SET
                payload_json = excluded.payload_json,
                updated_at = excluded.updated_at
            """,
            (query_key, json.dumps(items), now),
        )


def search_food_catalog(query: str, limit: int = 8) -> List[Dict[str, Any]]:
    cleaned = " ".join((query or "").strip().lower().split())
    if len(cleaned) < 2:
        return []

    cache_key = f"v4:{limit}:{cleaned}"
    cached = _read_cached_foods(cache_key)
    if cached is not None:
        return cached[:limit]

    if not os.getenv("OPENAI_API_KEY", "").strip():
        return []

    client = OpenAI()
    model = os.getenv("OPENAI_TEXT_MODEL", os.getenv("OPENAI_VISION_MODEL", "gpt-4o-mini"))

    response = client.responses.create(
        model=model,
        input=[
            {
                "role": "system",
                "content": (
                    "You are a predictive food and drink nutrition autocomplete engine. "
                    "Given a partial or full query, return realistic matching items refined to the query. "
                    "For EVERY item, include 3 swap_options with tiers ('Keep Anchor', 'Smart Swap', 'Lean Cut'), "
                    "explicit saved_calories, and protein_delta_g, plus a concise micro_swap summary and "
                    "saved_calories_next_time matching the top option. Do NOT start micro_swap with 'Next time:'."
                ),
            },
            {
                "role": "user",
                "content": f"Autocomplete up to {limit} foods/drinks/ingredients for: {query.strip()}",
            },
        ],
        text={
            "format": {
                "type": "json_schema",
                "name": "food_search_results",
                "strict": True,
                "schema": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "candidates": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "additionalProperties": False,
                                "properties": {
                                    "name": {"type": "string"},
                                    "brand": {"type": "string"},
                                    "serving": {"type": "string"},
                                    "calories": {"type": "integer"},
                                    "protein_g": {"type": "number"},
                                    "carbs_g": {"type": "number"},
                                    "fat_g": {"type": "number"},
                                    "micro_swap": {"type": "string"},
                                    "saved_calories_next_time": {"type": "integer"},
                                    "swap_options": SWAP_OPTION_SCHEMA,
                                },
                                "required": [
                                    "name",
                                    "brand",
                                    "serving",
                                    "calories",
                                    "protein_g",
                                    "carbs_g",
                                    "fat_g",
                                    "micro_swap",
                                    "saved_calories_next_time",
                                    "swap_options",
                                ],
                            },
                        }
                    },
                    "required": ["candidates"],
                },
            }
        },
    )

    if getattr(response, "status", None) == "incomplete":
        return []

    raw = json.loads(response.output_text)
    parsed = FoodSearchResponse.model_validate(raw)
    items = [c.model_dump() for c in parsed.candidates[:limit]]
    _write_cached_foods(cache_key, items)
    return items


def generate_weekly_recap(entries: List[LoggedEntry], profile: UserProfile) -> WeeklyRecap:
    total_cal = sum(e.calories for e in entries)
    total_protein = round(sum(e.protein_g for e in entries), 1)
    if not entries:
        return WeeklyRecap(
            headline="No sessions logged in the last 7 days.",
            performance_score=0,
            total_logged_calories=0,
            avg_daily_calories=0,
            total_protein_g=0.0,
            potential_weekly_savings=0,
            projected_fat_loss_lb_per_month=0.0,
            biggest_lever="Log your next 3 meals to unlock your weekly performance report.",
            snack_swaps=[],
            restaurant_swaps=[],
            next_week_game_plan=[
                "Log every meal, drink, and snack for 7 days.",
                "Hit your daily protein target.",
            ],
            summary_note="Consistent data drives better adjustments.",
        )

    compact_log = [
        {
            "date": e.created_at[:10],
            "slot": e.meal_slot,
            "mode": e.mode,
            "venue": e.venue_name,
            "name": e.name,
            "calories": e.calories,
            "protein_g": e.protein_g,
        }
        for e in entries
    ]

    if not os.getenv("OPENAI_API_KEY", "").strip():
        return WeeklyRecap(
            headline=f"{len(entries)} items logged · {total_cal} kcal this week.",
            performance_score=70,
            total_logged_calories=total_cal,
            avg_daily_calories=round(total_cal / 7),
            total_protein_g=total_protein,
            potential_weekly_savings=0,
            projected_fat_loss_lb_per_month=0.0,
            biggest_lever="Connect OPENAI_API_KEY to generate tactical weekly swaps.",
            snack_swaps=[],
            restaurant_swaps=[],
            next_week_game_plan=[],
            summary_note="Set OPENAI_API_KEY to enable AI weekly performance analysis.",
        )

    client = OpenAI()
    model = os.getenv("OPENAI_TEXT_MODEL", os.getenv("OPENAI_VISION_MODEL", "gpt-4o-mini"))

    item_schema = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "category": {"type": "string"},
            "habit_name": {"type": "string"},
            "times_logged": {"type": "integer"},
            "avg_calories": {"type": "integer"},
            "total_habit_calories": {"type": "integer"},
            "avg_protein_g": {"type": "number"},
            "pattern_insight": {"type": "string"},
            "order_script": {"type": "string"},
            "recommendation": {"type": "string"},
            "estimated_savings_per_time": {"type": "integer"},
            "estimated_daily_or_weekly_savings": {"type": "string"},
            "swap_options": SWAP_OPTION_SCHEMA,
        },
        "required": [
            "category",
            "habit_name",
            "times_logged",
            "avg_calories",
            "total_habit_calories",
            "avg_protein_g",
            "pattern_insight",
            "order_script",
            "recommendation",
            "estimated_savings_per_time",
            "estimated_daily_or_weekly_savings",
            "swap_options",
        ],
    }

    response = client.responses.create(
        model=model,
        input=[
            {
                "role": "system",
                "content": (
                    "You are an elite athletic nutrition performance coach. Analyze the user's last 7 days "
                    "of locked food entries with sharp, specific, tactical detail—never vague generic advice. "
                    "Group recurring snacks/drinks into snack_swaps and restaurant orders into restaurant_swaps. "
                    "For EVERY item:\n"
                    "- pattern_insight: crisp observation referencing frequency, % of weekly calories, and protein payoff.\n"
                    "- order_script: exact words to say at the counter/bar/store.\n"
                    "- swap_options: ALWAYS provide 3 tiered options ('Keep Anchor', 'Smart Swap', 'Lean Cut') "
                    "with realistic saved_calories and protein_delta_g.\n"
                    "Compute potential_weekly_savings, projected_fat_loss_lb_per_month "
                    "(round((potential_weekly_savings * 4) / 3500, 1)), biggest_lever (1 sentence), "
                    "and next_week_game_plan (3 short commitments). Never suggest 'just eat a salad'."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"User dislikes: {profile.dislikes_csv or 'none'}. "
                    f"Guardrails: {profile.guardrail_notes or 'none'}.\n"
                    f"Total logged: {total_cal} kcal, {total_protein}g protein across {len(entries)} entries.\n"
                    f"7-day entries JSON:\n{json.dumps(compact_log)}"
                ),
            },
        ],
        text={
            "format": {
                "type": "json_schema",
                "name": "weekly_recap_v2",
                "strict": True,
                "schema": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "headline": {"type": "string"},
                        "performance_score": {"type": "integer"},
                        "total_logged_calories": {"type": "integer"},
                        "avg_daily_calories": {"type": "integer"},
                        "total_protein_g": {"type": "number"},
                        "potential_weekly_savings": {"type": "integer"},
                        "projected_fat_loss_lb_per_month": {"type": "number"},
                        "biggest_lever": {"type": "string"},
                        "snack_swaps": {"type": "array", "items": item_schema},
                        "restaurant_swaps": {"type": "array", "items": item_schema},
                        "next_week_game_plan": {"type": "array", "items": {"type": "string"}},
                        "summary_note": {"type": "string"},
                    },
                    "required": [
                        "headline",
                        "performance_score",
                        "total_logged_calories",
                        "avg_daily_calories",
                        "total_protein_g",
                        "potential_weekly_savings",
                        "projected_fat_loss_lb_per_month",
                        "biggest_lever",
                        "snack_swaps",
                        "restaurant_swaps",
                        "next_week_game_plan",
                        "summary_note",
                    ],
                },
            }
        },
    )
    raw = json.loads(response.output_text)
    return WeeklyRecap.model_validate(raw)


def nearby_restaurants(lat: float, lng: float, radius_m: float = 1500.0) -> List[Dict[str, str]]:
    api_key = os.getenv("GOOGLE_PLACES_API_KEY", "").strip()
    if not api_key:
        return []

    url = "https://places.googleapis.com/v1/places:searchNearby"
    headers = {
        "Content-Type": "application/json",
        "X-Goog-Api-Key": api_key,
        "X-Goog-FieldMask": "places.id,places.displayName,places.primaryTypeDisplayName,places.shortFormattedAddress",
    }
    payload = {
        "includedTypes": [
            "restaurant",
            "fast_food_restaurant",
            "sandwich_shop",
            "meal_takeaway",
            "cafe",
            "bakery",
        ],
        "maxResultCount": 8,
        "rankPreference": "DISTANCE",
        "locationRestriction": {
            "circle": {
                "center": {"latitude": lat, "longitude": lng},
                "radius": max(radius_m, 500.0),
            }
        },
    }
    resp = requests.post(url, headers=headers, json=payload, timeout=10)
    if resp.status_code >= 400:
        raise RuntimeError(f"Places API {resp.status_code}: {resp.text[:300]}")

    places = resp.json().get("places") or []
    return [
        {
            "id": p.get("id", ""),
            "name": (p.get("displayName") or {}).get("text", "Unknown"),
            "type": (p.get("primaryTypeDisplayName") or {}).get("text", "Restaurant"),
            "address": p.get("shortFormattedAddress", ""),
        }
        for p in places
    ]


def analyze_meal_image(
    image_bytes: bytes,
    mime_type: str,
    mode: str,
    profile: UserProfile,
    venue_name: str = "",
) -> VisionMealAnalysis:
    client = OpenAI()
    model = os.getenv("OPENAI_VISION_MODEL", "gpt-4o-mini")
    b64 = base64.b64encode(image_bytes).decode("utf-8")

    profile_summary = (
        f"{profile.age}yo {profile.sex}, {profile.height_in}in, {profile.weight_lb}lb, "
        f"rhythm={profile.eating_rhythm}, dislikes={profile.dislikes_csv or 'none'}, "
        f"guardrails={profile.guardrail_notes or 'none'}"
    )
    context_line = f"Mode={mode}. Detected venue={venue_name or 'home/unspecified'}."

    response = client.responses.create(
        model=model,
        input=[
            {
                "role": "system",
                "content": (
                    "You are a no-guilt athletic calorie & micro-swap assistant. Break photos into editable "
                    "ingredients with per-unit calories and macros (protein_g, carbs_g, fat_g), "
                    "plus realistic portion_candidates. Include 3 swap_options ('Keep Anchor', 'Smart Swap', "
                    "'Lean Cut') with explicit saved_calories and protein_delta_g. Never suggest "
                    "'just eat a salad'. Do NOT start micro_swap with 'Next time:'."
                ),
            },
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": f"{context_line} User: {profile_summary}"},
                    {"type": "input_image", "image_url": f"data:{mime_type};base64,{b64}"},
                ],
            },
        ],
        text={
            "format": {
                "type": "json_schema",
                "name": "meal_analysis",
                "strict": True,
                "schema": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "title": {"type": "string"},
                        "calories": {"type": "integer"},
                        "protein_g": {"type": "number"},
                        "carbs_g": {"type": "number"},
                        "fat_g": {"type": "number"},
                        "portion_candidates": {"type": "array", "items": {"type": "string"}},
                        "ingredients": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "additionalProperties": False,
                                "properties": {
                                    "name": {"type": "string"},
                                    "serving": {"type": "string"},
                                    "qty": {"type": "number"},
                                    "calories": {"type": "integer"},
                                    "protein_g": {"type": "number"},
                                    "carbs_g": {"type": "number"},
                                    "fat_g": {"type": "number"},
                                },
                                "required": ["name", "serving", "qty", "calories", "protein_g", "carbs_g", "fat_g"],
                            },
                        },
                        "micro_swap": {"type": "string"},
                        "estimated_savings_next_time": {"type": "integer"},
                        "swap_options": SWAP_OPTION_SCHEMA,
                    },
                    "required": [
                        "title",
                        "calories",
                        "protein_g",
                        "carbs_g",
                        "fat_g",
                        "portion_candidates",
                        "ingredients",
                        "micro_swap",
                        "estimated_savings_next_time",
                        "swap_options",
                    ],
                },
            }
        },
    )
    raw = json.loads(response.output_text)
    return VisionMealAnalysis.model_validate(raw)