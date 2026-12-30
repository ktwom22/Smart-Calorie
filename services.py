from __future__ import annotations

import base64
import json
import os
import re
import time
from typing import Any

import requests
from openai import OpenAI
from pydantic import BaseModel, Field

from models import UserProfile

CACHE_TTL_SECONDS = 60 * 60 * 24
_FOOD_SEARCH_CACHE: dict[str, tuple[float, list[dict[str, Any]]]] = {}

UNIT_MAP = {
    "grm": "g",
    "gram": "g",
    "grams": "g",
    "mlt": "ml",
    "oz": "oz",
    "onz": "oz",
    "fl oz": "fl oz",
    "cup": "cup",
    "tbsp": "tbsp",
    "tsp": "tsp",
}

GENERIC_DISTRIBUTORS = {
    "supervalu",
    "kroger",
    "walmart",
    "target",
    "sysco",
    "us foods",
}


class IngredientItem(BaseModel):
    name: str
    serving: str
    qty: float = 1.0
    calories: int = Field(ge=0)
    protein_g: float = Field(ge=0.0, default=0.0)
    carbs_g: float = Field(ge=0.0, default=0.0)
    fat_g: float = Field(ge=0.0, default=0.0)


class SwapOption(BaseModel):
    tier: str
    label: str
    detail: str
    saved_calories: int = Field(ge=0)
    protein_delta_g: float = 0.0


class VisionAnalysis(BaseModel):
    title: str
    mode: str
    portion_candidates: list[str]
    ingredients: list[IngredientItem]
    micro_swap: str
    estimated_savings_next_time: int = Field(ge=0)
    swap_options: list[SwapOption] = Field(default_factory=list)


class FoodCatalogItem(BaseModel):
    name: str
    serving: str
    calories: int = Field(ge=0)
    protein_g: float = Field(ge=0.0)
    carbs_g: float = Field(ge=0.0)
    fat_g: float = Field(ge=0.0)
    micro_swap: str = ""
    saved_calories_next_time: int = Field(ge=0, default=0)
    swap_options: list[SwapOption] = Field(default_factory=list)


class FoodCatalogResponse(BaseModel):
    items: list[FoodCatalogItem]


class ItemSwapsResponse(BaseModel):
    options: list[SwapOption]


class WeeklyRecap(BaseModel):
    headline: str
    total_calories: int
    avg_daily_calories: int
    total_protein_g: float
    total_saved_calories: int
    wins: list[str]
    watchouts: list[str]
    next_week_focus: str


def _get_cached_food_search(cache_key: str) -> list[dict[str, Any]] | None:
    entry = _FOOD_SEARCH_CACHE.get(cache_key)
    if not entry:
        return None
    expires_at, items = entry
    if time.monotonic() > expires_at:
        _FOOD_SEARCH_CACHE.pop(cache_key, None)
        return None
    return items


def _set_cached_food_search(cache_key: str, items: list[dict[str, Any]]) -> None:
    if len(_FOOD_SEARCH_CACHE) > 512:
        oldest_key = next(iter(_FOOD_SEARCH_CACHE))
        _FOOD_SEARCH_CACHE.pop(oldest_key, None)
    _FOOD_SEARCH_CACHE[cache_key] = (time.monotonic() + CACHE_TTL_SECONDS, items)


def _client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set.")
    return OpenAI(api_key=api_key)


def _text_model() -> str:
    return (
        os.getenv("OPENAI_TEXT_MODEL", "").strip()
        or os.getenv("OPENAI_VISION_MODEL", "").strip()
        or "gpt-4o-mini"
    )


def _vision_model() -> str:
    return os.getenv("OPENAI_VISION_MODEL", "").strip() or "gpt-4o-mini"


def _clean_food_name(raw_name: str, raw_brand: str = "") -> str:
    name = (raw_name or "").strip()
    if "," in name and name.isupper():
        parts = [p.strip().title() for p in name.split(",") if p.strip()]
        name = f"{parts[1]} {parts[0]}" if len(parts) == 2 else " ".join(parts)
    elif name.isupper():
        name = name.title()

    brand = (raw_brand or "").strip()
    if brand:
        brand = re.sub(
            r",?\s*\b(inc|llc|ltd|corp|corporation|co|company)\b\.?",
            "",
            brand,
            flags=re.I,
        ).strip()
        if brand.isupper():
            brand = brand.title()
        if (
            brand
            and brand.lower() not in name.lower()
            and len(brand.split()) <= 2
            and brand.lower() not in GENERIC_DISTRIBUTORS
        ):
            name = f"{brand} {name}"

    return " ".join(name.split())


def _clean_serving(size: float | None, unit: str) -> str:
    if not size:
        return "1 serving"
    u = UNIT_MAP.get((unit or "g").strip().lower(), (unit or "g").strip().lower())
    return f"{size:g} {u}"


def generate_item_swaps(name: str, calories: int, protein_g: float) -> list[dict[str, Any]]:
    """Generate food-specific swap options when locking an entry."""
    if not os.getenv("OPENAI_API_KEY", "").strip():
        return []
    try:
        client = _client()
        resp = client.responses.create(
            model=_text_model(),
            input=[
                {
                    "role": "system",
                    "content": (
                        "You are an athletic nutrition coach. Given ONE specific food or drink, "
                        "return exactly 2 realistic, specific swap options for next time. "
                        "NEVER give generic advice like 'swap heavy sides' or 'log 0.75x'. "
                        "Reference the actual food (e.g., for Toaster Strudel: 'Skip the icing packet' "
                        "or '1 pastry + Greek yogurt'; for Wings: 'Grilled tenders with buffalo on the side')."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Food: {name} | {calories} kcal | {protein_g}g protein",
                },
            ],
            text={
                "format": {
                    "type": "json_schema",
                    "name": "item_swaps",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "options": {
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
                                    "required": [
                                        "tier",
                                        "label",
                                        "detail",
                                        "saved_calories",
                                        "protein_delta_g",
                                    ],
                                },
                            }
                        },
                        "required": ["options"],
                    },
                }
            },
        )
        parsed = ItemSwapsResponse.model_validate(json.loads(resp.output_text))
        return [opt.model_dump() for opt in parsed.options[:2]]
    except Exception:
        return []


def _search_openfoodfacts(query: str, limit: int) -> list[dict[str, Any]]:
    resp = requests.get(
        "https://world.openfoodfacts.org/cgi/search.pl",
        params={
            "search_terms": query,
            "search_simple": 1,
            "action": "process",
            "json": 1,
            "page_size": max(limit * 2, 10),
            "fields": "product_name,brands,serving_size,nutriments",
        },
        headers={"User-Agent": "SwapBudget/1.0 (Railway)"},
        timeout=5,
    )
    resp.raise_for_status()
    products = (resp.json() or {}).get("products") or []
    items: list[dict[str, Any]] = []
    seen: set[str] = set()

    for p in products:
        raw_name = (p.get("product_name") or "").strip()
        if not raw_name:
            continue
        brand = (p.get("brands") or "").split(",")[0].strip()
        name = _clean_food_name(raw_name, brand)
        key = name.lower()
        if key in seen:
            continue

        nutr = p.get("nutriments") or {}
        kcal = nutr.get("energy-kcal_serving")
        serving = (p.get("serving_size") or "").strip()
        protein = nutr.get("proteins_serving")
        carbs = nutr.get("carbohydrates_serving")
        fat = nutr.get("fat_serving")

        if kcal is None and nutr.get("energy-kcal_100g") is not None:
            kcal = nutr.get("energy-kcal_100g")
            serving = serving or "100g"
            protein = nutr.get("proteins_100g")
            carbs = nutr.get("carbohydrates_100g")
            fat = nutr.get("fat_100g")

        if kcal is None:
            continue

        cal_int = max(0, int(round(float(kcal))))
        seen.add(key)
        items.append(
            {
                "name": name,
                "serving": serving or "1 serving",
                "calories": cal_int,
                "protein_g": round(float(protein or 0.0), 1),
                "carbs_g": round(float(carbs or 0.0), 1),
                "fat_g": round(float(fat or 0.0), 1),
                "micro_swap": "",
                "saved_calories_next_time": 0,
                "swap_options": [],
            }
        )
        if len(items) >= limit:
            break

    return items


def _search_usda(query: str, limit: int) -> list[dict[str, Any]]:
    api_key = os.getenv("USDA_API_KEY", "").strip()
    if not api_key:
        return []

    resp = requests.get(
        "https://api.nal.usda.gov/fdc/v1/foods/search",
        params={"api_key": api_key, "query": query, "pageSize": limit},
        timeout=5,
    )
    resp.raise_for_status()
    foods = (resp.json() or {}).get("foods") or []
    items: list[dict[str, Any]] = []

    for f in foods:
        display_name = _clean_food_name(f.get("description") or "", f.get("brandOwner") or "")
        if not display_name:
            continue

        kcal = 0.0
        protein = 0.0
        carbs = 0.0
        fat = 0.0
        for n in f.get("foodNutrients") or []:
            num = (n.get("nutrientNumber") or "").strip()
            val = float(n.get("value") or 0.0)
            if num == "208":
                kcal = val
            elif num == "203":
                protein = val
            elif num == "205":
                carbs = val
            elif num == "204":
                fat = val

        serving = _clean_serving(f.get("servingSize"), f.get("servingSizeUnit") or "g")
        cal_int = max(0, int(round(kcal)))
        items.append(
            {
                "name": display_name,
                "serving": serving,
                "calories": cal_int,
                "protein_g": round(protein, 1),
                "carbs_g": round(carbs, 1),
                "fat_g": round(fat, 1),
                "micro_swap": "",
                "saved_calories_next_time": 0,
                "swap_options": [],
            }
        )

    return items


def search_food_catalog(query: str, limit: int = 8) -> list[dict[str, Any]]:
    cleaned = " ".join((query or "").strip().lower().split())
    if len(cleaned) < 2:
        return []

    cache_key = f"v3:{limit}:{cleaned}"
    cached = _get_cached_food_search(cache_key)
    if cached is not None:
        return cached[:limit]

    combined: list[dict[str, Any]] = []
    seen: set[str] = set()

    for source_fn in (_search_usda, _search_openfoodfacts):
        try:
            for item in source_fn(cleaned, limit):
                key = item["name"].lower()
                if key not in seen:
                    seen.add(key)
                    combined.append(item)
                    if len(combined) >= limit:
                        break
        except Exception:
            continue
        if len(combined) >= limit:
            break

    if not combined and os.getenv("OPENAI_API_KEY", "").strip():
        client = _client()
        response = client.responses.create(
            model=_text_model(),
            input=[
                {
                    "role": "system",
                    "content": (
                        "Return up to 6 concise, realistic food/drink/restaurant matches for the query. "
                        "Use clean title case names and standard units (g, oz, cup)."
                    ),
                },
                {"role": "user", "content": f"Query: {cleaned}"},
            ],
            text={
                "format": {
                    "type": "json_schema",
                    "name": "food_catalog",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "items": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "additionalProperties": False,
                                    "properties": {
                                        "name": {"type": "string"},
                                        "serving": {"type": "string"},
                                        "calories": {"type": "integer"},
                                        "protein_g": {"type": "number"},
                                        "carbs_g": {"type": "number"},
                                        "fat_g": {"type": "number"},
                                        "micro_swap": {"type": "string"},
                                        "saved_calories_next_time": {"type": "integer"},
                                        "swap_options": {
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
                                                "required": [
                                                    "tier",
                                                    "label",
                                                    "detail",
                                                    "saved_calories",
                                                    "protein_delta_g",
                                                ],
                                            },
                                        },
                                    },
                                    "required": [
                                        "name",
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
                        "required": ["items"],
                    },
                }
            },
        )
        parsed = FoodCatalogResponse.model_validate(json.loads(response.output_text))
        combined = [item.model_dump() for item in parsed.items[:limit]]

    if combined:
        _set_cached_food_search(cache_key, combined)
    return combined[:limit]


def analyze_meal_image(
    image_bytes: bytes,
    mime_type: str,
    mode: str,
    profile: UserProfile,
    venue_name: str = "",
) -> VisionAnalysis:
    client = _client()
    b64 = base64.b64encode(image_bytes).decode("utf-8")
    data_url = f"data:{mime_type or 'image/jpeg'};base64,{b64}"

    dislikes = ", ".join(profile.dislikes) if profile.dislikes else "none"
    venue_line = f"Venue: {venue_name}." if venue_name else ""

    response = client.responses.create(
        model=_vision_model(),
        input=[
            {
                "role": "system",
                "content": (
                    "You are a nutrition vision analyst for SwapBudget. Break the photo into editable "
                    "ingredients with realistic calories and macros (protein_g, carbs_g, fat_g), plus "
                    "2-3 concrete swap_options for next time. Respect user dislikes and guardrails."
                ),
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": (
                            f"Mode: {mode}. {venue_line} User dislikes: {dislikes}. "
                            f"Guardrails: {profile.guardrail_notes or 'none'}."
                        ),
                    },
                    {"type": "input_image", "image_url": data_url},
                ],
            },
        ],
        text={
            "format": {
                "type": "json_schema",
                "name": "vision_analysis",
                "strict": True,
                "schema": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "title": {"type": "string"},
                        "mode": {"type": "string"},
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
                                "required": [
                                    "name",
                                    "serving",
                                    "qty",
                                    "calories",
                                    "protein_g",
                                    "carbs_g",
                                    "fat_g",
                                ],
                            },
                        },
                        "micro_swap": {"type": "string"},
                        "estimated_savings_next_time": {"type": "integer"},
                        "swap_options": {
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
                                "required": [
                                    "tier",
                                    "label",
                                    "detail",
                                    "saved_calories",
                                    "protein_delta_g",
                                ],
                            },
                        },
                    },
                    "required": [
                        "title",
                        "mode",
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
    return VisionAnalysis.model_validate(json.loads(response.output_text))


def generate_weekly_recap(entries: list[Any], profile: UserProfile) -> WeeklyRecap:
    total_cal = sum(getattr(e, "calories", 0) for e in entries)
    total_protein = round(sum(getattr(e, "protein_g", 0.0) for e in entries), 1)
    total_saved = sum(getattr(e, "saved_calories_next_time", 0) for e in entries)
    avg_daily = round(total_cal / 7) if entries else 0

    if not os.getenv("OPENAI_API_KEY", "").strip() or not entries:
        return WeeklyRecap(
            headline="Steady ledger momentum" if entries else "No meals locked in the last 7 days",
            total_calories=total_cal,
            avg_daily_calories=avg_daily,
            total_protein_g=total_protein,
            total_saved_calories=total_saved,
            wins=["Consistent logging keeps daily totals honest." if entries else "Start with one locked meal today."],
            watchouts=["Watch liquid calories and unmeasured sauces."],
            next_week_focus="Hit protein anchor first, then apply one swap on your highest-calorie meal.",
        )

    compact_entries = [
        {
            "name": getattr(e, "name", ""),
            "slot": getattr(e, "meal_slot", ""),
            "calories": getattr(e, "calories", 0),
            "protein_g": getattr(e, "protein_g", 0.0),
            "saved_next": getattr(e, "saved_calories_next_time", 0),
        }
        for e in entries[:40]
    ]

    client = _client()
    response = client.responses.create(
        model=_text_model(),
        input=[
            {
                "role": "system",
                "content": "Summarize a 7-day nutrition ledger into concise, actionable wins, watchouts, and one focus.",
            },
            {
                "role": "user",
                "content": (
                    f"Goal pace: {profile.goal_pace_lb_week} lb/wk. "
                    f"Totals: {total_cal} kcal, {total_protein}g protein, {total_saved} kcal swap upside. "
                    f"Entries: {json.dumps(compact_entries)}"
                ),
            },
        ],
        text={
            "format": {
                "type": "json_schema",
                "name": "weekly_recap",
                "strict": True,
                "schema": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "headline": {"type": "string"},
                        "total_calories": {"type": "integer"},
                        "avg_daily_calories": {"type": "integer"},
                        "total_protein_g": {"type": "number"},
                        "total_saved_calories": {"type": "integer"},
                        "wins": {"type": "array", "items": {"type": "string"}},
                        "watchouts": {"type": "array", "items": {"type": "string"}},
                        "next_week_focus": {"type": "string"},
                    },
                    "required": [
                        "headline",
                        "total_calories",
                        "avg_daily_calories",
                        "total_protein_g",
                        "total_saved_calories",
                        "wins",
                        "watchouts",
                        "next_week_focus",
                    ],
                },
            }
        },
    )
    return WeeklyRecap.model_validate(json.loads(response.output_text))


def nearby_restaurants(lat: float, lng: float) -> list[dict[str, str]]:
    api_key = os.getenv("GOOGLE_PLACES_API_KEY", "").strip()
    if not api_key:
        return []

    resp = requests.post(
        "https://places.googleapis.com/v1/places:searchNearby",
        headers={
            "Content-Type": "application/json",
            "X-Goog-Api-Key": api_key,
            "X-Goog-FieldMask": "places.displayName",
        },
        json={
            "includedTypes": ["restaurant", "meal_takeaway", "cafe"],
            "maxResultCount": 6,
            "locationRestriction": {
                "circle": {
                    "center": {"latitude": lat, "longitude": lng},
                    "radius": 1200.0,
                }
            },
        },
        timeout=8,
    )
    resp.raise_for_status()
    places = []
    for p in (resp.json() or {}).get("places") or []:
        name = ((p.get("displayName") or {}).get("text") or "").strip()
        if name:
            places.append({"name": name})
    return places