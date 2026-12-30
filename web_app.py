from __future__ import annotations

import json
import os
import time
from datetime import datetime, timedelta
from typing import Any
from uuid import uuid4

from werkzeug.middleware.proxy_fix import ProxyFix

from dotenv import load_dotenv
from flask import Flask, flash, jsonify, redirect, render_template, request, session, url_for
from flask_login import LoginManager, current_user, login_required
from openai import OpenAI

from auth import auth_bp
from budget import estimate_daily_budget
from models import (
    LoggedEntry,
    add_meal_entry,
    add_water_log,
    add_weight_log,
    compute_smoothed_weight_series,
    get_today_water_oz,
    get_user_by_id,
    init_db,
    list_entries_since,
    list_today_entries,
    list_weight_logs_since,
    load_profile,
    save_profile,
    undo_last_water_log,
)
from services import (
    analyze_meal_image,
    detect_yesterday_chain_nudge,
    generate_item_swaps,
    generate_weekly_recap,
    nearby_restaurants,
    parse_natural_dump,
    search_food_catalog,
)

load_dotenv()

app = Flask(__name__)
app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["SECRET_KEY"] = os.getenv("FLASK_SECRET_KEY", "dev-change-me")
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024

login_manager = LoginManager(app)
login_manager.login_view = "auth.auth"

app.register_blueprint(auth_bp)

WATER_GOAL_OZ = 64

_COMPONENT_CACHE: dict[str, tuple[float, list[dict[str, Any]]]] = {}
_ESTIMATE_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_API_CACHE_TTL = 60 * 60 * 24

DEFAULT_BURRITO_COMPONENTS = [
    {"name": "Flour tortilla (10 in)", "serving": "1 tortilla", "calories": 210, "protein_g": 6.0, "carbs_g": 34.0, "fat_g": 5.0, "default_selected": True},
    {"name": "Scrambled eggs", "serving": "2 large", "calories": 140, "protein_g": 12.0, "carbs_g": 1.0, "fat_g": 10.0, "default_selected": True},
    {"name": "Shredded cheddar cheese", "serving": "1/4 cup", "calories": 110, "protein_g": 7.0, "carbs_g": 1.0, "fat_g": 9.0, "default_selected": True},
    {"name": "Bacon crumbles", "serving": "2 strips", "calories": 86, "protein_g": 6.0, "carbs_g": 0.4, "fat_g": 6.6, "default_selected": False},
    {"name": "Sausage crumbles", "serving": "1 oz", "calories": 105, "protein_g": 5.0, "carbs_g": 0.5, "fat_g": 9.0, "default_selected": False},
    {"name": "Hash browns", "serving": "1/3 cup", "calories": 70, "protein_g": 1.0, "carbs_g": 10.0, "fat_g": 3.0, "default_selected": False},
    {"name": "Salsa", "serving": "2 tbsp", "calories": 10, "protein_g": 0.4, "carbs_g": 2.0, "fat_g": 0.0, "default_selected": False},
    {"name": "Sour cream / crema", "serving": "1 tbsp", "calories": 30, "protein_g": 0.3, "carbs_g": 0.7, "fat_g": 2.8, "default_selected": False},
]

DEFAULT_PARM_COMPONENTS = [
    {"name": "Breaded chicken cutlet", "serving": "1 piece", "calories": 320, "protein_g": 28.0, "carbs_g": 18.0, "fat_g": 14.0, "default_selected": True},
    {"name": "Marinara sauce", "serving": "1/2 cup", "calories": 70, "protein_g": 2.0, "carbs_g": 10.0, "fat_g": 2.5, "default_selected": True},
    {"name": "Melted mozzarella", "serving": "1/3 cup", "calories": 110, "protein_g": 8.0, "carbs_g": 1.0, "fat_g": 8.0, "default_selected": True},
    {"name": "Parmesan finish", "serving": "1 tbsp", "calories": 25, "protein_g": 2.0, "carbs_g": 0.0, "fat_g": 1.5, "default_selected": False},
    {"name": "Pasta side", "serving": "1/2 cup cooked", "calories": 110, "protein_g": 4.0, "carbs_g": 21.0, "fat_g": 1.0, "default_selected": False},
]

init_db()


@login_manager.user_loader
def load_user(user_id: str):
    return get_user_by_id(int(user_id))


def _cache_get(store: dict[str, tuple[float, Any]], key: str) -> Any | None:
    item = store.get(key)
    if not item:
        return None
    exp, val = item
    if time.monotonic() > exp:
        store.pop(key, None)
        return None
    return val


def _cache_set(store: dict[str, tuple[float, Any]], key: str, val: Any) -> None:
    if len(store) > 512:
        oldest = next(iter(store))
        store.pop(oldest, None)
    store[key] = (time.monotonic() + _API_CACHE_TTL, val)


def _parse_swap_options(raw_json: str) -> list:
    try:
        data = json.loads(raw_json or "[]")
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _build_recent_meals(user_id: int, limit: int = 12) -> list[dict[str, Any]]:
    start_iso = (datetime.utcnow() - timedelta(days=14)).isoformat(timespec="seconds")
    history = list_entries_since(user_id, start_iso)
    seen: set[str] = set()
    recents: list[dict[str, Any]] = []
    for e in reversed(history):
        name = (getattr(e, "name", "") or "").strip()
        if not name:
            continue
        cal = int(getattr(e, "calories", 0) or 0)
        prot = float(getattr(e, "protein_g", 0.0) or 0.0)
        key = f"{name.lower()}|{cal}"
        if key in seen:
            continue
        seen.add(key)
        recents.append(
            {
                "name": name,
                "calories": cal,
                "protein_g": round(prot, 1),
                "meal_slot": getattr(e, "meal_slot", "") or "Dinner",
                "venue_name": getattr(e, "venue_name", "") or "",
                "micro_swap": getattr(e, "micro_swap", "") or "",
                "swap_options_json": getattr(e, "swap_options_json", "[]") or "[]",
                "saved_calories_next_time": int(getattr(e, "saved_calories_next_time", 0) or 0),
            }
        )
        if len(recents) >= limit:
            break
    return recents


def _set_next_time_popup(entry: LoggedEntry) -> None:
    opts = _parse_swap_options(entry.swap_options_json)
    next_time = [o for o in opts if o.get("kind") == "next_time"] or opts
    clean_swap = (entry.micro_swap or "").replace("Next time: ", "").replace("Next time:", "").strip()
    if not next_time and not clean_swap:
        return
    session["last_lock_popup"] = {
        "name": entry.name,
        "calories": entry.calories,
        "protein_g": entry.protein_g,
        "micro_swap": clean_swap,
        "options": next_time[:3],
    }


@app.route("/")
@login_required
def dashboard():
    profile = load_profile(current_user.user_id)
    if not profile.onboarding_complete:
        return redirect(url_for("onboarding"))

    budget = estimate_daily_budget(profile)
    day_prefix = datetime.utcnow().strftime("%Y-%m-%d")
    entries = list_today_entries(current_user.user_id, day_prefix)
    spent = sum(e.calories for e in entries)
    protein_logged = round(sum(e.protein_g for e in entries), 1)
    water_oz = get_today_water_oz(current_user.user_id, day_prefix)

    slot_totals = {"Breakfast": 0, "Lunch": 0, "Dinner": 0, "Snacks": 0}
    ledger_rows = []
    for e in entries:
        slot = e.meal_slot if e.meal_slot in slot_totals else ("Snacks" if e.mode == "snack" else "Dinner")
        slot_totals[slot] += e.calories
        opts = _parse_swap_options(e.swap_options_json)
        clean_swap = (e.micro_swap or "").replace("Next time: ", "").replace("Next time:", "").strip()
        ledger_rows.append({"entry": e, "slot": slot, "clean_swap": clean_swap, "swap_options": opts})

    start_7d_iso = (datetime.utcnow() - timedelta(days=7)).isoformat(timespec="seconds")
    entries_7d = list_entries_since(current_user.user_id, start_7d_iso)
    by_day: dict[str, int] = {}
    for e in entries_7d:
        d = (e.logged_at or "")[:10]
        if d:
            by_day[d] = by_day.get(d, 0) + int(e.calories or 0)

    daily_target = int(budget["daily_budget"])
    banked_budget = 0
    trend_7d = []
    for offset in range(6, -1, -1):
        d = (datetime.utcnow() - timedelta(days=offset)).strftime("%Y-%m-%d")
        cal = by_day.get(d, 0)
        if cal > 0:
            banked_budget += daily_target - cal
        trend_7d.append({"date": d[5:], "calories": cal, "budget": daily_target})

    start_21d_iso = (datetime.utcnow() - timedelta(days=21)).isoformat(timespec="seconds")
    weight_logs = list_weight_logs_since(current_user.user_id, start_21d_iso)
    weight_series = compute_smoothed_weight_series(weight_logs, window=7)
    latest_smooth_lb = weight_series[-1]["smooth"] if weight_series else round(profile.weight_lb, 1)
    weight_delta_lb = (
        round(weight_series[-1]["smooth"] - weight_series[0]["smooth"], 1)
        if len(weight_series) >= 2
        else 0.0
    )

    recent_meals = _build_recent_meals(current_user.user_id, limit=12)
    next_time_popup = session.pop("last_lock_popup", None)

    return render_template(
        "dashboard.html",
        profile=profile,
        budget=budget,
        spent=spent,
        remaining=budget["daily_budget"] - spent,
        protein_logged=protein_logged,
        water_oz=water_oz,
        water_goal_oz=WATER_GOAL_OZ,
        slot_totals=slot_totals,
        ledger_rows=ledger_rows,
        entries=entries,
        recent_meals=recent_meals,
        next_time_popup=next_time_popup,
        banked_budget=banked_budget,
        trend_7d=trend_7d,
        weight_series=weight_series,
        latest_smooth_lb=latest_smooth_lb,
        weight_delta_lb=weight_delta_lb,
        has_places=bool(os.getenv("GOOGLE_PLACES_API_KEY")),
        has_openai=bool(os.getenv("OPENAI_API_KEY")),
    )


@app.route("/dashboard")
@login_required
def dashboard_redirect():
    return redirect(url_for("dashboard"))


@app.route("/log/water", methods=["POST"])
@login_required
def log_water():
    action = (request.form.get("action") or "add").strip()
    day_prefix = datetime.utcnow().strftime("%Y-%m-%d")
    if action == "undo":
        undo_last_water_log(current_user.user_id, day_prefix)
        flash("Undid last water entry.", "ok")
        return redirect(url_for("dashboard"))
    try:
        oz = max(1, min(64, int(request.form.get("oz", 8))))
    except ValueError:
        oz = 8
    add_water_log(current_user.user_id, oz)
    flash(f"Logged +{oz} oz water.", "ok")
    return redirect(url_for("dashboard"))


@app.route("/log/weight", methods=["POST"])
@login_required
def log_weight():
    try:
        weight_lb = float(request.form.get("weight_lb", ""))
    except ValueError:
        flash("Enter a valid weight in lb.", "error")
        return redirect(url_for("dashboard"))

    if not (70.0 <= weight_lb <= 600.0):
        flash("Weight must be between 70 and 600 lb.", "error")
        return redirect(url_for("dashboard"))

    add_weight_log(current_user.user_id, weight_lb)
    profile = load_profile(current_user.user_id)
    profile.weight_lb = round(weight_lb, 1)
    save_profile(current_user.user_id, profile)
    flash(f"Logged {weight_lb:.1f} lb (7-day trend updated).", "ok")
    return redirect(url_for("dashboard"))


@app.route("/recap")
@login_required
def weekly_recap():
    profile = load_profile(current_user.user_id)
    start_iso = (datetime.utcnow() - timedelta(days=7)).isoformat(timespec="seconds")
    entries = list_entries_since(current_user.user_id, start_iso)
    recap = generate_weekly_recap(entries, profile)
    return render_template(
        "recap.html",
        recap=recap,
        entry_count=len(entries),
        start_date=start_iso[:10],
    )


@app.route("/onboarding", methods=["GET", "POST"])
@login_required
def onboarding():
    profile = load_profile(current_user.user_id)
    if request.method == "POST":
        dislikes_raw = request.form.get("dislikes_csv") or ""
        profile.age = int(request.form.get("age", 39))
        profile.height_in = float(request.form.get("height_in", 67))
        profile.weight_lb = float(request.form.get("weight_lb", 190))
        profile.sex = request.form.get("sex", "male")
        profile.activity_multiplier = float(request.form.get("activity_multiplier", 1.2))
        profile.goal_pace_lb_week = float(request.form.get("goal_pace_lb_week", 0.75))
        profile.daily_steps_band = request.form.get("daily_steps_band", "desk_under_4k")
        profile.eating_rhythm = request.form.get("eating_rhythm", "3_meals_snacks")
        profile.budget_style = request.form.get("budget_style", "weekly_smoothed")
        profile.dislikes = [d.strip() for d in dislikes_raw.split(",") if d.strip()]
        profile.guardrail_notes = (request.form.get("guardrail_notes") or "").strip()
        profile.onboarding_complete = True

        save_profile(current_user.user_id, profile)
        flash("Profile saved. Your budget and swap engine are calibrated.", "ok")
        return redirect(url_for("dashboard"))

    return render_template("onboarding.html", profile=profile)


@app.route("/api/places")
@login_required
def api_places():
    try:
        lat = float(request.args.get("lat", ""))
        lng = float(request.args.get("lng", ""))
    except ValueError:
        return jsonify({"places": [], "error": "Invalid lat/lng"}), 400

    try:
        return jsonify({"places": nearby_restaurants(lat, lng)})
    except Exception as exc:
        app.logger.error("Places lookup failed: %s", exc)
        return jsonify({"places": [], "error": str(exc)}), 502


@app.route("/api/foods/search")
@login_required
def api_foods_search():
    q = (request.args.get("q") or "").strip()
    if len(q) < 2:
        return jsonify({"items": []})
    try:
        items = search_food_catalog(q, limit=6)
        return jsonify({"items": items})
    except Exception as exc:
        app.logger.error("AI food search failed: %s", exc)
        return jsonify({"items": [], "error": str(exc)}), 502


@app.route("/api/foods/dump", methods=["POST"])
@login_required
def api_foods_dump():
    payload = request.get_json(silent=True) or {}
    text = (payload.get("text") or "").strip()
    if not text:
        return jsonify({"error": "Type a quick meal line first."}), 400
    return jsonify(parse_natural_dump(text))


@app.route("/api/foods/components", methods=["POST"])
@login_required
def api_foods_components():
    payload = request.get_json(silent=True) or {}
    name = (payload.get("name") or "").strip()
    if not name:
        return jsonify({"components": []})

    cache_key = " ".join(name.lower().split())
    cached = _cache_get(_COMPONENT_CACHE, cache_key)
    if cached is not None:
        return jsonify({"components": cached})

    fallback = (
        DEFAULT_PARM_COMPONENTS
        if ("parm" in cache_key or "parmesan" in cache_key)
        else DEFAULT_BURRITO_COMPONENTS
    )

    if not os.getenv("OPENAI_API_KEY", "").strip():
        return jsonify({"components": fallback})

    try:
        client = OpenAI()
        model = os.getenv("OPENAI_TEXT_MODEL", os.getenv("OPENAI_VISION_MODEL", "gpt-4o-mini"))
        response = client.responses.create(
            model=model,
            input=[
                {
                    "role": "system",
                    "content": (
                        "Given a composite food or meal (like a breakfast burrito, chicken parm, bowl, sandwich, or taco), "
                        "return 6-8 concise selectable components/add-ons with realistic serving sizes, "
                        "calories, and macros. Mark the 2-3 base items with default_selected=true."
                    ),
                },
                {"role": "user", "content": f"Food: {name}"},
            ],
            text={
                "format": {
                    "type": "json_schema",
                    "name": "food_components",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "components": {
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
                                        "default_selected": {"type": "boolean"},
                                    },
                                    "required": [
                                        "name",
                                        "serving",
                                        "calories",
                                        "protein_g",
                                        "carbs_g",
                                        "fat_g",
                                        "default_selected",
                                    ],
                                },
                            }
                        },
                        "required": ["components"],
                    },
                }
            },
        )
        components = (json.loads(response.output_text) or {}).get("components") or fallback
        _cache_set(_COMPONENT_CACHE, cache_key, components)
        return jsonify({"components": components})
    except Exception as exc:
        app.logger.warning("Component lookup failed for %s: %s", name, exc)
        return jsonify({"components": fallback})


@app.route("/api/foods/swaps", methods=["POST"])
@login_required
def api_foods_swaps():
    payload = request.get_json(silent=True) or {}
    name = (payload.get("name") or "").strip()
    calories = max(0, int(payload.get("calories") or 0))
    protein_g = max(0.0, float(payload.get("protein_g") or 0.0))
    qty = max(0.5, float(payload.get("qty") or 1.0))
    if not name or calories <= 0:
        return jsonify({"options": []})
    options = generate_item_swaps(name, calories, protein_g, qty=qty)
    return jsonify({"options": options})


@app.route("/api/foods/nudge", methods=["POST"])
@login_required
def api_foods_nudge():
    payload = request.get_json(silent=True) or {}
    name = (payload.get("name") or "").strip()
    meal_slot = (payload.get("meal_slot") or "Breakfast").strip()
    if not name:
        return jsonify({"nudge": None})

    today_prefix = datetime.utcnow().strftime("%Y-%m-%d")
    start_iso = (datetime.utcnow() - timedelta(days=3)).isoformat(timespec="seconds")
    recent_entries = list_entries_since(current_user.user_id, start_iso)
    nudge = detect_yesterday_chain_nudge(recent_entries, name, meal_slot, today_prefix)
    return jsonify({"nudge": nudge})


@app.route("/api/foods/estimate", methods=["POST"])
@login_required
def api_foods_estimate():
    payload = request.get_json(silent=True) or {}
    name = (payload.get("name") or "").strip()
    serving = (payload.get("serving") or "1 serving").strip()
    if not name:
        return jsonify({"error": "Ingredient name is required."}), 400

    cache_key = f"{name.lower()}|{serving.lower()}"
    cached = _cache_get(_ESTIMATE_CACHE, cache_key)
    if cached is not None:
        return jsonify(cached)

    if not os.getenv("OPENAI_API_KEY", "").strip():
        return jsonify({"error": "OPENAI_API_KEY is not configured."}), 400

    client = OpenAI()
    model = os.getenv("OPENAI_TEXT_MODEL", os.getenv("OPENAI_VISION_MODEL", "gpt-4o-mini"))
    response = client.responses.create(
        model=model,
        input=[
            {
                "role": "system",
                "content": "Estimate realistic calories and macros for one serving of a food or ingredient.",
            },
            {"role": "user", "content": f"Item: {name} | Serving: {serving}"},
        ],
        text={
            "format": {
                "type": "json_schema",
                "name": "ingredient_estimate",
                "strict": True,
                "schema": {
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
            }
        },
    )
    parsed = json.loads(response.output_text)
    _cache_set(_ESTIMATE_CACHE, cache_key, parsed)
    return jsonify(parsed)


@app.route("/api/vision/analyze", methods=["POST"])
@login_required
def api_vision_analyze():
    mode = request.form.get("mode", "plate")
    venue_name = (request.form.get("venue_name") or "").strip()
    upload = request.files.get("photo")
    if not upload or not upload.filename:
        return jsonify({"error": "Choose a photo first."}), 400

    profile = load_profile(current_user.user_id)
    try:
        analysis = analyze_meal_image(
            image_bytes=upload.read(),
            mime_type=upload.mimetype or "image/jpeg",
            mode=mode,
            profile=profile,
            venue_name=venue_name,
        )
    except Exception as exc:
        app.logger.error("Vision analysis failed: %s", exc)
        return jsonify({"error": f"Vision analysis failed: {exc}"}), 502

    return jsonify(analysis.model_dump())


@app.route("/log/custom", methods=["POST"])
@login_required
def log_custom():
    payload = request.get_json(silent=True) or request.form
    title = (payload.get("title") or "Custom Meal").strip()
    venue_name = (payload.get("venue_name") or "").strip()
    mode = payload.get("mode") or "plate"
    meal_slot = (payload.get("meal_slot") or "Dinner").strip()
    micro_swap = (payload.get("micro_swap") or "").strip()
    saved_next = int(payload.get("saved_calories_next_time") or 0)

    raw_options = payload.get("swap_options_json") or payload.get("swap_options") or "[]"
    swap_options_json = raw_options if isinstance(raw_options, str) else json.dumps(raw_options)

    raw_items = payload.get("ingredients")
    items = json.loads(raw_items or "[]") if isinstance(raw_items, str) else (raw_items or [])

    total_cal = 0
    total_protein = 0.0
    for ing in items:
        qty = float(ing.get("qty", 1.0))
        total_cal += round(float(ing.get("calories", 0)) * qty)
        total_protein += float(ing.get("protein_g", 0.0)) * qty

    if not items:
        total_cal = max(0, int(payload.get("calories") or 0))
        total_protein = max(0.0, float(payload.get("protein_g") or 0.0))

    first_qty = (
        float(items[0].get("qty", 1.0))
        if len(items) == 1
        else max(1.0, float(payload.get("qty", 1.0) or 1.0))
    )
    opts = _parse_swap_options(swap_options_json)
    if not opts and total_cal > 0:
        opts = generate_item_swaps(title, total_cal, round(total_protein, 1), qty=first_qty)
        swap_options_json = json.dumps(opts)
        if opts and not micro_swap:
            micro_swap = opts[0].get("detail", "")
        if opts and not saved_next:
            saved_next = max(int(o.get("saved_calories") or 0) for o in opts)

    entry = LoggedEntry(
        entry_id=str(uuid4()),
        mode=mode,
        meal_slot=meal_slot,
        venue_name=venue_name,
        name=title,
        calories=total_cal,
        protein_g=round(total_protein, 1),
        micro_swap=micro_swap,
        swap_options_json=swap_options_json,
        saved_calories_next_time=saved_next,
        locked_at_log=True,
    )
    add_meal_entry(current_user.user_id, entry)
    _set_next_time_popup(entry)
    if request.is_json:
        return jsonify({"ok": True, "calories": entry.calories, "redirect": url_for("dashboard")})
    flash(f"Logged {entry.name} ({entry.calories} kcal, finalized).", "ok")
    return redirect(url_for("dashboard"))


@app.route("/log/recent", methods=["POST"])
@login_required
def log_recent():
    name = (request.form.get("name") or "Recent Meal").strip()
    meal_slot = (request.form.get("meal_slot") or "Dinner").strip()
    venue_name = (request.form.get("venue_name") or "").strip()
    micro_swap = (request.form.get("micro_swap") or "").strip()
    swap_options_json = (request.form.get("swap_options_json") or "[]").strip() or "[]"
    try:
        servings = max(0.5, float(request.form.get("servings", 1.0)))
    except ValueError:
        servings = 1.0
    try:
        base_cal = max(0, int(request.form.get("calories", 0)))
    except ValueError:
        base_cal = 0
    try:
        base_protein = max(0.0, float(request.form.get("protein_g", 0.0)))
    except ValueError:
        base_protein = 0.0
    try:
        saved_next = max(0, int(request.form.get("saved_calories_next_time", 0)))
    except ValueError:
        saved_next = 0

    entry = LoggedEntry(
        entry_id=str(uuid4()),
        mode="recent",
        meal_slot=meal_slot,
        venue_name=venue_name,
        name=name if servings == 1.0 else f"{name} ({servings:g}x)",
        calories=round(base_cal * servings),
        protein_g=round(base_protein * servings, 1),
        micro_swap=micro_swap,
        swap_options_json=swap_options_json,
        saved_calories_next_time=saved_next,
        locked_at_log=True,
    )
    add_meal_entry(current_user.user_id, entry)
    _set_next_time_popup(entry)
    flash(f"Re-logged {entry.name} ({entry.calories} kcal, finalized).", "ok")
    return redirect(url_for("dashboard"))


if __name__ == "__main__":
    app.run(debug=True, port=5000)