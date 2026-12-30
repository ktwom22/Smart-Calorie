from __future__ import annotations

import base64
import json
import os
from datetime import datetime, timedelta
from uuid import uuid4

import requests
from dotenv import load_dotenv
from flask import Flask, flash, jsonify, redirect, render_template, request, url_for
from flask_login import LoginManager, current_user, login_required
from openai import OpenAI

from auth import auth_bp
from budget import estimate_daily_budget
from models import (
    LoggedEntry,
    add_meal_entry,
    add_water_log,
    get_today_water_oz,
    get_user_by_id,
    init_db,
    list_entries_since,
    list_today_entries,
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
    search_food_catalog,
)

load_dotenv()

app = Flask(__name__)
app.config["SECRET_KEY"] = os.getenv("FLASK_SECRET_KEY", "dev-change-me")
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024

login_manager = LoginManager(app)
login_manager.login_view = "auth.auth"

app.register_blueprint(auth_bp)

SNACKS = {
    "028400064057": ("Doritos Nacho Cheese (1 oz)", 140, 2.0),
    "044000032029": ("Oreo Double Stuf (2 cookies)", 140, 1.0),
}

WATER_GOAL_OZ = 64

init_db()


@login_manager.user_loader
def load_user(user_id: str):
    return get_user_by_id(int(user_id))


def _parse_swap_options(raw_json: str) -> list:
    try:
        data = json.loads(raw_json or "[]")
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _default_snack_swaps(name: str, calories: int, protein_g: float) -> list:
    half_saved = max(0, calories // 2)
    return [
        {
            "tier": "Keep Anchor",
            "label": "Pre-portioned single serving",
            "detail": f"Pour {name} into a bowl instead of eating from the bag",
            "saved_calories": max(20, min(half_saved, 80)),
            "protein_delta_g": 0.0,
        },
        {
            "tier": "Smart Swap",
            "label": "Smaller portion",
            "detail": "Split the serving and save the rest for later",
            "saved_calories": max(40, min(half_saved, 140)),
            "protein_delta_g": round(max(0.0, 12.0 - protein_g), 1),
        },
    ]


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
        snacks=SNACKS,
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
        items = search_food_catalog(q, limit=8)
        return jsonify({"items": items})
    except Exception as exc:
        app.logger.error("AI food search failed: %s", exc)
        return jsonify({"items": [], "error": str(exc)}), 502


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
    return jsonify(json.loads(response.output_text))


@app.route("/api/barcode/lookup")
@login_required
def api_barcode_lookup():
    code = "".join(ch for ch in (request.args.get("code") or "") if ch.isdigit())
    if len(code) < 6:
        return jsonify({"found": False, "error": "Invalid barcode."}), 400

    if code in SNACKS:
        label, cal, protein = SNACKS[code]
        swaps = _default_snack_swaps(label, cal, protein)
        return jsonify({
            "found": True,
            "code": code,
            "name": label,
            "serving": "1 serving",
            "calories": cal,
            "protein_g": protein,
            "micro_swap": swaps[0]["detail"],
            "swap_options": swaps,
        })

    try:
        resp = requests.get(
            f"https://world.openfoodfacts.org/api/v2/product/{code}.json",
            headers={"User-Agent": "SwapBudget/1.0 (Railway)"},
            timeout=8,
        )
        if resp.ok:
            product = (resp.json() or {}).get("product") or {}
            name = (product.get("product_name") or product.get("product_name_en") or "").strip()
            brand = (product.get("brands") or "").split(",")[0].strip()
            nutr = product.get("nutriments") or {}
            kcal = nutr.get("energy-kcal_serving")
            protein = nutr.get("proteins_serving")
            serving_label = (product.get("serving_size") or "1 serving").strip()

            if kcal is None and nutr.get("energy-kcal_100g") is not None:
                kcal = nutr.get("energy-kcal_100g")
                serving_label = "100g"
                protein = nutr.get("proteins_100g")

            if name and kcal is not None:
                display_name = f"{brand} {name}".strip() if brand and brand.lower() not in name.lower() else name
                cal_int = max(0, int(round(float(kcal))))
                pro_val = round(float(protein or 0.0), 1)
                swaps = generate_item_swaps(display_name, cal_int, pro_val, qty=1.0) or _default_snack_swaps(
                    display_name, cal_int, pro_val
                )
                return jsonify({
                    "found": True,
                    "code": code,
                    "name": display_name,
                    "serving": serving_label,
                    "calories": cal_int,
                    "protein_g": pro_val,
                    "micro_swap": swaps[0]["detail"],
                    "swap_options": swaps,
                })
    except Exception as exc:
        app.logger.warning("OpenFoodFacts lookup failed for %s: %s", code, exc)

    if os.getenv("OPENAI_API_KEY", "").strip():
        try:
            items = search_food_catalog(f"UPC barcode {code}", limit=1)
            if items:
                top = items[0]
                return jsonify({
                    "found": True,
                    "code": code,
                    "name": top.get("name") or f"Barcode {code}",
                    "serving": top.get("serving") or "1 serving",
                    "calories": int(top.get("calories") or 0),
                    "protein_g": float(top.get("protein_g") or 0.0),
                    "micro_swap": top.get("micro_swap") or "",
                    "swap_options": top.get("swap_options") or [],
                })
        except Exception as exc:
            app.logger.warning("AI barcode lookup fallback failed for %s: %s", code, exc)

    return jsonify({"found": False, "code": code, "error": "Product not in database—enter name and kcal."})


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


@app.route("/api/decode-barcode", methods=["POST"])
@login_required
def api_decode_barcode():
    upload = request.files.get("photo")
    if not upload or not upload.filename:
        return jsonify({"code": "", "error": "No photo uploaded."}), 400

    if not os.getenv("OPENAI_API_KEY", "").strip():
        return jsonify({"code": "", "error": "Browser could not read barcode and OPENAI_API_KEY is not set."}), 400

    b64 = base64.b64encode(upload.read()).decode("utf-8")
    client = OpenAI()
    resp = client.responses.create(
        model=os.getenv("OPENAI_VISION_MODEL", "gpt-4o-mini"),
        input=[
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "Read only the UPC/EAN barcode digits in this image. Reply with digits only, or NONE."},
                    {"type": "input_image", "image_url": f"data:{upload.mimetype or 'image/jpeg'};base64,{b64}"},
                ],
            }
        ],
    )
    digits = "".join(ch for ch in (resp.output_text or "") if ch.isdigit())
    if len(digits) < 6:
        return jsonify({"code": "", "error": "No barcode digits found in photo."}), 422
    return jsonify({"code": digits})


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
    if request.is_json:
        return jsonify({"ok": True, "calories": entry.calories, "redirect": url_for("dashboard")})
    flash(f"Logged {entry.name} ({entry.calories} kcal, finalized).", "ok")
    return redirect(url_for("dashboard"))


@app.route("/log/snack", methods=["POST"])
@login_required
def log_snack():
    code_or_name = (request.form.get("snack_query") or "").strip()
    product_name = (request.form.get("product_name") or "").strip()
    meal_slot = (request.form.get("meal_slot") or "Snacks").strip()
    micro_swap = (request.form.get("micro_swap") or "").strip()
    swap_options_json = (request.form.get("swap_options_json") or "[]").strip() or "[]"
    try:
        servings = max(0.5, float(request.form.get("servings", 1.0)))
    except ValueError:
        servings = 1.0

    if code_or_name in SNACKS and not product_name:
        label, base_cal, protein = SNACKS[code_or_name]
    else:
        try:
            base_cal = max(0, int(request.form.get("fallback_cal", 160)))
        except ValueError:
            base_cal = 160
        try:
            protein = max(0.0, float(request.form.get("protein_g", 2.0)))
        except ValueError:
            protein = 2.0
        label = product_name or code_or_name or "Snack"

    opts = _parse_swap_options(swap_options_json)
    if not opts:
        opts = _default_snack_swaps(label, base_cal, protein)
        swap_options_json = json.dumps(opts)

    saved_next = max((int(o.get("saved_calories") or 0) for o in opts), default=60)

    entry = LoggedEntry(
        entry_id=str(uuid4()),
        mode="snack",
        meal_slot=meal_slot,
        name=f"{label} ({servings:g}x)",
        calories=round(base_cal * servings),
        protein_g=round(protein * servings, 1),
        micro_swap=micro_swap or "Pair with a protein side or pre-portion before sitting down.",
        swap_options_json=swap_options_json,
        saved_calories_next_time=saved_next,
        locked_at_log=True,
    )
    add_meal_entry(current_user.user_id, entry)
    flash(f"Logged {entry.name} ({entry.calories} kcal, finalized).", "ok")
    return redirect(url_for("dashboard"))


if __name__ == "__main__":
    app.run(debug=True, port=5000)