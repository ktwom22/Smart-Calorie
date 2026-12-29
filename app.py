import os
from datetime import datetime
from dotenv import load_dotenv
from flask import Flask, flash, jsonify, redirect, render_template, request, url_for
from flask_login import LoginManager, current_user, login_required, login_user, logout_user
from werkzeug.security import check_password_hash, generate_password_hash

from models import MealEntry, Profile, User, db
from services import analyze_meal_image, compute_budget, nearby_restaurants

load_dotenv()

app = Flask(__name__)
app.config["SECRET_KEY"] = os.getenv("FLASK_SECRET_KEY", "dev-change-me")
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///calorie_swap.db"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024

db.init_app(app)
login_manager = LoginManager(app)
login_manager.login_view = "auth"

CHIPOTLE_ITEMS = {
    "Flour Tortilla": 320,
    "Chicken": 180,
    "Steak": 150,
    "White Rice": 210,
    "Brown Rice": 210,
    "Black Beans": 130,
    "Queso Blanco": 190,
    "Sour Cream": 210,
    "Cheese": 100,
    "Guacamole": 230,
    "Fajita Veggies": 20,
    "Fresh Tomato Salsa": 25,
}

SNACKS = {
    "028400064057": ("Doritos Nacho Cheese (1 oz)", 140, 2.0),
    "044000032029": ("Oreo Double Stuf (2 cookies)", 140, 1.0),
}


@login_manager.user_loader
def load_user(user_id: str):
    return User.query.get(int(user_id))


with app.app_context():
    db.create_all()


@app.route("/auth", methods=["GET", "POST"])
def auth():
    if current_user.is_authenticated:
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        action = request.form.get("action", "login")
        email = (request.form.get("email") or "").strip().lower()
        password = request.form.get("password") or ""

        if action == "register":
            if User.query.filter_by(email=email).first():
                flash("Account already exists for that email.", "error")
                return redirect(url_for("auth"))
            user = User(email=email, password_hash=generate_password_hash(password))
            user.profile = Profile()
            db.session.add(user)
            db.session.commit()
            login_user(user)
            return redirect(url_for("onboarding"))

        user = User.query.filter_by(email=email).first()
        if not user or not check_password_hash(user.password_hash, password):
            flash("Invalid email or password.", "error")
            return redirect(url_for("auth"))
        login_user(user, remember=True)
        if not user.profile or not user.profile.onboarding_complete:
            return redirect(url_for("onboarding"))
        return redirect(url_for("dashboard"))

    return render_template("auth.html")


@app.route("/logout", methods=["POST"])
@login_required
def logout():
    logout_user()
    return redirect(url_for("auth"))


@app.route("/onboarding", methods=["GET", "POST"])
@login_required
def onboarding():
    profile = current_user.profile or Profile(user_id=current_user.id)
    if request.method == "POST":
        profile.age = int(request.form.get("age", 39))
        profile.height_in = float(request.form.get("height_in", 67))
        profile.weight_lb = float(request.form.get("weight_lb", 190))
        profile.sex = request.form.get("sex", "male")
        profile.activity_multiplier = float(request.form.get("activity_multiplier", 1.2))
        profile.goal_pace_lb_week = float(request.form.get("goal_pace_lb_week", 0.75))
        profile.daily_steps_band = request.form.get("daily_steps_band", "desk_under_4k")
        profile.eating_rhythm = request.form.get("eating_rhythm", "3_meals_snacks")
        profile.budget_style = request.form.get("budget_style", "weekly_smoothed")
        profile.dislikes_csv = (request.form.get("dislikes_csv") or "").strip()
        profile.guardrail_notes = (request.form.get("guardrail_notes") or "").strip()
        profile.onboarding_complete = True
        db.session.add(profile)
        db.session.commit()
        flash("Profile saved. Your budget and swap engine are calibrated.", "ok")
        return redirect(url_for("dashboard"))

    return render_template("onboarding.html", profile=profile)


@app.route("/")
@login_required
def dashboard():
    profile = current_user.profile
    if not profile or not profile.onboarding_complete:
        return redirect(url_for("onboarding"))

    budget = compute_budget(profile)
    start_of_day = datetime.utcnow().replace(hour=0, minute=0, second=0, microsecond=0)
    entries = (
        MealEntry.query.filter(MealEntry.user_id == current_user.id, MealEntry.created_at >= start_of_day)
        .order_by(MealEntry.created_at.desc())
        .all()
    )
    spent = sum(e.calories for e in entries)
    return render_template(
        "dashboard.html",
        profile=profile,
        budget=budget,
        spent=spent,
        remaining=budget["daily_budget"] - spent,
        entries=entries,
        chipotle_items=CHIPOTLE_ITEMS,
        snacks=SNACKS,
        has_places=bool(os.getenv("GOOGLE_PLACES_API_KEY")),
        has_openai=bool(os.getenv("OPENAI_API_KEY")),
    )


@app.route("/api/places")
@login_required
def api_places():
    lat = float(request.args.get("lat", 0))
    lng = float(request.args.get("lng", 0))
    try:
        return jsonify({"places": nearby_restaurants(lat, lng)})
    except Exception as exc:
        return jsonify({"places": [], "error": str(exc)}), 502


@app.route("/log/vision", methods=["POST"])
@login_required
def log_vision():
    mode = request.form.get("mode", "plate")
    venue_name = (request.form.get("venue_name") or "").strip()
    upload = request.files.get("photo")
    if not upload or not upload.filename:
        flash("Choose a photo first.", "error")
        return redirect(url_for("dashboard"))

    analysis = analyze_meal_image(
        image_bytes=upload.read(),
        mime_type=upload.mimetype or "image/jpeg",
        mode=mode,
        profile=current_user.profile,
        venue_name=venue_name,
    )
    entry = MealEntry(
        user_id=current_user.id,
        mode=mode,
        venue_name=venue_name,
        title=analysis.title,
        calories=analysis.calories,
        protein_g=analysis.protein_g,
        micro_swap=analysis.micro_swap,
        saved_next_time=analysis.estimated_savings_next_time,
        locked_at_log=True,
    )
    db.session.add(entry)
    db.session.commit()
    flash(f"Logged {entry.title} ({entry.calories} kcal, locked).", "ok")
    return redirect(url_for("dashboard"))


@app.route("/log/chipotle", methods=["POST"])
@login_required
def log_chipotle():
    scales = {"none": 0.0, "light": 0.5, "normal": 1.0, "extra": 1.5}
    total = 0
    for item, base_cal in CHIPOTLE_ITEMS.items():
        portion = request.form.get(f"p_{item}", "none")
        total += round(base_cal * scales.get(portion, 1.0))

    queso = request.form.get("p_Queso Blanco", "none")
    sour = request.form.get("p_Sour Cream", "none")
    savings = (190 if queso != "none" else 0) + (105 if sour == "normal" else 0)
    swap = "Next time: drop queso and ask for light sour cream; keep your tortilla & protein anchor."

    db.session.add(
        MealEntry(
            user_id=current_user.id,
            mode="restaurant",
            venue_name="Chipotle",
            title="Chipotle Burrito (checklist)",
            calories=total,
            micro_swap=swap,
            saved_next_time=savings,
            locked_at_log=True,
        )
    )
    db.session.commit()
    return redirect(url_for("dashboard"))


@app.route("/log/snack", methods=["POST"])
@login_required
def log_snack():
    code_or_name = (request.form.get("snack_query") or "").strip()
    servings = float(request.form.get("servings", 1.0))
    if code_or_name in SNACKS:
        label, base_cal, protein = SNACKS[code_or_name]
    else:
        label, base_cal, protein = (code_or_name or "Snack"), int(request.form.get("fallback_cal", 160)), 2.0

    db.session.add(
        MealEntry(
            user_id=current_user.id,
            mode="snack",
            title=f"{label} ({servings:g}x)",
            calories=round(base_cal * servings),
            protein_g=round(protein * servings, 1),
            micro_swap="Pair with a protein side or pre-portion before sitting down.",
            locked_at_log=True,
        )
    )
    db.session.commit()
    return redirect(url_for("dashboard"))


if __name__ == "__main__":
    app.run(debug=True, port=5000)