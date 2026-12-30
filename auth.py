from __future__ import annotations

from flask import Blueprint, flash, redirect, render_template, request, url_for
from flask_login import current_user, login_required, login_user, logout_user
from werkzeug.security import check_password_hash, generate_password_hash

from models import (
    AuthUser,
    create_user,
    get_user_by_email,
    get_user_by_id,
    load_profile,
)

auth_bp = Blueprint("auth", __name__)


def _row_val(row, key: str, default=None):
    if row is None:
        return default
    if isinstance(row, dict):
        return row.get(key, default)
    return getattr(row, key, default)


@auth_bp.route("/auth", methods=["GET", "POST"])
def auth():
    if current_user.is_authenticated:
        profile = load_profile(int(current_user.user_id))
        return redirect(url_for("dashboard" if profile.onboarding_complete else "onboarding"))

    if request.method == "POST":
        email = (request.form.get("email") or "").strip().lower()
        password = request.form.get("password") or ""
        raw_mode = (
            request.form.get("mode")
            or request.form.get("action")
            or request.form.get("intent")
            or "login"
        ).strip().lower()
        is_register = raw_mode in ("register", "signup", "sign_up", "create", "create_account")

        if not email or "@" not in email:
            flash("Enter a valid email address.", "error")
            return render_template("auth.html", mode="register" if is_register else "login")

        if len(password) < 6:
            flash("Password must be at least 6 characters.", "error")
            return render_template("auth.html", mode="register" if is_register else "login")

        if is_register:
            existing = get_user_by_email(email)
            if existing:
                # If the user already exists, verify password instead of bouncing endlessly.
                pw_hash = _row_val(existing, "password_hash", "")
                if pw_hash and check_password_hash(pw_hash, password):
                    uid = int(_row_val(existing, "user_id"))
                    user = get_user_by_id(uid) or AuthUser(user_id=uid, email=email, password_hash=pw_hash)
                    login_user(user, remember=True)
                    profile = load_profile(uid)
                    return redirect(url_for("dashboard" if profile.onboarding_complete else "onboarding"))
                flash("Account already exists. Try logging in.", "error")
                return render_template("auth.html", mode="login")

            pw_hash = generate_password_hash(password)
            uid = create_user(email, pw_hash)
            if not uid:
                flash("Could not create account. Check database connection.", "error")
                return render_template("auth.html", mode="register")

            user = get_user_by_id(uid) or AuthUser(user_id=uid, email=email, password_hash=pw_hash)
            login_user(user, remember=True)
            return redirect(url_for("onboarding"))

        # Login flow
        row = get_user_by_email(email)
        pw_hash = _row_val(row, "password_hash", "")
        if not row or not pw_hash or not check_password_hash(pw_hash, password):
            flash("Invalid email or password.", "error")
            return render_template("auth.html", mode="login")

        uid = int(_row_val(row, "user_id"))
        user = get_user_by_id(uid) or AuthUser(user_id=uid, email=email, password_hash=pw_hash)
        login_user(user, remember=True)
        profile = load_profile(uid)
        return redirect(url_for("dashboard" if profile.onboarding_complete else "onboarding"))

    return render_template("auth.html", mode=request.args.get("mode", "login"))


@auth_bp.route("/logout", methods=["GET", "POST"])
@login_required
def logout():
    logout_user()
    flash("Signed out.", "ok")
    return redirect(url_for("auth.auth"))