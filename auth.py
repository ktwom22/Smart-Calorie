from __future__ import annotations

from flask import Blueprint, flash, redirect, render_template, request, url_for
from flask_login import current_user, login_user, logout_user
from werkzeug.security import check_password_hash, generate_password_hash

from models import create_user, get_user_by_email, get_user_by_id

auth_bp = Blueprint("auth", __name__)


def _user_field(user, key: str, default=None):
    if user is None:
        return default
    if isinstance(user, dict):
        return user.get(key, default)
    return getattr(user, key, default)


@auth_bp.route("/auth", methods=["GET", "POST"])
def auth():
    if current_user.is_authenticated:
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        mode = (request.form.get("mode") or "login").strip().lower()
        email = (request.form.get("email") or "").strip().lower()
        password = request.form.get("password") or ""

        if not email or not password:
            flash("Email and password are required.", "error")
            return render_template("auth.html", mode=mode, email=email)

        if mode == "register":
            if get_user_by_email(email):
                flash("An account with that email already exists.", "error")
                return render_template("auth.html", mode="register", email=email)

            user_id = create_user(email, generate_password_hash(password))
            user_obj = get_user_by_id(user_id)
            if user_obj is not None:
                login_user(user_obj)
            flash("Account created.", "ok")
            return redirect(url_for("onboarding"))

        user = get_user_by_email(email)
        password_hash = _user_field(user, "password_hash")
        if not user or not password_hash or not check_password_hash(password_hash, password):
            flash("Invalid email or password.", "error")
            return render_template("auth.html", mode="login", email=email)

        user_id = _user_field(user, "user_id")
        user_obj = get_user_by_id(int(user_id)) if user_id is not None else None
        if user_obj is None:
            flash("Account could not be loaded.", "error")
            return render_template("auth.html", mode="login", email=email)

        login_user(user_obj)
        next_url = request.args.get("next") or url_for("dashboard")
        return redirect(next_url)

    return render_template("auth.html", mode="login", email="")


@auth_bp.route("/logout", methods=["POST", "GET"])
def logout():
    logout_user()
    flash("Signed out.", "ok")
    return redirect(url_for("auth.auth"))