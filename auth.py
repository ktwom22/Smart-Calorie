from __future__ import annotations

from typing import Optional
from urllib.parse import urljoin, urlparse

from flask import Blueprint, flash, redirect, render_template, request, url_for
from flask_login import current_user, login_required, login_user, logout_user
from werkzeug.security import check_password_hash, generate_password_hash

from models import create_user, get_user_by_email, load_profile

auth_bp = Blueprint("auth", __name__)


def _is_safe_next_url(target: Optional[str]) -> bool:
    if not target:
        return False
    ref_url = urlparse(request.host_url)
    test_url = urlparse(urljoin(request.host_url, target))
    return test_url.scheme in ("http", "https") and ref_url.netloc == test_url.netloc


@auth_bp.route("/auth", methods=["GET", "POST"])
def auth():
    if current_user.is_authenticated:
        profile = load_profile(current_user.user_id)
        if not profile.onboarding_complete:
            return redirect(url_for("onboarding"))
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        action = (request.form.get("action") or "login").strip().lower()
        email = (request.form.get("email") or "").strip().lower()
        password = request.form.get("password") or ""
        next_url = request.args.get("next") or request.form.get("next")

        if not email or "@" not in email:
            flash("Enter a valid email address.", "error")
            return render_template("auth.html", next_url=next_url)

        if len(password) < 8:
            flash("Password must be at least 8 characters.", "error")
            return render_template("auth.html", next_url=next_url)

        if action == "register":
            if get_user_by_email(email):
                flash("An account with that email already exists.", "error")
                return render_template("auth.html", next_url=next_url)

            user = create_user(email, generate_password_hash(password))
            login_user(user)
            flash("Account created. Complete your calibration questionnaire next.", "ok")
            return redirect(url_for("onboarding"))

        user = get_user_by_email(email)
        if not user or not check_password_hash(user.password_hash, password):
            flash("Invalid email or password.", "error")
            return render_template("auth.html", next_url=next_url)

        login_user(user, remember=True)
        profile = load_profile(user.user_id)
        if not profile.onboarding_complete:
            return redirect(url_for("onboarding"))

        if _is_safe_next_url(next_url):
            return redirect(next_url)
        return redirect(url_for("dashboard"))

    return render_template("auth.html", next_url=request.args.get("next", ""))


@auth_bp.route("/logout", methods=["POST"])
@login_required
def logout():
    logout_user()
    flash("Signed out.", "ok")
    return redirect(url_for("auth.auth"))