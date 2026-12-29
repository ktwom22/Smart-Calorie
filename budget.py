from __future__ import annotations

from typing import Dict

from models import UserProfile


def estimate_daily_budget(profile: UserProfile) -> Dict[str, int]:
    weight_kg = profile.weight_lb * 0.45359237
    height_cm = profile.height_in * 2.54
    base = 10.0 * weight_kg + 6.25 * height_cm - 5.0 * profile.age
    bmr = base + 5.0 if profile.sex == "male" else base - 161.0

    step_bump = {
        "desk_under_4k": 0.0,
        "light_4k_8k": 0.05,
        "active_8k_plus": 0.12,
    }.get(profile.daily_steps_band, 0.0)

    tdee = bmr * (profile.activity_multiplier + step_bump)
    pace = getattr(profile, "goal_pace_lb_per_week", getattr(profile, "goal_pace_lb_week", 0.75))
    daily_deficit = (pace * 3500.0) / 7.0
    daily_budget = max(1200, round(tdee - daily_deficit))

    return {
        "bmr": round(bmr),
        "tdee": round(tdee),
        "daily_budget": daily_budget,
        "weekly_budget": daily_budget * 7,
    }