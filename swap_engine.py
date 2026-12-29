# swap_engine.py
from models import UserProfile

CHIPOTLE_BURRITO_MENU = {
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

SNACK_CATALOG = {
    "028400064057": {"name": "Doritos Nacho Cheese (1 oz)", "calories": 140, "protein_g": 2.0, "craving": "crunchy_salty"},
    "oreo_double": {"name": "Oreo Double Stuf (2 cookies)", "calories": 140, "protein_g": 1.0, "craving": "sweet"},
}

def score_chipotle_checklist(selected_items: dict[str, str]) -> tuple[int, str, int]:
    """
    selected_items maps ingredient -> 'none' | 'light' | 'normal' | 'extra'
    """
    scale = {"none": 0.0, "light": 0.5, "normal": 1.0, "extra": 1.5}
    total = 0
    for item, portion in selected_items.items():
        base_cal = CHIPOTLE_BURRITO_MENU.get(item, 0)
        total += round(base_cal * scale.get(portion, 1.0))

    savings = 0
    tips = []
    if selected_items.get("Queso Blanco", "none") != "none":
        savings += round(CHIPOTLE_BURRITO_MENU["Queso Blanco"] * scale[selected_items["Queso Blanco"]])
        tips.append("drop queso")
    if selected_items.get("Sour Cream") == "normal":
        savings += 105
        tips.append("ask for light sour cream")
    if not tips:
        tips.append("keep Fajita Veggies + salsa for volume")

    suggestion = f"Next time at Chipotle: {' and '.join(tips)} (same burrito anchor)."
    return total, suggestion, savings

def suggest_snack_swap(snack_key: str, servings: float, profile: UserProfile) -> tuple[int, float, str]:
    item = SNACK_CATALOG.get(snack_key, {"name": "Custom Snack", "calories": 180, "protein_g": 2.0, "craving": "crunchy_salty"})
    calories = round(item["calories"] * servings)
    protein = round(item["protein_g"] * servings, 1)

    if item["craving"] == "crunchy_salty":
        swap = "Next time try protein/air-popped crunch with the same salt hit (saves ~40-80 cal or adds ~15g protein)."
    else:
        swap = "Next time portion into a small bowl or swap to a lighter cookie/Greek-yogurt pairing."

    if "dairy" in [d.lower() for d in profile.dislikes] and "yogurt" in swap.lower():
        swap = "Next time try dark-chocolate squares or portioned fruit/nut mix (dairy-free)."

    return calories, protein, swap