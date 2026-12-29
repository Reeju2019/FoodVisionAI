"""Turns detected items into meal totals, keeping track of where each number came from."""

from typing import Any, Dict, List

from .nutrition_db import MACROS, NutritionDatabase


def meal_nutrition(
    items: List[Dict[str, Any]], database: NutritionDatabase, skipped: int = 0
) -> Dict[str, Any]:
    rows, totals, low, high = [], dict.fromkeys(MACROS, 0.0), 0.0, 0.0
    for item in items:
        estimate = {m: item[f"{m}_per_100g"] for m in MACROS}
        query = item.get("search_query") or item["name"]
        food = database.match(query, estimate)
        per_100g = {m: food.per_100g[m] for m in MACROS} if food else estimate
        amounts = {m: per_100g[m] * item["grams"] / 100 for m in MACROS}
        for m in MACROS:
            totals[m] += amounts[m]
        low += per_100g["kcal"] * item["grams_low"] / 100
        high += per_100g["kcal"] * item["grams_high"] / 100
        rows.append(
            {
                "name": item["name"],
                "grams": item["grams"],
                **{m: round(v, 1) for m, v in amounts.items()},
                "source": "usda" if food else "ai_estimate",
                "usda_name": food.name if food else None,
                "fdc_id": food.fdc_id if food else None,
            }
        )
    portion = f"{round(sum(i['grams'] for i in items))} g (estimated from the photo)"
    if skipped == 1:
        portion += ". 1 food is missing here: Gemini's answer about it was not usable."
    elif skipped:
        portion += f". {skipped} foods are missing here: Gemini's answer about them was not usable."
    return {
        "calories": round(totals["kcal"]),
        "protein_g": round(totals["protein"], 1),
        "carbs_g": round(totals["carbs"], 1),
        "fat_g": round(totals["fat"], 1),
        "calories_low": round(low),
        "calories_high": round(high),
        "portion_size": portion,
        "items": rows,
        "lookup_method": (
            "usda"
            if all(r["source"] == "usda" for r in rows)
            else (
                "ai_estimate"
                if not any(r["source"] == "usda" for r in rows)
                else "usda_and_ai_estimate"
            )
        ),
        "data_source": (
            "USDA FoodData Central"
            if any(r["source"] == "usda" for r in rows)
            else "AI estimate"
        ),
    }
