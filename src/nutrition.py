from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class NutritionInfo:
    calories_kcal_per_100g: float
    carbs_g_per_100g: float | None = None
    protein_g_per_100g: float | None = None
    fat_g_per_100g: float | None = None
    fiber_g_per_100g: float | None = None


# Source: common nutrition tables (approximate). Adjust to your dataset/domain.
# Keys should match class folder names (lowercase recommended).
NUTRITION_DB: dict[str, NutritionInfo] = {
    "apple": NutritionInfo(calories_kcal_per_100g=52, carbs_g_per_100g=13.8, protein_g_per_100g=0.3, fat_g_per_100g=0.2, fiber_g_per_100g=2.4),
    "banana": NutritionInfo(calories_kcal_per_100g=89, carbs_g_per_100g=22.8, protein_g_per_100g=1.1, fat_g_per_100g=0.3, fiber_g_per_100g=2.6),
    "orange": NutritionInfo(calories_kcal_per_100g=47, carbs_g_per_100g=11.8, protein_g_per_100g=0.9, fat_g_per_100g=0.1, fiber_g_per_100g=2.4),
    "grapes": NutritionInfo(calories_kcal_per_100g=69, carbs_g_per_100g=18.1, protein_g_per_100g=0.7, fat_g_per_100g=0.2, fiber_g_per_100g=0.9),
    "mango": NutritionInfo(calories_kcal_per_100g=60, carbs_g_per_100g=15.0, protein_g_per_100g=0.8, fat_g_per_100g=0.4, fiber_g_per_100g=1.6),
    "pineapple": NutritionInfo(calories_kcal_per_100g=50, carbs_g_per_100g=13.1, protein_g_per_100g=0.5, fat_g_per_100g=0.1, fiber_g_per_100g=1.4),
    "strawberry": NutritionInfo(calories_kcal_per_100g=32, carbs_g_per_100g=7.7, protein_g_per_100g=0.7, fat_g_per_100g=0.3, fiber_g_per_100g=2.0),
    "watermelon": NutritionInfo(calories_kcal_per_100g=30, carbs_g_per_100g=7.6, protein_g_per_100g=0.6, fat_g_per_100g=0.2, fiber_g_per_100g=0.4),
}


def lookup_nutrition(class_name: str) -> NutritionInfo | None:
    return NUTRITION_DB.get(class_name.strip().lower())

