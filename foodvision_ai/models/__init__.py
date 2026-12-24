"""
AI Models package for FoodVisionAI

Contains the three core AI models:
- Vision Model: Food recognition and ingredient extraction
- Nutrition LLM: Nutritional value calculation
- Cuisine Classifier: Cuisine type identification
"""

from .cuisine_classifier import (
    CuisineClassification,
    CuisineClassifier,
    CuisineConfidenceLevel,
    CuisineResult,
    analyze_cuisine_from_vision,
)
from .nutrition_llm import (
    ConfidenceLevel,
    NutritionalValues,
    NutritionLLM,
    analyze_nutrition_from_vision,
)
from .vision_model import VisionModel, analyze_food_image

__all__ = [
    "VisionModel",
    "analyze_food_image",
    "NutritionLLM",
    "NutritionalValues",
    "ConfidenceLevel",
    "analyze_nutrition_from_vision",
    "CuisineClassifier",
    "CuisineResult",
    "CuisineClassification",
    "CuisineConfidenceLevel",
    "analyze_cuisine_from_vision",
]
