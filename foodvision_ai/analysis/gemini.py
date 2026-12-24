"""Asks Gemini what is on the plate, using the photo itself."""

import base64
import io
import json
from typing import Any, Dict, List

import requests
from PIL import Image

URL = "https://generativelanguage.googleapis.com/v1beta/interactions"
PER_100G = ("kcal_per_100g", "protein_per_100g", "carbs_per_100g", "fat_per_100g")
_NUMBERS = ("grams", "grams_low", "grams_high", *PER_100G)

PROMPT = (
    "Identify what is being eaten or drunk in this photo and estimate how much of it there is. "
    "List separately served foods as separate items, but keep one cooked dish as one item. "
    "Include sauces, dressings, butter and visible oil as items when they are not part of a dish. "
    "Estimate the edible weight in grams as served, using plates, cutlery and hands for scale. "
    "grams_low and grams_high should be a range you are about 80% sure of. "
    "search_query is a short English description in the wording of the USDA food database, including the cooking state. "
    "The per-100 g values are your best estimate for the food as served. "
    "If there is no food or drink, set is_food to false and return no items."
)

SCHEMA = {
    "type": "object",
    "properties": {
        "is_food": {"type": "boolean"},
        "dish_name": {"type": "string"},
        "description": {"type": "string", "description": "One sentence about the meal"},
        "cuisine": {"type": "string"},
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "search_query": {"type": "string"},
                    **{n: {"type": "number"} for n in _NUMBERS},
                },
                "required": ["name", "search_query", *_NUMBERS],
            },
        },
    },
    "required": ["is_food", "dish_name", "description", "cuisine", "items"],
}


class AnalysisError(Exception):
    """The photo could not be analysed. Callers must report this, not substitute values."""


def _valid(item: Dict[str, Any]) -> bool:
    try:
        return (
            1 <= item["grams"] <= 3000
            and 0 <= item["kcal_per_100g"] <= 900
            and all(0 <= item[k] <= 100 for k in PER_100G[1:])
            and 0 <= item["grams_low"] <= item["grams"] <= item["grams_high"]
        )
    except (KeyError, TypeError):
        return False


def parse(response: Dict[str, Any]) -> Dict[str, Any]:
    outputs = [s for s in response.get("steps", []) if s.get("type") == "model_output"]
    text = "".join(
        c.get("text", "") for c in (outputs[-1].get("content", []) if outputs else [])
    )
    if not text:
        raise AnalysisError("Gemini gave no answer for this photo")
    try:
        answer = json.loads(text)
    except ValueError as error:
        raise AnalysisError("Gemini's answer was not valid JSON") from error
    if not isinstance(answer, dict) or not answer.get("is_food"):
        raise AnalysisError("No food found in this photo")
    items: List[Dict[str, Any]] = [i for i in answer.get("items", []) if _valid(i)]
    if not items:
        raise AnalysisError("No food could be measured in this photo")
    return {**answer, "items": items}


def analyse(
    image: Image.Image, api_key: str, model: str, hints: List[str] = ()
) -> Dict[str, Any]:
    if not api_key:
        raise AnalysisError("GEMINI_API_KEY is not set")
    copy = image.convert("RGB")
    copy.thumbnail((1536, 1536))
    buffer = io.BytesIO()
    copy.save(buffer, "JPEG", quality=88)
    prompt = PROMPT
    if hints:
        prompt += f"\nA smaller model suggested these ingredients; trust the photo over them: {', '.join(hints)}"
    body = {
        "model": model,
        "store": False,
        "input": [
            {"type": "text", "text": prompt},
            {
                "type": "image",
                "data": base64.b64encode(buffer.getvalue()).decode(),
                "mime_type": "image/jpeg",
            },
        ],
        "response_format": {
            "type": "text",
            "mime_type": "application/json",
            "schema": SCHEMA,
        },
    }
    try:
        reply = requests.post(
            URL,
            json=body,
            headers={"x-goog-api-key": api_key, "Api-Revision": "2026-05-20"},
            timeout=120,
        )
    except requests.RequestException as error:
        raise AnalysisError("Could not reach Gemini") from error
    if reply.status_code != 200:
        raise AnalysisError(f"Gemini returned HTTP {reply.status_code}")
    return parse(reply.json())
