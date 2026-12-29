"""Tests for photo analysis and USDA lookup. No network, database or torch needed."""
import json

import pytest
from PIL import Image

from foodvision_ai.analysis import gemini
from foodvision_ai.analysis.nutrition import meal_nutrition
from foodvision_ai.analysis.nutrition_db import get_database

pytestmark = pytest.mark.unit


def item(name="Rice", query="rice, white, cooked", grams=200, kcal=130, protein=2.7, carbs=28, fat=0.3, **extra):
    return {"name": name, "search_query": query, "grams": grams, "grams_low": grams * 0.75, "grams_high": grams * 1.25,
            "kcal_per_100g": kcal, "protein_per_100g": protein, "carbs_per_100g": carbs, "fat_per_100g": fat, **extra}


def wrap(answer):
    text = answer if isinstance(answer, str) else json.dumps(answer)
    return {"steps": [{"type": "model_output", "content": [{"type": "text", "text": text}]}]}


@pytest.mark.parametrize("query,values,word", [
    ("rice, white, cooked", (130, 2.7, 28, 0.3), "rice"),
    ("chicken curry", (130, 10, 6, 7), "chicken curry"),
    ("pizza, cheese", (266, 11, 33, 10), "pizza, cheese"),
    ("potato salad, german style", (120, 2.5, 17, 4.5), "german"),
    ("bratwurst, cooked", (310, 13, 3, 28), "bratwurst"),
    ("hamburger with bun", (260, 14, 24, 12), "hamburger, on white bun"),
])
def test_matches_the_same_foods_as_the_app(query, values, word):
    food = get_database().match(query, dict(zip(("kcal", "protein", "carbs", "fat"), values)))
    assert food and word in food.name.lower()


def test_chicken_soup_is_not_butter_chicken():
    food = get_database().match("chicken noodle soup", dict(kcal=35, protein=2.5, carbs=4, fat=1))
    assert food and "soup" in food.name.lower()


def test_meal_adds_up_and_labels_sources():
    result = meal_nutrition([item(), item("Relish", "zorblat", 50, 100, 1, 20, 1)], get_database())
    assert [r["source"] for r in result["items"]] == ["usda", "ai_estimate"]
    assert result["calories"] == round(sum(r["kcal"] for r in result["items"]))
    assert result["calories_low"] < result["calories"] < result["calories_high"]


@pytest.mark.parametrize("response", [
    {}, wrap("not json"), wrap({"is_food": False, "items": []}), wrap({"is_food": True, "items": []}),
    wrap({"is_food": True, "items": [item(grams=0)]}), wrap({"is_food": True, "items": [item(kcal=5000)]}),
])
def test_bad_answers_raise(response):
    with pytest.raises(gemini.AnalysisError):
        gemini.parse(response)


def test_photo_is_sent_and_key_stays_out_of_the_url(monkeypatch):
    sent = {}

    class Reply:
        status_code = 200

        @staticmethod
        def json():
            return wrap({"is_food": True, "dish_name": "Rice", "description": "", "cuisine": "", "items": [item()]})

    def post(url, **kwargs):
        sent.update(url=url, **kwargs)
        return Reply

    monkeypatch.setattr(gemini.requests, "post", post)
    answer = gemini.analyse(Image.new("RGB", (3000, 2000)), "test-key", "m", ["rice"])
    assert answer["dish_name"] == "Rice"
    assert sent["json"]["input"][1]["type"] == "image" and sent["json"]["store"] is False
    assert "test-key" not in sent["url"]


def test_missing_key_is_an_error():
    with pytest.raises(gemini.AnalysisError):
        gemini.analyse(Image.new("RGB", (10, 10)), "", "m")


def test_inverted_weight_range_is_repaired_and_skipped_items_counted():
    curry = item("Chicken Curry", "chicken curry", 200, 130, 10, 6, 7, grams_low=210, grams_high=190)
    bad = item("Broken", "broken", grams=0)
    parsed = gemini.parse(wrap({"is_food": True, "dish_name": "Meal", "description": "", "cuisine": "", "items": [item(), curry, bad]}))
    assert [i["name"] for i in parsed["items"]] == ["Rice", "Chicken Curry"]
    repaired = parsed["items"][1]
    assert repaired["grams_low"] == 200 and repaired["grams_high"] == 200
    assert parsed["skipped_items"] == 1


def test_missing_search_query_falls_back_to_name():
    no_query = item("Mystery Stew", "zorblat", 100, 120, 5, 10, 5)
    del no_query["search_query"]
    result = meal_nutrition([no_query], get_database())
    assert result["items"][0]["name"] == "Mystery Stew"
    assert result["lookup_method"] == "ai_estimate"
    assert result["data_source"] == "AI estimate"


@pytest.mark.parametrize("high", [float("nan"), "300"])
def test_impossible_weight_range_is_skipped(high):
    parsed = gemini.parse(wrap({"is_food": True, "dish_name": "Rice", "items": [item(), item("Curry", grams_high=high)]}))
    assert [i["name"] for i in parsed["items"]] == ["Rice"]
    assert parsed["skipped_items"] == 1


def test_range_has_the_same_limits_as_in_the_app():
    parsed = gemini.parse(wrap({"is_food": True, "dish_name": "Rice", "items": [item(grams_low=-5, grams_high=1e9)]}))
    assert (parsed["items"][0]["grams_low"], parsed["items"][0]["grams_high"]) == (0, 5000)


def test_skipped_foods_are_mentioned():
    assert "missing" not in meal_nutrition([item()], get_database())["portion_size"]
    assert "2 foods are missing here" in meal_nutrition([item()], get_database(), skipped=2)["portion_size"]
