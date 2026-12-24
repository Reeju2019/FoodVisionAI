"""USDA FoodData Central lookup. Same table and rules as the Android app's FoodDb.kt; keep them in step."""

import csv
import math
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

DATA = Path(__file__).resolve().parents[2] / "android/app/src/main/assets/foods.tsv"
THRESHOLD = 0.6
MACROS = ("kcal", "protein", "carbs", "fat")

STOP = {
    "with",
    "and",
    "of",
    "the",
    "in",
    "a",
    "or",
    "nfs",
    "ns",
    "as",
    "to",
    "made",
    "from",
    "type",
    "for",
    "style",
}
UNUSUAL = {
    "baby",
    "infant",
    "babyfood",
    "toddler",
    "dehydrated",
    "powder",
    "dry",
    "mix",
    "raw",
    "unprepared",
    "imitation",
    "canned",
    "frozen",
    "light",
    "diet",
    "reduced",
    "restaurant",
    "fast",
    "school",
}
CATEGORY = {
    "fish",
    "cheese",
    "bread",
    "nut",
    "seed",
    "fast",
    "drink",
    "soft",
    "beverage",
    "soup",
    "candy",
    "alcoholic",
    "crustacean",
    "mollusk",
    "snack",
    "cereal",
    "cookie",
    "sausage",
    "egg",
    "milk",
    "spice",
    "oil",
    "sauce",
    "salad",
}


@dataclass(frozen=True)
class Food:
    fdc_id: int
    name: str
    per_100g: Dict[str, Optional[float]]
    tokens: Set[str]
    head: Optional[str]


def _stem(word: str) -> str:
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith("oes"):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us")):
        return word[:-1]
    return word


def tokenize(text: str) -> List[str]:
    words = re.split(r"[\W\d_]+", text.lower())
    return list(dict.fromkeys(_stem(w) for w in words if len(w) > 1 and w not in STOP))


def is_sauce(name: str) -> bool:
    return re.split(r",| with ", name.lower())[0].strip().endswith("sauce")


def agreement(a: Dict[str, Optional[float]], b: Dict[str, float]) -> float:
    energy = math.log((a["kcal"] + 15) / (b["kcal"] + 15))
    difference = sum(abs(a[m] - b[m]) for m in MACROS[1:])
    size = sum(a[m] + b[m] for m in MACROS[1:]) / 2 + 8
    return math.exp(-2 * energy * energy - 0.7 * difference / size)


class NutritionDatabase:
    def __init__(self, path: Path = DATA):
        self.foods: List[Food] = []
        with open(path, encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE):
                values = {
                    k: float(v) if v else None
                    for k, v in row.items()
                    if k not in ("fdc_id", "source", "name")
                }
                tokens = tokenize(row["name"])
                self.foods.append(
                    Food(
                        int(row["fdc_id"]),
                        row["name"],
                        values,
                        set(tokens),
                        tokens[0] if tokens else None,
                    )
                )
        self._frequency: Dict[str, int] = {}
        for food in self.foods:
            for token in food.tokens:
                self._frequency[token] = self._frequency.get(token, 0) + 1

    def _weight(self, token: str) -> float:
        return math.log((len(self.foods) + 1) / (self._frequency.get(token, 0) + 1))

    def best(
        self, query: str, expected: Dict[str, float]
    ) -> Optional[Tuple[Food, float]]:
        wanted = set(tokenize(query))
        if not wanted:
            return None
        total = sum(map(self._weight, wanted))
        wants_sauce = is_sauce(query)
        best = None
        for food in self.foods:
            shared = food.tokens & wanted
            if not shared:
                continue
            weight = sum(map(self._weight, shared))
            score = 0.7 * weight / total + 0.3 * weight / sum(
                map(self._weight, food.tokens)
            )
            if (food.tokens & UNUSUAL) - wanted:
                score *= 0.8
            if food.head not in wanted and food.head not in CATEGORY:
                score *= 0.75
            if is_sauce(food.name) and not wants_sauce:
                score *= 0.75
            score *= 0.35 + 0.65 * agreement(food.per_100g, expected)
            if best is None or score > best[1]:
                best = (food, score)
        return best

    def match(self, query: str, expected: Dict[str, float]) -> Optional[Food]:
        """The best food, or None when nothing is convincing enough to replace the model's estimate."""
        found = self.best(query, expected)
        return found[0] if found and found[1] >= THRESHOLD else None


@lru_cache(maxsize=1)
def get_database() -> NutritionDatabase:
    return NutritionDatabase()
