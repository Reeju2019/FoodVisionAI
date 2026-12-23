"""Build the bundled nutrition table from USDA FoodData Central CSV exports.

Usage: python tools/build_food_db.py <folder with the extracted CSV zips> <output.tsv>
Downloads: https://fdc.nal.usda.gov/download-datasets (Foundation, SR Legacy, FNDDS Survey).
All values are per 100 g. An empty cell means USDA has no value; it never means zero.
"""
import csv
import sys
from pathlib import Path

# column -> nutrient codes, best first. FNDDS uses nutrient_nbr, the others use nutrient id.
COLUMNS = {
    "kcal": (("1008", "2048", "2047"), ("208",)),
    "protein": (("1003",), ("203",)),
    "carbs": (("1005",), ("205",)),
    "fat": (("1004",), ("204",)),
    "fiber": (("1079",), ("291",)),
    "sugar": (("2000", "1063"), ("269",)),
    "satfat": (("1258",), ("606",)),
    "sodium_mg": (("1093",), ("307",)),
    "potassium_mg": (("1092",), ("306",)),
    "calcium_mg": (("1087",), ("301",)),
    "iron_mg": (("1089",), ("303",)),
    "cholesterol_mg": (("1253",), ("601",)),
    "vitc_mg": (("1162",), ("401",)),
}
SOURCES = {"foundation_food": "F", "sr_legacy_food": "L", "survey_fndds_food": "S"}


def number(value: str) -> str:
    return f"{float(value):.2f}".rstrip("0").rstrip(".")


def load(folder: Path):
    foods = {}
    with open(folder / "food.csv", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["data_type"] in SOURCES:
                foods[row["fdc_id"]] = (SOURCES[row["data_type"]], " ".join(row["description"].split()))
    amounts = {fdc_id: {} for fdc_id in foods}
    with open(folder / "food_nutrient.csv", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["fdc_id"] in amounts and row["amount"] != "":
                amounts[row["fdc_id"]][row["nutrient_id"]] = row["amount"]
    for fdc_id, (source, name) in foods.items():
        values = []
        for ids, numbers in COLUMNS.values():
            codes = numbers if source == "S" else ids
            found = next((amounts[fdc_id][c] for c in codes if c in amounts[fdc_id]), "")
            values.append(number(found) if found else "")
        if all(values[:4]):  # unusable without energy and all three macros
            yield [fdc_id, source, name, *values]


def main() -> None:
    root, output = Path(sys.argv[1]), Path(sys.argv[2])
    rows = [row for food in sorted(root.rglob("food.csv")) for row in load(food.parent)]
    rows.sort(key=lambda r: int(r[0]))
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8", newline="\n") as handle:
        handle.write("\t".join(["fdc_id", "source", "name", *COLUMNS]) + "\n")
        handle.writelines("\t".join(row) + "\n" for row in rows)
    counts = {s: sum(r[1] == s for r in rows) for s in "FLS"}
    print(f"{len(rows)} foods {counts} -> {output} ({output.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
