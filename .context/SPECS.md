# SPECS

## Stack
Kotlin, Jetpack Compose (Material 3), minSdk 28 (Android 9, the oldest Health Connect supports), Health Connect client 1.1, OkHttp, kotlinx.serialization, Coil. Platform SQLite, no Room, to keep the build small. JDK 21, Gradle 9, AGP 9.

## Flow
```
Photo -> ImagePrep (rotate, max 1536 px, JPEG, metadata dropped)
      -> GeminiClient (interactions API, JSON schema) -> items + grams + model estimate
      -> FoodDb.match (USDA, text + energy agreement) -> Review screen
      -> MealStore (SQLite) -> HealthWriter -> Health Connect -> Samsung Health
```

## Layout (`android/app/src/main/java/com/reeju/foodvision`)
`nutrition/` model, USDA table, matcher · `vision/` image prep, Gemini · `health/` writer interface and Health Connect · `data/` meals, settings · `ui/` screens and view model.

## On-phone recognition (default)
ML Kit GenAI Prompt API 1.0.0, Gemini Nano through AICore; needs the app in the foreground. The model returns `name | description | grams`, one food per line. Its nutrition figures were wrong (cooked rice 350 kcal), so `FoodDb.matchByName` picks the USDA entry from the words alone. Only foods without a match use a model estimate, labelled as such. Weight range is fixed at +/-40%.

## Other phones
Look: `ui/Theme.kt` and `ui/Trail.kt` follow the "Journey map" design of the owner's exercise app, with its colours, Overpass (SIL OFL, licence in `assets/licenses`) and mountain scene. Light only, on every phone. The hiker stands at the latest kind of meal logged today; it is not a calorie goal.

`PhoneAnalyser.supported()` is false only when the phone reports no model. Then a chosen photo opens an empty draft for manual entry, unless Google cloud is on. "Add without a photo" works everywhere. Before Android 14 Health Connect is a separate app: status INSTALLABLE offers the Play Store, and meals stay pending until it is connected.

## Gemini cloud contract (optional)
`POST /v1beta/interactions`, header `x-goog-api-key`, `store=false`, default model `gemini-3.8-flash` (free tier listed 2026-12-23), editable in Settings. Item fields: name, search_query, grams, grams_low, grams_high, kcal/protein/carbs/fat per 100 g. Text is read from the last `model_output` step.

## Nutrition data
`assets/foods.tsv`, 13,653 foods per 100 g from USDA Foundation 2026-10, SR Legacy 2018-04 and FNDDS 2024-10. Rebuild with `tools/build_food_db.py`. An empty cell means unknown.

## Matching rules
Rarity-weighted word overlap in both directions, multiplied by agreement between USDA and the model's kcal/100 g. Below the threshold the model estimate is used and labelled "AI estimate".

## Validation
Grams 1-3000; per-100 g energy 0-900; macros 0-100; low <= grams <= high. Items failing this are dropped with a message, not repaired silently.

## Data model
`meals(id, name, type, time, photo, items_json, health_version, health_state)`. `id` is the Health Connect clientRecordId; `health_version` rises on each edit, so writes are idempotent upserts.

## Health Connect
One NutritionRecord per meal. Permissions WRITE_NUTRITION and READ_NUTRITION (read-back check only). End time is never in the future. `HealthWriter` is an interface so a Samsung SDK writer can be added.

## Error handling
Typed errors for: no key, bad key, quota, network, blocked or empty response, not food, bad JSON. Health failures leave the meal as `pending` with a retry.

## Testing
JVM: matcher queries, maths, parsing, client against MockWebServer. Emulator: store, Health Connect write/update/delete, full gallery flow with a fake Gemini server. Phone: `android/phone-test.ps1`.

## Deployment
Sideloaded APK over adb.
