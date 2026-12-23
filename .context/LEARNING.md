# LEARNING

- Samsung Health Data SDK writes need an access code issued after partner approval, even in developer mode. Health Connect does not.
- FNDDS CSVs use nutrient numbers (208) where the other USDA sets use ids (1008).
- Current Android command-line tools use `/` in package names; `;` is split by the Windows .bat.
- `sdkmanager` cannot replace platform-tools while an adb server is running.
- Gemini docs now lead with the interactions API; the response text sits in `steps[].content[].text`.
- The live Gemini service wraps error bodies in a JSON list, unlike its documentation.
- `adb shell am start` with EXTRA_STREAM does not grant read access unless the same URI is also passed with `-d`. Real shares do.
- Matching on words alone picks "Topping from cheese pizza" for pizza. Comparing macros as well as energy, and penalising a different leading word, fixes most of these.
- One unknown nutrient makes the meal total unknown, so fibre and similar are omitted when any item is an AI estimate. This is deliberate.
- FoodDb.kt and nutrition_db.py share rules and data; change both together.
- The release APK is signed with this PC's debug key. An APK built elsewhere needs the old one uninstalled first, which deletes saved meals.
- requirements.txt lacked timm, peft, accelerate and backoff, so a fresh backend install could not start.
- Toolchain on the owner's PC: `C:\Users\reeju\Android` (JDK 21, Gradle, SDK, emulator `fv`).
