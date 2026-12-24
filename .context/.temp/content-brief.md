# Draft content brief (approved by delegation, 2026-12-23)

Goal: pick or take a food photo on a Galaxy S26 Ultra, get an itemised nutrition estimate, correct it, and have it land in Samsung Health.

## What exists today (read from the code, not yet run)
- Python/FastAPI backend with web upload page. No mobile app and no Samsung Health link.
- Stage 2 never sees the photo: Gemini only receives the ingredient names from stage 1.
- Stage 3 is a hard-coded table of 5 dishes plus a default of 300 kcal. It is not USDA, although the README says so.
- Fuzzy match hits on any shared word ("chicken soup" becomes "butter chicken").
- No portion estimation. Stage 1 confidence is a constant 0.85.
- Failures fall back to plausible-looking values instead of an error.
- README's 85% / 90% accuracy: no evaluation backing it found in the files read so far.

## Samsung Health constraint
- Direct write (Samsung Health Data SDK) needs an access code that Samsung issues only after approving a partner request, even for testing in developer mode.
- Health Connect needs no partner approval. Samsung documents two-way sync and lists NutritionRecord, but users of other apps report food not appearing in Samsung Health. MUST be proven on the phone before the rest is built.

## Proposed product
- Native Kotlin/Compose Android app in `android/`; gallery picker, camera, share-from-Gallery.
- Vision model sees the photo and returns items, grams, and uncertainty as structured data.
- Nutrition from USDA FoodData Central where a match is good; model estimate otherwise, labelled as such.
- Editable review screen, local history, edit/delete that also updates Health Connect.
- Writer behind an interface, so the direct Samsung SDK can be added if a partner code arrives.
- Existing Python project stays; its misleading fallbacks and README claims get corrected.

## Order
1. Health Connect -> Samsung Health spike on the phone (go / no-go)
2. Analysis pipeline  3. App flow  4. Device test with gallery photos  5. Backend and docs cleanup

## Approval
The user did not answer the four intake questions. They replied that they were going to sleep, that work should continue through the end-to-end test, and not to wait for approval. The recommended option was therefore taken for each: Health Connect first, Gemini from the phone, review before saving, build tools downloaded and SDK licence accepted.
