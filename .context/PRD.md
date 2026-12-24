# PRD

## Vision
Photograph a meal on a Galaxy phone, correct the estimate in seconds, and have it counted in Samsung Health.

## Problem
Manual food logging is slow. The original FoodVisionAI could not be used on a phone, never showed the photo to its language model, estimated no portions, and looked calories up in a table of five dishes.

## Users
First user: the repository owner, on a Galaxy S26 Ultra. Since 2026-12-24 it should also work on other phones with Android 9 or newer. Eats German and Indian food often.

## Goals
- G1 Gallery, camera or share-sheet photo to reviewed meal in under a minute.
- G2 Nutrition from a real database wherever a good match exists.
- G3 Saved meals reach Samsung Health.
- G4 Never present a guess as a measurement.

## Non-goals
Play Store release, accounts, cloud sync, medical advice, iOS.

## Workflow
1. Choose photo (gallery / camera / share from Gallery), optionally add a note ("ate half").
2. Items appear with grams, a range, calories and the source of each number.
3. Fix grams, swap the food match, remove or add items, set meal type and time.
4. Save. The meal is stored locally and written to Health Connect, which Samsung Health syncs with.
5. Edit or delete later; Health Connect is updated too.

## Functional requirements
| ID | Requirement |
|---|---|
| FR1 | Pick with the system photo picker, take with the camera, or receive a shared image |
| FR2 | The model receives the photo itself and returns structured items with grams and a range |
| FR3 | Match items to USDA data; show the source; fall back to a clearly labelled model estimate |
| FR4 | Everything is editable before saving; nothing is logged without the user's tap |
| FR5 | Write one NutritionRecord per meal; editing updates it, never duplicates it |
| FR6 | Deleting a meal removes it from Health Connect |
| FR7 | A failed health write keeps the meal locally and can be retried |
| FR8 | Non-food photos and API failures give a plain error, never invented values |
| FR9 | Meal time defaults to when the photo was taken |

## Data and privacy
- Recognition runs on the phone by default and photos stay there. If the user chooses Google cloud, photos are downscaled and sent to Google's Gemini API with the user's own key; `store=false` is requested. Google says free-tier content may be used to improve its products.
- The key is encrypted with Android Keystore and excluded from backup. It is never in the repo or APK.
- Meals stay on the phone. Location EXIF is not sent.

## Acceptance criteria
- A1 Gallery photo to saved meal works end to end.
- A2 The saved record can be read back from Health Connect with matching values.
- A3 Edit and delete are reflected in Health Connect without duplicates.
- A4 On the S26 Ultra, a saved meal is visible in Samsung Health. **Can only be shown on the phone.**
- A5 No failure path yields invented nutrition.

## Future
Direct Samsung Health Data SDK writer (needs partner approval), barcode scan, favourites, personal portion calibration.

## Open questions
See ISSUES.md: ISSUE-001 (Samsung Health inbound nutrition), ISSUE-002 (phone pairing), ISSUE-003 (live accuracy).
