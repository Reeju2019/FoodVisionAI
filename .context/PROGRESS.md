# PROGRESS

Current milestone: M4
Completed: TASK-001, TASK-002, TASK-003, TASK-004, TASK-005
Active: none
Next: weigh a few meals to measure portion accuracy (ISSUE-003)

## Verification, 2026-12-23
Passed on an Android 16 emulator:
- Gallery photo to review to save, then read back from Health Connect with matching values
- Edit (no duplicate), delete, share from another app, offline error, typed weights, food swap, re-analysis with a note
- Permission revoked: meal kept locally, then synced once permission returned
- Final APK: 4 device tests, and the real Gemini endpoint's bad-key error is explained correctly
- 7 JVM tests, including 46 food descriptions matched to USDA entries
- Backend: 16 new tests, and the 7 existing test files give the same results as before

On the S26 Ultra (Android 17, Samsung Health 7.2), 2026-12-24: installs and opens; FoodVision and Samsung Health both hold Nutrition permission.
- On-phone recognition: 16 web photos, 0.3 to 7 s each. Bicycle rejected. Misread: masala dosa as pork roll, currywurst as burger, baked beans as chickpeas; sushi platter poor.
- Photo shared to the app, reviewed, saved, and read back from Health Connect (banana, 107 kcal).
- A pizza photo chosen with the gallery picker reached Samsung Health in under 3 minutes without Sync now (106 to 1,178 kcal), after pulling down to refresh.
- A4 passed: the meal shows in Samsung Health under Breakfast (106 kcal; carbs 27.4 g, fat 0.3 g, protein 1.3 g), after the health data consent and Sync now (ISSUE-001).
- Deleting two meals in FoodVision removed them from Samsung Health within about 3 minutes, after pulling down to refresh (1,178 to 165 kcal, the remaining meal).
- 12 JVM tests pass.

Other phones, on emulators, 2026-12-24:
- Android 9: manual meal, gallery photo with manual foods, cloud recognition against the stand-in server, real Gemini bad-key error, storage and key encryption tests. Health Connect offered for install.
- Android 13: gallery photo with manual foods, meal kept after a restart, storage tests.
- Android 16: manual meal saved, then synced as soon as Health Connect was allowed; all 4 device tests from a clean install.
- A 320 dp wide screen with 1.3x text fits.
- 12 JVM tests pass; lint has no errors, so no call is too new for Android 9.

Journey map look, on an Android 16 emulator, 2026-12-24: Home (empty, with a meal), Review, food search and Settings, dark mode, and a small screen with 1.3x text.
On the S26 Ultra: installs over the old version with its meals kept, and recognises a pizza photo on the phone (review discarded).

Not verified:
- Health Connect as a separate app on Android 13 and older; any real phone besides the S26 Ultra (ISSUE-004)
- Portion accuracy against weighed meals; cloud Gemini recognition
- Taking a photo with the camera button
- The web page with MongoDB running
