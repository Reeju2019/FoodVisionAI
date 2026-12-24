# TASKS

```yaml
id: TASK-001
status: done
purpose: Prove a meal can be written to Health Connect
batch_scope: Gradle project, nutrition model, USDA matcher, HealthWriter
steps: [project skeleton, foods.tsv loader and matcher, Health Connect upsert/delete/read-back, tests]
dependencies: []
references: [PRD FR3 FR5 FR6, SPECS Health Connect, ROADMAP M2]
verification: JVM matcher tests; emulator write, update, delete, read-back
```
```yaml
id: TASK-002
status: done
purpose: Photo to saved meal
batch_scope: Image prep, Gemini client, review and history screens, settings, share target
steps: [image prep, client and parsing, meal store, screens, key storage]
dependencies: [TASK-001]
references: [PRD FR1-FR9, SPECS Flow, ROADMAP M3]
verification: Client tests on MockWebServer; gallery flow on emulator against a fake Gemini server
```
```yaml
id: TASK-003
status: completed
purpose: Prove it on the S26 Ultra
batch_scope: Pair, install, log a gallery photo, check Samsung Health
steps: [pair phone, run phone-test.ps1, enter Gemini key on phone, log a meal, look in Samsung Health]
dependencies: [TASK-002]
references: [PRD A4, ROADMAP M4, ISSUE-001, ISSUE-002, ISSUE-003]
verification: Meal visible in Samsung Health Food
```
```yaml
id: TASK-004
status: done
purpose: Make the Python pipeline honest
batch_scope: Photo sent to Gemini, USDA lookup, no invented values, README corrected
steps: [nutrition_db service, pipeline stages, tests, README]
dependencies: [TASK-001]
references: [PRD G2 G4, ROADMAP M5]
verification: New unit tests pass
```
```yaml
id: TASK-005
status: done
purpose: Work on phones other than the S26 Ultra
batch_scope: Android 9 and newer, phones without built-in AI, Health Connect as a separate app
steps: [minSdk 28, manual entry, Health Connect install card, neutral wording, emulator runs on Android 9, 13 and 16]
dependencies: [TASK-002]
references: [SPECS Other phones, ISSUE-004]
verification: Device tests and manual flows per Android version, listed in PROGRESS
```
