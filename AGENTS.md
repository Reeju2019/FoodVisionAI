# AGENTS.md

## Source of truth
Before changing code, read in `.context/`: PRD.md, RULES.md, SPECS.md, ROADMAP.md, TASKS.md, PROGRESS.md, ISSUES.md, LEARNING.md, and relevant files in `.archive/`. For handoff prompts, also base_prompt.md.

## Workflow
Work through TASKS.md in order. For each batch: check dependencies, read its references, implement only that batch, verify, update the docs.

## Completion
A batch is done when it is implemented, verified (or the limitation is written down), and TASKS, PROGRESS, ISSUES and LEARNING are current.

## Constraints
Stay in scope, keep user work, follow existing patterns, get approval for new architecture, record deviations, ask when unclear.

## Commands
- Android: `cd android; ./gradlew testDebugUnitTest assembleDebug` (set `JAVA_HOME` and `ANDROID_HOME`)
- Emulator tests: `./gradlew connectedDebugAndroidTest`
- Nutrition data: `python tools/build_food_db.py <csv folder> android/app/src/main/assets/foods.tsv`
