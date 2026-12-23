# RULES

- **Philosophy:** honest numbers first. Unknown is null, never zero or a default. No silent fallbacks.
- **Code:** Kotlin official style, Python PEP 8. Small pure functions for anything numeric. Comments explain why.
- **Folders:** Android app in `android/`, Python service in `foodvision_ai/`, data tooling in `tools/`.
- **Naming:** units in names when not obvious (`sodiumMg`, `grams`).
- **Docs:** update TASKS and PROGRESS with every batch; ISSUES and LEARNING when relevant.
- **Git:** feature branches, commit per batch, push only when the owner asks.
- **Tests:** nutrition maths, matching and parsing need JVM tests; Health Connect and storage need device tests.
- **Errors:** say what happened and what to do next. Never log API keys or photos.
- **Security:** secrets only in Keystore or `.env`. HTTPS only; cleartext is for debug builds to the emulator host.
- **API design:** external responses are untrusted; validate and clamp before use.
- **Database migrations:** bump the SQLite version and write a migration; never drop user meals.
- **Performance:** no work on the main thread beyond UI state.
- **Agents:** one task batch at a time, verify before marking done, record what could not be verified.
- **Review checklist:** scope, tests, failure paths, units, privacy, docs.
- **Definition of done:** built, tests pass, limitations written down, context files updated.
