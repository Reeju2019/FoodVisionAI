# Contributing

Thank you for helping. Bug reports, tests with your own food, and small, focused pull requests are all welcome. For a new feature, open an issue first.

[AGENTS.md](AGENTS.md) has everything you need to catch up, for people and AI tools alike: how the project works, the rules, and the steps for getting a change into `main`.

## Find something to do

- [Good first issues](https://github.com/Reeju2019/FoodVisionAI/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22) are small and name the file to start in.
- [Help wanted](https://github.com/Reeju2019/FoodVisionAI/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22) lists the larger ones.

Write a comment on an issue before you start, so that two people do not do the same work.

## You do not need everything

| You want to work on | You need |
| --- | --- |
| Food matching, reading AI answers, adding up nutrition in the app | JDK 21 and the Android SDK, no phone |
| Screens | Also an emulator with Android 14 or later |
| Recognition on the phone | A phone with Gemini Nano |
| Nutrition rules of the web service | Python and `pip install requests pillow pytest`, plus the libraries in `requirements.txt` for the rest |

## The short version of the rules

- Unknown stays unknown. Never show a guess as a measurement.
- Photos stay on the phone unless the person chooses otherwise.
- No keys, no real health data and no photos of people in the repository or in issues.
- `FoodDb.kt` and `nutrition_db.py` follow the same rules, so change both together.

By contributing, you agree that your work is shared under the [MIT license](LICENSE).
