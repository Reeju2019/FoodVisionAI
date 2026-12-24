# ISSUES

```yaml
id: ISSUE-001
status: closed
severity: high
area: Samsung Health
details: Samsung documents two-way Health Connect sync and lists NutritionRecord, but users of other apps report food not appearing in Samsung Health. On 2026-12-24 a meal reached Health Connect on the S26 Ultra but not Samsung Health, which has not read Health Connect. Its settings say Health Connect "Access allowed" and it holds Nutrition permission, but "Consent to the processing of health and wellness data" is off.
references: [PRD A4]
resolution: Owner turned the consent on. Samsung Health still had not read Health Connect a few minutes later; tapping Sync now under Sync with Samsung Cloud was followed by a Nutrition read at 11:42 and the meal under Food (106 kcal). A second meal saved at 12:29 appeared by 12:32 without Sync now, after pulling down on the Samsung Health home screen. In-app help and README describe both steps.
```
```yaml
id: ISSUE-002
status: closed
severity: high
area: Phone access
details: The phone advertises wireless debugging on the LAN but rejects this PC, which has never been paired. Pairing needs the 6-digit code shown on the phone.
references: [TASK-003]
resolution: Paired 2026-12-24; APK installed on SM-S948B, Android 17.
```
```yaml
id: ISSUE-003
status: open
severity: medium
area: Accuracy
details: On-phone recognition was checked on 16 web photos; weights are unmeasured against real scales.
references: [PRD G2]
resolution: Compare several weighed meals.
```
```yaml
id: ISSUE-004
status: open
severity: medium
area: Compatibility
details: Health Connect as a separate app (Android 9 to 13) is untested, because emulators lack it and the Play Store needs a sign-in. The app follows the documented setup for it. No phone other than the S26 Ultra has been tried.
references: [TASK-005]
resolution: Install on a real phone with Android 13 or older and log one meal.
```
