# ISSUES

```yaml
id: ISSUE-001
status: open
severity: high
area: Samsung Health
details: Samsung documents two-way Health Connect sync and lists NutritionRecord, but users of other apps report food not appearing in Samsung Health. Not yet tested on the phone.
references: [PRD A4]
resolution: Test on the phone. If it fails, request a Samsung Health Data SDK partnership and add a second HealthWriter.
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
details: No Gemini key is available to the agent, so recognition and portion accuracy on real photos is unmeasured.
references: [PRD G2]
resolution: Owner enters a key in the app; compare several weighed meals.
```
