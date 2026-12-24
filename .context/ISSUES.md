# ISSUES

```yaml
id: ISSUE-001
status: open
severity: high
area: Samsung Health
details: Samsung documents two-way Health Connect sync and lists NutritionRecord, but users of other apps report food not appearing in Samsung Health. On 2026-12-24 a meal reached Health Connect on the S26 Ultra but not Samsung Health, which has not read Health Connect and is not listed as connected.
references: [PRD A4]
resolution: Owner links Health Connect inside Samsung Health, then retest. If it still fails, request a Samsung Health Data SDK partnership and add a second HealthWriter.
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
