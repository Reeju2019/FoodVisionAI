# CLI agent prompt

Working directory: the repository root. Task: `TASK-XXX`

1. Read AGENTS.md, then every file it lists, and relevant files in `.context/.archive/`.
2. Find TASK-XXX in `.context/TASKS.md`. Stop if a dependency is not `done`.
3. Implement only that batch. Ask if a requirement is unclear.
4. Run its verification. Report failures with their output.
5. Update TASKS and PROGRESS, plus ISSUES and LEARNING where needed.

Reply with: what changed, verification results, what could not be verified, next task.
