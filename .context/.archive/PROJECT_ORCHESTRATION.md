# PROJECT_ORCHESTRATION.md

## Purpose

This document defines the complete planning, execution, documentation, and governance workflow for AI-assisted software development projects.

The objective is to establish a structured project environment before implementation begins, ensuring that requirements, architecture, execution plans, progress tracking, risks, learnings, and CLI-agent handoff prompts remain synchronized throughout development.

---

# Project Context Structure

Create a `.context/` directory containing the following files:

```text
.context/
|-- .archive/
|   `-- [project source documents]
|-- .temp/
|   `-- [temporary discovery notes and draft brief]
|-- PRD.md
|-- RULES.md
|-- SPECS.md
|-- ROADMAP.md
|-- TASKS.md
|-- PROGRESS.md
|-- ISSUES.md
|-- LEARNING.md
`-- base_prompt.md
```

---

# Context Files

## 0. Source Documents

### Purpose

Project-specific source material and implementation rules.

These files may include brand documents, design rules, content documents, technical guides, previous research, or client-approved references.

### Standard Locations

* `.context/.archive/`

### Rule

Source documents must be read before generating planning documents and before implementation. Planning files summarize and operationalize source documents; they do not replace them.

When source documents define a project-specific development guide, the agent must follow it during execution.

---

## 0.1 .temp/

### Purpose

Temporary discovery workspace for QA notes, extracted long context, research scratch, and the draft content brief before user approval.

### Rule

`.context/.temp/` is disposable and not a source of truth. Use it only before formal documentation is approved or when long temporary context must be kept out of the conversation.

The approved content brief may remain inside `.context/.temp/`. After approval, generate the formal context files in one pass.

---

## 1. PRD.md

### Purpose

Product Requirements Document.

Defines what is being built and why.

### Contents

* Product vision
* Product overview
* Problem statement
* Goals
* Non-goals
* Target users
* User workflows
* Core features
* Functional requirements
* Data requirements
* Integration requirements
* UI/UX requirements
* Security and privacy requirements
* Error handling requirements
* Performance requirements
* Constraints
* Out-of-scope items
* Acceptance criteria
* Future enhancements
* Open questions

### Rule

PRD is the product source of truth.

---
## 2. rules.md

### Purpose

This should not describe the project. It should describe how development must happen.

It becomes the AI developer handbook.

### Contents

* Development Philosophy
* Coding Standards
* Folder Organization Rules
* Naming Conventions
* Documentation Rules
* Git Workflow
* Testing Rules
* Error Handling Standards
* Security Standards
* API Design Guidelines
* Database Migration Rules
* Performance Guidelines
* AI Agent Execution Rules
* Code Review Checklist
* Definition of Done

### Rule

This file should almost never change between projects except for project-specific rules.

---

## 3. SPECS.md

### Purpose

Development specifications.

Defines how the product should be implemented.

### Contents

* Development intent
* Technical stack
* Architecture overview
* Folder structure
* Runtime model
* Configuration and environments
* Frontend specifications
* Backend specifications
* API contracts
* Database/data model
* Business logic rules
* Validation rules
* Security rules
* Error handling rules
* Testing strategy
* Development milestones
* Implementation constraints
* Compatibility and migration requirements
* Performance considerations
* Deployment instructions
* Documentation requirements
* Open technical questions

### Rule

SPECS is the implementation source of truth.

---

## 4. ROADMAP.md

### Purpose

Development roadmap.

### Contents

Ordered milestones from planning through production.

Each milestone must include:

* Milestone ID
* Objective
* Scope
* Dependencies
* Deliverables
* Completion criteria

### Example

```text
M1 - Planning
M2 - Architecture Setup
M3 - Core Features
M4 - MVP Release
M5 - Enhancements
```

---

## 5. TASKS.md

### Purpose

Executable task backlog.

Break every roadmap milestone into implementation batches.

Tasks must be sized to optimize agent context and token usage. Prefer one coherent batch over many tiny tasks that force repeated document reading, repeated planning, and repeated documentation updates.

Good task batches usually combine related work that can be implemented and verified together, such as:

* backend API + storage + tests for one feature area
* frontend UI + API wiring for one feature area
* integration client + settings + manual verification
* end-to-end flow + status tracking + history updates
* documentation + final verification

Avoid splitting tightly coupled work into separate tasks unless the work is risky, irreversible, blocked by different dependencies, or independently valuable.

### Required Task Format

```yaml
id: TASK-001
status: todo
purpose:
batch_scope:
dependencies:
references:
verification:
```

### Required Fields

* Task ID
* Status: `todo`, `in_progress`, `done`, or `blocked`
* Purpose
* Batch scope
* Detailed implementation steps grouped under the batch
* Dependencies
* References to PRD, SPECS, ROADMAP, and any relevant source documents
* Verification requirements

---

## 6. PROGRESS.md

### Purpose

Current execution state.

### Required Contents

* Current milestone
* Completed tasks
* Active task
* Next action
* Verification status

### Example

```text
Current Milestone: M2

Completed:
- TASK-001
- TASK-002

Active:
- TASK-003

Next:
- Implement API layer

Verification:
- Passed
```

---

## 7. ISSUES.md

### Purpose

Track blockers, risks, bugs, and unresolved decisions.

### Required Issue Format

```yaml
id:
status:
severity:
area:
details:
references:
resolution:
```

### Required Fields

* Issue ID
* Status
* Severity
* Area
* Details
* References
* Planned resolution

---

## 8. LEARNING.md

### Purpose

Capture project knowledge.

### Contents

* Technical decisions
* Architecture decisions
* Integration behavior
* Workarounds
* Discovered constraints
* Debugging notes
* Future-agent guidance

### Rule

Anything that would help a future developer or agent should be documented here.

---

## 9. base_prompt.md

### Purpose

Reusable CLI-agent handoff prompt.

The user should be able to change only the task id and send the prompt to a CLI agent to execute that task batch.

### Contents

* Project working directory
* Replaceable task id placeholder, usually `TASK-XXX`
* Required context files to read
* Dependency verification instructions
* Scope-control instructions
* Verification instructions
* Documentation update requirements
* Final response format

### Rule

`base_prompt.md` must be created during the documentation phase along with the other context files. It should mirror the execution workflow in `AGENTS.md` and `TASKS.md`.

---

# Agent Operating Instructions

Create an `AGENTS.md` file at the project root.

---

# AGENTS.md

## Source Of Truth

Before making any code changes, read:

1. `.context/PRD.md`
2. `.context/RULES.md`
3. `.context/SPECS.md`
4. `.context/ROADMAP.md`
5. `.context/TASKS.md`
6. `.context/PROGRESS.md`
7. `.context/ISSUES.md`
8. `.context/LEARNING.md`

If present, also read:

9. Relevant files inside `.context/.archive/`

When preparing or updating CLI-agent handoff prompts, also read:

10. `.context/base_prompt.md`

---

## Execution Workflow

The agent must execute task batches sequentially from `TASKS.md`.

For every task:

1. Read task details.
2. Verify dependencies.
3. Review related PRD references.
4. Review related SPECS references.
5. Review roadmap milestone references.
6. Implement only the active task batch.
7. Verify the result.
8. Update documentation.

---

## Documentation Update Requirements

After each completed task batch:

### TASKS.md

Update task status.

Possible values:

* `todo`
* `in_progress`
* `done`
* `blocked`

### PROGRESS.md

Update:

* current milestone
* completed tasks
* active task
* next action
* verification status

### ISSUES.md

Record:

* blockers
* risks
* defects
* unresolved decisions

### LEARNING.md

Record:

* discoveries
* fixes
* implementation notes
* architectural decisions

---

## Task Completion Criteria

A task batch is complete only when:

* implementation is complete
* verification has passed
* verification limitations are documented if verification cannot run
* TASKS.md is updated
* PROGRESS.md is updated
* ISSUES.md is updated if needed
* LEARNING.md is updated if needed

---

## Development Constraints

The agent must:

* Keep changes scoped to the active task batch
* Avoid unrelated modifications
* Avoid deleting user work
* Prefer existing patterns
* Avoid introducing new architecture without approval
* Document any necessary deviations
* Ask for clarification when requirements are unclear

---

# Project Intake Workflow

Before Phase 1 documentation, classify the project as blank or existing.

## Blank Project Intake

Use this flow for a new project with no meaningful implementation yet, or when the user explicitly says it is a new project.

1. Read all available files inside `.context/.archive/` first.
2. Start a QA loop with the user.
3. Continue the QA loop until goals, users, workflows, content, design direction, constraints, success criteria, and open decisions are clear enough to plan.
4. Use `.context/.temp/` for temporary notes, extracted long context, research scratch, and draft brief material when needed.
5. Prepare a content brief inside `.context/.temp/`.
6. Get user approval for the content brief.
7. After approval, generate the formal context files in one pass:
   * PRD.md
   * RULES.md
   * SPECS.md
   * ROADMAP.md
   * TASKS.md
   * PROGRESS.md
   * ISSUES.md
   * LEARNING.md
   * base_prompt.md
   * AGENTS.md

Do not create implementation code or significant deliverable artifacts before the approved content brief.

## Existing Codebase Intake

Use this flow when source code, design files, prior docs, or deliverables already exist.

1. Inspect the codebase first.
2. Inspect any old context, docs, research, archive, memory, or planning folders.
3. Create `.context/` if it does not exist.
4. Store durable mid-research/project-view notes in `.context/.archive/` only when they are necessary source material for future planning.
5. Avoid significant artifact generation during discovery.
6. Start a QA loop with the user.
7. Use `.context/.temp/` for temporary notes, extracted long context, research scratch, and draft brief material when needed.
8. Discuss and confirm the project direction with the user.
9. After approval, generate or update the formal context files in one pass:
   * PRD.md
   * RULES.md
   * SPECS.md
   * ROADMAP.md
   * TASKS.md
   * PROGRESS.md
   * ISSUES.md
   * LEARNING.md
   * base_prompt.md
   * AGENTS.md

## Intake Rules

* `.context/.archive/` is for durable source/reference material.
* `.context/.temp/` is for disposable working notes and the approved temporary brief.
* The QA loop ends only after the user approves the content brief or project direction.
* Formal context files are generated together after approval, not piecemeal during discovery.
* Implementation begins only after the formal context files exist.

---
# Project Lifecycle

## Phase 1 - Discovery

Discuss and refine the idea through the intake workflow and QA loop.

Do not begin implementation or generate significant deliverable artifacts.

Identify:

* goals
* users
* workflows
* constraints
* success criteria

---

## Phase 2 - Documentation

After the user approves the content brief or project direction, generate the formal context files in one pass:

* Source-document summary or references, when source documents exist
* PRD.md
* RULES.md
* SPECS.md
* ROADMAP.md
* TASKS.md
* PROGRESS.md
* ISSUES.md
* LEARNING.md
* base_prompt.md
* AGENTS.md

During documentation, distribute implementation work batch-wise:

* Define roadmap milestones first.
* Convert each milestone into a small number of executable task batches.
* Prefer 1-3 task batches per milestone.
* Prefer batches that produce a usable vertical slice.
* Avoid tasks that only implement a tiny fragment unless that fragment is high-risk, blocked independently, or valuable on its own.
* Each batch must include its own verification requirements.
* Create `base_prompt.md` with a reusable CLI-agent prompt that has a task id placeholder and required source-document read instructions.

---

## Phase 3 - Execution

Execute roadmap milestones.

Follow task order.

Continuously update project state.

---

## Phase 4 - Verification

Validate implementation against:

* PRD requirements
* SPECS requirements
* Acceptance criteria

---

## Phase 5 - Release

Prepare deployment artifacts.

Finalize documentation.

Close unresolved issues where possible.

---

# Core Principle

PRD answers:

> What are we building and why?

SPECS answers:

> How should it be built?

ROADMAP answers:

> In what order should it be built?

TASKS answers:

> What should be done next?

TASKS should optimize for forward progress with low context overhead:

> What coherent batch should be completed next?

PROGRESS answers:

> Where are we now?

ISSUES answers:

> What is blocking us?

LEARNING answers:

> What should future agents know?

base_prompt answers:

> What exact prompt should I send a CLI agent to execute one task batch?