# NMPC Goal-Proximity Orientation Schedule Doc Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Add a technical note that explains how to make end-effector orientation matter more as the robot approaches the goal, implemented inside NMPC without RL.

**Architecture:** The work is documentation-only. Add one technical markdown note under `docs/technical/` that defines the control objective, schedule formulas, parameter meanings, implementation flow, and engineering trade-offs. Update `README.md` to keep the document discoverable and traceable.

**Tech Stack:** Markdown, existing `xarm6_nmpc_rl` docs structure

---

### Task 1: Write the technical note

**Files:**
- Create: `docs/technical/nmpc_goal_proximity_orientation_schedule.md`

**Step 1: Draft the document structure**

Include these sections:
- Problem definition
- Why fixed orientation weights are insufficient
- NMPC cost formulation
- Goal-proximity definitions
- Orientation-weight schedule options
- Parameter interpretability
- Controller-cycle implementation flow
- Logging and diagnostics
- Limits and engineering risks

**Step 2: Write the formulas in Markdown math**

Include:
- Total NMPC objective
- Orientation error definition
- Goal-proximity variable
- Recommended weight schedule
- Optional alternative schedules

**Step 3: Add implementation-oriented guidance**

Describe:
- what should be computed every control cycle
- where the state-dependent weight enters the cost
- what signals should be logged for diagnosis

**Step 4: Verify readability**

Run:

```bash
sed -n '1,260p' docs/technical/nmpc_goal_proximity_orientation_schedule.md
```

Expected: The new document is present with complete sections and formulas.

### Task 2: Update traceability

**Files:**
- Modify: `README.md`

**Step 1: Add a changelog entry**

Record that the new technical note was added and summarize its purpose in one sentence.

**Step 2: Verify the README update**

Run:

```bash
rg -n "goal-proximity orientation schedule|nmpc_goal_proximity_orientation_schedule" README.md
```

Expected: The new changelog line is found.

### Task 3: Final verification

**Files:**
- Verify: `docs/technical/nmpc_goal_proximity_orientation_schedule.md`
- Verify: `README.md`

**Step 1: Check file presence**

Run:

```bash
test -f docs/technical/nmpc_goal_proximity_orientation_schedule.md && test -f README.md
```

Expected: Exit code `0`.

**Step 2: Review for internal consistency**

Confirm:
- the document explicitly states this is a non-RL NMPC design
- the recommended proximity variable is task-space distance to the goal
- the weight parameters have clear physical meaning
- the README changelog matches the new file
