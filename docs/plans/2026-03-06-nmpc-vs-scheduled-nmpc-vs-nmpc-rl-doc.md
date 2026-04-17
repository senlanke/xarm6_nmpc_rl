# NMPC vs Scheduled-NMPC vs NMPC+RL Technical Note Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Add a literature-backed technical note that explains when to use pure NMPC, NMPC with deterministic rule scheduling, and NMPC with RL-based parameter adaptation in robot control.

**Architecture:** This is a documentation-only change. Add one comparative technical note under `docs/technical/` with formal definitions, decision criteria, literature-backed arguments, and task-oriented recommendations. Update `README.md` so the note is discoverable from the project history.

**Tech Stack:** Markdown, Markdown math, existing `xarm6_nmpc_rl` docs layout

---

### Task 1: Write the comparative technical note

**Files:**
- Create: `docs/technical/nmpc_vs_scheduled_nmpc_vs_nmpc_rl.md`

**Step 1: Define the three method classes**

Describe:
- pure NMPC with fixed parameters
- NMPC with deterministic state/task dependent scheduling
- NMPC with RL-based parameter adaptation

**Step 2: Add a common mathematical framing**

Include:
- fixed-parameter optimization
- scheduled parameters `theta_t = g(z_t)`
- learned adaptation `theta_t = pi_phi(o_t)`

**Step 3: Add decision dimensions**

Compare:
- interpretability
- verifiability
- sample/training cost
- online adaptability
- robustness across task distributions
- engineering risk

**Step 4: Add literature-backed conclusions**

Use representative papers to support:
- pure NMPC and path-following suitability
- scheduled/adaptive weighting suitability
- RL+MPC suitability when task distribution is complex or online adaptation is required

**Step 5: Add task-oriented recommendations**

Cover:
- single-arm reach with terminal orientation
- RRT-generated trajectory tracking
- dynamic obstacle avoidance
- dual-arm mutual avoidance

### Task 2: Update traceability

**Files:**
- Modify: `README.md`

**Step 1: Add changelog entry**

Record the new comparative technical note and summarize its purpose.

**Step 2: Verify the README update**

Run:

```bash
rg -n "nmpc_vs_scheduled_nmpc_vs_nmpc_rl|Scheduled-NMPC|纯 NMPC" README.md
```

Expected: The new entry appears.

### Task 3: Verify the documentation

**Files:**
- Verify: `docs/technical/nmpc_vs_scheduled_nmpc_vs_nmpc_rl.md`
- Verify: `README.md`

**Step 1: Check file presence**

Run:

```bash
test -f docs/technical/nmpc_vs_scheduled_nmpc_vs_nmpc_rl.md && test -f README.md
```

Expected: Exit code `0`.

**Step 2: Review internal consistency**

Confirm:
- the note clearly states RL is not mandatory
- the role of deterministic scheduling is separated from RL
- the recommendations are task-dependent rather than one-size-fits-all
