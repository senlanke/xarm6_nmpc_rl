# xarm6_nmpc_rl

## Purpose
NMPC+RL project scaffold for xArm6 dynamic obstacle avoidance/tracking.
This folder is created at the same level as `xarm6_reach` and reuses the same desired terminal orientation.

## Source Pose Reference
- Source file: `/home/kesl/ke/xarm6_reach/xarm_rl_reach_target.py`
- Variable: `XarmEnv.tf`
- Synced config: `config/target_pose_from_xarm6_reach.yaml`

## Initial Folder Layout
- `config/`: target pose and tunable parameter configs
- `src/`: NMPC+RL implementation code
- `logs/`: experiment and evaluation logs
- `docs/`: design notes / experiment reports

## Copied/Adapted Code Sources
- From `improved_rrt_robot/tests/test_dual_robot_rrt_mpc_tracking.py`:
  - Copied and modularized dual-arm velocity NMPC loop and progress tracking logic.
  - New modules:
    - `src/xarm6_nmpc_rl/nmpc_core.py`
    - `src/xarm6_nmpc_rl/dual_rollout_evaluator.py`
- From `xarm6_reach/xarm_rl_reach_target.py`:
  - Copied RL training style (PPO + Gym env) and target orientation source.
  - New modules/scripts:
    - `src/xarm6_nmpc_rl/rl_env.py`
    - `scripts/train_ppo_dual_nmpc.py`
- From `xarm6_mpc` / `improved_rrt_robot` collision pipeline:
  - Reused xArm6 capsule payload native API and GJK-related geometry pipeline.
  - APIs used:
    - `src.motion_planning.trajectory_planning.path_planning.robot_collision_cpp.xarm6_capsules_payloads_single`
    - `src/xarm6_nmpc_rl/native/xarm6_nmpc_rl_cpp_core.cpp` (project native module)

## What Is Implemented (v0 bootstrap)
- RL action-to-parameter mapper (`7D`):
  - `w_obstacle`, `obstacle_clearance`, `w_track`, `w_dctrl`, `ref_s_dot`, `horizon`, `w_orientation_terminal`
- Single-arm action mapper (`5D`, no-obstacle):
  - `w_track`, `w_dctrl`, `ref_s_dot`, `horizon`, `w_orientation_terminal`
- Joint-space NMPC core with optional:
  - obstacle distance penalty
  - terminal orientation penalty
- Headless dual-arm rollout evaluator returning metrics for RL reward shaping
- Headless single-arm rollout evaluator (trajectory tracking + terminal-orientation ramp, no obstacle term)
- Gymnasium one-step parameter-tuning environment
- Gymnasium one-step single-arm tuning environment
- PPO training entry script
- Single-run evaluation script
- Basic unit tests for mapper/pose/env

## Native Build (Required)
```bash
cd /home/kesl/ke/xarm6_nmpc_rl
conda run -n ke cmake -S src/xarm6_nmpc_rl/native -B src/xarm6_nmpc_rl/native/build
conda run -n ke cmake --build src/xarm6_nmpc_rl/native/build -j
```

One-shot build for all required native modules:
```bash
cd /home/kesl/ke/xarm6_nmpc_rl
./scripts/build_all_native.sh --env ke --jobs 8
```
Build every native module under `improved_rrt_robot` + `xarm6_nmpc_rl`:
```bash
./scripts/build_all_native.sh --env ke --jobs 8 --all
```

No Python fallback is kept for core compute path:
- NMPC cost uses `xarm6_nmpc_rl_cpp_core.joint_tracking_cost` only.
- Capsule min-distance uses `xarm6_nmpc_rl_cpp_core.min_capsule_distance_payloads` only.
- Default action mapping uses `xarm6_nmpc_rl_cpp_core.map_action_to_default_params` only.

## Quick Start
1. Single rollout evaluation:
```bash
cd /home/kesl/ke/xarm6_nmpc_rl
python scripts/eval_once.py --sim-time 6.0
```

2. Dependency-light random search baseline:
```bash
cd /home/kesl/ke/xarm6_nmpc_rl
python scripts/random_search_tuner.py --sim-time 3.0 --trials 8
```
TensorBoard:
```bash
conda run -n ke tensorboard --logdir /home/kesl/ke/xarm6_nmpc_rl/logs/tensorboard/random_search --port 6007
```

3. PPO training (parameter tuning, requires `stable_baselines3` + `gymnasium`):
```bash
cd /home/kesl/ke/xarm6_nmpc_rl
python scripts/train_ppo_dual_nmpc.py --total-timesteps 3000 --n-envs 1
```

4. Single-arm one rollout:
```bash
cd /home/kesl/ke/xarm6_nmpc_rl
python scripts/eval_single_once.py --sim-time 8.0
```

5. Single-arm random search baseline:
```bash
cd /home/kesl/ke/xarm6_nmpc_rl
python scripts/random_search_single_tuner.py --sim-time 6.0 --trials 8
```

6. Single-arm PPO training:
```bash
cd /home/kesl/ke/xarm6_nmpc_rl
python scripts/train_ppo_single_nmpc.py --total-timesteps 3000 --n-envs 1
```

## Change Log
- 2026-03-05: Created project scaffold `xarm6_nmpc_rl` at `/home/kesl/ke/xarm6_nmpc_rl`.
- 2026-03-05: Added `config/target_pose_from_xarm6_reach.yaml` and synced orientation from `xarm6_reach` (`XarmEnv.tf`).
- 2026-03-05: Added initial NMPC+RL codebase by copying/adapting code from `improved_rrt_robot` + `xarm6_reach`.
- 2026-03-05: Added dual rollout evaluator (`dual_rollout_evaluator.py`) with GJK capsule distance metric.
- 2026-03-05: Added RL tuning env (`rl_env.py`), parameter mapper (`param_space.py`), and training/eval scripts.
- 2026-03-05: Added unit tests in `tests/`.
- 2026-03-05: Added `random_search_tuner.py` to support tuning without SB3/Gym installation.
- 2026-03-06: Added native module `xarm6_nmpc_rl_cpp_core` (C++) and switched core compute path to mandatory C++ (no Python fallback).
- 2026-03-06: Added TensorBoard logging for random-search tuning (score/metrics/reward-components) + CSV export.
- 2026-03-06: Added `scripts/build_all_native.sh` for one-shot native build (required mode / all mode).
- 2026-03-06: Added technical note `docs/technical/nmpc_rl_parameter_tuning_evidence.md` with paper-backed rationale for RL-tuned NMPC parameters (`w_obstacle`, `obstacle_clearance`, `w_track`, `w_dctrl`, `ref_s_dot`, `horizon`, `w_orientation_terminal`) and engineering conclusions.
- 2026-03-06: Expanded RL action mapping from `6D` to `7D` by adding `w_orientation_terminal` into default tuning space (C++ mapper + Python specs + tests + technical note updates).
- 2026-03-06: Added single-arm NMPC+RL tuning chain (no obstacle): `single_rollout_evaluator.py`, `single_rl_env.py`, and scripts `eval_single_once.py` / `random_search_single_tuner.py` / `train_ppo_single_nmpc.py`; added terminal-orientation ramping (stricter near goal) and single-arm mapper (`5D`) with native C++ action mapping.
- 2026-03-06: Refactored single-arm reward to enforce "orientation stricter near goal" in RL reward (progressive orientation penalty/bonus by near-goal factor), centralized in `src/xarm6_nmpc_rl/reward_design.py`, and aligned random-search scoring with PPO env reward.
- 2026-03-06: Added reward-design rationale doc `docs/technical/single_arm_reward_design.md` and reward regression tests `tests/test_reward_design.py`.
- 2026-03-06: Updated `docs/technical/single_arm_reward_design.md` with Markdown math formulas, clarified "`near` is derived from terminal tracking error (not directly emitted by RRT)", and added rationale for random-searching NMPC parameters (black-box baseline before PPO).
- 2026-03-06: Extended `docs/technical/single_arm_reward_design.md` with explicit implementation-location section (`reward_design.py:40`, `single_rl_env.py:51`, `random_search_single_tuner.py:27`) and a concise "core definition" block matching the agreed reward description.
- 2026-03-06: Added technical note `docs/technical/nmpc_goal_proximity_orientation_schedule.md` describing how to implement "orientation becomes more important near the goal" directly inside NMPC without RL, including schedule formulas, parameter interpretability, controller-loop integration, and engineering trade-offs.
- 2026-03-06: Added comparative technical note `docs/technical/nmpc_vs_scheduled_nmpc_vs_nmpc_rl.md` explaining when to use pure NMPC, NMPC with deterministic scheduling, and NMPC+RL, with literature-backed decision boundaries and task-oriented recommendations.
