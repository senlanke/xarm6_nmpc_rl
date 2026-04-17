# xarm6_nmpc_rl Bootstrap Design

**Goal**: Create a reusable NMPC+RL project skeleton that tunes robot2 NMPC parameters in dual-arm xArm6 tracking/avoidance scenarios.

## Scope (v0)
- Reuse existing dual-arm scenario/planner from `improved_rrt_robot`.
- Reuse existing RL training style from `xarm6_reach`.
- Build a modular tuning loop: `action -> NMPC params -> rollout metrics -> reward`.

## Architecture
1. `param_space.py`: normalized action to real NMPC parameter mapping.
2. `nmpc_core.py`: modular joint-space velocity NMPC core (copied/adapted).
3. `dual_rollout_evaluator.py`: one rollout evaluator returning metrics.
4. `rl_env.py`: one-step Gym env for parameter tuning.
5. `scripts/train_ppo_dual_nmpc.py`: PPO entry.

## Notes
- v0 keeps robot1 controller fixed and tunes robot2-focused terms.
- v0 uses GJK capsule distance between robot1/robot2 capsules as avoidance metric.
- Further work: add persistent logging, curriculum, and distributed sampling.
