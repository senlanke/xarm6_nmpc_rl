#!/usr/bin/env python3
"""Train PPO to tune single-arm NMPC parameters (tracking + terminal orientation)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--total-timesteps", type=int, default=3000)
    parser.add_argument("--n-envs", type=int, default=1)
    parser.add_argument("--sim-time", type=float, default=8.0)
    parser.add_argument("--model-out", type=str, default=str(PROJECT_ROOT / "logs" / "ppo_single_nmpc_tuner"))
    parser.add_argument(
        "--target-pose-config",
        type=str,
        default=str(PROJECT_ROOT / "config" / "target_pose_from_xarm6_reach.yaml"),
    )
    return parser.parse_args()


def main():
    try:
        from stable_baselines3 import PPO
        from stable_baselines3.common.env_util import make_vec_env
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "stable_baselines3 is not installed. "
            "Install SB3+gymnasium, or use random_search_single_tuner.py first."
        ) from exc

    try:
        from xarm6_nmpc_rl.param_space import NmpcRlActionMapper, single_arm_parameter_specs
        from xarm6_nmpc_rl.pose_utils import load_target_pose_config
        from xarm6_nmpc_rl.single_rollout_evaluator import SingleRobotRolloutEvaluator, SingleRolloutConfig
        from xarm6_nmpc_rl.single_rl_env import SingleArmNmpcTuningEnv
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Missing Python deps for PPO training. Please install gymnasium and stable_baselines3 in env 'ke'."
        ) from exc

    args = parse_args()
    target_pose = load_target_pose_config(args.target_pose_config)
    mapper = NmpcRlActionMapper(single_arm_parameter_specs())

    def _make_env():
        evaluator = SingleRobotRolloutEvaluator(
            config=SingleRolloutConfig(sim_time=float(args.sim_time)),
            target_pose=target_pose,
        )
        return SingleArmNmpcTuningEnv(evaluator=evaluator, mapper=mapper)

    vec_env = make_vec_env(_make_env, n_envs=int(args.n_envs))
    model = PPO(
        "MlpPolicy",
        vec_env,
        verbose=1,
        learning_rate=3e-4,
        n_steps=128,
        batch_size=64,
        gamma=0.99,
        tensorboard_log=str(PROJECT_ROOT / "logs" / "tensorboard"),
    )
    model.learn(total_timesteps=int(args.total_timesteps))
    out = Path(args.model_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(out))
    print(f"[done] single-arm model saved to: {out}", flush=True)


if __name__ == "__main__":
    main()
