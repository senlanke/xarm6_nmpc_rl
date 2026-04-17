#!/usr/bin/env python3
"""Train PPO to tune NMPC parameters for dual-arm tracking/avoidance."""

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
    parser.add_argument("--sim-time", type=float, default=6.0)
    parser.add_argument("--model-out", type=str, default=str(PROJECT_ROOT / "logs" / "ppo_nmpc_tuner"))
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
            "Use scripts/random_search_tuner.py first, or install SB3+gymnasium."
        ) from exc

    try:
        from xarm6_nmpc_rl.dual_rollout_evaluator import DualRobotRolloutEvaluator, RolloutConfig
        from xarm6_nmpc_rl.pose_utils import load_target_pose_config
        from xarm6_nmpc_rl.rl_env import NmpcParameterTuningEnv
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Missing Python deps for PPO training. Please install gymnasium and stable_baselines3 in env 'ke'."
        ) from exc

    args = parse_args()
    target_pose = load_target_pose_config(args.target_pose_config)

    def _make_env():
        evaluator = DualRobotRolloutEvaluator(
            config=RolloutConfig(sim_time=float(args.sim_time)),
            target_pose=target_pose,
        )
        return NmpcParameterTuningEnv(evaluator=evaluator)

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
    print(f"[done] model saved to: {out}", flush=True)


if __name__ == "__main__":
    main()
