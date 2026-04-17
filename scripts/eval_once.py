#!/usr/bin/env python3
"""Run one rollout with hand-picked NMPC parameters."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from xarm6_nmpc_rl.dual_rollout_evaluator import DualRobotRolloutEvaluator, RolloutConfig  # noqa: E402
from xarm6_nmpc_rl.pose_utils import load_target_pose_config  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim-time", type=float, default=8.0)
    parser.add_argument("--w-obstacle", type=float, default=2e4)
    parser.add_argument("--obstacle-clearance", type=float, default=0.06)
    parser.add_argument("--w-track", type=float, default=8e2)
    parser.add_argument("--w-dctrl", type=float, default=8e-2)
    parser.add_argument("--ref-s-dot", type=float, default=0.16)
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--w-orientation-terminal", type=float, default=0.0)
    parser.add_argument(
        "--target-pose-config",
        type=str,
        default=str(PROJECT_ROOT / "config" / "target_pose_from_xarm6_reach.yaml"),
    )
    return parser.parse_args()


def main():
    args = parse_args()
    target_pose = load_target_pose_config(args.target_pose_config)
    evaluator = DualRobotRolloutEvaluator(
        config=RolloutConfig(sim_time=float(args.sim_time)),
        target_pose=target_pose,
    )
    metrics = evaluator.evaluate(
        {
            "w_obstacle": float(args.w_obstacle),
            "obstacle_clearance": float(args.obstacle_clearance),
            "w_track": float(args.w_track),
            "w_dctrl": float(args.w_dctrl),
            "ref_s_dot": float(args.ref_s_dot),
            "horizon": float(args.horizon),
            "w_orientation_terminal": float(args.w_orientation_terminal),
        }
    )
    print("[metrics]")
    for k in sorted(metrics.keys()):
        print(f"  {k}: {metrics[k]}")


if __name__ == "__main__":
    main()

