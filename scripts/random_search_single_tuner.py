#!/usr/bin/env python3
"""Dependency-light random search for single-arm NMPC tuning."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
import time

import numpy as np
from tensorboard.compat.proto import event_pb2, summary_pb2
from tensorboard.summary.writer.event_file_writer import EventFileWriter

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from xarm6_nmpc_rl.param_space import NmpcRlActionMapper, single_arm_parameter_specs  # noqa: E402
from xarm6_nmpc_rl.pose_utils import load_target_pose_config  # noqa: E402
from xarm6_nmpc_rl.reward_design import SingleRewardWeights, compute_single_arm_reward  # noqa: E402
from xarm6_nmpc_rl.single_rollout_evaluator import SingleRobotRolloutEvaluator, SingleRolloutConfig  # noqa: E402


def _score(metrics: dict, weights: SingleRewardWeights):
    score, components = compute_single_arm_reward(metrics, weights)
    return float(score), components


def _tb_add_scalar(writer: EventFileWriter, tag: str, value: float, step: int):
    summary = summary_pb2.Summary(
        value=[summary_pb2.Summary.Value(tag=str(tag), simple_value=float(value))]
    )
    ev = event_pb2.Event(wall_time=time.time(), step=int(step), summary=summary)
    writer.add_event(ev)
    writer.flush()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim-time", type=float, default=6.0)
    parser.add_argument("--trials", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--target-pose-config",
        type=str,
        default=str(PROJECT_ROOT / "config" / "target_pose_from_xarm6_reach.yaml"),
    )
    parser.add_argument(
        "--tb-logdir",
        type=str,
        default=str(PROJECT_ROOT / "logs" / "tensorboard" / "single_random_search"),
    )
    return parser.parse_args()


def main():
    args = parse_args()
    rng = np.random.default_rng(int(args.seed))
    mapper = NmpcRlActionMapper(single_arm_parameter_specs())
    reward_weights = SingleRewardWeights()
    target_pose = load_target_pose_config(args.target_pose_config)
    evaluator = SingleRobotRolloutEvaluator(
        config=SingleRolloutConfig(sim_time=float(args.sim_time)),
        target_pose=target_pose,
    )
    run_stamp = time.strftime("%Y%m%d_%H%M%S")
    tb_dir = Path(args.tb_logdir) / f"run_{run_stamp}"
    tb_dir.mkdir(parents=True, exist_ok=True)
    writer = EventFileWriter(str(tb_dir))
    csv_path = tb_dir / "trials.csv"
    csv_file = csv_path.open("w", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(
        [
            "trial",
            "score",
            "final_q_goal_err",
            "final_orientation_error_rad",
            "mean_solve_s",
            "final_progress",
            "orientation_weight_last",
            "near_goal_factor",
            "orientation_penalty_weight_eff",
            "penalty_q_goal_err",
            "penalty_orientation_err",
            "penalty_solve_time",
            "bonus_progress",
            "bonus_orientation_near",
            "bonus_success",
        ]
    )
    print(f"[tensorboard] logdir: {tb_dir}", flush=True)

    best_score = -float("inf")
    best = None
    for i in range(int(args.trials)):
        action = rng.uniform(-1.0, 1.0, size=(mapper.dim,))
        params = mapper.action_to_params(action)
        metrics = evaluator.evaluate(params)
        score, penalties = _score(metrics, reward_weights)
        step = i + 1
        print(
            f"[trial {step:03d}] score={score:.4f}, qerr={metrics['final_q_goal_err']:.4f}, "
            f"ori={metrics['final_orientation_error_rad']:.4f}, solve={metrics['mean_solve_s']:.4f}, "
            f"progress={metrics['final_progress']:.4f}",
            flush=True,
        )
        _tb_add_scalar(writer, "trial/score", float(score), step)
        _tb_add_scalar(writer, "metrics/final_q_goal_err", float(metrics["final_q_goal_err"]), step)
        _tb_add_scalar(writer, "metrics/final_orientation_error_rad", float(metrics["final_orientation_error_rad"]), step)
        _tb_add_scalar(writer, "metrics/mean_solve_s", float(metrics["mean_solve_s"]), step)
        _tb_add_scalar(writer, "metrics/final_progress", float(metrics["final_progress"]), step)
        _tb_add_scalar(writer, "metrics/orientation_weight_last", float(metrics["orientation_weight_last"]), step)
        _tb_add_scalar(writer, "reward/near_goal_factor", float(penalties["near_goal_factor"]), step)
        _tb_add_scalar(
            writer,
            "reward/orientation_penalty_weight_eff",
            float(penalties["orientation_penalty_weight_eff"]),
            step,
        )
        csv_writer.writerow(
            [
                step,
                float(score),
                float(metrics["final_q_goal_err"]),
                float(metrics["final_orientation_error_rad"]),
                float(metrics["mean_solve_s"]),
                float(metrics["final_progress"]),
                float(metrics["orientation_weight_last"]),
                float(penalties["near_goal_factor"]),
                float(penalties["orientation_penalty_weight_eff"]),
                float(penalties["penalty_q_goal_err"]),
                float(penalties["penalty_orientation_err"]),
                float(penalties["penalty_solve_time"]),
                float(penalties["bonus_progress"]),
                float(penalties["bonus_orientation_near"]),
                float(penalties["bonus_success"]),
            ]
        )
        csv_file.flush()
        if score > best_score:
            best_score = score
            best = (params, metrics)

    _tb_add_scalar(writer, "best/score", float(best_score), 0)
    _tb_add_scalar(writer, "best/final_q_goal_err", float(best[1]["final_q_goal_err"]), 0)
    _tb_add_scalar(writer, "best/final_orientation_error_rad", float(best[1]["final_orientation_error_rad"]), 0)
    writer.close()
    csv_file.close()

    print("\n[best]")
    print(f"score={best_score:.4f}")
    print("params:")
    for k in sorted(best[0].keys()):
        print(f"  {k}: {best[0][k]}")
    print("metrics:")
    for k in sorted(best[1].keys()):
        print(f"  {k}: {best[1][k]}")
    print(f"[tensorboard] done. logdir={tb_dir}")
    print(f"[csv] done. file={csv_path}")


if __name__ == "__main__":
    main()
